"""Local message catalogs shared by the CLI, browser and request handlers."""

from __future__ import annotations

import json
import locale
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib.resources import files
from string import Formatter

LANGUAGES = ("ko", "en")
_language = ContextVar("pdf_patch_language", default="ko")


@lru_cache(maxsize=2)
def catalog(lang: str) -> dict[str, str]:
    if lang not in LANGUAGES:
        raise ValueError(lang)
    path = files("pdf_patch").joinpath("locales", f"{lang}.json")
    return json.loads(path.read_text(encoding="utf-8"))


def choose_language(*candidates: str | None, default: str = "en") -> str:
    """Accept locale identifiers and weighted Accept-Language preferences."""
    for candidate in candidates:
        choices = []
        for item in (candidate or "").split(","):
            tag, _, params = item.strip().partition(";")
            lang = re.split("[-_.@]", tag.strip().lower())[0]
            try:
                weight = float(params.strip().removeprefix("q=")) if params else 1
            except ValueError:
                continue
            if lang in LANGUAGES and 0 < weight <= 1:
                choices.append((weight, lang))
        if choices:
            return max(choices, key=lambda choice: choice[0])[1]
    return default


def cli_language(explicit: str | None) -> str:
    return choose_language(explicit, os.getenv("PDF_PATCH_LANG"), locale.getlocale()[0])


@contextmanager
def language(lang: str):
    token = _language.set(lang)
    try:
        yield
    finally:
        _language.reset(token)


def current_language() -> str:
    return _language.get()


def tr(key: str, **values) -> str:
    return catalog(_language.get())[key].format(**values)


@lru_cache(maxsize=1)
def _diagnostics() -> list[tuple[str, re.Pattern]]:
    """Recognize diagnostics from argparse and the editing library at the UI boundary."""
    patterns = []
    for key, template in catalog("en").items():
        if key.startswith("diagnostic."):
            parts = []
            for literal, name, _, _ in Formatter().parse(template):
                parts.append(re.escape(literal))
                if name:
                    parts.append(f"(?P<{name}>.+?)")
            patterns.append((key, re.compile("".join(parts), re.DOTALL)))
    return patterns


def diagnostic(error: Exception | str) -> str:
    if isinstance(error, json.JSONDecodeError):
        return tr("err.jsonAt", line=error.lineno, column=error.colno)
    message = str(error)
    if isinstance(error, KeyError) and error.args:
        message = str(error.args[0])
    for key, pattern in _diagnostics():
        match = pattern.fullmatch(message)
        if match:
            values = match.groupdict()
            if "reason" in values:
                values["reason"] = diagnostic(values["reason"])
            return tr(key, **values)
    if isinstance(error, OSError):
        return tr("err.io") + (f" ({error.filename})" if error.filename else "")
    return tr("err.request")
