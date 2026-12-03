"""Catalog coverage, CLI and HTTP language contracts, and background recognition."""

from __future__ import annotations

import ast
import json
import re
from concurrent.futures import Future
from html.parser import HTMLParser
from pathlib import Path
from string import Formatter

import pytest

from pdf_patch import cli, i18n, ui
from test_ui_upload import PORT, TOKEN, _dispatch

PACKAGE = Path(ui.__file__).parent


def test_catalogs_match_including_format_parameters():
    ko, en = map(i18n.catalog, i18n.LANGUAGES)
    assert ko.keys() == en.keys()

    def parameters(template):
        return sorted((name, fmt, conv) for _, name, fmt, conv in Formatter().parse(template) if name)

    for key in ko:
        assert ko[key].strip() and en[key].strip()
        assert parameters(ko[key]) == parameters(en[key]), key


class Markup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tag = ""
        self.script = ""
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        self.tag = tag
        for name, value in attrs:
            if name.startswith("data-i18n"):
                assert value in i18n.catalog("en")
            if name in ("title", "aria-label", "placeholder", "alt"):
                assert not value, (tag, name, value)
            if name == "id":
                self.ids.add(value)

    def handle_endtag(self, tag):
        self.tag = ""

    def handle_data(self, value):
        if self.tag == "script":
            self.script += value
        elif self.tag != "style":
            assert not value.strip() or value.strip() in {"pdf-patch", "1 / 1", "◀", "▶"}, value


# Non-prose JS literals: DOM/protocol names, selectors, keyboard values, CSS and file formats.
JS_TOKENS = set("""
Accept-Language ArrowDown BUTTON Content-Type Enter Escape Files IMG POST Tab X-Token
a active application/json application/pdf aria-current aria-label aria-pressed aria-valuetext
button change checkbox click copy data-i18n- delete div document.pdf header --header-height px dragenter dragleave
dragover draw-mode drawing drop en error f false filled free gap hide-fields img input
keydown lazy lostpointercapture nearest ocr off on page page-label page-wrap pdf-patch.auto-ocr
pdf-patch.lang pointercancel pointerdown pointermove pointerup primary pt recipe role sans
selected selection smooth span start t thumb thumb-badge thumb-meta title undefined v value z
""".split())


def test_ui_contains_only_catalog_copy():
    html = (PACKAGE / "ui.html").read_text(encoding="utf-8")
    parsed = Markup()
    parsed.feed(html)
    assert not re.search("[가-힣]", html)
    for key in re.findall(r'"((?:ui|err)\.[\w]+)"', parsed.script):
        assert key in i18n.catalog("en")
    literals = re.findall(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`''', parsed.script)
    for literal in literals:
        value = literal[1:-1]
        if literal[0] == "`":
            value = re.sub(r"\$\{[^}]*\}", "", value)
        if not re.search(r"[a-zA-Z]", value):
            continue
        if value.startswith((".", "#", "[data-", "/api/", "ui.", "err.", "output[")):
            continue
        assert value.strip() in JS_TOKENS | parsed.ids, literal


# Machine identifiers (JSON and CLI protocol, not translated).
CLI_TOKENS = set("""
LABEL_OR_ID LABEL_OR_ID=VALUE X0 X1 Y0 Y1 __main__ allow_ocr append auto basefont bpc
cell center checkbox cmd code count create created diff_pngs digits dpi edit edit-printed
embedded encrypted failed failedStatus field field_count fields file fill filters font font_class
font_exact font_name fonts free gap height help hidden_chars hidden_kinds history_present
imagemask images inspect installed issuer kind label left message missing_packages mode
model_dir models n_images name ocr ocr-models ok page page_list pages path pdf pdf-patch
policy policy_base policy_cmd policy_intact present producer ready reconfigure region regions
repaired replace revisions right role rotation sans serif sha256 sha256_ok show signed size
size_pt skipped status store_true term ui underline url utf-8 utf-8-sig verify violations
visible_chars w width win
""".split()) | {"policy create", "policy show", ".png", "vcode.", "unverifiable"}


def test_cli_contains_only_catalog_copy():
    tree = ast.parse((PACKAGE / "cli.py").read_text(encoding="utf-8"))
    docstrings = {ast.get_docstring(n) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef))}
    catalog = i18n.catalog("en")
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            value = n.value
            if value in docstrings or not re.search(r"[a-zA-Z가-힣]", value):
                continue
            if value.startswith("-") or value in catalog or value in ("cli.", "term."):
                continue
            assert value in CLI_TOKENS, value
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print":
            assert not any(isinstance(arg, (ast.Constant, ast.JoinedStr)) for arg in n.args)


def test_language_precedence_and_parser_errors(monkeypatch, capsys):
    monkeypatch.setattr(i18n.locale, "getlocale", lambda: ("ko_KR", "UTF-8"))
    monkeypatch.delenv("PDF_PATCH_LANG", raising=False)

    def help_text(args):
        with pytest.raises(SystemExit) as stopped:
            cli.main(args)
        assert stopped.value.code == 0
        return capsys.readouterr().out

    assert "사용법" in help_text(["--help"])
    monkeypatch.setenv("PDF_PATCH_LANG", "en-US")
    assert "usage:" in help_text(["policy", "create", "--help"])
    assert "사용법" in help_text(["policy", "create", "--help", "--lang=ko"])
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--lang", "ko", "fields", "form.pdf", "--page", "xyz"])
    assert stopped.value.code == 2
    assert "정수" in capsys.readouterr().err


def test_cli_fill_and_verify_both_languages(forms_dir, tmp_path, capsys):
    src = forms_dir / "form01-native.pdf"
    issued, filled = tmp_path / "issued.pdf", tmp_path / "filled.pdf"
    assert cli.main(["policy", "create", str(src), "-o", str(issued)]) == 0
    capsys.readouterr()
    invalid = tmp_path / "invalid.pdf"
    invalid.write_bytes(b"%PDF-")
    reports = []
    for lang, expected, missing, failed in [("en", "PASS", "NO POLICY", "FAILED"), ("ko", "통과", "정책 없음", "실패")]:
        assert cli.main(["--lang", lang, "fill", str(issued), "-o", str(filled), "--set", "성명=A"]) == 0
        assert ("글꼴=" if lang == "ko" else "font=") in capsys.readouterr().out
        assert cli.main(["verify", str(filled), "--lang", lang]) == 0
        assert expected in capsys.readouterr().out
        assert cli.main(["verify", str(src), "--lang", lang]) == 1
        assert missing in capsys.readouterr().out
        assert cli.main(["verify", str(invalid), "--lang", lang]) == 1
        assert failed in capsys.readouterr().out
        assert cli.main(["verify", str(src), "--lang", lang, "--json"]) == 1
        reports.append(json.loads(capsys.readouterr().out))
    assert reports[0] == reports[1]


@pytest.mark.parametrize(("query", "accept", "lang"), [
    ("", "fr, en-US;q=0.9, ko;q=0.3", "en"),
    ("?lang=ko", "en", "ko"),
    ("?lang=xx", "ko;q=0, en", "en"),
])
def test_request_language(query, accept, lang):
    session = ui.Session()
    try:
        handler = ui.make_handler(session, TOKEN, PORT)
        code, _, body = _dispatch(handler, "GET", "/api/download" + query,
                                  headers={"X-Token": TOKEN, "Accept-Language": accept})
        assert code == 400 and json.loads(body)["error"] == i18n.catalog(lang)["err.noDoc"]
    finally:
        session.close()


def test_background_labels_are_shared_and_document_scoped(forms_dir, monkeypatch):
    monkeypatch.setattr(ui.local_ocr, "available", lambda: True)
    warmup = []
    monkeypatch.setattr(ui.local_ocr, "preload_async", lambda: warmup.append("preload"))
    monkeypatch.setattr(ui.local_ocr, "cancel_preload", lambda: warmup.append("cancel"))
    session = ui.Session(str(forms_dir / "form02-scan-jpeg300.pdf"), defer_ocr=True)
    calls = []

    class Pool:
        def submit(self, fn, src, page, *args):
            future = Future()
            if fn is ui._detect_page_fields:
                future.set_result(fn(src, page))
            else:
                calls.append((src, page))
                future.set_result({args[0][0].id: "성명"})
            return future

        def shutdown(self, **kwargs):
            pass

    session._ocr_pool = Pool()
    try:
        before = session.info()
        assert before["ocr_pages"] == [1]
        assert warmup == []
        before = session.analyze_page(before["doc_id"], 1)
        result = session.recognize_labels(before["doc_id"], 1)
        assert result["labels"] and result == session.recognize_labels(before["doc_id"], 1)
        assert len(calls) == 1 and session.info() == before
        after = session.load_upload((forms_dir / "form04-scan-jpeg300-ocr.pdf").read_bytes())
        assert after["ocr_pages"] == []
        assert warmup == []
        with pytest.raises(ui.UIError):
            session.recognize_labels(before["doc_id"], 1)
    finally:
        session.close()

    with_ocr_off = ui.Session(str(forms_dir / "form02-scan-jpeg300.pdf"), allow_ocr=False, defer_ocr=True)
    try:
        assert not with_ocr_off.info()["ocr_pages"]
        assert warmup == []
    finally:
        with_ocr_off.close()
