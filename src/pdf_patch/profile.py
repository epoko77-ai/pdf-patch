"""Opt-in local profile. Only OS credential vaults receive profile values."""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
from datetime import date
import getpass
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

import pymupdf

from .fields import Field, detect_fields
from .fill import match_values
from .i18n import tr

ALIASES = {
    "성명": ("이름", "한글성명"), "영문성명": ("영문이름", "영문명", "성명영문", "영문"),
    "생년월일": (), "주소": ("거주지",), "우편번호": (),
    "휴대전화": ("휴대폰", "휴대전화번호", "휴대폰번호", "연락처"), "전화": ("전화번호", "유선전화"),
    "이메일": ("전자우편", "E-mail"), "은행": ("은행명",), "계좌": ("계좌번호",),
    "예금주": ("예금주명",), "소속": ("소속기관",), "직위": ("직책",), "사업자등록번호": (),
}
PREFIX = "주민등록번호 앞 6자리"
SERVICE = "pdf-patch.profile.v1"
_CHUNK = 1000  # ASCII characters, also below the Windows UTF-16 credential limit.


def _backend():
    try:
        if sys.platform == "darwin":
            from keyring.backends.macOS import Keyring
        elif sys.platform.startswith("win"):
            from keyring.backends.Windows import WinVaultKeyring as Keyring
        else:
            from keyring.backends.SecretService import Keyring
        return Keyring()
    except ImportError:
        raise RuntimeError("install keyring for local profiles") from None


@contextmanager
def _locked_vault():
    # The lock has no payload. Serialize read/merge/write and clear across CLI processes.
    uid = str(os.getuid()) if hasattr(os, "getuid") else "user"
    lockdir = Path(tempfile.gettempdir()) / ("pdf-patch-profile-" + uid)
    lockdir.mkdir(mode=0o700, exist_ok=True)
    if hasattr(os, "getuid") and (lockdir.is_symlink() or lockdir.stat().st_uid != os.getuid()
                                 or lockdir.stat().st_mode & 0o077):
        raise RuntimeError("cannot secure profile lock")
    with (lockdir / "lock").open("a+b") as fh:
        if sys.platform.startswith("win"):
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
        vault = _backend()
        try:
            yield vault
        except Exception:
            # Backend exceptions can contain the credential payload.
            raise RuntimeError("local profile vault unavailable") from None


def _contains_resident(value: str) -> bool:
    text = unicodedata.normalize("NFKC", value)
    if re.search(r"(?<!\d)\d{6}\s*[-‐‑–]\s*\d{7}(?!\d)", text):
        return True
    for hit in re.finditer(r"(?<!\d)(\d{2})\s*(\d{2})\s*(\d{2})[\s-]*([0-9])(?:\s*\d){6}(?!\d)", text):
        try:
            # 2000 is a leap century, covering the full range of possible birth dates.
            date(2000 + int(hit[1]), int(hit[2]), int(hit[3]))
            return True
        except ValueError:
            continue
    return False


def _validated(values: dict[str, str], allow_prefix: bool) -> dict[str, str]:
    if not isinstance(values, dict) or not values:
        raise ValueError("expected profile fields")
    clean = {}
    for key, value in values.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError("expected a nonempty profile value")
        if key in (PREFIX, "주민등록번호", "주민번호"):
            digits = value.strip()
            if not allow_prefix or not re.fullmatch(r"[0-9]{6}(?:-?[0-9]{7})?", digits):
                raise ValueError("resident prefix requires explicit opt-in")
            clean[PREFIX] = digits[:6]
        elif key not in ALIASES:
            raise ValueError("unknown profile key")
        elif _contains_resident(value):
            raise ValueError("full resident number prohibited")
        else:
            clean[key] = value
    return clean


def _state(vault) -> dict:
    # The manifest journals the inactive slot so an interrupted update or clear
    # can delete every old chunk at the next access, including on a fresh process.
    raw = vault.get_password(SERVICE, "index")
    state = json.loads(raw) if raw else {"slot": 0, "counts": [0, 0]}
    _discard(vault, state, 1 - state["slot"])
    return state


def _discard(vault, state: dict, slot: int) -> None:
    if state["counts"][slot]:
        for i in range(state["counts"][slot]):
            key = f"{slot}.{i}"
            if vault.get_password(SERVICE, key) is not None:
                vault.delete_password(SERVICE, key)
        state["counts"][slot] = 0
        vault.set_password(SERVICE, "index", json.dumps(state))


def _read(vault, state: dict) -> dict[str, str]:
    slot = state["slot"]
    if not state["counts"][slot]:
        return {}
    payload = "".join(vault.get_password(SERVICE, f"{slot}.{i}") for i in range(state["counts"][slot]))
    return _validated(json.loads(base64.b64decode(payload)), allow_prefix=True)


def load_profile() -> dict[str, str]:
    with _locked_vault() as vault:
        return _read(vault, _state(vault))


def set_profile(values: dict[str, str], *, allow_resident_prefix: bool = False) -> None:
    updates = _validated(values, allow_resident_prefix)
    with _locked_vault() as vault:
        state = _state(vault)
        old = state["slot"]
        slot = 1 - old
        data = _read(vault, state) | updates
        encoded = base64.b64encode(json.dumps(data, ensure_ascii=False).encode()).decode("ascii")
        pieces = [encoded[i:i + _CHUNK] for i in range(0, len(encoded), _CHUNK)]
        state["counts"][slot] = len(pieces)
        vault.set_password(SERVICE, "index", json.dumps(state))
        for i, piece in enumerate(pieces):
            vault.set_password(SERVICE, f"{slot}.{i}", piece)
        state["slot"] = slot
        vault.set_password(SERVICE, "index", json.dumps(state))
        _discard(vault, state, old)


def clear_profile() -> None:
    with _locked_vault() as vault:
        state = _state(vault)
        if vault.get_password(SERVICE, "index") is not None:
            old = state["slot"]
            state["slot"] = 1 - old
            vault.set_password(SERVICE, "index", json.dumps(state))
            _discard(vault, state, old)
            vault.delete_password(SERVICE, "index")


def match_profile(fields: list[Field]) -> dict[str, str]:
    """Apply each stored key to its first matching form field using fill's aliases."""
    matches = {}
    for key, value in load_profile().items():
        available = [f for f in fields if f.id not in matches and f.kind not in ("sign", "checkbox")]
        if key == PREFIX:
            # A partial identifier belongs only in a blank explicitly labelled as a prefix.
            aliases = (PREFIX, "주민등록번호(앞자리)", "주민번호 앞자리", "주민등록번호 앞자리")
            available = [f for f in available if any(s in f.label for s in ("앞", "전단", "첫"))]
        else:
            aliases = (key, *ALIASES[key])
            if key == "성명":
                available = [f for f in available if "영문" not in f.label + f.context]
        for alias in aliases:
            try:
                (field, _), = match_values(available, {alias: value})
            except KeyError:
                continue
            matches[field.id] = value
            break
    return matches


def fill_inputs(pdf: str, values: dict, erase: set, *, ocr: bool) -> tuple[list[Field], dict, set]:
    with pymupdf.open(pdf) as doc:
        fields = [f for p in range(len(doc)) for f in detect_fields(doc, p, ocr=ocr)]
    merged = match_profile(fields)
    erase_ids = set()
    for key, (field, value) in zip(values, match_values(fields, values)):
        merged[field.id] = value
        if key in erase:
            erase_ids.add(field.id)
    return fields, merged, erase_ids


def _cmd(args: argparse.Namespace) -> int:
    if args.action == "clear":
        clear_profile()
    elif args.action == "show":
        values = load_profile()
        print(json.dumps(values if args.reveal else sorted(values), ensure_ascii=False))
    else:
        if args.key:
            value = sys.stdin.readline().rstrip("\r\n") if args.stdin else getpass.getpass(tr("cli.profilePrompt"))
            values = {args.key: value}
        elif args.stdin:
            values = json.load(sys.stdin)
        else:
            raise ValueError("expected profile fields")
        set_profile(values, allow_resident_prefix=args.allow_resident_prefix)
    return 0


def add_parser(sub) -> None:
    parser = sub.add_parser("profile", help=tr("help.profile"))
    actions = parser.add_subparsers(dest="action", required=True)
    edit = actions.add_parser("set", help=tr("help.profileSet"))
    edit.add_argument("key", nargs="?", choices=(*ALIASES, PREFIX, "주민등록번호", "주민번호"))
    edit.add_argument("--stdin", action="store_true", help=tr("help.profileStdin"))
    edit.add_argument("--allow-resident-prefix", action="store_true", help=tr("help.profilePrefix"))
    show = actions.add_parser("show", help=tr("help.profileShow"))
    visibility = show.add_mutually_exclusive_group()
    visibility.add_argument("--keys-only", action="store_true", help=tr("help.keysOnly"))
    visibility.add_argument("--reveal", action="store_true", help=tr("help.reveal"))
    actions.add_parser("clear", help=tr("help.profileClear"))
    parser.set_defaults(func=_cmd)
