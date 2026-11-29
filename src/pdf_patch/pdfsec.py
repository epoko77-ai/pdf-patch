"""Inspect PDF encryption, permissions, and digital signatures, and enforce edit policy.

This module inspects PDF security structures via PyMuPDF without performing cryptographic
signature validation and never offers to strip encryption or restrictions.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import os
from typing import Any, Callable

import pymupdf
from pymupdf import mupdf

# Operation identifiers used for security policy checks.
OP_FILL = "fill"
OP_STAMP = "stamp"
OP_ANNOTATE = "annotate"
OP_EDIT_TEXT = "edit_text"
OP_EDIT_PRINTED = "edit_printed"
OP_RASTER_EDIT = "raster_edit"
OP_REVIEW_APPLY = "review_apply"
OP_MODIFY = "modify"

ALL_OPERATIONS: tuple[str, ...] = (
    OP_FILL,
    OP_STAMP,
    OP_ANNOTATE,
    OP_EDIT_TEXT,
    OP_EDIT_PRINTED,
    OP_RASTER_EDIT,
    OP_REVIEW_APPLY,
    OP_MODIFY,
)

# Machine-readable refusal reason codes (surfaced to callers and the UI).
REASON_NEEDS_PASS = "needs_pass"
REASON_SIGNED_DOCMDP_1 = "signed_docmdp_1"
REASON_SIGNED_DOCMDP_2 = "signed_docmdp_2"
REASON_SIGNED_DOCMDP_3 = "signed_docmdp_3"
REASON_SIGNED_NON_INCREMENTAL = "signed_non_incremental"
REASON_PERM_NO_MODIFY = "perm_no_modify"
REASON_PERM_NO_FILL_FORMS = "perm_no_fill_forms"
REASON_PERM_NO_ANNOTATE = "perm_no_annotate"

# Warning code and canonical message for allowed edits on digitally signed PDFs.
WARN_SIGNED_CHANGED = "signed_changed_after_signing"
WARN_SIGNED_MESSAGE = "signed — viewers will show the document changed after signing"

REASON_MESSAGES: dict[str, str] = {
    REASON_NEEDS_PASS: "PDF is password-protected and requires a password to open",
    REASON_SIGNED_DOCMDP_1: "PDF has a certifying signature (DocMDP P=1) that permits no changes",
    REASON_SIGNED_DOCMDP_2: "PDF has a certifying signature (DocMDP P=2) that only permits form filling",
    REASON_SIGNED_DOCMDP_3: "PDF has a certifying signature (DocMDP P=3) that only permits form filling and annotations",
    REASON_SIGNED_NON_INCREMENTAL: "digitally signed PDFs can only be saved incrementally",
    REASON_PERM_NO_MODIFY: "PDF permissions forbid modifying document content",
    REASON_PERM_NO_FILL_FORMS: "PDF permissions forbid filling form fields",
    REASON_PERM_NO_ANNOTATE: "PDF permissions forbid adding or modifying annotations",
}

_DOCMDP2_ALLOWED = frozenset({OP_FILL, OP_STAMP})
_DOCMDP3_ALLOWED = frozenset({OP_FILL, OP_STAMP, OP_ANNOTATE})
_MODIFY_REQUIRED_OPS = frozenset({
    OP_EDIT_TEXT,
    OP_EDIT_PRINTED,
    OP_RASTER_EDIT,
    OP_REVIEW_APPLY,
    OP_MODIFY,
})

_last_warnings: ContextVar[tuple[str, ...]] = ContextVar("pdf_patch_sec_warnings", default=())


class SignedDocumentWarning(UserWarning):
    """Warning emitted when saving incremental changes onto a digitally signed PDF."""


class SecurityError(ValueError):
    """Raised when a PDF's encryption, permissions, or digital signature forbids an operation."""

    def __init__(
        self,
        code: str,
        message: str | None = None,
        *,
        operation: str | None = None,
        info: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.operation = operation
        self.info = info
        self.message = message or REASON_MESSAGES.get(code, code)
        super().__init__(self.message)


@dataclass(frozen=True)
class PolicyDecision:
    """Result of evaluating PDF security policy for one operation."""

    allowed: bool
    operation: str
    reason_code: str | None = None
    reason: str | None = None
    warnings: tuple[str, ...] = ()
    warning_codes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "operation": self.operation,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "warnings": list(self.warnings),
            "warning_codes": list(self.warning_codes),
        }


def _record_warnings(messages: tuple[str, ...] | list[str]) -> None:
    _last_warnings.set(tuple(messages))


def last_warnings() -> list[str]:
    """Return security warnings from the most recent `open_copy` / `save_incremental` in this context."""
    return list(_last_warnings.get())


def doc_warnings(doc: pymupdf.Document) -> list[str]:
    """Return security warnings attached to an open document (empty if none)."""
    return list(getattr(doc, "_pdf_patch_sec_warnings", ()))


def _make_raw_reader(doc: pymupdf.Document) -> tuple[int | None, Callable[[int, int], bytes]]:
    """Return `(file_size, read_slice(start, end))` without loading large PDFs into memory."""
    stream = getattr(doc, "stream", None)
    if isinstance(stream, (bytes, bytearray, memoryview)):
        raw = bytes(stream)
        return len(raw), lambda start, end: raw[max(0, start):max(0, end)]

    path = getattr(doc, "name", None)
    if path and os.path.isfile(path):
        size = os.path.getsize(path)

        def _read_file(start: int, end: int) -> bytes:
            a = max(0, min(start, size))
            b = max(a, min(end, size))
            if a == b:
                return b""
            with open(path, "rb") as fh:
                fh.seek(a)
                return fh.read(b - a)

        return size, _read_file

    return None, lambda _start, _end: b""


def _field_full_name(obj) -> str:
    """Build dotted AcroForm field name by walking `/T` through `/Parent`."""
    parts: list[str] = []
    seen: set[int] = set()
    cur = obj
    while cur.pdf_is_dict():
        if cur.pdf_is_indirect():
            num = cur.pdf_to_num()
            if num in seen:
                break
            seen.add(num)
        t_obj = cur.pdf_dict_gets("T")
        if not t_obj.pdf_is_null():
            name = t_obj.pdf_to_text_string()
            if name:
                parts.append(name)
        cur = cur.pdf_dict_gets("Parent")
    parts.reverse()
    return ".".join(parts)


def _inherited_dict_entry(obj, key: str):
    """Look up a field dictionary entry on `obj` or its `/Parent` chain."""
    seen: set[int] = set()
    cur = obj
    while cur.pdf_is_dict():
        if cur.pdf_is_indirect():
            num = cur.pdf_to_num()
            if num in seen:
                break
            seen.add(num)
        val = cur.pdf_dict_gets(key)
        if not val.pdf_is_null():
            return val
        cur = cur.pdf_dict_gets("Parent")
    return mupdf.PdfObj()


def _extract_docmdp_p(sig_obj) -> int | None:
    """Extract DocMDP `/P` (1, 2, or 3) from a signature dictionary, if present."""
    if not sig_obj.pdf_is_dict():
        return None
    found: list[int] = []
    refs = sig_obj.pdf_dict_gets("Reference")
    if refs.pdf_is_array():
        for i in range(refs.pdf_array_len()):
            ref = refs.pdf_array_get(i)
            if not ref.pdf_is_dict():
                continue
            if ref.pdf_dict_gets("TransformMethod").pdf_to_name() == "DocMDP":
                tp = ref.pdf_dict_gets("TransformParams")
                if tp.pdf_is_dict():
                    p_obj = tp.pdf_dict_gets("P")
                    p_val = p_obj.pdf_to_int() if p_obj.pdf_is_int() else 2
                    if p_val in (1, 2, 3):
                        found.append(p_val)
                else:
                    found.append(2)
    if not found:
        p_obj = sig_obj.pdf_dict_gets("P")
        if p_obj.pdf_is_int():
            p_val = p_obj.pdf_to_int()
            if p_val in (1, 2, 3):
                found.append(p_val)
    return min(found) if found else None


def _parse_sig_dict(
    field_name: str,
    v_obj,
    raw_size: int | None,
    reader: Callable[[int, int], bytes],
) -> tuple[dict[str, Any] | None, int | None]:
    """Parse one signed signature value dictionary into a report entry and optional DocMDP `P`."""
    if not v_obj.pdf_is_dict():
        return None, None

    br_obj = v_obj.pdf_dict_gets("ByteRange")
    contents_obj = v_obj.pdf_dict_gets("Contents")
    has_contents = not contents_obj.pdf_is_null()

    byte_range: list[int] = []
    if br_obj.pdf_is_array() and br_obj.pdf_array_len() >= 2 and br_obj.pdf_array_len() % 2 == 0:
        ok = True
        for i in range(br_obj.pdf_array_len()):
            item = br_obj.pdf_array_get(i)
            if not item.pdf_is_int():
                ok = False
                break
            val = item.pdf_to_int()
            if val < 0:
                ok = False
                break
            byte_range.append(val)
        if not ok:
            byte_range = []

    if not byte_range and not has_contents:
        return None, None

    revision_end: int | None = None
    covers_whole = False
    if byte_range:
        pairs = [(byte_range[i], byte_range[i + 1]) for i in range(0, len(byte_range), 2)]
        revision_end = max(off + length for off, length in pairs)
        if len(byte_range) == 4:
            o0, l0, o1, l1 = byte_range
            if o0 == 0 and l0 > 0 and o1 > l0 and l1 >= 0:
                if raw_size is None:
                    covers_whole = True
                elif revision_end <= raw_size:
                    at_eof = (
                        revision_end == raw_size
                        or reader(max(0, revision_end - 64), revision_end).rstrip().endswith(b"%%EOF")
                    )
                    if at_eof:
                        # Ensure the excluded `/Contents` slot does not span across a revision boundary.
                        gap_sample = reader(l0, min(o1, l0 + 65536))
                        covers_whole = b"%%EOF" not in gap_sample

    name_obj = v_obj.pdf_dict_gets("Name")
    signer: str | None = None
    if not name_obj.pdf_is_null() and name_obj.pdf_is_string():
        text = name_obj.pdf_to_text_string().strip()
        if text:
            signer = text

    if not field_name:
        num = v_obj.pdf_to_num() if v_obj.pdf_is_indirect() else 0
        field_name = f"sig:{num}" if num else "Signature"

    entry = {
        "field": field_name,
        "revision_end": revision_end,
        "covers_whole_file_at_signing": covers_whole,
        "signer_name_if_cheap": signer,
    }
    return entry, _extract_docmdp_p(v_obj)


def _inspect_document(doc: pymupdf.Document) -> dict[str, Any]:
    needs_pass = bool(doc.needs_pass)
    has_encrypt = False
    if doc.is_pdf:
        try:
            has_encrypt = doc.xref_get_key(-1, "Encrypt")[0] != "null"
        except Exception:  # noqa: BLE001
            has_encrypt = False
    meta_enc = bool((doc.metadata or {}).get("encryption")) if not needs_pass else False
    encrypted = bool(doc.is_encrypted or has_encrypt or meta_enc)

    if needs_pass:
        return {
            "signed": [],
            "docmdp": None,
            "encrypted": True,
            "needs_pass": True,
            "permissions": {
                "modify": False,
                "annotate": False,
                "fill_forms": False,
                "extract": False,
                "assemble": False,
                "print": False,
            },
        }

    raw_perms = int(doc.permissions)
    permissions = {
        "modify": bool(raw_perms & pymupdf.PDF_PERM_MODIFY),
        "annotate": bool(raw_perms & pymupdf.PDF_PERM_ANNOTATE),
        "fill_forms": bool(raw_perms & pymupdf.PDF_PERM_FORM),
        "extract": bool(raw_perms & pymupdf.PDF_PERM_COPY),
        "assemble": bool(raw_perms & pymupdf.PDF_PERM_ASSEMBLE),
        "print": bool(raw_perms & (pymupdf.PDF_PERM_PRINT | pymupdf.PDF_PERM_PRINT_HQ)),
    }

    if not doc.is_pdf:
        return {
            "signed": [],
            "docmdp": None,
            "encrypted": encrypted,
            "needs_pass": False,
            "permissions": permissions,
        }

    raw_size, reader = _make_raw_reader(doc)
    pdf = mupdf.pdf_document_from_fz_document(doc.this)
    signed: list[dict[str, Any]] = []
    seen_sig_keys: set[tuple[Any, ...]] = set()
    docmdp_values: list[int] = []

    def _add_signature(field_name: str, v_obj, *, field_obj=None) -> None:
        entry, sig_p = _parse_sig_dict(field_name, v_obj, raw_size, reader)
        if entry is None:
            return
        if v_obj.pdf_is_indirect() and v_obj.pdf_to_num() > 0:
            dedup_key: tuple[Any, ...] = ("xref", v_obj.pdf_to_num())
        else:
            dedup_key = ("direct", entry["field"], entry["revision_end"])
        if dedup_key not in seen_sig_keys:
            seen_sig_keys.add(dedup_key)
            signed.append(entry)
        if sig_p is not None:
            docmdp_values.append(sig_p)
        if field_obj is not None and field_obj.pdf_is_dict():
            lock = field_obj.pdf_dict_gets("Lock")
            if lock.pdf_is_dict() and lock.pdf_dict_gets("Action").pdf_to_name() == "All":
                lp = lock.pdf_dict_gets("P")
                if lp.pdf_is_int() and lp.pdf_to_int() in (1, 2, 3):
                    docmdp_values.append(lp.pdf_to_int())

    # 1. Inspect signature widgets on every page.
    for pno in range(doc.page_count):
        page = doc[pno]
        try:
            widgets = list(page.widgets() or ())
        except Exception:  # noqa: BLE001
            widgets = []
        for widget in widgets:
            if widget.field_type != pymupdf.PDF_WIDGET_TYPE_SIGNATURE:
                continue
            w_obj = mupdf.pdf_new_indirect(pdf, widget.xref, 0)
            v_obj = _inherited_dict_entry(w_obj, "V")
            if v_obj.pdf_is_dict():
                fname = widget.field_name or _field_full_name(w_obj)
                _add_signature(fname, v_obj, field_obj=w_obj)

    # 2. Walk Catalog -> /AcroForm -> /Fields recursively for invisible or non-widget signatures.
    root = pdf.pdf_trailer().pdf_dict_gets("Root")
    acro = root.pdf_dict_gets("AcroForm")
    fields = acro.pdf_dict_gets("Fields") if acro.pdf_is_dict() else mupdf.PdfObj()
    visited_fields: set[int] = set()

    def _walk_field(field_obj, parent_ft: str = "", parent_name: str = "") -> None:
        if not field_obj.pdf_is_dict():
            return
        if field_obj.pdf_is_indirect():
            num = field_obj.pdf_to_num()
            if num in visited_fields:
                return
            visited_fields.add(num)
        ft_obj = field_obj.pdf_dict_gets("FT")
        ft = ft_obj.pdf_to_name() if not ft_obj.pdf_is_null() else parent_ft
        t_obj = field_obj.pdf_dict_gets("T")
        part = t_obj.pdf_to_text_string() if not t_obj.pdf_is_null() else ""
        full_name = f"{parent_name}.{part}" if (parent_name and part) else (part or parent_name)
        if ft == "Sig":
            v_obj = field_obj.pdf_dict_gets("V")
            if v_obj.pdf_is_dict():
                _add_signature(full_name, v_obj, field_obj=field_obj)
        kids = field_obj.pdf_dict_gets("Kids")
        if kids.pdf_is_array():
            for i in range(kids.pdf_array_len()):
                _walk_field(kids.pdf_array_get(i), ft, full_name)

    if fields.pdf_is_array():
        for i in range(fields.pdf_array_len()):
            _walk_field(fields.pdf_array_get(i))

    # 3. Inspect Catalog -> /Perms -> /DocMDP for certification permissions.
    perms_dict = root.pdf_dict_gets("Perms")
    if perms_dict.pdf_is_dict():
        dm = perms_dict.pdf_dict_gets("DocMDP")
        if dm.pdf_is_dict():
            p_val = _extract_docmdp_p(dm)
            # ISO 32000-1 Table 254: default /P for DocMDP when omitted is 2.
            docmdp_values.append(p_val if p_val is not None else 2)
            _add_signature("DocMDP", dm)
        elif dm.pdf_is_int() and dm.pdf_to_int() in (1, 2, 3):
            docmdp_values.append(dm.pdf_to_int())

    docmdp = min(docmdp_values) if docmdp_values else None
    return {
        "signed": signed,
        "docmdp": docmdp,
        "encrypted": encrypted,
        "needs_pass": False,
        "permissions": permissions,
    }


def inspect(doc: pymupdf.Document | str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect digital signatures, DocMDP level, encryption, and permissions of a PDF.

    Accepts an open `pymupdf.Document` (not closed by this call) or a filesystem path.
    """
    if isinstance(doc, pymupdf.Document):
        return _inspect_document(doc)
    with pymupdf.open(os.fspath(doc)) as opened:
        return _inspect_document(opened)


def _as_info(doc_or_info: pymupdf.Document | str | os.PathLike[str] | dict[str, Any]) -> dict[str, Any]:
    if isinstance(doc_or_info, dict) and "permissions" in doc_or_info and "needs_pass" in doc_or_info:
        return doc_or_info
    return inspect(doc_or_info)  # type: ignore[arg-type]


def check(
    doc_or_info: pymupdf.Document | str | os.PathLike[str] | dict[str, Any],
    operation: str,
    *,
    incremental: bool = True,
) -> PolicyDecision:
    """Evaluate whether `operation` is permitted under the document's security policy."""
    if operation not in ALL_OPERATIONS:
        raise ValueError(f"unknown security operation: {operation!r}")

    info = _as_info(doc_or_info)
    if info["needs_pass"]:
        return PolicyDecision(
            allowed=False,
            operation=operation,
            reason_code=REASON_NEEDS_PASS,
            reason=REASON_MESSAGES[REASON_NEEDS_PASS],
        )

    is_signed = bool(info["signed"]) or info["docmdp"] is not None
    if is_signed:
        if not incremental:
            return PolicyDecision(
                allowed=False,
                operation=operation,
                reason_code=REASON_SIGNED_NON_INCREMENTAL,
                reason=REASON_MESSAGES[REASON_SIGNED_NON_INCREMENTAL],
            )
        docmdp = info["docmdp"]
        if docmdp == 1:
            return PolicyDecision(
                allowed=False,
                operation=operation,
                reason_code=REASON_SIGNED_DOCMDP_1,
                reason=REASON_MESSAGES[REASON_SIGNED_DOCMDP_1],
            )
        if docmdp == 2 and operation not in _DOCMDP2_ALLOWED:
            return PolicyDecision(
                allowed=False,
                operation=operation,
                reason_code=REASON_SIGNED_DOCMDP_2,
                reason=REASON_MESSAGES[REASON_SIGNED_DOCMDP_2],
            )
        if docmdp == 3 and operation not in _DOCMDP3_ALLOWED:
            return PolicyDecision(
                allowed=False,
                operation=operation,
                reason_code=REASON_SIGNED_DOCMDP_3,
                reason=REASON_MESSAGES[REASON_SIGNED_DOCMDP_3],
            )

    if info["encrypted"]:
        perms = info["permissions"]
        if not perms.get("modify", False):
            if operation in _MODIFY_REQUIRED_OPS:
                return PolicyDecision(
                    allowed=False,
                    operation=operation,
                    reason_code=REASON_PERM_NO_MODIFY,
                    reason=REASON_MESSAGES[REASON_PERM_NO_MODIFY],
                )
            if operation in (OP_FILL, OP_STAMP) and not (perms.get("fill_forms", False) or perms.get("annotate", False)):
                return PolicyDecision(
                    allowed=False,
                    operation=operation,
                    reason_code=REASON_PERM_NO_FILL_FORMS,
                    reason=REASON_MESSAGES[REASON_PERM_NO_FILL_FORMS],
                )
            if operation == OP_ANNOTATE and not perms.get("annotate", False):
                return PolicyDecision(
                    allowed=False,
                    operation=operation,
                    reason_code=REASON_PERM_NO_ANNOTATE,
                    reason=REASON_MESSAGES[REASON_PERM_NO_ANNOTATE],
                )

    warnings = (WARN_SIGNED_MESSAGE,) if is_signed else ()
    warning_codes = (WARN_SIGNED_CHANGED,) if is_signed else ()
    return PolicyDecision(
        allowed=True,
        operation=operation,
        warnings=warnings,
        warning_codes=warning_codes,
    )


def enforce(
    doc_or_info: pymupdf.Document | str | os.PathLike[str] | dict[str, Any],
    operation: str,
    *,
    incremental: bool = True,
) -> PolicyDecision:
    """Enforce policy for `operation`, raising `SecurityError` on refusal."""
    info = _as_info(doc_or_info)
    decision = check(info, operation, incremental=incremental)
    if not decision.allowed:
        raise SecurityError(
            decision.reason_code or REASON_PERM_NO_MODIFY,
            decision.reason,
            operation=operation,
            info=info,
        )
    return decision


def capabilities(
    doc_or_info: pymupdf.Document | str | os.PathLike[str] | dict[str, Any],
    *,
    incremental: bool = True,
) -> dict[str, Any]:
    """Return security inspection, document warnings, and per-operation policy decisions for UI callers."""
    info = _as_info(doc_or_info)
    is_signed = (bool(info["signed"]) or info["docmdp"] is not None) and not info["needs_pass"]
    return {
        "security": info,
        "warnings": [WARN_SIGNED_MESSAGE] if is_signed else [],
        "warning_codes": [WARN_SIGNED_CHANGED] if is_signed else [],
        "operations": {
            op: check(info, op, incremental=incremental).to_dict()
            for op in ALL_OPERATIONS
        },
    }
