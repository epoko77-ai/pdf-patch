"""Editable-region policy model, validation, and XMP embedding for agency mode.

An issuing agency defines which rectangular regions (unrotated page space) an applicant
may fill, along with field kinds, required flags, regex patterns, and max lengths.
The policy JSON is stored in PDF XMP metadata (`pdfpatch:Policy`) together with
`pdfpatch:PolicyBase`, the SHA-256 hex digest of the incremental revision bytes at the
moment the policy was embedded. Every subsequent edit must build incrementally on top
of that revision.
"""

from __future__ import annotations

import datetime as _dt
from decimal import Decimal
import hashlib
import json
import math
import numbers
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from xml.parsers import expat
from xml.sax.saxutils import escape

import pymupdf

from . import overlay, provenance
from .fields import Field, detect_fields, is_unit_token
from .geometry import page_box

POLICY_VERSION = 1
VALID_KINDS = ("text", "number", "date", "rrn", "checkbox")
NS = provenance.NS
_RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_XMP_NS = "adobe:ns:meta/"
MAX_XMP_BYTES = 1024 * 1024  # 1 MiB decompressed XMP limit

CHECK_TRUE_VALUES = frozenset({"v", "x", "o", "1", "y", "yes", "true", "✓", "✔", "체크", "예"})
CHECK_FALSE_VALUES = frozenset({"", "0", "n", "no", "false", "아니오", "미체크", "off"})

_NUMBER_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_DATE_SEP_RE = re.compile(r"^(\d{4})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})\s*\.?$")
_DATE_KR_RE = re.compile(r"^(\d{4})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일$")
_DATE_COMPACT_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_RRN_RE = re.compile(r"^(\d{2})(\d{2})(\d{2})-([0-9]{0,7})([*●•○xX]{0,7})$")
_FULL_RRN_SCAN_RE = re.compile(r"(?<!\d)(\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?:\s*-\s*|\s*)([1-8]\d{6})(?!\d)")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_DAYS_IN_MONTH = (0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

_RRN_KEYWORDS = ("주민등록번호", "주민번호", "외국인등록번호")
_DATE_KEYWORDS = ("생년월일", "년월일", "일자", "날짜", "신청일", "작성일", "발급일", "제출일")
_NUMBER_KEYWORDS = ("금액", "신청금액", "합계", "총액", "원", "수량", "인원")
_NUMERIC_UNIT_LABELS = frozenset({"년", "월", "일", "원", "시", "분"})


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_int(v: object) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _is_real(v: object) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def _jcs_number(v: float) -> str:
    """Serialize a finite IEEE-754 float per RFC 8785 §3.2.2.3 (ECMAScript Number::toString)."""
    if not math.isfinite(v):
        raise ValueError("non-finite number cannot be serialized in canonical JSON")
    if v == 0.0:
        return "0"
    sign = "-" if v < 0 else ""
    d = Decimal(repr(abs(v))).normalize()
    tup = d.as_tuple()
    digits = "".join(str(x) for x in tup.digits).rstrip("0") or "0"
    exp = int(tup.exponent) + len(tup.digits) - 1
    k = len(digits)
    n = exp + 1
    if k <= n <= 21:
        return sign + digits + ("0" * (n - k))
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + ("0" * (-n)) + digits
    e_sign = "+" if exp >= 0 else "-"
    if k == 1:
        return f"{sign}{digits}e{e_sign}{abs(exp)}"
    return f"{sign}{digits[0]}.{digits[1:]}e{e_sign}{abs(exp)}"


def _jcs_serialize(obj: object) -> str:
    """Serialize JSON value per RFC 8785 (JCS): UTF-16BE key sort, ES6 numbers, no whitespace."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, numbers.Integral):
        return str(int(obj))
    if isinstance(obj, numbers.Real):
        return _jcs_number(float(obj))
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_jcs_serialize(item) for item in obj) + "]"
    if isinstance(obj, dict):
        items = sorted(obj.items(), key=lambda kv: str(kv[0]).encode("utf-16-be"))
        return "{" + ",".join(f"{json.dumps(str(k), ensure_ascii=False)}:{_jcs_serialize(v)}" for k, v in items) + "}"
    raise TypeError(f"unsupported JCS type: {type(obj).__name__}")


def _strict_json_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"non-standard JSON constant {token!r} is forbidden")


@dataclass
class PolicyField:
    """One editable region allowed by an agency policy (unrotated page space, points)."""

    name: str
    page: int  # 1-based
    rect: list[float]  # [x0, y0, x1, y1] unrotated page space, points
    kind: str = "text"  # text | number | date | rrn | checkbox
    required: bool = False
    pattern: str | None = None
    max_len: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("field name must be a non-empty string")
        self.name = self.name.strip()

        if not _is_int(self.page) or int(self.page) < 1:
            raise ValueError(f"field {self.name!r}: page must be an integer >= 1")
        self.page = int(self.page)

        if not isinstance(self.rect, (list, tuple)) or len(self.rect) != 4:
            raise ValueError(f"field {self.name!r}: rect must be a 4-element list [x0, y0, x1, y1]")
        coords: list[float] = []
        for v in self.rect:
            if not _is_real(v) or not math.isfinite(float(v)):
                raise ValueError(f"field {self.name!r}: rect coordinates must be finite numbers")
            coords.append(float(v))
        if coords[0] >= coords[2] or coords[1] >= coords[3]:
            raise ValueError(f"field {self.name!r}: rect must satisfy x0 < x1 and y0 < y1")
        self.rect = coords

        if not isinstance(self.kind, str) or self.kind not in VALID_KINDS:
            raise ValueError(f"field {self.name!r}: invalid kind {self.kind!r} (expected one of {VALID_KINDS})")

        if not isinstance(self.required, bool):
            raise ValueError(f"field {self.name!r}: required must be a boolean")

        if self.pattern is not None:
            if not isinstance(self.pattern, str):
                raise ValueError(f"field {self.name!r}: pattern must be a string or None")
            if self.pattern == "":
                self.pattern = None
            else:
                try:
                    re.compile(self.pattern)
                except re.error as exc:
                    raise ValueError(f"field {self.name!r}: invalid regex pattern: {exc}") from exc

        if self.max_len is not None:
            if not _is_int(self.max_len) or int(self.max_len) < 1:
                raise ValueError(f"field {self.name!r}: max_len must be an integer >= 1 or None")
            self.max_len = int(self.max_len)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "page": self.page,
            "rect": list(self.rect),
            "kind": self.kind,
            "required": self.required,
            "pattern": self.pattern,
            "max_len": self.max_len,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PolicyField:
        if not isinstance(data, dict):
            raise ValueError("policy field entry must be a JSON object")
        for req_key in ("name", "page", "rect"):
            if req_key not in data:
                raise ValueError(f"policy field missing required key {req_key!r}")
        return cls(
            name=data["name"],
            page=data["page"],
            rect=data["rect"],
            kind=data.get("kind", "text"),
            required=data.get("required", False),
            pattern=data.get("pattern"),
            max_len=data.get("max_len"),
        )


@dataclass
class Policy:
    """Editable-region policy embedded in an agency-issued PDF."""

    version: int = POLICY_VERSION
    issuer: str = ""
    created: str = ""
    fields: list[PolicyField] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not _is_int(self.version) or int(self.version) != POLICY_VERSION:
            raise ValueError(f"unsupported policy version {self.version!r} (expected {POLICY_VERSION})")
        self.version = int(self.version)

        if not isinstance(self.issuer, str):
            raise ValueError("policy issuer must be a string")

        if not isinstance(self.created, str):
            raise ValueError("policy created timestamp must be a string")
        if not self.created:
            self.created = _utc_now()

        if not isinstance(self.fields, list):
            raise ValueError("policy fields must be a list")
        normalized: list[PolicyField] = []
        seen: set[str] = set()
        for item in self.fields:
            pf = item if isinstance(item, PolicyField) else PolicyField.from_dict(item)
            if pf.name in seen:
                raise ValueError(f"duplicate policy field name {pf.name!r}")
            seen.add(pf.name)
            normalized.append(pf)
        self.fields = normalized

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "issuer": self.issuer,
            "created": self.created,
            "fields": [f.to_dict() for f in self.fields],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def canonical_json(self) -> str:
        """Deterministic RFC 8785 JCS JSON used for XMP storage and exact equality checks."""
        return _jcs_serialize(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict) -> Policy:
        if not isinstance(data, dict):
            raise ValueError("policy must be a JSON object")
        if "version" not in data:
            raise ValueError("policy missing required key 'version'")
        if "fields" not in data:
            raise ValueError("policy missing required key 'fields'")
        created = data.get("created", "")
        if not isinstance(created, str):
            raise ValueError("policy 'created' must be a string")
        return cls(
            version=data["version"],
            issuer=data.get("issuer", ""),
            created=created,
            fields=data["fields"],
        )

    @classmethod
    def from_json(cls, raw: str) -> Policy:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("policy JSON must be a non-empty string")
        try:
            data = json.loads(raw, object_pairs_hook=_strict_json_pairs, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"invalid policy JSON: {exc}") from exc
        return cls.from_dict(data)

    def save_json(self, path: str | os.PathLike) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json(indent=2))
            fh.write("\n")

    @classmethod
    def load_json(cls, path: str | os.PathLike) -> Policy:
        with open(path, encoding="utf-8-sig") as fh:
            return cls.from_json(fh.read())


# ------------------------------------------------------------------ kind & name inference
def _unique_name(base: str, used: set[str]) -> str:
    name = base
    idx = 1
    while name in used:
        idx += 1
        name = f"{base} ({idx})"
    used.add(name)
    return name


def _infer_name(label: str, context: str, fid: str, page: int, idx: int, used: set[str]) -> str:
    lab = " ".join((label or "").split())
    ctx = " ".join((context or "").split())
    if ctx and ctx != lab and (is_unit_token(lab) or lab in used):
        base = f"{ctx} {lab}".strip()
    else:
        base = lab or ctx or (fid or "").strip() or f"p{page}-f{idx:02d}"
    return _unique_name(base, used)


def _infer_kind(raw_kind: str | None, label: str = "", context: str = "") -> str:
    if raw_kind in VALID_KINDS:
        return str(raw_kind)
    if raw_kind == "checkbox":
        return "checkbox"
    lab = (label or "").replace(" ", "")
    ctx = (context or "").replace(" ", "")
    combined = f"{ctx}{lab}"
    if any(k in combined for k in _RRN_KEYWORDS):
        return "rrn"
    if any(k in combined for k in _DATE_KEYWORDS):
        return "date"
    if lab in _NUMERIC_UNIT_LABELS or any(k in combined for k in _NUMBER_KEYWORDS):
        return "number"
    return "text"


def _validate_fields_on_doc(doc: pymupdf.Document, pfields: list[PolicyField]) -> None:
    for pf in pfields:
        if not 1 <= pf.page <= doc.page_count:
            raise ValueError(f"field {pf.name!r}: page {pf.page} out of range (1..{doc.page_count})")
        box = page_box(doc[pf.page - 1])
        r = pymupdf.Rect(pf.rect)
        if (r & box).is_empty:
            raise ValueError(f"field {pf.name!r}: rect {pf.rect} lies outside page {pf.page} bounds {list(box)}")


def create_from_fields(
    doc_path: str | os.PathLike,
    fields: Iterable[Field | PolicyField | dict] | None,
    issuer: str = "",
    *,
    ocr: bool = False,
    created: str = "",
) -> Policy:
    """Build and validate a `Policy` for `doc_path` from detected fields, dicts, or `PolicyField`s.

    When `fields` is `None`, fields are auto-detected across all pages of `doc_path`.
    """
    with pymupdf.open(doc_path) as doc:
        if fields is None:
            raw_fields: list[Field | PolicyField | dict] = [
                f for pno in range(doc.page_count) for f in detect_fields(doc, pno, ocr=ocr)
            ]
        else:
            raw_fields = list(fields)

        used: set[str] = set()
        pfields: list[PolicyField] = []
        for idx, item in enumerate(raw_fields, start=1):
            if isinstance(item, PolicyField):
                if item.name in used:
                    raise ValueError(f"duplicate policy field name {item.name!r}")
                used.add(item.name)
                pfields.append(item)
            elif isinstance(item, Field):
                name = _infer_name(item.label, item.context, item.id, item.page, idx, used)
                kind = _infer_kind(item.kind, item.label, item.context)
                rect = [round(float(v), 2) for v in item.rect]
                pfields.append(PolicyField(name=name, page=item.page, rect=rect, kind=kind))
            elif isinstance(item, dict):
                if "name" in item:
                    raw_kind = item.get("kind", "text")
                    if raw_kind in ("cell", "gap", "underline", "free"):
                        kind = _infer_kind(raw_kind, str(item["name"]), str(item.get("context", "")))
                    else:
                        kind = raw_kind
                    pf = PolicyField(
                        name=item["name"],
                        page=item.get("page", 1),
                        rect=item["rect"],
                        kind=kind,
                        required=item.get("required", False),
                        pattern=item.get("pattern"),
                        max_len=item.get("max_len"),
                    )
                    if pf.name in used:
                        raise ValueError(f"duplicate policy field name {pf.name!r}")
                    used.add(pf.name)
                    pfields.append(pf)
                else:
                    if "rect" not in item:
                        raise ValueError(f"field entry #{idx} missing 'rect'")
                    page = item.get("page", 1)
                    label = str(item.get("label", ""))
                    context = str(item.get("context", ""))
                    fid = str(item.get("id", ""))
                    name = _infer_name(label, context, fid, int(page), idx, used)
                    kind = _infer_kind(item.get("kind"), label, context)
                    rect = [round(float(v), 2) for v in item["rect"]]
                    pfields.append(
                        PolicyField(
                            name=name,
                            page=page,
                            rect=rect,
                            kind=kind,
                            required=item.get("required", False),
                            pattern=item.get("pattern"),
                            max_len=item.get("max_len"),
                        )
                    )
            else:
                raise ValueError(f"unsupported field specification: {type(item).__name__}")

        _validate_fields_on_doc(doc, pfields)
    return Policy(version=POLICY_VERSION, issuer=issuer, created=created or _utc_now(), fields=pfields)


# ------------------------------------------------------------------ value validation (privacy-safe)
def _valid_date(val: str) -> bool:
    for rx in (_DATE_SEP_RE, _DATE_KR_RE, _DATE_COMPACT_RE):
        m = rx.fullmatch(val)
        if m:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            try:
                _dt.date(y, mo, d)
            except ValueError:
                return False
            return True
    return False


def _valid_rrn(val: str) -> bool:
    m = _RRN_RE.fullmatch(val)
    if not m:
        return False
    mo, d = int(m.group(2)), int(m.group(3))
    digits_back, mask_back = m.group(4), m.group(5)
    if len(digits_back) + len(mask_back) != 7:
        return False
    if not (1 <= mo <= 12):
        return False
    if not (1 <= d <= _DAYS_IN_MONTH[mo]):
        return False
    return True


def contains_full_rrn(val: str) -> bool:
    """Return True if `val` contains an unmasked 13-digit Korean RRN (YYMMDD-[1-8]XXXXXX).

    Privacy-safe: returns only a boolean, never returns or logs the matched digits.
    """
    if not val:
        return False
    for m in _FULL_RRN_SCAN_RE.finditer(val):
        mo, d = int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= _DAYS_IN_MONTH[mo]:
            return True
    return False


def _valid_number(val: str) -> bool:
    return bool(_NUMBER_RE.fullmatch(val))


def is_checkbox_checked(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in CHECK_TRUE_VALUES


def validate_value(pf: PolicyField, raw_value: object) -> list[dict]:
    """Validate a single field's value against `pf`. Never includes the value in error messages."""
    errors: list[dict] = []
    val = "" if raw_value is None else str(raw_value).strip()

    if pf.kind == "checkbox":
        low = val.lower()
        if low not in CHECK_TRUE_VALUES and low not in CHECK_FALSE_VALUES:
            errors.append({
                "field": pf.name,
                "code": "kind",
                "message": f"field {pf.name!r} has invalid checkbox state",
            })
            return errors
        if pf.required and low not in CHECK_TRUE_VALUES:
            errors.append({
                "field": pf.name,
                "code": "required",
                "message": f"required checkbox {pf.name!r} is not checked",
            })
        return errors

    if not val:
        if pf.required:
            errors.append({
                "field": pf.name,
                "code": "required",
                "message": f"required field {pf.name!r} is empty",
            })
        return errors

    if pf.max_len is not None and len(val) > pf.max_len:
        errors.append({
            "field": pf.name,
            "code": "max_len",
            "message": f"field {pf.name!r} exceeds maximum length ({pf.max_len})",
        })

    if pf.kind == "number" and not _valid_number(val):
        errors.append({
            "field": pf.name,
            "code": "kind",
            "message": f"field {pf.name!r} does not match kind 'number'",
        })
    elif pf.kind == "date" and not _valid_date(val):
        errors.append({
            "field": pf.name,
            "code": "kind",
            "message": f"field {pf.name!r} does not match kind 'date'",
        })
    elif pf.kind == "rrn" and not _valid_rrn(val):
        errors.append({
            "field": pf.name,
            "code": "kind",
            "message": f"field {pf.name!r} does not match kind 'rrn'",
        })

    if pf.pattern is not None and re.fullmatch(pf.pattern, val) is None:
        errors.append({
            "field": pf.name,
            "code": "pattern",
            "message": f"field {pf.name!r} does not match required pattern",
        })

    return errors


def validate_values(policy: Policy, values: dict[str, object]) -> list[dict]:
    """Validate `{field_name: value}` against `policy`.

    Returns a list of violation dicts (`{field, code, message}`). Field values are
    never included in the returned messages (privacy).
    """
    if not isinstance(values, dict):
        raise ValueError("values must be a dict mapping field names to values")
    known = {pf.name for pf in policy.fields}
    errors: list[dict] = []
    for key in values:
        if key not in known:
            errors.append({
                "field": str(key),
                "code": "unknown_field",
                "message": f"field {key!r} is not allowed by policy",
            })
    for pf in policy.fields:
        errors.extend(validate_value(pf, values.get(pf.name)))
    return errors


# ------------------------------------------------------------------ XMP metadata helpers
def _parse_xmp_root(xmp: str) -> ET.Element | None:
    if not xmp or not xmp.strip():
        return None
    raw_bytes = xmp.encode("utf-8")
    if len(raw_bytes) > MAX_XMP_BYTES:
        raise ValueError(f"XMP metadata exceeds maximum size ({MAX_XMP_BYTES} bytes)")
    cleaned = xmp.strip("\x00 \t\r\n")
    if not cleaned:
        return None
    cleaned_bytes = cleaned.encode("utf-8")
    if len(cleaned_bytes) > MAX_XMP_BYTES:
        raise ValueError(f"XMP metadata exceeds maximum size ({MAX_XMP_BYTES} bytes)")

    def _forbid_dtd(*_args: object, **_kwargs: object) -> None:
        raise ValueError("XML DTD and entity declarations are forbidden in XMP metadata")

    ep = expat.ParserCreate()
    ep.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    ep.StartDoctypeDeclHandler = _forbid_dtd
    ep.EntityDeclHandler = _forbid_dtd
    ep.UnparsedEntityDeclHandler = _forbid_dtd
    ep.ExternalEntityRefHandler = _forbid_dtd
    ep.NotationDeclHandler = _forbid_dtd
    try:
        ep.Parse(cleaned_bytes, True)
    except expat.ExpatError as exc:
        raise ET.ParseError(str(exc)) from exc
    return ET.fromstring(cleaned)


def read_catalog_xmp(doc: pymupdf.Document) -> str:
    """Read XMP strictly from the PDF Catalog `/Metadata` stream (enforcing 1 MiB cap)."""
    cat = doc.pdf_catalog()
    if not cat or cat <= 0:
        return ""
    mt, mv = doc.xref_get_key(cat, "Metadata")
    if mt == "null":
        return ""
    if mt != "xref":
        raise ValueError("Catalog /Metadata must be an indirect stream reference")
    mx = int(mv.split()[0])
    if not doc.xref_is_stream(mx):
        raise ValueError("Catalog /Metadata target is not a PDF stream")
    raw = doc.xref_stream(mx)
    if len(raw) > MAX_XMP_BYTES:
        raise ValueError(f"Catalog /Metadata stream exceeds maximum size ({MAX_XMP_BYTES} bytes)")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Catalog /Metadata is not valid UTF-8: {exc}") from exc


def parse_xmp(xmp: str) -> dict:
    """Extract all `pdfpatch:Policy`, `pdfpatch:PolicyBase`, and `pdfpatch:Log` entries from XMP."""
    result: dict = {
        "policies": [],
        "policy_bases": [],
        "logs": [],
        "parse_error": None,
    }
    if not xmp or not xmp.strip():
        return result
    try:
        root = _parse_xmp_root(xmp)
    except (ET.ParseError, ValueError) as exc:
        result["parse_error"] = str(exc)
        return result
    if root is None:
        return result

    pol_tag = f"{{{NS}}}Policy"
    base_tag = f"{{{NS}}}PolicyBase"
    log_tag = f"{{{NS}}}Log"
    li_tag = f"{{{_RDF_NS}}}li"

    for elem in root.iter():
        if elem.tag == pol_tag:
            result["policies"].append(elem.text or "")
        elif pol_tag in elem.attrib:
            result["policies"].append(elem.attrib[pol_tag])
        if elem.tag == base_tag:
            result["policy_bases"].append((elem.text or "").strip())
        elif base_tag in elem.attrib:
            result["policy_bases"].append(elem.attrib[base_tag].strip())
        if elem.tag == log_tag:
            for li in elem.iter(li_tag):
                entry: dict = {}
                for child in li:
                    key = child.tag.split("}", 1)[-1]
                    entry[key] = (child.text or "").strip()
                if "page" in entry and "rect" in entry:
                    try:
                        page_no = int(entry["page"])
                        rect_vals = [float(v) for v in entry["rect"].split()]
                        if len(rect_vals) == 4:
                            result["logs"].append({
                                "when": entry.get("when", ""),
                                "page": page_no,
                                "rect": rect_vals,
                                "mode": entry.get("mode", ""),
                                "tool": entry.get("tool", ""),
                            })
                    except ValueError:
                        result["logs"].append({
                            "when": entry.get("when", ""),
                            "page": -1,
                            "rect": [],
                            "mode": entry.get("mode", ""),
                            "tool": entry.get("tool", ""),
                            "malformed": True,
                        })
    return result


def _append_xmp_description(existing: str, body_xml: str) -> str:
    desc = f'<rdf:Description rdf:about="" xmlns:pdfpatch="{NS}">{body_xml}</rdf:Description>'
    if existing and "</rdf:RDF>" in existing:
        i = existing.rindex("</rdf:RDF>")
        return existing[:i] + desc + existing[i:]
    return (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        f'<x:xmpmeta xmlns:x="{_XMP_NS}"><rdf:RDF xmlns:rdf="{_RDF_NS}">'
        f"{desc}</rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
    )


def embed(src: str | os.PathLike, dst: str | os.PathLike, policy: Policy) -> dict:
    """Embed `policy` into `src` and save incrementally to `dst`.

    Writes two minimal incremental revisions on top of `src`:
      1. Appends `pdfpatch:Policy` (canonical JSON) to XMP. The SHA-256 of the resulting
         file bytes becomes `pdfpatch:PolicyBase`, cryptographically anchoring both the
         original document pages and the embedded policy JSON.
      2. Appends `pdfpatch:PolicyBase` to XMP.

    The original file bytes of `src` remain an exact prefix of `dst`.
    """
    if not isinstance(policy, Policy):
        raise ValueError("policy must be a Policy instance")

    src_str, dst_str = str(src), str(dst)
    with pymupdf.open(src_str) as check_doc:
        _validate_fields_on_doc(check_doc, policy.fields)
        existing_meta = parse_xmp(read_catalog_xmp(check_doc))
        if existing_meta["policies"] or existing_meta["policy_bases"]:
            raise ValueError("source PDF already contains an embedded pdfpatch:Policy")

    pol_json = policy.canonical_json()
    pol_xml = f"<pdfpatch:Policy>{escape(pol_json)}</pdfpatch:Policy>"

    # Revision 1: embed pdfpatch:Policy on top of src.
    with overlay.open_copy(src_str, dst_str) as doc:
        xmp1 = _append_xmp_description(read_catalog_xmp(doc), pol_xml)
        doc.set_xml_metadata(xmp1)
        overlay.save_incremental(doc)

    # Hash the policy revision bytes (the base every subsequent edit must build on).
    policy_base = hashlib.sha256(Path(dst_str).read_bytes()).hexdigest()
    base_xml = f"<pdfpatch:PolicyBase>{policy_base}</pdfpatch:PolicyBase>"

    # Revision 2: anchor PolicyBase in XMP.
    with pymupdf.open(dst_str) as doc:
        xmp2 = _append_xmp_description(read_catalog_xmp(doc), base_xml)
        doc.set_xml_metadata(xmp2)
        overlay.save_incremental(doc)

    return {
        "output": dst_str,
        "issuer": policy.issuer,
        "created": policy.created,
        "fields": len(policy.fields),
        "policy_base": policy_base,
    }


def read_from_xmp(xmp: str) -> Policy | None:
    """Parse `pdfpatch:Policy` from an XMP metadata string. Returns `None` if absent."""
    meta = parse_xmp(xmp)
    if meta["parse_error"]:
        raise ValueError(f"malformed XMP metadata: {meta['parse_error']}")
    policies = meta["policies"]
    if not policies:
        return None
    if len(policies) > 1:
        raise ValueError("multiple pdfpatch:Policy entries found in XMP")
    return Policy.from_json(policies[0])


def read_policy_base_from_xmp(xmp: str) -> str | None:
    """Return `pdfpatch:PolicyBase` hex digest from XMP, or `None` if absent."""
    meta = parse_xmp(xmp)
    if meta["parse_error"]:
        raise ValueError(f"malformed XMP metadata: {meta['parse_error']}")
    bases = meta["policy_bases"]
    if not bases:
        return None
    if len(bases) > 1:
        raise ValueError("multiple pdfpatch:PolicyBase entries found in XMP")
    digest = bases[0].lower()
    if not _SHA256_RE.fullmatch(digest):
        raise ValueError("invalid pdfpatch:PolicyBase digest")
    return digest


def read(path: str | os.PathLike) -> Policy | None:
    """Read the embedded `Policy` from a PDF file, or return `None` if none is present."""
    with pymupdf.open(str(path)) as doc:
        return read_from_xmp(read_catalog_xmp(doc))


def read_policy_base(path: str | os.PathLike) -> str | None:
    """Read the embedded `pdfpatch:PolicyBase` SHA-256 hex digest from a PDF file."""
    with pymupdf.open(str(path)) as doc:
        return read_policy_base_from_xmp(read_catalog_xmp(doc))
