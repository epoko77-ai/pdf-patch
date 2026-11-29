"""Verify a submitted PDF against its embedded (or reference) agency policy.

Checks performed:
  1. Strict incremental revision integrity: walks the PDF xref/trailer `/Prev` chain
     (classic xref tables and `/Type /XRef` streams), rejects unreferenced gaps /
     shadowed revisions, duplicate dictionary keys, hybrid `/XRefStm` conflicts,
     unparsable or auto-repaired revisions, policy rewriting/re-anchoring, and
     excessive post-policy revision counts (configurable, default 2).
  2. Active-content & object allow-list audit: inspects every new or changed object
     (including objects inside `/ObjStm` and trailers) after the policy revision and
     rejects non-allow-listed object types/subtypes, active actions/scripts/external
     file specs/XFA/attachments/encryption, annotation/widget flag & appearance tricks
     (`/F`, `/AP/R`, `/AP/D`, `/RV`, `/NeedAppearances true`, `/OC`), disallowed
     ExtGState settings (overprint, non-normal blend mode, soft-mask, alpha < 1),
     `/Separation`/`/DeviceN` colorspaces, `0 w` hairlines, and `3 Tr` invisible text
     over newly drawn visible paths.
  3. Dual pixel & native-image verification: renders every page of the policy revision
     and final file at 2x zoom in BOTH screen (View) and print-intent (Print flags +
     OCG print state) passes with strict tolerance 0 outside allowed field rects (for
     DCTDecode images, allowed rects are expanded outward to the JPEG's own SOF MCU grid
     computed directly from the base image header, never from the file's log), plus
     native-resolution decoded pixel verification for any re-encoded page image
     (flagging lossy background re-encoding outside allowed/MCU-expanded rects).
  4. Provenance log audit: ensures pre-policy `pdfpatch:Log` entries are intact and
     every post-policy entry lies inside an allowed field rect.
  5. Field completion, visual agreement, and history audit: requires an extractable
     value (AcroForm `/V` or text) passing `validate_value` for required fields
     (ink-only fails as `"unverifiable value"`), confirms hidden `3 Tr` text against
     visibly drawn content via local OCR when available (else flags
     `"value not visually confirmable"`), and audits EVERY intermediate post-policy
     revision for invalid values or leftover personal data (e.g. full 13-digit RRN).

Privacy invariant: field values are NEVER printed, logged, or stored in the report.
"""

from __future__ import annotations

import base64
import hashlib
import math
import os
import re
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from PIL import Image
from pymupdf import mupdf

from . import ocr as ocr_mod
from . import overlay
from . import policy as pol_mod
from .geometry import PixelRect, Placement, page_box, placements, rect_from_displayed, rect_to_displayed
from .policy import Policy, PolicyField

_LOSSY_FILTERS = frozenset({"DCTDecode", "JPXDecode"})
_UNCHECKED_WIDGET_VALUES = frozenset({"", "off", "false", "0", "no"})
_MAX_PARSE_DEPTH = 64
_MAX_STREAM_DECOMPRESS = 64 * 1024 * 1024  # 64 MiB safety cap per stream

_WS_BYTES = frozenset(b" \t\r\n\x0c\x00")
_DELIM_BYTES = frozenset(b"()<>[]{}/%")
_HEX_BYTES = frozenset(b"0123456789abcdefABCDEF")

# Active-content keys and values forbidden in any new/changed post-policy object.
_FORBIDDEN_KEYS = frozenset({
    "/URI",
    "/GoToR",
    "/GoToE",
    "/Launch",
    "/JS",
    "/JavaScript",
    "/SubmitForm",
    "/ImportData",
    "/ResetForm",
    "/SetOCGState",
    "/Rendition",
    "/AA",
    "/OpenAction",
    "/XFA",
    "/RichMedia",
    "/EmbeddedFiles",
    "/AF",
    "/FileAttachment",
    "/Movie",
    "/Sound",
    "/Screen",
    "/3D",
    "/Encrypt",
    "/Ref",
    "/Filespec",
    "/RichMediaContent",
    "/RichMediaSettings",
    "/U3D",
    "/PRC",
    "/Named",
    "/Hide",
    "/GoTo3DView",
    "/RichMediaExecute",
    "/URLS",
    "/Renditions",
    "/AlternatePresentations",
    "/UF",
    "/DOS",
    "/Mac",
    "/Unix",
    "/EF",
    "/RF",
})

_FORBIDDEN_ACTION_S = frozenset({
    "/URI",
    "/GoToR",
    "/GoToE",
    "/Launch",
    "/JS",
    "/JavaScript",
    "/SubmitForm",
    "/ImportData",
    "/ResetForm",
    "/SetOCGState",
    "/Rendition",
    "/Movie",
    "/Sound",
    "/Named",
    "/Hide",
    "/GoTo3DView",
    "/RichMediaExecute",
})

_FORBIDDEN_SUBTYPES = frozenset({
    "/PS",
    "/FileAttachment",
    "/Movie",
    "/Sound",
    "/Screen",
    "/3D",
    "/RichMedia",
    "/Link",
    "/U3D",
    "/PRC",
    "/Type3",
})

_FORBIDDEN_TYPES = frozenset({
    "/Action",
    "/Filespec",
    "/EmbeddedFile",
    "/Rendition",
    "/MediaClip",
    "/3D",
    "/3DStream",
    "/RichMediaContent",
    "/OCG",
    "/OCMD",
    "/Sig",
})

_ALLOWED_OBJECT_TYPES = frozenset({
    "/Page",
    "/Pages",
    "/Catalog",
    "/Metadata",
    "/XObject",
    "/Font",
    "/FontDescriptor",
    "/Encoding",
    "/Annot",
    "/ExtGState",
    "/Info",
})

_ALLOWED_XOBJECT_SUBTYPES = frozenset({"/Image", "/Form"})
_ALLOWED_FONT_SUBTYPES = frozenset({
    "/Type0",
    "/Type1",
    "/TrueType",
    "/CIDFontType0",
    "/CIDFontType2",
    "/MMType1",
})
_ALLOWED_SUBTYPES = frozenset({
    "/Image",
    "/Form",
    "/Type0",
    "/Type1",
    "/TrueType",
    "/CIDFontType0",
    "/CIDFontType2",
    "/MMType1",
    "/Type1C",
    "/CIDFontType0C",
    "/OpenType",
    "/XML",
    "/Widget",
})
_JPEG_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3,
    0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB,
    0xCD, 0xCE, 0xCF,
})
_JPEG_STANDALONE_MARKERS = frozenset({0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9})
_PATH_PAINT_OPS = frozenset({"S", "s", "f", "F", "f*", "B", "B*", "b", "b*"})
_DISALLOWED_CS_NAMES = frozenset({"/Separation", "/DeviceN"})

# Annotation /F bit masks (PDF 1.7 Table 165, 1-based bit positions).
_ANNOT_FLAG_INVISIBLE = 1 << 0
_ANNOT_FLAG_HIDDEN = 1 << 1
_ANNOT_FLAG_PRINT = 1 << 2
_ANNOT_FLAG_NOVIEW = 1 << 5
_ANNOT_FLAG_TOGGLE_NOVIEW = 1 << 8
_ANNOT_FORBIDDEN_MASK = _ANNOT_FLAG_INVISIBLE | _ANNOT_FLAG_HIDDEN | _ANNOT_FLAG_NOVIEW | _ANNOT_FLAG_TOGGLE_NOVIEW


# ------------------------------------------------------------------ strict pure-Python PDF parser
class _PdfParseError(ValueError):
    pass


@dataclass(frozen=True)
class _PdfName:
    name: str  # always starts with '/'


@dataclass(frozen=True)
class _PdfStr:
    data: bytes


@dataclass(frozen=True)
class _PdfRef:
    obj_num: int
    gen: int


@dataclass(frozen=True)
class _PdfKeyword:
    word: str


@dataclass
class _PdfDict:
    items: dict[str, Any] = field(default_factory=dict)
    duplicate_keys: list[str] = field(default_factory=list)

    def get(self, key: str, default: Any = None) -> Any:
        return self.items.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.items


@dataclass
class _XrefEntry:
    obj_num: int
    kind: int  # 0=free, 1=uncompressed(offset, gen), 2=compressed(objstm, index)
    field2: int
    field3: int


@dataclass
class _ParsedObject:
    obj_num: int
    gen: int
    offset: int
    end_offset: int
    value: Any
    has_stream: bool = False
    stream_start: int = 0
    stream_end: int = 0
    duplicate_keys: list[str] = field(default_factory=list)
    from_objstm: int | None = None


@dataclass
class _Revision:
    index: int
    xref_offset: int
    startxref_value: int
    eof_offset: int
    section_end: int
    open_end: int
    candidate_ends: list[int]
    candidate_hashes: dict[int, str]
    trailer: _PdfDict
    entries: dict[int, _XrefEntry]
    is_xref_stream: bool = False
    has_xref_stm: bool = False
    xref_stm_offset: int | None = None
    xref_stm_obj_num: int | None = None
    xref_stm_entries: dict[int, _XrefEntry] = field(default_factory=dict)
    objects: list[_ParsedObject] = field(default_factory=list)
    meta: dict | None = None
    readable: bool = True
    parse_error: str | None = None
    repaired: bool = False


def _decode_pdf_name(raw_name: bytes) -> str:
    """Decode a PDF Name token (without leading '/') resolving `#XX` hex escapes."""
    out = bytearray()
    i, n = 0, len(raw_name)
    while i < n:
        b = raw_name[i]
        if b == 0x23:  # '#'
            if i + 2 >= n or raw_name[i + 1] not in _HEX_BYTES or raw_name[i + 2] not in _HEX_BYTES:
                raise _PdfParseError("invalid #XX hex escape in PDF name")
            out.append(int(raw_name[i + 1 : i + 3], 16))
            i += 3
        else:
            out.append(b)
            i += 1
    return "/" + out.decode("latin-1")


class _PdfParser:
    """Strict byte-level PDF syntax parser (detects duplicate dict keys & decodes name escapes)."""

    def __init__(self, data: bytes, pos: int = 0, end: int | None = None) -> None:
        self.data = data
        self.pos = pos
        self.end = len(data) if end is None else end

    def skip_ws_and_comments(self, *, reject_eof_comment: bool = False) -> bool:
        """Advance past PDF whitespace and `%...` comments. Returns True if `%%EOF` was seen."""
        data = self.data
        end = self.end
        pos = self.pos
        saw_eof = False
        while pos < end:
            b = data[pos]
            if b in _WS_BYTES:
                pos += 1
            elif b == 0x25:  # '%'
                cstart = pos
                pos += 1
                while pos < end and data[pos] not in (0x0A, 0x0D):
                    pos += 1
                comment = data[cstart:pos].strip()
                if comment == b"%%EOF":
                    saw_eof = True
                    if reject_eof_comment:
                        self.pos = pos
                        return True
            else:
                break
        self.pos = pos
        return saw_eof

    def _read_literal_string(self) -> _PdfStr:
        data = self.data
        end = self.end
        pos = self.pos + 1  # skip '('
        depth = 1
        out = bytearray()
        esc_map = {
            ord("n"): 10,
            ord("r"): 13,
            ord("t"): 9,
            ord("b"): 8,
            ord("f"): 12,
            ord("("): 40,
            ord(")"): 41,
            ord("\\"): 92,
        }
        while pos < end and depth > 0:
            b = data[pos]
            if b == 0x5C:  # '\\'
                pos += 1
                if pos >= end:
                    raise _PdfParseError("unterminated escape in PDF literal string")
                nxt = data[pos]
                if nxt in (0x0D, 0x0A):
                    pos += 1
                    if nxt == 0x0D and pos < end and data[pos] == 0x0A:
                        pos += 1
                elif nxt in esc_map:
                    out.append(esc_map[nxt])
                    pos += 1
                elif 0x30 <= nxt <= 0x37:
                    j = pos
                    while j < min(pos + 3, end) and 0x30 <= data[j] <= 0x37:
                        j += 1
                    out.append(int(data[pos:j], 8) & 0xFF)
                    pos = j
                else:
                    out.append(nxt)
                    pos += 1
            elif b == 0x28:  # '('
                depth += 1
                out.append(b)
                pos += 1
            elif b == 0x29:  # ')'
                depth -= 1
                if depth > 0:
                    out.append(b)
                pos += 1
            else:
                out.append(b)
                pos += 1
        if depth != 0:
            raise _PdfParseError("unterminated PDF literal string")
        self.pos = pos
        return _PdfStr(bytes(out))

    def _read_hex_string(self) -> _PdfStr:
        data = self.data
        end = self.end
        pos = self.pos + 1  # skip '<'
        buf = bytearray()
        while pos < end:
            b = data[pos]
            if b == 0x3E:  # '>'
                self.pos = pos + 1
                if len(buf) % 2:
                    buf.append(ord("0"))
                return _PdfStr(bytes.fromhex(buf.decode("ascii")))
            if b in _WS_BYTES:
                pos += 1
                continue
            if b not in _HEX_BYTES:
                raise _PdfParseError("invalid hex digit in PDF hex string")
            buf.append(b)
            pos += 1
        raise _PdfParseError("unterminated PDF hex string")

    def _read_name(self) -> _PdfName:
        data = self.data
        end = self.end
        pos = self.pos + 1  # skip '/'
        start = pos
        while pos < end and data[pos] not in _WS_BYTES and data[pos] not in _DELIM_BYTES:
            pos += 1
        self.pos = pos
        return _PdfName(_decode_pdf_name(data[start:pos]))

    def read_keyword(self) -> str:
        self.skip_ws_and_comments()
        data = self.data
        end = self.end
        start = self.pos
        while self.pos < end and data[self.pos] not in _WS_BYTES and data[self.pos] not in _DELIM_BYTES:
            self.pos += 1
        if self.pos == start:
            raise _PdfParseError(f"expected keyword at offset {start}")
        return data[start : self.pos].decode("latin-1")

    def read_value(self, depth: int = 0) -> Any:
        if depth > _MAX_PARSE_DEPTH:
            raise _PdfParseError("PDF object nesting exceeds maximum depth")
        self.skip_ws_and_comments()
        if self.pos >= self.end:
            raise _PdfParseError("unexpected EOF while reading PDF value")
        data = self.data
        b = data[self.pos]
        if b == 0x3C:  # '<'
            if self.pos + 1 < self.end and data[self.pos + 1] == 0x3C:
                return self._read_dict(depth + 1)
            return self._read_hex_string()
        if b == 0x5B:  # '['
            return self._read_array(depth + 1)
        if b == 0x28:  # '('
            return self._read_literal_string()
        if b == 0x2F:  # '/'
            return self._read_name()
        if b in (0x3E, 0x5D, 0x29):  # '>', ']', ')'
            raise _PdfParseError(f"unexpected delimiter {chr(b)!r} at offset {self.pos}")

        # Regular token (number, bool, null, keyword, or indirect reference N G R).
        start = self.pos
        while self.pos < self.end and data[self.pos] not in _WS_BYTES and data[self.pos] not in _DELIM_BYTES:
            self.pos += 1
        tok = data[start : self.pos].decode("latin-1")
        if tok == "true":
            return True
        if tok == "false":
            return False
        if tok == "null":
            return None
        # Check integer and possible indirect reference `N G R`.
        if re.fullmatch(r"[+-]?\d+", tok):
            ival = int(tok)
            if ival >= 0 and tok[0] not in "+-":
                saved = self.pos
                try:
                    self.skip_ws_and_comments()
                    gstart = self.pos
                    while self.pos < self.end and data[self.pos] not in _WS_BYTES and data[self.pos] not in _DELIM_BYTES:
                        self.pos += 1
                    gtok = data[gstart : self.pos].decode("latin-1")
                    if gtok.isdigit():
                        self.skip_ws_and_comments()
                        rstart = self.pos
                        while self.pos < self.end and data[self.pos] not in _WS_BYTES and data[self.pos] not in _DELIM_BYTES:
                            self.pos += 1
                        rtok = data[rstart : self.pos].decode("latin-1")
                        if rtok == "R":
                            return _PdfRef(ival, int(gtok))
                except _PdfParseError:
                    pass
                self.pos = saved
            return ival
        if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)", tok):
            return float(tok)
        return _PdfKeyword(tok)

    def _read_array(self, depth: int) -> list[Any]:
        self.pos += 1  # skip '['
        arr: list[Any] = []
        while True:
            self.skip_ws_and_comments()
            if self.pos >= self.end:
                raise _PdfParseError("unterminated PDF array")
            if self.data[self.pos] == 0x5D:  # ']'
                self.pos += 1
                return arr
            arr.append(self.read_value(depth))

    def _read_dict(self, depth: int) -> _PdfDict:
        self.pos += 2  # skip '<<'
        d = _PdfDict()
        while True:
            self.skip_ws_and_comments()
            if self.pos >= self.end:
                raise _PdfParseError("unterminated PDF dictionary")
            if self.pos + 1 < self.end and self.data[self.pos : self.pos + 2] == b">>":
                self.pos += 2
                return d
            key = self.read_value(depth)
            if not isinstance(key, _PdfName):
                raise _PdfParseError(f"expected PDF Name key in dictionary, got {type(key).__name__}")
            val = self.read_value(depth)
            if key.name in d.items:
                d.duplicate_keys.append(key.name)
            d.items[key.name] = val


def _collect_duplicate_keys(val: Any, out: list[str], depth: int = 0) -> None:
    if depth > _MAX_PARSE_DEPTH:
        return
    if isinstance(val, _PdfDict):
        out.extend(val.duplicate_keys)
        for v in val.items.values():
            _collect_duplicate_keys(v, out, depth + 1)
    elif isinstance(val, list):
        for v in val:
            _collect_duplicate_keys(v, out, depth + 1)


def _apply_predictor(data: bytes, predictor: int, columns: int, colors: int = 1, bpc: int = 8) -> bytes:
    """Undo PDF FlateDecode TIFF/PNG predictor (PDF 1.7 §7.4.4.4)."""
    if predictor <= 1:
        return data
    if columns <= 0 or colors <= 0 or bpc <= 0:
        raise _PdfParseError("invalid predictor parameters")
    bpp = max(1, (colors * bpc + 7) // 8)
    row_bytes = (columns * colors * bpc + 7) // 8
    if predictor == 2:
        if bpc != 8:
            raise _PdfParseError("unsupported TIFF predictor bit depth")
        out = bytearray(data)
        for off in range(0, len(out), row_bytes):
            end = min(off + row_bytes, len(out))
            for i in range(off + bpp, end):
                out[i] = (out[i] + out[i - bpp]) & 0xFF
        return bytes(out)
    if 10 <= predictor <= 15:
        stride = row_bytes + 1
        if len(data) % stride != 0:
            raise _PdfParseError("PNG-predicted stream length is not a multiple of row stride")
        out = bytearray()
        prev = bytes(row_bytes)
        for off in range(0, len(data), stride):
            flt = data[off]
            row = bytearray(data[off + 1 : off + stride])
            if flt == 0:
                pass
            elif flt == 1:  # Sub
                for i in range(bpp, row_bytes):
                    row[i] = (row[i] + row[i - bpp]) & 0xFF
            elif flt == 2:  # Up
                for i in range(row_bytes):
                    row[i] = (row[i] + prev[i]) & 0xFF
            elif flt == 3:  # Average
                for i in range(row_bytes):
                    left = row[i - bpp] if i >= bpp else 0
                    row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
            elif flt == 4:  # Paeth
                for i in range(row_bytes):
                    a = row[i - bpp] if i >= bpp else 0
                    b = prev[i]
                    c = prev[i - bpp] if i >= bpp else 0
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    row[i] = (row[i] + pr) & 0xFF
            else:
                raise _PdfParseError(f"unknown PNG predictor filter type {flt}")
            out.extend(row)
            prev = bytes(row)
        return bytes(out)
    raise _PdfParseError(f"unsupported PDF stream predictor {predictor}")


def _decode_pdf_stream_bytes(raw_stream: bytes, sdict: _PdfDict) -> bytes:
    """Decode raw stream bytes for XRef / ObjStm (supports uncompressed and FlateDecode + Predictor)."""
    flt = sdict.get("/Filter")
    dp = sdict.get("/DecodeParms")
    filters: list[str] = []
    if isinstance(flt, _PdfName):
        filters = [flt.name]
    elif isinstance(flt, list):
        for item in flt:
            if not isinstance(item, _PdfName):
                raise _PdfParseError("non-name item in stream /Filter array")
            filters.append(item.name)
    elif flt is not None:
        raise _PdfParseError("invalid stream /Filter type")

    data = raw_stream
    for idx, fname in enumerate(filters):
        if fname in ("/FlateDecode", "/Fl"):
            decomp = zlib.decompressobj()
            chunks: list[bytes] = []
            total = 0
            # Decompress in bounded increments to guard against decompression bombs.
            mv = memoryview(data)
            step = 65536
            for i in range(0, len(mv), step):
                part = decomp.decompress(mv[i : i + step], _MAX_STREAM_DECOMPRESS - total + 1)
                total += len(part)
                if total > _MAX_STREAM_DECOMPRESS:
                    raise _PdfParseError("decompressed stream exceeds 64 MiB limit")
                chunks.append(part)
            tail = decomp.flush(_MAX_STREAM_DECOMPRESS - total + 1)
            total += len(tail)
            if total > _MAX_STREAM_DECOMPRESS:
                raise _PdfParseError("decompressed stream exceeds 64 MiB limit")
            chunks.append(tail)
            data = b"".join(chunks)
            parms = dp[idx] if (isinstance(dp, list) and idx < len(dp)) else (dp if isinstance(dp, _PdfDict) else None)
            if isinstance(parms, _PdfDict):
                pred = int(parms.get("/Predictor", 1) or 1)
                cols = int(parms.get("/Columns", 1) or 1)
                colors = int(parms.get("/Colors", 1) or 1)
                bpc = int(parms.get("/BitsPerComponent", 8) or 8)
                data = _apply_predictor(data, pred, cols, colors, bpc)
        else:
            raise _PdfParseError(f"unsupported stream filter {fname!r} in structural stream")
    return data


def _resolve_length(raw: bytes, length_val: Any, xref_lookup: dict[int, _XrefEntry]) -> int:
    if isinstance(length_val, int) and not isinstance(length_val, bool):
        if length_val < 0:
            raise _PdfParseError("negative stream /Length")
        return length_val
    if isinstance(length_val, _PdfRef):
        ent = xref_lookup.get(length_val.obj_num)
        if ent is None or ent.kind != 1:
            raise _PdfParseError(f"cannot resolve indirect /Length {length_val.obj_num} {length_val.gen} R")
        lp = _PdfParser(raw, ent.field2)
        n = lp.read_value()
        g = lp.read_value()
        kw = lp.read_keyword()
        if n != length_val.obj_num or g != length_val.gen or kw != "obj":
            raise _PdfParseError("indirect /Length target header mismatch")
        v = lp.read_value()
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise _PdfParseError("indirect /Length did not resolve to non-negative integer")
        return v
    raise _PdfParseError("missing or invalid stream /Length")


def _parse_indirect_object(
    raw: bytes,
    pos: int,
    end: int,
    xref_lookup: dict[int, _XrefEntry],
) -> _ParsedObject:
    """Parse one `<n> <g> obj ... endobj` starting at `pos`."""
    p = _PdfParser(raw, pos, end)
    p.skip_ws_and_comments()
    obj_start = p.pos
    obj_num = p.read_value()
    gen = p.read_value()
    kw = p.read_keyword()
    if (
        not isinstance(obj_num, int)
        or isinstance(obj_num, bool)
        or obj_num <= 0
        or not isinstance(gen, int)
        or isinstance(gen, bool)
        or gen < 0
        or kw != "obj"
    ):
        raise _PdfParseError(f"invalid indirect object header at offset {obj_start}")

    p.skip_ws_and_comments()
    if p.pos < p.end and raw[p.pos : p.pos + 6] == b"endobj":
        val: Any = None
    else:
        val = p.read_value()

    dups: list[str] = []
    _collect_duplicate_keys(val, dups)

    p.skip_ws_and_comments()
    next_kw = p.read_keyword()
    if next_kw == "endobj":
        return _ParsedObject(
            obj_num=obj_num,
            gen=gen,
            offset=obj_start,
            end_offset=p.pos,
            value=val,
            has_stream=False,
            duplicate_keys=dups,
        )
    if next_kw == "stream":
        if not isinstance(val, _PdfDict):
            raise _PdfParseError(f"stream object {obj_num} does not have a dictionary header")
        # PDF 1.7 §7.3.8.1: `stream` keyword followed by CRLF or LF (tolerate CR in legacy).
        sp = p.pos
        if sp + 1 < end and raw[sp : sp + 2] == b"\r\n":
            sp += 2
        elif sp < end and raw[sp : sp + 1] in (b"\n", b"\r"):
            sp += 1
        else:
            raise _PdfParseError(f"missing EOL after 'stream' in object {obj_num}")
        slen = _resolve_length(raw, val.get("/Length"), xref_lookup)
        stream_end = sp + slen
        if stream_end > end:
            raise _PdfParseError(f"stream in object {obj_num} extends past section end")
        p.pos = stream_end
        p.skip_ws_and_comments()
        ek = p.read_keyword()
        if ek != "endstream":
            raise _PdfParseError(f"expected 'endstream' after /Length bytes in object {obj_num}, got {ek!r}")
        p.skip_ws_and_comments()
        ok = p.read_keyword()
        if ok != "endobj":
            raise _PdfParseError(f"expected 'endobj' after 'endstream' in object {obj_num}, got {ok!r}")
        return _ParsedObject(
            obj_num=obj_num,
            gen=gen,
            offset=obj_start,
            end_offset=p.pos,
            value=val,
            has_stream=True,
            stream_start=sp,
            stream_end=stream_end,
            duplicate_keys=dups,
        )
    raise _PdfParseError(f"expected 'endobj' or 'stream' in object {obj_num}, got {next_kw!r}")


def _parse_xref_stream_obj(
    raw: bytes,
    xref_offset: int,
) -> tuple[_ParsedObject, dict[int, _XrefEntry], list[int]]:
    """Parse a `/Type /XRef` stream object at `xref_offset`. Returns `(obj, entries, dup_obj_nums)`."""
    obj = _parse_indirect_object(raw, xref_offset, len(raw), {})
    if not obj.has_stream or not isinstance(obj.value, _PdfDict):
        raise _PdfParseError(f"object at xref offset {xref_offset} is not a stream")
    sdict = obj.value
    if sdict.get("/Type") != _PdfName("/XRef"):
        raise _PdfParseError(f"stream at xref offset {xref_offset} is not /Type /XRef")
    w_arr = sdict.get("/W")
    if (
        not isinstance(w_arr, list)
        or len(w_arr) != 3
        or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in w_arr)
        or sum(w_arr) <= 0
    ):
        raise _PdfParseError("invalid /W array in /Type /XRef stream")
    w1, w2, w3 = int(w_arr[0]), int(w_arr[1]), int(w_arr[2])
    size = sdict.get("/Size")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise _PdfParseError("invalid /Size in /Type /XRef stream")
    index_arr = sdict.get("/Index")
    if index_arr is None:
        pairs = [(0, size)]
    else:
        if (
            not isinstance(index_arr, list)
            or len(index_arr) % 2 != 0
            or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in index_arr)
        ):
            raise _PdfParseError("invalid /Index in /Type /XRef stream")
        pairs = [(int(index_arr[i]), int(index_arr[i + 1])) for i in range(0, len(index_arr), 2)]

    decoded = _decode_pdf_stream_bytes(raw[obj.stream_start : obj.stream_end], sdict)
    rec_len = w1 + w2 + w3
    expected_count = sum(cnt for _, cnt in pairs)
    if len(decoded) < expected_count * rec_len:
        raise _PdfParseError("truncated /Type /XRef stream data")

    entries: dict[int, _XrefEntry] = {}
    dup_nums: list[int] = []
    pos = 0
    for start_num, cnt in pairs:
        for k in range(cnt):
            f1 = int.from_bytes(decoded[pos : pos + w1], "big") if w1 > 0 else 1
            pos += w1
            f2 = int.from_bytes(decoded[pos : pos + w2], "big") if w2 > 0 else 0
            pos += w2
            f3 = int.from_bytes(decoded[pos : pos + w3], "big") if w3 > 0 else 0
            pos += w3
            if f1 not in (0, 1, 2):
                raise _PdfParseError(f"invalid XRef stream entry type {f1}")
            onum = start_num + k
            if onum in entries:
                dup_nums.append(onum)
            entries[onum] = _XrefEntry(obj_num=onum, kind=f1, field2=f2, field3=f3)
    return obj, entries, dup_nums


def _parse_startxref_eof(raw: bytes, pos: int) -> tuple[int, int, int, int, list[int]]:
    """Parse `startxref <offset> %%EOF` starting at `pos`.

    Returns `(startxref_val, eof_offset, section_end, open_end, candidate_ends)`.
    """
    p = _PdfParser(raw, pos, len(raw))
    p.skip_ws_and_comments()
    kw = p.read_keyword()
    if kw != "startxref":
        raise _PdfParseError(f"expected 'startxref' at offset {pos}, got {kw!r}")
    val = p.read_value()
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise _PdfParseError("invalid integer after 'startxref'")
    # Advance over whitespace (NOT comments!) to locate `%%EOF`.
    n = len(raw)
    i = p.pos
    while i < n and raw[i] in _WS_BYTES:
        i += 1
    if raw[i : i + 5] != b"%%EOF":
        raise _PdfParseError(f"expected '%%EOF' after startxref at offset {i}")
    eof_offset = i
    after = i + 5
    if after < n and raw[after : after + 1] not in (b"\r", b"\n", b" ", b"\t"):
        raise _PdfParseError("invalid character immediately following %%EOF")
    ws_end = after
    while ws_end < n and raw[ws_end : ws_end + 1] in (b" ", b"\t"):
        ws_end += 1
    nl_start = ws_end
    # Consume EOL bytes immediately following %%EOF.
    if ws_end < n and raw[ws_end : ws_end + 2] == b"\r\n":
        eol_end = ws_end + 2
    elif ws_end < n and raw[ws_end : ws_end + 1] in (b"\r", b"\n"):
        eol_end = ws_end + 1
    else:
        eol_end = ws_end
    all_ws_end = eol_end
    while all_ws_end < n and raw[all_ws_end : all_ws_end + 1] in (b"\r", b"\n", b" ", b"\t"):
        all_ws_end += 1
    cands = list(range(after, all_ws_end + 1))
    open_end = min(nl_start + 1, eol_end) if eol_end > nl_start else after
    return val, eof_offset, eol_end, open_end, cands


def _parse_final_startxref(raw: bytes) -> tuple[int, int, int]:
    """Locate and strictly validate the final `startxref <offset> %%EOF` at the end of `raw`."""
    n = len(raw)
    # Strip ONLY trailing whitespace/EOL at EOF; reject non-whitespace trailing data!
    end = n
    while end > 0 and raw[end - 1 : end] in (b"\r", b"\n", b" ", b"\t"):
        end -= 1
    if end < 5 or raw[end - 5 : end] != b"%%EOF":
        raise _PdfParseError("file does not end with %%EOF (trailing bytes or missing EOF marker)")
    eof_offset = end - 5
    if eof_offset > 0 and raw[eof_offset - 1 : eof_offset] not in (b"\r", b"\n"):
        raise _PdfParseError("final %%EOF is not at line start")
    # Search back strictly within the immediate preceding tokens for `startxref <int>`.
    window_start = max(0, eof_offset - 128)
    tail = raw[window_start:eof_offset]
    m = re.search(rb"(?:^|[\r\n\s])startxref[\r\n\s]+(\d+)[\r\n\s]*\Z", tail)
    if not m:
        raise _PdfParseError("missing or malformed startxref before final %%EOF")
    return int(m.group(1)), eof_offset, n


def _parse_xref_section(raw: bytes, xref_offset: int) -> tuple[_Revision, list[dict]]:
    """Parse one xref table or xref stream at `xref_offset` + its `startxref %%EOF`."""
    viols: list[dict] = []
    n = len(raw)
    if not (0 < xref_offset < n):
        raise _PdfParseError(f"xref offset {xref_offset} out of file bounds")

    # Skip leading spaces on the xref line if any (PyMuPDF/Acrobat start directly at xref_offset).
    probe = _PdfParser(raw, xref_offset, n)
    probe.skip_ws_and_comments()
    if raw[probe.pos : probe.pos + 4] == b"xref" and (
        probe.pos + 4 == n or raw[probe.pos + 4] in _WS_BYTES
    ):
        # Classic xref table.
        p = _PdfParser(raw, probe.pos + 4, n)
        entries: dict[int, _XrefEntry] = {}
        dup_objs: list[int] = []
        while True:
            p.skip_ws_and_comments()
            if raw[p.pos : p.pos + 7] == b"trailer" and (
                p.pos + 7 == n or raw[p.pos + 7] in _WS_BYTES or raw[p.pos + 7] in _DELIM_BYTES
            ):
                p.pos += 7
                break
            first_obj = p.read_value()
            count = p.read_value()
            if (
                not isinstance(first_obj, int)
                or isinstance(first_obj, bool)
                or first_obj < 0
                or not isinstance(count, int)
                or isinstance(count, bool)
                or count < 0
            ):
                raise _PdfParseError(f"invalid xref subsection header at offset {p.pos}")
            for k in range(count):
                off = p.read_value()
                gen = p.read_value()
                flg = p.read_keyword()
                if (
                    not isinstance(off, int)
                    or isinstance(off, bool)
                    or off < 0
                    or not isinstance(gen, int)
                    or isinstance(gen, bool)
                    or gen < 0
                    or flg not in ("n", "f")
                ):
                    raise _PdfParseError(f"invalid xref entry in subsection {first_obj}")
                onum = first_obj + k
                if onum in entries:
                    dup_objs.append(onum)
                kind = 1 if flg == "n" else 0
                # Bound by the file, not by this section: a linearized file's first-page xref sits near byte 0
                # and points forward. Forward aliasing in incremental revisions is rejected by _scan_incremental_body.
                if kind == 1 and not (0 <= off < n):
                    raise _PdfParseError(f"xref entry {onum} offset {off} out of range")
                entries[onum] = _XrefEntry(obj_num=onum, kind=kind, field2=off, field3=gen)
        if dup_objs:
            viols.append({
                "code": "xref_duplicate_object",
                "message": f"duplicate object number(s) in xref table at offset {xref_offset}",
            })
        trailer = p.read_value()
        if not isinstance(trailer, _PdfDict):
            raise _PdfParseError(f"trailer at xref offset {xref_offset} is not a dictionary")
        t_dups: list[str] = []
        _collect_duplicate_keys(trailer, t_dups)
        if t_dups:
            viols.append({
                "code": "duplicate_dict_key",
                "message": f"duplicate dictionary key(s) in trailer at xref offset {xref_offset}: {', '.join(sorted(set(t_dups)))}",
            })
        sxref_val, eof_off, sec_end, open_end, cands = _parse_startxref_eof(raw, p.pos)

        # Hybrid /XRefStm parsing & conflict detection.
        has_xref_stm = "/XRefStm" in trailer
        stm_offset: int | None = None
        stm_obj_num: int | None = None
        stm_entries: dict[int, _XrefEntry] = {}
        if has_xref_stm:
            xstm_v = trailer.get("/XRefStm")
            if not isinstance(xstm_v, int) or isinstance(xstm_v, bool) or not (0 < xstm_v < xref_offset):
                raise _PdfParseError("invalid /XRefStm offset in trailer")
            stm_offset = xstm_v
            stm_obj, stm_entries, stm_dups = _parse_xref_stream_obj(raw, stm_offset)
            stm_obj_num = stm_obj.obj_num
            if stm_obj.duplicate_keys:
                viols.append({
                    "code": "duplicate_dict_key",
                    "message": f"duplicate dictionary key(s) in /XRefStm object {stm_obj_num}",
                })
            if stm_dups:
                viols.append({
                    "code": "xref_duplicate_object",
                    "message": f"duplicate object number(s) in /XRefStm object {stm_obj_num}",
                })
            # Classic xref vs /XRefStm in-use object number conflict (PDF shadow attack!).
            classic_in_use = {onum for onum, e in entries.items() if e.kind == 1 and onum > 0}
            stm_in_use = {onum for onum, e in stm_entries.items() if e.kind in (1, 2) and onum > 0}
            conflict = classic_in_use & stm_in_use
            if conflict:
                viols.append({
                    "code": "xref_hybrid_conflict",
                    "message": f"hybrid /XRefStm object-number conflict with classic xref table ({len(conflict)} object(s))",
                })

        rev = _Revision(
            index=0,
            xref_offset=xref_offset,
            startxref_value=sxref_val,
            eof_offset=eof_off,
            section_end=sec_end,
            open_end=open_end,
            candidate_ends=cands,
            candidate_hashes={},
            trailer=trailer,
            entries=entries,
            is_xref_stream=False,
            has_xref_stm=has_xref_stm,
            xref_stm_offset=stm_offset,
            xref_stm_obj_num=stm_obj_num,
            xref_stm_entries=stm_entries,
        )
        return rev, viols

    # Cross-reference stream (`/Type /XRef`).
    obj, entries, dup_objs = _parse_xref_stream_obj(raw, xref_offset)
    if obj.duplicate_keys:
        viols.append({
            "code": "duplicate_dict_key",
            "message": f"duplicate dictionary key(s) in /Type /XRef stream object {obj.obj_num}",
        })
    if dup_objs:
        viols.append({
            "code": "xref_duplicate_object",
            "message": f"duplicate object number(s) in /Type /XRef stream object {obj.obj_num}",
        })
    assert isinstance(obj.value, _PdfDict)
    sxref_val, eof_off, sec_end, open_end, cands = _parse_startxref_eof(raw, obj.end_offset)
    rev = _Revision(
        index=0,
        xref_offset=xref_offset,
        startxref_value=sxref_val,
        eof_offset=eof_off,
        section_end=sec_end,
        open_end=open_end,
        candidate_ends=cands,
        candidate_hashes={},
        trailer=obj.value,
        entries=entries,
        is_xref_stream=True,
    )
    return rev, viols


def _unpack_objstm(raw: bytes, objstm: _ParsedObject) -> tuple[list[_ParsedObject], list[dict]]:
    """Decode a `/Type /ObjStm` stream and strictly parse every compressed object inside it."""
    assert isinstance(objstm.value, _PdfDict)
    sdict = objstm.value
    n_objs = sdict.get("/N")
    first = sdict.get("/First")
    if (
        not isinstance(n_objs, int)
        or isinstance(n_objs, bool)
        or n_objs < 0
        or not isinstance(first, int)
        or isinstance(first, bool)
        or first < 0
    ):
        raise _PdfParseError(f"invalid /N or /First in /ObjStm {objstm.obj_num}")
    decoded = _decode_pdf_stream_bytes(raw[objstm.stream_start : objstm.stream_end], sdict)
    if first > len(decoded):
        raise _PdfParseError(f"/ObjStm {objstm.obj_num} /First exceeds decoded stream length")

    hp = _PdfParser(decoded, 0, first)
    pairs: list[tuple[int, int]] = []
    for _ in range(n_objs):
        onum = hp.read_value()
        rel = hp.read_value()
        if (
            not isinstance(onum, int)
            or isinstance(onum, bool)
            or onum <= 0
            or not isinstance(rel, int)
            or isinstance(rel, bool)
            or rel < 0
        ):
            raise _PdfParseError(f"invalid header entry in /ObjStm {objstm.obj_num}")
        pairs.append((onum, rel))

    out: list[_ParsedObject] = []
    viols: list[dict] = []
    for idx, (onum, rel) in enumerate(pairs):
        start = first + rel
        end = first + pairs[idx + 1][1] if idx + 1 < len(pairs) else len(decoded)
        if start > len(decoded) or end < start or end > len(decoded):
            raise _PdfParseError(f"invalid object offset in /ObjStm {objstm.obj_num}")
        op = _PdfParser(decoded, start, end)
        val = op.read_value()
        dups: list[str] = []
        _collect_duplicate_keys(val, dups)
        out.append(
            _ParsedObject(
                obj_num=onum,
                gen=0,
                offset=objstm.offset,
                end_offset=objstm.end_offset,
                value=val,
                has_stream=False,
                duplicate_keys=dups,
                from_objstm=objstm.obj_num,
            )
        )
    return out, viols


def _scan_incremental_body(
    raw: bytes,
    rev: _Revision,
    prev_end: int,
    prev_cumulative_xref: dict[int, _XrefEntry],
    cumulative_xref: dict[int, _XrefEntry],
) -> list[dict]:
    """Strictly parse `raw[prev_end : rev.xref_offset]` and reject gaps, shadowed revisions, or xref aliasing."""
    viols: list[dict] = []
    body_start = prev_end
    body_end = rev.xref_offset
    if body_start > body_end:
        viols.append({
            "code": "revision_gap",
            "revision": rev.index,
            "message": f"revision {rev.index} overlaps previous revision",
        })
        return viols

    # Map expected byte offsets referenced by this revision's xref (and hybrid /XRefStm),
    # rejecting changed/new entries that alias offsets inside earlier revisions.
    expected_offsets: dict[int, tuple[int, int]] = {}
    aliased_objs: list[int] = []
    bad_gen_objs: list[int] = []
    for table in (rev.entries, rev.xref_stm_entries):
        for onum, ent in table.items():
            if onum <= 0 or ent.kind != 1:
                continue
            prev_ent = prev_cumulative_xref.get(onum)
            if rev.is_xref_stream and table is rev.entries and ent.field2 == body_end:
                # An xref stream lists itself; it sits at the revision's xref offset, just past the body.
                hdr = re.match(rb"\s*(\d+)\s+(\d+)\s+obj\b", raw[body_end:body_end + 48])
                if hdr and int(hdr.group(1)) == onum and int(hdr.group(2)) == ent.field3:
                    continue
            if ent.field2 < body_start:
                if prev_ent != ent:
                    aliased_objs.append(onum)
                continue
            if body_start <= ent.field2 < body_end:
                expected_offsets[ent.field2] = (onum, ent.field3)
                if ent.field3 != 0 and (prev_ent is None or prev_ent.field3 != ent.field3):
                    bad_gen_objs.append(onum)
            else:
                aliased_objs.append(onum)
    if rev.has_xref_stm and rev.xref_stm_offset is not None and rev.xref_stm_obj_num is not None:
        if body_start <= rev.xref_stm_offset < body_end:
            expected_offsets[rev.xref_stm_offset] = (rev.xref_stm_obj_num, 0)

    if aliased_objs:
        viols.append({
            "code": "invalid_xref_chain",
            "revision": rev.index,
            "message": f"revision {rev.index}: {len(aliased_objs)} xref entry offset(s) point outside this revision's body",
        })
    if bad_gen_objs:
        viols.append({
            "code": "invalid_xref_chain",
            "revision": rev.index,
            "message": f"revision {rev.index}: non-zero generation reuse on {len(bad_gen_objs)} object(s)",
        })

    p = _PdfParser(raw, body_start, body_end)
    parsed_objs: list[_ParsedObject] = []
    unreferenced_objs: list[int] = []
    seen_offsets: set[int] = set()
    while True:
        saw_eof = p.skip_ws_and_comments(reject_eof_comment=True)
        if saw_eof:
            viols.append({
                "code": "revision_gap",
                "revision": rev.index,
                "message": f"revision {rev.index}: unlinked %%EOF found in gap between revisions (shadowed revision)",
            })
            return viols
        if p.pos >= body_end:
            break
        try:
            obj = _parse_indirect_object(raw, p.pos, body_end, cumulative_xref)
        except _PdfParseError as exc:
            viols.append({
                "code": "revision_gap",
                "revision": rev.index,
                "message": f"revision {rev.index}: unreferenced or malformed bytes between revisions ({exc})",
            })
            return viols
        parsed_objs.append(obj)
        seen_offsets.add(obj.offset)
        exp = expected_offsets.get(obj.offset)
        if exp != (obj.obj_num, obj.gen):
            unreferenced_objs.append(obj.obj_num)
        p.pos = obj.end_offset

    if unreferenced_objs:
        viols.append({
            "code": "revision_gap",
            "revision": rev.index,
            "message": f"revision {rev.index}: {len(unreferenced_objs)} unreferenced object(s) in gap between revisions (shadowed revision)",
        })

    missing_offsets = set(expected_offsets.keys()) - seen_offsets
    if missing_offsets:
        viols.append({
            "code": "invalid_xref_chain",
            "revision": rev.index,
            "message": f"revision {rev.index}: {len(missing_offsets)} xref entry offset(s) do not match top-level objects",
        })

    # Unpack any /Type /ObjStm defined in this revision so compressed objects are audited too.
    expanded: list[_ParsedObject] = []
    for obj in parsed_objs:
        expanded.append(obj)
        if obj.has_stream and isinstance(obj.value, _PdfDict) and obj.value.get("/Type") == _PdfName("/ObjStm"):
            try:
                members, m_viols = _unpack_objstm(raw, obj)
                expanded.extend(members)
                viols.extend(m_viols)
            except _PdfParseError as exc:
                viols.append({
                    "code": "unparsable_revision",
                    "revision": rev.index,
                    "message": f"revision {rev.index}: malformed /ObjStm {obj.obj_num} ({exc})",
                })
    rev.objects = expanded
    return viols


def _parse_revision_chain(raw: bytes) -> tuple[list[_Revision], list[dict]]:
    """Parse the PDF incremental revision chain via `/Prev` (never via raw `%%EOF` scanning)."""
    viols: list[dict] = []
    if not raw.startswith(b"%PDF-"):
        viols.append({"code": "invalid_pdf", "message": "file does not begin with %PDF- header"})
        return [], viols

    try:
        final_xref_off, _, _ = _parse_final_startxref(raw)
    except _PdfParseError as exc:
        viols.append({"code": "invalid_pdf", "message": f"invalid PDF trailer/EOF: {exc}"})
        return [], viols

    chain: list[_Revision] = []
    visited: set[int] = set()
    cur_off: int | None = final_xref_off
    max_chain_steps = 256
    while cur_off is not None:
        if len(chain) >= max_chain_steps:
            viols.append({"code": "invalid_xref_chain", "message": "xref /Prev chain exceeds maximum depth"})
            return [], viols
        if cur_off in visited:
            viols.append({"code": "invalid_xref_chain", "message": "cycle detected in xref /Prev chain"})
            return [], viols
        visited.add(cur_off)
        try:
            rev, r_viols = _parse_xref_section(raw, cur_off)
        except _PdfParseError as exc:
            viols.append({"code": "unparsable_revision", "message": f"unparsable xref section at offset {cur_off}: {exc}"})
            return [], viols
        viols.extend(r_viols)
        chain.append(rev)
        prev_val = rev.trailer.get("/Prev")
        if prev_val is None:
            cur_off = None
        elif isinstance(prev_val, int) and not isinstance(prev_val, bool) and 0 < prev_val < len(raw):
            cur_off = prev_val
        else:
            viols.append({"code": "invalid_xref_chain", "message": f"invalid /Prev offset in xref at {cur_off}"})
            return [], viols

    chain.reverse()

    # Handle standard Linearized R0 (first-page xref near byte 0 has startxref=0 and /Prev -> main xref at end of R0).
    if (
        len(chain) >= 2
        and b"/Linearized" in raw[:2048]
        and chain[1].startxref_value == 0
        and chain[1].xref_offset < chain[0].xref_offset
        and chain[0].startxref_value == chain[1].xref_offset
    ):
        main_r0 = chain[0]
        first_r0 = chain[1]
        merged_entries = dict(main_r0.entries)
        merged_entries.update(first_r0.entries)
        r0 = _Revision(
            index=0,
            xref_offset=first_r0.xref_offset,
            startxref_value=main_r0.startxref_value,
            eof_offset=main_r0.eof_offset,
            section_end=main_r0.section_end,
            open_end=main_r0.open_end,
            candidate_ends=main_r0.candidate_ends,
            candidate_hashes={},
            trailer=first_r0.trailer,
            entries=merged_entries,
            is_xref_stream=first_r0.is_xref_stream,
            has_xref_stm=first_r0.has_xref_stm or main_r0.has_xref_stm,
        )
        chain = [r0] + chain[2:]

    for idx, rev in enumerate(chain):
        rev.index = idx

    # Verify strict monotonic revision layout and scan every incremental body for gaps/shadowed objects.
    cumulative_xref: dict[int, _XrefEntry] = {}
    base_enc = chain[0].trailer.get("/Encrypt") if chain else None
    for idx, rev in enumerate(chain):
        prev_cumulative = dict(cumulative_xref)
        cumulative_xref.update(rev.entries)
        cumulative_xref.update(rev.xref_stm_entries)
        if idx == 0:
            continue
        if "/Encrypt" in rev.trailer and rev.trailer.get("/Encrypt") != base_enc:
            viols.append({
                "code": "active_content",
                "revision": idx,
                "message": f"revision {idx}: /Encrypt dictionary added in trailer",
            })
        prev_rev = chain[idx - 1]
        if rev.startxref_value != rev.xref_offset:
            viols.append({
                "code": "invalid_xref_chain",
                "revision": idx,
                "message": f"revision {idx}: startxref ({rev.startxref_value}) does not match xref offset ({rev.xref_offset})",
            })
        if rev.xref_offset < prev_rev.section_end:
            viols.append({
                "code": "revision_gap",
                "revision": idx,
                "message": f"revision {idx}: xref offset precedes end of previous revision",
            })
            continue
        viols.extend(_scan_incremental_body(raw, rev, prev_rev.section_end, prev_cumulative, cumulative_xref))

    # Verify no trailing non-whitespace bytes after the final revision.
    last = chain[-1]
    if raw[last.section_end :].strip(b" \t\r\n"):
        viols.append({
            "code": "revision_gap",
            "revision": last.index,
            "message": "unexpected trailing bytes after final %%EOF",
        })

    # Single streaming SHA-256 pass for all candidate revision boundaries.
    all_ends = sorted({end for r in chain for end in r.candidate_ends})
    hasher = hashlib.sha256()
    prev = 0
    digest_by_end: dict[int, str] = {}
    for end in all_ends:
        if end > prev:
            hasher.update(raw[prev:end])
            prev = end
        digest_by_end[end] = hasher.hexdigest()

    # Open EVERY revision prefix strictly; NEVER silently skip an unparsable revision.
    for rev in chain:
        rev.candidate_hashes = {end: digest_by_end[end] for end in rev.candidate_ends}
        try:
            with pymupdf.open(stream=raw[: rev.section_end], filetype="pdf") as doc:
                if doc.needs_pass:
                    rev.readable = False
                    rev.parse_error = "encrypted PDF revision requires authentication"
                    viols.append({
                        "code": "unparsable_revision",
                        "revision": rev.index,
                        "message": f"revision {rev.index} is encrypted and cannot be verified",
                    })
                    continue
                rev.repaired = bool(getattr(doc, "is_repaired", False))
                try:
                    xmp = pol_mod.read_catalog_xmp(doc)
                    rev.meta = pol_mod.parse_xmp(xmp)
                except ValueError as exc:
                    rev.meta = {"policies": [], "policy_bases": [], "logs": [], "parse_error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            rev.readable = False
            rev.parse_error = str(exc)
            viols.append({
                "code": "unparsable_revision",
                "revision": rev.index,
                "message": f"revision {rev.index} could not be parsed: {exc}",
            })
        if rev.repaired:
            viols.append({
                "code": "unparsable_revision",
                "revision": rev.index,
                "message": f"revision {rev.index} required PDF parser auto-repair (malformed xref or object structure)",
            })

    return chain, viols


# ------------------------------------------------------------------ policy XMP helpers
def _policy_rules_equal(a: Policy, b: Policy) -> bool:
    return (
        a.version == b.version
        and a.issuer == b.issuer
        and [f.to_dict() for f in a.fields] == [f.to_dict() for f in b.fields]
    )


def _extract_single_policy(meta: dict) -> tuple[Policy | None, str | None]:
    """Return `(policy, error_message)` from parsed XMP metadata (rejects duplicates even if identical)."""
    if meta["parse_error"]:
        return None, f"malformed XMP metadata: {meta['parse_error']}"
    policies = meta["policies"]
    if not policies:
        return None, None
    if len(policies) > 1:
        return None, "multiple pdfpatch:Policy entries in XMP"
    try:
        return Policy.from_json(policies[0]), None
    except ValueError as exc:
        return None, f"invalid pdfpatch:Policy JSON: {exc}"


def _extract_single_base(meta: dict) -> tuple[str | None, str | None]:
    """Return `(sha256_hex, error_message)` from parsed XMP metadata (rejects duplicates even if identical)."""
    if meta["parse_error"]:
        return None, f"malformed XMP metadata: {meta['parse_error']}"
    bases = meta["policy_bases"]
    if not bases:
        return None, None
    if len(bases) > 1:
        return None, "multiple pdfpatch:PolicyBase entries in XMP"
    digest = bases[0].lower()
    if not pol_mod._SHA256_RE.fullmatch(digest):
        return None, "invalid pdfpatch:PolicyBase digest"
    return digest, None


def _load_reference_policy(
    policy: Policy | str | os.PathLike | None,
    policy_base: str | None,
) -> tuple[Policy | None, str | None]:
    """Load optional reference `Policy` and optional pinned `PolicyBase` digest."""
    expected_pol: Policy | None = None
    expected_base: str | None = policy_base.lower() if policy_base else None
    if isinstance(policy, Policy):
        expected_pol = policy
    elif policy is not None:
        raw_txt = Path(policy).read_text(encoding="utf-8-sig")
        import json

        data = json.loads(
            raw_txt,
            object_pairs_hook=pol_mod._strict_json_pairs,
            parse_constant=pol_mod._reject_json_constant,
        )
        if not isinstance(data, dict):
            raise ValueError("reference policy JSON must be an object")
        if "policy" in data and isinstance(data["policy"], dict):
            expected_pol = Policy.from_dict(data["policy"])
        else:
            expected_pol = Policy.from_dict(data)
        if expected_base is None and isinstance(data.get("policy_base"), str) and data["policy_base"].strip():
            expected_base = data["policy_base"].strip().lower()
    if expected_base is not None and not pol_mod._SHA256_RE.fullmatch(expected_base):
        raise ValueError("expected policy_base must be a 64-character SHA-256 hex digest")
    return expected_pol, expected_base


# ------------------------------------------------------------------ content stream tokenizer & object audits
def _parse_doc_xref_value(doc: pymupdf.Document, xref: int) -> Any:
    """Parse an object dictionary/value from `doc` using our strict parser."""
    if xref <= 0 or xref >= doc.xref_length():
        return None
    try:
        raw_obj = doc.xref_object(xref, compressed=True)
    except Exception:  # noqa: BLE001
        return None
    if not raw_obj or raw_obj == "null":
        return None
    try:
        p = _PdfParser(raw_obj.encode("latin-1", errors="surrogateescape"))
        return p.read_value()
    except _PdfParseError:
        return None


def _resolve_pdf_val(doc: pymupdf.Document, val: Any, depth: int = 0) -> Any:
    if depth > 8:
        return val
    if isinstance(val, _PdfRef):
        return _resolve_pdf_val(doc, _parse_doc_xref_value(doc, val.obj_num), depth + 1)
    return val


def _scan_content_stream_ops(stream_bytes: bytes) -> dict[str, Any]:
    """Tokenize a PDF content stream and flag `0 w`, `/OC BDC`, `3 Tr`, path painting, `gs`/`cs` names."""
    res: dict[str, Any] = {
        "zero_line_width": False,
        "oc_marked_content": False,
        "has_tr3": False,
        "has_path_paint": False,
        "used_gs": set(),
        "used_cs": set(),
    }
    p = _PdfParser(stream_bytes, 0, len(stream_bytes))
    operands: list[Any] = []
    n = len(stream_bytes)
    while True:
        p.skip_ws_and_comments()
        if p.pos >= n:
            break
        try:
            tok = p.read_value()
        except _PdfParseError:
            # Advance safely past any unexpected token without crashing.
            p.pos += 1
            continue
        if isinstance(tok, _PdfKeyword):
            op = tok.word
            if op == "BI":
                # Skip inline image dictionary and raw bytes up to `EI`.
                while p.pos < n:
                    p.skip_ws_and_comments()
                    if p.pos >= n:
                        break
                    t = p.read_value()
                    if isinstance(t, _PdfKeyword) and t.word == "ID":
                        # Skip single whitespace byte after ID, then scan for `\sEI(\s|$)`.
                        if p.pos < n:
                            p.pos += 1
                        m = re.search(rb"[\r\n\s]EI(?:[\r\n\s]|\Z)", stream_bytes[p.pos :])
                        if m:
                            p.pos += m.end()
                        else:
                            p.pos = n
                        break
                operands.clear()
                continue
            if op == "w":
                if operands and isinstance(operands[-1], (int, float)) and not isinstance(operands[-1], bool):
                    if float(operands[-1]) == 0.0:
                        res["zero_line_width"] = True
            elif op == "BDC":
                if len(operands) >= 2 and isinstance(operands[-2], _PdfName) and operands[-2].name == "/OC":
                    res["oc_marked_content"] = True
            elif op == "Tr":
                if operands and isinstance(operands[-1], (int, float)) and not isinstance(operands[-1], bool):
                    if int(operands[-1]) == 3:
                        res["has_tr3"] = True
            elif op in _PATH_PAINT_OPS:
                res["has_path_paint"] = True
            elif op == "gs":
                if operands and isinstance(operands[-1], _PdfName):
                    res["used_gs"].add(operands[-1].name)
            elif op in ("cs", "CS"):
                if operands and isinstance(operands[-1], _PdfName):
                    res["used_cs"].add(operands[-1].name)
            operands.clear()
        else:
            operands.append(tok)
    return res


def _scan_dict_active_content(
    val: Any,
    *,
    is_root_stream: bool,
    findings: list[str],
    depth: int = 0,
) -> None:
    """Recursively check a parsed PDF object for active content, external files, and forbidden subtypes."""
    if depth > _MAX_PARSE_DEPTH:
        return
    if isinstance(val, _PdfDict):
        # External file specification on a stream dictionary (`/F`, `/FFilter`, `/FDecodeParms`).
        if is_root_stream:
            for fk in ("/F", "/FFilter", "/FDecodeParms"):
                if fk in val:
                    findings.append(f"external stream file key {fk}")

        for k, v in val.items.items():
            # Non-integer /F outside streams indicates a Filespec (even without /Type /Filespec).
            if k == "/F" and not is_root_stream and not (isinstance(v, int) and not isinstance(v, bool)):
                findings.append("external file key /F")
            if k in _FORBIDDEN_KEYS:
                findings.append(f"forbidden key {k}")
            if k == "/S" and isinstance(v, _PdfName) and v.name in _FORBIDDEN_ACTION_S:
                findings.append(f"forbidden action /S {v.name}")
            if k in ("/Subtype", "/Subtype2") and isinstance(v, _PdfName) and v.name in _FORBIDDEN_SUBTYPES:
                findings.append(f"forbidden /Subtype {v.name}")
            if k == "/Type" and isinstance(v, _PdfName) and v.name in _FORBIDDEN_TYPES:
                findings.append(f"forbidden /Type {v.name}")
            if k == "/FunctionType" and isinstance(v, int) and not isinstance(v, bool) and v == 4:
                findings.append("forbidden PostScript /FunctionType 4")
            if k == "/Names" and isinstance(v, _PdfDict):
                for nk in ("/JavaScript", "/EmbeddedFiles", "/URLS", "/Renditions", "/AlternatePresentations"):
                    if nk in v:
                        findings.append(f"forbidden /Names{nk}")
            _scan_dict_active_content(v, is_root_stream=False, findings=findings, depth=depth + 1)
    elif isinstance(val, list):
        for item in val:
            _scan_dict_active_content(item, is_root_stream=False, findings=findings, depth=depth + 1)


def _check_extgstate_dict(gs_dict: _PdfDict, findings: list[str]) -> None:
    """Reject overprint, non-normal blend modes, soft-masks, and alpha < 1 in an ExtGState dict."""
    if gs_dict.get("/OP") is True or gs_dict.get("/op") is True:
        findings.append("ExtGState overprint (/OP or /op true)")
    opm = gs_dict.get("/OPM")
    if isinstance(opm, (int, float)) and not isinstance(opm, bool) and opm != 0:
        findings.append("ExtGState non-zero /OPM overprint mode")
    bm = gs_dict.get("/BM")
    if bm is not None:
        if isinstance(bm, _PdfName):
            if bm.name != "/Normal":
                findings.append(f"ExtGState blend mode {bm.name}")
        elif isinstance(bm, list):
            if not (len(bm) == 1 and isinstance(bm[0], _PdfName) and bm[0].name == "/Normal"):
                findings.append("ExtGState non-normal /BM blend mode array")
        else:
            findings.append("ExtGState invalid /BM blend mode")
    sm = gs_dict.get("/SMask")
    if sm is not None and sm != _PdfName("/None"):
        findings.append("ExtGState soft-mask (/SMask)")
    for ak in ("/ca", "/CA"):
        av = gs_dict.get(ak)
        if isinstance(av, (int, float)) and not isinstance(av, bool) and float(av) < 1.0:
            findings.append(f"ExtGState transparency {ak} < 1")


def _scan_nested_extgstate(val: Any, findings: list[str], depth: int = 0) -> None:
    """Recursively check nested non-Image dictionaries for forbidden ExtGState settings."""
    if depth > 12:
        return
    if isinstance(val, _PdfDict):
        if val.get("/Subtype") == _PdfName("/Image"):
            return
        if val.get("/Type") == _PdfName("/ExtGState") or any(
            k in val for k in ("/OP", "/op", "/OPM", "/BM", "/SMask", "/ca", "/CA")
        ):
            _check_extgstate_dict(val, findings)
        for v in val.items.values():
            _scan_nested_extgstate(v, findings, depth + 1)
    elif isinstance(val, list):
        for item in val:
            _scan_nested_extgstate(item, findings, depth + 1)


def _contains_disallowed_colorspace(val: Any, doc: pymupdf.Document | None = None, depth: int = 0) -> str | None:
    if depth > 12:
        return None
    if isinstance(val, _PdfName) and val.name in _DISALLOWED_CS_NAMES:
        return val.name
    if isinstance(val, _PdfRef) and doc is not None:
        resolved = _parse_doc_xref_value(doc, val.obj_num)
        return _contains_disallowed_colorspace(resolved, doc, depth + 1)
    if isinstance(val, list):
        for item in val:
            hit = _contains_disallowed_colorspace(item, doc, depth + 1)
            if hit:
                return hit
    elif isinstance(val, _PdfDict):
        for v in val.items.values():
            hit = _contains_disallowed_colorspace(v, doc, depth + 1)
            if hit:
                return hit
    return None


def _contains_oc_key(val: Any, depth: int = 0) -> bool:
    if depth > 12:
        return False
    if isinstance(val, _PdfDict):
        for k, v in val.items.items():
            if k in ("/OC", "/OCProperties", "/OCGs"):
                return True
            if k == "/Type" and isinstance(v, _PdfName) and v.name in ("/OCG", "/OCMD"):
                return True
            if _contains_oc_key(v, depth + 1):
                return True
    elif isinstance(val, list):
        for item in val:
            if _contains_oc_key(item, depth + 1):
                return True
    return False


def _is_pure_metadata_rev(
    rev: _Revision,
    prev_doc: pymupdf.Document,
    rev_doc: pymupdf.Document,
) -> bool:
    """Return True iff `rev` modifies ONLY Catalog `/Metadata` (and Catalog's `/Metadata` pointer)."""
    cat_xref = prev_doc.pdf_catalog()
    _, prev_meta_v = prev_doc.xref_get_key(cat_xref, "Metadata")
    prev_meta_xref = int(prev_meta_v.split()[0]) if prev_meta_v and prev_meta_v != "null" else -1
    _, rev_meta_v = rev_doc.xref_get_key(rev_doc.pdf_catalog(), "Metadata")
    rev_meta_xref = int(rev_meta_v.split()[0]) if rev_meta_v and rev_meta_v != "null" else -1

    for obj in rev.objects:
        if isinstance(obj.value, _PdfDict) and obj.value.get("/Type") in (_PdfName("/XRef"), _PdfName("/ObjStm")):
            continue
        if obj.obj_num in (prev_meta_xref, rev_meta_xref):
            if not obj.has_stream or not isinstance(obj.value, _PdfDict):
                return False
            if obj.value.get("/Type") != _PdfName("/Metadata") or obj.value.get("/Subtype") != _PdfName("/XML"):
                return False
            continue
        if obj.obj_num == cat_xref and isinstance(obj.value, _PdfDict):
            prev_cat = _parse_doc_xref_value(prev_doc, cat_xref)
            if not isinstance(prev_cat, _PdfDict):
                return False
            changed_keys = {
                k
                for k in set(obj.value.items) | set(prev_cat.items)
                if obj.value.items.get(k) != prev_cat.items.get(k)
            }
            if not changed_keys.issubset({"/Metadata"}):
                return False
            continue
        return False
    return True


def _is_pure_policy_base_anchor_rev(
    rev: _Revision,
    base_doc: pymupdf.Document,
    rev_doc: pymupdf.Document,
    base_policy: Policy,
    final_base: str,
) -> bool:
    """Return True iff `rev` ONLY anchors `pdfpatch:PolicyBase` in Catalog `/Metadata`."""
    if rev.meta is None or rev.meta["parse_error"]:
        return False
    rpol, rpol_err = _extract_single_policy(rev.meta)
    rbase, rbase_err = _extract_single_base(rev.meta)
    if rpol_err or rbase_err or rpol is None or rbase != final_base:
        return False
    if rpol.canonical_json() != base_policy.canonical_json():
        return False
    return _is_pure_metadata_rev(rev, base_doc, rev_doc)


def _collect_page_annots(doc: pymupdf.Document, pno: int) -> list[int]:
    """Return ordered list of annotation xrefs referenced in page `pno`'s `/Annots` array."""
    px = doc.page_xref(pno)
    pdict = _parse_doc_xref_value(doc, px)
    if not isinstance(pdict, _PdfDict):
        return []
    annots = _resolve_pdf_val(doc, pdict.get("/Annots"))
    if not isinstance(annots, list):
        return []
    out: list[int] = []
    for item in annots:
        if isinstance(item, _PdfRef):
            out.append(item.obj_num)
    return out


def _collect_page_content_xrefs(doc: pymupdf.Document, pno: int) -> list[int]:
    px = doc.page_xref(pno)
    pdict = _parse_doc_xref_value(doc, px)
    if not isinstance(pdict, _PdfDict):
        return []
    c = pdict.get("/Contents")
    if isinstance(c, _PdfRef):
        resolved = _parse_doc_xref_value(doc, c.obj_num)
        if isinstance(resolved, list):
            return [x.obj_num for x in resolved if isinstance(x, _PdfRef)]
        return [c.obj_num]
    if isinstance(c, list):
        return [x.obj_num for x in c if isinstance(x, _PdfRef)]
    return []


def _collect_widget_ap_form_xrefs(doc: pymupdf.Document, annot_dict: _PdfDict) -> set[int]:
    """Collect all Form XObject xrefs referenced under a widget's `/AP /N`."""
    ap = _resolve_pdf_val(doc, annot_dict.get("/AP"))
    if not isinstance(ap, _PdfDict):
        return set()
    n_val = ap.get("/N")
    out: set[int] = set()
    if isinstance(n_val, _PdfRef):
        resolved = _parse_doc_xref_value(doc, n_val.obj_num)
        if isinstance(resolved, _PdfDict) and resolved.get("/Subtype") == _PdfName("/Form"):
            out.add(n_val.obj_num)
        elif isinstance(resolved, _PdfDict):
            for v in resolved.items.values():
                if isinstance(v, _PdfRef):
                    out.add(v.obj_num)
    elif isinstance(n_val, _PdfDict):
        for v in n_val.items.values():
            if isinstance(v, _PdfRef):
                out.add(v.obj_num)
    return out


def _audit_post_policy_revision(
    rev: _Revision,
    base_doc: pymupdf.Document,
    rev_doc: pymupdf.Document,
    base_annot_xrefs: set[int],
    base_widget_xrefs: set[int],
    base_page_xrefs: set[int],
    base_cat_xref: int,
) -> list[dict]:
    """Audit EVERY new/changed object and trailer in post-policy revision `rev` (Items 3, 4, 5)."""
    viols: list[dict] = []
    rno = rev.index

    # Hybrid /XRefStm forbidden in any post-policy revision (prevents cross-revision shadow attacks).
    if rev.has_xref_stm:
        viols.append({
            "code": "xref_hybrid_conflict",
            "revision": rno,
            "message": f"revision {rno}: hybrid /XRefStm is forbidden after policy revision",
        })

    # Trailer /Encrypt added after policy revision.
    if "/Encrypt" in rev.trailer:
        viols.append({
            "code": "active_content",
            "revision": rno,
            "message": f"revision {rno}: /Encrypt dictionary added after policy revision",
        })

    # Check AcroForm /NeedAppearances true and /XFA on Catalog /AcroForm in this revision.
    rev_cat = _parse_doc_xref_value(rev_doc, rev_doc.pdf_catalog())
    base_cat = _parse_doc_xref_value(base_doc, base_cat_xref)
    if isinstance(rev_cat, _PdfDict):
        rev_acro = _resolve_pdf_val(rev_doc, rev_cat.get("/AcroForm"))
        base_acro = _resolve_pdf_val(base_doc, base_cat.get("/AcroForm")) if isinstance(base_cat, _PdfDict) else None
        if isinstance(rev_acro, _PdfDict):
            if rev_acro.get("/NeedAppearances") is True:
                viols.append({
                    "code": "need_appearances_true",
                    "revision": rno,
                    "message": f"revision {rno}: /AcroForm /NeedAppearances true is forbidden",
                })
            if "/XFA" in rev_acro and not (isinstance(base_acro, _PdfDict) and "/XFA" in base_acro):
                viols.append({
                    "code": "active_content",
                    "revision": rno,
                    "message": f"revision {rno}: /AcroForm /XFA is forbidden",
                })

    # Check page /Annots list immutability (no new/removed/swapped annotations after policy revision).
    for pno in range(min(base_doc.page_count, rev_doc.page_count)):
        b_ann = _collect_page_annots(base_doc, pno)
        r_ann = _collect_page_annots(rev_doc, pno)
        if b_ann != r_ann:
            viols.append({
                "code": "annot_added",
                "revision": rno,
                "page": pno + 1,
                "message": f"revision {rno}, page {pno + 1}: /Annots array modified after policy revision",
            })

    # Collect all newly added/changed page content streams (with owning page) and widget /AP/N Form XObject xrefs.
    new_content_xrefs: dict[int, int] = {}
    for pno in range(min(base_doc.page_count, rev_doc.page_count)):
        b_cs = set(_collect_page_content_xrefs(base_doc, pno))
        r_cs = set(_collect_page_content_xrefs(rev_doc, pno))
        for cx in r_cs - b_cs:
            new_content_xrefs[cx] = pno
    # Also include any existing page content stream modified in `rev`.
    all_rev_page_cs: dict[int, int] = {}
    for pno in range(rev_doc.page_count):
        for cx in _collect_page_content_xrefs(rev_doc, pno):
            all_rev_page_cs[cx] = pno

    widget_ap_xrefs: set[int] = set()
    for wx in base_widget_xrefs:
        cur_w = _parse_doc_xref_value(rev_doc, wx)
        if isinstance(cur_w, _PdfDict):
            widget_ap_xrefs.update(_collect_widget_ap_form_xrefs(rev_doc, cur_w))
    for obj in rev.objects:
        if isinstance(obj.value, _PdfDict) and obj.value.get("/Subtype") == _PdfName("/Widget"):
            widget_ap_xrefs.update(_collect_widget_ap_form_xrefs(rev_doc, obj.value))

    def _page_resources_dict(doc: pymupdf.Document, pno: int) -> _PdfDict | None:
        cur = doc.page_xref(pno)
        seen: set[int] = set()
        while cur > 0 and cur not in seen:
            seen.add(cur)
            pd = _parse_doc_xref_value(doc, cur)
            if not isinstance(pd, _PdfDict):
                return None
            if "/Resources" in pd:
                res = _resolve_pdf_val(doc, pd.get("/Resources"))
                return res if isinstance(res, _PdfDict) else None
            par = pd.get("/Parent")
            cur = par.obj_num if isinstance(par, _PdfRef) else -1
        return None

    audited_widgets: set[int] = set()

    # Inspect every object defined in this revision's body (and unpacked from its /ObjStm).
    for obj in rev.objects:
        onum = obj.obj_num
        val = obj.value

        # 1. Duplicate dictionary keys anywhere in changed/added objects.
        if obj.duplicate_keys:
            viols.append({
                "code": "duplicate_dict_key",
                "revision": rno,
                "object": onum,
                "message": f"revision {rno}: duplicate dictionary key(s) in object {onum}: {', '.join(sorted(set(obj.duplicate_keys)))}",
            })

        # Skip structural XRef / ObjStm headers after duplicate-key check (ObjStm members are in rev.objects).
        if isinstance(val, _PdfDict) and val.get("/Type") in (_PdfName("/XRef"), _PdfName("/ObjStm")):
            continue

        is_existing = 0 < onum < base_doc.xref_length() and _parse_doc_xref_value(base_doc, onum) is not None
        base_val = _parse_doc_xref_value(base_doc, onum) if is_existing else None

        # 2. Active-content & external-file checks + object type allow-list.
        if isinstance(val, _PdfDict):
            obj_type = val.get("/Type")
            obj_subtype = val.get("/Subtype")

            # For modified Catalog or Page, inspect added/changed entries (so untouched pre-existing R0 keys don't false-positive).
            if is_existing and isinstance(base_val, _PdfDict) and (
                onum == base_cat_xref or onum in base_page_xrefs or obj_type in (_PdfName("/Catalog"), _PdfName("/Page"))
            ):
                diff_dict = _PdfDict(
                    items={k: v for k, v in val.items.items() if base_val.items.get(k) != v}
                )
                act_findings: list[str] = []
                _scan_dict_active_content(diff_dict, is_root_stream=obj.has_stream, findings=act_findings)
                if act_findings:
                    viols.append({
                        "code": "active_content",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: disallowed active content ({', '.join(dict.fromkeys(act_findings))})",
                    })
                if onum == base_cat_xref or obj_type == _PdfName("/Catalog"):
                    for ck in diff_dict.items:
                        if ck not in ("/Metadata", "/AcroForm"):
                            viols.append({
                                "code": "active_content",
                                "revision": rno,
                                "object": onum,
                                "message": f"revision {rno}: Catalog key {ck} modified after policy revision",
                            })
                if _contains_oc_key(diff_dict):
                    viols.append({
                        "code": "ocg_tampering",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: /OC optional content added after policy revision",
                    })
                if "/Group" in diff_dict:
                    grp = _resolve_pdf_val(rev_doc, diff_dict.get("/Group"))
                    if isinstance(grp, _PdfDict) and grp.get("/S") == _PdfName("/Transparency"):
                        viols.append({
                            "code": "extgstate_forbidden",
                            "revision": rno,
                            "object": onum,
                            "message": f"revision {rno}, object {onum}: transparency /Group added after policy revision",
                        })
                if "/SeparationInfo" in diff_dict:
                    viols.append({
                        "code": "disallowed_colorspace",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: /SeparationInfo added after policy revision",
                    })
                if "/Resources" in diff_dict:
                    _audit_resources_dict(
                        rev_doc,
                        _resolve_pdf_val(rev_doc, diff_dict.get("/Resources")),
                        _resolve_pdf_val(base_doc, base_val.get("/Resources")),
                        rno,
                        onum,
                        viols,
                    )
            else:
                # New object or modified non-Catalog/non-Page object: full allow-list + active-content scan.
                act_findings = []
                _scan_dict_active_content(val, is_root_stream=obj.has_stream, findings=act_findings)
                if act_findings:
                    viols.append({
                        "code": "active_content",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: disallowed active content ({', '.join(dict.fromkeys(act_findings))})",
                    })

                if isinstance(obj_type, _PdfName):
                    if obj_type.name not in _ALLOWED_OBJECT_TYPES:
                        viols.append({
                            "code": "active_content",
                            "revision": rno,
                            "object": onum,
                            "message": f"revision {rno}, object {onum}: object /Type {obj_type.name} is not on the allow-list",
                        })
                    elif obj_type.name == "/XObject":
                        if not isinstance(obj_subtype, _PdfName) or obj_subtype.name not in _ALLOWED_XOBJECT_SUBTYPES:
                            viols.append({
                                "code": "active_content",
                                "revision": rno,
                                "object": onum,
                                "message": f"revision {rno}, object {onum}: XObject /Subtype {getattr(obj_subtype, 'name', obj_subtype)!r} is not allowed",
                            })
                    elif obj_type.name == "/Font":
                        if not isinstance(obj_subtype, _PdfName) or obj_subtype.name not in _ALLOWED_FONT_SUBTYPES:
                            viols.append({
                                "code": "active_content",
                                "revision": rno,
                                "object": onum,
                                "message": f"revision {rno}, object {onum}: Font /Subtype {getattr(obj_subtype, 'name', obj_subtype)!r} is not allowed",
                            })
                    elif obj_type.name == "/Metadata":
                        if obj_subtype != _PdfName("/XML"):
                            viols.append({
                                "code": "active_content",
                                "revision": rno,
                                "object": onum,
                                "message": f"revision {rno}, object {onum}: Metadata /Subtype must be /XML",
                            })
                    elif obj_type.name == "/Annot":
                        if obj_subtype != _PdfName("/Widget") or onum not in base_widget_xrefs:
                            viols.append({
                                "code": "annot_added",
                                "revision": rno,
                                "object": onum,
                                "message": f"revision {rno}, object {onum}: new or non-widget annotation is forbidden after policy revision",
                            })

                # Strict /Subtype allow-list even when /Type is omitted.
                if isinstance(obj_subtype, _PdfName) and obj_subtype.name not in _ALLOWED_SUBTYPES:
                    viols.append({
                        "code": "active_content",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: /Subtype {obj_subtype.name} is not on the allow-list",
                    })
                if obj_type is None and obj_subtype == _PdfName("/Widget") and onum not in base_widget_xrefs:
                    viols.append({
                        "code": "annot_added",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: new widget annotation is forbidden after policy revision",
                    })

                # /OC on any new/changed object (Form XObject, Image XObject, Annot, etc.).
                if _contains_oc_key(val):
                    viols.append({
                        "code": "ocg_tampering",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: /OC optional content forbidden on new/changed content",
                    })

                # Transparency /Group on newly added/changed Form XObject.
                if obj_subtype == _PdfName("/Form") and "/Group" in val:
                    grp = _resolve_pdf_val(rev_doc, val.get("/Group"))
                    if isinstance(grp, _PdfDict) and grp.get("/S") == _PdfName("/Transparency"):
                        viols.append({
                            "code": "extgstate_forbidden",
                            "revision": rno,
                            "object": onum,
                            "message": f"revision {rno}, object {onum}: transparency /Group forbidden on new Form XObject",
                        })

                # ExtGState checks: any /Type /ExtGState OR non-Image dict (including nested dicts) with ExtGState keys.
                gs_findings: list[str] = []
                _scan_nested_extgstate(val, gs_findings)
                if gs_findings:
                    viols.append({
                        "code": "extgstate_forbidden",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: disallowed ExtGState ({', '.join(dict.fromkeys(gs_findings))})",
                    })

                # Separation / DeviceN colorspace anywhere in new/changed non-Catalog/non-Page objects.
                base_dict_items = base_val.items if isinstance(base_val, _PdfDict) else {}
                changed_for_cs = _PdfDict(items={k: v for k, v in val.items.items() if base_dict_items.get(k) != v})
                hit_cs = _contains_disallowed_colorspace(changed_for_cs, rev_doc)
                if hit_cs:
                    viols.append({
                        "code": "disallowed_colorspace",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: disallowed colorspace {hit_cs} on new/changed content",
                    })

                # Resources dict (either standalone or nested inside a Form XObject).
                if "/Resources" in val:
                    base_res = _resolve_pdf_val(base_doc, base_val.get("/Resources")) if isinstance(base_val, _PdfDict) else None
                    _audit_resources_dict(rev_doc, _resolve_pdf_val(rev_doc, val.get("/Resources")), base_res, rno, onum, viols)
                elif any(k in val for k in ("/ExtGState", "/ColorSpace", "/Properties", "/XObject", "/Font")):
                    # Standalone Resources dictionary (e.g. `3 0 obj <</Font ... /ExtGState ...>>`).
                    if obj_type is None:
                        _audit_resources_dict(rev_doc, val, base_val if isinstance(base_val, _PdfDict) else None, rno, onum, viols)

                # Widget / Annotation tampering checks (/F, /AP/R, /AP/D, /RV, /A, /V vs /AS, frozen keys).
                is_widget_obj = obj_type == _PdfName("/Annot") or obj_subtype == _PdfName("/Widget") or onum in base_annot_xrefs
                if is_widget_obj:
                    audited_widgets.add(onum)
                    _audit_widget_dict(rev_doc, base_doc, val, base_val if isinstance(base_val, _PdfDict) else None, rno, onum, viols)
                elif "/RV" in val:
                    # Also reject /RV on separate non-merged AcroForm parent field dicts.
                    viols.append({
                        "code": "annot_rich_text",
                        "revision": rno,
                        "object": onum,
                        "message": f"revision {rno}, object {onum}: rich text value /RV is forbidden",
                    })

        elif isinstance(val, list):
            # Standalone array object (e.g. indirect ColorSpace `[/Separation ...]` or Actions array).
            act_findings = []
            _scan_dict_active_content(val, is_root_stream=False, findings=act_findings)
            if act_findings:
                viols.append({
                    "code": "active_content",
                    "revision": rno,
                    "object": onum,
                    "message": f"revision {rno}, object {onum}: disallowed active content ({', '.join(dict.fromkeys(act_findings))})",
                })
            hit_cs = _contains_disallowed_colorspace(val, rev_doc)
            if hit_cs:
                viols.append({
                    "code": "disallowed_colorspace",
                    "revision": rno,
                    "object": onum,
                    "message": f"revision {rno}, object {onum}: disallowed colorspace {hit_cs} on new/changed content",
                })

        # 3. Content stream & Form XObject operator checks (`0 w`, `/OC BDC`, `3 Tr`, `gs`/`cs` resource resolution).
        if obj.has_stream and isinstance(val, _PdfDict):
            obj_subtype = val.get("/Subtype")
            is_form = obj_subtype == _PdfName("/Form")
            is_new_cs = onum in new_content_xrefs
            is_page_cs = is_new_cs or (onum in all_rev_page_cs)
            if is_form or is_page_cs:
                try:
                    decoded_stream = rev_doc.xref_stream(onum)
                except Exception:  # noqa: BLE001
                    decoded_stream = b""
                if decoded_stream:
                    ops = _scan_content_stream_ops(decoded_stream)
                    if ops["zero_line_width"]:
                        viols.append({
                            "code": "zero_line_width",
                            "revision": rno,
                            "object": onum,
                            "message": f"revision {rno}, object {onum}: `0 w` (device minimum hairline) forbidden in new content",
                        })
                    if ops["oc_marked_content"]:
                        viols.append({
                            "code": "ocg_tampering",
                            "revision": rno,
                            "object": onum,
                            "message": f"revision {rno}, object {onum}: `/OC` marked content forbidden in new content",
                        })
                    if is_form and onum in widget_ap_xrefs and ops["has_tr3"]:
                        viols.append({
                            "code": "invisible_text_in_appearance",
                            "revision": rno,
                            "object": onum,
                            "message": f"revision {rno}, object {onum}: invisible text (`3 Tr`) forbidden inside widget appearance stream",
                        })
                    if ops["has_tr3"] and ops["has_path_paint"]:
                        viols.append({
                            "code": "invisible_text_over_paths",
                            "revision": rno,
                            "object": onum,
                            "message": f"revision {rno}, object {onum}: invisible text (`3 Tr`) combined with visible vector paths",
                        })
                    # For newly added streams and Form XObjects, also block reuse of pre-existing disallowed ExtGState/ColorSpace.
                    if (is_form or is_new_cs) and (ops["used_gs"] or ops["used_cs"]):
                        res_dict = (
                            _resolve_pdf_val(rev_doc, val.get("/Resources"))
                            if is_form
                            else _page_resources_dict(rev_doc, new_content_xrefs[onum])
                        )
                        if isinstance(res_dict, _PdfDict):
                            if ops["used_gs"]:
                                egs = _resolve_pdf_val(rev_doc, res_dict.get("/ExtGState"))
                                if isinstance(egs, _PdfDict):
                                    for gname in sorted(ops["used_gs"]):
                                        gs_obj = _resolve_pdf_val(rev_doc, egs.get(gname))
                                        if isinstance(gs_obj, _PdfDict):
                                            gs_f: list[str] = []
                                            _check_extgstate_dict(gs_obj, gs_f)
                                            if gs_f:
                                                viols.append({
                                                    "code": "extgstate_forbidden",
                                                    "revision": rno,
                                                    "object": onum,
                                                    "message": f"revision {rno}, object {onum}: new content uses disallowed ExtGState {gname} ({', '.join(gs_f)})",
                                                })
                            if ops["used_cs"]:
                                css = _resolve_pdf_val(rev_doc, res_dict.get("/ColorSpace"))
                                if isinstance(css, _PdfDict):
                                    for cname in sorted(ops["used_cs"]):
                                        hit = _contains_disallowed_colorspace(css.get(cname), rev_doc)
                                        if hit:
                                            viols.append({
                                                "code": "disallowed_colorspace",
                                                "revision": rno,
                                                "object": onum,
                                                "message": f"revision {rno}, object {onum}: new content uses disallowed colorspace {hit} ({cname})",
                                            })

    # Also audit any pre-existing widget whose indirect /AP or /AP/N target changed even if the widget dict itself wasn't rewritten.
    for wx in sorted(base_widget_xrefs - audited_widgets):
        cur_w = _parse_doc_xref_value(rev_doc, wx)
        base_w = _parse_doc_xref_value(base_doc, wx)
        if not isinstance(cur_w, _PdfDict) or not isinstance(base_w, _PdfDict):
            continue
        cur_ap = _resolve_pdf_val(rev_doc, cur_w.get("/AP"))
        base_ap = _resolve_pdf_val(base_doc, base_w.get("/AP"))
        cur_ap_n = _resolve_pdf_val(rev_doc, cur_ap.get("/N")) if isinstance(cur_ap, _PdfDict) else None
        base_ap_n = _resolve_pdf_val(base_doc, base_ap.get("/N")) if isinstance(base_ap, _PdfDict) else None
        if cur_w != base_w or cur_ap != base_ap or cur_ap_n != base_ap_n:
            _audit_widget_dict(rev_doc, base_doc, cur_w, base_w, rno, wx, viols)

    return viols


def _audit_resources_dict(
    rev_doc: pymupdf.Document,
    res_val: Any,
    base_res_val: Any,
    rno: int,
    owner_xref: int,
    viols: list[dict],
) -> None:
    """Check newly added/changed entries in a `/Resources` dictionary (`/ExtGState`, `/ColorSpace`, `/Properties`)."""
    if not isinstance(res_val, _PdfDict):
        return
    base_res = base_res_val if isinstance(base_res_val, _PdfDict) else _PdfDict()

    # /ExtGState subdict
    egs = _resolve_pdf_val(rev_doc, res_val.get("/ExtGState"))
    base_egs = _resolve_pdf_val(rev_doc, base_res.get("/ExtGState")) if "/ExtGState" in base_res else None
    if isinstance(egs, _PdfDict):
        base_egs_items = base_egs.items if isinstance(base_egs, _PdfDict) else {}
        for k, v in egs.items.items():
            if base_egs_items.get(k) == v:
                continue
            gs_obj = _resolve_pdf_val(rev_doc, v)
            if isinstance(gs_obj, _PdfDict):
                gs_findings: list[str] = []
                _check_extgstate_dict(gs_obj, gs_findings)
                if gs_findings:
                    viols.append({
                        "code": "extgstate_forbidden",
                        "revision": rno,
                        "object": owner_xref,
                        "message": f"revision {rno}, object {owner_xref}: disallowed ExtGState {k} ({', '.join(gs_findings)})",
                    })

    # /ColorSpace subdict
    cs_sub = _resolve_pdf_val(rev_doc, res_val.get("/ColorSpace"))
    base_cs_sub = _resolve_pdf_val(rev_doc, base_res.get("/ColorSpace")) if "/ColorSpace" in base_res else None
    if isinstance(cs_sub, _PdfDict):
        base_cs_items = base_cs_sub.items if isinstance(base_cs_sub, _PdfDict) else {}
        for k, v in cs_sub.items.items():
            if base_cs_items.get(k) == v:
                continue
            hit = _contains_disallowed_colorspace(v, rev_doc)
            if hit:
                viols.append({
                    "code": "disallowed_colorspace",
                    "revision": rno,
                    "object": owner_xref,
                    "message": f"revision {rno}, object {owner_xref}: disallowed colorspace {hit} in /Resources /ColorSpace {k}",
                })

    # /Properties subdict (OCG / OCMD)
    props = _resolve_pdf_val(rev_doc, res_val.get("/Properties"))
    base_props = _resolve_pdf_val(rev_doc, base_res.get("/Properties")) if "/Properties" in base_res else None
    if isinstance(props, _PdfDict):
        base_prop_items = base_props.items if isinstance(base_props, _PdfDict) else {}
        for k, v in props.items.items():
            if base_prop_items.get(k) == v:
                continue
            po = _resolve_pdf_val(rev_doc, v)
            if isinstance(po, _PdfDict) and _contains_oc_key(po):
                viols.append({
                    "code": "ocg_tampering",
                    "revision": rno,
                    "object": owner_xref,
                    "message": f"revision {rno}, object {owner_xref}: /OC layer property {k} added after policy revision",
                })


def _audit_widget_dict(
    rev_doc: pymupdf.Document,
    base_doc: pymupdf.Document,
    val: _PdfDict,
    base_val: _PdfDict | None,
    rno: int,
    onum: int,
    viols: list[dict],
) -> None:
    """Enforce widget/annotation `/F`, `/AP/R`, `/AP/D`, `/RV`, `/OC`, and frozen geometry/flags."""
    # /F annotation flags: must have Print (bit 3 = 4) and none of Hidden/NoView/Invisible/ToggleNoView,
    # and must not change from base_rev!
    f_raw = val.get("/F", 0)
    f_int = int(f_raw) if isinstance(f_raw, int) and not isinstance(f_raw, bool) else -1
    if f_int < 0 or (f_int & _ANNOT_FLAG_PRINT) == 0 or (f_int & _ANNOT_FORBIDDEN_MASK) != 0:
        viols.append({
            "code": "annot_flag_tampered",
            "revision": rno,
            "object": onum,
            "message": f"revision {rno}, widget {onum}: disallowed annotation /F flags ({f_int})",
        })
    if base_val is not None:
        bf_raw = base_val.get("/F", 0)
        bf_int = int(bf_raw) if isinstance(bf_raw, int) and not isinstance(bf_raw, bool) else 0
        if f_int != bf_int:
            viols.append({
                "code": "annot_flag_tampered",
                "revision": rno,
                "object": onum,
                "message": f"revision {rno}, widget {onum}: annotation /F flags changed ({bf_int} -> {f_int})",
            })
        # Frozen widget keys (/Rect, /P, /T, /FT, /Subtype, effective /Ff).
        for fk in ("/Rect", "/P", "/T", "/FT", "/Subtype"):
            if val.get(fk) != base_val.get(fk):
                viols.append({
                    "code": "annot_tampered",
                    "revision": rno,
                    "object": onum,
                    "message": f"revision {rno}, widget {onum}: frozen key {fk} modified after policy revision",
                })
        bff = base_val.get("/Ff", 0)
        rff = val.get("/Ff", 0)
        if bff != rff:
            viols.append({
                "code": "annot_tampered",
                "revision": rno,
                "object": onum,
                "message": f"revision {rno}, widget {onum}: field flags /Ff modified after policy revision",
            })

    # /RV (Rich Text Value) and /DS (Default Style) forbidden.
    if "/RV" in val or "/DS" in val:
        viols.append({
            "code": "annot_rich_text",
            "revision": rno,
            "object": onum,
            "message": f"revision {rno}, widget {onum}: rich text value /RV is forbidden",
        })

    # /A (Annotation action) forbidden when added or changed after policy revision.
    if "/A" in val and (base_val is None or val.get("/A") != base_val.get("/A")):
        viols.append({
            "code": "active_content",
            "revision": rno,
            "object": onum,
            "message": f"revision {rno}, widget {onum}: annotation action /A is forbidden after policy revision",
        })

    # Button widgets (/FT /Btn): /V and /AS appearance state must agree.
    if val.get("/FT") == _PdfName("/Btn") and "/V" in val and "/AS" in val:
        v_name, as_name = val.get("/V"), val.get("/AS")
        if isinstance(v_name, _PdfName) and isinstance(as_name, _PdfName) and v_name != as_name:
            viols.append({
                "code": "appearance_value_mismatch",
                "revision": rno,
                "object": onum,
                "message": f"revision {rno}, widget {onum}: button /V disagrees with appearance state /AS",
            })

    # /AP rollover (/R), down (/D), or unauthorized /N sub-states forbidden.
    ap = _resolve_pdf_val(rev_doc, val.get("/AP"))
    if isinstance(ap, _PdfDict):
        if "/R" in ap:
            viols.append({
                "code": "annot_ap_state",
                "revision": rno,
                "object": onum,
                "message": f"revision {rno}, widget {onum}: rollover appearance /AP /R is forbidden",
            })
        if "/D" in ap:
            viols.append({
                "code": "annot_ap_state",
                "revision": rno,
                "object": onum,
                "message": f"revision {rno}, widget {onum}: down appearance /AP /D is forbidden",
            })
        if base_val is not None:
            base_ap = _resolve_pdf_val(base_doc, base_val.get("/AP"))
            if isinstance(base_ap, _PdfDict):
                rn = _resolve_pdf_val(rev_doc, ap.get("/N"))
                bn = _resolve_pdf_val(base_doc, base_ap.get("/N"))
                if (
                    isinstance(rn, _PdfDict)
                    and rn.get("/Subtype") != _PdfName("/Form")
                    and isinstance(bn, _PdfDict)
                    and bn.get("/Subtype") != _PdfName("/Form")
                ):
                    extra_states = set(rn.items) - set(bn.items)
                    if extra_states:
                        viols.append({
                            "code": "annot_ap_state",
                            "revision": rno,
                            "object": onum,
                            "message": f"revision {rno}, widget {onum}: unauthorized /AP /N state(s) added ({', '.join(sorted(extra_states))})",
                        })


# ------------------------------------------------------------------ native image & print-intent render helpers
def _image_filters(doc: pymupdf.Document, xref: int) -> list[str]:
    try:
        ft, fv = doc.xref_get_key(xref, "Filter")
    except Exception:  # noqa: BLE001
        return []
    if ft == "name":
        return [fv.lstrip("/")]
    if ft == "array":
        return [tok.lstrip("/") for tok in fv.strip("[]").replace("/", " /").split() if tok.startswith("/")]
    return []


def _image_signature(doc: pymupdf.Document, xref: int) -> tuple[bytes, str]:
    try:
        raw_s = doc.xref_stream_raw(xref)
    except Exception:  # noqa: BLE001
        raw_s = b""
    try:
        obj_s = doc.xref_object(xref, compressed=True)
    except Exception:  # noqa: BLE001
        obj_s = ""
    return raw_s, obj_s


def _raw_jpeg_bytes(doc: pymupdf.Document, xref: int) -> bytes | None:
    """Return raw JPEG bitstream for a DCTDecode image XObject, peeling any preceding filters."""
    filters = _image_filters(doc, xref)
    if not filters or filters[-1] != "DCTDecode":
        return None
    try:
        data = doc.xref_stream_raw(xref)
    except Exception:  # noqa: BLE001
        return None
    for flt in filters[:-1]:
        try:
            if flt in ("FlateDecode", "Fl"):
                data = zlib.decompress(data)
            elif flt in ("ASCIIHexDecode", "AHx"):
                cleaned = re.sub(rb"\s+", b"", data.split(b">", 1)[0])
                if len(cleaned) % 2:
                    cleaned += b"0"
                data = bytes.fromhex(cleaned.decode("ascii"))
            elif flt in ("ASCII85Decode", "A85"):
                data = base64.a85decode(data, adobe=True)
            else:
                return None
        except Exception:  # noqa: BLE001
            return None
    return data


def _parse_jpeg_mcu_size(data: bytes) -> tuple[int, int] | None:
    """Compute JPEG MCU grid `(8 * Hmax, 8 * Vmax)` in image pixels directly from SOF sampling factors.

    Returns `None` if `data` is not a valid JPEG bitstream or lacks a valid SOF segment.
    """
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    pos = 2
    while pos < n:
        if data[pos] != 0xFF:
            return None
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return None
        marker = data[pos]
        pos += 1
        if marker == 0x00 or marker in (0xD9, 0xDA):  # stuffed byte, EOI, or SOS before SOF
            return None
        if marker in _JPEG_STANDALONE_MARKERS:
            continue
        if pos + 2 > n:
            return None
        seg_len = (data[pos] << 8) | data[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            return None
        if marker in _JPEG_SOF_MARKERS:
            if seg_len < 8:
                return None
            nf = data[pos + 7]
            if nf < 1 or seg_len < 8 + 3 * nf:
                return None
            h_max = 0
            v_max = 0
            for i in range(nf):
                hv = data[pos + 8 + 3 * i + 1]
                hi = (hv >> 4) & 0x0F
                vi = hv & 0x0F
                if not (1 <= hi <= 4 and 1 <= vi <= 4):
                    return None
                if hi > h_max:
                    h_max = hi
                if vi > v_max:
                    v_max = vi
            # Per ITU-T T.81 §A.2.2, non-interleaved single-component scans use 8x8 MCUs.
            if nf == 1:
                return (8, 8)
            return (8 * h_max, 8 * v_max)
        pos += seg_len
    return None


def _mcu_pixel_rect_for(pl: Placement, rect: pymupdf.Rect, mcu_w: int, mcu_h: int) -> PixelRect:
    """Smallest pixel rect covering `rect` in `pl`'s image space, snapped outward to `(mcu_w, mcu_h)`."""
    r = pymupdf.Rect(rect)
    pts = [pl.page_to_pixel(pt) for pt in (r.tl, r.tr, r.bl, r.br)]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    raw_x0 = math.floor(min(xs) + 1e-6)
    raw_y0 = math.floor(min(ys) + 1e-6)
    raw_x1 = math.ceil(max(xs) - 1e-6)
    raw_y1 = math.ceil(max(ys) - 1e-6)
    if raw_x1 <= 0 or raw_y1 <= 0 or raw_x0 >= pl.width or raw_y0 >= pl.height:
        return PixelRect(0, 0, 0, 0)
    ix0 = max(0, raw_x0)
    iy0 = max(0, raw_y0)
    ix1 = min(pl.width, raw_x1)
    iy1 = min(pl.height, raw_y1)
    if mcu_w > 1:
        ix0 = (ix0 // mcu_w) * mcu_w
        ix1 = -((-ix1) // mcu_w) * mcu_w
    if mcu_h > 1:
        iy0 = (iy0 // mcu_h) * mcu_h
        iy1 = -((-iy1) // mcu_h) * mcu_h
    return PixelRect(max(0, ix0), max(0, iy0), min(pl.width, ix1), min(pl.height, iy1))


def _page_dct_mcu_grids(base_doc: pymupdf.Document, bp: pymupdf.Page) -> list[tuple[Placement, int, int]]:
    """Compute `(placement, mcu_w, mcu_h)` from the JPEG SOF header of each DCTDecode image drawn on `bp`."""
    out: list[tuple[Placement, int, int]] = []
    for pl in placements(bp):
        if pl.xref <= 0:
            continue
        raw_jpg = _raw_jpeg_bytes(base_doc, pl.xref)
        if raw_jpg is None:
            continue
        mcu = _parse_jpeg_mcu_size(raw_jpg)
        if mcu is not None:
            out.append((pl, mcu[0], mcu[1]))
    return out


def _expand_allowed_rect_for_dct(
    rect: pymupdf.Rect,
    dct_grids: list[tuple[Placement, int, int]],
) -> pymupdf.Rect:
    """Expand `rect` (unrotated page space) outward to every intersecting base DCTDecode image's MCU grid."""
    expanded = pymupdf.Rect(rect)
    for pl, mcu_w, mcu_h in dct_grids:
        if (rect & pl.bbox).is_empty:
            continue
        pr = _mcu_pixel_rect_for(pl, rect, mcu_w, mcu_h)
        if not pr.is_empty():
            expanded |= pl.page_rect_of(pr)
    return expanded


def _check_page_images_native(
    base_doc: pymupdf.Document,
    bp: pymupdf.Page,
    final_doc: pymupdf.Document,
    fp: pymupdf.Page,
    page_fields: list[PolicyField],
    dilate_pt: float,
    page_num: int,
    *,
    dct_mcu_by_xref: dict[int, tuple[int, int]] | None = None,
) -> list[dict]:
    """Compare any changed/re-encoded page images at native image resolution outside allowed/MCU-expanded rects."""
    viols: list[dict] = []
    bps = placements(bp)
    fps = placements(fp)

    allowed_rects = [pymupdf.Rect(pf.rect) for pf in page_fields]
    allowed_dilated = [r + (-dilate_pt, -dilate_pt, dilate_pt, dilate_pt) for r in allowed_rects]

    def _rect_covered(r: pymupdf.Rect) -> bool:
        return any(ar.contains(r) for ar in allowed_dilated)

    # Check if placements were removed or added outside allowed rects.
    if len(fps) < len(bps):
        viols.append({
            "code": "background_reencoded",
            "page": page_num,
            "message": f"page {page_num}: background image removed after policy revision",
        })
        return viols

    if len(fps) > len(bps):
        for extra in fps[len(bps) :]:
            if not _rect_covered(extra.bbox):
                filters = _image_filters(final_doc, extra.xref) if extra.xref else []
                is_lossy = any(f in _LOSSY_FILTERS for f in filters)
                viols.append({
                    "code": "background_reencoded" if is_lossy else "outside_edit",
                    "page": page_num,
                    "message": (
                        f"page {page_num}: background re-encoded (new image placed outside allowed regions)"
                        if is_lossy
                        else f"page {page_num}: new image placed outside allowed regions"
                    ),
                })

    for b_pl, f_pl in zip(bps, fps):
        if b_pl.xref == 0 and f_pl.xref == 0:
            continue
        if b_pl.xref == 0 or f_pl.xref == 0:
            viols.append({
                "code": "outside_edit",
                "page": page_num,
                "message": f"page {page_num}: image XObject replaced with inline image after policy revision",
            })
            continue

        # Always check attached /SMask and /Mask streams (whether or not the main image changed).
        for mk in ("SMask", "Mask"):
            bt, bv = base_doc.xref_get_key(b_pl.xref, mk)
            ft, fv = final_doc.xref_get_key(f_pl.xref, mk)
            if bt == "xref" and ft == "xref":
                bm_x, fm_x = int(bv.split()[0]), int(fv.split()[0])
                if _image_signature(base_doc, bm_x) != _image_signature(final_doc, fm_x):
                    bm_filters = _image_filters(base_doc, bm_x)
                    fm_filters = _image_filters(final_doc, fm_x)
                    m_grid = (1, 1)
                    if bm_filters and bm_filters[-1] == "DCTDecode" and fm_filters and fm_filters[-1] == "DCTDecode":
                        raw_m = _raw_jpeg_bytes(base_doc, bm_x)
                        m_mcu = _parse_jpeg_mcu_size(raw_m) if raw_m else None
                        if m_mcu is not None:
                            m_grid = m_mcu
                    _compare_native_image_pair(
                        base_doc, bm_x, final_doc, fm_x, b_pl, allowed_rects, page_num, viols, mcu_grid=m_grid
                    )
            elif (bt == "xref") != (ft == "xref"):
                viols.append({
                    "code": "outside_edit",
                    "page": page_num,
                    "message": f"page {page_num}: image /{mk} added or removed after policy revision",
                })

        b_raw, b_obj = _image_signature(base_doc, b_pl.xref)
        f_raw, f_obj = _image_signature(final_doc, f_pl.xref)
        geom_diff = (
            b_pl.width != f_pl.width
            or b_pl.height != f_pl.height
            or max(abs(a - b) for a, b in zip(b_pl.matrix, f_pl.matrix)) > 1e-3
        )
        if b_raw == f_raw and b_obj == f_obj and not geom_diff:
            continue

        b_filters = _image_filters(base_doc, b_pl.xref)
        f_filters = _image_filters(final_doc, f_pl.xref)
        is_lossy = any(f in _LOSSY_FILTERS for f in b_filters) or any(f in _LOSSY_FILTERS for f in f_filters)
        if geom_diff:
            viols.append({
                "code": "background_reencoded" if is_lossy else "outside_edit",
                "page": page_num,
                "message": f"page {page_num}: background re-encoded (image dimensions or placement changed)",
            })
            continue

        # Only DCTDecode images (in both base and final) expand native pixels outward to the base SOF MCU grid.
        mcu_grid = (1, 1)
        if b_filters and b_filters[-1] == "DCTDecode" and f_filters and f_filters[-1] == "DCTDecode":
            if dct_mcu_by_xref is not None and b_pl.xref in dct_mcu_by_xref:
                mcu_grid = dct_mcu_by_xref[b_pl.xref]
            else:
                raw_jpg = _raw_jpeg_bytes(base_doc, b_pl.xref)
                parsed_mcu = _parse_jpeg_mcu_size(raw_jpg) if raw_jpg else None
                if parsed_mcu is not None:
                    mcu_grid = parsed_mcu

        _compare_native_image_pair(
            base_doc,
            b_pl.xref,
            final_doc,
            f_pl.xref,
            b_pl,
            allowed_rects,
            page_num,
            viols,
            is_lossy=is_lossy,
            mcu_grid=mcu_grid,
        )

    return viols


def _compare_native_image_pair(
    base_doc: pymupdf.Document,
    b_xref: int,
    final_doc: pymupdf.Document,
    f_xref: int,
    b_pl: Placement,
    allowed_rects: list[pymupdf.Rect],
    page_num: int,
    viols: list[dict],
    *,
    is_lossy: bool | None = None,
    mcu_grid: tuple[int, int] = (1, 1),
) -> None:
    if is_lossy is None:
        bf = _image_filters(base_doc, b_xref)
        ff = _image_filters(final_doc, f_xref)
        is_lossy = any(f in _LOSSY_FILTERS for f in bf) or any(f in _LOSSY_FILTERS for f in ff)

    b_px = overlay.decode_pixels(base_doc, b_xref)
    f_px = overlay.decode_pixels(final_doc, f_xref)
    if b_px.shape != f_px.shape:
        viols.append({
            "code": "background_reencoded" if is_lossy else "outside_edit",
            "page": page_num,
            "message": f"page {page_num}: background re-encoded (decoded image shape changed)",
        })
        return

    ih, iw = b_px.shape[:2]
    imask = np.zeros((ih, iw), dtype=bool)
    pl = Placement(xref=b_xref, width=iw, height=ih, matrix=b_pl.matrix, bbox=b_pl.bbox, seq=b_pl.seq)
    mcu_w, mcu_h = mcu_grid
    for r in allowed_rects:
        pr = _mcu_pixel_rect_for(pl, r, mcu_w, mcu_h)
        if not pr.is_empty():
            imask[pr.y0 : pr.y1, pr.x0 : pr.x1] = True

    diff = (np.maximum(b_px, f_px) - np.minimum(b_px, f_px)).max(axis=2)
    outside = np.where(imask, 0, diff)
    bad = outside > 0
    n_bad = int(bad.sum())
    if n_bad > 0:
        max_d = int(outside.max())
        if is_lossy:
            viols.append({
                "code": "background_reencoded",
                "page": page_num,
                "pixels": n_bad,
                "max_diff": max_d,
                "message": (
                    f"page {page_num}: background re-encoded "
                    f"(lossy image changed {n_bad} native pixel(s) outside allowed regions, max diff {max_d})"
                ),
            })
        else:
            viols.append({
                "code": "outside_edit",
                "page": page_num,
                "pixels": n_bad,
                "max_diff": max_d,
                "message": (
                    f"page {page_num}: {n_bad} native image pixel(s) modified outside allowed regions "
                    f"(max diff {max_d})"
                ),
            })


def _apply_ocg_print_state(doc: pymupdf.Document) -> None:
    """Apply every OCG's `/Usage /Print /PrintState` to MuPDF's live layer state for Print rendering."""
    pdf = mupdf.pdf_document_from_fz_document(doc.this)
    n_layers = mupdf.pdf_count_layers(pdf)
    if n_layers <= 0:
        return
    # Read /OCProperties /OCGs in exact document order so unnamed/duplicate-named OCGs map 1:1.
    cat = _parse_doc_xref_value(doc, doc.pdf_catalog())
    ocg_xrefs: list[int] = []
    if isinstance(cat, _PdfDict):
        ocp = _resolve_pdf_val(doc, cat.get("/OCProperties"))
        if isinstance(ocp, _PdfDict):
            arr = _resolve_pdf_val(doc, ocp.get("/OCGs"))
            if isinstance(arr, list):
                ocg_xrefs = [item.obj_num for item in arr if isinstance(item, _PdfRef)]

    print_state_by_idx: dict[int, int] = {}
    print_state_by_name: dict[str, int] = {}
    for idx, xref in enumerate(ocg_xrefs):
        od = _parse_doc_xref_value(doc, xref)
        if not isinstance(od, _PdfDict):
            continue
        usage = _resolve_pdf_val(doc, od.get("/Usage"))
        if not isinstance(usage, _PdfDict):
            continue
        pr = _resolve_pdf_val(doc, usage.get("/Print"))
        if not isinstance(pr, _PdfDict):
            continue
        ps = pr.get("/PrintState")
        state = 1 if ps == _PdfName("/ON") else (0 if ps == _PdfName("/OFF") else None)
        if state is not None:
            print_state_by_idx[idx] = state
            nm = od.get("/Name")
            if isinstance(nm, _PdfStr):
                try:
                    print_state_by_name[nm.data.decode("utf-8", errors="replace")] = state
                except Exception:  # noqa: BLE001
                    pass

    for i in range(n_layers):
        if i in print_state_by_idx:
            mupdf.pdf_enable_layer(pdf, i, print_state_by_idx[i])
        else:
            lname = mupdf.pdf_layer_name(pdf, i)
            if lname in print_state_by_name:
                mupdf.pdf_enable_layer(pdf, i, print_state_by_name[lname])


def _render_print_intent(doc: pymupdf.Document, pno: int, zoom: float) -> np.ndarray:
    """Render page `pno` at `zoom` using MuPDF native Print usage (Print-flagged annots + OCG Print state)."""
    pdf = mupdf.pdf_document_from_fz_document(doc.this)
    page = mupdf.pdf_load_page(pdf, pno)
    ctm = mupdf.FzMatrix(zoom, 0, 0, zoom, 0, 0)
    fz_pix = mupdf.pdf_new_pixmap_from_page_with_usage(page, ctm, mupdf.fz_device_rgb(), 0, "Print", mupdf.FZ_CROP_BOX)
    pix = pymupdf.Pixmap(fz_pix)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


# ------------------------------------------------------------------ diff clustering & PNG rendering
def _diff_regions(
    bad: np.ndarray,
    diff: np.ndarray,
    page: pymupdf.Page,
    zoom: float,
) -> tuple[list[dict], list[tuple[int, int, int, int]]]:
    """Cluster violating pixels into tight bounding boxes in both unrotated page and pixel spaces."""
    k = max(3, int(round(4.0 * zoom)))
    if k % 2 == 0:
        k += 1
    clustered = cv2.dilate(bad.astype(np.uint8), np.ones((k, k), np.uint8))
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clustered, connectivity=8)
    regions: list[dict] = []
    px_boxes: list[tuple[int, int, int, int]] = []
    for lbl in range(1, n_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        sub_bad = bad[by : by + bh, bx : bx + bw] & (labels[by : by + bh, bx : bx + bw] == lbl)
        ys, xs = np.nonzero(sub_bad)
        if len(ys) == 0:
            continue
        px0 = bx + int(xs.min())
        py0 = by + int(ys.min())
        px1 = bx + int(xs.max()) + 1
        py1 = by + int(ys.max()) + 1
        sub_diff = diff[by : by + bh, bx : bx + bw][sub_bad]
        disp_rect = pymupdf.Rect(px0 / zoom, py0 / zoom, px1 / zoom, py1 / zoom)
        unrot = rect_from_displayed(page, disp_rect)
        regions.append({
            "page": page.number + 1,
            "rect": [round(float(v), 2) for v in unrot],
            "pixels": int(len(ys)),
            "max_diff": int(sub_diff.max()),
        })
        px_boxes.append((px0, py0, px1, py1))
    regions.sort(key=lambda r: (r["rect"][1], r["rect"][0]))
    return regions, px_boxes


def _render_diff_png(
    final_rgb: np.ndarray,
    bad: np.ndarray,
    allowed_px_boxes: list[tuple[int, int, int, int]],
    bad_px_boxes: list[tuple[int, int, int, int]],
    out_path: str,
) -> None:
    vis = final_rgb.copy()
    h, w = vis.shape[:2]
    if bad.any():
        red = np.array([255, 40, 40], dtype=np.float32)
        vis[bad] = np.clip(vis[bad].astype(np.float32) * 0.4 + red * 0.6, 0, 255).astype(np.uint8)
    for x0, y0, x1, y1 in allowed_px_boxes:
        cv2.rectangle(vis, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), (0, 160, 0), 2)
    pad = 4
    for x0, y0, x1, y1 in bad_px_boxes:
        rx0 = max(0, x0 - pad)
        ry0 = max(0, y0 - pad)
        rx1 = min(w - 1, x1 + pad)
        ry1 = min(h - 1, y1 + pad)
        cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), (220, 0, 0), 3)
    parent = Path(out_path).parent
    if str(parent):
        parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(vis).save(out_path)


# ------------------------------------------------------------------ text, drawings, OCR & widget extraction
def _normalize_visual_text(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


_OCR_CONFUSABLE = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1", "i": "1", "S": "5", "s": "5",
                                 "B": "8", "Z": "2", "z": "2", ",": ".", "·": ".", "‐": "-", "–": "-", "—": "-", "~": "-"})


def _ocr_fold(s: str) -> str:
    """Fold characters OCR commonly confuses so that `0`/`O` or `1`/`l` alone never decide a verdict."""
    return _normalize_visual_text(s).translate(_OCR_CONFUSABLE)


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _ocr_agreement(ocr_text: str, hidden_text: str) -> str:
    """'match' | 'review' | 'mismatch'. OCR cannot settle small differences (a misread digit and a tampered digit
    look alike), so those go to a person instead of passing or failing automatically."""
    a, b = _ocr_fold(ocr_text), _ocr_fold(hidden_text)
    if a == b:
        return "match"
    if not a or not b:
        return "mismatch"
    return "review" if _edit_distance(a, b) / max(len(a), len(b)) <= 0.34 else "mismatch"


def _extract_spans_in_rect(page: pymupdf.Page, rect: pymupdf.Rect) -> list[tuple[pymupdf.Rect, str, int]]:
    """Return `(bbox, text, line_idx)` for text spans overlapping `rect` (unrotated page space)."""
    r_clip = rect + (-0.5, -0.5, 0.5, 0.5)
    info = page.get_text("dict", clip=r_clip)
    out: list[tuple[pymupdf.Rect, str, int]] = []
    line_idx = 0
    for block in info.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_idx += 1
            for span in line.get("spans", []):
                txt = span.get("text", "")
                if not txt.strip():
                    continue
                sb = pymupdf.Rect(span["bbox"])
                if sb.is_empty:
                    continue
                inter = sb & r_clip
                cx, cy = (sb.x0 + sb.x1) / 2.0, (sb.y0 + sb.y1) / 2.0
                center_in = r_clip.x0 <= cx <= r_clip.x1 and r_clip.y0 <= cy <= r_clip.y1
                if not center_in and (inter.is_empty or abs(inter) / max(abs(sb), 1e-6) < 0.5):
                    continue
                out.append((sb, txt, line_idx))
    return out


def _extract_added_text(bp: pymupdf.Page, fp: pymupdf.Page, rect: pymupdf.Rect) -> str:
    """Extract text inside `rect` that was added between `bp` and `fp`."""
    base_spans = _extract_spans_in_rect(bp, rect)
    final_spans = _extract_spans_in_rect(fp, rect)
    used_base = [False] * len(base_spans)
    lines: dict[int, list[str]] = {}
    for sb, txt, lidx in final_spans:
        stripped = txt.strip()
        matched = False
        for bi, (bb, btxt, _) in enumerate(base_spans):
            if used_base[bi]:
                continue
            if btxt.strip() == stripped and max(abs(a - b) for a, b in zip(sb, bb)) <= 2.0:
                used_base[bi] = True
                matched = True
                break
        if not matched:
            lines.setdefault(lidx, []).append(txt)
    parts = ["".join(segs).strip() for _, segs in sorted(lines.items())]
    return " ".join(p for p in parts if p).strip()


def _page_texttrace_spans(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str, int]]:
    """Return `(bbox, text, render_type)` for all texttrace spans on `page` (`render_type == 3` is `3 Tr`)."""
    out: list[tuple[pymupdf.Rect, str, int]] = []
    for sp in page.get_texttrace() or ():
        chars = sp.get("chars") or ()
        txt = "".join(chr(c[0]) for c in chars if c and c[0] > 0)
        if not txt.strip():
            continue
        sb = pymupdf.Rect(sp["bbox"])
        if sb.is_empty:
            continue
        out.append((sb, txt, int(sp.get("type", 0))))
    return out


def _added_texttrace_spans(
    base_spans: list[tuple[pymupdf.Rect, str, int]],
    final_spans: list[tuple[pymupdf.Rect, str, int]],
) -> list[tuple[pymupdf.Rect, str, int]]:
    """Return texttrace spans present in `final_spans` but not in `base_spans`."""
    used = [False] * len(base_spans)
    added: list[tuple[pymupdf.Rect, str, int]] = []
    for sb, txt, rtype in final_spans:
        stripped = txt.strip()
        matched = False
        for bi, (bb, btxt, brtype) in enumerate(base_spans):
            if used[bi]:
                continue
            if brtype == rtype and btxt.strip() == stripped and max(abs(a - b) for a, b in zip(sb, bb)) <= 2.0:
                used[bi] = True
                matched = True
                break
        if not matched:
            added.append((sb, txt, rtype))
    return added


def _spans_in_rect_text(spans: list[tuple[pymupdf.Rect, str, int]], rect: pymupdf.Rect, *, hidden: bool) -> str:
    r_clip = rect + (-0.5, -0.5, 0.5, 0.5)
    hits: list[tuple[float, float, str]] = []
    for sb, txt, rtype in spans:
        if (rtype == 3) != hidden:
            continue
        inter = sb & r_clip
        cx, cy = (sb.x0 + sb.x1) / 2.0, (sb.y0 + sb.y1) / 2.0
        center_in = r_clip.x0 <= cx <= r_clip.x1 and r_clip.y0 <= cy <= r_clip.y1
        if not center_in and (inter.is_empty or abs(inter) / max(abs(sb), 1e-6) < 0.5):
            continue
        hits.append((round(sb.y0 / 4.0), sb.x0, txt))
    hits.sort()
    return " ".join(h[2].strip() for h in hits if h[2].strip()).strip()


def _visible_drawing_rects(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str, int]]:
    """Return `(rect, draw_type, n_items)` for painted vector drawings on `page` (excluding clip-only groups)."""
    out: list[tuple[pymupdf.Rect, str, int]] = []
    for d in page.get_drawings() or ():
        dtype = str(d.get("type", ""))
        if dtype not in ("s", "f", "fs"):
            continue
        # Skip fully transparent or invisible strokes/fills.
        if dtype == "s" and d.get("color") is None:
            continue
        if dtype == "f" and d.get("fill") is None:
            continue
        r = pymupdf.Rect(d["rect"])
        if r.is_empty:
            continue
        out.append((r, dtype, len(d.get("items") or ())))
    return out


def _added_visible_drawings(bp: pymupdf.Page, fp: pymupdf.Page) -> list[pymupdf.Rect]:
    base_ds = _visible_drawing_rects(bp)
    final_ds = _visible_drawing_rects(fp)
    used = [False] * len(base_ds)
    added: list[pymupdf.Rect] = []
    for fr, ftype, fcnt in final_ds:
        matched = False
        for bi, (br, btype, bcnt) in enumerate(base_ds):
            if used[bi]:
                continue
            if btype == ftype and bcnt == fcnt and max(abs(a - b) for a, b in zip(fr, br)) <= 0.5:
                used[bi] = True
                matched = True
                break
        if not matched:
            added.append(fr)
    return added


def _ocr_text_in_rect(words: list[tuple], rect: pymupdf.Rect) -> str:
    """Filter OCR words from `pdf_patch.ocr.page_words()` falling inside `rect`."""
    hits: list[tuple[int, float, str]] = []
    for w in words:
        wr = pymupdf.Rect(w[0], w[1], w[2], w[3])
        if wr.is_empty:
            continue
        cx, cy = (wr.x0 + wr.x1) / 2.0, (wr.y0 + wr.y1) / 2.0
        center_in = rect.x0 <= cx <= rect.x1 and rect.y0 <= cy <= rect.y1
        inter = wr & rect
        if not center_in and (inter.is_empty or abs(inter) / max(abs(wr), 1e-6) < 0.5):
            continue
        hits.append((int(w[5]), float(w[0]), str(w[4])))
    hits.sort()
    return " ".join(h[2] for h in hits if h[2].strip()).strip()


def _extract_widget_value(fp: pymupdf.Page, pf: PolicyField) -> tuple[bool, object]:
    """Return `(found, value)` for any AcroForm widget matching `pf.rect` on `fp`."""
    target = pymupdf.Rect(pf.rect)
    best_widget = None
    best_overlap = 0.0
    for w in fp.widgets() or ():
        wr = pymupdf.Rect(w.rect)
        inter = wr & target
        if inter.is_empty:
            continue
        denom = min(abs(wr), abs(target))
        ratio = abs(inter) / denom if denom > 0 else 0.0
        cx, cy = (wr.x0 + wr.x1) / 2.0, (wr.y0 + wr.y1) / 2.0
        center_in = target.x0 <= cx <= target.x1 and target.y0 <= cy <= target.y1
        if (ratio >= 0.5 or center_in) and ratio >= best_overlap:
            best_overlap = ratio
            best_widget = w
    if best_widget is None:
        return False, None
    if pf.kind == "checkbox" or best_widget.field_type == pymupdf.PDF_WIDGET_TYPE_CHECKBOX:
        val = best_widget.field_value
        if isinstance(val, bool):
            return True, val
        low = str(val or "").strip().lower()
        return True, low not in _UNCHECKED_WIDGET_VALUES
    return True, str(best_widget.field_value or "").strip()


def _log_rect_allowed(entry: dict, fields_by_page: dict[int, list[PolicyField]], dilate_pt: float) -> bool:
    if entry.get("malformed"):
        return False
    pno = entry.get("page")
    rect_vals = entry.get("rect")
    if not isinstance(pno, int) or not isinstance(rect_vals, list) or len(rect_vals) != 4:
        return False
    er = pymupdf.Rect(rect_vals)
    if er.is_empty:
        return False
    for pf in fields_by_page.get(pno, ()):
        allowed = pymupdf.Rect(pf.rect) + (-dilate_pt, -dilate_pt, dilate_pt, dilate_pt)
        if allowed.contains(er):
            return True
    return False


def _policy_summary(
    pol: Policy | None,
    policy_base: str | None,
    *,
    reference_verified: bool = False,
) -> dict | None:
    if pol is None:
        return None
    return {
        "version": pol.version,
        "issuer": pol.issuer,
        "created": pol.created,
        "field_count": len(pol.fields),
        "policy_base": policy_base,
        "reference_verified": reference_verified,
    }


def _diff_png_paths(base_png: str | os.PathLike, page_nums: list[int]) -> dict[int, str]:
    raw_path = str(base_png)
    if len(page_nums) == 1:
        return {page_nums[0]: raw_path}
    stem, ext = os.path.splitext(raw_path)
    ext = ext or ".png"
    return {pno: f"{stem}-p{pno}{ext}" for pno in page_nums}


def _audit_intermediate_revision_values(
    rev: _Revision,
    raw: bytes,
    base_doc: pymupdf.Document,
    active_policy: Policy,
) -> list[dict]:
    """Run value/pattern and full-RRN history checks on an intermediate revision (Item 6)."""
    viols: list[dict] = []
    if not rev.readable:
        return viols
    with pymupdf.open(stream=raw[: rev.section_end], filetype="pdf") as rev_doc:
        n_pages = min(base_doc.page_count, rev_doc.page_count)
        checked_fields: set[tuple[int, str]] = set()
        for pf in active_policy.fields:
            if pf.page > n_pages:
                continue
            bp = base_doc[pf.page - 1]
            rp = rev_doc[pf.page - 1]
            rect = pymupdf.Rect(pf.rect)
            has_w, w_val = _extract_widget_value(rp, pf)
            added_txt = _extract_added_text(bp, rp, rect)
            candidates: list[str] = []
            if has_w and isinstance(w_val, str) and w_val.strip():
                candidates.append(w_val.strip())
            if added_txt and added_txt not in candidates:
                candidates.append(added_txt)
            for cand in candidates:
                if pol_mod.contains_full_rrn(cand):
                    key = (pf.page, pf.name)
                    if key not in checked_fields:
                        checked_fields.add(key)
                        viols.append({
                            "code": "personal_data_in_history",
                            "revision": rev.index,
                            "field": pf.name,
                            "page": pf.page,
                            "message": f"revision {rev.index}: personal data left in history (field {pf.name!r})",
                        })
                # Run format checks (kind, pattern, max_len) on non-empty intermediate values.
                if pf.kind != "checkbox":
                    val_errs = pol_mod.validate_value(pf, cand)
                    for ve in val_errs:
                        if ve["code"] == "required":
                            continue
                        viols.append({
                            "code": f"history_field_{ve['code']}",
                            "revision": rev.index,
                            "field": pf.name,
                            "page": pf.page,
                            "message": f"revision {rev.index}: {ve['message']}",
                        })

        # Also check any added text or widget values anywhere on each page of the intermediate revision for leftover 13-digit RRN.
        for pno in range(n_pages):
            bp = base_doc[pno]
            rp = rev_doc[pno]
            has_page_pii = False
            full_added = _extract_added_text(bp, rp, page_box(rp))
            if full_added and pol_mod.contains_full_rrn(full_added):
                has_page_pii = True
            if not has_page_pii:
                for w in rp.widgets() or ():
                    wv = w.field_value
                    if isinstance(wv, str) and pol_mod.contains_full_rrn(wv):
                        has_page_pii = True
                        break
            if has_page_pii:
                if not any(v["code"] == "personal_data_in_history" and v.get("page") == pno + 1 and v.get("revision") == rev.index for v in viols):
                    viols.append({
                        "code": "personal_data_in_history",
                        "revision": rev.index,
                        "page": pno + 1,
                        "message": f"revision {rev.index}: personal data left in history on page {pno + 1}",
                    })
    return viols


# ------------------------------------------------------------------ main verify entrypoint
def verify(
    path: str | os.PathLike,
    policy: Policy | str | os.PathLike | None = None,
    *,
    zoom: float = 2.0,
    dilate_pt: float = 1.0,
    diff_png: str | os.PathLike | None = None,
    max_revisions: int = 2,
    policy_base: str | None = None,
) -> dict:
    """Verify `path` against its embedded agency policy (and optional reference `policy`).

    Returns a JSON-serializable report dict. Field values are never stored in the report.
    """
    if max_revisions < 0:
        raise ValueError("max_revisions must be >= 0")

    file_path = Path(path)
    raw = file_path.read_bytes()
    expected_policy, expected_policy_base = _load_reference_policy(policy, policy_base)

    revs, structural_viols = _parse_revision_chain(raw)
    violations: list[dict] = list(structural_viols)

    if not revs or not revs[-1].readable:
        if not violations:
            violations.append({"code": "invalid_pdf", "message": "could not parse PDF revisions"})
        return {
            "ok": False,
            "status": "failed",
            "summary": violations[0]["message"],
            "file": str(file_path),
            "policy": None,
            "revisions": {
                "count": len(revs),
                "policy_revision_index": None,
                "post_policy_count": 0,
                "max_revisions": max_revisions,
                "history_present": False,
                "policy_intact": False,
            },
            "pages": [],
            "logs": {"pre_policy_count": 0, "post_policy_count": 0, "ok": False, "outside_entries": []},
            "fields": [],
            "violations": violations,
            "diff_pngs": [],
        }

    final_rev = revs[-1]
    assert final_rev.meta is not None
    final_policy, final_pol_err = _extract_single_policy(final_rev.meta)
    final_base, final_base_err = _extract_single_base(final_rev.meta)

    earlier_has_policy = any(
        bool(r.meta and (r.meta["policies"] or r.meta["policy_bases"]))
        for r in revs[:-1]
    )

    if final_pol_err:
        violations.append({"code": "policy_tampered", "message": final_pol_err})
    if final_base_err:
        violations.append({"code": "policy_base_invalid", "message": final_base_err})

    # Detect absent or stripped policy.
    if final_policy is None and final_pol_err is None:
        if earlier_has_policy or expected_policy is not None or expected_policy_base is not None or final_base is not None:
            violations.append({
                "code": "policy_removed",
                "message": "embedded pdfpatch:Policy was removed from the PDF",
            })
            return {
                "ok": False,
                "status": "failed",
                "summary": "policy removed",
                "file": str(file_path),
                "policy": _policy_summary(expected_policy, final_base, reference_verified=False),
                "revisions": {
                    "count": len(revs),
                    "policy_revision_index": None,
                    "post_policy_count": 0,
                    "max_revisions": max_revisions,
                    "history_present": len(revs) > 1,
                    "policy_intact": False,
                },
                "pages": [],
                "logs": {"pre_policy_count": 0, "post_policy_count": len(final_rev.meta["logs"]), "ok": False, "outside_entries": []},
                "fields": [],
                "violations": violations,
                "diff_pngs": [],
            }
        violations.append({"code": "no_policy", "message": "no embedded pdfpatch:Policy found in PDF"})
        return {
            "ok": False,
            "status": "no_policy" if not structural_viols else "failed",
            "summary": "no embedded policy found" if not structural_viols else violations[0]["message"],
            "file": str(file_path),
            "policy": None,
            "revisions": {
                "count": len(revs),
                "policy_revision_index": None,
                "post_policy_count": 0,
                "max_revisions": max_revisions,
                "history_present": len(revs) > 1,
                "policy_intact": False,
            },
            "pages": [],
            "logs": {"pre_policy_count": 0, "post_policy_count": len(final_rev.meta["logs"]), "ok": True, "outside_entries": []},
            "fields": [],
            "violations": violations,
            "diff_pngs": [],
        }

    if final_base is None and final_base_err is None:
        violations.append({
            "code": "policy_removed",
            "message": "pdfpatch:PolicyBase digest is missing from XMP",
        })

    # Locate the policy revision whose prefix SHA-256 matches PolicyBase.
    base_rev: _Revision | None = None
    base_end: int | None = None
    if final_base is not None:
        for rev in revs:
            for end, digest in rev.candidate_hashes.items():
                if digest == final_base:
                    base_rev = rev
                    base_end = end
                    break
            if base_rev is not None:
                break

    if base_rev is None or base_end is None:
        first_has_base = bool(revs[0].meta and revs[0].meta["policy_bases"])
        if final_base is not None and not structural_viols and (len(revs) <= 1 or first_has_base):
            violations.append({
                "code": "history_missing",
                "message": "history missing → cannot verify (PDF was saved without incremental history)",
            })
            return {
                "ok": False,
                "status": "unverifiable",
                "summary": "history missing → cannot verify",
                "file": str(file_path),
                "policy": _policy_summary(final_policy or expected_policy, final_base),
                "revisions": {
                    "count": len(revs),
                    "policy_revision_index": None,
                    "post_policy_count": 0,
                    "max_revisions": max_revisions,
                    "history_present": False,
                    "policy_intact": False,
                },
                "pages": [],
                "logs": {"pre_policy_count": 0, "post_policy_count": len(final_rev.meta["logs"]), "ok": False, "outside_entries": []},
                "fields": [],
                "violations": violations,
                "diff_pngs": [],
            }
        if final_base is not None:
            violations.append({
                "code": "policy_base_mismatch",
                "message": "PolicyBase mismatch: no incremental revision matches pdfpatch:PolicyBase",
            })
        return {
            "ok": False,
            "status": "failed",
            "summary": violations[0]["message"] if violations else "policy verification failed",
            "file": str(file_path),
            "policy": _policy_summary(final_policy or expected_policy, final_base),
            "revisions": {
                "count": len(revs),
                "policy_revision_index": None,
                "post_policy_count": 0,
                "max_revisions": max_revisions,
                "history_present": len(revs) > 1,
                "policy_intact": False,
            },
            "pages": [],
            "logs": {"pre_policy_count": 0, "post_policy_count": len(final_rev.meta["logs"]), "ok": False, "outside_entries": []},
            "fields": [],
            "violations": violations,
            "diff_pngs": [],
        }

    # Revisions up to and including the policy revision are pinned byte-for-byte by PolicyBase. Structural quirks in
    # the issuer's own file (linearization, earlier Acrobat saves) are not the applicant's doing: only revisions
    # appended after the policy revision are held to the strict structure rules.
    violations[:] = [
        v for v in violations
        if not (v in structural_viols and isinstance(v.get("revision"), int) and v["revision"] <= base_rev.index)
    ]

    # Strict policy immutability & anchoring across ALL revisions (works both with and without --policy).
    policy_intact = not violations
    if not base_rev.readable or base_rev.meta is None:
        violations.append({"code": "unparsable_revision", "message": "policy revision is unreadable"})
        policy_intact = False
        base_policy, base_pol_err = None, "unreadable"
    else:
        base_policy, base_pol_err = _extract_single_policy(base_rev.meta)

    if base_pol_err:
        violations.append({"code": "policy_tampered", "message": f"policy revision XMP invalid: {base_pol_err}"})
        policy_intact = False

    # Require Policy to live INSIDE base_rev itself so PolicyBase cryptographically commits to Policy JSON.
    if base_policy is None and not base_pol_err:
        violations.append({
            "code": "policy_not_anchored",
            "message": "PolicyBase revision does not contain pdfpatch:Policy (policy JSON is not anchored by PolicyBase)",
        })
        policy_intact = False
    elif base_rev.index == 0:
        # Policy cannot live in revision 0: an original pre-policy revision (R0) must precede policy embedding.
        violations.append({
            "code": "history_missing",
            "message": "history missing → cannot verify (pre-policy base document revision is missing)",
        })
        policy_intact = False

    # No revision BEFORE base_rev may contain Policy or PolicyBase (defeats re-anchoring attacks).
    for r in revs[: base_rev.index]:
        if r.meta and (r.meta["policies"] or r.meta["policy_bases"]):
            if r.meta["policies"]:
                violations.append({
                    "code": "policy_changed",
                    "revision": r.index,
                    "message": "earlier revision contained a prior pdfpatch:Policy (re-anchoring detected)",
                })
            if r.meta["policy_bases"]:
                violations.append({
                    "code": "policy_base_changed",
                    "revision": r.index,
                    "message": "earlier revision contained a prior pdfpatch:PolicyBase (re-anchoring detected)",
                })
            policy_intact = False
            break

    # base_rev itself must not already carry a conflicting PolicyBase.
    if base_rev.meta is not None:
        bb, bb_err = _extract_single_base(base_rev.meta)
        if bb_err:
            violations.append({"code": "policy_base_invalid", "message": bb_err})
            policy_intact = False
        elif bb is not None and final_base is not None and bb != final_base:
            violations.append({
                "code": "policy_base_changed",
                "message": "pdfpatch:PolicyBase was changed after the policy revision",
            })
            policy_intact = False

    # EVERY revision after base_rev must preserve identical Policy JSON and PolicyBase!
    for r in revs[base_rev.index + 1 :]:
        if not r.readable or r.meta is None:
            policy_intact = False
            continue
        rp, rp_err = _extract_single_policy(r.meta)
        rb, rb_err = _extract_single_base(r.meta)
        if rp_err:
            violations.append({"code": "policy_tampered", "revision": r.index, "message": rp_err})
            policy_intact = False
        elif rp is None:
            violations.append({
                "code": "policy_removed",
                "revision": r.index,
                "message": f"revision {r.index}: embedded pdfpatch:Policy was removed",
            })
            policy_intact = False
        elif base_policy is not None and rp.canonical_json() != base_policy.canonical_json():
            violations.append({
                "code": "policy_changed",
                "revision": r.index,
                "message": f"revision {r.index}: embedded pdfpatch:Policy JSON was altered after the policy revision",
            })
            policy_intact = False

        if rb_err:
            violations.append({"code": "policy_base_invalid", "revision": r.index, "message": rb_err})
            policy_intact = False
        elif rb is None:
            violations.append({
                "code": "policy_removed",
                "revision": r.index,
                "message": f"revision {r.index}: pdfpatch:PolicyBase was removed",
            })
            policy_intact = False
        elif final_base is not None and rb != final_base:
            violations.append({
                "code": "policy_base_changed",
                "revision": r.index,
                "message": f"revision {r.index}: pdfpatch:PolicyBase was changed",
            })
            policy_intact = False

    reference_verified = False
    if expected_policy is not None:
        ref_target = base_policy or final_policy
        if ref_target is None or not _policy_rules_equal(expected_policy, ref_target):
            violations.append({
                "code": "policy_mismatch",
                "message": "embedded pdfpatch:Policy does not match reference policy",
            })
            policy_intact = False
        elif final_policy is not None and not _policy_rules_equal(expected_policy, final_policy):
            violations.append({
                "code": "policy_mismatch",
                "message": "final pdfpatch:Policy does not match reference policy",
            })
            policy_intact = False
        else:
            reference_verified = True

    if expected_policy_base is not None:
        if final_base != expected_policy_base:
            violations.append({
                "code": "policy_base_mismatch",
                "message": "embedded pdfpatch:PolicyBase does not match expected policy base digest",
            })
            policy_intact = False
        else:
            reference_verified = True

    active_policy = expected_policy or base_policy or final_policy
    if active_policy is None:
        return {
            "ok": False,
            "status": "failed",
            "summary": "policy unreadable",
            "file": str(file_path),
            "policy": None,
            "revisions": {
                "count": len(revs),
                "policy_revision_index": base_rev.index,
                "post_policy_count": 0,
                "max_revisions": max_revisions,
                "history_present": True,
                "policy_intact": False,
            },
            "pages": [],
            "logs": {"pre_policy_count": 0, "post_policy_count": 0, "ok": False, "outside_entries": []},
            "fields": [],
            "violations": violations,
            "diff_pngs": [],
        }

    fields_by_page: dict[int, list[PolicyField]] = {}
    for pf in active_policy.fields:
        fields_by_page.setdefault(pf.page, []).append(pf)

    # ------------------------------------------------------------------ object, revision count, pixel & field verification
    base_bytes = raw[:base_end]
    page_reports: list[dict] = []
    field_reports: list[dict] = []
    pending_pngs: list[tuple[int, np.ndarray, np.ndarray, list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]] = []
    mat = pymupdf.Matrix(zoom, zoom)
    post_policy_revs = revs[base_rev.index + 1 :]
    submission_revs: list[_Revision] = []

    with (
        pymupdf.open(stream=base_bytes, filetype="pdf") as base_doc,
        pymupdf.open(stream=raw, filetype="pdf") as final_doc,
        pymupdf.open(stream=base_bytes, filetype="pdf") as base_print_doc,
        pymupdf.open(stream=raw, filetype="pdf") as final_print_doc,
    ):
        base_cat_xref = base_doc.pdf_catalog()
        base_page_xrefs = {base_doc.page_xref(p) for p in range(base_doc.page_count)}
        base_annot_xrefs: set[int] = set()
        base_widget_xrefs: set[int] = set()
        for pno in range(base_doc.page_count):
            for ax in _collect_page_annots(base_doc, pno):
                base_annot_xrefs.add(ax)
                ad = _parse_doc_xref_value(base_doc, ax)
                if isinstance(ad, _PdfDict) and ad.get("/Subtype") == _PdfName("/Widget"):
                    base_widget_xrefs.add(ax)

        # Verify base_rev itself (R1) only added Catalog /Metadata on top of the preceding revision (R0).
        if base_rev.index >= 1 and base_policy is not None and revs[base_rev.index - 1].readable:
            pre_rev = revs[base_rev.index - 1]
            with pymupdf.open(stream=raw[: pre_rev.section_end], filetype="pdf") as pre_doc:
                if not _is_pure_metadata_rev(base_rev, pre_doc, base_doc):
                    violations.append({
                        "code": "policy_tampered",
                        "revision": base_rev.index,
                        "message": f"revision {base_rev.index}: policy revision modified non-metadata objects",
                    })
                    policy_intact = False

        # Determine whether the first revision after base_rev is the pure PolicyBase anchor rev (R2).
        if post_policy_revs and post_policy_revs[0].readable and base_policy is not None and final_base is not None:
            r2 = post_policy_revs[0]
            with pymupdf.open(stream=raw[: r2.section_end], filetype="pdf") as r2_doc:
                if _is_pure_policy_base_anchor_rev(r2, base_doc, r2_doc, base_policy, final_base):
                    submission_revs = post_policy_revs[1:]
                else:
                    submission_revs = post_policy_revs
        else:
            submission_revs = post_policy_revs

        # Item 6: Enforce post-policy revision count limit.
        if len(submission_revs) > max_revisions:
            violations.append({
                "code": "too_many_revisions",
                "count": len(submission_revs),
                "max_revisions": max_revisions,
                "message": f"too many revisions after policy ({len(submission_revs)} > allowed {max_revisions})",
            })

        # Items 3, 4, 5: Audit EVERY post-policy revision's objects, streams, flags, and resources.
        for rev in post_policy_revs:
            if not rev.readable:
                continue
            if rev.index == final_rev.index:
                violations.extend(
                    _audit_post_policy_revision(
                        rev, base_doc, final_doc, base_annot_xrefs, base_widget_xrefs, base_page_xrefs, base_cat_xref
                    )
                )
            else:
                with pymupdf.open(stream=raw[: rev.section_end], filetype="pdf") as rev_doc:
                    violations.extend(
                        _audit_post_policy_revision(
                            rev, base_doc, rev_doc, base_annot_xrefs, base_widget_xrefs, base_page_xrefs, base_cat_xref
                        )
                    )

        # Item 6: Audit EVERY intermediate revision's values (format rules & leftover 13-digit RRN).
        for irev in submission_revs[:-1]:
            violations.extend(_audit_intermediate_revision_values(irev, raw, base_doc, active_policy))

        # Apply OCG print state on print-intent documents before rendering.
        _apply_ocg_print_state(base_print_doc)
        _apply_ocg_print_state(final_print_doc)

        if base_doc.page_count != final_doc.page_count:
            violations.append({
                "code": "page_count_changed",
                "message": f"page count changed ({base_doc.page_count} -> {final_doc.page_count})",
            })

        n_pages = min(base_doc.page_count, final_doc.page_count)
        page_render_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        page_added_spans_cache: dict[int, list[tuple[pymupdf.Rect, str, int]]] = {}
        page_ocr_words_cache: dict[int, list[tuple]] = {}

        for pno in range(n_pages):
            page_num = pno + 1
            bp = base_doc[pno]
            fp = final_doc[pno]

            geom_changed = (
                bp.rotation != fp.rotation
                or max(abs(a - b) for a, b in zip(bp.rect, fp.rect)) > 0.01
                or max(abs(a - b) for a, b in zip(bp.cropbox, fp.cropbox)) > 0.01
            )
            bpix = bp.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False, annots=True)
            fpix = fp.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False, annots=True)

            if geom_changed or (bpix.height, bpix.width) != (fpix.height, fpix.width):
                violations.append({
                    "code": "page_geometry_changed",
                    "page": page_num,
                    "message": f"page {page_num} size or rotation changed after policy revision",
                })
                page_reports.append({
                    "page": page_num,
                    "ok": False,
                    "tolerance": 0,
                    "max_outside_diff": 255,
                    "outside_diff_pixels": -1,
                    "print_outside_diff_pixels": -1,
                    "regions": [],
                    "diff_png": None,
                })
                continue

            ba = np.frombuffer(bpix.samples, np.uint8).reshape(bpix.height, bpix.width, 3).copy()
            fa = np.frombuffer(fpix.samples, np.uint8).reshape(fpix.height, fpix.width, 3).copy()
            h, w = ba.shape[:2]
            diff = (np.maximum(ba, fa) - np.minimum(ba, fa)).max(axis=2)
            page_render_cache[page_num] = (ba, fa)

            allowed_mask = np.zeros((h, w), dtype=bool)
            allowed_px_boxes: list[tuple[int, int, int, int]] = []
            page_fields = fields_by_page.get(page_num, [])
            # Compute MCU grids directly from the JPEG SOF headers of base DCTDecode images (never trust logs).
            dct_grids = _page_dct_mcu_grids(base_doc, bp)
            dct_mcu_by_xref = {pl.xref: (mw, mh) for pl, mw, mh in dct_grids}
            for pf in page_fields:
                expanded = _expand_allowed_rect_for_dct(pymupdf.Rect(pf.rect), dct_grids)
                dr = rect_to_displayed(bp, expanded)
                x0 = max(0, int(math.floor((dr.x0 - dilate_pt) * zoom)))
                y0 = max(0, int(math.floor((dr.y0 - dilate_pt) * zoom)))
                x1 = min(w, int(math.ceil((dr.x1 + dilate_pt) * zoom)))
                y1 = min(h, int(math.ceil((dr.y1 + dilate_pt) * zoom)))
                allowed_mask[y0:y1, x0:x1] = True
                allowed_px_boxes.append((x0, y0, x1, y1))

            # Item 1: Strict tolerance = 0 outside allowed regions (no page-wide lossy relaxation!).
            outside_diff = np.where(allowed_mask, 0, diff)
            max_outside = int(outside_diff.max()) if outside_diff.size else 0
            bad = (diff > 0) & (~allowed_mask)
            n_bad = int(bad.sum())

            regions: list[dict] = []
            bad_px_boxes: list[tuple[int, int, int, int]] = []
            if n_bad > 0:
                regions, bad_px_boxes = _diff_regions(bad, diff, bp, zoom)
                violations.append({
                    "code": "outside_edit",
                    "page": page_num,
                    "pixels": n_bad,
                    "max_diff": max_outside,
                    "regions": regions,
                    "message": f"page {page_num}: {n_bad} pixel(s) modified outside allowed regions ({len(regions)} region(s))",
                })

            # Item 5: Print-intent render pass at 2x (Print-flagged annotations + OCG print state).
            bpa = _render_print_intent(base_print_doc, pno, zoom)
            fpa = _render_print_intent(final_print_doc, pno, zoom)
            p_n_bad = 0
            if bpa.shape == (h, w, 3) and fpa.shape == (h, w, 3):
                pdiff = (np.maximum(bpa, fpa) - np.minimum(bpa, fpa)).max(axis=2)
                p_outside_diff = np.where(allowed_mask, 0, pdiff)
                p_max_outside = int(p_outside_diff.max()) if p_outside_diff.size else 0
                pbad = (pdiff > 0) & (~allowed_mask)
                p_n_bad = int(pbad.sum())
                if p_n_bad > 0:
                    p_regions, p_boxes = _diff_regions(pbad, pdiff, bp, zoom)
                    violations.append({
                        "code": "print_outside_edit",
                        "page": page_num,
                        "pixels": p_n_bad,
                        "max_diff": p_max_outside,
                        "regions": p_regions,
                        "message": f"page {page_num}: {p_n_bad} pixel(s) modified outside allowed regions in print-intent pass",
                    })
                    if n_bad == 0:
                        bad = pbad
                        bad_px_boxes = p_boxes
                        regions = p_regions
                    else:
                        bad = bad | pbad
                        bad_px_boxes.extend(p_boxes)

                # Detect screen-vs-print divergence on newly added/changed content (both inside AND outside rects!).
                s_delta = fa.astype(np.int16) - ba.astype(np.int16)
                p_delta = fpa.astype(np.int16) - bpa.astype(np.int16)
                sp_div = (s_delta != p_delta).any(axis=2)
                n_sp_div = int(sp_div.sum())
                if n_sp_div > 0:
                    violations.append({
                        "code": "screen_print_mismatch",
                        "page": page_num,
                        "pixels": n_sp_div,
                        "message": f"page {page_num}: screen and print-intent renders diverge on {n_sp_div} pixel(s)",
                    })

            if diff_png is not None and (n_bad > 0 or p_n_bad > 0):
                pending_pngs.append((page_num, fa, bad, allowed_px_boxes, bad_px_boxes))

            # Item 1: Native-resolution pixel check for any re-encoded/changed page images.
            img_viols = _check_page_images_native(
                base_doc,
                bp,
                final_doc,
                fp,
                page_fields,
                dilate_pt,
                page_num,
                dct_mcu_by_xref=dct_mcu_by_xref,
            )
            violations.extend(img_viols)

            # Item 5: Check newly added invisible text (3 Tr) outside allowed rects or overlapping visible vector paths.
            added_tt = _added_texttrace_spans(_page_texttrace_spans(bp), _page_texttrace_spans(fp))
            page_added_spans_cache[page_num] = added_tt
            added_hidden = [sb for sb, _, rt in added_tt if rt == 3]
            if added_hidden:
                pad_txt = max(dilate_pt, 2.0)
                allowed_txt_rects = [pymupdf.Rect(pf.rect) + (-pad_txt, -pad_txt, pad_txt, pad_txt) for pf in page_fields]
                for hb in added_hidden:
                    cx, cy = (hb.x0 + hb.x1) / 2.0, (hb.y0 + hb.y1) / 2.0
                    in_allowed = any(
                        ar.x0 <= cx <= ar.x1 and ar.y0 <= cy <= ar.y1
                        and not (hb & ar).is_empty
                        and abs(hb & ar) / max(abs(hb), 1e-6) >= 0.5
                        for ar in allowed_txt_rects
                    )
                    if not in_allowed:
                        violations.append({
                            "code": "outside_hidden_text",
                            "page": page_num,
                            "message": f"page {page_num}: invisible text (3 Tr) added outside allowed regions",
                        })
                        break
                added_paths = _added_visible_drawings(bp, fp)
                if added_paths:
                    overlaps_path = False
                    for hb in added_hidden:
                        hb_pad = hb + (-1.0, -1.0, 1.0, 1.0)
                        if any(not (hb_pad & dr).is_empty for dr in added_paths):
                            overlaps_path = True
                            break
                    if not overlaps_path:
                        for pf in page_fields:
                            pr = pymupdf.Rect(pf.rect)
                            if any(not (hb & pr).is_empty for hb in added_hidden) and any(
                                not (dr & pr).is_empty for dr in added_paths
                            ):
                                overlaps_path = True
                                break
                    if overlaps_path and not any(
                        v["code"] == "invisible_text_over_paths" and v.get("page") == page_num for v in violations
                    ):
                        violations.append({
                            "code": "invisible_text_over_paths",
                            "page": page_num,
                            "message": f"page {page_num}: invisible text (3 Tr) overlaps newly drawn visible paths",
                        })

            page_ok = (n_bad == 0) and (p_n_bad == 0) and (len(img_viols) == 0)
            page_reports.append({
                "page": page_num,
                "ok": page_ok,
                "tolerance": 0,
                "max_outside_diff": max_outside,
                "outside_diff_pixels": n_bad,
                "print_outside_diff_pixels": p_n_bad,
                "regions": regions,
                "diff_png": None,
            })

        # Write diff PNG(s) if requested and any pages differed.
        written_pngs: list[str] = []
        if diff_png is not None and pending_pngs:
            path_map = _diff_png_paths(diff_png, [item[0] for item in pending_pngs])
            page_rep_by_no = {pr["page"]: pr for pr in page_reports}
            for page_num, fa, bad, allowed_px_boxes, bad_px_boxes in pending_pngs:
                out_p = path_map[page_num]
                _render_diff_png(fa, bad, allowed_px_boxes, bad_px_boxes, out_p)
                page_rep_by_no[page_num]["diff_png"] = out_p
                written_pngs.append(out_p)

        # Item 2: Field completion, format validation, ink-only rejection, and hidden-text visual confirmation.
        # Values are strictly local and NEVER placed in reports or messages.
        for pf in active_policy.fields:
            if pf.page > n_pages:
                field_reports.append({
                    "name": pf.name,
                    "page": pf.page,
                    "kind": pf.kind,
                    "required": pf.required,
                    "filled": False,
                    "source": "empty",
                    "status": "missing" if pf.required else "empty",
                    "valid": not pf.required,
                    "errors": (
                        [{"code": "page_missing", "message": f"page {pf.page} for field {pf.name!r} is missing"}]
                        if pf.required
                        else []
                    ),
                })
                continue

            bp = base_doc[pf.page - 1]
            fp = final_doc[pf.page - 1]
            rect = pymupdf.Rect(pf.rect)

            has_widget, widget_val = _extract_widget_value(fp, pf)
            base_has_widget, base_widget_val = _extract_widget_value(bp, pf)
            added_tt = page_added_spans_cache.get(pf.page, [])
            visible_tt_text = _spans_in_rect_text(added_tt, rect, hidden=False)
            hidden_tt_text = _spans_in_rect_text(added_tt, rect, hidden=True)
            pdf_text = _extract_added_text(bp, fp, rect)

            has_ink = False
            if pf.page in page_render_cache:
                ba, fa = page_render_cache[pf.page]
                dr = rect_to_displayed(bp, rect)
                h, w = ba.shape[:2]
                fx0 = max(0, int(math.floor(dr.x0 * zoom)))
                fy0 = max(0, int(math.floor(dr.y0 * zoom)))
                fx1 = min(w, int(math.ceil(dr.x1 * zoom)))
                fy1 = min(h, int(math.ceil(dr.y1 * zoom)))
                if fx1 > fx0 and fy1 > fy0:
                    b_sub = ba[fy0:fy1, fx0:fx1].astype(np.float32)
                    f_sub = fa[fy0:fy1, fx0:fx1].astype(np.float32)
                    b_luma = 0.299 * b_sub[..., 0] + 0.587 * b_sub[..., 1] + 0.114 * b_sub[..., 2]
                    f_luma = 0.299 * f_sub[..., 0] + 0.587 * f_sub[..., 1] + 0.114 * f_sub[..., 2]
                    has_ink = int(((b_luma - f_luma) > 25).sum()) >= 4

            field_errors: list[dict] = []
            field_status = "ok"

            if pf.kind == "checkbox":
                if has_widget and bool(widget_val):
                    filled, source = True, "acroform"
                    if not (base_has_widget and bool(base_widget_val)) and not has_ink:
                        field_status = "invalid"
                        err = {
                            "code": "appearance_value_mismatch",
                            "message": f"checkbox {pf.name!r}: widget /V is checked but no visible mark is drawn",
                        }
                        field_errors.append(err)
                        violations.append({
                            "code": "appearance_value_mismatch",
                            "field": pf.name,
                            "page": pf.page,
                            "message": err["message"],
                        })
                elif (visible_tt_text or pdf_text) and pol_mod.is_checkbox_checked(visible_tt_text or pdf_text):
                    filled, source = True, "text"
                elif hidden_tt_text and pol_mod.is_checkbox_checked(hidden_tt_text):
                    filled, source = True, "hidden_text"
                    if not has_ink:
                        field_status = "invalid"
                        err = {
                            "code": "hidden_text_mismatch",
                            "message": f"checkbox {pf.name!r}: hidden text (3 Tr) has no visibly drawn ink",
                        }
                        field_errors.append(err)
                        violations.append({
                            "code": "hidden_text_mismatch",
                            "field": pf.name,
                            "page": pf.page,
                            "message": err["message"],
                        })
                elif has_ink:
                    source = "ink"
                    if pf.required:
                        filled = True
                        field_status = "unverifiable value"
                        err = {
                            "code": "unverifiable_value",
                            "message": f"required checkbox {pf.name!r}: unverifiable value (ink only; requires AcroForm value or text)",
                        }
                        field_errors.append(err)
                        violations.append({
                            "code": "unverifiable_value",
                            "field": pf.name,
                            "page": pf.page,
                            "message": err["message"],
                        })
                    else:
                        filled = True
                        field_status = "ink"
                else:
                    filled, source = False, "empty"
                    field_status = "empty"

                if pf.required and not filled:
                    field_status = "missing"
                    err = {"code": "required_missing", "message": f"required checkbox {pf.name!r} is not checked"}
                    field_errors.append(err)
                    violations.append({"code": "required_missing", "field": pf.name, "page": pf.page, "message": err["message"]})
            else:
                widget_text = str(widget_val).strip() if (has_widget and isinstance(widget_val, str)) else ""
                base_widget_text = str(base_widget_val).strip() if (base_has_widget and isinstance(base_widget_val, str)) else ""
                # Choose authoritative text while preserving visibility provenance.
                if widget_text:
                    extracted = widget_text
                    source = "acroform"
                elif visible_tt_text:
                    extracted = pdf_text if (pdf_text and not hidden_tt_text) else visible_tt_text
                    source = "text"
                elif hidden_tt_text:
                    extracted = hidden_tt_text
                    source = "hidden_text"
                elif pdf_text:
                    extracted = pdf_text
                    source = "text"
                elif has_ink:
                    extracted = ""
                    source = "ink"
                else:
                    extracted = ""
                    source = "empty"

                # Cross-check widget /V vs visible appearance text and ink when filled.
                if widget_text and pdf_text:
                    if _normalize_visual_text(widget_text) != _normalize_visual_text(pdf_text):
                        field_status = "invalid"
                        err = {
                            "code": "appearance_value_mismatch",
                            "message": f"field {pf.name!r}: widget /V disagrees with visible appearance text",
                        }
                        field_errors.append(err)
                        violations.append({
                            "code": "appearance_value_mismatch",
                            "field": pf.name,
                            "page": pf.page,
                            "message": err["message"],
                        })
                elif widget_text and widget_text != base_widget_text and not has_ink:
                    field_status = "invalid"
                    err = {
                        "code": "appearance_value_mismatch",
                        "message": f"field {pf.name!r}: widget /V has no matching visible appearance",
                    }
                    field_errors.append(err)
                    violations.append({
                        "code": "appearance_value_mismatch",
                        "field": pf.name,
                        "page": pf.page,
                        "message": err["message"],
                    })

                # Cross-check hidden (3 Tr) text against visible text when both exist.
                if hidden_tt_text and visible_tt_text:
                    if _normalize_visual_text(hidden_tt_text) != _normalize_visual_text(visible_tt_text):
                        field_status = "invalid"
                        err = {
                            "code": "hidden_text_mismatch",
                            "message": f"field {pf.name!r}: hidden text (3 Tr) disagrees with visible text",
                        }
                        field_errors.append(err)
                        violations.append({
                            "code": "hidden_text_mismatch",
                            "field": pf.name,
                            "page": pf.page,
                            "message": err["message"],
                        })
                elif hidden_tt_text and widget_text:
                    if _normalize_visual_text(hidden_tt_text) != _normalize_visual_text(widget_text):
                        field_status = "invalid"
                        err = {
                            "code": "hidden_text_mismatch",
                            "message": f"field {pf.name!r}: hidden text (3 Tr) disagrees with widget /V",
                        }
                        field_errors.append(err)
                        violations.append({
                            "code": "hidden_text_mismatch",
                            "field": pf.name,
                            "page": pf.page,
                            "message": err["message"],
                        })

                # Item 2: Hidden text (3 Tr) must agree with what is visibly drawn when both exist.
                if hidden_tt_text and not visible_tt_text:
                    if not has_ink:
                        field_status = "invalid"
                        err = {
                            "code": "hidden_text_mismatch",
                            "message": f"field {pf.name!r}: hidden text (3 Tr) has no visibly drawn ink",
                        }
                        field_errors.append(err)
                        violations.append({
                            "code": "hidden_text_mismatch",
                            "field": pf.name,
                            "page": pf.page,
                            "message": err["message"],
                        })
                    else:
                        if not ocr_mod.available():
                            field_status = "value not visually confirmable"
                            err = {
                                "code": "value_not_visually_confirmable",
                                "message": f"field {pf.name!r}: value not visually confirmable (OCR unavailable to confirm hidden text)",
                            }
                            field_errors.append(err)
                            violations.append({
                                "code": "value_not_visually_confirmable",
                                "field": pf.name,
                                "page": pf.page,
                                "message": err["message"],
                            })
                        else:
                            if pf.page not in page_ocr_words_cache:
                                page_ocr_words_cache[pf.page] = ocr_mod.page_words(fp, dpi=200)
                            ocr_txt = _ocr_text_in_rect(page_ocr_words_cache[pf.page], rect)
                            agreement = _ocr_agreement(ocr_txt, hidden_tt_text)
                            if agreement == "review":
                                field_status = "value not visually confirmable"
                                err = {
                                    "code": "value_needs_review",
                                    "message": f"field {pf.name!r}: drawn text differs slightly from hidden text; check it by eye",
                                }
                                field_errors.append(err)
                                violations.append({
                                    "code": "value_needs_review",
                                    "field": pf.name,
                                    "page": pf.page,
                                    "message": err["message"],
                                })
                            elif agreement == "mismatch":
                                field_status = "invalid"
                                err = {
                                    "code": "hidden_text_mismatch",
                                    "message": f"field {pf.name!r}: hidden text (3 Tr) does not match visually drawn text",
                                }
                                field_errors.append(err)
                                violations.append({
                                    "code": "hidden_text_mismatch",
                                    "field": pf.name,
                                    "page": pf.page,
                                    "message": err["message"],
                                })

                filled = bool(extracted) or has_ink
                if extracted:
                    val_errs = pol_mod.validate_value(pf, extracted)
                    for ve in val_errs:
                        field_status = "invalid"
                        field_errors.append({"code": ve["code"], "message": ve["message"]})
                        violations.append({
                            "code": f"field_{ve['code']}",
                            "field": pf.name,
                            "page": pf.page,
                            "message": ve["message"],
                        })
                elif has_ink:
                    # Item 2: Ink-only MUST NOT satisfy required fields (or constrained fields)!
                    if (
                        pf.required
                        or pf.kind in ("number", "date", "rrn")
                        or pf.pattern is not None
                        or pf.max_len is not None
                    ):
                        field_status = "unverifiable value"
                        err = {
                            "code": "unverifiable_value",
                            "message": f"field {pf.name!r}: unverifiable value (ink only, no extractable value)",
                        }
                        field_errors.append(err)
                        violations.append({
                            "code": "unverifiable_value",
                            "field": pf.name,
                            "page": pf.page,
                            "message": err["message"],
                        })
                    else:
                        field_status = "ink"
                else:
                    field_status = "empty"
                    if pf.required:
                        field_status = "missing"
                        err = {"code": "required_missing", "message": f"required field {pf.name!r} is empty"}
                        field_errors.append(err)
                        violations.append({"code": "required_missing", "field": pf.name, "page": pf.page, "message": err["message"]})

            field_reports.append({
                "name": pf.name,
                "page": pf.page,
                "kind": pf.kind,
                "required": pf.required,
                "filled": filled,
                "source": source,
                "status": field_status,
                "valid": len(field_errors) == 0,
                "errors": field_errors,
            })

    # ------------------------------------------------------------------ provenance log audit
    base_logs = base_rev.meta["logs"] if base_rev.meta else []
    final_logs = final_rev.meta["logs"]
    logs_intact = len(final_logs) >= len(base_logs) and final_logs[: len(base_logs)] == base_logs
    if not logs_intact:
        violations.append({
            "code": "log_tampered",
            "message": "pre-policy pdfpatch:Log entries were altered or removed",
        })
        post_logs = final_logs
    else:
        post_logs = final_logs[len(base_logs) :]

    outside_logs: list[dict] = []
    for entry in post_logs:
        if not _log_rect_allowed(entry, fields_by_page, dilate_pt):
            item = {
                "page": entry.get("page"),
                "rect": entry.get("rect"),
                "mode": entry.get("mode", ""),
                "when": entry.get("when", ""),
            }
            outside_logs.append(item)
            violations.append({
                "code": "log_outside_allowed",
                "page": item["page"],
                "rect": item["rect"],
                "mode": item["mode"],
                "message": f"pdfpatch:Log entry (mode={item['mode']!r}) on page {item['page']} lies outside allowed regions",
            })

    ok = len(violations) == 0
    if ok:
        status = "pass"
        summary = "pass"
    else:
        vcodes = {v["code"] for v in violations}
        codes = list(dict.fromkeys(v["code"] for v in violations))
        if vcodes == {"unverifiable_value"}:
            status = "unverifiable"
            summary = f"unverifiable value ({len(violations)} violation(s))"
        elif vcodes == {"value_not_visually_confirmable"}:
            status = "unverifiable"
            summary = f"value not visually confirmable ({len(violations)} violation(s))"
        elif vcodes == {"value_needs_review"}:
            status = "unverifiable"
            summary = f"check by eye ({len(violations)} field(s) differ slightly from their hidden text)"
        elif vcodes <= {"unverifiable_value", "value_not_visually_confirmable", "value_needs_review"}:
            status = "unverifiable"
            summary = f"unverifiable value ({len(violations)} violation(s): {', '.join(codes)})"
        else:
            status = "failed"
            summary = f"{len(violations)} violation(s): {', '.join(codes)}"

    return {
        "ok": ok,
        "status": status,
        "summary": summary,
        "file": str(file_path),
        "policy": _policy_summary(active_policy, final_base, reference_verified=reference_verified),
        "revisions": {
            "count": len(revs),
            "policy_revision_index": base_rev.index,
            "post_policy_count": len(submission_revs),
            "max_revisions": max_revisions,
            "history_present": True,
            "policy_intact": policy_intact,
        },
        "pages": page_reports,
        "logs": {
            "pre_policy_count": len(base_logs),
            "post_policy_count": len(post_logs),
            "ok": logs_intact and len(outside_logs) == 0,
            "outside_entries": outside_logs,
        },
        "fields": field_reports,
        "violations": violations,
        "diff_pngs": written_pngs,
    }
