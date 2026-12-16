"""Text reflow for native PDF text layers and single-line ink shifting for scans.

Native text reflow (`plan_line_reflow` / `apply_plan`):
  - Computes new positions for replaced word(s) and every following word on the
    edited line, keeping inter-word spacing, baseline, font, size, and colour.
  - Detects the text block / column right edge from neighbouring lines and table
    cell rules — never crossing a table rule or into another column.
  - Wraps overflow line-by-line into consecutive lines of the same paragraph
    (same left edge and leading inside the same block/cell), consuming the
    paragraph's last-line slack.
  - The paragraph editor can add baselines and displace lower blocks in the
    column. Bounded layout can use 80 % width and 90 % size and measures
    remaining overflow in points. Standalone line plans obey their width floor.
  - Shorter replacements pull following words left on that line only.
  - Applying a plan removes only the affected text objects (everything else in
    the page stays byte-identical), reuses the original embedded font where
    glyphs exist (fontTools-subsetted fallback chain otherwise), emits reflowed
    words in reading order, and writes a single incremental PDF revision.

Scanned line shift (`plan_scan_line_shift` / `apply_scan_line_shift`):
  - Shifts ink clusters (glyph bitmaps) to the right of the edit into free paper
    space on the same line (bounded by cell rules / other columns), preserving
    paper grain and background via ephemeral alpha matting.
  - Keeps scans on the original baseline. Text-layer edits can share width
    with the suffix and use a smaller type size when the line is full.
  - Keeps the searchable hidden OCR text layer in sync, follows the patent
    design-around guardrails in ``docs/PATENT-NOTES.md`` (ephemeral bitmaps
    only, no synthesized font, region-local edit, standard hidden-text fonts,
    mandatory ``edit-printed`` XMP log and incremental save).
"""

from __future__ import annotations

import io
import math
import os
import re
import tempfile
import zlib
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import count, groupby
from pathlib import Path
from statistics import median
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from pymupdf import mupdf

from . import clone_edit, erase, fields, fonts, inspector, overlay, pdfsec, provenance, scan_face
from .geometry import (
    Placement,
    displayed_to_pixel_matrix,
    fmt_matrix,
    page_box,
    pdf_to_page_matrix,
    pixel_center_matrix,
    rect_from_displayed,
    rect_to_displayed,
)

MIN_HORIZONTAL_SCALE = 0.85
NATIVE_MODE_NAME = "edit-native"
SCAN_MODE_NAME = "edit-printed"

_CJK_TO_CAP = 0.72 / 0.86
_HANGUL_BELOW_BASELINE = 0.08


# ------------------------------------------------------------------ formatting & PDF tokens
def _number(value: float) -> str:
    if abs(value) < 1e-11:
        return "0"
    return f"{value:.9f}".rstrip("0").rstrip(".") or "0"


def _pdf_name(name: str) -> str:
    return "/" + "".join(
        chr(b) if 33 <= b <= 126 and b not in b"#%()/<>[]{}" else f"#{b:02X}"
        for b in name.encode("utf8", "surrogateescape")
    )


def _string(raw: bytes) -> bytes:
    if raw.startswith(b"<"):
        digits = b"".join(raw[1:-1].split())
        return bytes.fromhex((digits + b"0" * (len(digits) % 2)).decode("ascii"))
    escapes = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}

    def unescape(match: re.Match[bytes]) -> bytes:
        v = match[0]
        if v[:1] != b"\\":
            return b"\n"
        v = v[1:]
        if v[:1] in (b"\r", b"\n"):
            return b""
        if v[:1] in b"01234567":
            return bytes([int(v, 8) % 256])
        return escapes.get(v, v)

    return re.sub(rb"\\(?:[0-7]{1,3}|\r\n|[\s\S])|\r\n?", unescape, raw[1:-1])


def _name(raw: bytes) -> str:
    value = re.sub(rb"#([\da-fA-F]{2})", lambda m: bytes.fromhex(m[1].decode()), raw[1:])
    return value.decode("utf8", "surrogateescape")


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0xAC00 <= cp <= 0xD7AF
        or 0x1100 <= cp <= 0x11FF
        or 0x3130 <= cp <= 0x318F
        or 0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
    )


def _reading_direction(d: tuple[float, float]) -> tuple[float, float]:
    dx, dy = float(d[0]), float(d[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (1.0, 0.0)
    dx, dy = dx / norm, dy / norm
    # Ignore matrix rounding near cardinal directions without turning slanted
    # text boxes into staircases of horizontal baselines.
    if abs(dy) < 1e-5:
        return (math.copysign(1., dx), 0.)
    if abs(dx) < 1e-5:
        return (0., math.copysign(1., dy))
    return round(dx, 6), round(dy, 6)


def _reading_frame(
    page: pymupdf.Page,
    text_dir: tuple[float, float],
) -> tuple[tuple[float, float], pymupdf.Matrix, pymupdf.Matrix, tuple[float, float]]:
    """Rotate unrotated page coordinates into the text's own baseline frame."""
    ux, uy = _reading_direction(text_dir)
    m = pymupdf.Matrix(ux, -uy, uy, ux, 0, 0)
    bounds = page_box(page) * m
    m.e, m.f = -bounds.x0, -bounds.y0
    return (ux, uy), m, ~m, (bounds.width, bounds.height)


def _glyph_box(char: tuple, transform: pymupdf.Matrix) -> pymupdf.Rect:
    """Recover the oriented trace rectangle using its centre and baseline origin."""
    box = pymupdf.Rect(char[3])
    if not transform.a or not transform.b:
        return box * transform
    centre = ((box.tl + box.br) / 2) * transform
    origin = pymupdf.Point(char[2]) * transform
    width = 2 * (centre.x - origin.x)
    # The projected AABB is |cos| * width + |sin| * height along page x.
    a, b = abs(transform.a), abs(transform.b)
    height = (box.height - b * width) / a if a > b else (box.width - a * width) / b
    return pymupdf.Rect(origin.x, centre.y - height / 2, origin.x + width, centre.y + height / 2)


# ------------------------------------------------------------------ PDF font & stream primitives
@contextmanager
def _resource_stack(page: pymupdf.Page, owner_xref: int | None = None):
    """Keep borrowed resource pointers alive while MuPDF loads fonts or inline images."""
    if owner_xref is not None:
        pdf = pymupdf._as_pdf_document(page.parent)
        owner = mupdf.pdf_new_indirect(pdf, owner_xref, 0)
        resources = owner.pdf_dict_gets("Resources")
        if not resources.m_internal:
            resources = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))
    else:
        resources = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))
    if hasattr(mupdf, "PdfResourceStack"):
        raw = mupdf.pdf_resource_stack()
        raw.resources, raw.next = resources.m_internal, None
        yield mupdf.PdfResourceStack(raw)
    else:
        yield resources


class _Outline(mupdf.FzPathWalker2):
    """Record the same cubic path representation for TrueType, CFF and Type1."""

    def __init__(self, path):
        super().__init__()
        self.commands = []
        self.x = self.y = 0.
        self.use_virtual_moveto()
        self.use_virtual_lineto()
        self.use_virtual_curveto()
        self.use_virtual_closepath()
        if path.m_internal:
            mupdf.fz_walk_path(path, self, self.m_internal)

    def moveto(self, ctx, x, y):
        if not self.commands:
            # TrueType side bearings can translate otherwise identical paths.
            self.x, self.y = x, y
        self.commands.append(("M", x - self.x, y - self.y))

    def lineto(self, ctx, x, y):
        self.commands.append(("L", x - self.x, y - self.y))

    def curveto(self, ctx, x1, y1, x2, y2, x3, y3):
        self.commands.append(("C", x1 - self.x, y1 - self.y, x2 - self.x, y2 - self.y,
                              x3 - self.x, y3 - self.y))

    def closepath(self, ctx):
        self.commands.append(("Z",))


def _duplicates_notdef(face, gid: int) -> bool:
    """Detect a positive glyph ID containing the embedded face's missing-glyph outline."""
    wrapped = mupdf.FzFont(mupdf.ll_fz_keep_font(face))
    matrix = mupdf.FzMatrix()
    bounds = pymupdf.Rect(mupdf.fz_bound_glyph(wrapped, gid, matrix))
    missing = pymupdf.Rect(mupdf.fz_bound_glyph(wrapped, 0, matrix))
    if missing.is_empty or abs(bounds.width-missing.width) > .0001 or abs(bounds.height-missing.height) > .0001:
        return False

    absent = _Outline(mupdf.fz_outline_glyph(wrapped, 0, matrix)).commands
    return bool(absent) and _Outline(mupdf.fz_outline_glyph(wrapped, gid, matrix)).commands == absent


def _unicode_glyph(font, u: int, code: int) -> bool:
    """Check for a drawable glyph and reconcile Identity-H with the face's Unicode cmap."""
    if font.kind == "Type3":
        return True  # Type3 CharProc codes can start at zero.
    fd = font.desc.m_internal
    gid = font.desc.pdf_font_cid_to_gid(font.cid(code))
    if gid <= 0 or (not chr(u).isspace() and _duplicates_notdef(fd.font, gid)):
        return False
    if font.kind != "Type0" or font.length != 2:
        return True
    mapped = mupdf.ll_fz_encode_character(fd.font, u)
    if mapped:
        return gid == mapped
    if font.has_unicode_cmap is None:
        from fontTools.ttLib import TTFont, TTLibError

        font.has_unicode_cmap = False
        if fd.font.buffer:
            data = mupdf.ll_fz_buffer_storage_memoryview(fd.font.buffer, False)
            try:
                with TTFont(io.BytesIO(data), fontNumber=0) as tt:
                    font.has_unicode_cmap = "cmap" in tt and bool(tt.getBestCmap())
            except TTLibError:
                pass  # A raw CFF font program need not include an sfnt cmap.
    if font.has_unicode_cmap:
        return False
    # A subset may intentionally omit its TrueType cmap. In that case a
    # positive ToUnicode entry, rather than a CID extracted as Unicode, is needed.
    return bool(fd.to_unicode and mupdf.ll_pdf_lookup_cmap(fd.to_unicode, font.cid(code)) == u)


@dataclass
class _Font:
    xref: int
    name: str
    family: str
    kind: str
    length: int
    desc: mupdf.PdfFontDesc
    identity_gid: bool
    referencer: int = 0
    has_unicode_cmap: bool | None = None
    declared_weight: tuple[float | None, float | None] = (None, None)

    @classmethod
    def load(cls, page: pymupdf.Page, info: tuple, owner_xref: int | None = None) -> _Font:
        xref, _, kind, family, name, encoding = info[:6]
        ref = int(info[6]) if len(info) > 6 and info[6] else 0
        pdf = pymupdf._as_pdf_document(page.parent)
        if xref:
            obj = mupdf.pdf_new_indirect(pdf, xref, 0)
        else:
            if owner_xref is not None:
                res = mupdf.pdf_new_indirect(pdf, owner_xref, 0).pdf_dict_gets("Resources")
                if not res.m_internal:
                    res = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))
            else:
                res = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))
            obj = res.pdf_dict_gets("Font").pdf_dict_gets(name)
        with _resource_stack(page, owner_xref=owner_xref) as resources:
            desc = mupdf.PdfFontDesc(
                mupdf.ll_pdf_load_font(pdf.m_internal, resources.m_internal, obj.m_internal)
            )
        actual = mupdf.ll_fz_font_name(desc.m_internal.font)
        if actual:
            try:
                actual.encode("utf8")
            except UnicodeEncodeError:
                actual = actual.encode("utf8", "surrogateescape").decode("latin1")
            family = actual
        identity = False
        if kind == "Type0" and encoding == "Identity-H":
            descendant = obj.pdf_dict_gets("DescendantFonts").pdf_array_get(0)
            subtype = descendant.pdf_dict_gets("Subtype").pdf_to_name()
            mapping = descendant.pdf_dict_gets("CIDToGIDMap")
            identity = subtype == "CIDFontType2" and (
                not mapping.m_internal or mapping.pdf_to_name() == "Identity"
            )
        length = 1 if kind != "Type0" else (2 if encoding == "Identity-H" else 0)
        return cls(xref, name, re.sub(r"^[A-Z]{6}\+", "", family), kind, length, desc, identity, ref,
                   declared_weight=fonts.pdf_weight(obj, desc))

    def cid(self, code: int) -> int:
        return mupdf.ll_pdf_lookup_cmap(self.desc.m_internal.encoding, code)

    def width(self, code: int) -> int:
        return mupdf.ll_pdf_lookup_hmtx(self.desc.m_internal, self.cid(code)).w

    def advance_em(self, code: int) -> float:
        gid = self.desc.pdf_font_cid_to_gid(self.cid(code))
        return float(mupdf.ll_fz_advance_glyph(self.desc.m_internal.font, gid, 0))

    def pieces(self, blob: bytes):
        if self.length:
            if len(blob) % self.length:
                raise ValueError("incomplete character code in text operand")
            for off in range(0, len(blob), self.length):
                yield blob[off:off + self.length]
        else:
            view = memoryview(blob)
            end = mupdf.python_buffer_data(view[len(view):])
            off = 0
            while off < len(view):
                start = mupdf.python_buffer_data(view[off:])
                size, _ = mupdf.ll_pdf_decode_cmap(self.desc.m_internal.encoding, start, end)
                if not 0 < size <= len(view) - off:
                    raise ValueError("invalid composite font character code")
                yield blob[off:off + size]
                off += size

    def encoded(self, code: int) -> bytes:
        if self.length:
            return code.to_bytes(self.length, "big")
        for size in range(max(1, (code.bit_length() + 7) // 8), 5):
            blob = code.to_bytes(size, "big")
            view = memoryview(blob)
            decoded = mupdf.ll_pdf_decode_cmap(
                self.desc.m_internal.encoding,
                mupdf.python_buffer_data(view),
                mupdf.python_buffer_data(view[size:]),
            )
            if decoded == (size, code):
                return blob
        raise ValueError("source code outside the font's codespace")

    def codes(self, text: str, observed: list[tuple[int, int]]) -> dict[str, int]:
        wanted = set(map(ord, text))
        found: dict[int, int] = {}
        fd = self.desc.m_internal
        matrix = mupdf.FzMatrix(1, 0, 0, 1, 0, 0)

        def take(u: int, code: int) -> None:
            cid = self.cid(code)
            if cid < 0:
                return
            gid = self.desc.pdf_font_cid_to_gid(cid)
            if (gid <= 0 and self.kind != "Type3") or not _unicode_glyph(self, u, code):
                return
            if not self.length:
                try:
                    self.encoded(code)
                except ValueError:
                    return
            bbox = mupdf.ll_fz_bound_glyph(fd.font, gid, matrix.internal())
            if chr(u).isspace() or (bbox.x1 - bbox.x0 > 1e-6 and bbox.y1 - bbox.y0 > 1e-6):
                found[u] = code

        if self.identity_gid:
            for u, gid in observed:
                if u in wanted and 0 < gid < 65536 and (
                    not fd.to_unicode or mupdf.ll_pdf_lookup_cmap(fd.to_unicode, gid) == u
                ):
                    take(u, gid)
        if self.length != 1 and not fd.to_unicode:
            return {chr(u): code for u, code in found.items()}
        for code in range(256 if self.length == 1 else 65536):
            if wanted == found.keys():
                break
            cid = self.cid(code)
            if cid < 0:
                continue
            if fd.to_unicode:
                u = mupdf.ll_pdf_lookup_cmap(fd.to_unicode, cid)
            elif self.length == 1:
                gid = self.desc.pdf_font_cid_to_gid(cid)
                name = mupdf.ll_fz_get_glyph_name2(fd.font, gid)
                u = mupdf.fz_unicode_from_glyph_name(name) if name else -1
            else:
                continue
            if u in wanted and u not in found:
                take(u, code)
        return {chr(u): code for u, code in found.items()}


@dataclass
class _State:
    font: str = ""
    size: float = 0.0
    spacing: float = 0.0
    word_spacing: float = 0.0
    hscale: float = 100.0
    leading: float = 0.0
    render: int = 0
    rise: float = 0.0
    line_width: float = 1.0
    line_join: int = 0
    ctm: pymupdf.Matrix | None = None
    fill_alpha: float = 1.0
    stroke_alpha: float = 1.0


@dataclass
class _Glyph:
    code: int
    data: bytes
    font: _Font
    state: _State
    marker: int

    def skip(self) -> bytes:
        spacing = self.state.spacing
        if self.data == b" ":
            spacing += self.state.word_spacing
        # MuPDF converts a glyph advance to em in single precision before
        # multiplying by Tf. Preserve that order when replacing Tj with a TJ
        # displacement, including ties at a device pixel or extraction boundary.
        em = np.float32(self.font.width(self.code)) * np.float32(.001)
        size = np.float32(self.state.size)
        step = em * size + np.float32(spacing)
        # Numeric TJ multiplies by Tf before converting from thousandths.
        unit = np.float32(.001)
        amount = step / unit / size
        if amount * size * unit != step:
            amount = min((amount, np.nextafter(amount, np.float32(-np.inf)),
                          np.nextafter(amount, np.float32(np.inf))),
                         key=lambda n: abs(n * size * unit - step))
        return _number(-float(amount)).encode()


@dataclass
class _Show:
    start: int
    end: int
    parts: list[bytes | _Glyph]
    prefix: bytes
    state_after: _State
    tlm_after: pymupdf.Matrix
    actual_text: tuple = ()

    def tagged(self, tag: str) -> bytes:
        chunks = [self.prefix]
        for part in self.parts:
            if isinstance(part, _Glyph):
                code = part.data.hex()
                chunks.append(f"/{tag}{part.marker} BMC <{code}> Tj EMC".encode())
            else:
                chunks.append(b"[" + part + b"] TJ")
        return b" ".join(chunks)

    def edited(self, removed: set[int]) -> bytes:
        chunks = []
        for part in self.parts:
            if isinstance(part, _Glyph):
                if part.marker in removed:
                    chunks.append(part.skip())
                else:
                    chunks.append(b"<" + part.data.hex().encode() + b">")
            else:
                chunks.append(part)
        return self.prefix + b" [" + b" ".join(chunks) + b"] TJ"


@dataclass(frozen=True)
class _Fit:
    x: float = 1.0
    y: float = 1.0
    down: float = 0.0
    stroke: float = 0.0


@dataclass(frozen=True)
class _Letter:
    font: _Font
    code: int
    family: str
    exact: bool = True
    fit: _Fit = _Fit()
    # For a stand-in letter: the source face we recognised but could not use,
    # and the catalog file that would supply it.
    source: str = ""
    source_file: str = ""


def _operators(page: pymupdf.Page, data: bytes, owner_xref: int | None = None):
    """Tokenize a PDF content stream with MuPDF's lexer."""
    stream = mupdf.fz_open_buffer(pymupdf.JM_BufferFromBytes(data))
    lex = mupdf.PdfLexbuf(mupdf.PDF_LEXBUF_SMALL)
    args = []
    while True:
        start = stream.fz_tell()
        kind = mupdf.pdf_lex(stream, lex)
        end = stream.fz_tell()
        if kind == mupdf.PDF_TOK_EOF:
            break
        if kind == mupdf.PDF_TOK_OPEN_DICT:
            obj = mupdf.pdf_parse_dict(pymupdf._as_pdf_document(page.parent), stream, lex)
            args.append((kind, obj, end-2, stream.fz_tell()))
            continue
        raw = data[start:end].lstrip(b"\x00\t\n\x0c\r ")
        while raw.startswith(b"%"):
            raw = re.sub(rb"^%[^\r\n]*(?:\r\n?|\n)\s*", b"", raw)
        if kind != mupdf.PDF_TOK_KEYWORD:
            args.append((kind, raw, end - len(raw)))
            continue
        op = lex.m_internal.scratch
        if op == "BI":
            pdf = pymupdf._as_pdf_document(page.parent)
            image_dict = mupdf.pdf_parse_dict(pdf, stream, lex)
            if stream.fz_read_byte() == 13 and stream.fz_peek_byte() == 10:
                stream.fz_read_byte()
            with _resource_stack(page, owner_xref=owner_xref) as resources:
                mupdf.pdf_load_inline_image(pdf, resources, image_dict, stream)
            # ASCIIHex / ASCII85 decoders can stop after the final sample,
            # leaving the optional end-of-data marker ahead of the EI token.
            eod = re.match(rb"[\x00\t\n\f\r ]*(?:~>|>)", data[stream.fz_tell():stream.fz_tell()+32])
            if eod:
                stream.fz_seek(eod.end(), 1)
            if mupdf.pdf_lex(stream, lex) != mupdf.PDF_TOK_KEYWORD or lex.m_internal.scratch != "EI":
                raise ValueError("invalid inline image terminator")
        else:
            yield op, args, end
        args = []


def _show_parts(operands, state: _State, font: _Font, selected_gids: set, markers):
    for token, raw, _ in operands:
        if token in (mupdf.PDF_TOK_INT, mupdf.PDF_TOK_REAL):
            yield raw
        elif token == mupdf.PDF_TOK_STRING:
            blob = _string(raw)
            plain = bytearray()
            for piece in font.pieces(blob):
                code = int.from_bytes(piece, "big")
                gid = font.desc.pdf_font_cid_to_gid(font.cid(code))
                if (font.family, gid) in selected_gids:
                    if plain:
                        yield b"<" + plain.hex().encode() + b">"
                        plain.clear()
                    yield _Glyph(code, piece, font, replace(state), next(markers))
                else:
                    plain.extend(piece)
            if plain:
                yield b"<" + plain.hex().encode() + b">"


def _shows(
    page: pymupdf.Page,
    data: bytes,
    resources: dict[str, _Font],
    selected_gids: set[tuple[str, int]],
    owner_xref: int | None = None,
    include_hidden: bool = False,
) -> list[_Show]:
    """Index source character codes matching ``selected_gids`` and their text line matrices."""
    state, stack, shows = _State(), [], []
    markers = count()
    if owner_xref is not None:
        pdf = pymupdf._as_pdf_document(page.parent)
        res_dict = mupdf.pdf_new_indirect(pdf, owner_xref, 0).pdf_dict_gets("Resources")
        if not res_dict.m_internal:
            res_dict = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))
    else:
        res_dict = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))

    tlm = pymupdf.Identity
    properties = []
    for op, args, end in _operators(page, data, owner_xref=owner_xref):
        if op in ("BDC", "BMC"):
            override = None
            if op == "BDC" and len(args) == 2:
                prop = args[1]
                if prop[0] == mupdf.PDF_TOK_OPEN_DICT:
                    obj, start, stop = prop[1:]
                else:
                    obj = res_dict.pdf_dict_gets("Properties").pdf_dict_gets(_name(prop[1]))
                    start, stop = prop[2], prop[2]+len(prop[1])
                if obj.pdf_dict_gets("ActualText").m_internal:
                    # The replacement has its own Unicode mapping. Remove the
                    # stale override only on this invocation, retaining MCID,
                    # language and every other marked-content property.
                    local = mupdf.pdf_copy_dict(obj)
                    local.pdf_dict_dels("ActualText")
                    buf = mupdf.fz_new_buffer(128)
                    out = mupdf.FzOutput(buf)
                    mupdf.pdf_print_obj(out, local, 1, 1)
                    out.fz_close_output()
                    override = (start, stop, bytes(mupdf.fz_buffer_storage_memoryview(buf, False)))
            properties.append(override)
        elif op == "EMC" and properties:
            properties.pop()
        elif op == "q":
            stack.append(replace(state))
        elif op == "Q" and stack:
            state = stack.pop()
        elif op in ("BT", "ET"):
            tlm = pymupdf.Identity
        elif op == "Tm" and len(args) >= 6:
            tlm = pymupdf.Matrix(*(float(a[1]) for a in args[-6:]))
        elif op == "Td" and len(args) >= 2:
            tx, ty = float(args[-2][1]), float(args[-1][1])
            tlm = pymupdf.Matrix(1, 0, 0, 1, tx, ty) * tlm
        elif op == "TD" and len(args) >= 2:
            tx, ty = float(args[-2][1]), float(args[-1][1])
            state.leading = -ty
            tlm = pymupdf.Matrix(1, 0, 0, 1, tx, ty) * tlm
        elif op == "T*":
            tlm = pymupdf.Matrix(1, 0, 0, 1, 0, -state.leading) * tlm
        elif op == "TL" and args:
            state.leading = float(args[-1][1])
        elif op == "Tz" and args:
            state.hscale = float(args[-1][1])
        elif op == "Ts" and args:
            state.rise = float(args[-1][1])
        elif op == "j" and args:
            state.line_join = int(float(args[-1][1]))
        elif op == "w" and args:
            state.line_width = float(args[-1][1])
        elif op == "Tf" and len(args) >= 2:
            state.font = _name(args[-2][1])
            state.size = float(args[-1][1])
        elif op in ("Tc", "Tw", "Tr") and args:
            setattr(state, {"Tc": "spacing", "Tw": "word_spacing", "Tr": "render"}[op], float(args[-1][1]))
        elif op == "gs" and args:
            gs = res_dict.pdf_dict_gets("ExtGState").pdf_dict_gets(_name(args[-1][1]))
            for key, attr in (
                ("ca", "fill_alpha"),
                ("CA", "stroke_alpha"),
                ("LW", "line_width"),
                ("LJ", "line_join"),
            ):
                value = gs.pdf_dict_gets(key)
                if value.m_internal:
                    setattr(state, attr, value.pdf_to_real())
        elif op == "cm" and len(args) >= 6:
            state.ctm = pymupdf.Matrix(*(float(a[1]) for a in args[-6:])) * (state.ctm or pymupdf.Identity)
        elif op in ("TJ", "Tj", "'", '"') and args:
            prefix = b""
            operands = args
            if op == '"':
                state.word_spacing, state.spacing = (float(a[1]) for a in args[:2])
                tlm = pymupdf.Matrix(1, 0, 0, 1, 0, -state.leading) * tlm
                prefix = args[0][1] + b" Tw " + args[1][1] + b" Tc T* "
                operands = args[2:]
            elif op == "'":
                tlm = pymupdf.Matrix(1, 0, 0, 1, 0, -state.leading) * tlm
                prefix = b"T* "
            font = resources.get(state.font)
            visible = (
                (state.render in (0, 2) and state.fill_alpha > 0)
                or (state.render in (1, 2) and state.stroke_alpha > 0)
            )
            if font and (visible or include_hidden) and state.size:
                parts = list(_show_parts(operands, state, font, selected_gids, markers))
                if any(isinstance(part, _Glyph) for part in parts):
                    show = _Show(
                        start=args[0][2],
                        end=end,
                        parts=parts,
                        prefix=prefix,
                        state_after=replace(state),
                        tlm_after=pymupdf.Matrix(tlm),
                        actual_text=tuple(prop for prop in properties if prop),
                    )
                    shows.append(show)
    return shows


def _splice_edits(data: bytes, edits: list[tuple[int, int, bytes]]) -> bytes:
    """Apply non-overlapping byte-range replacements ``(start, end, replacement)``."""
    ordered = sorted(edits, key=lambda it: (it[0], it[1]))
    chunks: list[bytes] = []
    pos = 0
    for start, end, repl in ordered:
        chunks.extend((data[pos:start], b" ", repl, b" "))
        pos = end
    chunks.append(data[pos:])
    return b"".join(chunks)


def _survivors_page(source: bytes, tag: str, tagged: bytes, boxes: list[pymupdf.Rect]) -> set[int]:
    with pymupdf.open(stream=source) as scratch:
        pg = scratch[0]
        pg.set_rotation(0)
        scratch.xref_set_key(pg.xref, "Annots", "[]")
        pg.set_contents(overlay.new_stream_object(scratch, "<<>>", tagged))
        overlay.redact_text_only(pg, boxes)
        return {int(s) for s in re.findall(tag.encode() + rb"(\d+)\s+BMC\b", pg.read_contents())}


def _paints(spans: list[dict], char: tuple, style: dict, mode: int) -> tuple[dict, dict]:
    if mode == 2 and style["type"] in (0, 1):
        step = 1 if style["type"] == 0 else -1
        other = next(
            (
                s
                for s in spans
                if s["seqno"] == style["seqno"] + step
                and s["type"] == 1 - style["type"]
                and s["font"] == style["font"]
                and char in s["chars"]
            ),
            style,
        )
        return (style, other) if step == 1 else (other, style)
    return style, style


def _check_removal(
    pg: pymupdf.Page,
    before: list[dict],
    picked: list[tuple[tuple, dict]],
    glyphs: list[_Glyph],
) -> None:
    """Verify every untouched glyph stays at its exact original position."""
    removed: set[tuple[int, tuple]] = set()
    for (char, span), glyph in zip(picked, glyphs):
        for paint in _paints(before, char, span, int(glyph.state.render)):
            removed.add((id(paint), char))

    def origins(spans: list[dict], skip: set[tuple[int, tuple]]) -> dict:
        result: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
        for span in spans:
            for char in span["chars"]:
                if (id(span), char) not in skip:
                    result[span["font"], span["type"], char[:2]].append(char[2])
        return result

    expected = origins(before, removed)
    actual = origins(pg.get_texttrace(), set())
    if actual.keys() == expected.keys():
        for key, points in expected.items():
            other = actual[key]
            if len(points) != len(other) or any(math.dist(a, b) > 0.005 for a, b in zip(points, other)):
                break
        else:
            return
    raise ValueError("removing the selection would change neighbouring text")


def _local_resources(page: pymupdf.Page) -> None:
    pdfpage = pymupdf._as_pdf_page(page.this)
    resources = mupdf.pdf_copy_dict(mupdf.pdf_page_resources(pdfpage))
    for key in ("Font", "ExtGState"):
        item = resources.pdf_dict_gets(key)
        if item.m_internal:
            resources.pdf_dict_puts(key, mupdf.pdf_copy_dict(item))
    pdfpage.obj().pdf_dict_puts("Resources", resources)


def _color_op(span: dict, stroke: bool = False) -> str:
    color = span["color"]
    color = (color,) if isinstance(color, (int, float)) else color
    op = {1: "g", 3: "rg", 4: "k"}[len(color)]
    return " ".join(map(_number, color)) + " " + (op.upper() if stroke else op)


def _opacity_gs(
    pg: pymupdf.Page,
    names: dict[tuple[float, float], str],
    fill: float,
    stroke: float,
    *,
    force: bool = False,
) -> str | None:
    if not force and fill == stroke == 1.0:
        return None
    if (fill, stroke) not in names:
        doc = pg.parent
        base = "Resources/ExtGState/"
        i = len(names) + 1
        while doc.xref_get_key(pg.xref, base + f"PatchAlpha{i}")[0] != "null":
            i += 1
        name = f"PatchAlpha{i}"
        doc.xref_set_key(pg.xref, base + name, f"<< /ca {_number(fill)} /CA {_number(stroke)} >>")
        names[fill, stroke] = name
    return names[fill, stroke]


def _source_ink(font: _Font, samples: dict[str, int]) -> dict[str, fonts.Ink]:
    em = fonts.STYLE_EM
    face = mupdf.FzFont(mupdf.ll_fz_keep_font(font.desc.m_internal.font))
    matrix = mupdf.FzMatrix(em, 0, 0, -em, 0, 0)
    clip = mupdf.FzIrect(-2 * em, -2 * em, 2 * em, 2 * em)
    result: dict[str, fonts.Ink] = {}
    for ch, code in samples.items():
        gid = font.desc.pdf_font_cid_to_gid(font.cid(code))
        pix = mupdf.fz_render_glyph_pixmap(face, gid, matrix, clip, 8)
        if not pix.m_internal or pix.n() != 1:
            continue
        mask = np.frombuffer(mupdf.fz_pixmap_samples_memoryview(pix), np.uint8).reshape(pix.h(), pix.w())
        ink = fonts.measure_ink(mask, pix.y(), font.width(code) / 1000)
        if ink:
            result[ch] = ink
    return result


def _class_from_ink(font: _Font, samples: dict[str, fonts.Ink]) -> str:
    contrast = [
        m.horizontal / m.vertical
        for ch, m in samples.items()
        if "가" <= ch <= "힣" and m.vertical and m.horizontal
    ]
    if not contrast and font.kind == "Type3":
        contrast = [m.horizontal / m.vertical for m in samples.values() if m.vertical and m.horizontal]
    if contrast:
        return "serif" if median(contrast) < 0.68 else "sans"
    if font.kind != "Type3":
        family = fields.fix_mojibake(font.family).lower()
        if any(h in family for h in fields.SANS_HINTS + fields.SERIF_HINTS):
            return fields.font_class(family)
        return "serif" if mupdf.ll_fz_font_is_serif(font.desc.m_internal.font) else "sans"
    return fields.font_class(fields.fix_mojibake(font.family))


def _fit_face(source: dict[str, fonts.Ink], reference: dict[str, fonts.Ink]) -> tuple[_Fit, float]:
    pairs = [(source[ch], ink) for ch, ink in reference.items() if ch in source]
    if not pairs:
        return _Fit(), float("inf")
    sx = 1.0
    stroke = 0.0
    residual = 0.0
    for _ in range(3):
        sy = median((a.bottom - a.top - stroke) / max(b.bottom - b.top, 1e-4) for a, b in pairs)
        sy = min(1.5, max(0.65, sy))
        residuals = [
            old - new * scale
            for a, b in pairs
            for old, new, scale in ((a.vertical, b.vertical, sx), (a.horizontal, b.horizontal, sy))
            if old and new
        ]
        residual = median(residuals) if residuals else 0.0
        stroke = min(0.16, max(0.0, residual)) if residual > 0.009 else 0.0
    down = median(a.bottom - sy * b.bottom for a, b in pairs) - stroke / 2
    return _Fit(sx, sy, down, stroke), abs(residual)


def _fit_syllable(fit: _Fit, source: list[fonts.Ink], ink: fonts.Ink | None, width: int) -> _Fit:
    if not source or ink is None or width <= 0:
        return fit
    top, bottom = (median(getattr(m, edge) for m in source) for edge in ("top", "bottom"))
    sx = fit.x
    stems = [m.vertical for m in source if m.vertical]
    stroke = fit.stroke
    if stems and ink.vertical:
        lower = 0.93 * median(stems) - ink.vertical * sx
        stroke = min(stroke, max(0.0, lower, 0.5 * ink.gap_y * fit.y))
    sy = min(1.5, max(0.65, (bottom - top - stroke) / max(ink.bottom - ink.top, 1e-4)))
    return _Fit(sx, sy, bottom - ink.bottom * sy - stroke / 2, stroke)


class _FontEncodingError(ValueError):
    """The face cannot provide every requested glyph in a PDF."""


def _encoded_subset(path: str, number: int, text: str) -> tuple[bytes, dict[str, int]]:
    from fontTools import subset
    from fontTools.ttLib import TTFont

    with TTFont(fonts._source(path), fontNumber=number) as tt:
        missing = set(map(ord, text)) - (tt.getBestCmap() or {}).keys()
        if missing:
            raise _FontEncodingError(
                "installed font lacks " + ", ".join(f"U+{u:04X}" for u in sorted(missing))
            )
        options = subset.Options()
        options.drop_tables.append("meta")
        sub = subset.Subsetter(options=options)
        sub.populate(text=text)
        sub.subset(tt)
        fonts._distinct_glyph_ids(tt)
        prefix = "".join(chr(65 + b % 26) for b in uuid4().bytes[:6]) + "+"
        # FreeType/MuPDF treat DF-prefixed PostScript names as DynaFont "tricky" fonts, which changed glyph
        # rendering and the fitted size about once in 676 runs. Never emit that prefix.
        if prefix.startswith("DF"):
            prefix = "XF" + prefix[2:]
        for entry in tt["name"].names:
            if entry.nameID in (1, 3, 4, 6, 16):
                entry.string = prefix + entry.toUnicode()
        if "CFF " in tt:
            cff = tt["CFF "].cff
            cff.fontNames[0] = prefix + cff.fontNames[0]
        buf = io.BytesIO()
        tt.save(buf)
        data = buf.getvalue()
        codes = _probe_codes(data, text)
        if codes is None and "CFF " in tt:
            # CID-keyed CFF (most CJK .otf) does not map back to Unicode once
            # embedded; the same outlines as TrueType do.
            _cff_to_glyf(tt)
            buf = io.BytesIO()
            tt.save(buf)
            data = buf.getvalue()
            codes = _probe_codes(data, text)
    if codes is None:
        raise _FontEncodingError("installed subset cannot encode the replacement")
    return data, codes


def _probe_codes(data: bytes, text: str) -> dict[str, int] | None:
    with pymupdf.open() as probe:
        page = probe.new_page()
        page.insert_font(fontname="Probe", fontbuffer=data)
        font = _Font.load(page, page.get_fonts()[0])
        codes = font.codes(text, [])
    return codes if len(codes) == len(set(text)) else None


def _cff_to_glyf(tt) -> None:
    """Replace CFF outlines with quadratic TrueType outlines in place."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import newTable

    order = tt.getGlyphOrder()
    glyph_set = tt.getGlyphSet()
    glyphs = {}
    for name in order:
        pen = TTGlyphPen(glyph_set)
        glyph_set[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyphs[name] = pen.glyph()
    tt["loca"] = newTable("loca")
    tt["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, glyphs
    for tag in ("CFF ", "VORG"):
        if tag in tt:
            del tt[tag]
    tt["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for key in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
                "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(maxp, key, 0)
    maxp.maxZones = 1
    tt["head"].indexToLocFormat = 0
    tt["head"].glyphDataFormat = 0
    post = tt["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, None
    tt.sfntVersion = "\x00\x01\x00\x00"


def _install_font(page: pymupdf.Page, data: bytes) -> _Font:
    existing = {f[4] for f in page.get_fonts(full=True)}
    index = 1
    while f"PatchFont{index}" in existing:
        index += 1
    name = f"PatchFont{index}"
    page.insert_font(fontname=name, fontbuffer=data)
    return _Font.load(page, next(f for f in page.get_fonts() if f[4] == name))


def _fallback_groups(family: str, font_class: str) -> tuple[fonts.FontChain, list[list[str]]]:
    chain = fonts.resolve(family, font_class)
    same_class = "FormSerifKR" if font_class == "serif" else "FormSansKR"
    preferred = [chain.primary]
    if not chain.exact:
        preferred.extend(p for p in chain.paths if Path(p).name.startswith(same_class))
    groups = [preferred, *([p] for p in chain.paths if p not in preferred)]
    return chain, groups


def _rank_fallback_candidates(
    chain: fonts.FontChain,
    group: list[str],
    samples: dict[str, fonts.Ink],
    declared_weight,
) -> list[tuple[tuple[bool, float], str, int, _Fit]]:
    from fontTools.ttLib import TTLibError

    candidates: list[tuple[tuple[bool, float], str, int, _Fit]] = []
    faces = dict.fromkeys(face for path in group for face in fonts.style_faces(path))
    for path, number in faces:
        try:
            fit, cost = _fit_face(samples, fonts.face_ink(path, number, samples))
            cost = fonts.vector_weight_cost(path, number, declared_weight, cost)
        except (OSError, TTLibError):
            continue
        candidates.append((cost, path, number, fit))
    if candidates:
        best_weight, best_ink = min(item[0] for item in candidates)
        candidates.sort(
            key=lambda item: (
                0
                if (
                    chain.exact
                    and item[1] == chain.primary
                    and item[2] == 0
                    and item[0][0] == best_weight
                    and item[0][1] <= best_ink + 0.005
                )
                else 1,
                item[0],
            )
        )
    return candidates


def _fallback_install(
    pg: pymupdf.Page,
    family: str,
    font_class: str,
    samples: dict[str, fonts.Ink],
    missing: list[str],
    declared_weight,
    only: tuple[str, int] | None = None,
    partial: bool = False,
) -> dict[str, _Letter]:
    from fontTools.ttLib import TTFont, TTLibError

    chain, groups = _fallback_groups(family, font_class)
    # The weight the PDF's font asks for, by name or as declared.
    wanted = fonts._family_and_weight(family)[1] or (
        round(declared_weight[0]) if declared_weight and declared_weight[0] else None)
    if only is not None:
        # The face was identified from the printed glyphs: use exactly it.
        chain = fonts.FontChain((only[0],), True)
        groups = [[only[0]]]
    hangul = [m for ch, m in samples.items() if "가" <= ch <= "힣"]
    remaining = dict.fromkeys(missing)
    result: dict[str, _Letter] = {}
    error: Exception | None = None
    for group in groups:
        if not remaining:
            break
        ranked = _rank_fallback_candidates(chain, group, samples, declared_weight)
        if only is not None:
            ranked = [r for r in ranked if r[1:3] == tuple(only)] or [((False, 0.), only[0], only[1], _Fit())]
        for _, path, number, fit in ranked:
            try:
                with TTFont(fonts._source(path), fontNumber=number, lazy=True) as tt:
                    cmap = tt.getBestCmap() or {}
                    letters = "".join(ch for ch in remaining if ord(ch) in cmap)
            except (OSError, TTLibError):
                continue
            if not letters:
                continue
            try:
                data, codes = _encoded_subset(path, number, letters)
                fonts.note_catalog_use(path)  # a downloaded face this edit now draws with
            except (_FontEncodingError, OSError, TTLibError) as exc:
                error = exc
                continue
            face = _install_font(pg, data)
            exact_face = chain.exact and path == chain.primary and (
                not path.lower().endswith((".ttc", ".otc")) or fonts._weighs(path, wanted, number))
            exact_identity = (
                exact_face
                and number == 0
                and fit.stroke == 0.0
                and abs(fit.y - 1.0) < 0.03
                and abs(fit.down) < 0.03
            )
            syllables = [ch for ch in codes if "가" <= ch <= "힣" and hangul] if not exact_identity else []
            inks = fonts.face_ink(path, number, syllables) if syllables else {}
            for ch, code in codes.items():
                shape = _Fit() if exact_identity else _fit_syllable(fit, hangul, inks.get(ch), face.width(code))
                result[ch] = _Letter(face, code, Path(path).name, exact_face, shape)
                del remaining[ch]
            if not remaining:
                break
    if remaining and not (partial and result):
        raise error or _FontEncodingError(
            "installed font lacks " + ", ".join(f"U+{ord(ch):04X}" for ch in remaining)
        )
    return result


def _fallback_measure_em(
    family: str,
    font_class: str,
    samples: dict[str, fonts.Ink],
    chars: Sequence[str],
    declared_weight,
) -> dict[str, float]:
    """Read-only per-character em-normalized advance width matching ``_fallback_install``."""
    from fontTools.ttLib import TTFont, TTLibError

    chain, groups = _fallback_groups(family, font_class)
    hangul = [m for ch, m in samples.items() if "가" <= ch <= "힣"]
    remaining = dict.fromkeys(chars)
    advances: dict[str, float] = {}
    for group in groups:
        if not remaining:
            break
        for _, path, number, fit in _rank_fallback_candidates(chain, group, samples, declared_weight):
            try:
                with TTFont(fonts._source(path), fontNumber=number, lazy=True) as tt:
                    cmap = tt.getBestCmap() or {}
                    em = float(tt["head"].unitsPerEm or 1000)
                    hmtx = tt["hmtx"].metrics
                    matched = [ch for ch in list(remaining) if ord(ch) in cmap]
                    if not matched:
                        continue
                    exact_identity = (
                        chain.exact
                        and path == chain.primary
                        and number == 0
                        and fit.stroke == 0.0
                        and abs(fit.y - 1.0) < 0.03
                        and abs(fit.down) < 0.03
                    )
                    syllables = [ch for ch in matched if "가" <= ch <= "힣" and hangul] if not exact_identity else []
                    inks = fonts.face_ink(path, number, syllables) if syllables else {}
                    for ch in matched:
                        gname = cmap[ord(ch)]
                        w_raw = hmtx[gname][0] / em
                        shape = (
                            _Fit()
                            if exact_identity
                            else _fit_syllable(fit, hangul, inks.get(ch), int(round(w_raw * 1000)))
                        )
                        advances[ch] = w_raw * shape.x
                        del remaining[ch]
            except (OSError, TTLibError):
                continue
            if not remaining:
                break
    for ch in remaining:
        advances[ch] = 1.0 if _is_cjk(ch) else 0.55
    return advances


# ------------------------------------------------------------------ native data models
@dataclass(frozen=True)
class Word:
    """One visible word on a page in reading-frame coordinates."""

    text: str
    rect: tuple[float, float, float, float]  # (x0, y0, x1, y1) reading space
    unrot_rect: tuple[float, float, float, float]  # (x0, y0, x1, y1) unrotated page space
    baseline: float  # baseline y in reading space
    font: str
    size: float  # vertical em size in pts
    hscale: float = 1.0  # original horizontal scale (Tz / 100)
    color: tuple[float, ...] = (0.0,)
    word_no: int = 0
    line_no: int = 0
    block_no: int = 0
    chars: tuple[dict[str, Any], ...] = ()
    # Last word of a line: True when the PDF prints a space after it, False when the
    # line runs to its column edge with none (a producer breaking inside a word),
    # None when the line break says nothing.
    space_after: bool | None = None

    @property
    def x0(self) -> float:
        return self.rect[0]

    @property
    def y0(self) -> float:
        return self.rect[1]

    @property
    def x1(self) -> float:
        return self.rect[2]

    @property
    def y1(self) -> float:
        return self.rect[3]

    @property
    def width(self) -> float:
        return self.rect[2] - self.rect[0]

    @property
    def height(self) -> float:
        return self.rect[3] - self.rect[1]


@dataclass(frozen=True)
class PlacedWord:
    """A word's planned destination after reflow (reading space and unrotated space)."""

    text: str
    line_index: int
    x0: float
    x1: float
    y0: float
    y1: float
    baseline: float
    unrot_rect: tuple[float, float, float, float]
    scale_x: float
    is_replacement: bool
    source_word: Word | None = None
    font: str = ""
    size: float = 0.0
    color: tuple[float, ...] = (0.0,)

    @property
    def width(self) -> float:
        return self.x1 - self.x0


@dataclass
class FontMetrics:
    """Read-only text measurement metrics for native reflow planning."""

    font_name: str
    font_class: str
    size: float
    hscale: float = 1.0
    space_width: float = 0.0
    tracking: float = 0.0
    line_height: float = 0.0
    _char_width_fn: Callable[[str], float] | None = None
    _text_width_fn: Callable[[str], float] | None = None
    _batch_width_fn: Callable[[str], dict[str, float]] | None = None
    _cache: dict[str, float] = field(default_factory=dict)

    def prewarm(self, text: str) -> None:
        if self._batch_width_fn is None:
            return
        missing = "".join(dict.fromkeys(ch for ch in text if not ch.isspace() and ch not in self._cache))
        if missing:
            self._cache.update(self._batch_width_fn(missing))

    def char_width(self, ch: str, *, scale_x: float = 1.0) -> float:
        if ch.isspace():
            return (self.space_width or 0.30 * self.size * self.hscale) * scale_x
        if ch in self._cache:
            return self._cache[ch] * scale_x
        if self._batch_width_fn is not None:
            self._cache.update(self._batch_width_fn(ch))
            if ch in self._cache:
                return self._cache[ch] * scale_x
        if self._char_width_fn is not None:
            w = float(self._char_width_fn(ch))
        elif self._text_width_fn is not None:
            w = float(self._text_width_fn(ch))
        else:
            w = (0.95 if _is_cjk(ch) else 0.55) * self.size * self.hscale
        self._cache[ch] = w
        return w * scale_x

    def measure(self, text: str, *, scale_x: float = 1.0) -> float:
        if not text:
            return 0.0
        if self._text_width_fn is not None and self._char_width_fn is None and self._batch_width_fn is None:
            return float(self._text_width_fn(text)) * scale_x
        self.prewarm(text)
        total = 0.0
        for i, ch in enumerate(text):
            total += self.char_width(ch, scale_x=1.0)
            if i + 1 < len(text) and self.tracking:
                total += self.tracking
        return total * scale_x

    def char_widths(self, text: str, *, scale_x: float = 1.0) -> list[float]:
        return [self.char_width(ch, scale_x=scale_x) for ch in text]

    @classmethod
    def from_page(
        cls,
        page: pymupdf.Page,
        target_words: Sequence[Word],
        *,
        line_words: Sequence[Word] | None = None,
    ) -> FontMetrics:
        """Build accurate read-only metrics from ``page``'s embedded font + fallback chain."""
        anchor = target_words[0] if target_words else (line_words[0] if line_words else None)
        if anchor is None:
            raise ValueError("at least one word is required to build FontMetrics")
        family = fields.fix_mojibake(anchor.font)
        em = anchor.size or max(anchor.height, 8.0)
        hscale = anchor.hscale or 1.0
        eff_size = em * hscale

        # Measure typical inter-word spacing from the line if available.
        gaps: list[float] = []
        ref_words = list(line_words) if line_words else list(target_words)
        for a, b in zip(ref_words, ref_words[1:]):
            g = b.x0 - a.x1
            if 0.05 * em <= g <= 2.0 * em:
                gaps.append(g)
        space_w = float(median(gaps)) if gaps else max(2.0, 0.28 * eff_size)

        # Load matching embedded font(s) on the page (read-only).
        doc = page.parent
        embedded_fonts: list[_Font] = []
        for info in page.get_fonts(full=True):
            if info[2] == "Type0" and doc.xref_get_key(info[0], "DescendantFonts")[0] == "null":
                continue
            ref = int(info[6]) if len(info) > 6 and info[6] else 0
            try:
                f = _Font.load(page, info, owner_xref=ref if ref else None)
            except Exception:  # noqa: BLE001
                continue
            if f.family == anchor.font:
                embedded_fonts.append(f)
        primary_font = embedded_fonts[0] if embedded_fonts else None

        spans = page.get_texttrace()
        observed = [
            (c[0], c[1])
            for s in spans
            if s["font"] == anchor.font
            for c in s["chars"]
        ]

        # Precompute embedded codes for observed chars and build ink samples for fallback fitting.
        samples_ink: dict[str, fonts.Ink] = {}
        fclass = fields.font_class(family)
        if primary_font is not None:
            sample_chars = "".join(
                dict.fromkeys(
                    chr(ch["u"])
                    for w in ref_words
                    for ch in w.chars
                    if ch["font"] == anchor.font and not chr(ch["u"]).isspace()
                )
            )[:12]
            if sample_chars:
                scodes = primary_font.codes(sample_chars, observed)
                samples_ink = _source_ink(primary_font, scodes)
                if samples_ink:
                    fclass = _class_from_ink(primary_font, samples_ink)

        # Measure per-char tracking on the target word if consistent.
        track_vals: list[float] = []
        if primary_font is not None:
            tchars = [ch for w in target_words for ch in w.chars if ch["font"] == anchor.font]
            if len(tchars) >= 2:
                tcodes = primary_font.codes("".join(dict.fromkeys(chr(c["u"]) for c in tchars)), observed)
                for a, b in zip(tchars, tchars[1:]):
                    ca, cb = chr(a["u"]), chr(b["u"])
                    if ca in tcodes and cb in tcodes:
                        adv = primary_font.width(tcodes[ca]) * eff_size / 1000.0
                        tr = (b["origin_read"][0] - a["origin_read"][0]) - adv
                        if abs(tr) <= 0.35 * em:
                            track_vals.append(tr)
        med_tr = float(median(track_vals)) if track_vals else 0.0
        tracking = med_tr if med_tr > 0.05 else 0.0

        def _batch_measure(batch: str) -> dict[str, float]:
            unique = "".join(dict.fromkeys(ch for ch in batch if not ch.isspace()))
            if not unique:
                return {}
            out: dict[str, float] = {}
            found = primary_font.codes(unique, observed) if primary_font is not None else {}
            missing: list[str] = []
            for ch in unique:
                if primary_font is not None and ch in found:
                    code = found[ch]
                    w_pdf = primary_font.width(code) * eff_size / 1000.0
                    w_ext = primary_font.advance_em(code) * eff_size
                    out[ch] = max(w_pdf, w_ext) if w_pdf > 0 else (w_ext or 0.5 * eff_size)
                else:
                    missing.append(ch)
            if missing:
                declared = primary_font.declared_weight if primary_font else (None, None)
                adv_map = _fallback_measure_em(family, fclass, samples_ink, missing, declared)
                for ch, adv_em in adv_map.items():
                    out[ch] = adv_em * eff_size
            return out

        return cls(
            font_name=family,
            font_class=fclass,
            size=em,
            hscale=hscale,
            space_width=space_w,
            tracking=tracking,
            line_height=em * 1.4,
            _batch_width_fn=_batch_measure,
        )


@dataclass
class Plan:
    """Complete native-text reflow plan produced by ``plan_line_reflow``."""

    status: str  # "ok" | "condensed" | "no_room"
    page_number: int
    target_line_index: int
    start: int
    end: int
    new_text: str
    left_margin: float
    right_margin: float
    right_bound_kind: str  # "table_rule" | "column" | "block" | "page"
    scale_x: float
    wrapped_lines: int
    pulled_left: bool
    overflow_pt: float
    max_chars: int
    suggestion: str
    placements: list[PlacedWord]
    removed_words: list[Word]
    affected_lines: list[int]
    paragraph_lines: list[list[Word]]
    reading_dir: tuple[float, float]
    to_reading: pymupdf.Matrix
    from_reading: pymupdf.Matrix
    affected_rect: tuple[float, float, float, float]
    space_width: float = 0.0
    scale_floor: float = MIN_HORIZONTAL_SCALE
    tracking: float = 0.
    block_shift: float = 0.
    authored_rows: bool = False

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "condensed")


# ------------------------------------------------------------------ native extraction & layout geometry
def _native_spans(page: pymupdf.Page) -> list[dict]:
    """Recover the vertical em independently of horizontal tracking on older MuPDF."""
    from .session import _MUPDF_LEGACY_TZ_BBOX, _fix_tz_texttrace_spans

    spans = page.get_texttrace()
    if _MUPDF_LEGACY_TZ_BBOX:
        flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        spans = _fix_tz_texttrace_spans(spans, page.get_text("rawdict", flags=flags), native=True)
    return spans


def _visible_spans_and_chars(
    page: pymupdf.Page,
) -> tuple[list[dict], list[tuple[tuple, dict]]]:
    """Return ``(all_spans, visible_chars)`` filtering hidden/transparent/covered text."""
    spans = _native_spans(page)
    type3 = {name for f in page.get_fonts(full=True) if f[2] == "Type3" for name in (f[3], f[4]) if name}
    bboxlog = page.get_bboxlog()
    covers = [(i, pymupdf.Rect(r)) for i, (t, r) in enumerate(bboxlog) if t in inspector.COVERING_IMAGE_EVENTS]

    visible: list[tuple[tuple, dict]] = []
    seen: set[tuple[str, tuple]] = set()
    for span in spans:
        if span["opacity"] <= 0:
            continue
        if span["type"] == 3:
            i = span["seqno"] - 1
            if (
                span["font"] not in type3
                or i < 0
                or i >= len(bboxlog)
                or bboxlog[i][0] not in ("fill-path", "stroke-path", "fill-image", "fill-image-mask")
                or not pymupdf.Rect(bboxlog[i][1]).intersects(span["bbox"])
            ):
                continue
        sbbox = pymupdf.Rect(span["bbox"])
        if any(i > span["seqno"] and r.contains(sbbox) for i, r in covers):
            continue
        for char in span["chars"]:
            if char[0] <= 0:
                continue
            key = (span["font"], char)
            if key in seen:
                continue
            seen.add(key)
            visible.append((char, span))
    return spans, visible


def _extract_vector_rules(
    page: pymupdf.Page,
    to_reading: pymupdf.Matrix,
    reading_size: tuple[float, float],
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Extract vertical ``(x, y0, y1)`` and horizontal ``(y, x0, x1)`` rules in reading space."""
    v_rules: list[tuple[float, float, float]] = []
    h_rules: list[tuple[float, float, float]] = []
    rw, rh = reading_size

    def add_seg(p1: pymupdf.Point, p2: pymupdf.Point) -> None:
        a = p1 * to_reading
        b = p2 * to_reading
        if abs(a.x - b.x) <= 1.0 and abs(a.y - b.y) >= 4.0:
            v_rules.append(((a.x + b.x) * 0.5, min(a.y, b.y), max(a.y, b.y)))
        elif abs(a.y - b.y) <= 1.0 and abs(a.x - b.x) >= 4.0:
            h_rules.append(((a.y + b.y) * 0.5, min(a.x, b.x), max(a.x, b.x)))

    for path in page.get_drawings():
        has_stroke = path.get("color") is not None and (path.get("width") or 0.0) > 0.0
        fill = path.get("fill")
        is_white_fill = (
            fill is not None
            and isinstance(fill, (tuple, list))
            and all(float(c) >= 0.96 for c in fill)
        )
        for item in path.get("items", ()):
            kind = item[0]
            if kind == "l":
                if has_stroke:
                    add_seg(item[1], item[2])
            elif kind == "re":
                r = pymupdf.Rect(item[1]) * to_reading
                if r.width <= 3.0 and r.height >= 4.0:
                    if has_stroke or (fill is not None and not is_white_fill):
                        v_rules.append(((r.x0 + r.x1) * 0.5, r.y0, r.y1))
                elif r.height <= 3.0 and r.width >= 4.0:
                    if has_stroke or (fill is not None and not is_white_fill):
                        h_rules.append(((r.y0 + r.y1) * 0.5, r.x0, r.x1))
                elif has_stroke and not (r.width >= 0.95 * rw and r.height >= 0.95 * rh):
                    v_rules.append((r.x0, r.y0, r.y1))
                    v_rules.append((r.x1, r.y0, r.y1))
                    h_rules.append((r.y0, r.x0, r.x1))
                    h_rules.append((r.y1, r.x0, r.x1))
            elif kind == "qu" and has_stroke:
                q = item[1]
                for p1, p2 in ((q.ul, q.ur), (q.ur, q.lr), (q.lr, q.ll), (q.ll, q.ul)):
                    add_seg(p1, p2)
    return v_rules, h_rules


def _build_lines_from_chars(
    visible_chars: list[tuple[tuple, dict]],
    reading_dir: tuple[float, float],
    to_reading: pymupdf.Matrix,
    from_reading: pymupdf.Matrix,
    v_rules: list[tuple[float, float, float]],
) -> list[list[Word]]:
    """Group visible trace characters aligned with ``reading_dir`` into lines and words."""
    # Filter characters along reading_dir.
    char_recs: list[dict[str, Any]] = []
    spaces: list[tuple[float, float]] = []  # (x, baseline) of printed spaces, reading space
    for char, span in visible_chars:
        if span.get("wmode"):
            continue
        if _reading_direction(span["dir"]) != reading_dir:
            continue
        ch_str = chr(char[0])
        if ch_str.isspace():
            o = pymupdf.Point(char[2]) * to_reading
            spaces.append((float(o.x), float(o.y)))
            continue
        r_unrot = pymupdf.Rect(char[3])
        r_read = _glyph_box(char, to_reading)
        if r_read.is_empty or r_read.width <= 0 or r_read.height <= 0:
            continue
        o_unrot = pymupdf.Point(char[2])
        o_read = o_unrot * to_reading
        em = float(r_read.height)
        hscale = float(span["size"]) / em if em > 1e-6 else 1.0
        col = span["color"]
        color_t = (float(col),) if isinstance(col, (int, float)) else tuple(float(v) for v in col)
        char_recs.append(
            {
                "u": char[0],
                "ch": ch_str,
                "gid": char[1],
                "origin_unrot": (float(o_unrot.x), float(o_unrot.y)),
                "origin_read": (float(o_read.x), float(o_read.y)),
                "bbox_unrot": (float(r_unrot.x0), float(r_unrot.y0), float(r_unrot.x1), float(r_unrot.y1)),
                "bbox_read": (float(r_read.x0), float(r_read.y0), float(r_read.x1), float(r_read.y1)),
                "font": span["font"],
                "em": em,
                "hscale": hscale,
                "span_size": float(span["size"]),
                "color": color_t,
                "opacity": float(span["opacity"]),
                "type": int(span["type"]),
                "seqno": int(span["seqno"]),
            }
        )

    if not char_recs:
        return []

    # Group characters into baseline rows by origin_read.y.
    char_recs.sort(key=lambda r: (r["origin_read"][1], r["bbox_read"][0]))
    rows: list[list[dict[str, Any]]] = []
    for rec in char_recs:
        placed = False
        oy = rec["origin_read"][1]
        em = rec["em"]
        for row in reversed(rows):
            ref_y = row[0]["origin_read"][1]
            ref_em = max(r["em"] for r in row)
            tol = 0.28 * max(em, ref_em)
            if abs(oy - ref_y) <= tol:
                row.append(rec)
                placed = True
                break
            if oy - ref_y > 1.5 * max(em, ref_em):
                break
        if not placed:
            rows.append([rec])

    def has_v_rule_between(x_left: float, x_right: float, y_base: float) -> bool:
        for rx, ry0, ry1 in v_rules:
            if x_left - 0.5 <= rx <= x_right + 0.5 and ry0 - 1.0 <= y_base <= ry1 + 1.0:
                return True
        return False

    # Within each baseline row, split into words and into separate column/cell segments.
    lines: list[list[Word]] = []
    for line_no, row in enumerate(rows):
        row.sort(key=lambda r: (r["bbox_read"][0], r["origin_read"][0]))
        med_em = float(median(r["em"] for r in row))
        med_base = float(median(r["origin_read"][1] for r in row))

        # Split row into segments at vertical rules or wide column gutters (> 3.0 * em).
        segments: list[list[dict[str, Any]]] = [[row[0]]]
        for prev, cur in zip(row, row[1:]):
            gap = cur["bbox_read"][0] - prev["bbox_read"][2]
            if (
                has_v_rule_between(prev["bbox_read"][2], cur["bbox_read"][0], med_base)
                or gap > max(3.2 * med_em, 32.0)
            ):
                segments.append([cur])
            else:
                segments[-1].append(cur)

        for seg in segments:
            # Split segment into words on horizontal gap > ~0.18 * em.
            word_groups: list[list[dict[str, Any]]] = [[seg[0]]]
            for prev, cur in zip(seg, seg[1:]):
                gap = cur["bbox_read"][0] - prev["bbox_read"][2]
                pair_em = max(prev["em"], cur["em"])
                # Space threshold: 0.16 * em cleanly separates words while preserving tight tracking.
                if gap > 0.16 * pair_em or bool(prev["font"]) != bool(cur["font"]):
                    word_groups.append([cur])
                else:
                    word_groups[-1].append(cur)

            words: list[Word] = []
            for w_idx, grp in enumerate(word_groups):
                text = "".join(r["ch"] for r in grp)
                rx0 = min(r["bbox_read"][0] for r in grp)
                ry0 = min(r["bbox_read"][1] for r in grp)
                rx1 = max(r["bbox_read"][2] for r in grp)
                ry1 = max(r["bbox_read"][3] for r in grp)
                r_unrot = pymupdf.Rect(rx0, ry0, rx1, ry1) * from_reading
                main = max(grp, key=lambda r: r["em"])
                base_y = float(median(r["origin_read"][1] for r in grp))
                words.append(
                    Word(
                        text=text,
                        rect=(rx0, ry0, rx1, ry1),
                        unrot_rect=(float(r_unrot.x0), float(r_unrot.y0), float(r_unrot.x1), float(r_unrot.y1)),
                        baseline=base_y,
                        font=main["font"],
                        size=float(median(r["em"] for r in grp)),
                        hscale=float(median(r["hscale"] for r in grp)),
                        color=main["color"],
                        word_no=w_idx,
                        line_no=line_no,
                        block_no=0,
                        chars=tuple(grp),
                    )
                )
            if words:
                lines.append(words)

    lines.sort(key=lambda ln: (median(w.baseline for w in ln), ln[0].x0))
    # A printed space after a line's last word means the line wraps at a space.
    out = []
    for ln in lines:
        last = ln[-1]
        if any(x >= last.rect[2] - .5 and abs(y - last.baseline) <= .28 * last.size for x, y in spaces):
            ln = ln[:-1] + [replace(last, space_after=True)]
        out.append(ln)
    return out


def extract_page_lines(
    page: pymupdf.Page,
    *,
    reading_dir: tuple[float, float] | None = None,
) -> tuple[list[list[Word]], tuple[float, float], pymupdf.Matrix, pymupdf.Matrix, tuple[float, float]]:
    """Extract all visible lines on ``page`` in reading-frame coordinates."""
    _, visible = _visible_spans_and_chars(page)
    if not visible:
        return [], (1.0, 0.0), page.rotation_matrix, page.derotation_matrix, (
            float(page.rect.width),
            float(page.rect.height),
        )
    if reading_dir is None:
        dirs = Counter(_reading_direction(s["dir"]) for _, s in visible if not s.get("wmode"))
        reading_dir = dirs.most_common(1)[0][0] if dirs else (1.0, 0.0)
    rdir, to_read, from_read, rsize = _reading_frame(page, reading_dir)
    v_rules, _ = _extract_vector_rules(page, to_read, rsize)
    lines = _build_lines_from_chars(visible, rdir, to_read, from_read, v_rules)
    if lines:
        # A line that runs to the column edge without a printed space may break inside a
        # word; one that stops short of it broke at a space. The edge mirrors the left
        # margin, so a narrower column (two-column pages) keeps its spaces.
        edge = max(rsize[0] - min(ln[0].rect[0] for ln in lines), max(ln[-1].rect[2] for ln in lines))
        lines = [ln[:-1] + [replace(ln[-1], space_after=False)]
                 if ln[-1].space_after is None and ln[-1].rect[2] >= edge - 1.5 * ln[-1].size else ln
                 for ln in lines]
    return lines, rdir, to_read, from_read, rsize


def extract_line_words(page: pymupdf.Page, rect) -> tuple[list[Word], int, int]:
    """Locate the line intersecting ``rect`` (unrotated page space) and selected ``(start, end)``."""
    sel = pymupdf.Rect(rect)
    if sel.is_empty or sel.is_infinite or not all(map(math.isfinite, sel)):
        raise ValueError("a finite nonempty selection is required")
    _, visible = _visible_spans_and_chars(page)
    if not visible:
        raise ValueError("no visible native characters on the page")

    # Infer reading direction from visible chars whose centers fall in sel.
    hit_dirs = Counter(
        _reading_direction(span["dir"])
        for char, span in visible
        if not span.get("wmode")
        and not chr(char[0]).isspace()
        and (pymupdf.Rect(char[3]).tl + pymupdf.Rect(char[3]).br) * 0.5 in sel
    )
    if not hit_dirs:
        # Fallback to intersection overlap if rect clips a word edge.
        hit_dirs = Counter(
            _reading_direction(span["dir"])
            for char, span in visible
            if not span.get("wmode")
            and not chr(char[0]).isspace()
            and pymupdf.Rect(char[3]).intersects(sel)
        )
    if not hit_dirs:
        raise ValueError("no visible native characters in the rectangle")

    reading_dir = hit_dirs.most_common(1)[0][0]
    rdir, to_read, from_read, rsize = _reading_frame(page, reading_dir)
    v_rules, _ = _extract_vector_rules(page, to_read, rsize)
    lines = _build_lines_from_chars(visible, rdir, to_read, from_read, v_rules)
    sel_read = sel * to_read

    best_line: list[Word] | None = None
    best_indices: list[int] = []
    best_area = 0.0
    for ln in lines:
        hits: list[int] = []
        area = 0.0
        for i, w in enumerate(ln):
            wr = pymupdf.Rect(w.rect)
            inter = wr & sel_read
            if inter.is_empty:
                continue
            c = (wr.tl + wr.br) * 0.5
            if (c in sel_read or inter.get_area() >= 0.35 * wr.get_area() or
                    any((pymupdf.Rect(ch["bbox_read"]).tl + pymupdf.Rect(ch["bbox_read"]).br) * .5 in sel_read
                        for ch in w.chars)):
                hits.append(i)
                area += inter.get_area()
        if hits and area > best_area:
            best_area = area
            best_line = ln
            best_indices = hits
    if best_line is None or not best_indices:
        raise ValueError("no visible native words in the rectangle")
    return best_line, min(best_indices), max(best_indices) + 1


def _normalize_line_words(
    page: pymupdf.Page,
    raw_words: Sequence[Any],
) -> tuple[list[Word], list[list[Word]], tuple[float, float], pymupdf.Matrix, pymupdf.Matrix, tuple[float, float]]:
    """Normalize ``line_words`` (``Word``, PyMuPDF 8-tuples, or dicts) and match against page lines."""
    if not raw_words:
        raise ValueError("line_words must not be empty")

    # Determine reading direction from the target words if already Word objects or by matching on page.
    _, visible = _visible_spans_and_chars(page)

    if isinstance(raw_words[0], Word) and raw_words[0].chars:
        # Infer direction from attached trace or page.
        target_unrot = pymupdf.Rect(raw_words[0].unrot_rect)
        for w in raw_words[1:]:
            target_unrot |= pymupdf.Rect(w.unrot_rect)
    else:
        rects = []
        for item in raw_words:
            if isinstance(item, Word):
                rects.append(pymupdf.Rect(item.unrot_rect))
            elif isinstance(item, dict):
                rects.append(pymupdf.Rect(item.get("unrot_rect") or item.get("rect") or item["bbox"]))
            else:
                rects.append(pymupdf.Rect(item[:4]))
        target_unrot = pymupdf.Rect(rects[0])
        for r in rects[1:]:
            target_unrot |= r

    hit_dirs = Counter(
        _reading_direction(span["dir"])
        for char, span in visible
        if not span.get("wmode")
        and not chr(char[0]).isspace()
        and pymupdf.Rect(char[3]).intersects(target_unrot)
    )
    reading_dir = hit_dirs.most_common(1)[0][0] if hit_dirs else (1.0, 0.0)
    rdir, to_read, from_read, rsize = _reading_frame(page, reading_dir)
    v_rules, _ = _extract_vector_rules(page, to_read, rsize)
    all_lines = _build_lines_from_chars(visible, rdir, to_read, from_read, v_rules)

    # Match each supplied word to the extracted page Word (preserving exact trace chars and style).
    all_words = [w for ln in all_lines for w in ln]
    resolved: list[Word] = []
    for idx, item in enumerate(raw_words):
        if isinstance(item, Word) and item.chars:
            resolved.append(item)
            continue
        if isinstance(item, Word):
            r_u = pymupdf.Rect(item.unrot_rect)
            txt = item.text
        elif isinstance(item, dict):
            r_u = pymupdf.Rect(item.get("unrot_rect") or item.get("rect") or item["bbox"])
            txt = str(item.get("text", ""))
        else:
            r_u = pymupdf.Rect(item[:4])
            txt = str(item[4])
        r_rd = r_u * to_read
        # Pick best overlapping page Word.
        best_w: Word | None = None
        best_score = 0.0
        for pw in all_words:
            inter = pymupdf.Rect(pw.rect) & r_rd
            if inter.is_empty:
                continue
            score = inter.get_area() / max(min(pymupdf.Rect(pw.rect).get_area(), r_rd.get_area()), 1e-6)
            if pw.text == txt:
                score += 1.0
            if score > best_score:
                best_score = score
                best_w = pw
        if best_w is not None and best_score >= 0.5:
            resolved.append(best_w)
        else:
            em = max(r_rd.height, 8.0)
            resolved.append(
                Word(
                    text=txt,
                    rect=(r_rd.x0, r_rd.y0, r_rd.x1, r_rd.y1),
                    unrot_rect=(r_u.x0, r_u.y0, r_u.x1, r_u.y1),
                    baseline=r_rd.y1 - 0.18 * em,
                    font="",
                    size=em,
                    word_no=idx,
                )
            )
    resolved.sort(key=lambda w: w.x0)
    return resolved, all_lines, rdir, to_read, from_read, rsize


def _normalize_font_metrics(
    page: pymupdf.Page,
    font_metrics: Any,
    target_words: Sequence[Word],
    line_words: Sequence[Word],
) -> FontMetrics:
    if isinstance(font_metrics, FontMetrics):
        return font_metrics
    if font_metrics is None:
        return FontMetrics.from_page(page, target_words, line_words=line_words)
    anchor = target_words[0] if target_words else line_words[0]
    em = anchor.size or max(anchor.height, 8.0)
    hscale = anchor.hscale or 1.0
    gaps = [b.x0 - a.x1 for a, b in zip(line_words, line_words[1:]) if 0.05 * em <= b.x0 - a.x1 <= 2.0 * em]
    space_w = float(median(gaps)) if gaps else max(2.0, 0.28 * em * hscale)
    if isinstance(font_metrics, pymupdf.Font):
        eff = em * hscale
        return FontMetrics(
            font_name=font_metrics.name,
            font_class=fields.font_class(font_metrics.name),
            size=em,
            hscale=hscale,
            space_width=space_w,
            line_height=em * 1.4,
            _text_width_fn=lambda s: float(font_metrics.text_length(s, fontsize=eff)),
            _char_width_fn=lambda c: float(font_metrics.text_length(c, fontsize=eff)),
        )
    if callable(font_metrics):
        return FontMetrics(
            font_name=anchor.font,
            font_class=fields.font_class(anchor.font),
            size=em,
            hscale=hscale,
            space_width=space_w,
            line_height=em * 1.4,
            _text_width_fn=lambda s: float(font_metrics(s)),
            _char_width_fn=lambda c: float(font_metrics(c)),
        )
    if isinstance(font_metrics, dict):
        sz = float(font_metrics.get("size", em))
        sw = float(font_metrics.get("space_width", space_w))
        fn = font_metrics.get("measure")
        widths = font_metrics.get("widths")
        if callable(fn):
            cw_fn: Callable[[str], float] | None = lambda c: float(fn(c))
            tw_fn: Callable[[str], float] | None = lambda s: float(fn(s))
        elif isinstance(widths, dict):
            default_w = float(font_metrics.get("default_width", sz * 0.6))
            cw_fn = lambda c: float(widths.get(c, default_w))
            tw_fn = None
        else:
            cw_fn = None
            tw_fn = None
        return FontMetrics(
            font_name=str(font_metrics.get("font_name", anchor.font)),
            font_class=str(font_metrics.get("font_class", fields.font_class(anchor.font))),
            size=sz,
            hscale=float(font_metrics.get("hscale", hscale)),
            space_width=sw,
            tracking=float(font_metrics.get("tracking", 0.0)),
            line_height=float(font_metrics.get("line_height", sz * 1.4)),
            _char_width_fn=cw_fn,
            _text_width_fn=tw_fn,
        )
    raise TypeError(f"unsupported font_metrics type: {type(font_metrics).__name__}")


def _cell_bounds_for_line(
    line: list[Word],
    v_rules: list[tuple[float, float, float]],
    h_rules: list[tuple[float, float, float]],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Find nearest enclosing ``(left_rule, right_rule, top_rule, bottom_rule)`` for ``line``."""
    lx0 = line[0].x0
    lx1 = line[-1].x1
    ly0 = min(w.y0 for w in line)
    ly1 = max(w.y1 for w in line)
    lbase = float(median(w.baseline for w in line))
    ymid = (ly0 + ly1) * 0.5

    left_rule: float | None = None
    right_rule: float | None = None
    for rx, ry0, ry1 in v_rules:
        if not (ry0 - 1.5 <= lbase <= ry1 + 1.5 or ry0 - 1.5 <= ymid <= ry1 + 1.5):
            continue
        if rx <= lx0 + 0.5:
            left_rule = rx if left_rule is None else max(left_rule, rx)
        elif rx >= lx1 - 0.5:
            right_rule = rx if right_rule is None else min(right_rule, rx)

    # Horizontal rules must overlap the line's horizontal extent (or enclosing cell).
    span_x0 = left_rule if left_rule is not None else lx0
    span_x1 = right_rule if right_rule is not None else lx1
    top_rule: float | None = None
    bottom_rule: float | None = None
    for ry, rx0, rx1 in h_rules:
        overlap = min(rx1, span_x1) - max(rx0, span_x0)
        if overlap < max(4.0, 0.25 * (lx1 - lx0)):
            continue
        if ry <= ly0 + 1.5:
            top_rule = ry if top_rule is None else max(top_rule, ry)
        elif ry >= ly1 - 1.5:
            bottom_rule = ry if bottom_rule is None else min(bottom_rule, ry)
    return left_rule, right_rule, top_rule, bottom_rule


def _detect_paragraph_and_margins(
    all_lines: list[list[Word]],
    target_line: list[Word],
    v_rules: list[tuple[float, float, float]],
    h_rules: list[tuple[float, float, float]],
    reading_size: tuple[float, float],
) -> tuple[list[list[Word]], int, float, float, str, float, float]:
    """Detect the paragraph containing ``target_line`` and its left/right margins."""
    rw, _ = reading_size
    em = float(median(w.size for w in target_line))
    t_base = float(median(w.baseline for w in target_line))
    t_x0 = target_line[0].x0
    t_x1 = target_line[-1].x1
    t_y0 = min(w.y0 for w in target_line)
    t_y1 = max(w.y1 for w in target_line)

    left_rule, right_rule, top_rule, bottom_rule = _cell_bounds_for_line(target_line, v_rules, h_rules)

    # Match target_line to an entry in all_lines (or insert it if caller supplied synthetic words).
    def line_same(a: list[Word], b: list[Word]) -> bool:
        ab = float(median(w.baseline for w in a))
        bb = float(median(w.baseline for w in b))
        if abs(ab - bb) > 0.35 * em:
            return False
        return min(a[-1].x1, b[-1].x1) - max(a[0].x0, b[0].x0) > 0.5 * min(a[-1].x1 - a[0].x0, b[-1].x1 - b[0].x0)

    def has_h_rule_between(y_a: float, y_b: float, x_a: float, x_b: float) -> bool:
        lo, hi = min(y_a, y_b), max(y_a, y_b)
        for ry, rx0, rx1 in h_rules:
            if lo < ry < hi and min(rx1, x_b) - max(rx0, x_a) > max(4.0, 0.25 * (x_b - x_a)):
                return True
        return False

    def has_v_rule_between(x_a: float, x_b: float, y_a: float, y_b: float) -> bool:
        lo, hi = min(x_a, x_b), max(x_a, x_b)
        for rx, ry0, ry1 in v_rules:
            if lo < rx < hi and min(ry1, y_b) - max(ry0, y_a) > 0.0:
                return True
        return False

    # Filter candidate lines in the same cell / column (same left edge & similar font size).
    left_tol = max(3.5, 0.35 * em)
    col_lines: list[list[Word]] = []
    target_in_col = -1
    for ln in all_lines:
        if line_same(ln, target_line):
            target_in_col = len(col_lines)
            col_lines.append(target_line)
            continue
        ln_base = float(median(w.baseline for w in ln))
        ln_em = float(median(w.size for w in ln))
        if top_rule is not None and ln_base < top_rule:
            continue
        if bottom_rule is not None and ln_base > bottom_rule:
            continue
        if left_rule is not None and ln[0].x0 < left_rule - 1.0:
            continue
        if right_rule is not None and ln[-1].x1 > right_rule + 1.0:
            continue
        if abs(ln[0].x0 - t_x0) > left_tol:
            continue
        if not (0.80 * em <= ln_em <= 1.25 * em):
            continue
        col_lines.append(ln)

    if target_in_col < 0:
        col_lines.append(target_line)
        col_lines.sort(key=lambda ln: float(median(w.baseline for w in ln)))
        target_in_col = col_lines.index(target_line)
    else:
        col_lines.sort(key=lambda ln: float(median(w.baseline for w in ln)))
        target_in_col = next(i for i, ln in enumerate(col_lines) if ln is target_line)

    # Compute typical inter-word space across target line / column.
    all_gaps = [
        b.x0 - a.x1
        for ln in col_lines
        for a, b in zip(ln, ln[1:])
        if 0.08 * em <= b.x0 - a.x1 <= 1.8 * em
    ]
    space_width = float(median(all_gaps)) if all_gaps else max(2.0, 0.28 * em)

    # Walk up and down from target_in_col to form the contiguous paragraph (same leading, no rule).
    min_lead = 0.85 * em
    max_lead = 2.35 * em
    leadings: list[float] = []

    def can_link(upper: list[Word], lower: list[Word], ref_lead: float | None, ref_right: float) -> bool:
        ub = float(median(w.baseline for w in upper))
        lb = float(median(w.baseline for w in lower))
        dy = lb - ub
        if not (min_lead <= dy <= max_lead):
            return False
        if ref_lead is not None and abs(dy - ref_lead) > max(2.5, 0.22 * ref_lead):
            return False
        ux0, ux1 = min(upper[0].x0, lower[0].x0), max(upper[-1].x1, lower[-1].x1)
        if has_h_rule_between(ub, lb, ux0, ux1):
            return False
        # Hard paragraph break check: if upper line ended far short of ref_right and lower's
        # first word would easily have fit on upper, upper ended a previous paragraph.
        first_w = lower[0].width
        col_w = max(ref_right - t_x0, 1.0)
        if (
            ref_right > t_x0 + 4.0 * em
            and (upper[-1].x1 - t_x0) < 0.72 * col_w
            and upper[-1].x1 + space_width + first_w + 1.5 * em < ref_right
        ):
            return False
        return True

    # Preliminary right reference from immediate neighbours in col_lines.
    prelim_right = max(ln[-1].x1 for ln in col_lines)

    # Seed leading from immediate adjacent line (preferring line below, then line above).
    if target_in_col + 1 < len(col_lines):
        dy_down = float(median(w.baseline for w in col_lines[target_in_col + 1])) - t_base
        if min_lead <= dy_down <= max_lead:
            leadings.append(dy_down)
    if target_in_col - 1 >= 0:
        dy_up = t_base - float(median(w.baseline for w in col_lines[target_in_col - 1]))
        if min_lead <= dy_up <= max_lead and (not leadings or abs(dy_up - leadings[0]) <= max(2.5, 0.22 * leadings[0])):
            leadings.append(dy_up)
    seed_lead = float(median(leadings)) if leadings else None

    lo_idx = target_in_col
    while lo_idx > 0:
        upper, lower = col_lines[lo_idx - 1], col_lines[lo_idx]
        if can_link(upper, lower, seed_lead, prelim_right):
            dy = float(median(w.baseline for w in lower)) - float(median(w.baseline for w in upper))
            leadings.append(dy)
            seed_lead = float(median(leadings))
            lo_idx -= 1
        else:
            break

    hi_idx = target_in_col
    while hi_idx + 1 < len(col_lines):
        upper, lower = col_lines[hi_idx], col_lines[hi_idx + 1]
        if can_link(upper, lower, seed_lead, prelim_right):
            dy = float(median(w.baseline for w in lower)) - float(median(w.baseline for w in upper))
            leadings.append(dy)
            seed_lead = float(median(leadings))
            hi_idx += 1
        else:
            break

    para_lines = col_lines[lo_idx:hi_idx + 1]
    target_idx = target_in_col - lo_idx
    leading = float(median(leadings)) if leadings else em * 1.4

    # Detect right-side obstacles: table rules, other columns in the paragraph's y-band, page edge.
    para_y0 = min(w.y0 for ln in para_lines for w in ln)
    para_y1 = max(w.y1 for ln in para_lines for w in ln)
    para_max_x1 = max(ln[-1].x1 for ln in para_lines)
    para_set = {id(ln) for ln in para_lines}

    # Check vertical rules spanning ANY line of the paragraph (tightest right border).
    eff_right_rule = right_rule
    for ln in para_lines:
        _, rr, _, _ = _cell_bounds_for_line(ln, v_rules, h_rules)
        if rr is not None:
            eff_right_rule = rr if eff_right_rule is None else min(eff_right_rule, rr)

    # Check another text column to the right overlapping the paragraph's vertical band.
    col_gutter = max(6.0, 0.8 * em)
    other_col_x0: float | None = None
    for ln in all_lines:
        if id(ln) in para_set or line_same(ln, target_line):
            continue
        ly0 = min(w.y0 for w in ln)
        ly1 = max(w.y1 for w in ln)
        if ly1 < para_y0 - 0.5 * em or ly0 > para_y1 + 0.5 * em:
            continue
        if ln[0].x0 >= para_max_x1 - 0.5:
            other_col_x0 = ln[0].x0 if other_col_x0 is None else min(other_col_x0, ln[0].x0)

    # Compute hard right ceiling (never cross table rule, other column, or page edge).
    cell_pad = max(1.5, min(3.5, 0.20 * em))
    if left_rule is not None and 1.0 <= (t_x0 - left_rule) <= 12.0:
        cell_pad = min(cell_pad, max(1.0, (t_x0 - left_rule) * 0.5))

    hard_right = rw - 2.0
    bound_kind = "page"
    if eff_right_rule is not None:
        rule_limit = min(eff_right_rule - 1.0, max(para_max_x1, eff_right_rule - cell_pad))
        if rule_limit < hard_right:
            hard_right = rule_limit
            bound_kind = "table_rule"
    if other_col_x0 is not None:
        col_limit = other_col_x0 - col_gutter
        if col_limit < hard_right:
            hard_right = col_limit
            bound_kind = "column"

    # Determine final right margin from table cell border / multi-line block / column / page.
    if bound_kind == "table_rule":
        # Inside a ruled table cell, use the cell's full interior width up to the right border.
        right_margin = hard_right
    elif len(para_lines) >= 2:
        # Multi-line paragraph outside a table cell: right edge comes from the block's wrapped lines
        # (including any aligned sibling lines in the same column without crossing a rule/column).
        block_right = para_max_x1
        for ln in col_lines:
            if not has_v_rule_between(t_x0, ln[-1].x1, min(para_y0, ln[0].y0), max(para_y1, ln[-1].y1)):
                if ln[-1].x1 <= hard_right and abs(ln[-1].x1 - para_max_x1) <= max(4.0 * em, 0.25 * (para_max_x1 - t_x0)):
                    block_right = max(block_right, ln[-1].x1)
        if block_right <= hard_right:
            right_margin = block_right
            bound_kind = "block" if bound_kind == "page" else bound_kind
        else:
            right_margin = hard_right
    else:
        # Single-line block outside a table cell: check aligned same-column lines first, then symmetric page margin.
        aligned_right = max(
            (ln[-1].x1 for ln in col_lines if ln[-1].x1 <= hard_right),
            default=t_x1,
        )
        if aligned_right > t_x1 + em:
            right_margin = aligned_right
            if bound_kind == "page":
                bound_kind = "block"
        elif bound_kind == "column":
            right_margin = hard_right
        else:
            page_content_right = max(
                (ln[-1].x1 for ln in all_lines if ln[-1].x1 <= hard_right),
                default=t_x1,
            )
            sym_margin = (rw - t_x0) if (12.0 <= t_x0 <= rw * 0.35) else (rw - 36.0)
            right_margin = min(hard_right, max(t_x1, page_content_right, sym_margin))

    right_margin = max(right_margin, t_x1)
    left_margin = t_x0
    return para_lines, target_idx, left_margin, right_margin, bound_kind, leading, space_width


# ------------------------------------------------------------------ native reflow planner
@dataclass(frozen=True)
class _FlowToken:
    text: str
    width: float
    is_replacement: bool
    source_word: Word | None
    gap_before: float | None  # preserved original gap before this token when staying on same line
    font: str
    size: float
    color: tuple[float, ...]


def _split_oversized_token(
    tok: _FlowToken,
    max_width: float,
    metrics: FontMetrics,
    scale_x: float,
) -> list[_FlowToken]:
    """Split a single token that exceeds the entire column width at character boundaries."""
    if tok.width * scale_x <= max_width + 1e-4 or len(tok.text) <= 1:
        return [tok]
    chunks: list[_FlowToken] = []
    cur = ""
    cur_w = 0.0
    for ch in tok.text:
        cw = metrics.char_width(ch, scale_x=1.0)
        if cur and (cur_w + cw) * scale_x > max_width + 1e-4:
            chunks.append(
                _FlowToken(
                    text=cur,
                    width=cur_w,
                    is_replacement=tok.is_replacement,
                    source_word=tok.source_word,
                    gap_before=tok.gap_before if not chunks else None,
                    font=tok.font,
                    size=tok.size,
                    color=tok.color,
                )
            )
            cur = ch
            cur_w = cw
        else:
            cur += ch
            cur_w += cw
    if cur:
        chunks.append(
            _FlowToken(
                text=cur,
                width=cur_w,
                is_replacement=tok.is_replacement,
                source_word=tok.source_word,
                gap_before=tok.gap_before if not chunks else None,
                font=tok.font,
                size=tok.size,
                color=tok.color,
            )
        )
    return chunks


# Korean particles never stand alone after a space.
# "보다" is left out: at a line start it is as often the adverb ("보다 쉽게") as the particle.
_PARTICLES = frozenset("은 는 을 를 의 에 에서 에게 와 과 으로 로 까지 부터 처럼 께서 라고 이라고 라는 이라는".split())


def _line_glued(previous: Word, word: str) -> bool:
    """Whether ``word`` opens a line but continues the previous line's last word.

    Chromium breaks Korean between syllables and prints no space there, while it
    prints the space where a line wraps between words. Only on such a page, and
    only after a line that ends without a space, is a particle opening the next
    line a continuation ("네이버" / "는"). Elsewhere a line break is a space.
    """
    core = word.rstrip(".,;:!?)]}」』’”'\"…")
    text = previous.text
    return (previous.space_after is False and bool(text) and "가" <= text[-1] <= "힣"
            and core in _PARTICLES and _particle_fits(text[-1], core))


# Particles whose form follows the syllable before them: 은/을/과 after a final
# consonant, 는/를/와 after a vowel ("금과 은" is two words; "네이버는" is one).
_AFTER_CONSONANT = frozenset("은 을 과 으로 이라고 이라는".split())
_AFTER_VOWEL = frozenset("는 를 와 라고 라는".split())


def _particle_fits(syllable: str, particle: str) -> bool:
    final = (ord(syllable) - 0xAC00) % 28  # 0: no final consonant, 8: ㄹ
    if particle in _AFTER_CONSONANT:
        return final != 0 and not (particle == "으로" and final == 8)
    if particle in _AFTER_VOWEL:
        return final == 0
    if particle == "로":
        return final in (0, 8)
    return True


def _join_lines(lines: list[list[Word]]) -> str:
    text, last = "", None
    for words in lines:
        if not words:
            continue
        if text:
            text += "" if _line_glued(last, words[0].text) else " "
        text += " ".join(w.text for w in words)
        last = words[-1]
    return text


def _simulate_reflow(
    para_lines: list[list[Word]],
    target_idx: int,
    start: int,
    end: int,
    repl_tokens: list[_FlowToken],
    left_margin: float,
    right_margin: float,
    space_width: float,
    metrics: FontMetrics,
    from_reading: pymupdf.Matrix,
    scale_x: float,
    *,
    scale_suffix: bool = True,
) -> tuple[bool, list[PlacedWord], list[int], float]:
    """Simulate cascading line-by-line reflow at ``scale_x``.

    Returns ``(fits, placements, affected_line_indices, overflow_pt)``.
    """
    target_line = para_lines[target_idx]
    anchor_word = target_line[start] if start < len(target_line) else target_line[-1]
    start_x = target_line[start].x0 if start < len(target_line) else (target_line[-1].x1 + space_width)

    # Preserve gap between the replaced span and the first suffix word if present.
    suffix_tokens: list[_FlowToken] = []
    for i in range(end, len(target_line)):
        w = target_line[i]
        if i == end and end > 0:
            raw_gap = w.x0 - target_line[end - 1].x1
            gap_b = raw_gap if 0.05 * w.size <= raw_gap <= 2.2 * space_width else space_width
        elif i > end:
            raw_gap = w.x0 - target_line[i - 1].x1
            gap_b = raw_gap if 0.05 * w.size <= raw_gap <= 2.2 * space_width else space_width
        else:
            gap_b = None
        suffix_tokens.append(
            _FlowToken(
                text=w.text,
                width=w.width,
                is_replacement=False,
                source_word=w,
                gap_before=gap_b,
                font=w.font,
                size=w.size,
                color=w.color,
            )
        )

    def tok_scale(tok: _FlowToken) -> float:
        return scale_x if (tok.is_replacement or scale_suffix) else 1.0

    placements_out: list[PlacedWord] = []
    affected_lines: list[int] = [target_idx]
    col_width = max(right_margin - left_margin, 1.0)
    has_next_line = target_idx + 1 < len(para_lines)

    # Lay out line `target_idx` starting from `start_x`.
    queue: deque[_FlowToken] = deque(repl_tokens + suffix_tokens)
    carry: list[_FlowToken] = []
    cur_x = start_x
    placed_on_target = 0
    t_base = float(median(w.baseline for w in target_line))
    t_y0 = min(w.y0 for w in target_line)
    t_y1 = max(w.y1 for w in target_line)

    while queue:
        tok = queue.popleft()
        sc = tok_scale(tok)
        if placed_on_target == 0:
            gap = 0.0
        else:
            g_base = tok.gap_before if (tok.gap_before is not None and not carry) else space_width
            gap = g_base * (scale_x if scale_suffix else 1.0)
        w_scaled = tok.width * sc

        # If token alone exceeds the entire column width and another line exists, split it.
        if (
            placed_on_target == 0
            and start == 0
            and has_next_line
            and w_scaled > col_width + 1e-4
            and tok.is_replacement
            and len(tok.text) > 1
        ):
            parts = _split_oversized_token(tok, right_margin - cur_x, metrics, sc)
            if len(parts) > 1:
                for p in reversed(parts):
                    queue.appendleft(p)
                continue

        if cur_x + gap + w_scaled <= right_margin + 1e-4:
            wx0 = cur_x + gap
            wx1 = wx0 + w_scaled
            wy0 = tok.source_word.y0 if (tok.source_word and not tok.is_replacement) else anchor_word.y0
            wy1 = tok.source_word.y1 if (tok.source_word and not tok.is_replacement) else anchor_word.y1
            ur = pymupdf.Rect(wx0, wy0, wx1, wy1) * from_reading
            placements_out.append(
                PlacedWord(
                    text=tok.text,
                    line_index=target_idx,
                    x0=wx0,
                    x1=wx1,
                    y0=wy0,
                    y1=wy1,
                    baseline=t_base,
                    unrot_rect=(float(ur.x0), float(ur.y0), float(ur.x1), float(ur.y1)),
                    scale_x=sc,
                    is_replacement=tok.is_replacement,
                    source_word=tok.source_word or anchor_word,
                    font=tok.font,
                    size=tok.size,
                    color=tok.color,
                )
            )
            cur_x = wx1
            placed_on_target += 1
        else:
            # Overflow onto next line(s).
            carry = [tok, *queue]
            break

    # Cascade overflow down remaining lines of the same paragraph.
    for line_i in range(target_idx + 1, len(para_lines)):
        if not carry:
            break
        affected_lines.append(line_i)
        ln = para_lines[line_i]
        ln_x0 = ln[0].x0
        ln_base = float(median(w.baseline for w in ln))
        ln_tokens: list[_FlowToken] = []
        for wi, w in enumerate(ln):
            if not w.text:
                continue
            raw_gap = (w.x0 - ln[wi - 1].x1) if wi > 0 else None
            gap_b = (
                raw_gap
                if (raw_gap is not None and 0.05 * w.size <= raw_gap <= 2.0 * space_width)
                else space_width
            )
            if wi == 0 and _line_glued(para_lines[line_i - 1][-1], w.text):
                gap_b = 0.0
            ln_tokens.append(
                _FlowToken(
                    text=w.text,
                    width=w.width,
                    is_replacement=False,
                    source_word=w,
                    gap_before=gap_b if wi > 0 or gap_b == 0.0 else None,
                    font=w.font,
                    size=w.size,
                    color=w.color,
                )
            )

        line_queue: deque[_FlowToken] = deque(carry + ln_tokens)
        carry = []
        cur_x = ln_x0
        placed_here = 0
        more_lines = line_i + 1 < len(para_lines)
        avail_line = max(right_margin - ln_x0, 1.0)

        while line_queue:
            tok = line_queue.popleft()
            sc = tok_scale(tok)
            if placed_here == 0:
                gap = 0.0
            else:
                g_base = tok.gap_before if (tok.gap_before is not None and not tok.is_replacement) else space_width
                gap = g_base * (scale_x if scale_suffix else 1.0)
            w_scaled = tok.width * sc

            if (
                placed_here == 0
                and more_lines
                and w_scaled > avail_line + 1e-4
                and tok.is_replacement
                and len(tok.text) > 1
            ):
                parts = _split_oversized_token(tok, avail_line, metrics, sc)
                if len(parts) > 1:
                    for p in reversed(parts):
                        line_queue.appendleft(p)
                    continue

            if cur_x + gap + w_scaled <= right_margin + 1e-4:
                wx0 = cur_x + gap
                wx1 = wx0 + w_scaled
                # Preserve glyph vertical box shifted to ln_base.
                src_w = tok.source_word or anchor_word
                dy_base = ln_base - src_w.baseline
                wy0 = src_w.y0 + dy_base
                wy1 = src_w.y1 + dy_base
                ur = pymupdf.Rect(wx0, wy0, wx1, wy1) * from_reading
                placements_out.append(
                    PlacedWord(
                        text=tok.text,
                        line_index=line_i,
                        x0=wx0,
                        x1=wx1,
                        y0=wy0,
                        y1=wy1,
                        baseline=ln_base,
                        unrot_rect=(float(ur.x0), float(ur.y0), float(ur.x1), float(ur.y1)),
                        scale_x=sc,
                        is_replacement=tok.is_replacement,
                        source_word=src_w,
                        font=tok.font,
                        size=tok.size,
                        color=tok.color,
                    )
                )
                cur_x = wx1
                placed_here += 1
            else:
                carry = [tok, *line_queue]
                break

    if not carry:
        return True, placements_out, affected_lines, 0.0

    # Measure total shortfall (points) of unplaced carry tokens beyond the last line.
    last_x = cur_x
    rem_w = 0.0
    for idx_c, tok in enumerate(carry):
        if last_x > left_margin or idx_c > 0:
            rem_w += space_width * (scale_x if scale_suffix else 1.0)
        rem_w += tok.width * tok_scale(tok)
    overflow_pt = max(0.0, (last_x + rem_w) - right_margin)
    return False, placements_out, affected_lines, overflow_pt


def _make_native_suggestion(
    para_lines: list[list[Word]],
    target_idx: int,
    start: int,
    end: int,
    new_text: str,
    left_margin: float,
    right_margin: float,
    space_width: float,
    metrics: FontMetrics,
    from_reading: pymupdf.Matrix,
    min_scale_x: float,
    overflow_pt: float,
    bound_kind: str,
) -> tuple[int, str]:
    """Compute how many characters of ``new_text`` fit at ``min_scale_x`` and build a suggestion."""
    anchor = para_lines[target_idx][start] if start < len(para_lines[target_idx]) else para_lines[target_idx][-1]
    lo, hi = 0, len(new_text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = new_text[:mid].strip()
        toks = [
            _FlowToken(
                text=t,
                width=metrics.measure(t, scale_x=1.0),
                is_replacement=True,
                source_word=anchor,
                gap_before=None,
                font=anchor.font,
                size=anchor.size,
                color=anchor.color,
            )
            for t in cand.split()
        ]
        ok, _, _, _ = _simulate_reflow(
            para_lines,
            target_idx,
            start,
            end,
            toks,
            left_margin,
            right_margin,
            space_width,
            metrics,
            from_reading,
            min_scale_x,
        )
        if ok:
            lo = mid
        else:
            hi = mid - 1
    max_chars = lo
    pct = int(round(min_scale_x * 100))
    where = "table cell" if bound_kind == "table_rule" else ("column" if bound_kind == "column" else "paragraph")
    if max_chars > 0:
        preview = new_text[:max_chars].strip()
        msg = (
            f"Text overflows {where} by {overflow_pt:.1f} pt even at {pct}% width; "
            f"shorten replacement to at most {max_chars} chars (e.g. '{preview}') or reduce font size."
        )
    else:
        msg = (
            f"Text overflows {where} by {overflow_pt:.1f} pt even at {pct}% width; "
            f"use a shorter replacement or expand the region."
        )
    return max_chars, msg


def plan_line_reflow(
    page: pymupdf.Page,
    line_words: Sequence[Any],
    start: int,
    end: int,
    new_text: str,
    font_metrics: Any = None,
    *,
    min_scale_x: float = MIN_HORIZONTAL_SCALE,
    paragraph: _Paragraph | None = None,
) -> Plan:
    """Plan native-text reflow for replacing ``line_words[start:end]`` with ``new_text``.

    Pure and read-only: does not modify ``page`` or its parent document.
    """
    if any(ord(c) < 32 for c in new_text):
        raise ValueError("replacement must be single-line text without control characters")
    if not (0.5 <= min_scale_x <= 1.0):
        raise ValueError("min_scale_x must be between 0.5 and 1.0")

    resolved_line, all_lines, rdir, to_read, from_read, rsize = _normalize_line_words(page, line_words)
    n_words = len(resolved_line)
    if not (0 <= start <= end <= n_words):
        raise ValueError(f"invalid word slice [{start}:{end}] for line of length {n_words}")
    if start == end and not new_text.strip():
        raise ValueError("empty insertion with empty selection")

    target_words = resolved_line[start:end] if start < end else [resolved_line[max(0, start - 1)]]
    metrics = _normalize_font_metrics(page, font_metrics, target_words, resolved_line)
    metrics.prewarm(new_text)

    v_rules, h_rules = _extract_vector_rules(page, to_read, rsize)
    para_lines, target_idx, left_margin, right_margin, bound_kind, _, space_width = (
        _detect_paragraph_and_margins(all_lines, resolved_line, v_rules, h_rules, rsize)
    )
    if paragraph is not None:
        para_lines = paragraph.lines
        target_idx = next(i for i, line in enumerate(para_lines) if line[0] is resolved_line[0])
        left_margin = paragraph.box.x0
        # A final word can grow into empty paper. A suffix may move only
        # within the paragraph the user picked, even in a wider table cell.
        edge = paragraph.box.x1
        if end == n_words:
            edge = min(paragraph.right, max(edge, target_words[0].x0 + metrics.measure(new_text)))
        right_margin = min(right_margin, edge)
    if metrics.space_width > 0 and len(resolved_line) < 2:
        space_width = metrics.space_width

    anchor = target_words[0]
    repl_parts = [p for p in new_text.split() if p]
    repl_tokens = [
        _FlowToken(
            text=part,
            width=metrics.measure(part, scale_x=1.0),
            is_replacement=True,
            source_word=anchor,
            gap_before=None,
            font=anchor.font,
            size=anchor.size,
            color=anchor.color,
        )
        for part in repl_parts
    ]

    # Compute old span width to detect shorter replacements that pull following words left.
    old_end_x = resolved_line[-1].x1
    has_suffix = end < len(resolved_line)

    # 1. Try unscaled reflow (scale_x = 1.0).
    ok, placed, affected_lines, overflow_pt = _simulate_reflow(
        para_lines,
        target_idx,
        start,
        end,
        repl_tokens,
        left_margin,
        right_margin,
        space_width,
        metrics,
        from_read,
        1.0,
    )

    status = "ok"
    chosen_scale = 1.0
    suggestion = ""
    max_chars = len(new_text)

    if not ok:
        # 2. Try condensing ONLY replacement words first (keeps suffix words unstretched on same line).
        ok_repl_only, placed_r, aff_r, _ = _simulate_reflow(
            para_lines,
            target_idx,
            start,
            end,
            repl_tokens,
            left_margin,
            right_margin,
            space_width,
            metrics,
            from_read,
            min_scale_x,
            scale_suffix=False,
        )
        if ok_repl_only and len(aff_r) == 1:
            lo_s, hi_s = min_scale_x, 1.0
            best_s, best_p, best_a = min_scale_x, placed_r, aff_r
            for _ in range(14):
                mid_s = 0.5 * (lo_s + hi_s)
                ok_m, p_m, a_m, _ = _simulate_reflow(
                    para_lines,
                    target_idx,
                    start,
                    end,
                    repl_tokens,
                    left_margin,
                    right_margin,
                    space_width,
                    metrics,
                    from_read,
                    mid_s,
                    scale_suffix=False,
                )
                if ok_m and len(a_m) == 1:
                    best_s, best_p, best_a = mid_s, p_m, a_m
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            status = "condensed"
            chosen_scale = best_s
            placed, affected_lines = best_p, best_a
            overflow_pt = 0.0
        else:
            # 3. Try condensing all affected paragraph words down to min_scale_x.
            ok_min, placed_min, aff_min, ov_min = _simulate_reflow(
                para_lines,
                target_idx,
                start,
                end,
                repl_tokens,
                left_margin,
                right_margin,
                space_width,
                metrics,
                from_read,
                min_scale_x,
                scale_suffix=True,
            )
            if ok_min:
                lo_s, hi_s = min_scale_x, 1.0
                best_s, best_p, best_a = min_scale_x, placed_min, aff_min
                for _ in range(14):
                    mid_s = 0.5 * (lo_s + hi_s)
                    ok_m, p_m, a_m, _ = _simulate_reflow(
                        para_lines,
                        target_idx,
                        start,
                        end,
                        repl_tokens,
                        left_margin,
                        right_margin,
                        space_width,
                        metrics,
                        from_read,
                        mid_s,
                        scale_suffix=True,
                    )
                    if ok_m:
                        best_s, best_p, best_a = mid_s, p_m, a_m
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                status = "condensed"
                chosen_scale = best_s
                placed, affected_lines = best_p, best_a
                overflow_pt = 0.0
            else:
                # 4. Truly no room even at min_scale_x.
                status = "no_room"
                chosen_scale = min_scale_x
                placed, affected_lines = placed_min, aff_min
                overflow_pt = round(ov_min, 2)
                max_chars, suggestion = _make_native_suggestion(
                    para_lines,
                    target_idx,
                    start,
                    end,
                    new_text,
                    left_margin,
                    right_margin,
                    space_width,
                    metrics,
                    from_read,
                    min_scale_x,
                    overflow_pt,
                    bound_kind,
                )

    # Collect original words to remove (only from `start` on target line + all words on other affected lines).
    removed_words: list[Word] = []
    for li in affected_lines:
        ln = para_lines[li]
        removed_words.extend(ln[start:] if li == target_idx else ln)

    wrapped_lines = max(0, len(affected_lines) - 1)
    pulled_left = False
    if status != "no_room" and wrapped_lines == 0 and has_suffix and placed:
        new_end_x = max(p.x1 for p in placed)
        pulled_left = new_end_x < old_end_x - 0.1

    # Compute union unrotated affected rect.
    union_r: pymupdf.Rect | None = None
    for w in removed_words:
        r = pymupdf.Rect(w.unrot_rect)
        union_r = r if union_r is None else (union_r | r)
    for p in placed:
        r = pymupdf.Rect(p.unrot_rect)
        union_r = r if union_r is None else (union_r | r)
    if union_r is None:
        union_r = pymupdf.Rect(anchor.unrot_rect)

    return Plan(
        status=status,
        page_number=page.number + 1,
        target_line_index=target_idx,
        start=start,
        end=end,
        new_text=new_text,
        left_margin=round(left_margin, 3),
        right_margin=round(right_margin, 3),
        right_bound_kind=bound_kind,
        scale_x=round(chosen_scale, 6),
        wrapped_lines=wrapped_lines,
        pulled_left=pulled_left,
        overflow_pt=round(overflow_pt, 2),
        max_chars=max_chars,
        suggestion=suggestion,
        placements=placed,
        removed_words=removed_words,
        affected_lines=affected_lines,
        paragraph_lines=para_lines,
        reading_dir=rdir,
        to_reading=to_read,
        from_reading=from_read,
        affected_rect=(
            round(float(union_r.x0), 2),
            round(float(union_r.y0), 2),
            round(float(union_r.x1), 2),
            round(float(union_r.y1), 2),
        ),
        space_width=space_width,
        scale_floor=min_scale_x,
    )


# ------------------------------------------------------------------ native plan application
def _collect_picked_for_removal(
    page: pymupdf.Page,
    plan: Plan,
) -> tuple[list[tuple[tuple, dict]], list[dict], dict[int, list[int]]]:
    """Match ``plan.removed_words`` back to exact ``page.get_texttrace()`` entries."""
    spans = _native_spans(page)
    type3 = {name for f in page.get_fonts(full=True) if f[2] == "Type3" for name in (f[3], f[4]) if name}
    bboxlog = page.get_bboxlog()
    covers = [(i, pymupdf.Rect(r)) for i, (t, r) in enumerate(bboxlog) if t in inspector.COVERING_IMAGE_EVENTS]

    # Map every visible char on page.
    all_vis: list[tuple[tuple, dict, pymupdf.Rect]] = []
    seen: set[tuple[str, tuple]] = set()
    for span in spans:
        if span["opacity"] <= 0:
            continue
        if span["type"] == 3:
            i = span["seqno"] - 1
            if (
                span["font"] not in type3
                or i < 0
                or i >= len(bboxlog)
                or bboxlog[i][0] not in ("fill-path", "stroke-path", "fill-image", "fill-image-mask")
                or not pymupdf.Rect(bboxlog[i][1]).intersects(span["bbox"])
            ):
                continue
        sbbox = pymupdf.Rect(span["bbox"])
        if any(i > span["seqno"] and r.contains(sbbox) for i, r in covers):
            continue
        for char in span["chars"]:
            if char[0] <= 0:
                continue
            key = (span["font"], char)
            if key in seen:
                continue
            seen.add(key)
            all_vis.append((char, span, _glyph_box(char, plan.to_reading)))

    picked: list[tuple[tuple, dict]] = []
    picked_keys: set[tuple[str, tuple]] = set()
    word_picked_indices: dict[int, list[int]] = {}

    for w_idx, w in enumerate(plan.removed_words):
        keys = {(c["font"], c["gid"], c["origin_unrot"], c["u"]) for c in w.chars}
        w_indices: list[int] = []
        matched: list[tuple[float, tuple, dict]] = []
        for char, span, cr in all_vis:
            if chr(char[0]).isspace():
                continue
            if _reading_direction(span["dir"]) != plan.reading_dir:
                continue
            if (span["font"], char[1], char[2], char[0]) in keys:
                key = (span["font"], char)
                if key not in picked_keys:
                    matched.append((cr.x0, char, span))
        matched.sort(key=lambda it: it[0])
        for _, char, span in matched:
            key = (span["font"], char)
            picked_keys.add(key)
            w_indices.append(len(picked))
            picked.append((char, span))
        word_picked_indices[w_idx] = w_indices

    # Also remove literal spaces strictly inside the removed spans of each affected line
    # so trailing/internal spaces do not remain as stray glyphs in get_text("text").
    removed_rects = {w.unrot_rect for w in plan.removed_words}
    for li in plan.affected_lines:
        ln = plan.paragraph_lines[li]
        rem_ln = [w for w in ln if w.unrot_rect in removed_rects]
        if not rem_ln:
            continue
        lx0 = rem_ln[0].x0
        lx1 = rem_ln[-1].x1
        ly0 = min(w.y0 for w in rem_ln)
        ly1 = max(w.y1 for w in rem_ln)
        band = pymupdf.Rect(lx0 - 0.5, ly0 - 0.5, lx1 + 0.5, ly1 + 0.5)
        for char, span, cr in all_vis:
            if not chr(char[0]).isspace():
                continue
            if cr.width <= 0.5 or cr.height <= 0.5:
                continue
            if _reading_direction(span["dir"]) != plan.reading_dir:
                continue
            c = (cr.tl + cr.br) * 0.5
            if c in band:
                key = (span["font"], char)
                if key not in picked_keys:
                    picked_keys.add(key)
                    picked.append((char, span))

    if not picked:
        raise ValueError("no visible native glyphs matched plan.removed_words")
    return picked, spans, word_picked_indices


def _remove_native_glyphs(
    page: pymupdf.Page,
    picked: list[tuple[tuple, dict]],
    *, include_hidden: bool = False,
) -> tuple[bytes, list[_Glyph], list[_Show], set[int], tuple | None]:
    """Remove ``picked`` glyphs from page content stream (or Form XObject), keeping all else intact."""
    doc = page.parent
    families = {s["font"] for _, s in picked}
    if "" in families:
        raise ValueError("selected text has no usable source font")

    selected = {(s["font"], c[1]) for c, s in picked}
    expected = Counter((s["font"], c[1]) for c, s in picked)

    def _probe_boxes(fraction: float | None) -> list[pymupdf.Rect]:
        out: list[pymupdf.Rect] = []
        for c, _ in picked:
            r = pymupdf.Rect(c[3])
            if fraction is None:
                out.append(r + (r.width * 0.35, r.height * 0.35, -r.width * 0.35, -r.height * 0.35))
            else:
                x = r.x0 + fraction * r.width
                out.append(
                    pymupdf.Rect(
                        x - 0.02 * r.width,
                        r.y0 + 0.45 * r.height,
                        x + 0.02 * r.width,
                        r.y1 - 0.45 * r.height,
                    )
                )
        return out

    # Build disposable single-page scratch bytes for redaction marker probing.
    with pymupdf.open() as scratch:
        scratch.insert_pdf(doc, from_page=page.number, to_page=page.number, annots=False, links=False)
        source = scratch.tobytes()

    # Try page-level content stream first.
    page_res: dict[str, _Font] = {}
    form_refs: dict[int, dict[str, _Font]] = defaultdict(dict)
    for info in page.get_fonts(full=True):
        if info[0] and info[2] == "Type0" and doc.xref_get_key(info[0], "DescendantFonts")[0] == "null":
            continue
        ref = int(info[6]) if len(info) > 6 and info[6] else 0
        font = _Font.load(page, info, owner_xref=ref if ref else None)
        if font.family in families:
            if ref == 0:
                page_res[font.name] = font
            else:
                form_refs[ref][font.name] = font

    tag = "PdfPatch" + uuid4().hex
    data = page.read_contents()
    shows = _shows(page, data, page_res, selected, include_hidden=include_hidden) if page_res else []
    invocation = None
    removed: set[int] = set()
    glyphs: list[_Glyph] = []

    if shows:
        tagged = _splice_edits(data, [(s.start, s.end, s.tagged(tag)) for s in shows])
        control = _survivors_page(source, tag, tagged, [pymupdf.Rect(-10, -10, -9, -9)])
        for frac in (None, 0.5, 0.7, 0.3):
            rem = control - _survivors_page(source, tag, tagged, _probe_boxes(frac))
            cand = [
                part
                for show in shows
                for part in show.parts
                if isinstance(part, _Glyph) and part.marker in rem
            ]
            actual = Counter(
                (g.font.family, g.font.desc.pdf_font_cid_to_gid(g.font.cid(g.code))) for g in cand
            )
            if actual == expected:
                removed, glyphs = rem, cand
                break
    if not glyphs and form_refs:
        from .native_edit import _form_invocations

        region = _union(c[3] for c, _ in picked)
        for fdata, resources, placement, path in _form_invocations(page, region):
            fx = path[-1].xref
            if fx not in form_refs:
                continue
            fshows = _shows(page, fdata, form_refs[fx], selected, owner_xref=fx, include_hidden=include_hidden)
            if not fshows:
                continue
            with pymupdf.open() as probe:
                pg = probe.new_page(width=page.rect.width, height=page.rect.height)
                copied = mupdf.pdf_graft_object(pymupdf._as_pdf_document(probe), resources)
                pymupdf._as_pdf_page(pg.this).obj().pdf_dict_puts("Resources", copied)
                outer = placement * ~pg.transformation_matrix
                prefix = (fmt_matrix(outer) + " cm\n").encode()
                tagged = prefix + _splice_edits(fdata, [(s.start, s.end, s.tagged(tag)) for s in fshows])
                pg.set_contents(overlay.new_stream_object(probe, "<<>>", tagged))
                source = probe.tobytes()
            control = _survivors_page(source, tag, tagged, [pymupdf.Rect(-10, -10, -9, -9)])
            for frac in (None, 0.5, 0.7, 0.3):
                rem = control - _survivors_page(source, tag, tagged, _probe_boxes(frac))
                cand = [p for show in fshows for p in show.parts if isinstance(p, _Glyph) and p.marker in rem]
                if Counter((g.font.family, g.font.desc.pdf_font_cid_to_gid(g.font.cid(g.code)))
                           for g in cand) == expected:
                    data, shows, removed, glyphs = fdata, fshows, rem, cand
                    invocation = (path, resources, placement * ~page.transformation_matrix)
                    break
            if invocation:
                break
    if not glyphs:
        raise ValueError("the character boxes do not isolate the selected visible glyphs")

    by_glyph: dict[tuple[str, int], deque[_Glyph]] = defaultdict(deque)
    for g in glyphs:
        by_glyph[g.font.family, g.font.desc.pdf_font_cid_to_gid(g.font.cid(g.code))].append(g)
    ordered = [by_glyph[s["font"], c[1]].popleft() for c, s in picked]
    return data, ordered, shows, removed, invocation


def _fit_vertical_ink(letters: list[_Letter], baseline: float, em: float,
                      bounds: pymupdf.Rect, line_width: float) -> float:
    """Fit actual fallback ascenders and descenders inside the paragraph."""
    # A match measured on the source digits may leave taller letters outside
    # the block. Keep the baseline and apply one adjustment across the word.
    scale = 1.
    identity = mupdf.FzMatrix(1, 0, 0, 1, 0, 0)
    for letter in letters:
        font, fit = letter.font, letter.fit
        gid = font.desc.pdf_font_cid_to_gid(font.cid(letter.code))
        ink = mupdf.ll_fz_bound_glyph(font.desc.m_internal.font, gid, identity.internal())
        origin = baseline + fit.down * em
        radius = .5 * (fit.stroke * em + line_width)
        if ink.y1 > 0:
            scale = min(scale, (origin - bounds.y0 - radius) / (ink.y1 * fit.y * em))
        if ink.y0 < 0:
            scale = min(scale, (bounds.y1 - origin - radius) / (-ink.y0 * fit.y * em))
    return scale


def _build_native_replacement_stream(
    pg: pymupdf.Page,
    plan: Plan,
    picked: list[tuple[tuple, dict]],
    spans: list[dict],
    ordered_glyphs: list[_Glyph],
    word_picked_indices: dict[int, list[int]],
    chosen_new: dict[tuple[str, str], _Letter],
    anchor_glyph: _Glyph,
    anchor_char: tuple,
    anchor_span: dict,
    *,
    space_letter: _Letter | None = None,
    force_alpha_gs: bool = False,
    fitted_stems: bool = False,
) -> bytes:
    """Emit PDF content stream operators for every word in ``plan.placements`` in reading order."""
    inv = ~pdf_to_page_matrix(pg)
    ux, uy = plan.reading_dir

    # Map original Word id -> list of (picked_char, span, _Glyph) for exact glyph reuse when moving words.
    orig_word_glyphs: dict[int, list[tuple[tuple, dict, _Glyph]]] = {}
    for w_idx, w in enumerate(plan.removed_words):
        idxs = word_picked_indices.get(w_idx, [])
        orig_word_glyphs[id(w)] = [(picked[i][0], picked[i][1], ordered_glyphs[i]) for i in idxs]

    stream: list[str] = []
    opacities: dict[tuple[float, float], str] = {}
    last_key: tuple | None = None
    condensed_stem = 0.
    if plan.right_bound_kind == "block" and plan.scale_x < .8 and not fitted_stems:
        examples = {chr(c[0]): g.code for (c, _), g in zip(picked, ordered_glyphs)
                    if g.font.name == anchor_glyph.font.name and chr(c[0]).isalnum()}
        ink = _source_ink(anchor_glyph.font, dict(list(examples.items())[:12]))
        stems = [m.vertical for m in ink.values() if m.vertical]
        if stems:
            crossbars = [m.horizontal for m in ink.values() if m.horizontal]
            condensed_stem = min(median(stems), median(crossbars) if crossbars else median(stems)) * (1 - math.sqrt(plan.scale_x))
        # Missing source glyphs have a measured substitute. Its own outline
        # determines how much vertical scale a new stroke adds to the body.
        substitute_ink = {}
        for (_, ch), letter in chosen_new.items():
            if letter.font is not anchor_glyph.font and letter.font.kind != "Type3":
                substitute_ink.update(_source_ink(letter.font, {ch: letter.code}))

    def emit_glyph(
        font: _Font,
        code_int: int,
        fit: _Fit,
        em: float,
        orig_hscale: float,
        scale_x: float,
        mode: int,
        fill_span: dict,
        stroke_span: dict,
        line_width: float,
        line_join: int,
        ox_read: float,
        base_read: float,
    ) -> None:
        nonlocal last_key
        code_hex = font.encoded(code_int).hex()
        # Keep Tf at the original font size always; express glyph-fit via Tz,
        # the vertical basis of Tm, baseline offset, and stroke weight.
        size = em
        tz = orig_hscale * scale_x * 100.0 * fit.x
        lw = line_width
        lj = line_join
        eff_mode = mode
        if fit.stroke and eff_mode in (0, 2):
            lw = (lw if eff_mode == 2 else 0.0) + fit.stroke * em
            lj = 1
            eff_mode = 2
        key = (
            font.name,
            round(size, 6),
            round(tz, 6),
            eff_mode,
            fill_span["color"],
            stroke_span["color"],
            fill_span["opacity"],
            stroke_span["opacity"],
            round(lw, 6),
            lj,
        )
        if key != last_key:
            if last_key is not None:
                stream.append("ET Q")
            paint = [_color_op(fill_span), _color_op(stroke_span, True)]
            if eff_mode in (1, 2):
                paint.append(f"{_number(lw)} w {lj} j")
            op_name = _opacity_gs(
                pg, opacities, fill_span["opacity"], stroke_span["opacity"], force=force_alpha_gs
            )
            if op_name:
                paint.append(_pdf_name(op_name) + " gs")
            stream.append(
                f"q {' '.join(paint)} BT {_pdf_name(font.name)} {_number(size)} Tf "
                f"0 Tc 0 Tw 0 Ts {eff_mode} Tr {_number(tz)} Tz"
            )
            last_key = key
        p_read = pymupdf.Point(ox_read, base_read + fit.down * em)
        p_unrot = p_read * plan.from_reading
        p_pdf = p_unrot * inv
        # In PDF user space (y-up), reading along (ux, uy) in page space maps
        # glyph +x -> (ux, -uy) and glyph +y -> (uy * fit.y, ux * fit.y).
        tm = f"{_number(ux)} {_number(-uy)} {_number(uy * fit.y)} {_number(ux * fit.y)}"
        stream.append(f"{tm} {_number(p_pdf.x)} {_number(p_pdf.y)} Tm <{code_hex}> Tj")

    # Emit placements in reading order: (line_index, x0).
    ordered_placements = sorted(plan.placements, key=lambda p: (p.line_index, p.x0))
    prev_pw: PlacedWord | None = None
    for pw in ordered_placements:
        # Emit an explicit space glyph between consecutive words on the same line so
        # MuPDF's word extractor always preserves word boundaries even when condensed.
        if prev_pw is not None and pw.line_index == prev_pw.line_index and space_letter is not None:
            gap = pw.x0 - prev_pw.x1
            if gap > 0.1:
                sp_em = pw.size or prev_pw.size or 10.0
                sp_w = space_letter.font.width(space_letter.code) * sp_em / 1000.0
                if sp_w <= 0.1:
                    sp_w = 0.25 * sp_em
                sp_scale = max(0.1, min(2.0, gap / sp_w))
                emit_glyph(
                    font=space_letter.font,
                    code_int=space_letter.code,
                    fit=_Fit(),
                    em=sp_em,
                    orig_hscale=1.0,
                    scale_x=sp_scale,
                    mode=0,
                    fill_span=anchor_span,
                    stroke_span=anchor_span,
                    line_width=1.0,
                    line_join=0,
                    ox_read=prev_pw.x1,
                    base_read=pw.baseline,
                )
        prev_pw = pw
        if not pw.is_replacement and pw.source_word is not None and id(pw.source_word) in orig_word_glyphs:
            # Reuse the exact original embedded glyphs and per-character kerning offsets.
            src_w = pw.source_word
            items = orig_word_glyphs[id(src_w)]
            if items:
                for char, span, glyph in items:
                    o_read = pymupdf.Point(char[2]) * plan.to_reading
                    r_read = _glyph_box(char, plan.to_reading)
                    rel_ox = o_read.x - src_w.x0
                    rel_oy = o_read.y - src_w.baseline
                    source_size = float(r_read.height) or src_w.size
                    size_ratio = pw.size / src_w.size
                    em = source_size * size_ratio
                    orig_hs = float(span["size"]) / source_size if em > 1e-6 else src_w.hscale
                    mode = int(glyph.state.render)
                    fill_s, stroke_s = _paints(spans, char, span, mode)
                    ctm = glyph.state.ctm or pymupdf.Identity
                    lw = glyph.state.line_width * math.hypot(ctm.a, ctm.b)
                    emit_glyph(
                        font=glyph.font,
                        code_int=glyph.code,
                        fit=_Fit(),
                        em=em,
                        orig_hscale=orig_hs,
                        scale_x=pw.scale_x,
                        mode=mode,
                        fill_span=fill_s,
                        stroke_span=stroke_s,
                        line_width=lw,
                        line_join=int(glyph.state.line_join),
                        ox_read=pw.x0 + rel_ox * pw.scale_x * size_ratio,
                        base_read=pw.baseline + rel_oy * size_ratio,
                    )
                continue

        # Replacement word (or fallback if source_word had no direct trace glyph): emit character by character.
        a_r_read = _glyph_box(anchor_char, plan.to_reading)
        source_em = float(a_r_read.height) or 12.0
        em = pw.size or source_em
        orig_hs = (
            pw.source_word.hscale
            if pw.source_word is not None and pw.source_word.size > 1e-6
            else float(anchor_span["size"]) / source_em
        )
        eff_size = em * orig_hs
        mode = int(anchor_glyph.state.render)
        fill_s, stroke_s = _paints(spans, anchor_char, anchor_span, mode)
        ctm = anchor_glyph.state.ctm or pymupdf.Identity
        lw = anchor_glyph.state.line_width * math.hypot(ctm.a, ctm.b)
        lj = int(anchor_glyph.state.line_join)

        char_advs: list[tuple[str, _Letter, float, float]] = []
        raw_offset = 0.0
        raw_extent = 0.0
        for ch in pw.text:
            target = chosen_new[anchor_glyph.font.name, ch]
            adv = target.font.width(target.code) * eff_size * target.fit.x / 1000.0
            ext = target.font.advance_em(target.code) * eff_size * target.fit.x
            if adv <= 0:
                adv = ext or (0.5 * eff_size)
            if ext <= 0:
                ext = adv
            char_advs.append((ch, target, raw_offset, ext))
            raw_extent = max(raw_extent, raw_offset + ext)
            raw_offset += adv + plan.tracking * em / source_em

        # Guard against custom approximate font_metrics underestimating actual font width.
        eff_scale_x = pw.scale_x
        if raw_extent > 1e-6 and raw_extent * eff_scale_x > pw.width + 0.25:
            eff_scale_x = pw.width / raw_extent if plan.authored_rows else max(plan.scale_floor, pw.width / raw_extent)

        vertical_fit = 1.
        if plan.right_bound_kind == "block":
            bounds = pymupdf.Rect(plan.affected_rect) * plan.to_reading
            substitutes = [letter for _, letter, _, _ in char_advs if letter.font is not anchor_glyph.font]
            vertical_fit = _fit_vertical_ink(substitutes, pw.baseline, em, bounds, lw if mode in (1, 2) else 0.)

        inset = 0.
        if plan.authored_rows and condensed_stem and pw.line_index == 0:
            # A source em box can be shorter than its ink. Share the top
            # overhang between a small size correction and a baseline inset
            # instead of clipping Hangul ascenders at the paragraph edge.
            letters = [letter for _, letter, _, _ in char_advs]
            source_top = min(w.y0 for w in plan.removed_words)
            bounds.y0 = min(bounds.y0, source_top)
            scale = _fit_vertical_ink(letters, pw.baseline, em, bounds, condensed_stem*em)
            if 0 < scale < 1:
                inset = (pw.baseline - bounds.y0)*(1/scale-1)/2
                vertical_fit = _fit_vertical_ink(letters, pw.baseline+inset, em, bounds, condensed_stem*em)
        for ch, target, off, extent in char_advs:
            fit = target.fit
            if condensed_stem:
                if ch in substitute_ink:
                    shape = substitute_ink[ch]
                    h = shape.bottom-shape.top
                    fit = replace(fit, y=max(fit.y/2, fit.y-condensed_stem/h),
                                  down=fit.down + condensed_stem*(shape.bottom/h-.5))
                elif (source_ink := ink.get(ch)) is not None:
                    h = source_ink.bottom - source_ink.top
                    fit = replace(fit, y=fit.y*(1-condensed_stem/h),
                                  down=fit.down + condensed_stem*(source_ink.bottom/h-.5))
                fit = replace(fit, stroke=fit.stroke + condensed_stem)
            if (inset or target.font is not anchor_glyph.font) and 0. < vertical_fit < 1.:
                fit = replace(fit, y=fit.y * vertical_fit)
            emit_glyph(
                font=target.font,
                code_int=target.code,
                fit=fit,
                em=em,
                orig_hscale=orig_hs,
                scale_x=eff_scale_x,
                mode=mode,
                fill_span=fill_s,
                stroke_span=stroke_s,
                line_width=lw,
                line_join=lj,
                ox_read=pw.x0 + off * eff_scale_x,
                base_read=pw.baseline+inset,
            )

    # An isolated replacement may now be the last show in its BT, after
    # the original trailing space. Keep its boundary with the untouched
    # suffix explicit even on PDFs with very tight tracking.
    if len(ordered_placements) == 1 and space_letter and plan.end < len(plan.paragraph_lines[plan.target_line_index]):
        word = ordered_placements[0]
        if word.is_replacement:
            emit_glyph(space_letter.font, space_letter.code, _Fit(), word.size, 1., .1, 0,
                       anchor_span, anchor_span, 1., 0, word.x1, word.baseline)
    if stream:
        stream.append("ET Q")
    return "\n".join(stream).encode("ascii")


@dataclass
class _Insertion:
    at: int
    matrix: pymupdf.Matrix
    resume: pymupdf.Matrix | None
    force_alpha: bool
    before_text: bytes = b""
    resume_advance: bytes = b""

    def splice(self, data, edits, content, placement=pymupdf.Identity):
        matrix = self.matrix * placement
        inverse = (fmt_matrix(~matrix) + " cm\n").encode() if matrix != pymupdf.Identity else b""
        addition = b"\nq\n" + inverse + content + b"\nQ\n"
        if self.resume is not None:
            addition = (self.before_text + b"\nET" + addition + b"BT\n" +
                        fmt_matrix(self.resume).encode() + b" Tm\n" + self.resume_advance)
        return _splice_edits(data, [*edits, (self.at, self.at, addition)])


def _split_replacement(page, shows, removed, glyphs, picked, placement=pymupdf.Identity, *, keep=False):
    """Split the first changed show at the glyph, preserving both PDF text matrices."""
    changed = [s for s in shows if any(isinstance(p, _Glyph) and p.marker in removed for p in s.parts)]
    head = changed[0]
    cut = next(i for i, p in enumerate(head.parts) if isinstance(p, _Glyph) and p.marker in removed)
    glyph = head.parts[cut]
    char = next(c for (c, _), g in zip(picked, glyphs) if g is glyph)
    state = head.state_after
    matrix = state.ctm or pymupdf.Identity
    # Tm restores the line origin (needed by Td, T* and quote operators).
    # A numeric-only TJ restores the cursor, including earlier shows/kerning.
    # The traced glyph origin includes text rise, which does not change its x
    # coordinate once transformed back into the line's own coordinate system.
    transform = head.tlm_after * matrix * placement * page.transformation_matrix
    if not state.hscale or abs(transform.a * transform.d - transform.b * transform.c) < 1e-8:
        raise ValueError("cannot restore a singular text matrix")
    x = (pymupdf.Point(char[2]) * ~transform).x
    advance = -1000 * x / (state.size * state.hscale / 100)
    prefix = replace(head, parts=head.parts[:cut]).edited(set())
    slot = _Insertion(head.start, matrix, head.tlm_after,
                      state.fill_alpha != 1. or state.stroke_alpha != 1., prefix,
                      b"[" + _number(advance).encode() + b"] TJ\n")
    tail = replace(head, prefix=b"", parts=head.parts[cut:])
    edits = [(s.start, s.end, s.edited(set() if keep else removed)) for s in (tail, *changed[1:])]
    if not keep:
        edits.extend(dict.fromkeys(prop for show in changed for prop in show.actual_text))
    return slot, edits


def _logical_chars(spans):
    """Count a fill/stroke show once even if redaction splits it into new spans."""
    fills = set()
    for span in spans:
        key = span["font"], span["chars"]
        if span["type"] == 0:
            fills.add((span["seqno"], key))
        elif span["type"] == 1 and (span["seqno"] - 1, key) in fills:
            fills.remove((span["seqno"] - 1, key))
            continue
        yield from ((c, span) for c in span["chars"] if not chr(c[0]).isspace())


def _prefix_length(spans, picked):
    keys = {(s["seqno"], c) for c, s in picked}
    preceding = 0
    for c, s in _logical_chars(spans):
        if (s["seqno"], c) in keys:
            break
        preceding += 1
    return preceding


def _redacted_slot(page, data, preceding):
    doc = page.parent
    # Redaction instantiates resource-scoped Forms. Find a text-object boundary
    # in that clean stream with exactly the original prefix still ahead of it.
    matrix, stack, slots = pymupdf.Identity, [], []
    for op, args, end in _operators(page, data):
        if op == "q":
            stack.append(matrix)
        elif op == "Q" and stack:
            matrix = stack.pop()
        elif op == "cm":
            matrix = pymupdf.Matrix(*(float(a[1]) for a in args[-6:])) * matrix
        elif op in ("BT", "Do"):
            slots.append((args[0][2] if args else end-len(op), matrix))
    slots.append((len(data), matrix))
    with pymupdf.open() as probe:
        probe.insert_pdf(doc, from_page=page.number, to_page=page.number, annots=False, links=False)
        pg = probe[0]
        ref = overlay.new_stream_object(probe, "<<>>", b"q Q")
        pg.set_contents(ref)
        lo, hi = 0, len(slots)
        while lo < hi:
            mid = (lo + hi) // 2
            pos, _ = slots[mid]
            probe.update_stream(ref, data[:pos] + b"\n")
            length = sum(1 for _ in _logical_chars(pg.get_texttrace()))
            if length < preceding:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(slots):
            raise ValueError("cannot preserve source text order")
        pos, matrix = slots[lo]
        probe.update_stream(ref, data[:pos] + b"\n")
        if preceding != sum(1 for _ in _logical_chars(pg.get_texttrace())):
            raise ValueError("cannot isolate a text-object boundary")
    return _Insertion(pos, matrix, None, False)


def _redacted_writer(page, preceding):
    """Locate the replacement among surviving glyphs after a redaction normalizes a stream."""
    from . import native_edit

    doc = page.parent
    data = page.read_contents()
    try:
        slot = _redacted_slot(page, data, preceding)
    except ValueError:
        # The prefix and suffix can survive in a single TJ inside a Form.
        # Split immediately before the next character and replay that character.
        chars = list(_logical_chars(page.get_texttrace()))
        if preceding >= len(chars):
            raise
        picked = [chars[preceding]]
        source, glyphs, shows, marked, form = _remove_native_glyphs(page, picked, include_hidden=True)
        matrix = form[2] if form else pymupdf.Identity
        slot, edits = _split_replacement(page, shows, marked, glyphs, picked, matrix, keep=True)
        marker = ("\n%PdfPatch" + uuid4().hex + "\n").encode()
        data = slot.splice(source, edits, marker, matrix)
        leaf = scope = None
        if form:
            path, scope, _ = form
            data, leaf = native_edit._replace_invocation(page, path, data)
        page.set_contents(overlay.new_stream_object(doc, "<<>>", data, compress=True))
        return native_edit._replacement_writer(page, marker, leaf, scope)

    def insert(content):
        page.set_contents(overlay.new_stream_object(doc, "<<>>", slot.splice(data, [], content), compress=True))

    return insert


def _verify_replacement_ink(page, stripped, plan):
    words = [(w.text, pymupdf.Rect(w.unrot_rect)) for w in
             sorted(plan.placements, key=lambda w: (w.line_index, w.x0))]
    stripped.verify(page, words)


def placed_words(plan) -> list[list]:
    """Where each word of a written plan was placed (page space), for the saved-revision check."""
    return [[p.text, *map(float, p.unrot_rect), p.is_replacement] for p in plan.placements]


def _fallback_plan(page, plan, picked, spans, word_indices):
    """Replay the planned positions with installed subsets when source codes are unusable."""
    from . import native_edit

    doc = page.parent
    preceding = _prefix_length(spans, picked)
    native_edit._redact_selection(page, picked, spans)
    stripped = native_edit._InkProof(page)
    insert = _redacted_writer(page, preceding)
    styles = {id(w): picked[index[0]][1] for i, w in enumerate(plan.removed_words)
              if (index := word_indices.get(i))}
    runs, needed = [], defaultdict(set)
    for word in plan.placements:
        span = styles.get(id(word.source_word), picked[0][1])
        family = fields.fix_mojibake(span["font"])
        run = fonts.resolve(family, fields.font_class(family)).runs(word.text)
        for part in run:
            needed[part.path].update(part.text)
        runs.append((word, span, run))
    faces = {p: fonts.subset_font(p, "".join(sorted(chars))) for p, chars in needed.items()}
    addition = []
    angle = math.degrees(math.atan2(-plan.reading_dir[1], plan.reading_dir[0]))
    for word, span, run in runs:
        pivot = pymupdf.Point(word.x0, word.baseline) * plan.from_reading
        crop = page.cropbox
        pivot.y += crop.y0 - (page.mediabox.height-crop.y1)
        pen = pymupdf.Point(pivot)
        writer = pymupdf.TextWriter(page.rect)
        for part in run:
            face = faces[part.path]
            size = word.size * part.scale
            writer.append(pen, part.text, font=face, fontsize=size)
            pen.x += face.text_length(part.text, fontsize=size)
        scale = word.width / max(.01, pen.x-pivot.x)
        if scale < plan.scale_floor - .001:
            raise ValueError("replacement face cannot fit the planned width")
        color = span["color"]
        writer.write_text(page, color=(color,) if isinstance(color, (float, int)) else color,
                          opacity=span["opacity"], morph=(pivot, pymupdf.Matrix(scale, 1)*pymupdf.Matrix(angle)))
        addition.append(doc.xref_stream(page.get_contents()[-1]))
    insert(b"\n".join(addition))
    _verify_replacement_ink(page, stripped, plan)
    provenance.write_log(doc, [provenance.log_entry(page=plan.page_number, rect=plan.affected_rect,
                                                    mode=NATIVE_MODE_NAME)])
    return dict(page=plan.page_number, status=plan.status, strategy="installed", scale_x=plan.scale_x,
                affected_rect=list(plan.affected_rect), wrapped_lines=plan.wrapped_lines, overflow=False,
                placed_words=placed_words(plan))


def _translate_source_glyphs(page, picked, vectors, *, hidden=False):
    """Translate original PDF glyphs and undo each text-state change after the run."""
    from .native_edit import _replace_invocation

    data, ordered, shows, _, invocation = _remove_native_glyphs(page, picked, include_hidden=hidden)
    by_marker = {g.marker: delta for g, delta in zip(ordered, vectors, strict=True)}
    placement = invocation[2] if invocation else pymupdf.Identity
    zero = pymupdf.Point(0, 0)
    edits = []
    for show in shows:
        if not any(isinstance(p, _Glyph) and p.marker in by_marker for p in show.parts):
            continue
        state = show.state_after
        matrix = show.tlm_after * (state.ctm or pymupdf.Identity) * placement * pdf_to_page_matrix(page)
        inverse = ~matrix
        active, advance = zero, 0.
        chunks = [show.prefix, b"["]
        for part in show.parts:
            if isinstance(part, _Glyph):
                desired = by_marker.get(part.marker, zero)
                operand = b"<" + part.data.hex().encode() + b">"
            else:
                desired = zero if part.startswith(b"<") else active
                operand = part
            if desired != active:
                if advance:
                    chunks.append(_number(-advance).encode())
                local = desired * inverse - zero * inverse
                advance = -100000 * local.x / (state.size * state.hscale)
                chunks.append(f"] TJ {_number(state.rise + local.y)} Ts [".encode())
                if advance:
                    chunks.append(_number(advance).encode())
                active = desired
            chunks.append(operand)
        if advance:
            chunks.append(_number(-advance).encode())
        chunks.append(f"] TJ {_number(state.rise)} Ts".encode())
        edits.append((show.start, show.end, b" ".join(chunks)))
    data = _splice_edits(data, edits)
    if invocation:
        data, _ = _replace_invocation(page, invocation[0], data)
    page.set_contents(overlay.new_stream_object(page.parent, "<<>>", data, compress=True))


def translate_hidden_words(page, source_and_target):
    """Preserve font, metrics, character origins and spacing of translated OCR text."""
    hidden = {s.seqno for s in inspector.text_spans(page) if s.visibility != "visible"}
    picked, vectors = [], []
    for span in page.get_texttrace():
        if span["seqno"] not in hidden:
            continue
        for char in span["chars"]:
            box = pymupdf.Rect(char[3])
            centre = (box.tl + box.br) / 2
            for source, target in source_and_target:
                if source.contains(centre):
                    picked.append((char, span))
                    vectors.append(target.tl - source.tl)
                    break
    if picked:
        _translate_source_glyphs(page, picked, vectors, hidden=True)


def _translate_block(page: pymupdf.Page, plan: Plan, picked: list) -> dict:
    """Shift original show operands, preserving glyphs, fonts, paint, tracking and kerning."""
    delta = (pymupdf.Point(0, plan.block_shift) * plan.from_reading -
             pymupdf.Point(0, 0) * plan.from_reading)
    _translate_source_glyphs(page, picked, [delta] * len(picked))
    provenance.write_log(page.parent, [provenance.log_entry(page=plan.page_number, rect=plan.affected_rect,
                                                            mode=NATIVE_MODE_NAME)])
    return dict(page=plan.page_number, status="ok", affected_rect=list(plan.affected_rect))


def _type3_face(pg, anchor_font, anchor_span, known: set[str]) -> tuple[dict[str, dict], set[str]]:
    """Group the Type3 pieces of the anchor's face across the document.

    Chromium prints a font it cannot embed as many small Type3 fonts, each
    holding a few glyphs of the same face. Pieces of one face never share a
    character, sit in the same lines and share colour and glyph matrix; a
    piece that repeats a character the face already has is another face.
    """
    doc = pg.parent
    matrix = doc.xref_get_key(anchor_font.xref, "FontMatrix")
    style = ("flags", "color", "opacity")
    pieces: dict[str, dict] = {}
    links: dict[str, dict[str, int]] = {}
    # The edited page and its nearest pages: a long document is not read through.
    for number in sorted(range(doc.page_count), key=lambda n: (abs(n - pg.number), n))[:8]:
        page = doc[number]
        lines: dict[tuple, set[str]] = {}
        for span in page.get_texttrace():
            name = span["font"]
            m = re.fullmatch(r"Type3 \((\d+) 0 R\)", name)
            # Headings at another size are usually another weight of the face.
            if (not m or any(span[k] != anchor_span[k] for k in style)
                    or abs(span["size"] - anchor_span["size"]) > .06 * anchor_span["size"]):
                continue
            if doc.xref_get_key(int(m.group(1)), "FontMatrix") != matrix:
                continue
            piece = pieces.setdefault(name, dict(xref=int(m.group(1)), chars={}))
            for c in span["chars"]:
                ch = chr(c[0])
                if not ch.isspace():
                    piece["chars"].setdefault(ch, c[1])
            lines.setdefault((round(span["size"], 1), round(span["bbox"][3])), []).append(
                (span["bbox"][0], span["bbox"][2], name))
        # Pieces of one face alternate within a run of text; a same-size face in another
        # column on the same baseline is not adjacent to it.
        for spans in lines.values():
            spans.sort()
            for (_, right, a), (left, _, b) in zip(spans, spans[1:]):
                if a != b and left - right <= anchor_span["size"]:
                    for x, y in ((a, b), (b, a)):
                        links.setdefault(x, {}).setdefault(y, 0)
                        links[x][y] += 1
    # Chromium gives every piece of one face the same font descriptor. A piece whose
    # descriptor says the same thing (a copy) is that face; one that names another
    # face, weight or style never joins it, even if it sits in the edited run.
    anchor = _descriptor_identity(doc, anchor_font.xref)
    conflicting = {n for n, p in pieces.items()
                   if anchor is not None and (other := _descriptor_identity(doc, p["xref"])) is not None
                   and other != anchor}
    face = {n for n in known if n in pieces and n not in conflicting}
    if not face:
        return pieces, face
    if anchor is not None:
        same = {n for n, p in pieces.items() if _descriptor_identity(doc, p["xref"]) == anchor}
        if face <= same:
            face = same
    chars = set().union(*(pieces[n]["chars"] for n in face))
    grown = True
    while grown:
        grown = False
        ranked = sorted(((sum(links.get(n, {}).get(f, 0) for f in face), n) for n in pieces
                         if n not in face and n not in conflicting), reverse=True)
        for count, name in ranked:
            if count and not chars & pieces[name]["chars"].keys():
                face.add(name)
                chars |= pieces[name]["chars"].keys()
                grown = True
                break
    return pieces, face


_DESCRIPTOR_KEYS = ("FontName", "FontFamily", "FontWeight", "FontStretch", "Flags", "ItalicAngle",
                    "Ascent", "Descent", "CapHeight", "StemV")


def _descriptor_identity(doc, xref: int) -> tuple | None:
    """What a Type3 piece's font descriptor says about its face, or None without one."""
    if doc.xref_get_key(xref, "FontDescriptor")[0] not in ("xref", "dict"):
        return None
    values = []
    for key in _DESCRIPTOR_KEYS:
        # Read through an indirect reference or an inline dictionary alike.
        kind, value = doc.xref_get_key(xref, f"FontDescriptor/{key}")
        if key == "FontName" and kind == "name":
            value = re.sub(r"^/?[A-Z]{6}\+", "", value.lstrip("/"))  # subset tags differ per piece
        values.append(value if kind != "null" else None)
    return tuple(values)


def _type3_face_letters(pg, pieces: dict[str, dict], face: set[str], wanted: list[str]) -> dict:
    """Borrow ``wanted`` glyphs from other pieces of a Type3 face, binding them on this page."""
    out = {}
    pdf = pymupdf._as_pdf_document(pg.parent)
    for ch in wanted:
        name = next((n for n in face if ch in pieces[n]["chars"]), None)
        if name is None:
            continue
        piece = pieces[name]
        info = next((f for f in pg.get_fonts(full=True) if f[0] == piece["xref"]), None)
        if info is None:
            res = mupdf.pdf_page_resources(pymupdf._as_pdf_page(pg.this))
            fonts_dict = res.pdf_dict_gets("Font")
            if not fonts_dict.m_internal:
                continue
            taken = {f[4] for f in pg.get_fonts(full=True)}
            alias = next(a for a in (f"F{piece['xref']}", *(f"PatchT3x{i}" for i in range(1000))) if a not in taken)
            fonts_dict.pdf_dict_puts(alias, mupdf.pdf_new_indirect(pdf, piece["xref"], 0))
            info = next((f for f in pg.get_fonts(full=True) if f[0] == piece["xref"]), None)
            if info is None:
                continue
        font = _Font.load(pg, info)
        code = font.codes(ch, []).get(ch, piece["chars"][ch])
        out[ch] = _Letter(font, code, font.family)
    return out


def _identify_face(pg, face: set[str], size: float) -> tuple[str | None, int, str, str, str]:
    """Find the source face of printed glyphs: (path, number, name, source).

    ``face`` names the PDF fonts that draw the face at ``size``. The path is
    None when no installed or free face agrees closely enough.
    """
    from . import font_catalog

    source = pg.parent
    # The edited line is already erased in memory: read glyphs from the file as saved.
    original = None
    if source.name and os.path.isfile(source.name):
        try:
            original = pymupdf.open(source.name)
            if original.page_count != source.page_count:
                original.close()
                original = None
        except (RuntimeError, ValueError):
            original = None
    doc = original or source
    prints = {}
    try:
        # The edited page first, then the nearest few: a long document is not read through.
        nearest = sorted(range(doc.page_count), key=lambda n: (abs(n - pg.number), n))[:8]
        for number in nearest:
            if len(prints) >= 24:
                break
            page = doc[number]
            chars = [(chr(c[0]), c[2], span["size"], c[3]) for span in page.get_texttrace()
                     if span["font"] in face and abs(span["size"] - size) <= .06 * size
                     for c in span["chars"] if chr(c[0]) in font_catalog.SAMPLE and chr(c[0]) not in prints]
            prints.update(font_catalog.page_prints(page, chars))
    finally:
        if original is not None:
            original.close()
    if len(prints) < 4:
        return None, 0, "", "", ""
    ranked = font_catalog.identify(prints, names=frozenset(face))
    floor = max(font_catalog.MATCH, ranked[0].score - font_catalog.NEAR) if ranked else 1.
    close = [m for m in ranked if m.score >= floor]
    # The PDF names a known free family ("Dokdo-Regular"): only that family is the source
    # face, however alike another one looks ("East Sea Dokdo").
    from .fonts import _family_and_weight

    families = {_family_and_weight(e["family"])[0] for e in font_catalog.catalog()}
    named = [_family_and_weight(n) for n in face if _family_and_weight(n)[0] in families]
    if named:
        # ...and only in the weight it names ("Gaegu-Regular" is not Gaegu Bold).
        close = [m for m in close
                 if any(_family_and_weight(m.family)[0] == fam and (not weight or not m.weight
                                                                    or abs(m.weight - weight) < 100)
                        for fam, weight in named)]
    if not close:
        return None, 0, ranked[0].family if ranked else "", "similar", ""
    # An installed face saves a download only when it is practically as good as the best match.
    tie = [m for m in close if m.source == "installed" and m.score >= close[0].score - .02]
    for match in [*tie, *(m for m in close if m not in tie)]:
        if match.source == "installed":
            return match.path, match.number, match.family, "installed", ""
        try:
            fresh = not font_catalog.cached_path(match.entry).is_file()
            path = str(font_catalog.acquire(match.entry))
        except Exception:  # noqa: BLE001 - offline or blocked: try the next close face
            continue
        if fresh:
            # Fetched only now: this line was laid out without it. Drawn with stand-ins
            # this time; a redraw (the app draws again when a face arrives) uses it.
            return None, 0, match.family, "fetched", ""
        return path, 0, match.family, "downloaded", ""
    return None, 0, close[0].family, "unavailable", font_catalog.cached_path(close[0].entry).name


def _write_style_run(pg, plan, source_word, picked, spans, ordered_glyphs, word_picked_indices, force_alpha):
    """Encode a run in its source row's face, paint and vertical em."""
    doc = pg.parent

    source_index = next((i for i, w in enumerate(plan.removed_words) if w is source_word), 0)
    first_w_indices = word_picked_indices.get(source_index) or [0]
    target_font = plan.removed_words[source_index].font
    anchor_idx = next(
        (i for i in first_w_indices if picked[i][1]["font"] == target_font),
        first_w_indices[0],
    )
    anchor_char, anchor_span = picked[anchor_idx]
    anchor_glyph = ordered_glyphs[anchor_idx]
    anchor_font = anchor_glyph.font

    # Resolve replacement characters: original embedded font first, fallback chain for missing.
    new_chars = "".join(
        dict.fromkeys(ch for pw in plan.placements if pw.is_replacement for ch in pw.text)
    )
    chosen_new: dict[tuple[str, str], _Letter] = {}
    numeric_style = False
    if new_chars:
        family = fields.fix_mojibake(anchor_font.family)
        observed = [(c[0], c[1]) for s in spans if s["font"] == anchor_font.family for c in s["chars"]]
        known = {
            chr(c[0]): g.code
            for (c, _), g in zip(picked, ordered_glyphs)
            if g.font.xref == anchor_font.xref and c[1] > 0 and _unicode_glyph(g.font, c[0], g.code)
        }
        codes = {ch: known[ch] for ch in new_chars if ch in known}
        codes.update(anchor_font.codes("".join(ch for ch in new_chars if ch not in codes), observed))
        if len(codes) < len(new_chars) and anchor_font.identity_gid and not anchor_font.desc.m_internal.to_unicode:
            for sibling in doc:
                same_family = {
                    f[0]
                    for f in sibling.get_fonts()
                    if re.sub(r"^[A-Z]{6}\+", "", f[3]) == anchor_font.family
                }
                if sibling.number != pg.number and same_family == {anchor_font.xref}:
                    observed.extend(
                        (c[0], c[1])
                        for s in sibling.get_texttrace()
                        if s["font"] == anchor_font.family
                        for c in s["chars"]
                    )
            codes.update(anchor_font.codes("".join(ch for ch in new_chars if ch not in codes), observed))
        mapping: dict[str, _Letter] = {
            ch: _Letter(anchor_font, code, family) for ch, code in codes.items()
        }
        sibling_samples = {}
        if anchor_font.kind == "Type3":
            # A character the edited words already print keeps that very glyph, whatever
            # piece of the face holds it; the rules below are for borrowing new ones.
            for (char, style), glyph in zip(picked, ordered_glyphs):
                ch = chr(char[0])
                if (ch in new_chars and ch not in mapping and glyph.font.kind == "Type3"
                        and abs(style["size"] - anchor_span["size"]) <= .01
                        and _unicode_glyph(glyph.font, char[0], glyph.code)):
                    mapping[ch] = _Letter(glyph.font, glyph.code, glyph.font.family)
            anchor_id = _descriptor_identity(pg.parent, anchor_font.xref)
            for (char, style), glyph in zip(picked, ordered_glyphs):
                ch = chr(char[0])
                if (glyph.font.kind == "Type3" and glyph.font.name != anchor_font.name
                        and all(anchor_span[k] == style[k] for k in ("size", "flags", "color", "dir", "opacity", "type"))
                        # A piece whose descriptor names another face lends nothing.
                        and (anchor_id is None
                             or _descriptor_identity(pg.parent, glyph.font.xref) in (None, anchor_id))
                        and _unicode_glyph(glyph.font, char[0], glyph.code)):
                    sibling_samples.setdefault(glyph.font.name, (glyph.font, {}))[1][ch] = glyph.code
                    if ch in new_chars:
                        mapping.setdefault(ch, _Letter(glyph.font, glyph.code, glyph.font.family))
        face_fonts = {anchor_font.family}
        if anchor_font.kind == "Type3":
            known = {anchor_font.family, *(f.family for f, _ in sibling_samples.values())}
            pieces, face = _type3_face(pg, anchor_font, anchor_span, known)
            if any(ch not in mapping for ch in new_chars):
                mapping.update(_type3_face_letters(pg, pieces, face, [ch for ch in new_chars if ch not in mapping]))
            face_fonts |= face
        missing = [ch for ch in new_chars if ch not in mapping]
        recognised = recognised_file = ""

        def _anchor_ink():
            samples = {
                chr(c[0]): g.code
                for (c, _), g in zip(picked, ordered_glyphs)
                if g.font.name == anchor_font.name and not chr(c[0]).isspace()
            }
            ink = _source_ink(anchor_font, dict(list(samples.items())[:12]))
            for other_font, examples in sibling_samples.values():
                ink.update(_source_ink(other_font, examples))
            return ink

        if missing and not fonts.resolve(family, "sans").exact:
            source_face = _identify_face(pg, face_fonts, anchor_span["size"])
            if source_face[0]:
                try:
                    found = _fallback_install(pg, family, "sans", _anchor_ink(), missing,
                                              anchor_font.declared_weight, only=source_face[:2], partial=True)
                    # The line was laid out with the stand-ins' widths: a wider source face
                    # would run into the next word, so it is used only where it fits them.
                    ink = _anchor_ink()
                    planned = _fallback_measure_em(family, _class_from_ink(anchor_font, ink), ink,
                                                   list(found), anchor_font.declared_weight)
                    found = {ch: letter for ch, letter in found.items()
                             if letter.font.width(letter.code) / 1000. <= planned.get(ch, 0.) + .01}
                    mapping.update({ch: replace(letter, family=source_face[2], exact=True)
                                    for ch, letter in found.items()})
                except _FontEncodingError:
                    pass
            elif source_face[3] == "unavailable":
                recognised, recognised_file = source_face[2], source_face[4]
            missing = [ch for ch in new_chars if ch not in mapping]
        if missing:
            ink = _anchor_ink()
            stand_ins = _fallback_install(pg, family, _class_from_ink(anchor_font, ink), ink, missing,
                                          anchor_font.declared_weight)
            mapping.update({ch: replace(letter, source=recognised, source_file=recognised_file)
                            if recognised and not letter.exact else letter
                            for ch, letter in stand_ins.items()})
            digits = [metric for ch, metric in ink.items() if ch.isdecimal()]
            numeric_style = bool(digits) and not any(ch.isalpha() for ch in ink)
            if numeric_style:
                cap = median(v.bottom-v.top for v in digits)
                base = median(v.bottom for v in digits)
                for ch in missing:
                    if ch.isupper() or ch in "bdfhklt":
                        letter = mapping[ch]
                        glyph = _source_ink(letter.font, {ch: letter.code}).get(ch)
                        if glyph:
                            fit = letter.fit
                            height = (cap-fit.stroke)/(glyph.bottom-glyph.top)
                            mapping[ch] = replace(letter, fit=replace(fit, y=height,
                                down=base-height*glyph.bottom-fit.stroke/2))
        for ch, letter in mapping.items():
            chosen_new[anchor_font.name, ch] = letter

    # Resolve a space glyph (prefer original embedded font, else installed fallback, else Type1 Helvetica).
    space_letter: _Letter | None = None
    observed_all = [(c[0], c[1]) for s in spans if s["font"] == anchor_font.family for c in s["chars"]]
    sp_codes = anchor_font.codes(" ", observed_all)
    if " " in sp_codes:
        space_letter = _Letter(anchor_font, sp_codes[" "], anchor_font.family)
    else:
        for letter in chosen_new.values():
            if letter.font.name != anchor_font.name:
                sc = letter.font.codes(" ", [])
                if " " in sc:
                    space_letter = _Letter(letter.font, sc[" "], letter.family)
                    break
    if space_letter is None and len(plan.placements) > 1:
        pg.insert_font(fontname="helv")
        helv_info = next((f for f in pg.get_fonts() if f[4] == "helv"), None)
        if helv_info is not None:
            hf = _Font.load(pg, helv_info)
            hc = hf.codes(" ", [])
            if " " in hc:
                space_letter = _Letter(hf, hc[" "], "Helvetica")

    fitted_stems = numeric_style and plan.authored_rows and plan.scale_x < .8
    if fitted_stems:
        from .native_edit import _condensed_letters
        chosen_new = _condensed_letters(pg, picked, ordered_glyphs, chosen_new, plan.scale_x)
    stream = _build_native_replacement_stream(
        pg,
        plan,
        picked,
        spans,
        ordered_glyphs,
        word_picked_indices,
        chosen_new,
        anchor_glyph,
        anchor_char,
        anchor_span,
        space_letter=space_letter,
        force_alpha_gs=force_alpha, fitted_stems=fitted_stems,
    )

    return stream, chosen_new, anchor_font, anchor_span


def apply_plan(
    doc: pymupdf.Document,
    plan: Plan,
    *,
    mode: str = NATIVE_MODE_NAME,
    fallback_layout: Plan | None = None,
) -> dict[str, Any]:
    """Apply a native-text reflow ``Plan`` to ``doc`` in place (call ``save_incremental`` afterwards)."""
    if not plan.ok:
        raise ValueError(f"no_room: {plan.suggestion}")
    if not 1 <= plan.page_number <= len(doc):
        raise ValueError("page number outside document")

    pg = doc[plan.page_number - 1]
    rotation = pg.rotation
    pg.set_rotation(0)
    try:
        from . import native_edit

        contents = doc.xref_get_key(pg.xref, "Contents")[1]
        resources = doc.xref_get_key(pg.xref, "Resources")[1]
        picked, spans, word_picked_indices = _collect_picked_for_removal(pg, plan)
        if plan.block_shift:
            return _translate_block(pg, plan, picked)
        try:
            data, ordered_glyphs, shows, removed, invocation = _remove_native_glyphs(pg, picked)
            placement = invocation[2] if invocation else pymupdf.Identity
            slot, show_edits = _split_replacement(pg, shows, removed, ordered_glyphs, picked, placement)
        except (ValueError, KeyError, RuntimeError, IndexError):
            if fallback_layout is not None:
                # Fill-and-clip text can expose two extraction runs for one
                # paint. Rewrite the planned line together on this fallback.
                picked, spans, word_picked_indices = _collect_picked_for_removal(pg, fallback_layout)
                plan = fallback_layout
            return _fallback_plan(pg, plan, picked, spans, word_picked_indices)
        form_xref = None

        stripped_data = slot.splice(data, show_edits, b"", placement)

        # Verify removal integrity on untouched glyphs BEFORE inserting replacement text.
        if invocation is None:
            orig_stream_xref = overlay.new_stream_object(
                doc, "<<>>", b"q\n" + stripped_data + b"\nQ\n", compress=True
            )
            pg.set_contents(orig_stream_xref)
        else:
            from .native_edit import _replace_invocation
            path, form_resources, form_matrix = invocation
            page_data, form_xref = _replace_invocation(pg, path, stripped_data)
            pg.set_contents(overlay.new_stream_object(doc, "<<>>", page_data, compress=True))
        _check_removal(pg, spans, picked, ordered_glyphs)
        stripped = native_edit._InkProof(pg)

        _local_resources(pg)

        # A display block can contain a small coloured kicker above a large
        # title. Each row owns its font and paint even when all text changes.
        streams = []
        chosen_new = {}
        runs = (groupby(plan.placements, lambda p: id(p.source_word)) if plan.authored_rows and plan.placements
                else [(None, plan.placements)])
        for _, group in runs:
            placements = list(group)
            source = next((p.source_word for p in placements if p.is_replacement), plan.removed_words[0])
            tracking = plan.tracking
            if plan.authored_rows and source is not None and tracking:
                tracking = FontMetrics.from_page(pg, [source]).tracking
            run = replace(plan, placements=placements, tracking=tracking)
            stream, mapping, anchor_font, anchor_span = _write_style_run(
                pg, run, source, picked, spans, ordered_glyphs, word_picked_indices, slot.force_alpha)
            streams.append(stream)
            chosen_new.update(mapping)
        repl_stream = b"\n".join(streams)

        if invocation:
            # Keep the Form's private bindings. Add only resources created for
            # the replacement, retaining exact source font objects on every page.
            local = mupdf.pdf_copy_dict(form_resources)
            page_resources = mupdf.pdf_page_resources(pymupdf._as_pdf_page(pg.this))
            for category in ("Font", "ExtGState"):
                used = local.pdf_dict_gets(category)
                merged = mupdf.pdf_copy_dict(used) if used.m_internal else local.pdf_dict_puts_dict(category, 1)
                added = page_resources.pdf_dict_gets(category)
                for n in range(added.pdf_dict_len()):
                    key = added.pdf_dict_get_key(n)
                    if not merged.pdf_dict_get(key).m_internal:
                        merged.pdf_dict_put(key, added.pdf_dict_get_val(n))
                local.pdf_dict_puts(category, merged)
            leaf = mupdf.pdf_new_indirect(pymupdf._as_pdf_document(doc), form_xref, 0)
            leaf.pdf_dict_puts("Resources", local)
        combined = slot.splice(data, show_edits, repl_stream, form_matrix if invocation else pymupdf.Identity)
        if form_xref is None:
            pg.set_contents(overlay.new_stream_object(doc, "<<>>", b"q\n" + combined + b"\nQ", compress=True))
        else:
            doc.update_stream(form_xref, combined, compress=True)
        try:
            _verify_replacement_ink(pg, stripped, plan)
        except native_edit.EditNotApplied:
            # A ToUnicode entry and even a declared glyph bounding box can
            # survive subsetting without a painted outline. Retry from the
            # source invocation and subject the installed face to the same check.
            doc.xref_set_key(pg.xref, "Contents", contents)
            doc.xref_set_key(pg.xref, "Resources", resources)
            return _fallback_plan(pg, plan, picked, spans, word_picked_indices)
    finally:
        pg.set_rotation(rotation)

    provenance.write_log(
        doc, [provenance.log_entry(page=plan.page_number, rect=plan.affected_rect, mode=mode)]
    )

    added = [t for (name, _), t in chosen_new.items() if t.font.name != name]
    all_letters = list(chosen_new.values())
    main = next(iter(added or all_letters), _Letter(anchor_font, 0, anchor_span["font"]))
    resources = list(
        dict.fromkeys([*(g.font.name for g in ordered_glyphs), *(t.font.name for t in all_letters)])
    )
    return {
        "page": plan.page_number,
        "status": plan.status,
        "strategy": "installed" if added else "reuse",
        "font": main.family,
        "font_exact": all(t.exact for t in all_letters) if all_letters else True,
        **_font_notes(anchor_font, chosen_new),
        "resource": main.font.name,
        "resources": resources,
        "scale_x": plan.scale_x,
        "scale": round(plan.scale_x * 100.0, 2),
        "wrapped_lines": plan.wrapped_lines,
        "pulled_left": plan.pulled_left,
        "removed": len(ordered_glyphs),
        "placed": len(plan.placements),
        # Where each word was planned (page space), for the saved-revision check.
        "placed_words": placed_words(plan),
        "overflow": False,
        "extra_width_pt": 0.0,
        "suggestion": "",
        "right_bound_kind": plan.right_bound_kind,
        "affected_rect": list(plan.affected_rect),
    }


def _font_notes(anchor_font, chosen_new) -> dict:
    """Characters drawn in a stand-in face, and faces fetched to draw new ones."""
    from . import font_catalog

    stand_in = "".join(sorted({ch for (_, ch), t in chosen_new.items() if not t.exact and not ch.isspace()}))
    found = sorted({t.family for (name, _), t in chosen_new.items()
                    if t.exact and t.font.name != name and t.font.kind != "Type3" and t.family != anchor_font.family})
    notes: dict[str, Any] = {}
    if stand_in:
        notes["stand_in_chars"] = stand_in
        notes["stand_in_font"] = font_catalog.display_name(
            next(t.family for (_, ch), t in chosen_new.items() if ch in stand_in))
        if owner := font_catalog.commercial(anchor_font.family):
            notes["source_font"], notes["source_font_provider"] = owner
        elif source := next((t for t in chosen_new.values() if t.source), None):
            notes["source_font"] = source.source
            if source.source_file:
                notes["source_file"] = source.source_file
    if found:
        notes["found_fonts"] = sorted({font_catalog.display_name(name) for name in found})
    return notes


def merge_font_notes(reports) -> dict:
    notes: dict[str, Any] = {}
    for report in reports:
        if not isinstance(report, dict):
            continue
        if report.get("stand_in_chars"):
            notes["stand_in_chars"] = "".join(sorted(set(notes.get("stand_in_chars", "")) |
                                                     set(report["stand_in_chars"])))
            notes.setdefault("stand_in_font", report.get("stand_in_font"))
            for key in ("source_font", "source_font_provider", "source_file"):
                if report.get(key):
                    notes.setdefault(key, report[key])
        if report.get("found_fonts"):
            notes["found_fonts"] = sorted(set(notes.get("found_fonts", [])) | set(report["found_fonts"]))
    return notes


def verify_reflow(
    before: pymupdf.DisplayList,
    page: pymupdf.Page,
    report: dict[str, Any],
    new_text: str,
    *,
    allow_identity: bool = False,
    refresh_images: bool = False,
) -> bool:
    """Verify a reflow edit's readback and local render against ``before`` (post-SWEEP hook)."""
    if report.get("status") == "no_room":
        return False
    raw_rect = report.get("affected_rect") or report.get("rect")
    if not raw_rect:
        return True
    area = pymupdf.Rect(raw_rect)
    tokens = [tok for tok in new_text.split() if tok]
    if tokens:
        expanded = area + (-4.0, -4.0, 4.0, 4.0)
        words = [w for w in page.get_text("words") if pymupdf.Rect(w[:4]).intersects(expanded)]
        joined = "".join(w[4] for w in words)
        compact = "".join(tokens)
        if compact not in joined:
            from .native_edit import EditNotApplied

            raise EditNotApplied("reflowed replacement text could not be read back in affected region")
    clip = (area * page.rotation_matrix) & page.rect
    if clip.is_empty:
        return True
    scale = min(2.0, 2048.0 / max(clip.width, clip.height, 1.0))
    params = dict(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, clip=clip, alpha=False)
    previous = before.get_pixmap(**params).samples
    if previous == page.get_pixmap(**params).samples:
        if refresh_images:
            pymupdf.TOOLS.store_shrink(100)
            if previous != page.get_pixmap(**params).samples:
                return True
        if not allow_identity:
            from .native_edit import EditNotApplied

            raise EditNotApplied("the reflowed region rendered identically")
        return False
    return True


def _fit_word_on_baseline(page, plan, words, start, end, text, clips, min_scale, *,
                          move_line=True, min_font_scale=1.):
    """Use clear space on either side when a clipped or right-aligned word grows."""
    group = words[start:end]
    anchor = group[0]
    box = _union(w.rect for w in group)
    frame = plan.to_reading
    bounds = page_box(page) * frame
    lines = extract_page_lines(page, reading_dir=plan.reading_dir)[0]
    rules, _ = _extract_vector_rules(page, frame, (bounds.width, bounds.height))
    width = FontMetrics.from_page(page, group).measure(text)
    if width <= 0:
        return None

    # First keep every neighbour stationary. Only a whole right-aligned line
    # can use the spare left margin when the preceding words are in the way.
    for moves_line in ((False, True) if move_line else (False,)):
        removed = words if moves_line else group
        old = _union(w.rect for w in removed)
        selected = {w.unrot_rect for w in removed}
        left = max([bounds.x0, *(r.x0 for r in clips)])
        right = min([bounds.x1, *(r.x1 for r in clips)])
        for w in (w for line in lines for w in line):
            if w.unrot_rect in selected or w.y0 >= old.y1 or w.y1 <= old.y0:
                continue
            if w.x1 <= old.x0 + .01:
                left = max(left, min(old.x0, w.x1 + .2*anchor.size))
            elif w.x0 >= old.x1 - .01:
                right = min(right, max(old.x1, w.x0 - .2*anchor.size))
            else:
                right = left
                break
        for x, top, bottom in rules:
            if bottom > old.y0 and top < old.y1:
                if x <= old.x0:
                    left = max(left, min(old.x0, x + 1))
                elif x >= old.x1:
                    right = min(right, max(old.x1, x - 1))
        room = right-left - (old.width-box.width)
        if room < width*min_scale*min_font_scale:
            continue
        font_scale = min(1., room/(width*min_scale))
        scale = min(1., room/(width*font_scale))
        delta = width*scale*font_scale - box.width
        shift = min(0., right-old.x1-delta)
        # Keep the replacement anchored in the user's selection.
        dest = pymupdf.Rect(box.x0+shift, anchor.baseline+(box.y0-anchor.baseline)*font_scale,
                            box.x1+shift+delta, anchor.baseline+(box.y1-anchor.baseline)*font_scale)
        swept = old | (old + (shift, 0, shift+delta, 0))
        if not dest.intersects(box) or swept.x0 < left-.01:
            continue
        if any(swept.intersects(pymupdf.Rect(r)*frame) and not old.intersects(pymupdf.Rect(r)*frame)
               for event, r in page.get_bboxlog() if event in ("fill-image", "fill-path", "stroke-path", "fill-shade")):
            continue
        placed = [PlacedWord(text, plan.target_line_index, dest.x0, dest.x1, dest.y0, dest.y1, anchor.baseline,
                             tuple(dest*plan.from_reading), scale, True, anchor, anchor.font,
                             anchor.size*font_scale, anchor.color)]
        if moves_line:
            for i, word in enumerate(words):
                if start <= i < end:
                    continue
                dx = shift if i < start else shift+delta
                dst = pymupdf.Rect(word.rect) + (dx, 0, dx, 0)
                placed.append(PlacedWord(word.text, plan.target_line_index, dst.x0, dst.x1, dst.y0, dst.y1,
                                         word.baseline, tuple(dst*plan.from_reading), 1., False, word,
                                         word.font, word.size, word.color))
        return replace(plan, status="condensed" if scale < 1 else "ok", new_text=text, placements=placed,
                       removed_words=removed, affected_lines=[plan.target_line_index], wrapped_lines=0,
                       pulled_left=False, scale_x=scale, overflow_pt=0., suggestion="",
                       affected_rect=tuple(swept*plan.from_reading))
    return None


def _fit_block_line(page: pymupdf.Page, plan: Plan, words: list[Word], start: int, end: int,
                    text: str, right: float, min_scale: float, font_scale: float = 1.) -> Plan | None:
    """Share compression across the selected baseline when its suffix alone cannot fit."""
    anchor = words[start]
    width = FontMetrics.from_page(page, words[start:end]).measure(text)
    selected = _union(w.rect for w in words[start:end])
    delta = width - selected.width
    left = words[0].x0
    scale = min(1., (right-left) / max(.01, words[-1].x1-left+delta) / font_scale)
    if scale < min_scale or width <= 0:
        return None
    placements = []
    for i, word in enumerate(words):
        if start < i < end:
            continue
        factor = scale * font_scale
        x = left + (word.x0-left + (delta if i >= end else 0.))*factor
        dest = pymupdf.Rect(x, word.baseline+(word.y0-word.baseline)*font_scale,
                           x+(width if i == start else word.width)*factor,
                           word.baseline+(word.y1-word.baseline)*font_scale)
        if i == start and not dest.intersects(selected):
            return None
        placements.append(PlacedWord(text if i == start else word.text, plan.target_line_index,
                                     dest.x0, dest.x1, dest.y0, dest.y1, word.baseline,
                                     tuple(dest*plan.from_reading), scale, i == start, word,
                                     word.font, word.size*font_scale, word.color))
    area = _union(w.unrot_rect for w in [*words, *placements])
    return replace(plan, placements=placements, removed_words=words, status="condensed", scale_x=scale,
                   affected_lines=[plan.target_line_index], wrapped_lines=0, overflow_pt=0.,
                   suggestion="", affected_rect=tuple(area))


def edit_native_document(
    doc: pymupdf.Document,
    page: int,
    rect,
    new_text: str,
    *,
    align: str = "auto",
    min_scale_x: float = MIN_HORIZONTAL_SCALE,
    within_block: bool = False,
) -> dict[str, Any]:
    """Plan and apply native-text reflow for ``rect`` on 1-based ``page`` of ``doc``.

    If there is no room even at ``min_scale_x``, returns a ``status="no_room"``
    report with ``suggestion`` and leaves ``doc`` unmodified.
    """
    with fonts.drawing():
        return _edit_native_document(doc, page, rect, new_text, align=align, min_scale_x=min_scale_x,
                                     within_block=within_block)


def _edit_native_document(doc, page, rect, new_text, *, align, min_scale_x, within_block):
    if not 1 <= page <= len(doc):
        raise ValueError("page number outside document")
    pg = doc[page - 1]
    line_words, start, end = extract_line_words(pg, rect)
    paragraph = None
    direction = _reading_direction(next(s["dir"] for s in pg.get_texttrace()
                                    if s["seqno"] == line_words[start].chars[0]["seqno"]))
    if within_block:
        # Baseline grouping can cross columns or continue into the next form
        # field. Use the same paragraph membership as the block editor.
        selected = {w.unrot_rect for w in line_words[start:end]}
        frame = _paragraphs(pg, direction)
        blocks = frame[0]
        for block in blocks:
            for line in block.lines:
                hits = [i for i, word in enumerate(line) if word.unrot_rect in selected]
                if len(hits) == len(selected):
                    paragraph, line_words, start, end = block, line, hits[0], hits[-1]+1
                    break
            if paragraph is not None:
                break
        if paragraph is None:
            raise ValueError("selection crosses a paragraph boundary")
    # The clickable PDF run can be a substring of a geometrically joined word.
    # Carry the original edge characters through the reflow of that token.
    selection = pymupdf.Rect(rect)
    def selected_offsets(word):
        boxes = [pymupdf.Rect(c["bbox_unrot"]) for c in word.chars]
        return [i for i, box in enumerate(boxes) if (box.tl + box.br) * .5 in selection]
    first, last = line_words[start], line_words[end-1]
    left, right = selected_offsets(first), selected_offsets(last)
    prefix, suffix = first.text[:left[0]] if left else "", last.text[right[-1]+1:] if right else ""
    if "\ufffd" in prefix + suffix:
        # A broken CID font can produce one joined trace word containing
        # readable and undecodable runs. Isolate the clicked substring.
        if first is not last or not left:
            raise ValueError("selection crosses unreadable glyphs")
        chars = first.chars[left[0]:left[-1]+1]
        trimmed = _union(c["bbox_unrot"] for c in chars)
        line_words = list(line_words)
        line_words[start] = replace(first, chars=chars, text=first.text[left[0]:left[-1]+1],
                                    rect=tuple(trimmed * _reading_frame(pg, direction)[1]),
                                    unrot_rect=tuple(trimmed))
        if paragraph is not None:
            idx = next(i for i, b in enumerate(frame[0]) if b is paragraph)
            paragraph = replace(paragraph, lines=[line_words if first in line else line for line in paragraph.lines])
            frame[0][idx] = paragraph
        prefix = suffix = ""
    replacement = prefix + new_text + suffix
    plan = plan_line_reflow(pg, line_words, start, end, replacement, min_scale_x=min_scale_x,
                            paragraph=paragraph)
    if within_block:
        plan.scale_floor = .8
    # Office exports often clip a right-aligned label at the cell edge.
    # A width that fits the logical page can still lose trailing glyphs there.
    original = _union(w.unrot_rect for w in line_words[start:end])
    limits = [pymupdf.Rect(d["scissor"]) * plan.to_reading for d in pg.get_drawings(extended=True)
              if d["type"] == "clip" and d.get("scissor") and pymupdf.Rect(d["scissor"]).contains(original)]
    bounded_cell = paragraph is not None and any(r.height < paragraph.box.height + paragraph.leading for r in limits)
    pinned_line = False
    if paragraph is not None and len(paragraph.lines) == 1:
        anchor = line_words[start]
        below = [b for b in frame[0] if b.box.y0 >= paragraph.box.y1
                 and b.box.x0 < paragraph.box.x1 and b.box.x1 > paragraph.box.x0]
        next_block = min(below, key=lambda b: b.box.y0, default=None)
        hanging_item = (next_block is not None and 0 < next_block.box.x0-paragraph.box.x0 < 1.5*anchor.size
                        and re.fullmatch(r"[(]?(?:\d+|[가-힣A-Za-z])[.)]", line_words[0].text))
        pinned_line = (bounded_cell or paragraph.text.startswith(("■", "□", "☞", "※"))
                       or (next_block is not None and anchor.size > 1.2*next_block.lines[0][0].size)
                       or hanging_item
                       or any(event == "fill-image" and pymupdf.Rect(r).contains(original)
                              for event, r in pg.get_bboxlog()))
    clip_right = min((r.x1 for r in limits), default=math.inf)
    beyond_clip = any(p.x1 > clip_right + .01 for p in plan.placements)
    same_length = len(replacement) == sum(len(w.text) for w in line_words[start:end])
    fallback_layout = None
    if (same_length or not plan.ok or beyond_clip) and replacement and not any(c.isspace() for c in replacement):
        if within_block:
            # A trace box measures advance, not painted sidebearings. Allow
            # a quarter point at either end before displacing a neighbour.
            bounds = ((original * plan.to_reading) + (-.25, 0, .25, 0) if same_length
                      else pymupdf.Rect(paragraph.box))
            if not same_length and end == len(line_words):
                bounds.x1 = max(bounds.x1, plan.right_margin)
            limits.append(bounds)
        local = _fit_word_on_baseline(pg, plan, line_words, start, end, replacement, limits,
                                      .8 if within_block and same_length else min_scale_x,
                                      move_line=not within_block, min_font_scale=.9 if within_block and same_length else 1.)
        if local is not None:
            if plan.ok and not beyond_clip:
                fallback_layout = plan
            plan = local
        elif within_block and not same_length and (not plan.ok or beyond_clip) and pinned_line:
            # Prefer to keep a standalone header, cell prompt or footer on
            # its original baseline. All its words share the available width.
            for factor in (1., .975, .95, .925, .90):
                fitted = _fit_block_line(pg, plan, line_words, start, end, replacement,
                                         min(plan.right_margin, clip_right), .7 if factor == 1. else .8, factor)
                if fitted is not None:
                    plan = fitted
                    break
    if within_block and plan.ok and any(p.x1 > clip_right + .01 for p in plan.placements):
        plan = replace(plan, status="no_room", suggestion="Shorten the text to fit its clipping boundary.")
    if paragraph is not None and not same_length and (not plan.ok or
            (len(paragraph.lines) > 1 and plan.scale_x < 1. and not bounded_cell)):
        # Keep the clicked word's origin and the preceding words when trying
        # additional baselines. The column layout checks every lower block.
        line_index = next(i for i, line in enumerate(paragraph.lines) if line_words[0] is line[0])
        change = (plan, line_index, start, end, replacement)
        return _apply_block_edits(pg, [frame], {id(paragraph): replacement}, "auto", "word", change)
    if not plan.ok:
        return {
            "page": page,
            "status": plan.status,
            "overflow": True,
            "extra_width_pt": plan.overflow_pt,
            "scale_x": plan.scale_x,
            "max_chars": plan.max_chars,
            "suggestion": plan.suggestion,
            "right_bound_kind": plan.right_bound_kind,
            "wrapped_lines": plan.wrapped_lines,
            "pulled_left": False,
        }
    rep = apply_plan(doc, plan, fallback_layout=fallback_layout)
    rep["align"] = align
    return rep


@dataclass
class _Paragraph:
    lines: list[list[Word]]
    text: str
    box: pymupdf.Rect
    leading: float
    alignment: str
    right: float
    metric_padding: tuple[float, float]


def _union(rects) -> pymupdf.Rect:
    result = pymupdf.Rect()
    for rect in rects:
        result |= pymupdf.Rect(rect)
    return result


def _continues_across_blocks(group: list[list[Word]], line: list[Word], dy: float) -> bool:
    """Identify a wrapped baseline when the PDF assigns it a new block."""
    last = group[-1]
    prev, curr = last[0], line[0]
    em = prev.size
    # Skia can assign a different Type3 subset to every line.
    if (prev.font.split(" (")[0] != curr.font.split(" (")[0] or prev.color != curr.color
            or not .9 * em <= curr.size <= 1.1 * em or not .85 * em < dy <= 2.35 * em):
        return False
    if dy > 1.85 * em:
        # Double-spaced Hancom prose may use one PDF block per line. At this
        # leading, require a common column and a continuation of prose to
        # avoid joining adjacent form prompts or consecutive list entries.
        hanging = len(group) == 1 and re.match(r"^\d+[.)]", prev.text) and 0 < curr.x0-prev.x0 <= 1.5*em
        if (max(len(last), len(line)) < 2 or (abs(prev.x0-curr.x0) > .5*em and not hanging)
                or last[-1].text.endswith((".", "!", "?", "】", "]", ":"))
                or re.match(r"^(?:\(?[【\[■□•※-]|\d+[.)])", curr.text)):
            return False
    if len(group) > 1 and abs(dy - (prev.baseline - group[-2][0].baseline)) > .3 * em:
        return False
    indent = (1.5 if len(group) == 1 else .4) * em
    right = max(line[-1].x1, group[0][-1].x1)
    slack = max(2 * em, .20 * (right - curr.x0))
    return (abs(prev.x0 - curr.x0) <= indent and last[-1].x1 - prev.x0 >= 4 * em * prev.hscale
            and right - last[-1].x1 <= slack)


def _paragraphs(page: pymupdf.Page, reading_dir):
    """Group visual lines within a column, including one-block-per-line exports."""
    lines, direction, forward, inverse, size = extract_page_lines(page, reading_dir=reading_dir)
    vertical, horizontal = _extract_vector_rules(page, forward, size)
    raw = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    def line_box(line):
        if not direction[0] or not direction[1]:
            return pymupdf.Rect(line["bbox"]) * forward
        return (pymupdf.recover_line_quad(line) * forward).rect

    source = [(b["number"], line_box(line),
               (pymupdf.Point(line["spans"][0]["origin"]) * forward).y)
              for b in raw["blocks"] for line in b.get("lines", []) if line["spans"] and _reading_direction(line["dir"]) == direction]
    # A narrow gutter may put two source lines in one trace row. Keep their
    # columns separate before looking for a continuation on the next baseline.
    segments = []
    for line in lines:
        start = 0
        for i in range(1, len(line)):
            left, right = line[i-1], line[i]
            if right.x0 - left.x1 <= 1.5 * left.size:
                continue
            if any(abs(base-left.baseline) < .3 * left.size and left.x1 - 1 <= r.x1 < right.x0
                   for _, r, base in source):
                segments.append(line[start:i])
                start = i
        segments.append(line[start:])
    lines = segments
    groups, metrics, block_numbers = [], {}, {}
    for line in lines:
        box = _union(w.rect for w in line)
        match = min((item for item in source if item[1].intersects(box)),
                    key=lambda item: (abs(item[2]-line[0].baseline), -abs(box & item[1])), default=None)
        block = match[0] if match else None
        block_numbers[id(line)] = block
        metrics[id(line)] = match[1] if match else box
        for _, group in reversed(groups):
            last = group[-1]
            dy = line[0].baseline - last[0].baseline
            same_block = block is not None and block == block_numbers[id(last)]
            if (.5 * line[0].size < dy < 2.5 * line[0].size
                    and line[0].x0 < last[-1].x1 and last[0].x0 < line[-1].x1
                    and (same_block or _continues_across_blocks(group, line, dy))
                    and not any(last[0].baseline < y < line[0].baseline and a < box.x1 and b > box.x0
                                for y, a, b in horizontal)):
                group.append(line)
                break
        else:
            groups.append((block, [line]))

    typical_leads = [(a[0].size, b[0].baseline - a[0].baseline)
                     for _, group in groups for a, b in zip(group, group[1:])]
    paragraphs = []
    for _, group in sorted(groups, key=lambda g: g[0] if g[0] is not None else math.inf):
        box = _union(w.rect for ln in group for w in ln)
        em = group[0][0].size
        leads = [b[0].baseline - a[0].baseline for a, b in zip(group, group[1:])]
        leads = leads or [dy for s, dy in typical_leads if abs(s - em) < .1]
        leading = median(leads) if leads else em * 1.25
        alignment = "left"
        if len(group) > 1 and max(ln[0].x0 for ln in group) - box.x0 > .08 * em:
            if all(abs(ln[-1].x1 - box.x1) < .08*em for ln in group):
                alignment = "right"
            elif all(abs(ln[0].x0 + ln[-1].x1 - box.x0 - box.x1) < .16*em for ln in group):
                alignment = "center"
        if (len(group) > 2 and alignment == "left" and all(len(ln) > 1 for ln in group[:-1])
                and all(abs(ln[-1].x1-box.x1) < .08*em for ln in group[:-1])):
            alignment = "justify"
        right = box.x1 if len(group) > 1 else max(box.x1, size[0] - max(4, min(box.x0, 72)))
        for x, y0, y1 in vertical:
            if x >= box.x1 and y0 < box.y1 and y1 > box.y0:
                right = min(right, x - 1)
        for ln in lines:
            if ln[0].x0 >= box.x1 and ln[0].y0 < box.y1 and ln[0].y1 > box.y0:
                right = min(right, ln[0].x0 - .5 * em)
        text = _join_lines(group)
        top = metrics[id(group[0])].y0 - box.y0
        bottom = metrics[id(group[-1])].y1 - box.y1
        box.y0 += top
        box.y1 += bottom
        paragraphs.append(_Paragraph(group, text, box, leading, alignment, max(box.x1, right), (top, bottom)))
    return paragraphs, direction, forward, inverse, size, vertical, horizontal


def _page_paragraphs(page: pymupdf.Page):
    _, visible = _visible_spans_and_chars(page)
    directions = dict.fromkeys(_reading_direction(span["dir"]) for _, span in visible if not span.get("wmode"))
    frames = [_paragraphs(page, d) for d in directions]
    ordered = [(b, frame[3]) for frame in frames for b in frame[0]]
    ordered.sort(key=lambda item: min(w.chars[0]["seqno"] for ln in item[0].lines for w in ln))
    return frames, ordered


def paragraph_targets(page: pymupdf.Page) -> list[dict]:
    _, ordered = _page_paragraphs(page)
    return [dict(rect=list(b.box * inverse * page.rotation_matrix), text=b.text) for b, inverse in ordered]


def _wrap_block(text, metrics, width, scale):
    """Wrap at spaces, preserving explicit returns and splitting oversized tokens."""
    rows = []
    for line in text.split("\n"):
        row, used = [], 0.
        for token in line.split():
            length = metrics.measure(token) * scale
            if row and used + metrics.space_width * scale + length > width + .01:
                rows.append(row)
                row, used = [], 0.
            if length > width + .01:
                part, part_width = "", 0.
                for ch in token:
                    advance = metrics.char_width(ch) * scale
                    if advance > width + .01:
                        return None
                    if part and part_width + advance > width:
                        rows.append([(part, part_width)])
                        part, part_width = "", 0.
                    part += ch
                    part_width += advance
                token, length = part, part_width
            used += (metrics.space_width * scale if row else 0.) + length
            row.append((token, length))
        rows.append(row)
    return rows


def edit_blocks_document(doc: pymupdf.Document, number: int, rect, text: str, *,
                         scope: str, fit: str = "auto") -> dict:
    """Retypeset changed paragraphs and move only obstructing blocks in the column."""
    from difflib import SequenceMatcher

    page = doc[number - 1]
    frames, ordered = _page_paragraphs(page)
    if not ordered or scope not in ("paragraph", "page") or fit not in ("auto", "shrink", "extend"):
        raise ValueError("invalid native paragraph selection")
    old = [b.text for b, _ in ordered]
    new = old.copy()
    if scope == "paragraph":
        hit = pymupdf.Rect(rect)
        boxes = [block.box * inverse for block, inverse in ordered]
        i = max(range(len(boxes)), key=lambda n: abs(hit & boxes[n]) / abs(hit | boxes[n]))
        if not boxes[i].intersects(hit):
            raise ValueError("paragraph no longer at selection")
        new[i] = text
    else:
        # Keep each unchanged paragraph at its original anchor. Additional paragraphs
        # share the preceding block's style and column.
        parts = re.split(r'\n[ \t]*\n', text)
        for tag, a, b, c, d in SequenceMatcher(None, old, parts, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            count = b - a
            if count:
                for j in range(count):
                    new[a+j] = ("\n\n".join(parts[c+j:d]) if j == count-1 else
                                parts[c+j] if c+j < d else "")
            elif a:
                new[a-1] += "\n\n" + "\n\n".join(parts[c:d])
            else:
                new[0] = "\n\n".join([*parts[c:d], new[0]])
    replacements = {id(b): value for (b, _), value in zip(ordered, new) if b.text != value}
    if not replacements:
        raise ValueError("paragraph text is unchanged")
    return _apply_block_edits(page, frames, replacements, fit, scope)


def _apply_block_edits(page, frames, replacements, fit, scope, word_edit=None):
    doc, number = page.parent, page.number + 1
    plans = []
    scales = []
    for frame in frames:
        if any(id(b) in replacements for b in frame[0]):
            frame_plans, horizontal, font, shortfall = _plan_blocks(
                page, frame, replacements, fit, scope=scope, word_edit=word_edit)
            if frame_plans is None:
                distance, axis = shortfall
                return {"status": "no_room", f"extra_{axis}_pt": distance, "overflow": True,
                        "suggestion": f"Paragraph needs {distance:.2f} pt more {axis}."}
            plans.extend(frame_plans)
            scales.append((horizontal, font))
    before = page.get_displaylist()
    # Lower paragraphs vacate their source positions before earlier ones grow into them.
    applied = [apply_plan(doc, plan) for plan in reversed(plans)]
    region = _union(p.affected_rect for p in plans)
    for plan in plans:
        verify_reflow(before, doc[number-1], {"affected_rect": list(plan.affected_rect)}, plan.new_text)
    if scope == "paragraph":
        from .native_edit import EditNotApplied

        text = next(iter(replacements.values()))
        target = next(p for p in plans if p.new_text == text)
        area = pymupdf.Rect(target.affected_rect)
        words = [w[4] for w in page.get_text("words")
                 if pymupdf.Point((w[0]+w[2])/2, (w[1]+w[3])/2) in area]
        expected = [w.text for w in target.placements]
        if words != expected or "".join(words) != "".join(text.split()):
            raise EditNotApplied("whole paragraph did not read back in source order")
    return dict(page=number, status="ok", affected_rect=list(region), scale_x=min(s[0] for s in scales),
                font_scale=min(s[1] for s in scales), blocks_changed=len(plans), **merge_font_notes(applied),
                # Only a plan for every changed block can be checked word by word.
                **({"placed_words": [w for r in applied for w in r["placed_words"]]}
                   if all(r.get("placed_words") for r in applied) else {}))


def _word_block_plan(block, change, width, metrics, horizontal, font_scale, page_height):
    """Flow the selected suffix into existing or new baselines in its column."""
    plan, li, start, end, text = change
    anchor = block.lines[li][start]
    left = block.box.x0
    right = min(block.box.x1, left + width)
    if end == len(block.lines[li]):
        right = max(right, min(plan.right_margin, block.right, left + width))
    tokens = [_FlowToken(t, metrics.measure(t), True, anchor, None, anchor.font, anchor.size,
                         anchor.color) for t in text.split()]
    lines = list(block.lines)
    # Reserve virtual rows once, bounded by both paper height and possible
    # line breaks. The simulator stops at the first empty carry queue.
    step = block.leading * font_scale
    last_base = lines[-1][0].baseline
    capacity = math.floor((page_height - (anchor.y1-anchor.baseline) - last_base) / step)
    tokens_left = len(text) + sum(len(line) for line in lines[li:])
    for n in range(min(capacity, tokens_left)):
        base = last_base + (n+1)*step
        row = (left, base+anchor.y0-anchor.baseline, left, base+anchor.y1-anchor.baseline)
        lines.append([replace(anchor, text="", rect=row, baseline=base, chars=())])
    ok, placed, affected, deficit = _simulate_reflow(
        lines, li, start, end, tokens, left, right, metrics.space_width, metrics,
        plan.from_reading, horizontal * font_scale)
    if not ok:
        return None, deficit
    removed = [w for n in affected if n < len(block.lines)
               for w in (block.lines[n][start:] if n == li else block.lines[n])]
    if font_scale != 1:
        placed = [replace(w, scale_x=horizontal, size=w.size*font_scale,
                          y0=w.baseline+(w.y0-w.baseline)*font_scale,
                          y1=w.baseline+(w.y1-w.baseline)*font_scale,
                          unrot_rect=tuple(pymupdf.Rect(w.x0, w.baseline+(w.y0-w.baseline)*font_scale,
                              w.x1, w.baseline+(w.y1-w.baseline)*font_scale)*plan.from_reading)) for w in placed]
    area = _union(w.unrot_rect for w in [*removed, *placed])
    return replace(plan, status="ok" if horizontal == 1 else "condensed", placements=placed,
                   removed_words=removed, affected_lines=[n for n in affected if n < len(block.lines)],
                   paragraph_lines=block.lines, wrapped_lines=max(affected)-li, scale_x=horizontal,
                   affected_rect=tuple(area), overflow_pt=0., suggestion=""), 0.


def _image_clearance(page, box, inverse, bottom):
    """Measure blank paper below a native label painted over a scanned sheet."""
    if bottom <= box.y1:
        return box.y1
    strip = pymupdf.Rect(box.x0, box.y1, box.x1, bottom)
    display = inverse * page.rotation_matrix
    pix = page.get_pixmap(clip=strip*display, colorspace=pymupdf.csGRAY, alpha=False)
    if not pix.width or not pix.height:
        return box.y1
    pixels = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width)
    turns = round(math.atan2(display.b, display.a) / (math.pi/2))
    pixels = np.rot90(pixels, turns)
    top = (pymupdf.Rect(pix.irect) * ~display).y0
    start = max(0, math.ceil(box.y1 - top))
    ink = np.flatnonzero((pixels[start:] < 230).any(axis=1))
    return min(bottom, top + start + int(ink[0])) if ink.size else bottom


class _TextClips(mupdf.FzDevice2):
    """Collect the effective clip at each text paint (including Form BBoxes)."""

    def __init__(self):
        super().__init__()
        self.boxes = []
        self.use_virtual_fill_text()
        self.use_virtual_stroke_text()
        self.use_virtual_ignore_text()

    def fill_text(self, ctx, text, ctm, *args):
        self.boxes.append(pymupdf.Rect(mupdf.fz_device_current_scissor(self)))

    stroke_text = ignore_text = fill_text


def _paint_clips(page: pymupdf.Page, paints: list) -> dict[int, pymupdf.Rect]:
    """Map text paint sequence numbers to the clips active during rendering."""
    device = _TextClips()
    try:
        mupdf.fz_run_page(page.this, device, mupdf.FzMatrix(*page.derotation_matrix), mupdf.FzCookie())
    finally:
        mupdf.fz_close_device(device)
    seqnos = (i for i, (op, _) in enumerate(paints) if op in ("fill-text", "stroke-text", "ignore-text"))
    return dict(zip(seqnos, device.boxes, strict=True))


def _display_bounds(page: pymupdf.Page, blocks: list[_Paragraph], drawings: list[dict],
                    paints: list) -> dict[int, pymupdf.Rect]:
    """Use only clips in force at text paint, and enclosing filled rectangles below it."""
    scissors = _paint_clips(page, paints)
    panels = []
    for path in drawings:
        if path.get("fill") is None:
            continue
        r, items = path["rect"], path["items"]
        # Impress emits rectangles with an extra vertex midway along one edge.
        if (len(items) == 1 and items[0][0] == "re" or
                items and all(item[0] == "l" and (
                    item[1].x == item[2].x and item[1].x in (r.x0, r.x1) or
                    item[1].y == item[2].y and item[1].y in (r.y0, r.y1)) for item in items)):
            panels.append((path["seqno"], r))
    bounds = {}
    for i, block in enumerate(blocks):
        seq = block.lines[0][0].chars[0]["seqno"]
        box = _union(w.unrot_rect for ln in block.lines for w in ln)
        limit = page_box(page)
        if seq in scissors:
            limit &= scissors[seq]
        for paint, panel in panels:
            if paint < seq and panel.contains(box):
                limit &= panel
        bounds[i] = limit
    return bounds


def _presentation_export(page: pymupdf.Page) -> bool:
    metadata = page.parent.metadata or {}
    producer = " ".join(metadata.get(k) or "" for k in ("creator", "producer"))
    return bool(re.search(r"powerpoint|keynote|impress|google (?:slides|presentations)", producer, re.I))


def _plan_blocks(page, frame, replacements, fit, *, scope, word_edit=None):
    blocks, direction, forward, inverse, size, vertical, horizontal = frame
    number = page.number + 1
    new = [replacements.get(id(b), b.text) for b in blocks]
    shortfall = (math.inf, "height")
    metrics = {}
    # Some office exporters draw each table cell under a separate rectangular
    # clip. A new baseline below that clip disappears even on an empty page.
    paints = page.get_bboxlog()
    drawings = page.get_drawings()
    backdrop = scope == "paragraph" and any(inspector.has_backdrop(page, b.box * inverse)
                                             for b in blocks if id(b) in replacements)
    slide = scope == "paragraph" and (
        _presentation_export(page) or backdrop and page.rect.width > page.rect.height)
    panels = _display_bounds(page, blocks, drawings, paints) if slide else {}
    if slide:
        clips = {i: bounds * forward for i, bounds in panels.items()}
    else:
        clip_paths = [pymupdf.Rect(d["scissor"])*forward for d in page.get_drawings(extended=True)
                      if d["type"] == "clip" and d.get("scissor")]
        clips = {i: min((r for r in clip_paths if r.contains(b.box) and r.height < size[1]*.8),
                        key=abs, default=None) for i, b in enumerate(blocks)}
    styles = {}
    use_grid = scope == "paragraph" and fit == "auto" and word_edit is None and all(
        "\n" not in text for text in replacements.values())
    for i, block in enumerate(blocks):
        if id(block) in replacements:
            selected = block.lines[word_edit[1]][word_edit[2]:word_edit[3]] if word_edit else block.lines[0]
            m = FontMetrics.from_page(page, selected)
            m.prewarm(new[i])
            metrics[i] = m
            if not use_grid:
                continue
            row_styles = []
            for row in block.lines:
                anchor = row[0]
                # Prefer a letter over a decorative numeral, bullet or dash.
                weights = Counter()
                for word in row:
                    weights[word.font.split(" (")[0]] += sum(c.isalpha() for c in word.text)
                family = max(weights, key=weights.get)
                styled = next((w for w in row if w.font.split(" (")[0] == family and
                               any(c.isalpha() for c in w.text)), anchor)
                key = (styled.font.split(" (")[0], round(styled.size, 2), styled.color)
                if row_styles and row_styles[-1][0] == key:
                    _, styled, face = row_styles[-1]
                else:
                    face = FontMetrics.from_page(page, [styled], line_words=row)
                    face.prewarm(new[i])
                row_styles.append((key, styled, face))
            styles[i] = row_styles
    obstacles = [pymupdf.Rect(r) * forward for event, r in paints
                 if event in ("fill-image", "fill-image-mask", "fill-shade")]
    # bboxlog bounds include the maximum miter extension even for a single
    # straight rule. A horizontal 1 pt rule only occupies .5 pt on each side.
    for drawing in drawings:
        r = pymupdf.Rect(drawing["rect"]) * forward
        half = (drawing.get("width") or 0.) / 2
        obstacles.append(r + (-half, -half, half, half))
    obstacles.extend(a.rect * forward for a in (page.annots() or ()))
    obstacles.extend(pymupdf.Rect(s["bbox"]) * forward for s in page.get_texttrace()
                     if s.get("wmode") or _reading_direction(s["dir"]) != direction)

    images = [pymupdf.Rect(r) * forward for event, r in paints if event == "fill-image"]
    image_bottom = {i: _image_clearance(page, b.box, inverse, size[1])
                    for i, b in enumerate(blocks) if not slide and i in metrics and any(r.contains(b.box) for r in images)}

    def blocked(distance, axis="height"):
        nonlocal shortfall
        # Report the binding obstacle at the final permitted size and width.
        shortfall = (max(.01, distance), axis)
        return None

    moved: dict[int, tuple] = {}  # paragraph -> (swept area, destination, bottom of what is above it)
    # Kept gaps move text further than 0.5.1 did; only where nothing else on the page is tied
    # to where that text was (links, annotations), and only across bare page (see layout).
    may_keep_gaps = not slide and not fonts.layout_released() and not any(page.get_links()) and not any(
        True for _ in (page.annots() or ()))

    def layout(*args, **kwargs):
        # 0.5.1's layout decides which paragraphs move: only those the growth reaches. Those
        # then keep as much of their authored separation (up to 1 em) as fits, provided no
        # other paragraph moves for it and each moves across bare page only: no rule, fill,
        # image or shading where it was or where it goes. Otherwise exactly 0.5.1.
        base = _layout(*args, **kwargs)
        if base is None or not may_keep_gaps or not moved:
            return base
        reached = set(moved)
        # A plain fill the text stays wholly inside (a page or column background) is bare page too.
        fills = {tuple(round(v, 2) for v in pymupdf.Rect(d["rect"]) * forward) for d in drawings
                 if d.get("fill") is not None and d.get("type") == "f"}

        def bare(swept):
            return not any(swept.intersects(o) and not (o.contains(swept) and tuple(round(v, 2) for v in o) in fills)
                           for o in obstacles)

        def spaced(i, dest, above):
            # The kept gap may not leave clearly less room below the paragraph than above
            # it: that would join it to the paragraph it now crowds.
            below = [b.box.y0 - dest.y1 for j, b in enumerate(blocks) if j not in moved and j not in metrics
                     and b.box.y0 >= blocks[i].box.y1 - .01 and b.box.x0 < dest.x1 and dest.x0 < b.box.x1]
            return not below or min(below) + .01 >= .9 * (dest.y0 - above)
        for keep in (1., .75, .5, .25):
            plans = _layout(*args, keep_gaps=keep, **kwargs)
            if plans is not None and set(moved) == reached and all(
                    bare(swept) and spaced(i, dest, above) for i, (swept, dest, above) in moved.items()):
                fonts.note_newer_layout()
                return plans
        return _layout(*args, **kwargs)

    def _layout(horizontal_scale, font_scale, fixed_rows, *, widen=False, tight=False, keep_rows=False, grid=False,
                keep_gaps=0.):
        plans, occupied = [], []
        moved.clear()
        for i in sorted(range(len(blocks)), key=lambda n: blocks[n].box.y0):
            block = blocks[i]
            box = block.box
            em = block.lines[0][0].size

            def reserve(orig):
                # A small inter-paragraph gap up to the original separation (0.5.1), or the kept share of it.
                gap = max(0., box.y0-orig.y1)
                return max(min(gap, .2*em), keep_gaps*min(gap, em))
            dy = max([0., *(dest.y1 - box.y0 + reserve(orig)
                            for orig, dest in occupied if orig.y1 <= box.y0 + .01 and dest.y1 > box.y0
                            and dest.x0 < box.x1 and box.x0 < dest.x1)])
            above = max([-math.inf, *(dest.y1 for orig, dest in occupied if orig.y1 <= box.y0 + .01
                                      and dest.x0 < box.x1 and box.x0 < dest.x1)])
            if not slide and i not in metrics and dy > .01 and clips[i] is not None:
                return blocked(dy)
            if i not in metrics and dy < .01:
                occupied.append((box, box))
                continue
            if not slide and dy > .01 and any(b is not block and (b.box.x1 <= box.x0 or b.box.x0 >= box.x1)
                    and abs(b.lines[0][0].baseline-block.lines[0][0].baseline) <= .2
                    and (b.box.x0 < box.x1 + block.lines[0][0].size*4
                         and b.box.x1 > box.x0 - block.lines[0][0].size*4) for b in blocks):
                return blocked(dy)
            words = [w for ln in block.lines for w in ln]
            placements = []
            word_plan = None
            if i in metrics and word_edit is not None:
                width = min(block.right, clips[i].x1 if clips[i] else block.right) - box.x0
                word_plan, deficit = _word_block_plan(block, word_edit, width, metrics[i],
                                                      horizontal_scale, font_scale, size[1])
                if word_plan is None:
                    return blocked(deficit, "width")
                placements = word_plan.placements
            elif i in metrics:
                right = block.right
                clip = clips[i]
                if clip is not None:
                    right = min(right, clip.x1)
                    # Hand-broken lines may leave usable room at the right
                    # side of a column. Stop at any neighbour sharing the row.
                    if len(block.lines) > 1 and scope == "page":
                        right = min([clip.x1-1., *(b.box.x0-1. for b in blocks if b.box.x0 >= box.x1
                                     and b.box.y0 < box.y1 and b.box.y1 > box.y0)])
                if widen:
                    right = min([clip.x1, *(b.box.x0-1 for b in blocks if b.box.x0 >= box.x1
                                 and b.box.y0 < box.y1 and b.box.y1 > box.y0)])
                elif scope == "paragraph":
                    right = min(right, box.x1)
                width = max(1., right-box.x0)
                factor = horizontal_scale * font_scale
                # Keep ordinary words searchable as whole tokens when a
                # later permitted scale can fit them on one baseline.
                if not grid and not slide and any(width < metrics[i].measure(t)*factor and metrics[i].measure(t)*.72 <= width
                       for t in new[i].split()):
                    return blocked(max(metrics[i].measure(t)*factor for t in new[i].split()) - width, "width")
                if grid:
                    rows, remaining = [], deque(new[i].split())
                    while remaining:
                        li = min(len(rows), len(block.lines)-1)
                        _, _, face = styles[i][li]
                        left = block.lines[li][0].x0 if block.alignment == "left" else box.x0
                        available = right - left
                        row = []
                        while remaining:
                            length = face.measure(remaining[0])*factor
                            if length > available + .01:
                                break
                            row.append((remaining.popleft(), length))
                            available -= length + face.space_width*factor
                        if not row:
                            return blocked(length - available, "width")
                        rows.append(row)
                else:
                    rows = _wrap_block(new[i], metrics[i], width, factor)
                if rows is None:
                    return blocked(max(metrics[i].char_width(c) * factor for c in new[i]) - width, "width")
                if keep_rows and len(rows) > len(block.lines):
                    return blocked((len(rows) - len(block.lines)) * block.leading)
                anchor = words[0]
                lead = block.leading * font_scale
                # A widely spaced source paragraph may fit one more baseline
                # simply by sharing the interline whitespace. Keep at least
                # a full glyph height and a small gap throughout the paragraph.
                if tight:
                    lead = min(lead, anchor.height * font_scale)
                if not slide and scope == "paragraph" and len(rows) > len(block.lines) and ("\n" not in new[i] or font_scale < 1):
                    stops = [image_bottom.get(i, size[1]), *(b.box.y0 for b in blocks if b is not block and
                             b.box.y0 >= box.y1 and b.box.x0 < right and box.x0 < b.box.x1),
                             *(y for y, a, b in horizontal if box.y1 <= y and a < right and b > box.x0)]
                    stops.extend(o.y0 for o in obstacles if o.y0 >= box.y1 and o.x0 < right and o.x1 > box.x0)
                    if clip is not None:
                        stops.append(clip.y1)
                    ink_bottom = anchor.baseline + dy + (anchor.y1-anchor.baseline)*font_scale + block.metric_padding[1]
                    space = (min(stops) - .25 - ink_bottom) / (len(rows) - 1)
                    if grid and space + .01 < lead and ink_bottom + (len(rows)-1)*lead > min(stops) + .01:
                        return blocked((lead-space) * (len(rows)-1))
                    if not grid and (not fixed_rows or clip is None or not any(j != i and cell == clip for j, cell in clips.items())):
                        lead = min(lead, max(anchor.height * font_scale, space))
                for li, row in enumerate(rows):
                    row_left = box.x0
                    face = metrics[i]
                    if grid:
                        source_line = block.lines[min(li, len(block.lines)-1)]
                        base = source_line[0].baseline + dy + max(0, li-len(block.lines)+1)*lead
                        _, anchor, face = styles[i][min(li, len(block.lines)-1)]
                        if block.alignment == "left":
                            row_left = source_line[0].x0
                    else:
                        base = anchor.baseline + dy + li * lead
                    gap = face.space_width * factor
                    length = sum(w for _, w in row) + max(0, len(row)-1) * gap
                    offset = {"right": width-length, "center": (width-length)/2}.get(block.alignment, 0.)
                    if block.alignment == "justify" and li + 1 < len(rows) and len(row) > 1:
                        gap += (width-length) / (len(row)-1)
                    x = row_left + offset
                    for token, w in row:
                        dest = pymupdf.Rect(x, base + (anchor.y0-anchor.baseline)*font_scale,
                                           x+w, base + (anchor.y1-anchor.baseline)*font_scale)
                        placements.append(PlacedWord(token, li, dest.x0, dest.x1, dest.y0, dest.y1,
                            base, tuple(dest * inverse), horizontal_scale, True, anchor,
                            anchor.font, anchor.size * font_scale, anchor.color))
                        x += w + gap
            else:
                for li, ln in enumerate(block.lines):
                    for w in ln:
                        dest = pymupdf.Rect(w.rect) + (0, dy, 0, dy)
                        placements.append(PlacedWord(w.text, li, dest.x0, dest.x1, dest.y0, dest.y1,
                            w.baseline + dy, tuple(dest * inverse), 1., False, w, w.font, w.size, w.color))
            dest = _union((p.x0, p.y0, p.x1, p.y1) for p in placements) if placements else box
            if placements:
                dest.y0 += block.metric_padding[0]
                dest.y1 += block.metric_padding[1]
            # Never move text through a rule, into an adjacent column, or over an illustration.
            swept = box | dest
            bottom = image_bottom.get(i, size[1])
            if backdrop and not slide and fit == "auto" and i in metrics:
                # A label over a scanned sheet retains its original allocated row.
                bottom = min(bottom, box.y1)
            if clips[i] is not None:
                bottom = min(bottom, max(box.y1, clips[i].y1))
                # A shared form clip can contain several independently
                # anchored labels. Keep each label inside its own row.
                if fixed_rows and any(j != i and cell == clips[i] and blocks[j].box.y0 >= box.y1
                       and blocks[j].box.x0 < box.x1 and box.x0 < blocks[j].box.x1
                       for j, cell in clips.items()):
                    bottom = min(bottom, box.y1)
            for y, a, b in horizontal:
                if box.y1 <= y and a < swept.x1 and b > swept.x0:
                    bottom = min(bottom, y)
            if dest.y1 > bottom + .01:
                return blocked(dest.y1 - bottom)
            if slide and placements and not panels[i].contains(dest * inverse):
                return blocked(max(dest.y1 - bottom, .01))
            for x, a, b in vertical:
                if (dest.x0 < x < dest.x1 and a < dest.y1 and b > dest.y0
                        and not (box.x0 < x < box.x1 and a < box.y1 and b > box.y0)):
                    return blocked(min(dest.x1-x, x-dest.x0), "width")
            for obstacle in obstacles:
                if swept.intersects(obstacle) and not box.intersects(obstacle):
                    return blocked(swept.y1 - obstacle.y0)
            for orig, other in occupied:
                if dest.intersects(other) and not orig.intersects(box):
                    return blocked((dest & other).height)
            for b in blocks:
                if (dest.intersects(b.box) and not box.intersects(b.box)
                        and (b.box.x1 <= box.x0 or b.box.x0 >= box.x1)):
                    return blocked((dest & b.box).width, "width")
            occupied.append((box, dest))
            if i not in metrics:
                moved[i] = (swept, dest, above)
            if word_plan is not None:
                plans.append(word_plan)
                continue
            plans.append(Plan("ok" if horizontal_scale == 1 else "condensed", number, 0, 0,
                len(block.lines[0]), new[i], box.x0, block.right, "block", horizontal_scale,
                max(0, len({p.line_index for p in placements}) - len(block.lines)), False,
                0., 0, "", placements, words, list(range(len(block.lines))), block.lines, direction,
                forward, inverse, tuple(swept * inverse), scale_floor=min(.8, horizontal_scale),
                tracking=metrics[i].tracking if slide and i in metrics else 0.,
                authored_rows=grid and i in styles,
                block_shift=dy if slide and i not in metrics else 0.))
        return plans

    if use_grid:
        # Try the authored baselines at full type height before borrowing
        # interline space or reducing the em to fit a bounded text box.
        for percent in range(100, 49, -1):
            scale = percent / 100
            plans = layout(scale, 1., False, grid=True, keep_rows=backdrop)
            if plans is not None:
                return plans, scale, 1., 0.

    if slide:
        # A soft-wrapped headline has an authored set of baselines. Fit the
        # replacement there before pushing independently placed slide captions.
        if fit == "auto" and all(len(blocks[i].lines) > 1 and "\n" not in new[i] for i in metrics):
            for percent in range(100, 59, -1):
                horizontal_scale = percent / 100
                plans = layout(horizontal_scale, 1., False, keep_rows=True)
                if plans is not None:
                    return plans, horizontal_scale, 1., 0.
        # Keep the authored column and leading when they fit. Try the rest
        # of the panel and tighter leading before reducing the type uniformly.
        scales = (1.,) if fit == "extend" else tuple(n / 100 for n in range(100, 79, -1))
        for scale in scales:
            for tight in (False, True):
                for widen in (False, True):
                    plans = layout(1., scale, False, widen=widen, tight=tight)
                    if plans is not None:
                        return plans, 1., scale, 0.
        return None, 1., scales[-1], (round(shortfall[0], 2), shortfall[1])

    shared_clip = any(clips[i] is not None and any(j != i and cell == clips[i] for j, cell in clips.items())
                      for i in metrics)
    font_scales = (1.,) if fit == "extend" else (1., .975, .95, .925, .90)
    for font_scale in font_scales:
        for horizontal_scale in (1., .975, .95, .925, .9, .875, .85, .825, .8):
            for fixed_rows in ((True, False) if shared_clip else (False,)):
                plans = layout(horizontal_scale, font_scale, fixed_rows)
                if plans is not None:
                    return plans, horizontal_scale, font_scale, 0.
    return None, .8, .90, (round(shortfall[0], 2), shortfall[1])


def reflow_text(
    src: str,
    dst: str,
    page: int,
    rect,
    new_text: str,
    *,
    align: str = "auto",
    min_scale_x: float = MIN_HORIZONTAL_SCALE,
) -> dict[str, Any]:
    """Reflow native text from ``src`` to ``dst`` in a single incremental PDF revision."""
    if Path(src).resolve() == Path(dst).resolve() or (os.path.exists(dst) and os.path.samefile(src, dst)):
        raise ValueError("refusing to edit the input file in place")
    dst_parent = Path(dst).resolve().parent
    dst_parent.mkdir(parents=True, exist_ok=True)

    def once(dst: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(dir=Path(dst).parent) as tmp:
            staged = os.path.join(tmp, "reflow.pdf")
            with overlay.open_copy(src, staged, operation=pdfsec.OP_EDIT_TEXT) as doc:
                report = edit_native_document(
                    doc, page, rect, new_text, align=align, min_scale_x=min_scale_x
                )
                if report.get("status") == "no_room":
                    return report
                overlay.save_incremental(doc)
            os.replace(staged, dst)
        return report

    # Refused with downloaded or supplied faces on hand: as 0.5.1 would write it.
    return fonts.released_fallback(once, src, dst)


# ------------------------------------------------------------------ scan line shift models & helpers
def _nearest_samples(source: np.ndarray, inverse: pymupdf.Matrix, width: int, height: int,
                     destination: np.ndarray | None = None) -> np.ndarray:
    """Pull one-bit samples at destination pixel centres, with identical ties on WASM and desktop."""
    if destination is None:
        result = np.empty((height, width, *source.shape[2:]), source.dtype)
    else:
        result = destination.copy()
    x = np.arange(width, dtype=np.float64) + .5
    for top in range(0, height, 128):
        y = np.arange(top, min(top + 128, height), dtype=np.float64)[:, None] + .5
        sx = np.floor(inverse.a*x + inverse.c*y + inverse.e).astype(np.intp)
        sy = np.floor(inverse.b*x + inverse.d*y + inverse.f).astype(np.intp)
        tile = result[top:top+len(y)]
        if destination is None:
            tile[:] = source[sy.clip(0, source.shape[0]-1), sx.clip(0, source.shape[1]-1)]
        else:
            valid = (sx >= 0) & (sy >= 0) & (sx < source.shape[1]) & (sy < source.shape[0])
            tile[valid] = source[sy[valid], sx[valid]]
    return result


_UprightImage = clone_edit._UprightImage


@dataclass(frozen=True)
class ScanCluster:
    """One ink cluster right of the edit on a scanned line."""

    bbox_px: tuple[int, int, int, int]
    bbox_disp: tuple[float, float, float, float]
    bbox_unrot: tuple[float, float, float, float]
    dst_bbox_px: tuple[int, int, int, int]
    dst_bbox_unrot: tuple[float, float, float, float]


@dataclass
class ScanShiftPlan:
    """Single-line shift plan for a scanned page (never wraps across lines)."""

    status: str  # "ok" | "condensed" | "no_room"
    page_number: int
    rect: tuple[float, float, float, float]
    new_text: str
    target_xref: int
    shift_px: float
    shift_pt: float
    scale_x: float
    free_right_px: float
    free_right_pt: float
    right_margin_px: float
    right_bound_kind: str  # "cell_rule" | "column" | "page"
    band_y_px: tuple[int, int]
    edit_box_px: tuple[int, int, int, int]
    new_box_px: tuple[int, int, int, int]
    new_rect_unrot: tuple[float, float, float, float]
    affected_rect_unrot: tuple[float, float, float, float]
    clusters: list[ScanCluster]
    shifted_hidden_words: list[tuple[str, tuple[float, float, float, float], tuple[float, float, float, float]]]
    target_hidden_rects: list[tuple[float, float, float, float]]
    overflow_pt: float
    max_chars: int
    suggestion: str
    baseline_px: float
    cap_h_px: float
    cjk_h_px: float
    font_class: str
    ink_x0_px: float = 0.0
    ink_x1_px: float = 0.0
    has_hidden_layer: bool = False
    blank_sample: tuple[int, int, int, int] | None = None
    blur_sigma: float | None = None

    font_scale: float = 1.0
    slanted_layer: tuple[float, float, float, float] | None = None
    alignment: str = "left"
    spelling: str | None = None
    use_ocr: bool = False
    retained_room: bool = False

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "condensed")


_build_upright_image = clone_edit._build_upright_image


def _resolve_scan_target(doc, page, rect):
    imgs = clone_edit._clicked_stack(clone_edit.placements(page), rect)
    if not imgs:
        raise ValueError("no embedded image XObject under selected region")
    return clone_edit._resolve_scan_placement(doc, imgs)


def _estimate_paper(crop: np.ndarray, cmyk: bool) -> np.ndarray:
    flat = crop.reshape(-1, crop.shape[2]).astype(np.float32)
    if not cmyk:
        rim = np.concatenate((crop[0], crop[-1], crop[:, 0], crop[:, -1]))
        background = np.median(rim, axis=0)
        if background.mean() < 96 and np.median(flat.mean(axis=1)) < 96:
            return background.astype(np.float32)
    return np.percentile(flat, 10.0 if cmyk else 90.0, axis=0).astype(np.float32)


def _ink_darkness(crop: np.ndarray, paper: np.ndarray, cmyk: bool) -> np.ndarray:
    a = crop.astype(np.float32)
    if not cmyk and paper.mean() < 96:
        return np.abs(a - paper).max(axis=2)
    diff = (a - paper[None, None, :]) if cmyk else (paper[None, None, :] - a)
    return np.max(np.maximum(diff, 0.0), axis=2)


def _binarize_strip(crop: np.ndarray, bilevel: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ch = crop.shape[2]
    cmyk = n_ch == 4
    if bilevel:
        ink = crop[..., 0] < 128
        paper = np.full(n_ch, 255.0, np.float32)
        dark = ink.astype(np.float32) * 255.0
        return ink, dark, paper
    paper = _estimate_paper(crop, cmyk)
    dark = _ink_darkness(crop, paper, cmyk)
    nz = dark[dark > 10.0]
    if nz.size < 4:
        return np.zeros(crop.shape[:2], dtype=bool), dark, paper
    peak = float(np.percentile(nz, 90))
    if peak < 18.0:
        return np.zeros(crop.shape[:2], dtype=bool), dark, paper
    thr = max(18.0, min(75.0, 0.25 * peak))
    return dark > thr, dark, paper


def _detect_scan_cell_rules(
    uimg: _UprightImage,
    page: pymupdf.Page,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
) -> tuple[int | None, int | None, int | None]:
    """Detect ``(right_rule_x, top_rule_y, bottom_rule_y)`` in upright pixels."""
    img_w, img_h = uimg.upright_size()
    line_h = max(8, uy1 - uy0)

    # 1. Check vector rules if present on hybrid PDFs.
    v_rules, h_rules = _extract_vector_rules(
        page, page.rotation_matrix, (float(page.rect.width), float(page.rect.height))
    )
    right_rule: int | None = None
    top_rule: int | None = None
    bot_rule: int | None = None
    ymid = 0.5 * (uy0 + uy1)
    for rx, ry0, ry1 in v_rules:
        px0, py0, _, py1 = uimg.disp_to_upright(pymupdf.Rect(rx, ry0, rx, ry1))
        if py0 - 2 <= ymid <= py1 + 2 and px0 >= ux1 - 1:
            ix = int(round(px0))
            right_rule = ix if right_rule is None else min(right_rule, ix)
    for ry, rx0, rx1 in h_rules:
        px0, py0, px1, _ = uimg.disp_to_upright(pymupdf.Rect(rx0, ry, rx1, ry))
        if px0 <= ux1 and px1 >= ux0:
            iy = int(round(py0))
            if iy <= uy0 + 2:
                top_rule = iy if top_rule is None else max(top_rule, iy)
            elif iy >= uy1 - 2:
                bot_rule = iy if bot_rule is None else min(bot_rule, iy)

    # 2. Pixel-level vertical rule detection to the right of ux1.
    ext_y0 = max(0, uy0 - int(round(0.9 * line_h)))
    ext_y1 = min(img_h, uy1 + int(round(0.9 * line_h)))
    if ext_y1 - ext_y0 >= max(16, int(1.4 * line_h)) and ux1 < img_w - 2:
        strip = uimg.crop_upright(ux1, ext_y0, img_w, ext_y1)
        ink, _, _ = _binarize_strip(strip, uimg.bilevel)
        # Dilate horizontally by 1 px so slight 1-2 deg scan skew still forms a vertical column.
        ink_w = cv2.dilate(ink.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0
        # A vertical rule spans >= 72 % of the extended vertical strip (well beyond glyph height).
        col_cov = ink_w.mean(axis=0)
        rule_cols = np.flatnonzero(col_cov >= 0.72)
        if rule_cols.size:
            # Verify the vertical ink actually crosses both above and below the line center.
            mid_rel = int(round(ymid)) - ext_y0
            for c_rel in rule_cols:
                col_ink = ink_w[:, c_rel]
                above = col_ink[:max(1, mid_rel - line_h // 2)].mean() if mid_rel > line_h // 2 else 1.0
                below = col_ink[min(len(col_ink) - 1, mid_rel + line_h // 2):].mean()
                if above >= 0.55 and below >= 0.55:
                    ix = ux1 + int(c_rel)
                    right_rule = ix if right_rule is None else min(right_rule, ix)
                    break

    # 3. Pixel-level horizontal rule detection just above uy0 and below uy1.
    scan_x0 = max(0, ux0 - line_h)
    scan_x1 = min(img_w, right_rule if right_rule is not None else min(img_w, ux1 + 8 * line_h))
    h_ext_y0 = max(0, uy0 - int(round(0.8 * line_h)))
    h_ext_y1 = min(img_h, uy1 + int(round(0.8 * line_h)))
    if scan_x1 - scan_x0 >= max(36, 2 * line_h) and h_ext_y1 - h_ext_y0 >= 6:
        hstrip = uimg.crop_upright(scan_x0, h_ext_y0, scan_x1, h_ext_y1)
        hink, _, _ = _binarize_strip(hstrip, uimg.bilevel)
        hink_h = cv2.dilate(hink.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
        row_cov = hink_h.mean(axis=1)
        for r_rel in np.flatnonzero(row_cov >= 0.68):
            iy = h_ext_y0 + int(r_rel)
            if iy <= uy0 + 2:
                top_rule = iy if top_rule is None else max(top_rule, iy)
            elif iy >= uy1 - 2:
                bot_rule = iy if bot_rule is None else min(bot_rule, iy)

    return right_rule, top_rule, bot_rule


def _hidden_words_in_display(page: pymupdf.Page, layer_rect=None) -> list[tuple[str, pymupdf.Rect, pymupdf.Rect]]:
    """Return ``(text, rect_disp, rect_unrot)`` for hidden OCR words on ``page``."""
    bboxlog = page.get_bboxlog()
    spans = inspector.text_spans(page, bboxlog)
    hidden_spans = [s for s in spans if s.visibility != "visible" and s.text.strip()]
    if not hidden_spans:
        return []

    rot = page.rotation_matrix
    derot = page.derotation_matrix
    chars: list[tuple[str, pymupdf.Rect]] = []
    for sp in hidden_spans:
        for ch, _, box in sp.chars:
            if ch.isspace():
                continue
            r_d = pymupdf.Rect(box) * rot
            if not r_d.is_empty and r_d.width > 0 and r_d.height > 0:
                chars.append((ch, r_d))
    if not chars:
        return []

    # Group into lines by vertical center, then into words by x-gap.
    chars.sort(key=lambda it: (it[1].y0 + it[1].y1) * 0.5)
    lines: list[list[tuple[str, pymupdf.Rect]]] = []
    for ch, r in chars:
        cy = (r.y0 + r.y1) * 0.5
        if lines:
            ref_cy = float(median((x[1].y0 + x[1].y1) * 0.5 for x in lines[-1]))
            ref_h = float(median(x[1].height for x in lines[-1]))
            if abs(cy - ref_cy) <= 0.55 * max(ref_h, r.height, 2.0):
                lines[-1].append((ch, r))
                continue
        lines.append([(ch, r)])

    selected = pymupdf.Rect(layer_rect) * rot if layer_rect is not None else None

    def side(rect):
        if selected is None or selected.y0 > rect.y1 or selected.y1 < rect.y0:
            return 0
        x = (rect.x0 + rect.x1) / 2
        return -1 if x < selected.x0 else int(x > selected.x1)

    out: list[tuple[str, pymupdf.Rect, pymupdf.Rect]] = []
    for ln in lines:
        ln.sort(key=lambda it: it[1].x0)
        med_h = float(median(r.height for _, r in ln))
        cur_txt = [ln[0][0]]
        cur_r = pymupdf.Rect(ln[0][1])
        for ch, r in ln[1:]:
            if side(r) != side(cur_r) or r.x0 - cur_r.x1 > 0.22 * max(med_h, r.height, 4.0):
                out.append(("".join(cur_txt), cur_r, cur_r * derot))
                cur_txt = [ch]
                cur_r = pymupdf.Rect(r)
            else:
                cur_txt.append(ch)
                cur_r |= r
        out.append(("".join(cur_txt), cur_r, cur_r * derot))
    return out


def _measure_scan_target_ink(
    uimg: _UprightImage,
    ux0: int,
    uy0: int,
    ux1: int,
    uy1: int,
    *,
    capitals: bool = False,
) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
    """Return ``(baseline_px, cap_h_px, cjk_h_px, ink_x0, ink_x1, ink_color, paper_color)``."""
    crop = uimg.crop_upright(ux0, uy0, ux1, uy1)
    n_ch = crop.shape[2]
    cmyk = n_ch == 4
    ink_mask, dark, paper = _binarize_strip(crop, uimg.bilevel)
    rh, rw = crop.shape[:2]

    comp_boxes: list[tuple[int, int, int, int]] = []
    glyph_mask = np.zeros_like(ink_mask)
    if ink_mask.any():
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask.astype(np.uint8), connectivity=8)
        for k in range(1, n_cc):
            area = int(stats[k, cv2.CC_STAT_AREA])
            cl = int(stats[k, cv2.CC_STAT_LEFT])
            ct = int(stats[k, cv2.CC_STAT_TOP])
            cw = int(stats[k, cv2.CC_STAT_WIDTH])
            ch_h = int(stats[k, cv2.CC_STAT_HEIGHT])
            if area < 3:
                continue
            if cw >= rw - 1 and ch_h <= max(4, int(0.18 * rh)):
                continue
            if ch_h >= rh - 1 and cw <= max(4, int(0.18 * rw)):
                continue
            glyph_mask |= labels == k
            comp_boxes.append((ux0 + cl, uy0 + ct, ux0 + cl + cw, uy0 + ct + ch_h))

    # Group horizontally overlapping connected components into whole characters/syllables
    # (e.g., Hangul jamo strokes ㅎ+ㅗ+ㅇ in '홍' share overlapping x-spans).
    comp_boxes.sort(key=lambda b: b[0])
    merged_chars: list[tuple[int, int, int, int]] = []
    for bx0, by0, bx1, by1 in comp_boxes:
        if merged_chars and bx0 < merged_chars[-1][2]:
            px0, py0, px1, py1 = merged_chars[-1]
            merged_chars[-1] = (min(px0, bx0), min(py0, by0), max(px1, bx1), max(py1, by1))
        else:
            merged_chars.append((bx0, by0, bx1, by1))

    glyph_hs = [float(b[3] - b[1]) for b in merged_chars if (b[3] - b[1]) >= max(5, int(0.35 * rh))]
    glyph_bots = [float(b[3]) for b in merged_chars if (b[3] - b[1]) >= max(5, int(0.35 * rh))]

    if glyph_mask.any():
        ys, xs = np.nonzero(glyph_mask)
        ink_x0 = float(ux0 + int(xs.min()))
        ink_x1 = float(ux0 + int(xs.max()) + 1)
        if uimg.bilevel:
            ink_color = np.zeros(n_ch, np.float32)
        else:
            gd = dark[glyph_mask]
            cut = float(np.percentile(gd, 75))
            core = glyph_mask & (dark >= cut)
            ink_color = np.median(crop.astype(np.float32)[core if core.any() else glyph_mask], axis=0).astype(
                np.float32
            )
    else:
        ink_x0 = float(ux0 + min(4, rw // 10))
        ink_x1 = float(ux1 - min(4, rw // 10))
        if uimg.bilevel:
            ink_color = np.zeros(n_ch, np.float32)
        elif cmyk:
            ink_color = np.array([0.0, 0.0, 0.0, 220.0], np.float32)
        else:
            ink_color = np.full(n_ch, 30.0, np.float32)

    if glyph_hs:
        max_h = max(glyph_hs)
        tall = [(h, b) for h, b in zip(glyph_hs, glyph_bots) if h >= 0.65 * max_h]
        med_h = float(np.median([h for h, _ in tall]))
        med_bot = float(np.median([b for _, b in tall]))
        # Full-height Hangul glyphs span > 78 % of the bounding box height and drop slightly below the Latin baseline.
        if med_h > 0.78 * rh and not capitals:
            cjk_h = med_h
            cap_h = med_h * _CJK_TO_CAP
            base_y = med_bot - _HANGUL_BELOW_BASELINE * cjk_h
        else:
            cap_h = med_h
            cjk_h = med_h / _CJK_TO_CAP
            base_y = med_bot
    else:
        cap_h = max(6.0, 0.65 * rh)
        cjk_h = cap_h / _CJK_TO_CAP
        base_y = float(uy0) + 0.82 * rh

    return base_y, cap_h, cjk_h, ink_x0, ink_x1, ink_color, paper


def _calibrate_scan_pil_font(
    font_file: str,
    target_cap_h_px: float,
    target_cjk_h_px: float,
    sample_text: str,
) -> ImageFont.FreeTypeFont:
    has_cjk = any(_is_cjk(c) for c in sample_text)
    probe_ch = "가" if has_cjk else "0"
    target_h = target_cjk_h_px if has_cjk else target_cap_h_px
    divisor = 0.84 if has_cjk else 0.72
    probe_size = max(8, int(round(target_h / divisor)))
    f = ImageFont.truetype(fonts._source(font_file), probe_size)
    im = Image.new("L", (max(48, probe_size * 2), max(48, probe_size * 2)), 0)
    ImageDraw.Draw(im).text((probe_size // 2, int(round(probe_size * 1.4))), probe_ch, font=f, fill=255, anchor="ls")
    ys = np.nonzero(np.asarray(im) > 64)[0]
    if ys.size >= 4:
        probe_h = float(ys.max() - ys.min() + 1)
        if probe_h > 2.0:
            adj = max(6, int(round(probe_size * (target_h / probe_h))))
            if adj != probe_size:
                return ImageFont.truetype(fonts._source(font_file), adj)
    return f


def _measure_scan_text_px(
    new_text: str,
    cap_h_px: float,
    cjk_h_px: float,
    font_class: str,
) -> float:
    if not new_text:
        return 0.0
    chain = fonts.resolve("", font_class)
    primary_pil = _calibrate_scan_pil_font(chain.primary, cap_h_px, cjk_h_px, new_text)
    primary_size = float(getattr(primary_pil, "size", max(8, int(round(cap_h_px / 0.72)))))
    total = 0.0
    for run in chain.runs(new_text):
        if run.path == chain.primary and abs(run.scale - 1.0) < 1e-4:
            pf = primary_pil
        else:
            pf = ImageFont.truetype(fonts._source(run.path), max(6, int(round(primary_size * run.scale))))
        total += float(pf.getlength(run.text))
    return total


def _extract_right_clusters(
    uimg: _UprightImage,
    ux1: int,
    band_y0: int,
    band_y1: int,
    limit_right_px: int,
    line_h: int,
) -> tuple[list[tuple[int, int, int, int]], int]:
    """Extract shiftable ink cluster bounding boxes right of ``ux1`` and stop before another column.

    Returns ``(cluster_boxes_px, effective_limit_right_px)``.
    """
    if limit_right_px <= ux1 + 2 or band_y1 <= band_y0 + 2:
        return [], limit_right_px
    strip = uimg.crop_upright(ux1, band_y0, limit_right_px, band_y1)
    ink, _, _ = _binarize_strip(strip, uimg.bilevel)
    if not ink.any():
        return [], limit_right_px

    sh, sw = ink.shape
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    raw_boxes: list[tuple[int, int, int, int]] = []
    min_area = max(3, int(0.008 * line_h * line_h))
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        cl = int(stats[k, cv2.CC_STAT_LEFT])
        ct = int(stats[k, cv2.CC_STAT_TOP])
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        ch = int(stats[k, cv2.CC_STAT_HEIGHT])
        if area < min_area and not (ch >= 2 and cw >= 2 and ct >= int(0.45 * sh)):
            continue
        # Reject horizontal/vertical rules.
        if cw >= max(36, int(0.70 * sw)) and ch <= max(5, int(0.20 * line_h)):
            continue
        if ch >= sh - 1 and cw <= max(5, int(0.20 * line_h)):
            continue
        raw_boxes.append((ux1 + cl, band_y0 + ct, ux1 + cl + cw, band_y0 + ct + ch))

    if not raw_boxes:
        return [], limit_right_px

    # Group horizontally overlapping / intra-character components into word/glyph clusters.
    raw_boxes.sort(key=lambda b: b[0])
    merge_gap = max(2, int(round(0.22 * line_h)))
    clusters: list[tuple[int, int, int, int]] = [raw_boxes[0]]
    for x0, y0, x1, y1 in raw_boxes[1:]:
        px0, py0, px1, py1 = clusters[-1]
        if x0 <= px1 + merge_gap:
            clusters[-1] = (min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1))
        else:
            clusters.append((x0, y0, x1, y1))

    # Stop before a distant column / right-pinned label separated by a wide gutter (> 3.2 * line_h).
    col_gap = max(int(round(3.2 * line_h)), 28)
    eff_limit = limit_right_px
    selected: list[tuple[int, int, int, int]] = []
    prev_end = ux1
    for box in clusters:
        gap = box[0] - prev_end
        if gap > col_gap:
            # Treat distant ink as a separate column / pinned label -> do not shift or cross it.
            eff_limit = min(eff_limit, box[0] - max(4, int(round(0.35 * line_h))))
            break
        selected.append(box)
        prev_end = box[2]
    return selected, eff_limit


def _scan_face_and_blur(crop: np.ndarray, bilevel: bool) -> tuple[str, float]:
    """Estimate stroke contrast and edge spread on one neighbouring printed run."""
    mask, dark, _ = _binarize_strip(crop, bilevel)
    if not mask.any():
        return "sans", 0.
    level = max(1., float(np.percentile(dark[mask.astype(bool)], 85)))
    alpha = np.clip(dark / level, 0, 1).astype(np.float32)
    dx = cv2.Sobel(alpha, cv2.CV_32F, 1, 0, ksize=3) / 8
    dy = cv2.Sobel(alpha, cv2.CV_32F, 0, 1, ksize=3) / 8
    edge = np.hypot(dx, dy)[(alpha > .1) & (alpha < .9)]
    sigma = min(2.5, .4 / max(.12, float(np.percentile(edge, 70))) - .6) if edge.size else 0.
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    ridges = distance[(distance > 0) & (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)))]
    contrast = np.percentile(ridges, 85) / max(.75, np.percentile(ridges, 25)) if ridges.size else 1.
    return ("serif" if contrast > 1.65 else "sans"), (0. if bilevel else max(0., sigma))


def _ruled_print_alignment(uimg: _UprightImage, line: tuple[int, int, int, int], rule: int) -> str:
    """Prove a shared right edge or centre from other, different-width printed rows."""
    left, top, right, bottom = line
    height = bottom-top
    l, t = max(0, left-4*height), max(0, top-5*height)
    r, b = min(rule, uimg.upright.shape[1]), min(uimg.upright.shape[0], bottom+5*height)
    ink, _, _ = _binarize_strip(uimg.crop_upright(l, t, r, b), uimg.bilevel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    # Keep body-size components. A cell rule can join consecutive baselines.
    keep = ((stats[:, 3] >= .25*height) & (stats[:, 3] <= 1.6*height) &
            (stats[:, 2] <= 4*height))
    keep[0] = False
    print_mask = keep[labels]
    bands = np.flatnonzero(np.diff(np.pad(print_mask.any(axis=1).astype(int), 1))).reshape(-1, 2)
    rows = []
    for y0, y1 in bands:
        if y1-y0 < .55*height or t+y0 < bottom and t+y1 > top:
            continue
        xs = np.flatnonzero(print_mask[y0:y1].any(axis=0))
        for run in np.split(xs, np.flatnonzero(np.diff(xs) > 1.8*height)+1):
            if run.size and l+run[0] < right and l+run[-1] >= left:
                rows.append((l+int(run[0]), l+int(run[-1])+1))
    for alignment in ("right", "center"):
        # A justified paragraph can indent its first line. Identical widths on
        # subsequent rows do not prove a right-anchored or centred block.
        peers = [end-start for start, end in rows
                 if abs((end-start)-(right-left)) >= height and
                 (abs(end-right) if alignment == "right" else abs(start+end-left-right)/2) <= .4*height]
        if peers and max(peers)-min(peers) >= height:
            return alignment
    return "left"


def _ruled_retained_room(
    uimg: _UprightImage, page: pymupdf.Page, run: dict, old_edges: tuple[int, int], right_rule: int,
    ink: np.ndarray, paper: np.ndarray, fixed: tuple, align: str,
) -> tuple[clone_edit._AlignedGrowth, Callable[[float], int], int] | None:
    """Reserve an intact source run and spend same-line word gaps inside its cell."""
    if not uimg.axis_aligned or uimg.upright is None:
        return None
    plans = run["plans"]
    retained = [g for g in plans if g.retained]
    if not retained or len(retained) == len(plans):
        return None
    contiguous = all(b.source_index == a.source_index + len(clone_edit.scan_synth.graphemes(a.char))
                     for a, b in zip(retained, retained[1:]))
    if not contiguous:
        return None
    # For a retained whole word, its immutable samples locate the physical row
    # more precisely than a padded OCR rectangle that overlaps the next row.
    left = round(retained[0].source_xy[0])
    right = round(retained[-1].source_xy[0]) + retained[-1].core_w
    top = min(round(g.source_xy[1]) for g in retained)
    bottom = max(round(g.source_xy[1])+g.alpha.shape[0] for g in retained)
    height = max(1, bottom-top)
    if max(abs(left-old_edges[0]), abs(right-old_edges[1])) > .30*height:
        return None
    width = uimg.upright.shape[1]
    mirrored = replace(uimg, upright=uimg.upright[:, ::-1],
                       m_d2u=uimg.m_d2u * pymupdf.Matrix(-1, 0, 0, 1, width, 0))
    style = dict(target_bg=paper, target_ink_color=ink, target_contrast=float(np.max(np.abs(ink-paper))),
                 target_em_px=height, target_full_h_px=height, fixed_boxes=fixed)
    before = clone_edit._scan_line_right_layout(mirrored, page, width-right, top, width-left, bottom,
                                                orig_ink_x1=width-left, **style)
    after = clone_edit._scan_line_right_layout(uimg, page, left, top, right, bottom, orig_ink_x1=right, **style)
    # A group of paper specks can have the *envelope* of a word. Require its
    # disconnected marks to scatter across the line with similar speckles on
    # adjacent paper. A period or a short run of punctuation remains a boundary.
    def without_dust(side, image):
        if not side.clusters:
            return side
        for c in side.clusters:
            t, b = max(0, c.y0-height), min(image.upright.shape[0], c.y1+height)
            mask, _, _ = _binarize_strip(image.crop_upright(c.x0, t, c.x1, b), image.bilevel)
            lo, hi = c.y0-t, c.y1-t
            band = mask[lo:hi]
            stats = cv2.connectedComponentsWithStats(band.astype(np.uint8))[2][1:]
            adjacent = np.concatenate((mask[:lo], mask[hi:]))
            if (len(stats) < 3 or not adjacent.size or
                    stats[:, 2:4].max() >= .25*height or
                    np.ptp(stats[:, 1]+stats[:, 3]/2) < .65*height or
                    adjacent.mean() < .4*band.mean()):
                return side
        return replace(side, clusters=(), direct_free_x=side.hard_limit_x)
    before, after = without_dust(before, mirrored), without_dust(after, uimg)
    # A full native component can extend beyond a tight selected rectangle.
    # A page-edge or excluded component remains an immovable boundary.
    limit = min(after.hard_limit_x, right_rule-2)
    if not after.clusters:
        limit = min(limit, after.direct_free_x)
    left_limit = before.hard_limit_x if before.clusters else min(before.hard_limit_x, before.direct_free_x)
    # Keep a visible paper gutter of at least a narrow Latin sidebearing
    # between independent words even when spending their original tracking.
    gap = max(2, round(.18*height))

    def available(edge, clusters, bound):
        cursor = bound-1
        for i in range(len(clusters)-1, -1, -1):
            c = clusters[i]
            previous = clusters[i-1].x1 if i else edge
            keep_gap = max(0, min(gap, c.x0-previous))
            cursor = max(c.x0, cursor-(c.x1-c.x0))-keep_gap
        return max(0, cursor-edge)

    def push(edge, clusters, growth, backward):
        moves = []
        occupied = edge+growth
        for c in clusters:
            keep_gap = max(0, min(gap, c.x0-edge))
            shift = max(0, occupied+keep_gap-c.x0)
            if not shift:
                break
            if backward:
                moves.append((clone_edit._RightCluster(width-c.x1, c.y0, width-c.x0, c.y1), -shift))
            else:
                moves.append((c, shift))
            edge, occupied = c.x1, c.x1+shift
        return moves

    line_left = width-before.clusters[-1].x1 if before.clusters else left
    line_right = after.clusters[-1].x1 if after.clusters else right
    alignment = (_ruled_print_alignment(uimg, (line_left, top, line_right, bottom), right_rule)
                 if before.clusters else align)
    if before.clusters and alignment not in ("right", "center"):
        # The source does not establish a right-aligned/centred line. The
        # previous word and its body samples stay at their original positions.
        left_limit = min(left_limit, before.clusters[0].x0-gap+1)
        before = replace(before, clusters=())
    room_left = available(width-left, before.clusters, left_limit)
    room_right = available(right, after.clusters, limit)
    extra = max(0, math.ceil(run["width"])-(right-left))
    grow_right = min(room_right, extra)
    grow_left = min(room_left, extra-grow_right)
    shifted = push(width-left, before.clusters, grow_left, True) + push(right, after.clusters, grow_right, False)
    growth = clone_edit._AlignedGrowth(alignment if alignment != "auto" else "left", left-grow_left, right+grow_right,
                                       tuple(sorted(shifted, key=lambda item: item[0].x0)))
    # Retained tracking is rigid. Only the new bodies can shrink, always
    # proportionally. Use the actual masks, including their edge samples.
    mutable = [g for g in plans if not g.retained]
    slot = growth.x1-growth.x0
    def body_width(scale):
        return right-left + sum(max(1, round(g.alpha.shape[1]*scale)) if g.alpha is not None
                                else max(1, round(g.advance_px*scale)) for g in mutable)
    return growth, body_width, slot


@clone_edit._scan_operation
def plan_scan_line_shift(
    page: pymupdf.Page,
    rect,
    new_text: str,
    *,
    doc: pymupdf.Document | None = None,
    right_margin: float | None = None,
    align: str = "auto",
    layer_rect=None,
    blank_sample=None,
    blank_bounds=None,
    new_width_pt: float | None = None,
    min_scale_x: float | None = None,
    font_class: str | None = None,
    use_ocr: bool = True,
    spelling: str | None = None,
    ruled_only: bool = False,
) -> ScanShiftPlan | None:
    """Plan a same-line ink-cluster shift on a scanned page (cell-bounded, no wrapping).

    Pure and read-only: does not modify ``page`` or ``doc``.
    """
    r = pymupdf.Rect(rect)
    if r.is_empty or r.is_infinite or not all(map(math.isfinite, r)):
        raise ValueError("a finite nonempty selection is required")
    if any(ord(c) < 32 for c in new_text):
        raise ValueError("replacement must be a single line")
    if min_scale_x is not None and not (0.5 <= min_scale_x <= 1.0):
        raise ValueError("min_scale_x must be between 0.5 and 1.0")

    doc = doc or page.parent
    bboxlog = page.get_bboxlog()
    all_pl = clone_edit.placements(page)
    spans = inspector.text_spans(page, bboxlog)
    info = inspector.classify_region(doc, page, r, spans=spans, plc=all_pl, bboxlog=bboxlog)
    slanted_layer = None
    if info.route == inspector.SCAN_WITH_TEXT_LAYER and layer_rect is None and blank_sample is None:
        from .session import slanted_hidden_words
        from .ui import _slanted_ink_word

        for word in slanted_hidden_words(spans, page.rotation_matrix):
            if not r.contains(word.layer):
                continue
            # A direct source-word selection is unambiguous. Keep arbitrary
            # rectangular selections, including deliberate multiword edits, as-is.
            source_word = any(w[4] == word.text and max(abs(a-b) for a,b in zip(r, w[:4])) < .02
                              for w in page.get_text("words"))
            if source_word and (ink := _slanted_ink_word(page, word)):
                r = pymupdf.Rect(ink[:4])
                slanted_layer = tuple(word.layer)
                break
    if layer_rect is not None:
        band = pymupdf.Rect(layer_rect)
        pad = min(12., rect_to_displayed(page, r).height*.55)
        if (band.is_empty or not (r + (-pad, -pad, pad, pad)).contains(band)
                or not any(s.visibility != "visible" and band.intersects(s.bbox) for s in spans)):
            raise ValueError("hidden text selection does not match the printed run")
    if info.route == inspector.NATIVE_TEXT:
        raise ValueError("selected region contains native visible text; use plan_line_reflow instead")
    if info.route not in (inspector.SCAN_WITH_TEXT_LAYER, inspector.SCAN_IMAGE_ONLY):
        raise ValueError(f"selected region is not a scanned image ({info.route})")

    if align not in ("auto", "center", "right", "left"):
        raise ValueError("unknown alignment")
    printed_fit = blank_sample is None and new_width_pt is None
    if min_scale_x is None:
        min_scale_x = .8 if printed_fit else MIN_HORIZONTAL_SCALE

    _, target_p, _, _, inverted_mask, is_mask, _ = _resolve_scan_target(doc, page, r)
    uimg = _build_upright_image(doc, page, target_p, is_mask=is_mask, inverted_mask=inverted_mask)
    img_w, img_h = uimg.upright_size()

    rect_disp = rect_to_displayed(page, r)
    rx0_f, ry0_f, rx1_f, ry1_f = uimg.disp_to_upright(rect_disp)
    ux0 = max(0, int(math.floor(rx0_f)))
    uy0 = max(0, int(math.floor(ry0_f)))
    ux1 = min(img_w, int(math.ceil(rx1_f)))
    uy1 = min(img_h, int(math.ceil(ry1_f)))
    if ux1 <= ux0 or uy1 <= uy0:
        raise ValueError("selected region lies outside the scanned image")

    hidden_words = [] if blank_sample is not None else _hidden_words_in_display(page, layer_rect)
    # A later edit may select the previous (shorter) rectangle. A single
    # intersecting word is a spelling hint; only measured ink can extend the run.
    candidates = [(word, box) for word, box, _ in hidden_words
                  if rect_disp.contains((box.tl+box.br)/2) and box.intersects(rect_disp)]
    if len(candidates) == 1:
        word, box = candidates[0]
        spelling = spelling or word
        if spelling == word and (box.x0 < rect_disp.x0 or box.x1 > rect_disp.x1):
            left, _, right, _ = uimg.disp_to_upright(box)
            probe = max(0, min(ux0, math.floor(left))), uy0, min(img_w, max(ux1, math.ceil(right))), uy1
            located = clone_edit._recognized_word_slots(uimg, probe, spelling)
            if located and (located.ink_x0 < ux0 or located.ink_x1 > ux1):
                ux0, ux1 = min(ux0, located.ink_x0), max(ux1, located.ink_x1)
                rect_disp = uimg.upright_to_disp_rect(ux0, uy0, ux1, uy1)
                r = rect_from_displayed(page, rect_disp)

    # OCR boxes sometimes include the foot of a barcode above its
    # human-readable number. Stop at the clear horizontal gutter; moving
    # those independent bars with the digits would corrupt the barcode.
    adjacent_top = 0
    if printed_fit:
        ink, _, _ = _binarize_strip(uimg.crop_upright(ux0, uy0, ux1, uy1), uimg.bilevel)
        if ruled_only and ink.any():
            # Horizontal cell fitting cannot measure a column of stacked
            # bodies. Read its gutters on the selected ink before planning.
            x, y, w, h = cv2.boundingRect(ink.astype(np.uint8))
            rows = ink[y:y+h, x:x+w].any(axis=1)
            bands = np.flatnonzero(np.diff(np.pad(rows, 1))).reshape(-1, 2)
            if h > w and sum(b-a >= .35*w for a,b in bands) >= 2:
                return None
        top = ink[0]
        bars = np.count_nonzero(top[1:] & ~top[:-1])
        if bars >= 5:
            gaps = np.flatnonzero(~ink[:(uy1-uy0)//2].any(axis=1))
            if gaps.size >= 2 and np.any(np.diff(gaps) == 1):
                adjacent_top = uy0 + int(gaps[-1])
                uy0 = adjacent_top
    line_h = max(8, uy1 - uy0)
    right_rule, top_rule, bot_rule = _detect_scan_cell_rules(uimg, page, ux0, uy0, ux1, uy1)
    if ruled_only and right_rule is None:
        return None

    # Line vertical band padded slightly, clamped strictly away from horizontal rules.
    v_pad = max(2, int(round(0.18 * line_h)))
    band_y0 = max(adjacent_top, uy0 - v_pad)
    band_y1 = min(img_h, uy1 + v_pad)
    if top_rule is not None:
        band_y0 = max(band_y0, top_rule + 2)
    if bot_rule is not None:
        band_y1 = min(band_y1, bot_rule - 2)
    if band_y1 <= band_y0:
        band_y0, band_y1 = uy0, uy1

    # Right boundary in upright pixels.
    rule_pad_px = max(3, int(round(0.20 * line_h)))
    page_pad_px = max(6, int(round(0.5 * line_h)))
    bound_kind = "page"
    if right_margin is not None:
        rm_px, _, _, _ = uimg.disp_to_upright(pymupdf.Rect(right_margin, rect_disp.y0, right_margin, rect_disp.y1))
        limit_right_px = min(img_w - 2, int(math.floor(rm_px)))
        bound_kind = "cell_rule"
    elif right_rule is not None:
        limit_right_px = max(ux1, right_rule - rule_pad_px)
        bound_kind = "cell_rule"
    else:
        limit_right_px = max(ux1, img_w - page_pad_px)

    # Measure original target ink geometry.
    capitals = bool(spelling and spelling.isascii() and spelling.isalpha() and spelling.isupper())
    base_px, cap_h_px, cjk_h_px, ink_x0, ink_x1, source_ink, paper = _measure_scan_target_ink(
        uimg, ux0, uy0, ux1, uy1, capitals=capitals)
    if blank_sample is None and not uimg.bilevel and len(paper) in (1, 3) and paper.max() < 96:
        ux0 = max(0, ux0 - 2)
        ux1 = min(img_w, ux1 + 2)
    old_ink_w = max(float(ink_x1 - ink_x0), 1.0)

    if blank_bounds is not None:
        limits = uimg.disp_to_upright(rect_to_displayed(page, pymupdf.Rect(blank_bounds)))
        band_y0 = max(band_y0, math.ceil(limits[1]))
        band_y1 = min(band_y1, math.floor(limits[3]))
        limit_right_px = min(limit_right_px, math.floor(limits[2]))
        if band_y1 <= band_y0:
            raise ValueError("blank draft lies outside the scan")

    # Extract shiftable ink clusters to the right of ux1.
    cluster_boxes, eff_limit_px = _extract_right_clusters(uimg, ux1, band_y0, band_y1, limit_right_px, line_h)
    if eff_limit_px < limit_right_px:
        limit_right_px = eff_limit_px
        if bound_kind == "page":
            bound_kind = "column"

    sample_px, blur_sigma = None, None
    fclass = font_class or "sans"
    if blank_sample is not None:
        # A blank insertion stops before the first neighbouring mark. Sample its
        # style at the source location and translate the baseline to the click.
        ref = rect_to_displayed(page, pymupdf.Rect(blank_sample))
        x0, y0, x1, y1 = uimg.disp_to_upright(ref)
        sample_px = (max(0, math.floor(x0)), max(0, math.floor(y0)),
                     min(img_w, math.ceil(x1)), min(img_h, math.ceil(y1)))
        if sample_px[0] >= sample_px[2] or sample_px[1] >= sample_px[3]:
            sample_px = (ux0, uy0, ux1, uy1)
        src_base, cap_h_px, cjk_h_px, *_ = _measure_scan_target_ink(uimg, *sample_px)
        ratio = min(1., (band_y1-band_y0) / max(1., cjk_h_px))
        cap_h_px *= ratio
        cjk_h_px *= ratio
        base_px = (uy0 + uy1) / 2 + ratio*(src_base - (sample_px[1] + sample_px[3]) / 2)
        fclass, blur_sigma = _scan_face_and_blur(uimg.crop_upright(*sample_px), uimg.bilevel)
        ink_x0 = ink_x1 = ux0
        if cluster_boxes:
            limit_right_px = min(limit_right_px, cluster_boxes[0][0] - 1)
        cluster_boxes = []
    measured = None
    if blank_sample is None:
        measured = clone_edit._edit_printed_doc(doc, page.number+1, r, new_text.strip(), use_ocr=use_ocr,
                font_class=font_class, layer_rect=layer_rect, source_word=spelling, measure_only=True)
        fclass = "serif" if measured["metrics"][0].serif else "sans"
    if new_width_pt is not None:
        new_w_px = float(new_width_pt) * uimg.sx
    elif measured is not None:
        new_w_px = measured["width"]
    else:
        new_w_px = _measure_scan_text_px(new_text.strip(), cap_h_px, cjk_h_px, fclass)

    # A measured fixed-pitch substitution keeps the neighbouring words in place
    # when the new ink fits the original cell span at native scale.
    fixed_slot = (measured is not None and measured["metrics"][0].mono and spelling
                  and len(spelling) == len(new_text) and new_w_px <= old_ink_w+1)
    if fixed_slot:
        cluster_boxes = []

    # A right-anchored run grows toward the preceding margin. Use the same
    # background, element and gap checks as the printed-word compositor.
    growth = None
    directional_moves = {}
    if (align != "left" and uimg.axis_aligned and blank_bounds is None and blank_sample is None and right_margin is None
            and not fixed_slot and new_w_px > old_ink_w):
        style = dict(target_bg=paper, target_ink_color=source_ink,
                     target_contrast=float(np.max(np.abs(source_ink-paper))),
                     target_em_px=max(line_h, cjk_h_px/.85, cap_h_px/.72),
                     target_full_h_px=max(cjk_h_px, cap_h_px),
                     fixed_boxes=tuple(pymupdf.Rect(s.bbox) * page.rotation_matrix for s in spans
                                       if s.visibility == "visible"))
        right = clone_edit._scan_line_right_layout(uimg, page, ux0, uy0, ux1, uy1,
                                                   orig_ink_x1=int(ink_x1), **style)
        growth = clone_edit._aligned_growth(uimg, page, (ux0, uy0, ux1, uy1), int(ink_x0),
                                            int(ink_x1), new_w_px, right, align, **style)
        if growth and new_width_pt is None:
            # The clone compositor uses the print's own advances and bearings.
            # Measure those on the pristine page before choosing destinations.
            metrics = measured
            right = clone_edit._scan_line_right_layout(uimg, page, *metrics["bounds"],
                                                       orig_ink_x1=metrics["ink_right"], **style)
            growth = clone_edit._aligned_growth(uimg, page, metrics["bounds"], metrics["ink_left"],
                                                metrics["ink_right"], metrics["width"], right, align, **style)
            if growth:
                new_w_px = metrics["width"]
                base_px, cap_h_px, cjk_h_px = metrics["baseline"], metrics["cap_height"], metrics["cjk_height"]
                ink_x1 = metrics["ink_right"]
                ux0, uy0, ux1, uy1 = metrics["bounds"]
        if growth:
            if growth.shifts:
                band_y0 = min(band_y0, *(c.y0 for c, _ in growth.shifts))
                band_y1 = max(band_y1, *(c.y1 for c, _ in growth.shifts))
            directional_moves = {(c.x0, c.y0, c.x1, c.y1): dx for c, dx in growth.shifts}
            cluster_boxes = list(directional_moves)
            ink_x0 = growth.x0
            limit_right_px = growth.x1
            old_ink_w = growth.x1-growth.x0

    # Compute shift, free paper space, condensing scale, or no_room.
    last_ink_x1 = float(cluster_boxes[-1][2]) if cluster_boxes else float(ink_x1)
    free_right_px = max(0.0, float(limit_right_px) - last_ink_x1)

    available = old_ink_w + free_right_px if cluster_boxes else max(0., limit_right_px - ink_x0)
    if growth is not None:
        free_right_px = 0.
        available = old_ink_w
    retained_room = None
    if align != "left" and printed_fit and measured is not None and right_rule is not None and new_w_px > available:
        fixed = tuple(pymupdf.Rect(span.bbox)*page.rotation_matrix for span in spans if span.visibility == "visible")
        retained_room = _ruled_retained_room(uimg, page, measured, (measured["ink_left"], measured["ink_right"]),
                                             right_rule, source_ink, paper, fixed, align)
    if retained_room:
        growth, body_width, available = retained_room
        directional_moves = {(c.x0, c.y0, c.x1, c.y1): dx for c, dx in growth.shifts}
        cluster_boxes = list(directional_moves)
        for l, t, rgt, b in cluster_boxes:
            band_y0, band_y1 = min(band_y0, t), max(band_y1, b)
        ink_x0 = growth.x0
        limit_right_px = growth.x1
        old_ink_w = available
        free_right_px = 0.
    if growth is None and printed_fit and new_w_px * min_scale_x > available:
        # A right-aligned entry can expand left on the same baseline. Stop
        # at the first ink sample, even for rules and very narrow punctuation.
        left = max(0, ux0 - math.ceil(new_w_px - available) - 2)
        if left < ux0:
            ink, _, _ = _binarize_strip(uimg.crop_upright(left, band_y0, ux0, band_y1), uimg.bilevel)
            occupied = np.flatnonzero(ink.any(axis=0))
            if occupied.size:
                left += int(occupied[-1]) + 1
            # Leave a quarter-em gutter beside the ink of a ruled cell.
            pad = max(2, math.ceil(.25 * line_h)) if occupied.size and right_rule is not None else 2
            move = min(max(0., ux0-left-pad), new_w_px-available)
            ink_x0 -= move
            old_ink_w += move
            available += move
    font_scale = 1.
    if not retained_room and printed_fit and new_w_px * min_scale_x > available:
        sizes = (.975, .95, .925, .90)
        if min_scale_x <= .70:
            sizes += (.875, .85)
        for factor in sizes:
            wanted = measured["width"]*factor if measured else _measure_scan_text_px(
                new_text.strip(), cap_h_px*factor, cjk_h_px*factor, fclass)
            if wanted*min_scale_x <= available or factor == sizes[-1]:
                cap_h_px *= factor
                cjk_h_px *= factor
                new_w_px, font_scale = wanted, factor
                break

    if retained_room:
        minimum = .85 if min_scale_x <= .70 else .90
        font_scale = next((s for s in (1., .975, .95, .925, .90, .875, .85)
                           if s >= minimum and body_width(s) <= available), minimum)
        overflow_px = max(0, body_width(font_scale)-available)
        scale_x = min(1., available/max(1., new_w_px))
        status = "no_room" if overflow_px else "condensed" if scale_x < 1 else "ok"
        shift_px = max(directional_moves.values(), key=abs, default=0)
    elif growth is not None:
        scale_x = min(1., available / new_w_px)
        status = "ok" if scale_x == 1 else ("condensed" if scale_x >= min_scale_x else "no_room")
        shift_px = max(directional_moves.values(), key=abs, default=0)
        overflow_px = max(0., min_scale_x*new_w_px-available)
    elif cluster_boxes:
        delta_px = new_w_px - old_ink_w
        if delta_px <= free_right_px + 1e-4:
            status = "ok"
            scale_x = 1.0
            shift_px = delta_px
            overflow_px = 0.0
        else:
            max_new_w_px = old_ink_w + free_right_px
            req_scale = max_new_w_px / max(new_w_px, 1e-6)
            if req_scale >= min_scale_x - 1e-6:
                status = "condensed"
                scale_x = max(min_scale_x, min(1.0, req_scale))
                shift_px = free_right_px
                overflow_px = 0.0
            else:
                status = "no_room"
                scale_x = min_scale_x
                shift_px = free_right_px
                overflow_px = new_w_px * min_scale_x - max_new_w_px
    else:
        avail_px = max(0.0, float(limit_right_px) - ink_x0)
        shift_px = 0.0
        if new_w_px <= avail_px + 1e-4:
            status = "ok"
            scale_x = 1.0
            overflow_px = 0.0
        elif new_w_px * min_scale_x <= avail_px + 1e-4:
            status = "condensed"
            scale_x = max(min_scale_x, min(1.0, avail_px / max(new_w_px, 1e-6)))
            overflow_px = 0.0
        else:
            status = "no_room"
            scale_x = min_scale_x
            overflow_px = new_w_px * min_scale_x - avail_px

    # Build cluster destinations (floor positive shifts so clusters never overshoot limit_right_px).
    shift_int = int(math.floor(shift_px)) if shift_px > 0 else int(round(shift_px))
    shift_pt = float(shift_int) / uimg.sx
    scan_clusters: list[ScanCluster] = []
    for bx0, by0, bx1, by1 in cluster_boxes:
        d_src = uimg.upright_to_disp_rect(bx0, by0, bx1, by1)
        u_src = rect_from_displayed(page, d_src)
        dx = directional_moves.get((bx0, by0, bx1, by1), shift_int)
        dx0, dx1 = bx0+dx, bx1+dx
        d_dst = uimg.upright_to_disp_rect(dx0, by0, dx1, by1)
        u_dst = rect_from_displayed(page, d_dst)
        scan_clusters.append(
            ScanCluster(
                bbox_px=(bx0, by0, bx1, by1),
                bbox_disp=(round(d_src.x0, 2), round(d_src.y0, 2), round(d_src.x1, 2), round(d_src.y1, 2)),
                bbox_unrot=(round(u_src.x0, 2), round(u_src.y0, 2), round(u_src.x1, 2), round(u_src.y1, 2)),
                dst_bbox_px=(dx0, by0, dx1, by1),
                dst_bbox_unrot=(round(u_dst.x0, 2), round(u_dst.y0, 2), round(u_dst.x1, 2), round(u_dst.y1, 2)),
            )
        )

    # Replacement destination box in upright pixels and unrotated page points.
    scaled_w_px = new_w_px * scale_x
    new_x0_px = max(0, int(math.floor(ink_x0)))
    new_x1_px = min(img_w, max(new_x0_px + 1, int(math.ceil(ink_x0 + scaled_w_px))))
    new_box_px = (new_x0_px, band_y0, new_x1_px, band_y1)
    new_disp = uimg.upright_to_disp_rect(ink_x0, band_y0, ink_x0 + max(scaled_w_px, 1.0), band_y1)
    new_unrot = rect_from_displayed(page, new_disp)

    # Match hidden OCR words (both replaced target word(s) and shifted right-side words).
    has_hidden = bool(hidden_words)
    target_hidden: list[tuple[float, float, float, float]] = []
    shifted_hidden: list[tuple[str, tuple[float, float, float, float], tuple[float, float, float, float]]] = []

    if hidden_words:
        row = pymupdf.Rect(layer_rect) * page.rotation_matrix if layer_rect is not None else rect_disp
        band_disp = uimg.upright_to_disp_rect(ux0, band_y0, max(ux1, limit_right_px), band_y1)
        shift_src_x0_d = uimg.upright_to_disp_rect(cluster_boxes[0][0], band_y0, cluster_boxes[-1][2], band_y1).x0 if cluster_boxes else 0.0
        shift_src_x1_d = uimg.upright_to_disp_rect(cluster_boxes[0][0], band_y0, cluster_boxes[-1][2], band_y1).x1 if cluster_boxes else 0.0
        for htxt, hr_d, hr_u in hidden_words:
            hcx = (hr_d.x0 + hr_d.x1) * 0.5
            hcy = (hr_d.y0 + hr_d.y1) * 0.5
            # OCR spans often cover several baselines. The visual padding
            # used to erase antialiasing is not part of the selected row.
            if not hr_d.y0 <= (row.y0 + row.y1) / 2 <= hr_d.y1 or not band_disp.y0 <= hcy <= band_disp.y1:
                continue
            if rect_disp.x0 - 1.0 <= hcx <= rect_disp.x1 + 1.0:
                target_hidden.append((round(hr_u.x0, 2), round(hr_u.y0, 2), round(hr_u.x1, 2), round(hr_u.y1, 2)))
            elif cluster_boxes and shift_src_x0_d - 2.0 <= hcx <= shift_src_x1_d + 2.0:
                dx = shift_pt
                if growth is not None:
                    px, _, _, _ = uimg.disp_to_upright(pymupdf.Rect(hcx, hcy, hcx, hcy))
                    moves = [move for box, move in directional_moves.items() if box[0]-2 <= px <= box[2]+2]
                    if not moves:
                        continue
                    dx = moves[0] / uimg.sx
                dst_d = pymupdf.Rect(hr_d.x0 + dx,
                                     hr_d.y0, hr_d.x1 + dx,
                                     hr_d.y1)
                dst_u = rect_from_displayed(page, dst_d)
                shifted_hidden.append(
                    (
                        htxt,
                        (round(hr_u.x0, 2), round(hr_u.y0, 2), round(hr_u.x1, 2), round(hr_u.y1, 2)),
                        (round(dst_u.x0, 2), round(dst_u.y0, 2), round(dst_u.x1, 2), round(dst_u.y1, 2)),
                    )
                )

    # Compute overall affected pixel / page box.
    aff_x0 = min(ux0, new_x0_px)
    aff_x1 = max(ux1, new_x1_px)
    if scan_clusters:
        aff_x0 = min(aff_x0, *(min(c.bbox_px[0], c.dst_bbox_px[0]) for c in scan_clusters))
        aff_x1 = max(aff_x1, *(max(c.bbox_px[2], c.dst_bbox_px[2]) for c in scan_clusters))
    aff_x1 = min(img_w, aff_x1)
    aff_disp = uimg.upright_to_disp_rect(aff_x0, band_y0, aff_x1, band_y1)
    aff_unrot = rect_from_displayed(page, aff_disp)

    # Build no_room suggestion if needed.
    overflow_pt = round(overflow_px / uimg.sx, 2)
    max_chars = len(new_text)
    suggestion = ""
    if status == "no_room":
        avail_for_text = (old_ink_w + free_right_px) if cluster_boxes else max(0.0, float(limit_right_px) - ink_x0)
        lo, hi = 0, len(new_text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            w_try = (sum(measured["advances"][:mid])*font_scale if measured else
                     _measure_scan_text_px(new_text[:mid].strip(), cap_h_px, cjk_h_px, fclass)) * min_scale_x
            if w_try <= avail_for_text + 1e-4:
                lo = mid
            else:
                hi = mid - 1
        max_chars = lo
        pct = int(round(min_scale_x * 100))
        where = "cell" if bound_kind == "cell_rule" else ("column" if bound_kind == "column" else "line")
        if retained_room:
            suggestion = (
                f"The retained print and new letters exceed the available {where} by {overflow_pt:.1f} pt "
                f"at {font_scale:.0%} type size with the letter gaps removed. Use a shorter replacement."
            )
        elif max_chars > 0:
            preview = new_text[:max_chars].strip()
            suggestion = (
                f"Replacement exceeds available {where} width on scan by {overflow_pt:.1f} pt even at {pct}% width "
                f"(scans do not wrap); shorten to at most {max_chars} chars (e.g. '{preview}')."
            )
        else:
            suggestion = (
                f"Replacement exceeds available {where} width on scan by {overflow_pt:.1f} pt even at {pct}% width "
                "(scans do not wrap); use a shorter replacement."
            )

    return ScanShiftPlan(
        status=status,
        page_number=page.number + 1,
        rect=(round(r.x0, 2), round(r.y0, 2), round(r.x1, 2), round(r.y1, 2)),
        new_text=new_text,
        target_xref=target_p.xref,
        shift_px=round(shift_px, 2),
        shift_pt=round(shift_pt, 2),
        scale_x=round(scale_x, 6),
        free_right_px=round(free_right_px, 2),
        free_right_pt=round(free_right_px / uimg.sx, 2),
        right_margin_px=float(right_rule-2 if retained_room else right.hard_limit_x if growth else limit_right_px),
        right_bound_kind=bound_kind,
        band_y_px=(band_y0, band_y1),
        edit_box_px=(ux0, uy0, ux1, uy1),
        new_box_px=new_box_px,
        new_rect_unrot=(round(new_unrot.x0, 2), round(new_unrot.y0, 2), round(new_unrot.x1, 2), round(new_unrot.y1, 2)),
        affected_rect_unrot=(round(aff_unrot.x0, 2), round(aff_unrot.y0, 2), round(aff_unrot.x1, 2), round(aff_unrot.y1, 2)),
        clusters=scan_clusters,
        shifted_hidden_words=shifted_hidden,
        target_hidden_rects=target_hidden,
        overflow_pt=overflow_pt,
        max_chars=max_chars,
        suggestion=suggestion,
        baseline_px=base_px,
        cap_h_px=cap_h_px,
        cjk_h_px=cjk_h_px,
        font_class=fclass,
        ink_x0_px=ink_x0,
        ink_x1_px=ink_x1,
        has_hidden_layer=has_hidden,
        blank_sample=sample_px, blur_sigma=blur_sigma, font_scale=font_scale, slanted_layer=slanted_layer,
        alignment=growth.align if growth else "left",
        spelling=spelling, use_ocr=use_ocr, retained_room=bool(retained_room),
    )


def _composite_matte(
    canvas: np.ndarray,
    alpha: np.ndarray,
    paste_x0: int,
    paste_y0: int,
    ink_color: np.ndarray,
    *,
    bilevel: bool,
    cmyk: bool,
    dst_paper: np.ndarray,
) -> None:
    """Alpha-matte ``alpha`` onto float32 ``canvas`` (clipped to bounds, darken-aware)."""
    ch_h, ch_w = canvas.shape[:2]
    gh, gw = alpha.shape[:2]
    x0 = max(0, paste_x0)
    y0 = max(0, paste_y0)
    x1 = min(ch_w, paste_x0 + gw)
    y1 = min(ch_h, paste_y0 + gh)
    if x0 >= x1 or y0 >= y1:
        return
    a = alpha[y0 - paste_y0:y1 - paste_y0, x0 - paste_x0:x1 - paste_x0]
    if not (a > 0.0).any():
        return
    sub = canvas[y0:y1, x0:x1]
    if bilevel:
        sub[...] = np.where(a[..., None] >= 0.5, 0.0, sub)
        return
    a3 = a[..., None]
    lerp = sub * (1.0 - a3) + ink_color[None, None, :] * a3
    if cmyk:
        sub[...] = np.maximum(sub, lerp)
    elif bool(np.all(ink_color <= dst_paper + 15.0)):
        sub[...] = np.minimum(sub, lerp)
    else:
        sub[...] = lerp


def _match_scan_strokes(alpha: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Match a new matte to the optical stroke diameter of the nearby printed sample."""
    def diameter(mask):
        # Oversampling preserves the subpixel widths of antialiased scanner edges.
        smooth = cv2.resize(mask.astype(np.float32), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
        dist = cv2.distanceTransform(np.pad((smooth >= .5).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        ridge = dist[(dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)))]
        return float((3*np.percentile(ridge, 25) + np.median(ridge))/4) / 2 if ridge.size else 0.

    _, darkness, _ = _binarize_strip(source, False)
    ink = darkness[darkness > 10]
    if not ink.size:
        return alpha
    reference = diameter(np.clip(darkness / max(1., np.percentile(ink, 95)), 0, 1))
    current = diameter(alpha)
    if not reference or not current:
        return alpha
    # Opening or closing a full native pixel would overwhelm thin small type.
    # Interpolate the exterior half of a single-pixel dilation or erosion.
    delta = float(np.clip((reference-current)/2, -.5, .5))
    edge = (cv2.dilate if delta > 0 else cv2.erode)(alpha, np.ones((3, 3), np.uint8))
    return alpha + abs(delta)*(edge-alpha)


def _render_scan_replacement_matte(
    text: str,
    cap_h_px: float,
    cjk_h_px: float,
    font_class: str,
    scale_x: float,
    *,
    bilevel: bool,
    sx: float,
    sy: float,
    blur_sigma: float | None = None,
    advances: list | None = None,
) -> tuple[np.ndarray, float] | None:
    """Render ``text`` into an antialiased (or bilevel) alpha matte and baseline offset ``dy_top``."""
    if not text:
        return None
    chain = fonts.resolve("", font_class)
    primary_pil = _calibrate_scan_pil_font(chain.primary, cap_h_px, cjk_h_px, text)
    primary_size = float(getattr(primary_pil, "size", max(8, int(round(cap_h_px / 0.72)))))

    runs = chain.runs(text)
    run_fonts: list[tuple[str, ImageFont.FreeTypeFont, float]] = []
    tot_w = 0.0
    for run in runs:
        if run.path == chain.primary and abs(run.scale - 1.0) < 1e-4:
            pf = primary_pil
        else:
            pf = ImageFont.truetype(fonts._source(run.path), max(6, int(round(primary_size * run.scale))))
        w_r = float(pf.getlength(run.text))
        run_fonts.append((run.text, pf, w_r))
        tot_w += w_r

    pad = max(12, int(round(primary_size)))
    w = max(32, int(math.ceil(tot_w)) + 2 * pad)
    h = max(32, int(round(primary_size * 3.0)))
    ox = float(pad)
    oy = float(int(round(primary_size * 1.8)))

    im = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(im)
    cur_x = ox
    for rtxt, pf, rw_f in run_fonts:
        draw.text((cur_x, oy), rtxt, font=pf, fill=255, anchor="ls")
        cur_x += rw_f

    alpha = np.asarray(im, np.float32) / 255.0
    if bilevel:
        alpha = (alpha >= 0.5).astype(np.float32)
    else:
        sigma = blur_sigma if blur_sigma is not None else 0.45 * math.sqrt(sx * sy) / (300.0 / 72.0)
        if sigma > 0.2:
            alpha = np.clip(cv2.GaussianBlur(alpha, (0, 0), sigma), 0.0, 1.0)

    ays, axs = np.nonzero(alpha > 0.02)
    if ays.size == 0:
        return None
    sy0, sy1 = int(ays.min()), int(ays.max()) + 1
    sx0, sx1 = int(axs.min()), int(axs.max()) + 1
    sub = alpha[sy0:sy1, sx0:sx1].copy()
    if scale_x < 0.995:
        nw = max(1, int(round(sub.shape[1] * scale_x)))
        interp = cv2.INTER_NEAREST if bilevel else cv2.INTER_AREA
        sub = cv2.resize(sub, (nw, sub.shape[0]), interpolation=interp)
        if bilevel:
            sub = (sub >= 0.5).astype(np.float32)
    if advances is not None:
        cur = ox
        for run, font, width in run_fonts:
            import unicodedata
            clusters = []
            for ch in run:
                if clusters and (unicodedata.combining(ch) or ch in ("\ufe0f", "\u200d") or clusters[-1].endswith("\u200d")):
                    clusters[-1] += ch
                else:
                    clusters.append(ch)
            start = 0
            for cluster in clusters:
                start += len(cluster)
                advances.append((cluster, (cur+font.getlength(run[:start])-sx0)/(sx1-sx0)))
            cur += width
    dy_top = float(sy0) - oy
    return sub, dy_top


def _replace_hidden_run(page, regions, insertions, *, separate_words=False):
    """Replace OCR shows in stream order, keeping other rows and visible paint intact."""
    if not regions:
        for token, rect in insertions:
            overlay.insert_hidden_text(page, rect, token)
        return
    hidden = {s.seqno for s in inspector.text_spans(page) if s.visibility != "visible"}
    picked = []
    spans = page.get_texttrace()
    for span in spans:
        if span["seqno"] not in hidden:
            continue
        chars = span["chars"]
        for char in chars:
            box = pymupdf.Rect(char[3])
            # The UI can supply a narrow strip through a word. Require its
            # horizontal centre and vertical overlap, so touching a descender
            # on the preceding row cannot consume it.
            if any((box.tl + box.br) / 2 in r or
                   (r.height <= 1 and r.x0 <= (box.x0 + box.x1) / 2 <= r.x1
                    and box.y0 <= (r.y0+r.y1)/2 <= box.y1) for r in regions):
                picked.append((char, span))
    rotation = page.rotation
    if not picked:
        raise ValueError("hidden selection has no source glyphs")
    doc = page.parent
    invocation = None
    try:
        page.set_rotation(0)
        try:
            data, glyphs, shows, removed, invocation = _remove_native_glyphs(page, picked, include_hidden=True)
            changed = [s for s in shows if any(isinstance(p, _Glyph) and p.marker in removed for p in s.parts)]
            head = changed[0]
            cut = next(i for i, p in enumerate(head.parts) if isinstance(p, _Glyph) and p.marker in removed)
            state = head.state_after
            matrix = state.ctm or pymupdf.Identity
            parent = invocation[2] if invocation else pymupdf.Identity
            first_char, first_span = next(item for item, glyph in zip(picked, glyphs) if glyph is head.parts[cut])
            origin = first_char[2]
            # When the show continues after removed glyphs, resume directly
            # at its first surviving origin. Summing the skipped widths again
            # can round the suffix to the adjacent single-precision coordinate.
            resume_at = cut
            count_removed = 0
            for i in range(cut, len(head.parts)):
                part = head.parts[i]
                if isinstance(part, _Glyph):
                    if part.marker not in removed:
                        break
                    count_removed += 1
                elif part.startswith(b"<"):
                    break
                resume_at = i + 1
            idx = first_span["chars"].index(first_char) + count_removed
            if resume_at < len(head.parts) and idx < len(first_span["chars"]):
                origin = first_span["chars"][idx][2]
            else:
                resume_at = cut
            # Split the source show exactly at the first changed code. After
            # ET/BT, restore both the text line matrix (for a later T*) and
            # the cursor within that line (for the original, untouched suffix).
            tm = head.tlm_after * matrix * parent * pdf_to_page_matrix(page)
            x = (pymupdf.Point(origin) * ~tm).x
            advance = -1000 * x / (state.size * state.hscale / 100)
            prefix = replace(head, parts=head.parts[:cut]).edited(set())
            slot = _Insertion(head.start, matrix, head.tlm_after, False, prefix,
                              b"[" + _number(advance).encode() + b"] TJ\n")
            tail = replace(head, parts=head.parts[resume_at:], prefix=b"")
            edits = [(s.start, s.end, s.edited(removed)) for s in [tail, *changed[1:]]]
        except (ValueError, RuntimeError, KeyError):
            from .native_edit import _redact_selection

            preceding = _prefix_length(spans, picked)
            _redact_selection(page, picked, spans)
            data = page.read_contents()
            slot = _redacted_slot(page, data, preceding)
            invocation, edits = None, []
    finally:
        page.set_rotation(rotation)
    _local_resources(page)
    content = [b"BT 0 Tc 0 Tw 100 Tz 0 Ts ET"]
    for token, rect in insertions:
        font = None
        if separate_words:
            # Moving a suffix removes its original word separator with the
            # old show. Keep the separator explicit even on tightly set lines.
            font = pymupdf.Font("helv") if token.isascii() else fonts.subset_font("korea", token + " ")
            display = rect * page.rotation_matrix
            space = display.width * font.text_length(" ") / font.text_length(token)
            rect = (display + (-space, 0, space, 0)) * page.derotation_matrix
            token = " " + token + " "
        overlay.insert_hidden_text(page, rect, token, font=font)
        content.append(doc.xref_stream(page.get_contents()[-1]))
    addition = b"\n".join(content)
    if invocation:
        # Isolate TextWriter's resource names from the invoking Form's fonts.
        from .native_edit import _replace_invocation

        path, resources, matrix = invocation
        alias = "PatchOCR" + uuid4().hex
        pdf = pymupdf._as_pdf_document(doc)
        page_res = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))
        text_res = mupdf.pdf_new_dict(pdf, 2)
        for key in ("Font", "ExtGState"):
            value = page_res.pdf_dict_gets(key)
            if value.m_internal:
                text_res.pdf_dict_puts(key, value)
        bbox = " ".join(_number(v) for v in page.mediabox)
        ref = overlay.new_stream_object(doc, f"<< /Type /XObject /Subtype /Form /BBox [{bbox}] >>",
                                        addition, compress=True)
        form = mupdf.pdf_new_indirect(pdf, ref, 0)
        form.pdf_dict_puts("Resources", text_res)
        combined, leaf = _replace_invocation(page, path, slot.splice(data, edits, f"/{alias} Do".encode(), matrix))
        scope = mupdf.pdf_copy_dict(resources)
        existing = scope.pdf_dict_gets("XObject")
        objects = mupdf.pdf_copy_dict(existing) if existing.m_internal else mupdf.pdf_new_dict(pdf, 1)
        objects.pdf_dict_puts(alias, form)
        scope.pdf_dict_puts("XObject", objects)
        mupdf.pdf_new_indirect(pdf, leaf, 0).pdf_dict_puts("Resources", scope)
    else:
        combined = slot.splice(data, edits, addition)
    page.set_contents(overlay.new_stream_object(doc, "<<>>", combined, compress=True))


def _sloped_baseline(level, slope, x_ref, bodies=()):
    """The baseline of a tilted line at each place along it.

    ``level`` is the baseline measured around ``x_ref``. When two or more reference
    ``bodies`` (centre x, bottom) are known, their median with the slope removed is
    the level there instead. A baseline measured at one place holds only there.
    """
    if len(bodies) >= 2:
        level = float(np.median([bottom-slope*(x-x_ref) for x, bottom in bodies]))
    return lambda x: level+slope*(x-x_ref)


@clone_edit._scan_operation
def apply_scan_line_shift(
    doc: pymupdf.Document,
    plan: ScanShiftPlan,
    *,
    font_class: str | None = None,
    layer_rect=None,
) -> dict[str, Any]:
    """Apply ``ScanShiftPlan`` to ``doc`` in place (call ``save_incremental`` afterwards)."""
    if not plan.ok:
        raise ValueError(f"no_room: {plan.suggestion}")
    if not 1 <= plan.page_number <= doc.page_count:
        raise ValueError("page number outside document")

    page = doc[plan.page_number - 1]
    r = pymupdf.Rect(plan.rect)
    if plan.slanted_layer is not None:
        from .session import _align_hidden_word

        layer_rect = _align_hidden_word(page, r, plan.slanted_layer)
    top_p, target_p, parent_xref, mask_kind, inverted_mask, is_mask, bgs = _resolve_scan_target(doc, page, r)
    uimg = _build_upright_image(doc, page, target_p, is_mask=is_mask, inverted_mask=inverted_mask)
    img_w, img_h = uimg.upright_size()
    n_ch = uimg.work.shape[2]
    cmyk = n_ch == 4

    ux0, uy0, ux1, uy1 = plan.edit_box_px
    band_y0, band_y1 = plan.band_y_px
    _, _, _, _, _, dst_ink, dst_paper = _measure_scan_target_ink(uimg, *(plan.blank_sample or plan.edit_box_px))

    from . import clone_edit, scan_move

    aff_rect = pymupdf.Rect(plan.affected_rect_unrot)
    imgs = [pl for pl in clone_edit.placements(page) if pl.xref]
    dirty_images = {}
    glyphs, retained, advances = [], [], []
    pigments = []
    replacement = []
    metrics = None
    shifts = [(c.bbox_px, c.dst_bbox_px[0]-c.bbox_px[0]) for c in plan.clusters
              if c.dst_bbox_px != c.bbox_px]
    actual_size = plan.font_scale
    if plan.blank_sample is None:
        run = clone_edit._edit_printed_doc(
            doc, plan.page_number, r, plan.new_text.strip(), use_ocr=plan.use_ocr,
            font_class=font_class or plan.font_class, layer_rect=layer_rect,
            source_word=plan.spelling, measure_only=True,
        )
        metrics = run["metrics"]
        pen = plan.ink_x0_px
        # Keep consecutive retained bearings and tracking in their source frame.
        # The measured plan provides destinations for the neighbouring words.
        positions = []
        frame = metrics.registration.frame
        slope = math.tan(frame.skew) if frame.advance == "x" and not frame.glyph_rot else 0.
        bodies = ()
        if plan.retained_room:
            # The unchanged Latin bodies record the actual common baseline.
            # An OCR crop on speckled paper can extend several samples below it.
            bodies = [(g.source_xy[0]+g.alpha.shape[1]/2, g.source_xy[1]+g.alpha.shape[0]) for g in run["plans"]
                      if g.retained and all(clone_edit.scan_synth.glyph_class(c) in ("cap", "digit", "x", "asc")
                                            for c in g.char)]
        line = _sloped_baseline(run["baseline"], slope, (ux0+ux1)/2, bodies)

        def on_line(x, width):
            return line(x+width/2)
        baseline = line((ux0+ux1)/2)
        has_retained = any(g.retained for g in run["plans"])
        originals = [(g.alpha.shape[0], g.dy_top) if g.alpha is not None and not g.retained else None
                     for g in run["plans"]]
        for g, advance in zip(run["plans"], run["advances"]):
            # For mixed runs the native fit spends inter-letter tracking first.
            # Applying the width ratio to the glyphs here would shrink them twice.
            factor = plan.font_scale if has_retained else plan.font_scale*plan.scale_x
            if g.retained:
                factor = 1.
            if g.alpha is not None and factor < 1:
                g.alpha = cv2.resize(g.alpha, (max(1, round(g.alpha.shape[1]*factor)),
                    max(1, round(g.alpha.shape[0]*factor))), interpolation=cv2.INTER_AREA)
            x = round(pen+(g.bearing-g.core_left)*factor)
            width = g.alpha.shape[1] if g.alpha is not None else 0
            positions.append((x, round(on_line(x, width)+g.dy_top*factor)))
            pen += advance*factor
        if has_retained:
            left, right = plan.new_box_px[0], plan.new_box_px[2]
            if shifts:
                # Registration reserves whole components. A neighbouring word
                # can have less room than its provisional optical rectangle.
                # Fit the replacement to the native destinations before painting.
                reserve = clone_edit._make_gate(doc, page, uimg, r, plan.edit_box_px, aff_rect,
                                                shifts, plan.alignment, plan.new_text, (), metrics=metrics)
                left, right = clone_edit._native_slot(reserve, uimg, page, plan.edit_box_px, left, right)
            fixed_indices = ()
            if plan.retained_room and run["plans"][-1].retained:
                # A prefix typed into free leading stock can leave the entire
                # old suffix at its original phase on the native grid.
                first = next(i for i, g in enumerate(run["plans"]) if g.retained)
                suffix = run["plans"][first:]
                if all(g.retained for g in suffix):
                    old_left = round(suffix[0].source_xy[0])
                    old_right = round(suffix[-1].source_xy[0])+suffix[-1].core_w
                    prefix_width = sum(g.alpha.shape[1] if g.alpha is not None else round(g.advance_px)
                                       for g in run["plans"][:first])
                    if old_left-left >= prefix_width and abs(right-old_right) <= 2:
                        fixed_indices = (suffix[0].source_index,)
                        right = max(right, old_right)
            positions = clone_edit._fit_retained_run(run["plans"], positions, left, right, plan.alignment,
                                                     run["observation"], fixed_indices=fixed_indices)
            for i, (g, original) in enumerate(zip(run["plans"], originals)):
                if original is None:
                    continue
                height, bearing_y = original
                native_height = g.alpha.shape[0]
                if native_height+.5 < height*clone_edit.MIN_SIZE_SCALE*clone_edit.MIN_CONDENSE_X:
                    raise clone_edit.ScanRefusal("no_room", {"reason": "intact_letters_exceed_run"})
                if native_height < round(height*plan.font_scale)-1:
                    actual_size = min(actual_size, native_height/height)
                positions[i] = (positions[i][0], round(on_line(positions[i][0], g.alpha.shape[1])+bearing_y*native_height/height))
        # Collect replacement words from the actual destination bodies. The
        # searchable layer must not inherit the padded peer movement band.
        word = []
        word_box = pymupdf.Rect()
        for g, (px, py) in zip(run["plans"], positions):
            if g.char.isspace():
                if word:
                    replacement.append(("".join(word), rect_from_displayed(page, word_box)))
                    word, word_box = [], pymupdf.Rect()
                continue
            word.append(g.char)
            if g.retained:
                retained.append((g, px, py))
            elif g.alpha is not None:
                glyphs.append((g.char, g.alpha, px, py))
                pigments.append(g.ink_color if g.ink_color is not None else dst_ink)
            if g.alpha is not None:
                gh, gw = g.alpha.shape
                word_box |= uimg.upright_to_disp_rect(px, py, px+gw, py+gh)
        if word:
            replacement.append(("".join(word), rect_from_displayed(page, word_box)))
    else:
        repl_matte = _render_scan_replacement_matte(plan.new_text.strip(), plan.cap_h_px, plan.cjk_h_px,
            font_class or plan.font_class or "sans", plan.scale_x, bilevel=uimg.bilevel, sx=uimg.sx,
            sy=uimg.sy, blur_sigma=plan.blur_sigma, advances=advances)
        if repl_matte is not None:
            alpha, top = repl_matte
            alpha = _match_scan_strokes(alpha, uimg.crop_upright(*plan.blank_sample))
            py = int(np.clip(round(plan.baseline_px+top), band_y0, max(band_y0, band_y1-alpha.shape[0])))
            glyphs.append((plan.new_text.strip(), alpha, round(plan.ink_x0_px), py))
            pigments.append(dst_ink)
            replacement.append((plan.new_text.strip(), pymupdf.Rect(plan.new_rect_unrot)))
    gate = clone_edit._make_gate(doc, page, uimg, r, plan.edit_box_px, aff_rect, shifts,
                                 plan.alignment, plan.new_text, glyphs, blank=plan.blank_sample is not None,
                                 retained=retained, metrics=metrics)
    if glyphs and advances:
        _, alpha, x, y = glyphs[0]
        matrix = ~uimg.m_d2u * page.derotation_matrix * ~pymupdf.Matrix(gate.before.to_page)
        left = 0
        cells = []
        for i, (char, end) in enumerate(advances):
            right = alpha.shape[1] if i+1 == len(advances) else int(np.clip(round(end*alpha.shape[1]), left, alpha.shape[1]))
            if right > left:
                cells.append((char, clone_edit._window_boxes((x+left, y, x+right, y+alpha.shape[0]), matrix, gate.before.shape)))
            left = right
        gate = replace(gate, plan=replace(gate.plan, placements=tuple(cells)))
    gate = clone_edit._apply_transplant(doc, page, gate, uimg, dirty_images, imgs)
    if gate.plan.permitted.any():
        aff_rect |= pymupdf.Rect(scan_move._bounds(gate.plan.permitted)) * pymupdf.Matrix(gate.before.to_page)
    for (_, alpha, px, py), pigment in zip(glyphs, pigments):
        if uimg.upright is not None:
            l, t = max(0, px), max(0, py)
            canvas = uimg.upright[t:py+alpha.shape[0], l:px+alpha.shape[1]]
            alpha = alpha[t-py:t-py+canvas.shape[0], l-px:l-px+canvas.shape[1]]
        else:
            # Project ONLY the new glyph alpha. Moved and stationary source samples
            # have already been handled on the native grid and never go through a warp.
            matrix = pymupdf.Matrix(1, 0, 0, 1, px, py) * ~uimg.m_d2u * uimg.m_d2i
            box = clone_edit._window_boxes((0, 0, alpha.shape[1], alpha.shape[0]), matrix, uimg.work.shape[:2])
            l, t, right, bottom = box
            canvas = uimg.work[t:bottom, l:right]
            mc = pixel_center_matrix(matrix * pymupdf.Matrix(1, 0, 0, 1, -l, -t))
            alpha = cv2.warpAffine(alpha, np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]]),
                                   (right-l, bottom-t),
                                   flags=cv2.INTER_NEAREST if uimg.bilevel else cv2.INTER_LINEAR)
        painted = canvas.astype(np.float32)
        _composite_matte(painted, alpha, 0, 0, pigment, bilevel=uimg.bilevel, cmyk=cmyk, dst_paper=dst_paper)
        canvas[:] = np.rint(painted).clip(0, 255).astype(np.uint8)
    uimg.sync_work_to_raw()
    dirty_images[target_p.xref] = (uimg.raw, is_mask)
    if parent_xref and glyphs:
        old = gate.before
        own = gate.plan.registration.own
        fg = old.layers["fg"]
        if own.any():
            iy, ix = scan_move.layer_indices(old, "fg", *np.nonzero(own))
            color = np.median(fg[iy, ix], axis=0)
            if metrics and len(metrics[0].color) == len(color):
                color = np.asarray(metrics[0].color)
            # Only recolour FG cells actually used by new ink. Moved FG cells
            # have already received the corresponding samples from their source.
            painted = (uimg.work[..., 0] < 128)
            mask = np.zeros_like(painted)
            for _, a, x, y in glyphs:
                to_raw = pymupdf.Matrix(1, 0, 0, 1, x, y) * ~uimg.m_d2u * uimg.m_d2i
                mc = pixel_center_matrix(to_raw)
                mask |= cv2.warpAffine((a > 0).astype(np.uint8),
                    np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]]),
                    (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST).astype(bool)
            clone_edit._contrast_mrc_foreground(doc, page, parent_xref, top_p, aff_rect, dirty_images,
                target_ink=color, paint_mask_raw=painted & mask, mask_placement=target_p)

    if plan.blank_sample is None or gate.plan.moves:
        clone_edit._protect_transplant(doc, gate, uimg, dirty_images)

    # 4. Re-encode modified page image(s) in place.
    mode = "fill" if plan.blank_sample is not None else SCAN_MODE_NAME
    log = provenance.log_entry(page=plan.page_number, rect=aff_rect, mode=mode)
    log["selections"] = [aff_rect]
    encoding_used = clone_edit._reencode_dirty_images(doc, page, dirty_images, imgs, target_p, log,
                                                     gate=gate, exact_target=plan.blank_sample is None)

    # 5. Keep searchable hidden OCR text layer in sync (standard fonts only).
    redact_rects: list[pymupdf.Rect] = []
    if layer_rect is not None:
        redact_rects.append(pymupdf.Rect(layer_rect))
    for tr in plan.target_hidden_rects:
        rr = pymupdf.Rect(tr)
        ins = min(0.4, rr.width * 0.12, rr.height * 0.12)
        redact_rects.append(rr + (ins, ins, -ins, -ins))
    shifted = [(text, old, clone_edit._moved_hidden_rect(gate, old, new))
               for text, old, new in plan.shifted_hidden_words]
    for _, old_r, _ in shifted:
        rr = pymupdf.Rect(old_r)
        ins = min(0.4, rr.width * 0.12, rr.height * 0.12)
        redact_rects.append(rr + (ins, ins, -ins, -ins))

    if not redact_rects and plan.has_hidden_layer:
        ins = min(0.4, r.width * 0.1, r.height * 0.1)
        probe = r + (ins, ins, -ins, -ins)
        if any(probe.intersects(box) for span in inspector.text_spans(page) if span.visibility != "visible"
               for _, _, box in span.chars):
            redact_rects.append(probe)
    insertions = replacement + [(txt, box) for txt, _, box in shifted if txt.strip()]
    insertions.sort(key=lambda item: rect_to_displayed(page, item[1]).x0)
    # A tall OCR box can overlap a shorter glyph on another baseline.
    # Only centres inside the band whose pixels moved belong to this edit.
    redact_rects = [box & aff_rect for box in redact_rects if box.intersects(aff_rect)]
    _replace_hidden_run(page, redact_rects, insertions, separate_words=len(insertions) > 1 or (not cmyk and dst_paper.max() < 96))

    # 6. Mandatory provenance log (never records old/new strings; mode is always "edit-printed").
    overlay.write_raster_log(doc, [log])

    return {
        "scan_gate": clone_edit._gate_hidden(gate, replacement,
            ([tuple(layer_rect)] if layer_rect is not None else plan.target_hidden_rects), shifted),
        "page": plan.page_number,
        "status": plan.status,
        "mode": mode,
        "encoding": encoding_used,
        "shift_px": max((m.shift[0] for m in gate.plan.moves), key=abs, default=0),
        "shift_pt": max((m.shift[0] for m in gate.plan.moves), key=abs, default=0)/uimg.sx,
        "scale_x": plan.scale_x,
        "clusters_shifted": len(plan.clusters),
        "hidden_words_shifted": len(plan.shifted_hidden_words),
        "font_scale": actual_size,
        "size_scale": actual_size,
        "right_bound_kind": plan.right_bound_kind,
        "overflow": False,
        "extra_width_pt": 0.0,
        "suggestion": "",
        "rect": list(aff_rect),
    }


@clone_edit._scan_operation
def edit_scan_document(
    doc: pymupdf.Document,
    page: int,
    rect,
    new_text: str,
    *,
    align: str = "auto",
    use_ocr: bool = True,
    font_class: str | None = None,
    layer_rect=None,
    min_scale_x: float = MIN_HORIZONTAL_SCALE,
    spelling: str | None = None,
) -> dict[str, Any]:
    """Plan and apply a single-line scan shift for ``rect`` on 1-based ``page`` of ``doc``."""
    if not 1 <= page <= doc.page_count:
        raise ValueError("page number outside document")
    pg = doc[page - 1]
    plan = plan_scan_line_shift(
        pg,
        rect,
        new_text,
        doc=doc,
        layer_rect=layer_rect,
        min_scale_x=min_scale_x,
        font_class=font_class,
        use_ocr=use_ocr,
        align=align,
        spelling=spelling,
    )
    if not plan.ok:
        return {
            "scan_gate": (),
            "page": page,
            "status": plan.status,
            "mode": SCAN_MODE_NAME,
            "overflow": True,
            "extra_width_pt": plan.overflow_pt,
            "scale_x": plan.scale_x,
            "max_chars": plan.max_chars,
            "suggestion": plan.suggestion,
            "right_bound_kind": plan.right_bound_kind,
            "clusters_shifted": 0,
        }
    rep = apply_scan_line_shift(doc, plan, font_class=font_class, layer_rect=layer_rect)
    rep["align"] = plan.alignment if align == "auto" else align
    return rep


@scan_face.verified_writes
@scan_face.checked_edit()
def reflow_scan_line(
    src: str,
    dst: str,
    page: int,
    rect,
    new_text: str,
    *,
    font_class: str | None = None,
    align: str = "auto",
    use_ocr: bool = True,
    min_scale_x: float = MIN_HORIZONTAL_SCALE,
) -> dict[str, Any]:
    """Shift a scanned line from ``src`` to ``dst`` in a single incremental PDF revision."""
    if Path(src).resolve() == Path(dst).resolve() or (os.path.exists(dst) and os.path.samefile(src, dst)):
        raise ValueError("refusing to edit the input file in place")
    dst_parent = Path(dst).resolve().parent
    dst_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst_parent) as tmp:
        staged = os.path.join(tmp, "scan_reflow.pdf")
        with overlay.open_copy(src, staged, operation=pdfsec.OP_EDIT_PRINTED) as doc:
            if not 1 <= page <= doc.page_count:
                raise ValueError("page number outside document")
            with clone_edit.writable_jpx(doc[page-1], rect):
                report = edit_scan_document(
                    doc, page, rect, new_text, use_ocr=use_ocr, font_class=font_class, min_scale_x=min_scale_x,
                    align=align,
                )
            if report.get("status") == "no_room":
                return report
            from .clone_edit import _direct_gate
            inputs = report["scan_gate"]
            _direct_gate(doc, report)
            scan_face.readback(inputs, report["scan_gate"])
            overlay.save_incremental(doc)
        os.replace(staged, dst)
    return report
