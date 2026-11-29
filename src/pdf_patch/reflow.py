"""Text reflow for native PDF text layers and single-line ink shifting for scans.

Native text reflow (`plan_line_reflow` / `apply_plan`):
  - Computes new positions for replaced word(s) and every following word on the
    edited line, keeping inter-word spacing, baseline, font, size, and colour.
  - Detects the text block / column right edge from neighbouring lines and table
    cell rules — never crossing a table rule or into another column.
  - Wraps overflow line-by-line into consecutive lines of the same paragraph
    (same left edge and leading inside the same block/cell), consuming the
    paragraph's last-line slack.
  - If the paragraph has no room at 100 % width, condenses horizontally down to
    85 % (`MIN_HORIZONTAL_SCALE`); if it still does not fit, reports `"no_room"`
    with an actionable suggestion.
  - Shorter replacements pull following words left on that line only.
  - Applying a plan removes only the affected text objects (everything else in
    the page stays byte-identical), reuses the original embedded font where
    glyphs exist (fontTools-subsetted fallback chain otherwise), emits reflowed
    words in reading order, and writes a single incremental PDF revision.

Scanned line shift (`plan_scan_line_shift` / `apply_scan_line_shift`):
  - Shifts ink clusters (glyph bitmaps) to the right of the edit into free paper
    space on the same line (bounded by cell rules / other columns), preserving
    paper grain and background via ephemeral alpha matting.
  - Never wraps on scans; condenses the replacement down to 85 % and then
    reports `"no_room"` with a suggestion.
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
from itertools import count
from pathlib import Path
from statistics import median
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from pymupdf import mupdf

from . import erase, fields, fonts, inspector, ocr, overlay, pdfsec, provenance
from .geometry import (
    Placement,
    PixelRect,
    displayed_to_pixel_matrix,
    fmt_matrix,
    page_box,
    pdf_to_page_matrix,
    pixel_center_matrix,
    pixel_to_pixel_matrix,
    placements,
    rect_from_displayed,
    rect_to_displayed,
)

MIN_HORIZONTAL_SCALE = 0.85
NATIVE_MODE_NAME = "edit-native"
SCAN_MODE_NAME = "edit-printed"

_CJK_TO_CAP = 0.72 / 0.86
_HANGUL_BELOW_BASELINE = 0.08
_PUNCT_CHARS = set(".,-·:;~'\"`")
_NO_DESCENDER_LATIN = set("acehkmnorsuvwxz")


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


def _is_latin_cap(ch: str) -> bool:
    return ch.isdigit() or ("A" <= ch <= "Z")


def _is_baseline_anchor(ch: str) -> bool:
    return ch.isdigit() or ("A" <= ch <= "Z") or ch in _NO_DESCENDER_LATIN


def _snap_axis_dir(d: tuple[float, float]) -> tuple[float, float]:
    dx, dy = float(d[0]), float(d[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (1.0, 0.0)
    dx, dy = dx / norm, dy / norm
    if abs(dx) >= abs(dy):
        return (1.0, 0.0) if dx >= 0 else (-1.0, 0.0)
    return (0.0, 1.0) if dy >= 0 else (0.0, -1.0)


def _reading_frame(
    page: pymupdf.Page,
    text_dir: tuple[float, float],
) -> tuple[tuple[float, float], pymupdf.Matrix, pymupdf.Matrix, tuple[float, float]]:
    """Return ``(dir_unrot, to_reading, from_reading, (read_w, read_h))``."""
    ux, uy = _snap_axis_dir(text_dir)
    rm = page.rotation_matrix
    d_disp = pymupdf.Point(ux, uy) * rm - pymupdf.Point(0, 0) * rm
    if abs(d_disp.x - 1.0) < 1e-3 and abs(d_disp.y) < 1e-3:
        return (ux, uy), rm, page.derotation_matrix, (float(page.rect.width), float(page.rect.height))
    pb = page_box(page)
    w, h = float(pb.width), float(pb.height)
    if (ux, uy) == (1.0, 0.0):
        return (1.0, 0.0), pymupdf.Identity, pymupdf.Identity, (w, h)
    # Build an orthonormal transform mapping (ux, uy) -> (+1, 0), (-uy, ux) -> (0, +1).
    if (ux, uy) == (0.0, -1.0):
        m = pymupdf.Matrix(0, 1, -1, 0, h, 0)
        return (ux, uy), m, ~m, (h, w)
    if (ux, uy) == (-1.0, 0.0):
        m = pymupdf.Matrix(-1, 0, 0, -1, w, h)
        return (ux, uy), m, ~m, (w, h)
    m = pymupdf.Matrix(0, -1, 1, 0, 0, w)
    return (ux, uy), m, ~m, (h, w)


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

    @classmethod
    def load(cls, page: pymupdf.Page, info: tuple, owner_xref: int | None = None) -> _Font:
        xref, _, kind, family, name, encoding = info[:6]
        ref = int(info[6]) if len(info) > 6 and info[6] else 0
        pdf = pymupdf._as_pdf_document(page.parent)
        obj = mupdf.pdf_new_indirect(pdf, xref, 0)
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
        return cls(xref, name, re.sub(r"^[A-Z]{6}\+", "", family), kind, length, desc, identity, ref)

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
            if gid <= 0 and self.kind != "Type3":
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
        amount = self.font.width(self.code) + 1000 * spacing / self.state.size
        return _number(-amount).encode()


@dataclass
class _Show:
    start: int
    end: int
    parts: list[bytes | _Glyph]
    prefix: bytes
    bt_index: int
    state_after: _State
    tlm_after: pymupdf.Matrix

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


@dataclass
class _BtBlock:
    index: int
    bt_start: int
    et_end: int
    ctm: pymupdf.Matrix | None
    fill_alpha: float
    stroke_alpha: float
    all_show_ends: list[int] = field(default_factory=list)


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


def _operators(page: pymupdf.Page, data: bytes, owner_xref: int | None = None):
    """Tokenize a PDF content stream with MuPDF's lexer."""
    stream = mupdf.fz_open_buffer(pymupdf.JM_BufferFromBytes(data))
    lex = mupdf.PdfLexbuf(mupdf.PDF_LEXBUF_SMALL)
    args, depth = [], 0
    while True:
        start = stream.fz_tell()
        kind = mupdf.pdf_lex(stream, lex)
        end = stream.fz_tell()
        if kind == mupdf.PDF_TOK_EOF:
            break
        if kind == mupdf.PDF_TOK_OPEN_DICT:
            depth += 1
        if depth:
            depth -= kind == mupdf.PDF_TOK_CLOSE_DICT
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
) -> tuple[list[_Show], dict[int, _BtBlock]]:
    """Index source character codes matching ``selected_gids`` and track ``BT..ET`` blocks."""
    state, stack, shows = _State(), [], []
    markers = count()
    if owner_xref is not None:
        pdf = pymupdf._as_pdf_document(page.parent)
        res_dict = mupdf.pdf_new_indirect(pdf, owner_xref, 0).pdf_dict_gets("Resources")
        if not res_dict.m_internal:
            res_dict = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))
    else:
        res_dict = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))

    bt_counter = 0
    cur_bt: _BtBlock | None = None
    bt_blocks: dict[int, _BtBlock] = {}
    tlm = pymupdf.Identity

    for op, args, end in _operators(page, data, owner_xref=owner_xref):
        if op == "q":
            stack.append(replace(state))
        elif op == "Q" and stack:
            state = stack.pop()
        elif op == "BT":
            bt_counter += 1
            cur_bt = _BtBlock(
                index=bt_counter,
                bt_start=end - 2,
                et_end=end,
                ctm=state.ctm,
                fill_alpha=state.fill_alpha,
                stroke_alpha=state.stroke_alpha,
            )
            tlm = pymupdf.Identity
        elif op == "ET":
            if cur_bt is not None:
                cur_bt.et_end = end
                cur_bt.ctm = state.ctm
                cur_bt.fill_alpha = state.fill_alpha
                cur_bt.stroke_alpha = state.stroke_alpha
                bt_blocks[cur_bt.index] = cur_bt
                cur_bt = None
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
            if cur_bt is not None:
                cur_bt.all_show_ends.append(end)
            font = resources.get(state.font)
            visible = (
                (state.render in (0, 2) and state.fill_alpha > 0)
                or (state.render in (1, 2) and state.stroke_alpha > 0)
            )
            if font and visible and state.size:
                parts = list(_show_parts(operands, state, font, selected_gids, markers))
                if any(isinstance(part, _Glyph) for part in parts):
                    shows.append(
                        _Show(
                            start=args[0][2],
                            end=end,
                            parts=parts,
                            prefix=prefix,
                            bt_index=cur_bt.index if cur_bt is not None else 0,
                            state_after=replace(state),
                            tlm_after=pymupdf.Matrix(tlm),
                        )
                    )
    return shows, bt_blocks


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


def _survivors_form(
    source: bytes,
    form_name_in_page: str,
    tag: str,
    tagged: bytes,
    boxes: list[pymupdf.Rect],
) -> set[int]:
    with pymupdf.open(stream=source) as scratch:
        pg = scratch[0]
        pg.set_rotation(0)
        scratch.xref_set_key(pg.xref, "Annots", "[]")
        # Locate the matching Form XObject inside scratch page resources.
        target_fx = None
        for info in pg.get_xobjects():
            if info[1] == form_name_in_page:
                target_fx = info[0]
                break
        if target_fx is None:
            return set()
        scratch.update_stream(target_fx, tagged, compress=False)
        overlay.redact_text_only(pg, boxes)
        # Redaction may inline or rewrite the Form XObject stream; scan page + all XObjects.
        blob = pg.read_contents()
        for info in pg.get_xobjects():
            try:
                blob += b"\n" + scratch.xref_stream(info[0])
            except Exception:  # noqa: BLE001
                pass
        return {int(s) for s in re.findall(tag.encode() + rb"(\d+)\s+BMC\b", blob)}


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
        return "serif" if mupdf.ll_fz_font_is_serif(font.desc.m_internal.font) else "sans"
    return fields.font_class(fields.fix_mojibake(font.family))


def _fit_face(source: dict[str, fonts.Ink], reference: dict[str, fonts.Ink]) -> tuple[_Fit, float]:
    pairs = [(source[ch], ink) for ch, ink in reference.items() if ch in source]
    if not pairs:
        return _Fit(), float("inf")
    advances = [a.advance / b.advance for a, b in pairs if a.advance and b.advance]
    sx = min(1.5, max(0.65, median(advances))) if advances else 1.0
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
    sx = median(m.advance for m in source) * 1000 / width
    stems = [m.vertical for m in source if m.vertical]
    stroke = fit.stroke
    if stems and ink.vertical:
        lower = 0.93 * median(stems) - ink.vertical * sx
        stroke = min(stroke, max(lower, 0.5 * ink.gap_y * fit.y))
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
        prefix = "".join(chr(65 + b % 26) for b in uuid4().bytes[:6]) + "+"
        for entry in tt["name"].names:
            if entry.nameID in (1, 3, 4, 6, 16):
                entry.string = prefix + entry.toUnicode()
        if "CFF " in tt:
            cff = tt["CFF "].cff
            cff.fontNames[0] = prefix + cff.fontNames[0]
        buf = io.BytesIO()
        tt.save(buf)
    data = buf.getvalue()
    with pymupdf.open() as probe:
        page = probe.new_page()
        page.insert_font(fontname="Probe", fontbuffer=data)
        font = _Font.load(page, page.get_fonts()[0])
        codes = font.codes(text, [])
        if len(codes) != len(set(text)):
            raise _FontEncodingError("installed subset cannot encode the replacement")
    return data, codes


def _install_font(page: pymupdf.Page, data: bytes) -> _Font:
    existing = {f[4] for f in page.get_fonts()}
    index = 1
    while f"PatchFont{index}" in existing:
        index += 1
    name = f"PatchFont{index}"
    page.insert_font(fontname=name, fontbuffer=data)
    return _Font.load(page, next(f for f in page.get_fonts() if f[4] == name))


def _fallback_install(
    pg: pymupdf.Page,
    family: str,
    font_class: str,
    samples: dict[str, fonts.Ink],
    missing: list[str],
) -> dict[str, _Letter]:
    from fontTools.ttLib import TTFont

    chain = fonts.resolve(family, font_class)
    hangul = [m for ch, m in samples.items() if "가" <= ch <= "힣"]
    remaining = dict.fromkeys(missing)
    result: dict[str, _Letter] = {}
    error: Exception | None = None
    same_class = "FormSerifKR" if font_class == "serif" else "FormSansKR"
    preferred = [chain.primary]
    if not chain.exact:
        preferred.extend(p for p in chain.paths if Path(p).name.startswith(same_class))
    groups = [preferred, *([p] for p in chain.paths if p not in preferred)]
    for group in groups:
        if not remaining:
            break
        candidates = []
        faces = dict.fromkeys(face for path in group for face in fonts.style_faces(path))
        for path, number in faces:
            fit, cost = _fit_face(samples, fonts.face_ink(path, number, samples))
            candidates.append((cost, path, number, fit))
        for _, path, number, fit in sorted(candidates, key=lambda item: item[0]):
            with TTFont(fonts._source(path), fontNumber=number, lazy=True) as tt:
                cmap = tt.getBestCmap() or {}
                letters = "".join(ch for ch in remaining if ord(ch) in cmap)
            if not letters:
                continue
            try:
                data, codes = _encoded_subset(path, number, letters)
            except _FontEncodingError as exc:
                error = exc
                continue
            face = _install_font(pg, data)
            syllables = [ch for ch in codes if "가" <= ch <= "힣" and hangul]
            inks = fonts.face_ink(path, number, syllables) if syllables else {}
            for ch, code in codes.items():
                shape = _fit_syllable(fit, hangul, inks.get(ch), face.width(code))
                result[ch] = _Letter(
                    face, code, Path(path).name, chain.exact and path == chain.primary, shape
                )
                del remaining[ch]
            if not remaining:
                break
    if remaining:
        raise error or _FontEncodingError(
            "installed font lacks " + ", ".join(f"U+{ord(ch):04X}" for ch in remaining)
        )
    return result


def _fallback_measure_em(
    family: str,
    font_class: str,
    samples: dict[str, fonts.Ink],
    chars: Sequence[str],
) -> dict[str, float]:
    """Read-only per-character em-normalized advance width matching ``_fallback_install``."""
    from fontTools.ttLib import TTFont

    chain = fonts.resolve(family, font_class)
    hangul = [m for ch, m in samples.items() if "가" <= ch <= "힣"]
    remaining = dict.fromkeys(chars)
    advances: dict[str, float] = {}
    same_class = "FormSerifKR" if font_class == "serif" else "FormSansKR"
    preferred = [chain.primary]
    if not chain.exact:
        preferred.extend(p for p in chain.paths if Path(p).name.startswith(same_class))
    groups = [preferred, *([p] for p in chain.paths if p not in preferred)]
    for group in groups:
        if not remaining:
            break
        candidates = []
        faces = dict.fromkeys(face for path in group for face in fonts.style_faces(path))
        for path, number in faces:
            fit, cost = _fit_face(samples, fonts.face_ink(path, number, samples))
            candidates.append((cost, path, number, fit))
        for _, path, number, fit in sorted(candidates, key=lambda item: item[0]):
            with TTFont(fonts._source(path), fontNumber=number, lazy=True) as tt:
                cmap = tt.getBestCmap() or {}
                em = float(tt["head"].unitsPerEm or 1000)
                hmtx = tt["hmtx"].metrics
                matched = [ch for ch in list(remaining) if ord(ch) in cmap]
                if not matched:
                    continue
                syllables = [ch for ch in matched if "가" <= ch <= "힣" and hangul]
                inks = fonts.face_ink(path, number, syllables) if syllables else {}
                for ch in matched:
                    gname = cmap[ord(ch)]
                    w_raw = hmtx[gname][0] / em
                    shape = _fit_syllable(fit, hangul, inks.get(ch), int(round(w_raw * 1000)))
                    advances[ch] = w_raw * shape.x
                    del remaining[ch]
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
                adv_map = _fallback_measure_em(family, fclass, samples_ink, missing)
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

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "condensed")


# ------------------------------------------------------------------ native extraction & layout geometry
def _visible_spans_and_chars(
    page: pymupdf.Page,
) -> tuple[list[dict], list[tuple[tuple, dict]]]:
    """Return ``(all_spans, visible_chars)`` filtering hidden/transparent/covered text."""
    spans = page.get_texttrace()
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
    for char, span in visible_chars:
        if span.get("wmode"):
            continue
        if _snap_axis_dir(span["dir"]) != reading_dir:
            continue
        ch_str = chr(char[0])
        if ch_str.isspace():
            continue
        r_unrot = pymupdf.Rect(char[3])
        r_read = r_unrot * to_reading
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
                if gap > 0.16 * pair_em:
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
    return lines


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
        dirs = Counter(_snap_axis_dir(s["dir"]) for _, s in visible if not s.get("wmode"))
        reading_dir = dirs.most_common(1)[0][0] if dirs else (1.0, 0.0)
    rdir, to_read, from_read, rsize = _reading_frame(page, reading_dir)
    v_rules, _ = _extract_vector_rules(page, to_read, rsize)
    lines = _build_lines_from_chars(visible, rdir, to_read, from_read, v_rules)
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
        _snap_axis_dir(span["dir"])
        for char, span in visible
        if not span.get("wmode")
        and not chr(char[0]).isspace()
        and (pymupdf.Rect(char[3]).tl + pymupdf.Rect(char[3]).br) * 0.5 in sel
    )
    if not hit_dirs:
        # Fallback to intersection overlap if rect clips a word edge.
        hit_dirs = Counter(
            _snap_axis_dir(span["dir"])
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
            if c in sel_read or inter.get_area() >= 0.35 * wr.get_area():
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
        _snap_axis_dir(span["dir"])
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
        if ln[0].x0 >= t_x1 - 0.5:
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
            raw_gap = (w.x0 - ln[wi - 1].x1) if wi > 0 else None
            gap_b = (
                raw_gap
                if (raw_gap is not None and 0.05 * w.size <= raw_gap <= 2.0 * space_width)
                else space_width
            )
            ln_tokens.append(
                _FlowToken(
                    text=w.text,
                    width=w.width,
                    is_replacement=False,
                    source_word=w,
                    gap_before=gap_b if wi > 0 else None,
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
    )


# ------------------------------------------------------------------ native plan application
def _collect_picked_for_removal(
    page: pymupdf.Page,
    plan: Plan,
) -> tuple[list[tuple[tuple, dict]], list[dict], dict[int, list[int]]]:
    """Match ``plan.removed_words`` back to exact ``page.get_texttrace()`` entries."""
    spans = page.get_texttrace()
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
            all_vis.append((char, span, pymupdf.Rect(char[3]) * plan.to_reading))

    picked: list[tuple[tuple, dict]] = []
    picked_keys: set[tuple[str, tuple]] = set()
    word_picked_indices: dict[int, list[int]] = {}

    for w_idx, w in enumerate(plan.removed_words):
        wr = pymupdf.Rect(w.rect)
        w_indices: list[int] = []
        matched: list[tuple[float, tuple, dict]] = []
        for char, span, cr in all_vis:
            if chr(char[0]).isspace():
                continue
            if _snap_axis_dir(span["dir"]) != plan.reading_dir:
                continue
            c = (cr.tl + cr.br) * 0.5
            if c in (wr + (-0.5, -0.5, 0.5, 0.5)):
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
    for li in plan.affected_lines:
        ln = plan.paragraph_lines[li]
        rem_ln = ln[plan.start:] if li == plan.target_line_index else ln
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
            if _snap_axis_dir(span["dir"]) != plan.reading_dir:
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
) -> tuple[bytes, list[_Glyph], list[_Show], dict[int, _BtBlock], set[int], int | None]:
    """Remove ``picked`` glyphs from page content stream (or Form XObject), keeping all else intact."""
    doc = page.parent
    families = {s["font"] for _, s in picked}
    if "" in families:
        raise ValueError("selected text has no usable source font")

    selected = {(s["font"], c[1]) for c, s in picked}
    boxes = []
    for c, _ in picked:
        r = pymupdf.Rect(c[3])
        boxes.append(r + (r.width * 0.35, r.height * 0.35, -r.width * 0.35, -r.height * 0.35))

    # Build disposable single-page scratch bytes for redaction marker probing.
    with pymupdf.open() as scratch:
        scratch.insert_pdf(doc, from_page=page.number, to_page=page.number, annots=False, links=False)
        source = scratch.tobytes()

    # Try page-level content stream first.
    page_res: dict[str, _Font] = {}
    form_refs: dict[int, dict[str, _Font]] = defaultdict(dict)
    for info in page.get_fonts(full=True):
        if info[2] == "Type0" and doc.xref_get_key(info[0], "DescendantFonts")[0] == "null":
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
    shows, bt_blocks = _shows(page, data, page_res, selected) if page_res else ([], {})
    form_xref: int | None = None

    if shows:
        tagged = _splice_edits(data, [(s.start, s.end, s.tagged(tag)) for s in shows])
        control = _survivors_page(source, tag, tagged, [pymupdf.Rect(-10, -10, -9, -9)])
        removed = control - _survivors_page(source, tag, tagged, boxes)
    elif form_refs:
        # Handle rotated / show_pdf_page PDFs where text lives inside a Form XObject.
        xobj_names = {info[0]: info[1] for info in page.get_xobjects()}
        removed = set()
        for fx, fres in form_refs.items():
            fdata = doc.xref_stream(fx)
            fshows, fbt = _shows(page, fdata, fres, selected, owner_xref=fx)
            if not fshows:
                continue
            ftagged = _splice_edits(fdata, [(s.start, s.end, s.tagged(tag)) for s in fshows])
            fname = xobj_names.get(fx, "")
            if not fname:
                continue
            ctrl = _survivors_form(source, fname, tag, ftagged, [pymupdf.Rect(-10, -10, -9, -9)])
            rem = ctrl - _survivors_form(source, fname, tag, ftagged, boxes)
            if rem:
                data, shows, bt_blocks, removed, form_xref = fdata, fshows, fbt, rem, fx
                break
        if not shows:
            raise ValueError("selected glyphs could not be identified in page or form font resources")
    else:
        raise ValueError("selected glyphs could not be identified in page font resources")

    glyphs = [
        part
        for show in shows
        for part in show.parts
        if isinstance(part, _Glyph) and part.marker in removed
    ]
    expected = Counter((s["font"], c[1]) for c, s in picked)
    actual = Counter(
        (g.font.family, g.font.desc.pdf_font_cid_to_gid(g.font.cid(g.code))) for g in glyphs
    )
    if actual != expected:
        raise ValueError("the character boxes do not isolate the selected visible glyphs")

    by_glyph: dict[tuple[str, int], deque[_Glyph]] = defaultdict(deque)
    for g in glyphs:
        by_glyph[g.font.family, g.font.desc.pdf_font_cid_to_gid(g.font.cid(g.code))].append(g)
    ordered = [by_glyph[s["font"], c[1]].popleft() for c, s in picked]
    return data, ordered, shows, bt_blocks, removed, form_xref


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
) -> bytes:
    """Emit PDF content stream operators for every word in ``plan.placements`` in reading order."""
    inv = ~pdf_to_page_matrix(pg)
    ux, uy = plan.reading_dir
    # In PDF user space (y-up), text reading along (ux, uy) in page space uses Tm = (ux, -uy, uy, ux, e, f).
    tm_prefix = f"{_number(ux)} {_number(-uy)} {_number(uy)} {_number(ux)}"

    # Map original Word id -> list of (picked_char, span, _Glyph) for exact glyph reuse when moving words.
    orig_word_glyphs: dict[int, list[tuple[tuple, dict, _Glyph]]] = {}
    for w_idx, w in enumerate(plan.removed_words):
        idxs = word_picked_indices.get(w_idx, [])
        orig_word_glyphs[id(w)] = [(picked[i][0], picked[i][1], ordered_glyphs[i]) for i in idxs]

    stream: list[str] = []
    opacities: dict[tuple[float, float], str] = {}
    last_key: tuple | None = None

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
        size = em * fit.y
        tz = orig_hscale * scale_x * 100.0 * fit.x / fit.y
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
                f"{eff_mode} Tr {_number(tz)} Tz"
            )
            last_key = key
        p_read = pymupdf.Point(ox_read, base_read + fit.down * em)
        p_unrot = p_read * plan.from_reading
        p_pdf = p_unrot * inv
        stream.append(f"{tm_prefix} {_number(p_pdf.x)} {_number(p_pdf.y)} Tm <{code_hex}> Tj")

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
                    r_read = pymupdf.Rect(char[3]) * plan.to_reading
                    rel_ox = o_read.x - src_w.x0
                    rel_oy = o_read.y - src_w.baseline
                    em = float(r_read.height) or src_w.size
                    orig_hs = float(span["size"]) / em if em > 1e-6 else src_w.hscale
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
                        ox_read=pw.x0 + rel_ox * pw.scale_x,
                        base_read=pw.baseline + rel_oy,
                    )
                continue

        # Replacement word (or fallback if source_word had no direct trace glyph): emit character by character.
        a_r_read = pymupdf.Rect(anchor_char[3]) * plan.to_reading
        em = float(a_r_read.height) or (pw.size or 12.0)
        orig_hs = float(anchor_span["size"]) / em if em > 1e-6 else 1.0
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
            raw_offset += adv

        # Guard against custom approximate font_metrics underestimating actual font width.
        eff_scale_x = pw.scale_x
        if raw_extent > 1e-6 and raw_extent * eff_scale_x > pw.width + 0.25:
            eff_scale_x = max(0.5, pw.width / raw_extent)

        for _, target, off, _ in char_advs:
            emit_glyph(
                font=target.font,
                code_int=target.code,
                fit=target.fit,
                em=em,
                orig_hscale=orig_hs,
                scale_x=eff_scale_x,
                mode=mode,
                fill_span=fill_s,
                stroke_span=stroke_s,
                line_width=lw,
                line_join=lj,
                ox_read=pw.x0 + off * eff_scale_x,
                base_read=pw.baseline,
            )

    if stream:
        stream.append("ET Q")
    return "\n".join(stream).encode("ascii")


def _clone_form_for_page(doc: pymupdf.Document, page: pymupdf.Page, form_xref: int) -> int:
    """Clone ``form_xref`` if referenced by another page, and return the writable xref."""
    users = [
        p.number
        for p in doc
        if any(x[0] == form_xref for x in p.get_xobjects())
    ]
    if len(users) <= 1 and (not users or users[0] == page.number):
        return form_xref
    cloned = overlay.clone_stream_object(doc, form_xref)
    overlay.repoint_page_image(doc, page, form_xref, cloned)
    return cloned


def apply_plan(
    doc: pymupdf.Document,
    plan: Plan,
    *,
    mode: str = NATIVE_MODE_NAME,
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
        picked, spans, word_picked_indices = _collect_picked_for_removal(pg, plan)
        data, ordered_glyphs, shows, bt_blocks, removed, form_xref = _remove_native_glyphs(pg, picked)

        # Build edited stream with ONLY removed glyphs replaced by negative TJ skips.
        show_edits = [
            (s.start, s.end, s.edited(removed))
            for s in shows
            if any(isinstance(g, _Glyph) and g.marker in removed for g in s.parts)
        ]
        stripped_data = _splice_edits(data, show_edits)

        # Verify removal integrity on untouched glyphs BEFORE inserting replacement text.
        if form_xref is None:
            orig_stream_xref = overlay.new_stream_object(
                doc, "<<>>", b"q\n" + stripped_data + b"\nQ\n", compress=True
            )
            pg.set_contents(orig_stream_xref)
        else:
            form_xref = _clone_form_for_page(doc, pg, form_xref)
            doc.update_stream(form_xref, stripped_data, compress=True)
        _check_removal(pg, spans, picked, ordered_glyphs)

        _local_resources(pg)

        # Anchor glyph & span from the first replaced word (for replacement text styling).
        first_w_indices = word_picked_indices.get(0) or [0]
        anchor_idx = first_w_indices[0]
        anchor_char, anchor_span = picked[anchor_idx]
        anchor_glyph = ordered_glyphs[anchor_idx]
        anchor_font = anchor_glyph.font

        # Resolve replacement characters: original embedded font first, fallback chain for missing.
        new_chars = "".join(
            dict.fromkeys(ch for pw in plan.placements if pw.is_replacement for ch in pw.text)
        )
        chosen_new: dict[tuple[str, str], _Letter] = {}
        if new_chars:
            family = fields.fix_mojibake(anchor_font.family)
            observed = [(c[0], c[1]) for s in spans if s["font"] == anchor_font.family for c in s["chars"]]
            codes = anchor_font.codes(new_chars, observed)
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
                codes = anchor_font.codes(new_chars, observed)
            mapping: dict[str, _Letter] = {
                ch: _Letter(anchor_font, code, family) for ch, code in codes.items()
            }
            missing = [ch for ch in new_chars if ch not in codes]
            if missing:
                samples = {
                    chr(c[0]): g.code
                    for (c, _), g in zip(picked, ordered_glyphs)
                    if g.font.name == anchor_font.name and not chr(c[0]).isspace()
                }
                ink = _source_ink(anchor_font, dict(list(samples.items())[:12]))
                mapping.update(_fallback_install(pg, family, _class_from_ink(anchor_font, ink), ink, missing))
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

        # If text came from a Form XObject, also ensure original font resources exist on the page
        # (page-level replacement stream references page /Resources/Font).
        if form_xref is not None:
            needed_fonts = {g.font.name: g.font.xref for g in ordered_glyphs}
            for letter in chosen_new.values():
                needed_fonts[letter.font.name] = letter.font.xref
            if space_letter is not None:
                needed_fonts[space_letter.font.name] = space_letter.font.xref
            for fname, fxref in needed_fonts.items():
                if doc.xref_get_key(pg.xref, f"Resources/Font/{fname}")[0] == "null":
                    doc.xref_set_key(pg.xref, f"Resources/Font/{fname}", f"{fxref} 0 R")

        # Determine inline splice point for exact reading-order extraction (get_text("text") & words).
        modified_shows = [
            s for s in shows if any(isinstance(g, _Glyph) and g.marker in removed for g in s.parts)
        ]
        first_bt_id = modified_shows[0].bt_index if modified_shows else 0
        first_bt = bt_blocks.get(first_bt_id)
        can_splice_inline = False
        outer_ctm: pymupdf.Matrix | None = None
        force_alpha_gs = False

        if form_xref is None and first_bt is not None:
            # Safe inline splice right after first_bt's ET when no untouched text follows inside that BT.
            last_mod_in_bt = max(
                (s.end for s in modified_shows if s.bt_index == first_bt_id), default=0
            )
            has_later_show_in_bt = any(e > last_mod_in_bt for e in first_bt.all_show_ends)
            if not has_later_show_in_bt:
                outer_ctm = first_bt.ctm
                if outer_ctm is None or abs(outer_ctm.a * outer_ctm.d - outer_ctm.b * outer_ctm.c) > 1e-9:
                    can_splice_inline = True
                    force_alpha_gs = (first_bt.fill_alpha != 1.0 or first_bt.stroke_alpha != 1.0)

        repl_stream = _build_native_replacement_stream(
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
            force_alpha_gs=force_alpha_gs,
        )

        if form_xref is None and can_splice_inline and first_bt is not None:
            # Wrap replacement in `q [<~outer_ctm> cm] ... Q` right after first_bt's ET!
            prefix_cm = b""
            if outer_ctm is not None and outer_ctm != pymupdf.Identity:
                prefix_cm = (fmt_matrix(~outer_ctm) + " cm\n").encode("ascii")
            spliced_block = b"\nq\n" + prefix_cm + repl_stream + b"\nQ\n"
            all_edits = [*show_edits, (first_bt.et_end, first_bt.et_end, spliced_block)]
            combined = _splice_edits(data, all_edits)
            combined_xref = overlay.new_stream_object(
                doc, "<<>>", b"q\n" + combined + b"\nQ\n", compress=True
            )
            pg.set_contents(combined_xref)
        elif form_xref is None:
            addition = overlay.new_stream_object(doc, "<<>>", repl_stream, compress=True)
            doc.xref_set_key(pg.xref, "Contents", f"[{orig_stream_xref} 0 R {addition} 0 R]")
        else:
            # Form XObject case: append replacement stream at page level.
            existing_contents = pg.get_contents()
            addition = overlay.new_stream_object(doc, "<<>>", repl_stream, compress=True)
            refs = " ".join(f"{cx} 0 R" for cx in [*existing_contents, addition])
            doc.xref_set_key(pg.xref, "Contents", f"[{refs}]")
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
        "resource": main.font.name,
        "resources": resources,
        "scale_x": plan.scale_x,
        "scale": round(plan.scale_x * 100.0, 2),
        "wrapped_lines": plan.wrapped_lines,
        "pulled_left": plan.pulled_left,
        "removed": len(ordered_glyphs),
        "placed": len(plan.placements),
        "overflow": False,
        "extra_width_pt": 0.0,
        "suggestion": "",
        "right_bound_kind": plan.right_bound_kind,
        "affected_rect": list(plan.affected_rect),
    }


def edit_native_document(
    doc: pymupdf.Document,
    page: int,
    rect,
    new_text: str,
    *,
    align: str = "auto",
    min_scale_x: float = MIN_HORIZONTAL_SCALE,
) -> dict[str, Any]:
    """Plan and apply native-text reflow for ``rect`` on 1-based ``page`` of ``doc``.

    If there is no room even at ``min_scale_x``, returns a ``status="no_room"``
    report with ``suggestion`` and leaves ``doc`` unmodified.
    """
    if not 1 <= page <= len(doc):
        raise ValueError("page number outside document")
    pg = doc[page - 1]
    line_words, start, end = extract_line_words(pg, rect)
    plan = plan_line_reflow(pg, line_words, start, end, new_text, min_scale_x=min_scale_x)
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
    rep = apply_plan(doc, plan)
    rep["align"] = align
    return rep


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
    with tempfile.TemporaryDirectory(dir=dst_parent) as tmp:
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


# ------------------------------------------------------------------ scan line shift models & helpers
@dataclass
class _UprightImage:
    """View of one decoded page image aligned to displayed reading order."""

    placement: Placement
    raw: np.ndarray
    work: np.ndarray
    upright: np.ndarray | None
    m_d2i: pymupdf.Matrix
    m_d2u: pymupdf.Matrix
    sx: float
    sy: float
    bilevel: bool
    inverted_mask: bool
    axis_aligned: bool
    is_mask: bool = False

    def disp_to_upright(self, rect_disp: pymupdf.Rect) -> tuple[float, float, float, float]:
        p0 = pymupdf.Point(rect_disp.x0, rect_disp.y0) * self.m_d2u
        p1 = pymupdf.Point(rect_disp.x1, rect_disp.y1) * self.m_d2u
        return min(p0.x, p1.x), min(p0.y, p1.y), max(p0.x, p1.x), max(p0.y, p1.y)

    def upright_to_disp_rect(self, x0: float, y0: float, x1: float, y1: float) -> pymupdf.Rect:
        inv = ~self.m_d2u
        p0 = pymupdf.Point(x0, y0) * inv
        p1 = pymupdf.Point(x1, y1) * inv
        return pymupdf.Rect(min(p0.x, p1.x), min(p0.y, p1.y), max(p0.x, p1.x), max(p0.y, p1.y))

    def upright_size(self) -> tuple[int, int]:
        if self.upright is not None:
            return self.upright.shape[1], self.upright.shape[0]
        h, w = self.work.shape[:2]
        return w, h

    def crop_upright(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        if self.upright is not None:
            return self.upright[y0:y1, x0:x1].copy()
        m_u2i = ~self.m_d2u * self.m_d2i
        m_patch = pymupdf.Matrix(1, 0, 0, 1, x0, y0) * m_u2i
        mc = pixel_center_matrix(m_patch)
        m23 = np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]], dtype=np.float64)
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        flags = (cv2.INTER_NEAREST if self.bilevel else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
        warped = cv2.warpAffine(
            self.work, m23, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE
        )
        if warped.ndim == 2:
            warped = warped[..., None]
        return warped

    def sync_work_to_raw(self) -> None:
        if self.inverted_mask:
            self.raw[...] = (255 - self.work).astype(np.uint8)
        elif self.work is not self.raw:
            self.raw[...] = self.work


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

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "condensed")


def _mrc_mask_info(doc: pymupdf.Document, xref: int) -> tuple[str | None, int | None]:
    sm_t, sm_v = doc.xref_get_key(xref, "SMask")
    if sm_t == "xref":
        return "smask", int(sm_v.split()[0])
    m_t, m_v = doc.xref_get_key(xref, "Mask")
    if m_t == "xref":
        return "mask", int(m_v.split()[0])
    _, im_v = doc.xref_get_key(xref, "ImageMask")
    if im_v == "true":
        return "imagemask", xref
    return None, None


def _build_upright_image(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    placement: Placement,
    *,
    is_mask: bool = False,
    inverted_mask: bool = False,
) -> _UprightImage:
    _, bpc = doc.xref_get_key(placement.xref, "BitsPerComponent")
    _, imask = doc.xref_get_key(placement.xref, "ImageMask")
    raw = overlay.decode_pixels(doc, placement.xref)
    bilevel = bpc == "1" or imask == "true"
    work = (255 - raw).astype(np.uint8) if inverted_mask else raw
    m = displayed_to_pixel_matrix(page, placement)
    h, w = work.shape[:2]

    if abs(m.b) < 1e-6 and abs(m.c) < 1e-6:
        view = work
        if m.d < 0:
            view = view[::-1, :]
            ey = h - m.f
        else:
            ey = m.f
        if m.a < 0:
            view = view[:, ::-1]
            ex = w - m.e
        else:
            ex = m.e
        sx, sy = abs(m.a), abs(m.d)
        m_d2u = pymupdf.Matrix(sx, 0, 0, sy, ex, ey)
        return _UprightImage(
            placement=placement, raw=raw, work=work, upright=view,
            m_d2i=m, m_d2u=m_d2u, sx=sx, sy=sy,
            bilevel=bilevel, inverted_mask=inverted_mask, axis_aligned=True, is_mask=is_mask,
        )

    if abs(m.a) < 1e-6 and abs(m.d) < 1e-6:
        view = work.swapaxes(0, 1)
        if m.c < 0:
            view = view[::-1, :]
            ey = w - m.e
        else:
            ey = m.e
        if m.b < 0:
            view = view[:, ::-1]
            ex = h - m.f
        else:
            ex = m.f
        sx, sy = abs(m.b), abs(m.c)
        m_d2u = pymupdf.Matrix(sx, 0, 0, sy, ex, ey)
        return _UprightImage(
            placement=placement, raw=raw, work=work, upright=view,
            m_d2i=m, m_d2u=m_d2u, sx=sx, sy=sy,
            bilevel=bilevel, inverted_mask=inverted_mask, axis_aligned=True, is_mask=is_mask,
        )

    sx = math.hypot(m.a, m.b)
    sy = math.hypot(m.c, m.d)
    m_d2u = pymupdf.Matrix(sx, 0, 0, sy, 0.0, 0.0)
    return _UprightImage(
        placement=placement, raw=raw, work=work, upright=None,
        m_d2i=m, m_d2u=m_d2u, sx=sx, sy=sy,
        bilevel=bilevel, inverted_mask=inverted_mask, axis_aligned=False, is_mask=is_mask,
    )


def _resolve_scan_target(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    rect: pymupdf.Rect,
) -> tuple[Placement, Placement, int | None, str | None, bool, bool, list[Placement]]:
    """Resolve the scan image (or MRC mask) placement underlying ``rect``."""
    all_pl = placements(page)
    imgs = [p for p in all_pl if p.bbox.intersects(rect) and p.xref]
    if not imgs:
        raise ValueError("no embedded image XObject under selected region")
    top_p = imgs[-1]
    mask_kind, mask_xref = _mrc_mask_info(doc, top_p.xref)
    if mask_kind is not None and mask_xref is not None:
        m_raw = overlay.decode_pixels(doc, mask_xref)
        mh, mw = m_raw.shape[:2]
        target_p = Placement(
            xref=mask_xref, width=mw, height=mh, matrix=top_p.matrix, bbox=top_p.bbox, seq=top_p.seq
        )
        parent_xref = top_p.xref if mask_kind in ("smask", "mask") else None
        inverted_mask = mask_kind == "smask"
        bgs = [q for q in imgs[:-1] if q.xref not in (mask_xref, parent_xref)]
        is_mask = mask_kind in ("smask", "mask")
    else:
        target_p = top_p
        parent_xref = None
        inverted_mask = False
        bgs = []
        is_mask = False
    return top_p, target_p, parent_xref, mask_kind, inverted_mask, is_mask, bgs


def _estimate_paper(crop: np.ndarray, cmyk: bool) -> np.ndarray:
    flat = crop.reshape(-1, crop.shape[2]).astype(np.float32)
    return np.percentile(flat, 10.0 if cmyk else 90.0, axis=0).astype(np.float32)


def _ink_darkness(crop: np.ndarray, paper: np.ndarray, cmyk: bool) -> np.ndarray:
    a = crop.astype(np.float32)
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


def _hidden_words_in_display(page: pymupdf.Page) -> list[tuple[str, pymupdf.Rect, pymupdf.Rect]]:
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

    out: list[tuple[str, pymupdf.Rect, pymupdf.Rect]] = []
    for ln in lines:
        ln.sort(key=lambda it: it[1].x0)
        med_h = float(median(r.height for _, r in ln))
        cur_txt = [ln[0][0]]
        cur_r = pymupdf.Rect(ln[0][1])
        for ch, r in ln[1:]:
            if r.x0 - cur_r.x1 > 0.22 * max(med_h, r.height, 4.0):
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
        if med_h > 0.78 * rh:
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


def plan_scan_line_shift(
    page: pymupdf.Page,
    rect,
    new_text: str,
    *,
    doc: pymupdf.Document | None = None,
    right_margin: float | None = None,
    new_width_pt: float | None = None,
    min_scale_x: float = MIN_HORIZONTAL_SCALE,
    font_class: str | None = None,
    use_ocr: bool = True,
) -> ScanShiftPlan:
    """Plan a same-line ink-cluster shift on a scanned page (cell-bounded, no wrapping).

    Pure and read-only: does not modify ``page`` or ``doc``.
    """
    r = pymupdf.Rect(rect)
    if r.is_empty or r.is_infinite or not all(map(math.isfinite, r)):
        raise ValueError("a finite nonempty selection is required")
    if any(ord(c) < 32 for c in new_text):
        raise ValueError("replacement must be a single line")
    if not (0.5 <= min_scale_x <= 1.0):
        raise ValueError("min_scale_x must be between 0.5 and 1.0")

    doc = doc or page.parent
    bboxlog = page.get_bboxlog()
    all_pl = placements(page)
    spans = inspector.text_spans(page, bboxlog)
    info = inspector.classify_region(doc, page, r, spans=spans, plc=all_pl, bboxlog=bboxlog)
    if info.route == inspector.NATIVE_TEXT:
        raise ValueError("selected region contains native visible text; use plan_line_reflow instead")
    if info.route not in (inspector.SCAN_WITH_TEXT_LAYER, inspector.SCAN_IMAGE_ONLY):
        raise ValueError(f"selected region is not a scanned image ({info.route})")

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

    line_h = max(8, uy1 - uy0)
    right_rule, top_rule, bot_rule = _detect_scan_cell_rules(uimg, page, ux0, uy0, ux1, uy1)

    # Line vertical band padded slightly, clamped strictly away from horizontal rules.
    v_pad = max(2, int(round(0.18 * line_h)))
    band_y0 = max(0, uy0 - v_pad)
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
    base_px, cap_h_px, cjk_h_px, ink_x0, ink_x1, _, _ = _measure_scan_target_ink(uimg, ux0, uy0, ux1, uy1)
    old_ink_w = max(float(ink_x1 - ink_x0), 1.0)

    # Extract shiftable ink clusters to the right of ux1.
    cluster_boxes, eff_limit_px = _extract_right_clusters(uimg, ux1, band_y0, band_y1, limit_right_px, line_h)
    if eff_limit_px < limit_right_px:
        limit_right_px = eff_limit_px
        if bound_kind == "page":
            bound_kind = "column"

    fclass = font_class or "sans"
    if new_width_pt is not None:
        new_w_px = float(new_width_pt) * uimg.sx
    else:
        new_w_px = _measure_scan_text_px(new_text.strip(), cap_h_px, cjk_h_px, fclass)

    # Compute shift, free paper space, condensing scale, or no_room.
    last_ink_x1 = float(cluster_boxes[-1][2]) if cluster_boxes else float(ink_x1)
    free_right_px = max(0.0, float(limit_right_px) - last_ink_x1)

    if cluster_boxes:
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

    # Build cluster destinations.
    shift_int = int(round(shift_px))
    shift_pt = float(shift_int) / uimg.sx
    scan_clusters: list[ScanCluster] = []
    for bx0, by0, bx1, by1 in cluster_boxes:
        d_src = uimg.upright_to_disp_rect(bx0, by0, bx1, by1)
        u_src = rect_from_displayed(page, d_src)
        dx0, dx1 = bx0 + shift_int, bx1 + shift_int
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
    hidden_words = _hidden_words_in_display(page)
    has_hidden = bool(hidden_words)
    target_hidden: list[tuple[float, float, float, float]] = []
    shifted_hidden: list[tuple[str, tuple[float, float, float, float], tuple[float, float, float, float]]] = []

    if hidden_words:
        band_disp = uimg.upright_to_disp_rect(ux0, band_y0, limit_right_px, band_y1)
        shift_src_x0_d = uimg.upright_to_disp_rect(cluster_boxes[0][0], band_y0, cluster_boxes[-1][2], band_y1).x0 if cluster_boxes else 0.0
        shift_src_x1_d = uimg.upright_to_disp_rect(cluster_boxes[0][0], band_y0, cluster_boxes[-1][2], band_y1).x1 if cluster_boxes else 0.0
        for htxt, hr_d, hr_u in hidden_words:
            hcx = (hr_d.x0 + hr_d.x1) * 0.5
            hcy = (hr_d.y0 + hr_d.y1) * 0.5
            if not (band_disp.y0 - 2.0 <= hcy <= band_disp.y1 + 2.0):
                continue
            if rect_disp.x0 - 1.0 <= hcx <= rect_disp.x1 + 1.0:
                target_hidden.append((round(hr_u.x0, 2), round(hr_u.y0, 2), round(hr_u.x1, 2), round(hr_u.y1, 2)))
            elif cluster_boxes and shift_src_x0_d - 2.0 <= hcx <= shift_src_x1_d + 2.0:
                dst_d = pymupdf.Rect(hr_d.x0 + shift_pt, hr_d.y0, hr_d.x1 + shift_pt, hr_d.y1)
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
            w_try = _measure_scan_text_px(new_text[:mid].strip(), cap_h_px, cjk_h_px, fclass) * min_scale_x
            if w_try <= avail_for_text + 1e-4:
                lo = mid
            else:
                hi = mid - 1
        max_chars = lo
        pct = int(round(min_scale_x * 100))
        where = "cell" if bound_kind == "cell_rule" else ("column" if bound_kind == "column" else "line")
        if max_chars > 0:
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
        right_margin_px=float(limit_right_px),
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
    )


def _extract_cluster_matte(
    uimg: _UprightImage,
    box_px: tuple[int, int, int, int],
) -> tuple[np.ndarray, int, int, np.ndarray] | None:
    """Extract an ephemeral soft alpha matte and ink color for one scan ink cluster."""
    bx0, by0, bx1, by1 = box_px
    img_w, img_h = uimg.upright_size()
    pad = 2 if not uimg.bilevel else 0
    px0 = max(0, bx0 - pad)
    py0 = max(0, by0 - pad)
    px1 = min(img_w, bx1 + pad)
    py1 = min(img_h, by1 + pad)
    if px1 <= px0 or py1 <= py0:
        return None
    crop = uimg.crop_upright(px0, py0, px1, py1)
    n_ch = crop.shape[2]
    ink, dark, paper = _binarize_strip(crop, uimg.bilevel)
    if not ink.any():
        return None
    if uimg.bilevel:
        alpha = ink.astype(np.float32)
        return alpha, px0, py0, np.zeros(n_ch, np.float32)

    dil = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    clean = ~(cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    crop_f = crop.astype(np.float32)
    src_paper = np.median(crop_f[clean], axis=0).astype(np.float32) if int(clean.sum()) >= 8 else paper

    core_d = dark[ink]
    cut = float(np.percentile(core_d, 75))
    dark_core = ink & (dark >= cut)
    src_ink = np.median(crop_f[dark_core if dark_core.any() else ink], axis=0).astype(np.float32)

    vec = src_ink - src_paper
    denom = float(np.dot(vec, vec))
    if denom < 16.0:
        return None
    proj = np.tensordot(crop_f - src_paper[None, None, :], vec, axes=([2], [0])) / denom
    lo = 0.08
    alpha = np.clip((proj - lo) / max(1.0 - lo, 0.25), 0.0, 1.0).astype(np.float32)
    alpha[~dil] = 0.0
    if not (alpha > 0.02).any():
        return None
    return alpha, px0, py0, src_ink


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
        sigma = 0.45 * math.sqrt(sx * sy) / (300.0 / 72.0)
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
    dy_top = float(sy0) - oy
    return sub, dy_top


def apply_scan_line_shift(
    doc: pymupdf.Document,
    plan: ScanShiftPlan,
    *,
    font_class: str | None = None,
) -> dict[str, Any]:
    """Apply ``ScanShiftPlan`` to ``doc`` in place (call ``save_incremental`` afterwards)."""
    if not plan.ok:
        raise ValueError(f"no_room: {plan.suggestion}")
    if not 1 <= plan.page_number <= doc.page_count:
        raise ValueError("page number outside document")

    page = doc[plan.page_number - 1]
    r = pymupdf.Rect(plan.rect)
    top_p, target_p, parent_xref, mask_kind, inverted_mask, is_mask, bgs = _resolve_scan_target(doc, page, r)
    uimg = _build_upright_image(doc, page, target_p, is_mask=is_mask, inverted_mask=inverted_mask)
    img_w, img_h = uimg.upright_size()
    n_ch = uimg.work.shape[2]
    cmyk = n_ch == 4

    ux0, uy0, ux1, uy1 = plan.edit_box_px
    band_y0, band_y1 = plan.band_y_px
    _, _, _, _, _, dst_ink, dst_paper = _measure_scan_target_ink(uimg, ux0, uy0, ux1, uy1)

    # 1. Extract ephemeral alpha mattes for all shifted ink clusters BEFORE erasing.
    cluster_mattes: list[tuple[np.ndarray, int, int, np.ndarray]] = []
    shift_int = int(round(plan.shift_px))
    for cl in plan.clusters:
        m = _extract_cluster_matte(uimg, cl.bbox_px)
        if m is not None:
            alpha, gx0, gy0, c_ink = m
            cluster_mattes.append((alpha, gx0 + shift_int, gy0, c_ink))

    # 2. Render replacement text matte (with horizontal scale_x).
    fclass = font_class or plan.font_class or "sans"
    repl_matte = _render_scan_replacement_matte(
        plan.new_text.strip(),
        plan.cap_h_px,
        plan.cjk_h_px,
        fclass,
        plan.scale_x,
        bilevel=uimg.bilevel,
        sx=uimg.sx,
        sy=uimg.sy,
    )

    # 3. Erase ONLY the old edit region + old cluster source regions (keep destination paper intact!).
    erase_x0 = ux0
    erase_x1 = ux1
    if plan.clusters:
        erase_x1 = max(erase_x1, *(c.bbox_px[2] for c in plan.clusters))
    erase_x1 = min(img_w, erase_x1)

    work_x0 = min(erase_x0, plan.new_box_px[0])
    work_x1 = max(erase_x1, plan.new_box_px[2])
    if plan.clusters:
        work_x1 = max(work_x1, *(c.dst_bbox_px[2] + 2 for c in plan.clusters))
    work_x1 = min(img_w, work_x1)

    seed = zlib.crc32(f"{plan.page_number}|{r.x0:.2f},{r.y0:.2f},{r.x1:.2f},{r.y1:.2f}".encode())
    dirty_images: dict[int, tuple[np.ndarray, bool]] = {}

    if uimg.axis_aligned and uimg.upright is not None:
        erased_full = erase.erase_region(
            np.ascontiguousarray(uimg.upright),
            (erase_x0, band_y0, erase_x1, band_y1),
            protect_lines=True,
            seed=seed,
        )
        # Preserve untouched destination paper to the right of erase_x1!
        canvas = uimg.upright[band_y0:band_y1, work_x0:work_x1].astype(np.float32)
        canvas[:, erase_x0 - work_x0:erase_x1 - work_x0] = erased_full[
            band_y0:band_y1, erase_x0:erase_x1
        ].astype(np.float32)

        # Composite replacement text.
        if repl_matte is not None:
            r_alpha, dy_top = repl_matte
            px = int(round(plan.ink_x0_px)) - work_x0
            py = int(round(plan.baseline_px + dy_top)) - band_y0
            # Clip vertically if antialiasing slightly exceeds band_y.
            gh, gw = r_alpha.shape
            py = int(np.clip(py, 0, max(0, (band_y1 - band_y0) - gh)))
            px = int(np.clip(px, 0, max(0, (work_x1 - work_x0) - gw)))
            _composite_matte(
                canvas, r_alpha, px, py, dst_ink, bilevel=uimg.bilevel, cmyk=cmyk, dst_paper=dst_paper
            )

        # Composite shifted ink clusters onto the preserved background.
        for alpha, dst_x0, dst_y0, c_ink in cluster_mattes:
            _composite_matte(
                canvas,
                alpha,
                dst_x0 - work_x0,
                dst_y0 - band_y0,
                c_ink,
                bilevel=uimg.bilevel,
                cmyk=cmyk,
                dst_paper=dst_paper,
            )

        uimg.upright[band_y0:band_y1, work_x0:work_x1] = np.rint(canvas).clip(0, 255).astype(np.uint8)
        uimg.sync_work_to_raw()
        dirty_images[target_p.xref] = (uimg.raw, uimg.is_mask)
    else:
        # Oblique placement fallback.
        aff_r = pymupdf.Rect(plan.affected_rect_unrot)
        pr = overlay.inward_pixels(target_p, aff_r)
        quad = overlay.inward_mask(target_p, aff_r, pr)
        canvas = uimg.crop_upright(work_x0, band_y0, work_x1, band_y1).astype(np.float32)
        er_sub = erase.erase_region(
            canvas.astype(np.uint8),
            (erase_x0 - work_x0, 0, erase_x1 - work_x0, band_y1 - band_y0),
            protect_lines=True,
            seed=seed,
        )
        canvas[:, erase_x0 - work_x0:erase_x1 - work_x0] = er_sub[:, erase_x0 - work_x0:erase_x1 - work_x0].astype(
            np.float32
        )
        if repl_matte is not None:
            r_alpha, dy_top = repl_matte
            px = int(round(plan.ink_x0_px)) - work_x0
            py = int(round(plan.baseline_px + dy_top)) - band_y0
            _composite_matte(
                canvas, r_alpha, px, py, dst_ink, bilevel=uimg.bilevel, cmyk=cmyk, dst_paper=dst_paper
            )
        for alpha, dst_x0, dst_y0, c_ink in cluster_mattes:
            _composite_matte(
                canvas,
                alpha,
                dst_x0 - work_x0,
                dst_y0 - band_y0,
                c_ink,
                bilevel=uimg.bilevel,
                cmyk=cmyk,
                dst_paper=dst_paper,
            )
        m_u2i = ~uimg.m_d2u * uimg.m_d2i
        m_p2r = pymupdf.Matrix(1, 0, 0, 1, work_x0, band_y0) * m_u2i * pymupdf.Matrix(1, 0, 0, 1, -pr.x0, -pr.y0)
        mc = pixel_center_matrix(m_p2r)
        m23 = np.array([[mc.a, mc.c, mc.e], [mc.b, mc.d, mc.f]], dtype=np.float64)
        warped = cv2.warpAffine(
            np.rint(canvas).clip(0, 255).astype(np.uint8),
            m23,
            (pr.width, pr.height),
            flags=(cv2.INTER_NEAREST if uimg.bilevel else cv2.INTER_LINEAR),
            borderMode=cv2.BORDER_TRANSPARENT,
            dst=uimg.work[pr.y0:pr.y1, pr.x0:pr.x1].copy(),
        )
        if warped.ndim == 2:
            warped = warped[..., None]
        if quad is not None:
            np.copyto(uimg.work[pr.y0:pr.y1, pr.x0:pr.x1], warped, where=quad[..., None])
        else:
            uimg.work[pr.y0:pr.y1, pr.x0:pr.x1] = warped
        uimg.sync_work_to_raw()
        dirty_images[target_p.xref] = (uimg.raw, uimg.is_mask)

    # Ensure MRC foreground image carrying an SMask/Mask is dark under new ink.
    aff_rect = pymupdf.Rect(plan.affected_rect_unrot)
    if parent_xref is not None and (repl_matte is not None or cluster_mattes):
        fg_full = overlay.decode_pixels(doc, parent_xref)
        fpr = overlay.inward_pixels(top_p, aff_rect)
        if not fpr.is_empty():
            fg_sub = fg_full[fpr.y0:fpr.y1, fpr.x0:fpr.x1]
            fg_n = fg_sub.shape[2]
            luma = (255.0 - fg_sub[..., 3]) if fg_n == 4 else fg_sub.mean(axis=2)
            if float(np.percentile(luma, 50)) > 155.0:
                color = [0, 0, 0, 225] if fg_n == 4 else [30] * fg_n
                quad = overlay.inward_mask(top_p, aff_rect, fpr)
                np.copyto(fg_sub, np.array(color, np.uint8), where=True if quad is None else quad[..., None])
                dirty_images[parent_xref] = (fg_full, False)

    # 4. Re-encode modified page image(s) in place.
    log = provenance.log_entry(page=plan.page_number, rect=aff_rect, mode=SCAN_MODE_NAME)
    log["selections"] = [aff_rect]
    encoding_used = ""
    all_imgs = [p for p in placements(page) if p.xref]
    for xref, (pix_arr, _) in sorted(dirty_images.items(), key=lambda kv: kv[1][1]):
        dest, enc = overlay.reencode_for_page(doc, page, xref, pix_arr)
        pl = target_p if xref == target_p.xref else next(p for p in all_imgs if p.xref == xref)
        overlay.log_image_changes(doc, dest, pl, [log])
        if xref == target_p.xref:
            encoding_used = enc

    # 5. Keep searchable hidden OCR text layer in sync (standard fonts only).
    redact_rects: list[pymupdf.Rect] = []
    for tr in plan.target_hidden_rects:
        rr = pymupdf.Rect(tr)
        ins = min(0.4, rr.width * 0.12, rr.height * 0.12)
        redact_rects.append(rr + (ins, ins, -ins, -ins))
    for _, old_r, _ in plan.shifted_hidden_words:
        rr = pymupdf.Rect(old_r)
        ins = min(0.4, rr.width * 0.12, rr.height * 0.12)
        redact_rects.append(rr + (ins, ins, -ins, -ins))

    if redact_rects:
        overlay._materialize_page_resources(page)
        overlay.redact_text_only(page, redact_rects)
    elif plan.has_hidden_layer:
        ins = min(0.4, r.width * 0.1, r.height * 0.1)
        overlay._materialize_page_resources(page)
        overlay.redact_text_only(page, [r + (ins, ins, -ins, -ins)])

    if plan.new_text.strip():
        overlay.insert_hidden_text(page, pymupdf.Rect(plan.new_rect_unrot), plan.new_text.strip())
    for htxt, _, new_r in plan.shifted_hidden_words:
        if htxt.strip():
            overlay.insert_hidden_text(page, pymupdf.Rect(new_r), htxt.strip())

    # 6. Mandatory provenance log (never records old/new strings; mode is always "edit-printed").
    overlay.write_raster_log(doc, [log])

    return {
        "page": plan.page_number,
        "status": plan.status,
        "mode": SCAN_MODE_NAME,
        "encoding": encoding_used,
        "shift_px": plan.shift_px,
        "shift_pt": plan.shift_pt,
        "scale_x": plan.scale_x,
        "clusters_shifted": len(plan.clusters),
        "hidden_words_shifted": len(plan.shifted_hidden_words),
        "right_bound_kind": plan.right_bound_kind,
        "overflow": False,
        "extra_width_pt": 0.0,
        "suggestion": "",
        "rect": list(plan.affected_rect_unrot),
    }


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
        min_scale_x=min_scale_x,
        font_class=font_class,
        use_ocr=use_ocr,
    )
    if not plan.ok:
        return {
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
    rep = apply_scan_line_shift(doc, plan, font_class=font_class)
    rep["align"] = align
    return rep


def reflow_scan_line(
    src: str,
    dst: str,
    page: int,
    rect,
    new_text: str,
    *,
    font_class: str | None = None,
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
            report = edit_scan_document(
                doc, page, rect, new_text, use_ocr=use_ocr, font_class=font_class, min_scale_x=min_scale_x
            )
            if report.get("status") == "no_room":
                return report
            overlay.save_incremental(doc)
        os.replace(staged, dst)
    return report
