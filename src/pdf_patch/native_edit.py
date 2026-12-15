"""Edit a native text run, preserving the previous PDF revision."""

from __future__ import annotations

import io
import math
import os
import re
import tempfile
from collections import Counter, defaultdict, deque
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path
from statistics import median
from threading import Lock
from uuid import uuid4

import numpy as np
import pymupdf
from fontTools import subset
from fontTools.ttLib import TTFont, TTLibError
from pymupdf import mupdf

from . import fields, fonts, inspector, overlay, provenance, pdfsec


def _number(value: float) -> str:
    return f"{value:.9f}".rstrip("0").rstrip(".") or "0"


def _pdf_name(name: str) -> str:
    return "/" + "".join(chr(b) if 33 <= b <= 126 and b not in b"#%()/<>[]{}"
                         else f"#{b:02X}" for b in name.encode("utf8", "surrogateescape"))


@contextmanager
def _resource_stack(page: pymupdf.Page, resources=None):
    """Keep borrowed resource pointers alive while MuPDF loads fonts or inline images."""
    if resources is None:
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
    has_unicode_cmap: bool | None = None
    declared_weight: tuple[float | None, float | None] = (None, None)

    @classmethod
    def load(cls, page: pymupdf.Page, info: tuple) -> _Font:
        xref, _, kind, family, name, encoding = info[:6]
        pdf = pymupdf._as_pdf_document(page.parent)
        if xref:
            obj = mupdf.pdf_new_indirect(pdf, xref, 0)
        else:
            # Direct font dictionaries have xref 0 in get_fonts(). Loading the
            # null indirect object silently gives MuPDF's proportional fallback,
            # which introduces extraction gaps in monospaced text.
            resources = mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this))
            obj = resources.pdf_dict_gets("Font").pdf_dict_gets(name)
        with _resource_stack(page) as resources:
            desc = mupdf.PdfFontDesc(mupdf.ll_pdf_load_font(pdf.m_internal, resources.m_internal,
                                                          obj.m_internal))
        # texttrace uses MuPDF's font name. This can be the embedded PostScript
        # name even when the PDF BaseFont includes spaces or a style suffix.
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
                not mapping.m_internal or mapping.pdf_to_name() == "Identity")
        length = 1 if kind != "Type0" else (2 if encoding == "Identity-H" else 0)
        return cls(xref, name, re.sub(r"^[A-Z]{6}\+", "", family), kind, length, desc, identity,
                   declared_weight=fonts.pdf_weight(obj, desc))

    def cid(self, code: int) -> int:
        return mupdf.ll_pdf_lookup_cmap(self.desc.m_internal.encoding, code)

    def width(self, code: int) -> int:
        return mupdf.ll_pdf_lookup_hmtx(self.desc.m_internal, self.cid(code)).w

    def pieces(self, blob: bytes):
        """Split a text-show string at its font's actual codespace boundaries."""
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
            decoded = mupdf.ll_pdf_decode_cmap(self.desc.m_internal.encoding,
                                               mupdf.python_buffer_data(view),
                                               mupdf.python_buffer_data(view[size:]))
            if decoded == (size, code):
                return blob
        raise ValueError("source code outside the font's codespace")

    def codes(self, text: str, observed: list[tuple[int, int]]) -> dict[str, int]:
        """Reverse the effective ToUnicode CMap; subset CMaps can list empty glyphs."""
        from .reflow import _unicode_glyph

        wanted = set(map(ord, text))
        found = {}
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
        # MuPDF has already parsed bfchar, bfrange (including arrays), and usecmap.
        # Its font descriptor's ToUnicode maps *CIDs*, after the Encoding CMap.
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
                # A simple font without ToUnicode uses its own encoding / Differences.
                gid = self.desc.pdf_font_cid_to_gid(cid)
                name = mupdf.ll_fz_get_glyph_name2(fd.font, gid)
                u = mupdf.fz_unicode_from_glyph_name(name) if name else -1
            else:
                continue
            if u in wanted and u not in found:
                take(u, code)
        return {chr(u): code for u, code in found.items()}


def _selection(page: pymupdf.Page, rect: pymupdf.Rect) -> tuple[list, list, list]:
    from .reflow import _native_spans

    spans = _native_spans(page)
    type3 = {name for f in page.get_fonts(full=True) if f[2] == "Type3" for name in (f[3], f[4])}
    paints = page.get_bboxlog()
    last_cover = max((i for i, (op, _) in enumerate(paints)
                      if op in inspector.COVERING_IMAGE_EVENTS), default=-1)
    covered = set()
    if any(s["seqno"] < last_cover and s["type"] != 3 for s in spans):
        covered = {(s.seqno, ord(c), origin) for s in inspector.text_spans(page, paints)
                   if s.visibility == "under_image" for c, origin, _ in s.chars}
    picked, neighbours = [], []
    seen = set()
    for span in spans:
        if span["opacity"] <= 0:
            continue
        if span["type"] == 3:
            # Some Hancom Type3 CharProcs paint paths and then emit an ignore-text
            # callback for extraction. The source Tr is checked again before removal.
            i = span["seqno"] - 1
            if (span["font"] not in type3 or i < 0 or paints[i][0] not in
                    ("fill-path", "stroke-path", "fill-image", "fill-image-mask") or
                    not pymupdf.Rect(paints[i][1]).intersects(span["bbox"])):
                continue
        for char in span["chars"]:
            if (span["seqno"], char[0], char[2]) in covered:
                continue
            key = (span["font"], char)
            box = pymupdf.Rect(char[3])
            if (box.tl + box.br) * .5 not in rect:
                if not chr(char[0]).isspace():
                    neighbours.append(box)
            elif key not in seen:
                picked.append((char, span))
                seen.add(key)
    if not picked:
        raise ValueError("no visible native characters in the rectangle")
    main = max(picked, key=lambda item: item[1]["size"])
    dx, dy = main[1]["dir"]
    picked.sort(key=lambda item: dx * item[0][2][0] + dy * item[0][2][1])
    for c, span in picked:
        offset = abs(dx * (c[2][1] - main[0][2][1]) - dy * (c[2][0] - main[0][2][0]))
        # Superscript reference numbers can belong to the same extracted word.
        limit = (.7 if span["size"] < .85 * main[1]["size"] else .2) * main[1]["size"]
        if math.dist(span["dir"], (dx, dy)) > .01 or span["wmode"] or offset > limit:
            raise ValueError("select a single horizontal line")
    return picked, neighbours, spans


def _name(raw: bytes) -> str:
    value = re.sub(rb"#([\da-fA-F]{2})", lambda m: bytes.fromhex(m[1].decode()), raw[1:])
    return value.decode("utf8", "surrogateescape")


def _operators(page, data: bytes, scope=None):
    """Tokenize with MuPDF so strings, comments and inline image samples stay opaque."""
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
            with _resource_stack(page, scope) as resources:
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


def _redact(page: pymupdf.Page, boxes: list[pymupdf.Rect]) -> None:
    overlay.redact_text_only(page, boxes)


def _survivors(source: bytes, tag: str, tagged: bytes, boxes: list) -> set[int]:
    # Use a disposable page. Whole-page redaction normalizes even untouched TJ
    # adjustments (Hancom Tz != 100), and can consume pre-existing annotations.
    with pymupdf.open(stream=source) as scratch:
        pg = scratch[0]
        scratch.xref_set_key(pg.xref, "Annots", "[]")
        pg.set_contents(overlay.new_stream_object(scratch, "<<>>", tagged))
        _redact(pg, boxes)
        return {int(s) for s in re.findall(tag.encode() + rb"(\d+)\s+BMC\b", pg.read_contents())}


def _remove(page: pymupdf.Page, picked: list, marker: bytes):
    from . import reflow

    doc = page.parent
    families = {s["font"] for _, s in picked}
    res = {}
    for info in page.get_fonts(full=True):
        if info[-1]:
            continue
        if info[0] and info[2] == "Type0" and doc.xref_get_key(info[0], "DescendantFonts")[0] == "null":
            if "" not in families or not hasattr(mupdf, "ll_pdf_load_hail_mary_font"):
                continue
            # MuPDF interprets a broken CID font using this simple font. Its
            # widths identify the painted bytes without normalizing the page.
            pdf = pymupdf._as_pdf_document(doc)
            desc = mupdf.PdfFontDesc(mupdf.ll_pdf_load_hail_mary_font(pdf.m_internal))
            font = _Font(info[0], info[4], "", "substitute", 1, desc, False)
        else:
            font = _Font.load(page, info)
        if font.family in families:
            res[font.name] = font
    selected = {(s["font"], c[1]) for c, s in picked}
    data = page.read_contents()
    tag = "PdfPatch" + uuid4().hex
    shows = reflow._shows(page, data, res, selected)
    if not shows:
        raise ValueError("selected glyphs could not be identified in page font resources")
    tagged = reflow._splice_edits(data, [(s.start, s.end, s.tagged(tag)) for s in shows])
    boxes = []
    for c, _ in picked:
        r = pymupdf.Rect(c[3])
        # Redaction is intersection-based. A small central rectangle avoids
        # touching the overlapping advance boxes of tightly tracked neighbours.
        boxes.append(r + (r.width * .35, r.height * .35, -r.width * .35, -r.height * .35))
    # Earlier operations in a session may have introduced new font resources.
    # Serializing the working document clears MuPDF's dirty-object tracking
    # and can omit an earlier fill's new font from the final incremental save.
    with pymupdf.open() as scratch:
        scratch.insert_pdf(doc, from_page=page.number, to_page=page.number, annots=False, links=False)
        source = scratch.tobytes()
    control = _survivors(source, tag, tagged, [pymupdf.Rect(-10, -10, -9, -9)])
    expected = Counter((s["font"], c[1]) for c, s in picked)
    for fraction in (None, .5, .7, .3):
        if fraction is not None:
            # A neighbouring .notdef often overlaps a tightly tracked visible
            # letter. Probe a narrow interior strip; keep exact glyph-count and
            # downstream survivor-position checks for every candidate.
            boxes = []
            for c, _ in picked:
                r = pymupdf.Rect(c[3])
                x = r.x0 + fraction * r.width
                boxes.append(pymupdf.Rect(x - .02*r.width, r.y0 + .45*r.height,
                                          x + .02*r.width, r.y1 - .45*r.height))
        removed = control - _survivors(source, tag, tagged, boxes)
        glyphs = [part for show in shows for part in show.parts
                  if isinstance(part, reflow._Glyph) and part.marker in removed]
        actual = Counter((g.font.family, g.font.desc.pdf_font_cid_to_gid(g.font.cid(g.code))) for g in glyphs)
        if actual == expected:
            break
    else:
        raise ValueError("the character boxes do not isolate the selected visible glyphs")
    by_glyph = defaultdict(deque)
    for g in glyphs:
        by_glyph[g.font.family, g.font.desc.pdf_font_cid_to_gid(g.font.cid(g.code))].append(g)
    ordered = [by_glyph[s["font"], c[1]].popleft() for c, s in picked]
    slot, edits = reflow._split_replacement(page, shows, removed, ordered, picked)
    return slot.splice(data, edits, marker), ordered


class _FontEncodingError(ValueError):
    """The face cannot provide every requested glyph in a PDF."""


def _encoded_subset(path: str, number: int, text: str) -> tuple[bytes, dict[str, int]]:
    with TTFont(fonts._source(path), fontNumber=number) as tt:
        missing = set(map(ord, text)) - (tt.getBestCmap() or {}).keys()
        if missing:
            raise _FontEncodingError("installed font lacks " + ", ".join(f"U+{u:04X}" for u in sorted(missing)))
        options = subset.Options()
        options.drop_tables.append("meta")
        sub = subset.Subsetter(options=options)
        sub.populate(text=text)
        sub.subset(tt)
        fonts._distinct_glyph_ids(tt)
        # PDF subset names must distinguish separate glyph sets of the same face.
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
    # A Unicode cmap entry can still point to an empty outline or lose its
    # mapping in PDF. Check the actual embedding before adding it to the edit.
    with pymupdf.open() as probe:
        page = probe.new_page()
        page.insert_font(fontname="Probe", fontbuffer=data)
        font = _Font.load(page, page.get_fonts()[0])
        codes = font.codes(text, [])
        if len(codes) != len(set(text)):
            raise _FontEncodingError("installed subset cannot encode the replacement")
    return data, codes


def _install(page: pymupdf.Page, data: bytes) -> _Font:
    existing = {f[4] for f in page.get_fonts()}
    index = 1
    while f"PatchFont{index}" in existing:
        index += 1
    name = f"PatchFont{index}"
    page.insert_font(fontname=name, fontbuffer=data)
    return _Font.load(page, next(f for f in page.get_fonts() if f[4] == name))


def _local_resources(page: pymupdf.Page) -> None:
    pdfpage = pymupdf._as_pdf_page(page.this)
    resources = mupdf.pdf_copy_dict(mupdf.pdf_page_resources(pdfpage))
    for key in ("Font", "ExtGState"):
        item = resources.pdf_dict_gets(key)
        if item.m_internal:
            resources.pdf_dict_puts(key, mupdf.pdf_copy_dict(item))
    pdfpage.obj().pdf_dict_puts("Resources", resources)


def _limits(page, old, neighbours, baseline, em, frame=pymupdf.Identity):
    """Find usable space on the baseline, including whitespace outside the selection."""
    bounds = page.rect * frame
    left, right = bounds.x0, bounds.x1

    def boundary(x):
        nonlocal left, right
        if x <= old.x0 + .01:
            left = max(left, x)
        elif x >= old.x1 - .01:
            right = min(right, x)

    for box in neighbours:
        if box.y0 < old.y1 and old.y0 < box.y1:
            # Keep a quarter em when expanding into whitespace. A partial-word
            # edit keeps its original slot even when the tracking is tighter.
            middle = (box.x0 + box.x1) / 2
            if middle >= old.x1:
                right = min(right, max(box.x0 - .25 * em, old.x1))
            elif middle <= old.x0:
                left = max(left, min(box.x1 + .25 * em, old.x0))
    for path in page.get_drawings():
        for item in path["items"]:
            if item[0] == "l":
                a, b = item[1] * frame, item[2] * frame
                if abs(a.x - b.x) < .1 and min(a.y, b.y) <= baseline <= max(a.y, b.y):
                    boundary(a.x)
            elif item[0] == "re":
                r = item[1] * frame
                if r.y0 <= baseline <= r.y1:
                    boundary(r.x0)
                    boundary(r.x1)
    return left, right


def _color(span: dict, stroke: bool = False) -> str:
    color = span["color"]
    color = (color,) if isinstance(color, (int, float)) else color
    op = {1: "g", 3: "rg", 4: "k"}[len(color)]
    return " ".join(map(_number, color)) + " " + (op.upper() if stroke else op)


@dataclass(frozen=True)
class _Fit:
    x: float = 1.
    y: float = 1.
    down: float = 0.  # baseline offset in ems, positive towards the page bottom
    stroke: float = 0.  # additional upright stem width in ems


@dataclass(frozen=True)
class _Letter:
    font: _Font
    code: int
    family: str
    exact: bool = True
    fit: _Fit = _Fit()


def _glyph_mask(font, code, sx=1., sy=1.):
    """Sample a font at the intended text transform, in a common em grid."""
    em = fonts.STYLE_EM
    face = mupdf.FzFont(mupdf.ll_fz_keep_font(font.desc.m_internal.font))
    gid = font.desc.pdf_font_cid_to_gid(font.cid(code))
    matrix = mupdf.FzMatrix(em*sx, 0, 0, -em*sy, 0, 0)
    clip = mupdf.FzIrect(-2*em, -2*em, 2*em, 2*em)
    pix = mupdf.fz_render_glyph_pixmap(face, gid, matrix, clip, 8)
    if not pix.m_internal or pix.n() != 1:
        return None
    samples = mupdf.fz_pixmap_samples_memoryview(pix)
    return np.frombuffer(samples, np.uint8).reshape(pix.h(), pix.w()).copy(), pix.y()


def _source_ink(font, samples):
    """Render the original glyph program, including anonymous Type 3 CharProcs."""
    result = {}
    for ch, code in samples.items():
        rendered = _glyph_mask(font, code)
        if rendered is not None:
            ink = fonts.measure_ink(*rendered, font.width(code) / 1000)
            if ink:
                result[ch] = ink
    return result


def _stroke_diameter(mask):
    import cv2

    padded = np.pad((mask > 127).astype("uint8"), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    ridge = (distance > 0) & (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - .01)
    widths = 2*distance[ridge] / fonts.STYLE_EM
    return float(np.mean(np.clip(widths, *np.percentile(widths, [25, 75])))) if widths.size else 0.


def _condensed_letters(pg, picked, glyphs, chosen, squeeze):
    """Preserve the painted height and stem width after narrowing a word."""
    # Type 3 CharProcs own their paint. PDF text render mode 2 does not
    # stroke their paths. Use a measured installed face for those letters.
    examples = {}
    metrics = {}
    stems = {}
    for (c, _), g in zip(picked, glyphs):
        ch = chr(c[0])
        if ch.isalnum() and ch not in examples:
            rendered = _glyph_mask(g.font, g.code)
            if rendered is not None:
                metric = fonts.measure_ink(*rendered, g.font.width(g.code) / 1000)
                if metric:
                    metrics[ch] = metric
                    stems[ch] = _stroke_diameter(rendered[0])
                    examples[ch] = g
    if not metrics:
        return chosen
    missing = list(dict.fromkeys(ch for (_, ch), t in chosen.items() if t.font.kind == "Type3"))
    replacements = {}
    if missing:
        source = next(iter(examples.values())).font
        replacements = _fallback(pg, source, _class_from_ink(source, metrics), metrics, missing)
    fitted = {}
    for key, target in chosen.items():
        ch = key[1]
        letter = replacements.get(ch, target)
        fit = letter.fit
        sx = fit.x
        if target.font.kind == "Type3":
            sx = target.font.width(target.code)*target.fit.x / max(1, letter.font.width(letter.code))
        src = metrics.get(ch)
        ink = _source_ink(letter.font, {ch: letter.code}).get(ch)
        if not ink or ch.isspace():
            fitted[key] = letter
            continue
        height = src.bottom-src.top if src else (ink.bottom-ink.top)*fit.y + fit.stroke
        bottom = src.bottom if src else ink.bottom*fit.y + fit.down + fit.stroke/2
        rendered = _glyph_mask(letter.font, letter.code, sx*squeeze, fit.y)
        if rendered is None:
            fitted[key] = letter
            continue
        desired = stems.get(ch, median(stems.values()))
        stroke = max(0., min(.16, height/2, desired - _stroke_diameter(rendered[0])))
        sy = (height-stroke) / (ink.bottom-ink.top)
        fitted[key] = replace(letter, fit=_Fit(sx, sy, bottom-sy*ink.bottom-stroke/2, stroke))
    return fitted


def _class_from_ink(font, samples):
    # In Hangul, Myeongjo's crossbars are appreciably thinner than its
    # uprights. This also works on Hancom path glyphs with no FontDescriptor.
    contrast = [m.horizontal / m.vertical for ch, m in samples.items()
                if "가" <= ch <= "힣" and m.vertical and m.horizontal]
    if not contrast and font.kind == "Type3":
        contrast = [m.horizontal / m.vertical for m in samples.values() if m.vertical and m.horizontal]
    if contrast:
        return "serif" if median(contrast) < .68 else "sans"
    if font.kind != "Type3":
        family = fields.fix_mojibake(font.family).lower()
        if any(h in family for h in fields.SANS_HINTS + fields.SERIF_HINTS):
            return fields.font_class(family)
        return "serif" if mupdf.ll_fz_font_is_serif(font.desc.m_internal.font) else "sans"
    return fields.font_class(fields.fix_mojibake(font.family))


def _fit_face(source, reference):
    """Fit advance, ink height and baseline to corresponding source letters."""
    pairs = [(source[ch], ink) for ch, ink in reference.items()]
    if not pairs:
        return _Fit(), float("inf")
    advances = [a.advance / b.advance for a, b in pairs if a.advance and b.advance]
    sx = median(advances) if advances else 1.
    sx = min(1.5, max(.65, sx))
    stroke = 0.
    # Stroke expands both outside edges. Solve size and stroke together.
    for _ in range(3):
        sy = median((a.bottom - a.top - stroke) / (b.bottom - b.top) for a, b in pairs)
        sy = min(1.5, max(.65, sy))
        residuals = [old - new * scale for a, b in pairs for old, new, scale in
                     ((a.vertical, b.vertical, sx), (a.horizontal, b.horizontal, sy)) if old and new]
        residual = median(residuals) if residuals else 0.
        stroke = min(.16, max(0., residual)) if residual > .009 else 0.
    down = median(a.bottom - sy * b.bottom for a, b in pairs) - stroke / 2
    return _Fit(sx, sy, down, stroke), abs(residual)


def _fit_syllable(fit, source, ink, width):
    """Keep the square Hangul cell and leave the counters of dense letters open."""
    if not source or ink is None or width <= 0:
        return fit
    top, bottom = (median(getattr(m, edge) for m in source) for edge in ("top", "bottom"))
    sx = median(m.advance for m in source) * 1000 / width
    # Regular fonts leave less space between stacked strokes in complex
    # syllables. Prefer the lighter end of the measured weight in tight gaps.
    stems = [m.vertical for m in source if m.vertical]
    stroke = fit.stroke
    if stems and ink.vertical:
        lower = .93 * median(stems) - ink.vertical * sx
        stroke = min(stroke, max(lower, .5 * ink.gap_y * fit.y))
    sy = min(1.5, max(.65, (bottom - top - stroke) / (ink.bottom - ink.top)))
    return _Fit(sx, sy, bottom - ink.bottom * sy - stroke / 2, stroke)


def _fallback(pg, source, font_class, samples, missing):
    chain = fonts.resolve(fields.fix_mojibake(source.family), font_class)
    hangul = [m for ch, m in samples.items() if "가" <= ch <= "힣"]
    remaining = dict.fromkeys(missing)
    result = {}
    error = None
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
            try:
                fit, cost = _fit_face(samples, fonts.face_ink(path, number, samples))
                cost = fonts.vector_weight_cost(path, number, source.declared_weight, cost)
            except (OSError, TTLibError):
                # A system face can be indexed yet fail FreeType rasterization.
                continue
            candidates.append((cost, path, number, fit))
        for _, path, number, fit in sorted(candidates, key=lambda item: item[0]):
            with TTFont(fonts._source(path), fontNumber=number, lazy=True) as tt:
                cmap = tt.getBestCmap() or {}
                letters = "".join(ch for ch in remaining if ord(ch) in cmap)
            if not letters:
                continue
            try:
                data, codes = _encoded_subset(path, number, letters)
                fonts.note_catalog_use(path)  # a downloaded face this edit now draws with
            except _FontEncodingError as exc:
                error = exc
                continue
            face = _install(pg, data)
            syllables = [ch for ch in codes if "가" <= ch <= "힣" and hangul]
            inks = fonts.face_ink(path, number, syllables) if syllables else {}
            for ch, code in codes.items():
                shape = _fit_syllable(fit, hangul, inks.get(ch), face.width(code))
                result[ch] = _Letter(face, code, Path(path).name, chain.exact and path == chain.primary, shape)
                del remaining[ch]
            if not remaining:
                break
    if remaining:
        raise error or _FontEncodingError("installed font lacks " + ", ".join(f"U+{ord(ch):04X}" for ch in remaining))
    return result


def _replacement_fonts(pg, picked, glyphs, indices, text, spans):
    from .reflow import _unicode_glyph

    # The same replacement can use both source codes and an installed subset.
    requests = defaultdict(list)
    for i, letter in zip(indices, text):
        requests[glyphs[i].font.name].append(letter)
    chosen = {}
    for name, letters in requests.items():
        font = next(g.font for g in glyphs if g.font.name == name)
        family = fields.fix_mojibake(font.family)
        observed = [(c[0], c[1]) for s in spans if s["font"] == font.family for c in s["chars"]]
        unique = "".join(dict.fromkeys(letters))
        # The indexed source operands are direct evidence even with a partial ToUnicode.
        known = {chr(c[0]): g.code for (c, _), g in zip(picked, glyphs)
                 if g.font.xref == font.xref and c[1] > 0 and _unicode_glyph(font, c[0], g.code)}
        codes = {ch: known[ch] for ch in unique if ch in known}
        codes.update(font.codes("".join(ch for ch in unique if ch not in codes), observed))
        if len(codes) < len(unique) and font.identity_gid and not font.desc.m_internal.to_unicode:
            for sibling in pg.parent:
                same_family = {f[0] for f in sibling.get_fonts() if
                               re.sub(r"^[A-Z]{6}\+", "", f[3]) == font.family}
                if sibling.number != pg.number and same_family == {font.xref}:
                    observed.extend((c[0], c[1]) for s in sibling.get_texttrace()
                                    if s["font"] == font.family for c in s["chars"])
            codes.update(font.codes("".join(ch for ch in unique if ch not in codes), observed))
        if font.kind == "substitute":
            codes.clear()  # The broken PDF font cannot be used for new text.
        mapping = {ch: _Letter(font, code, family) for ch, code in codes.items()}
        # Chrome distributes one printed word across several Type 3 subsets.
        # Reuse an already printed matching syllable at the same size and paint.
        # A fallback calibrated only on the first syllable stretches short
        # syllables to its full height and moves their optical baseline.
        if font.kind == "Type3":
            style = next(s for (_, s), g in zip(picked, glyphs) if g.font.name == name)
            for (char, other), glyph in zip(picked, glyphs):
                ch = chr(char[0])
                if (ch in unique and ch not in mapping and glyph.font.kind == "Type3"
                        and all(style[k] == other[k] for k in ("size", "flags", "color", "dir", "opacity", "type"))
                        and _unicode_glyph(glyph.font, char[0], glyph.code)):
                    mapping[ch] = _Letter(glyph.font, glyph.code, glyph.font.family)
        missing = [ch for ch in unique if ch not in mapping]
        if missing:
            samples = {chr(c[0]): g.code for (c, _), g in zip(picked, glyphs)
                       if g.font.name == name and not chr(c[0]).isspace()}
            ink = _source_ink(font, dict(list(samples.items())[:12]))
            mapping.update(_fallback(pg, font, _class_from_ink(font, ink), ink, missing))
        chosen.update(((name, ch), letter) for ch, letter in mapping.items())
    return chosen


def _layout(picked, glyphs, indices, text, old, primary, chosen, left, right, align, auto, *,
            fit_slot=False, uniform=False):
    same_length = len(text) == len(picked)
    # Keep original tracking / TJ adjustments, including manual Hancom positioning.
    tracking = [picked[i + 1][0][2][0] - c[2][0] - g.font.width(g.code) * s["size"] / 1000
                for i, ((c, s), g) in enumerate(zip(picked[:-1], glyphs))
                if g.font.name == glyphs[i + 1].font.name == primary]
    gap = median(tracking) if tracking else 0.
    offset, delta, width, positions = 0., 0., 0., []
    for i, letter in zip(indices, text):
        c, s = picked[i]
        glyph = glyphs[i]
        target = chosen[glyph.font.name, letter]
        font, code = target.font, target.code
        advance = font.width(code) * s["size"] * target.fit.x / 1000
        if same_length:
            offset = c[2][0] - old.x0 + delta
            delta += advance - glyph.font.width(glyph.code) * s["size"] / 1000
        positions.append(offset)
        # PDF /Widths control tracking, but extraction uses the face's glyph
        # advance. Hancom rounds /Widths, so use the actual extent for the gap.
        gid = font.desc.pdf_font_cid_to_gid(font.cid(code))
        extent = mupdf.ll_fz_advance_glyph(font.desc.m_internal.font, gid, 0) * s["size"]
        width = max(width, offset + extent * target.fit.x)
        offset += advance + gap
    # Numeric auto alignment prefers the old right edge. On an inline date it
    # may also consume trailing whitespace before compressing the digits.
    anchor = {"left": old.x0, "right": old.x1, "center": (old.x0 + old.x1) / 2}[align]
    if align == "left":
        left = anchor
    elif align == "right" and not auto:
        right = anchor
    elif align == "center":
        half = min(anchor - left, right - anchor)
        left, right = anchor - half, anchor + half
    room = right - left
    if room <= 0:
        raise ValueError("no writing space at the original baseline")
    factor = room / width if width > room else 1.
    squeeze = max(.85, factor)
    smaller = max(.92, factor / squeeze)
    if uniform:
        squeeze, smaller = 1., factor
        if smaller < .8:
            raise ValueError("paragraph does not fit at 80% of its original size")
    elif fit_slot:
        # A poster label can be bounded on all four sides by artwork.
        # Preserve its cap height when fitting into the original word slot.
        if factor < .7 * .55:
            raise ValueError("replacement would be too small for the display label")
        squeeze, smaller = factor, 1.
    width *= squeeze * smaller
    x = anchor - {"left": 0, "right": width, "center": width / 2}[align]
    if auto and align == "right":
        x = max(x, left)
    extra_width = width - room if width > room + 1e-6 else 0.
    return positions, x, squeeze, smaller, extra_width


def _opacity(pg, names, fill, stroke):
    if fill == stroke == 1:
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


def _paints(spans, char, style, mode):
    """Pair the fill and stroke callbacks of a single PDF text-show operator."""
    if mode == 2 and style["type"] in (0, 1):
        step = 1 if style["type"] == 0 else -1
        other = next((s for s in spans if s["seqno"] == style["seqno"] + step
                      and s["type"] == 1 - style["type"] and s["font"] == style["font"]
                      and char in s["chars"]), style)
        return (style, other) if step == 1 else (other, style)
    return style, style


def _replacement_stream(pg, picked, spans, glyphs, indices, text, chosen,
                        positions, x, squeeze, smaller, rotation, frame) -> bytes:
    from .reflow import _glyph_box

    factor = smaller * squeeze
    unit = math.hypot(pg.transformation_matrix.a, pg.transformation_matrix.b)
    inv = ~pg.transformation_matrix
    stream = []
    opacities = {}
    last = None
    run = []
    baseline = next_x = 0.
    for i, offset, letter in zip(indices, positions, text):
        c, style = picked[i]
        glyph = glyphs[i]
        target = chosen[glyph.font.name, letter]
        font, fit = target.font, target.fit
        code = font.encoded(target.code).hex()
        mode = int(glyph.state.render)
        fill, stroke = _paints(spans, c, style, mode)
        em = _glyph_box(c, frame).height
        vertical = fit.y
        size = em * smaller / unit * vertical
        scale = style["size"] / em * squeeze * 100 * fit.x / vertical
        ctm = glyph.state.ctm or pymupdf.Identity
        line_width = glyph.state.line_width * math.hypot(ctm.a, ctm.b)
        line_join = int(glyph.state.line_join)
        if fit.stroke and mode in (0, 2):
            line_width = (line_width if mode == 2 else 0.) + fit.stroke * em * smaller / unit
            line_join = 1
            mode = 2
        key = (font.name, size, scale, mode, fill["color"], stroke["color"],
               fill["opacity"], stroke["opacity"], line_width, line_join)
        baseline_read = (pymupdf.Point(c[2]) * frame).y
        inset = fit.stroke * em * (.5 - offset / positions[-1]) if positions[-1] > 0 else 0.
        pos = pymupdf.Point(x + offset * factor + inset,
                            baseline_read + fit.down * em * smaller) * ~frame * inv
        if run and (key != last or pos.y != baseline):
            stream.append("[" + " ".join(run) + "] TJ")
            run.clear()
        if key != last:
            if last is not None:
                stream.append("ET Q")
            paint = [_color(fill), _color(stroke, True)]
            if mode in (1, 2):
                paint.append(f"{_number(line_width)} w {line_join} j")
            opacity = _opacity(pg, opacities, fill["opacity"], stroke["opacity"])
            if opacity:
                paint.append(_pdf_name(opacity) + " gs")
            stream.append(f"q {' '.join(paint)} BT {_pdf_name(font.name)} {_number(size)} Tf "
                          f"0 Tc 0 Tw 0 Ts {mode} Tr {_number(scale)} Tz")
            last = key
        ux, uy = style["dir"]
        matrix = f"{_number(ux)} {_number(-uy)} {_number(uy)} {_number(ux)} {_number(pos.x)} {_number(pos.y)} Tm"
        if rotation == 180 and ux == 1.:
            # PDFium sorts individual Tj objects backwards on an upside-down
            # page. Keep one text object per run and retain its exact tracking.
            units = size * scale / 100000.
            if run:
                run.append(_number((next_x - pos.x) / units))
            else:
                stream.append(matrix)
            run.append(f"<{code}>")
            baseline, next_x = pos.y, pos.x + font.width(target.code) * units
        else:
            stream.append(f"{matrix} <{code}> Tj")
    if run:
        stream.append("[" + " ".join(run) + "] TJ")
    if stream:
        stream.append("ET Q")
    return "\n".join(stream).encode("ascii")


def _selected_paints(spans, picked):
    """Include identical visible overprints and paired fill/stroke callbacks."""
    keys = {(paint["font"], paint["type"], char) for char, span in picked
            for paint in _paints(spans, char, span, 2)}
    return {(id(span), char) for span in spans for char in span["chars"]
            if (span["font"], span["type"], char) in keys}


def _check_survivors(pg, before, removed):
    def origins(spans, skip):
        result = defaultdict(list)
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
            if len(points) != len(other) or any(math.dist(a, b) > .003 for a, b in zip(points, other)):
                break
        else:
            return
    raise ValueError("removing the selection would change neighbouring text")


@dataclass
class _Invocation:
    xref: int
    source: bytes
    resources: mupdf.PdfObj
    start: int
    end: int


def _replace_invocation(pg, calls, edited):
    """Clone the stream along one Do path, including repeated Do calls on one page."""
    doc = pg.parent
    pdf = pymupdf._as_pdf_document(doc)
    child_resources = None
    leaf = None
    for call in reversed(calls):
        xref = overlay.new_stream_object(doc, doc.xref_object(call.xref), edited, compress=True)
        doc.xref_set_key(xref, "DecodeParms", "null")
        child = mupdf.pdf_new_indirect(pdf, xref, 0)
        if leaf is None:
            leaf = xref
        if child_resources is not None:
            child.pdf_dict_puts("Resources", child_resources)
        resources = mupdf.pdf_copy_dict(call.resources)
        objects = mupdf.pdf_copy_dict(resources.pdf_dict_gets("XObject"))
        alias = "PatchForm" + uuid4().hex
        objects.pdf_dict_puts(alias, child)
        resources.pdf_dict_puts("XObject", objects)
        edited = call.source[:call.start] + f"/{alias} Do".encode() + call.source[call.end:]
        child_resources = resources
    pymupdf._as_pdf_page(pg.this).obj().pdf_dict_puts("Resources", child_resources)
    return edited, leaf


def _form_invocations(pg, rect):
    """Resolve source codes in the invoked Form's private resources and page coordinates."""
    if not pg.get_xobjects():
        return None
    doc = pg.parent
    page_res = mupdf.pdf_page_resources(pymupdf._as_pdf_page(pg.this))
    visits = count()

    def visit(data, scope, matrix, calls):
        stack = []
        for op, args, end in _operators(pg, data, scope):
            if op == "q":
                stack.append(matrix)
            elif op == "Q" and stack:
                matrix = stack.pop()
            elif op == "cm":
                matrix = pymupdf.Matrix(*(float(a[1]) for a in args[-6:])) * matrix
            elif op == "Do":
                obj = scope.pdf_dict_gets("XObject").pdf_dict_gets(_name(args[-1][1]))
                if obj.pdf_dict_gets("Subtype").pdf_to_name() != "Form":
                    continue
                xref = obj.pdf_to_num()
                if not xref or any(c.xref == xref for c in calls) or len(calls) >= 32:
                    continue
                placement = pymupdf.Matrix(obj.pdf_xobject_matrix()) * matrix
                bounds = pymupdf.Rect(obj.pdf_xobject_bbox()) * placement
                if not bounds.intersects(rect):
                    continue
                if next(visits) >= 512:
                    raise ValueError("too many overlapping Form instances for a glyph probe")
                local = obj.pdf_xobject_resources()
                if not local.m_internal:
                    local = scope
                stream = doc.xref_stream(xref)
                path = (*calls, _Invocation(xref, data, scope, args[-1][2], end))
                if local.pdf_dict_gets("Font").m_internal:
                    yield stream, local, placement, path
                yield from visit(stream, local, placement, path)

    yield from visit(pg.read_contents(), page_res, pg.transformation_matrix, ())


def _remove_from_form(pg, rect, picked, marker):
    expected = [(s["font"], c[:2], pymupdf.Point(c[2])) for c, s in picked]
    for stream, scope, placement, path in _form_invocations(pg, rect):
        # Give the existing marker probe a page with this invocation's resources.
        # Compare interpreted origins too: a Form's BBox can cover the whole page.
        with pymupdf.open() as probe:
            probe.insert_pdf(pg.parent, from_page=pg.number, to_page=pg.number, annots=False, links=False)
            page = probe[0]
            resources = mupdf.pdf_graft_object(pymupdf._as_pdf_document(probe), scope)
            pymupdf._as_pdf_page(page.this).obj().pdf_dict_puts("Resources", resources)
            prefix = " ".join(map(_number, placement * ~page.transformation_matrix)).encode() + b" cm\n"
            page.set_contents(overlay.new_stream_object(probe, "<<>>", prefix + stream))
            try:
                items, _, _ = _selection(page, rect)
                if len(items) != len(expected) or any(
                    (s["font"], c[:2]) != (family, ids) or origin.distance_to(c[2]) > .003
                    for (c, s), (family, ids, origin) in zip(items, expected)
                ):
                    continue
                edited, glyphs = _remove(page, items, marker)
            except (RuntimeError, ValueError):
                continue
            # The probe's xrefs belong to another document. Retain the original
            # font objects, including direct dictionaries, for the replacement.
            fonts_by_name = scope.pdf_dict_gets("Font")
            found = [(g, fonts_by_name.pdf_dict_gets(g.font.name)) for g in glyphs]
            data, leaf = _replace_invocation(pg, path, edited[len(prefix):])
            _local_resources(pg)
            return data, _bind_form_fonts(pg, found), leaf, scope
    return None


def _bind_form_fonts(pg, found):
    page_res = mupdf.pdf_page_resources(pymupdf._as_pdf_page(pg.this))
    mapping = page_res.pdf_dict_gets("Font")
    if not mapping.m_internal:
        mapping = page_res.pdf_dict_puts_dict("Font", 1)
    names = {}
    for glyph, obj in found:
        if glyph.font.name not in names:
            alias = "PatchForm" + uuid4().hex
            mapping.pdf_dict_puts(alias, obj)
            names[glyph.font.name] = alias
    bindings = {f[4]: f for f in pg.get_fonts(full=True) if not f[-1]}
    faces = {name: _Font.load(pg, bindings[alias]) for name, alias in names.items()}
    return [replace(glyph, font=faces[glyph.font.name]) for glyph, _ in found]


def _redact_selection(pg, picked, spans):
    """Remove the selected invocation while preserving other glyphs and annotations."""
    doc = pg.parent
    boxes = []
    for c, _ in picked:
        box = pymupdf.Rect(c[3])
        boxes.append(box + (box.width * .42, box.height * .42, -box.width * .42, -box.height * .42))

    # Redaction instantiates shared Forms per invocation. Detach all annotations so
    # pending user redactions cannot be applied and links remain on the original objects.
    annotations = doc.xref_get_key(pg.xref, "Annots")[1]
    doc.xref_set_key(pg.xref, "Annots", "[]")
    try:
        _redact(pg, boxes)
    finally:
        doc.xref_set_key(pg.xref, "Annots", annotations)
    _check_survivors(pg, spans, _selected_paints(spans, picked))
    _local_resources(pg)


def _write_fallback(pg, picked, old, text, align, insert, *, uniform=False):
    char, style = max(picked, key=lambda item: item[1]["size"])
    direction = pymupdf.Point(style["dir"])
    start = pymupdf.Point(picked[0][0][2])
    family = fields.fix_mojibake(style["font"])
    size = style["size"]
    scale = 1.
    chain = fonts.resolve(family, fields.font_class(family)) if text else None
    if text:
        stripped = _InkProof(pg)
        runs = [(run, fonts.subset_font(run.path, run.text)) for run in chain.runs(text)]
        advances = [face.text_length(run.text, fontsize=size * run.scale) for run, face in runs]
        width = abs(direction.x) * old.width + abs(direction.y) * old.height
        scale = min(1., width / max(sum(advances), .001))
        if uniform and scale < .8:
            raise ValueError("paragraph does not fit at 80% of its original size")
        if align == "auto":
            align = "right" if re.fullmatch(r"[\d,.\-]+", text) else "left"
        offset = (width - sum(advances) * scale) * {"left": 0, "right": 1, "center": .5}[align]
        pivot = start + direction * offset
        crop = pg.cropbox
        pivot.y += crop.y0 - (pg.mediabox.height - crop.y1)
        angle = math.degrees(math.atan2(-direction.y, direction.x))
        transform = pymupdf.Matrix(scale, scale if uniform else 1.) * pymupdf.Matrix(angle)
        writer = pymupdf.TextWriter(pg.rect)
        pen = pivot
        for (run, face), advance in zip(runs, advances):
            writer.append(pen, run.text, font=face, fontsize=size * run.scale)
            pen = pen + (advance, 0)
        color = style["color"]
        writer.write_text(pg, color=(color,) if isinstance(color, (float, int)) else color,
                          opacity=style["opacity"], morph=(pivot, transform))
        addition = pg.parent.xref_stream(pg.get_contents()[-1])
        insert(b"BT 0 Ts 0 Tc 0 Tw 100 Tz 0 Tr ET\n" + addition)
        stripped.verify(pg, [(text, old)])
    return {"page": pg.number + 1, "strategy": "installed", "font": Path(chain.primary).name if chain else "",
            "font_exact": bool(chain and chain.exact), "removed": len(picked), "overflow": False,
            "align": align, "size": size * (scale if uniform else 1.), "extra_width_pt": 0.,
            **({"font_scale": scale, "scale_x": 1.} if uniform else {})}


def _strip_run(pg, rect, picked, marker):
    doc = pg.parent
    leaf = scope = None
    try:
        data, glyphs = _remove(pg, picked, marker)
    except (ValueError, RuntimeError, IndexError):
        found = _remove_from_form(pg, rect, picked, marker)
        if found is None:
            raise
        data, glyphs, leaf, scope = found
    stream = overlay.new_stream_object(doc, "<<>>", b"q\n" + data + b"\nQ\n", compress=True)
    pg.set_contents(stream)
    return glyphs, leaf, scope


def _form_replacement(pg, content, leaf, scope):
    """Give a nested replacement its own page-space coordinates and resource bindings."""
    doc = pg.parent
    pdf = pymupdf._as_pdf_document(doc)
    bbox = " ".join(_number(x) for x in (pg.rect * ~pg.transformation_matrix))
    ref = overlay.new_stream_object(doc, f"<< /Type /XObject /Subtype /Form /BBox [{bbox}] >>",
                                    content, compress=True)
    obj = mupdf.pdf_new_indirect(pdf, ref, 0)
    bindings = mupdf.pdf_new_dict(pdf, 2)
    page_resources = mupdf.pdf_page_resources(pymupdf._as_pdf_page(pg.this))
    for category in ("Font", "ExtGState"):
        resources = page_resources.pdf_dict_gets(category)
        if resources.m_internal:
            bindings.pdf_dict_puts(category, resources)
    obj.pdf_dict_puts("Resources", bindings)
    local = mupdf.pdf_copy_dict(scope)
    refs = local.pdf_dict_gets("XObject")
    refs = mupdf.pdf_copy_dict(refs) if refs.m_internal else mupdf.pdf_new_dict(pdf, 1)
    name = "PatchText" + uuid4().hex
    refs.pdf_dict_puts(name, obj)
    local.pdf_dict_puts("XObject", refs)
    mupdf.pdf_new_indirect(pdf, leaf, 0).pdf_dict_puts("Resources", local)
    return f"/{name} Do".encode()


def _replacement_writer(pg, marker, leaf, scope):
    doc = pg.parent
    original = pg.get_contents()[0]
    ref = leaf or original
    template = doc.xref_stream(ref)
    if template.count(marker) != 1:
        raise ValueError("replacement position is missing or ambiguous")

    def insert(content):
        # TextWriter may have appended a temporary stream while binding its font.
        pg.set_contents(original)
        if leaf and content:
            content = _form_replacement(pg, content, leaf, scope)
        doc.update_stream(ref, template.replace(marker, content, 1), compress=True)

    return insert


def _edit(doc, number, rect, text, align, *, slot_width=None, uniform=False):
    if not 1 <= number <= len(doc):
        raise ValueError("page number outside document")
    pg = doc[number - 1]
    rotation = pg.rotation
    # Both extraction and caller coordinates are unrotated, including on cropped pages.
    pg.set_rotation(0)
    picked, neighbours, spans = _selection(pg, rect)
    clip = pg.rect
    if slot_width is not None:
        from .reflow import _paint_clips
        scissors = _paint_clips(pg, pg.get_bboxlog())
        for seq in {s["seqno"] for _, s in picked}:
            if seq in scissors:
                clip &= scissors[seq]
    old = pymupdf.Rect(picked[0][0][3])
    for char, _ in picked:
        old |= char[3]
    contents = doc.xref_get_key(pg.xref, "Contents")[1]
    resources = doc.xref_get_key(pg.xref, "Resources")[1]
    marker = ("\n%PdfPatch" + uuid4().hex + "\n").encode()
    try:
        removed = _selected_paints(spans, picked)
        glyphs, leaf, scope = _strip_run(pg, rect, picked, marker)
        if len(removed) > len(picked):
            # A producer can paint the same word repeatedly at exactly the same
            # origin. Strip every surviving invocation before writing one new run.
            keys = [(s["font"], s["type"], c) for c, s in picked]
            for _ in range(min(16, len(removed) - len(picked))):
                live = {(s["font"], s["type"], c): (c, s) for s in pg.get_texttrace() for c in s["chars"]}
                remaining = [live[k] for k in keys if k in live]
                if not remaining:
                    break
                _strip_run(pg, rect, remaining, b"")
        _check_survivors(pg, spans, removed)
        insert = _replacement_writer(pg, marker, leaf, scope)
    except (ValueError, RuntimeError, IndexError, KeyError):
        doc.xref_set_key(pg.xref, "Contents", contents)
        doc.xref_set_key(pg.xref, "Resources", resources)
        _redact_selection(pg, picked, spans)
        glyphs = None
        from . import reflow
        insert = reflow._redacted_writer(pg, reflow._prefix_length(spans, picked)) if text else None
    _local_resources(pg)
    if glyphs is None:
        report = _write_fallback(pg, picked, old, text, align, insert, uniform=uniform)
        pg.set_rotation(rotation)
        provenance.write_log(doc, [provenance.log_entry(page=number, rect=rect, mode="edit-native")])
        return report
    same_length = len(text) == len(picked)
    primary = Counter(g.font.name for g in glyphs).most_common(1)[0][0]
    primary_index = next(i for i, g in enumerate(glyphs) if g.font.name == primary)
    indices = list(range(len(text))) if same_length else [primary_index] * len(text)
    if not same_length:
        # Keep styles of an unchanged prefix or suffix when a multi-span word grows.
        source = "".join(chr(c[0]) for c, _ in picked)
        prefix = len(os.path.commonprefix((source, text)))
        suffix = len(os.path.commonprefix((source[prefix:][::-1], text[prefix:][::-1])))
        indices[:prefix] = range(prefix)
        if suffix:
            indices[-suffix:] = range(len(picked) - suffix, len(picked))

    chosen = _replacement_fonts(pg, picked, glyphs, indices, text, spans)
    from .reflow import _reading_frame, _glyph_box, _union
    char, style = picked[primary_index]
    _, frame, inverse, _ = _reading_frame(pg, style["dir"])
    layout_chars = [(c[:2] + (tuple(pymupdf.Point(c[2]) * frame),), s) for c, s in picked]
    layout_box = _union(_glyph_box(c, frame) for c, _ in picked)
    base = layout_chars[primary_index][0][2][1]
    em = _glyph_box(char, frame).height
    left, right = _limits(pg, layout_box, [b * frame for b in neighbours], base, em, frame)
    if slot_width is not None:
        left = max(left, layout_box.x0)
        right = min(right, layout_box.x0 + slot_width)
        # Intersect both edges of the glyph band with the page-space clip.
        # Rotating the clip's bounding box would add space outside its corners.
        for y in (layout_box.y0, layout_box.y1):
            origin = pymupdf.Point(0, y) * inverse
            for start, step, low, high in ((origin.x, inverse.a, clip.x0, clip.x1),
                                           (origin.y, inverse.b, clip.y0, clip.y1)):
                if abs(step) > 1e-6:
                    x0, x1 = sorted(((low - start) / step, (high - start) / step))
                    left, right = max(left, x0), min(right, x1)
    auto = align == "auto"
    if auto:
        align = "right" if re.fullmatch(r"[\d,.\-]+", text) else "left"
    positions, x, squeeze, smaller, extra_width = _layout(
        layout_chars, glyphs, indices, text, layout_box, primary, chosen, left, right, align, auto,
        fit_slot=slot_width is not None, uniform=uniform)
    if squeeze < .75:
        chosen = _condensed_letters(pg, picked, glyphs, chosen, squeeze)
        if abs(style["dir"][0]) < 1e-6:
            # PDFium orders vertical runs by column before it orders their glyphs.
            # Keep one physical baseline across the differently stroked letters.
            down = median(letter.fit.down for letter in chosen.values())
            chosen = {key: replace(letter, fit=replace(letter.fit, down=down))
                      for key, letter in chosen.items()}
    stream = _replacement_stream(pg, picked, spans, glyphs, indices, text, chosen,
                                 positions, x, squeeze, smaller, rotation, frame)
    stripped = _InkProof(pg) if text.strip() else None
    insert(stream)
    if stripped is not None:
        try:
            stripped.verify(pg, [(text, pg.rect)])
        except EditNotApplied:
            insert(b"")
            report = _write_fallback(pg, picked, old, text, align, insert, uniform=uniform)
            pg.set_rotation(rotation)
            provenance.write_log(doc, [provenance.log_entry(page=number, rect=rect, mode="edit-native")])
            return report
    pg.set_rotation(rotation)
    provenance.write_log(doc, [provenance.log_entry(page=number, rect=rect, mode="edit-native")])
    added = [target for (name, _), target in chosen.items() if target.font.name != name]
    main = next(iter(added or chosen.values()), _Letter(glyphs[primary_index].font, 0, style["font"]))
    return {"page": number, "strategy": "installed" if added else "reuse", "font": main.family,
            "font_exact": all(target.exact for target in chosen.values()), "resource": main.font.name,
            "resources": list(dict.fromkeys(t.font.name for t in chosen.values())), "align": align,
            "size": em * smaller, "scale": style["size"] / em * squeeze * 100,
            "origin": list(pymupdf.Point(x, base) * inverse), "removed": len(glyphs),
            "overflow": extra_width > 0., "extra_width_pt": extra_width,
            **({"font_scale": smaller, "scale_x": 1.} if uniform else {}),
            **({"affected_rect": list(rect | (pymupdf.Rect(left, layout_box.y0, right, layout_box.y1) * inverse))} if slot_width is not None else {})}


class EditNotApplied(ValueError):
    """The candidate revision failed local render or text readback."""


_pdfium_lock = Lock()


def _page_bytes(page: pymupdf.Page) -> bytes:
    with pymupdf.open() as single:
        single.insert_pdf(page.parent, from_page=page.number, to_page=page.number, links=False)
        return single.tobytes()


def _pdfium_crop(data: bytes, width: float, scale: float, clip: pymupdf.Rect) -> tuple[np.ndarray, pymupdf.IRect]:
    import pypdfium2

    # PDFium is process-global and not thread safe. Convert its unscaled
    # canvas units to MuPDF page points (including /UserUnit).
    with _pdfium_lock, closing(pypdfium2.PdfDocument(data)) as doc, closing(doc[0]) as page:
        zoom = scale * width / page.get_width()
        w, h = math.ceil(page.get_width()*zoom), math.ceil(page.get_height()*zoom)
        box = (clip * pymupdf.Matrix(scale, scale)).irect & pymupdf.IRect(0, 0, w, h)
        if box.is_empty:
            raise EditNotApplied("replacement is outside the PDFium page")
        # render() rounds each crop margin up to a device pixel.
        crop = tuple(max(0., n - .25) / zoom for n in (box.x0, h-box.y1, w-box.x1, box.y0))
        with closing(page.render(scale=zoom, crop=crop, draw_annots=True)) as bitmap:
            return bitmap.to_numpy().copy(), box


def _type3_missing_codes(page):
    """Type 3 codes index named CharProcs. Zero can paint an ordinary named glyph."""
    missing = defaultdict(set)
    doc = pymupdf._as_pdf_document(page.parent)
    for xref, _, kind, family, name, _, owner in page.get_fonts(full=True):
        if kind != "Type3":
            continue
        if xref:
            obj = mupdf.pdf_new_indirect(doc, xref, 0)
        else:
            scope = (mupdf.pdf_new_indirect(doc, owner, 0).pdf_dict_gets("Resources") if owner
                     else mupdf.pdf_page_resources(pymupdf._as_pdf_page(page.this)))
            obj = scope.pdf_dict_gets("Font").pdf_dict_gets(name)
        differences = obj.pdf_dict_gets("Encoding").pdf_dict_gets("Differences")
        procedures = obj.pdf_dict_gets("CharProcs")
        undefined = {0}
        code = 0
        for i in range(differences.pdf_array_len()):
            item = differences.pdf_array_get(i)
            if item.pdf_is_int():
                code = item.pdf_to_int()
            elif item.pdf_is_name():
                if item.pdf_to_name() == ".notdef" or not procedures.pdf_dict_get(item).pdf_is_stream():
                    undefined.add(code)
                else:
                    undefined.discard(code)
                code += 1
        for key in (family, name, f"Type3 ({xref} 0 R)"):
            missing[key].update(undefined)
    return missing


class _InkProof:
    """Compare new glyphs to the stripped page so erasure cannot supply their ink."""

    def __init__(self, page: pymupdf.Page):
        self.paper = page.get_displaylist()
        self.original = Counter((s["font"], s["type"], c) for s in page.get_texttrace() for c in s["chars"])
        try:
            import pypdfium2
        except ImportError:  # The WebAssembly edition ships MuPDF.
            self.pdf = None
        else:
            self.pdf = _page_bytes(page)

    def _added_glyphs(self, page: pymupdf.Page) -> list[tuple[str, pymupdf.Rect]]:
        remaining = self.original.copy()
        type3 = _type3_missing_codes(page)
        # Tr 2 produces one fill callback and one stroke callback at the
        # very same position. Match the added logical glyphs in stream order.
        glyphs, fills = [], Counter()
        for span in page.get_texttrace():
            for char in span["chars"]:
                key = span["font"], span["type"], char
                if remaining[key]:
                    remaining[key] -= 1
                    continue
                letter = chr(char[0])
                if letter.isspace():
                    continue
                if span["opacity"] <= 0 or (span["type"] == 3 and span["font"] not in type3):
                    continue
                if char[1] in type3.get(span["font"], (0,)) or char[1] < 0:
                    raise EditNotApplied("replacement maps to the .notdef glyph")
                pair = span["font"], char
                if span["type"] == 0:
                    fills[pair] += 1
                elif span["type"] == 1 and fills[pair]:
                    fills[pair] -= 1
                    continue
                glyphs.append((letter, pymupdf.Rect(char[3])))
        return glyphs

    def verify(self, page: pymupdf.Page, words: list[tuple[str, pymupdf.Rect]]) -> None:
        glyphs = self._added_glyphs(page)
        expected = [(ch, box) for word, box in words for ch in word if not ch.isspace()]
        if len(expected) != len(glyphs) or any(ch != new or not box.intersects(rect)
                for (ch, box), (new, rect) in zip(expected, glyphs)):
            raise EditNotApplied("replacement glyphs differ from the planned text or position")
        if not glyphs:
            return
        clip = pymupdf.Rect(glyphs[0][1])
        for _, box in glyphs[1:]:
            clip |= box
        clip &= page.rect
        if clip.is_empty:
            raise EditNotApplied("replacement is outside the page")
        scale = min(300/72, 4096/max(clip.width, clip.height))
        matrix = pymupdf.Matrix(scale, scale)

        def check(a, b, extent, renderer):
            changed = np.any(a != b, axis=2)
            for letter, box in glyphs:
                r = (box * matrix).irect & extent
                if r.is_empty or not changed[r.y0-extent.y0:r.y1-extent.y0, r.x0-extent.x0:r.x1-extent.x0].any():
                    raise EditNotApplied(f"replacement glyph U+{ord(letter):04X} has no ink in {renderer}")

        params = dict(matrix=matrix, clip=clip, colorspace=pymupdf.csRGB, alpha=False)
        paper, painted = self.paper.get_pixmap(**params), page.get_pixmap(**params)
        if paper.irect != painted.irect:
            raise EditNotApplied("replacement render dimensions changed")
        def rgb(pix):
            return np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
        check(rgb(paper), rgb(painted), pymupdf.IRect(painted.irect), "MuPDF")
        if self.pdf is not None:
            a, extent = _pdfium_crop(self.pdf, page.rect.width, scale, clip)
            b, _ = _pdfium_crop(_page_bytes(page), page.rect.width, scale, clip)
            check(a, b, extent, "PDFium")


def _readback_box(page, rect, text):
    """Locate a case-sensitive match anchored at the edited run, including extensions."""
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    best, area = None, 0.
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            chars = [c for span in line["spans"] for c in span["chars"]]
            if not text:
                for c in chars:
                    box = pymupdf.Rect(c["bbox"])
                    if c["c"].strip() and (box.tl + box.br) * .5 in rect:
                        return None
                continue
            # MuPDF can represent a ligature as multiple code points in one char.
            line_text = "".join(c["c"] for c in chars)
            if text not in line_text:
                continue
            boxes = [pymupdf.Rect(c["bbox"]) for c in chars for _ in c["c"]]
            pos = line_text.find(text)
            while pos >= 0:
                region = pymupdf.Rect(boxes[pos])
                for box in boxes[pos + 1:pos + len(text)]:
                    region |= box
                overlap = abs(region & rect)
                if overlap > area and overlap >= .25 * min(abs(region), abs(rect)):
                    best, area = region, overlap
                pos = line_text.find(text, pos + 1)
    return best if text else rect


def verify_edit(before, page, rect, text, *, allow_identity=False, refresh_images=False) -> bool:
    """Compare the previous display list and the edited run in displayed coordinates."""
    box = _readback_box(page, rect, text.strip())
    if box is None:
        raise EditNotApplied("replacement text could not be read back at the selection")
    clip = ((rect | box) * page.rotation_matrix) & page.rect
    scale = min(2., 2048 / max(clip.width, clip.height, 1))
    params = dict(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, clip=clip, alpha=False)
    previous = before.get_pixmap(**params).samples
    if previous == page.get_pixmap(**params).samples:
        if refresh_images:
            # An in-place XObject write can leave an old decoded image in MuPDF's
            # store. Retry the render against the new samples before rejecting it.
            pymupdf.TOOLS.store_shrink(100)
            if previous != page.get_pixmap(**params).samples:
                return True
        if not allow_identity:
            raise EditNotApplied("the edited region rendered identically")
        return False
    return True


def edit_display_paragraph(page: pymupdf.Page, rect, text: str) -> dict:
    """Flow a display text box within the slide's painted panel and active clip."""
    from . import reflow

    return reflow.edit_blocks_document(page.parent, page.number + 1, rect, text, scope="paragraph")


def edit_text_document(doc: pymupdf.Document, page: int, rect, new_text: str, *, align: str = "auto",
                       allow_identity: bool = False, reflow: bool = False, fit_selection: bool = False) -> dict:
    """Edit one horizontal run on the current revision and append its provenance."""
    # A face fetched part-way through is used from the next draw, laid out with it.
    with fonts.drawing():
        return _edit_text_document(doc, page, rect, new_text, align=align, allow_identity=allow_identity,
                                   reflow=reflow, fit_selection=fit_selection)


def _edit_text_document(doc: pymupdf.Document, page: int, rect, new_text: str, *, align: str = "auto",
                        allow_identity: bool = False, reflow: bool = False, fit_selection: bool = False) -> dict:
    rect = pymupdf.Rect(rect)
    if rect.is_empty or rect.is_infinite or not all(map(math.isfinite, rect)):
        raise ValueError("a finite nonempty selection is required")
    if align not in ("auto", "left", "right", "center"):
        raise ValueError("unknown alignment")
    if any(ord(c) < 32 for c in new_text):
        raise ValueError("replacement must be a single line")
    if not 1 <= page <= len(doc):
        raise ValueError("page number outside document")
    pg = doc[page - 1]
    rotation = pg.rotation
    before = pg.get_displaylist()
    if allow_identity:
        picked, _, _ = _selection(pg, rect)
        allow_identity = new_text == "".join(chr(c[0]) for c, _ in picked)
    slot_width = rect.width if fit_selection else None
    from .reflow import _presentation_export
    if reflow and new_text.strip() and (_presentation_export(pg) or inspector.has_backdrop(pg, rect)):
        # A poster's title and captions are independently positioned. Growing
        # a word must not move adjacent display type through the artwork.
        try:
            picked, _, _ = _selection(pg, rect)
            if not fit_selection:
                from .reflow import _reading_frame, _glyph_box, _union
                frame = _reading_frame(pg, picked[0][1]["dir"])[1]
                width = _union(_glyph_box(c, frame) for c, _ in picked).width
                slot_width = width * max(1., len(new_text) / len(picked))
            reflow = False
        except ValueError:
            pass  # a multi-baseline selection still belongs to the reflow engine
    if reflow:
        from . import reflow as _reflow
        report = _reflow.edit_native_document(doc, page, rect, new_text, align=align, within_block=True)
        report["changed"] = _reflow.verify_reflow(before, pg, report, new_text, allow_identity=allow_identity)
        return report
    uniform = fit_selection and (_presentation_export(pg) or
                                 pg.rect.width > pg.rect.height and inspector.has_backdrop(pg, rect))
    try:
        report = _edit(doc, page, rect, new_text, align, slot_width=slot_width, uniform=uniform)
    finally:
        if pg.rotation != rotation:
            pg.set_rotation(rotation)
    report["changed"] = verify_edit(before, doc[page - 1], rect, new_text, allow_identity=allow_identity)
    return report


def edit_text(src: str, dst: str, page: int, rect, new_text: str, *, align: str = "auto", reflow: bool = False) -> dict:
    """Replace visible text on one baseline. Page is 1-based, rect is in unrotated points.

    If the saved replacement exceeds the available space at the width and size
    floors, the report sets overflow and gives the shortfall in extra_width_pt.
    """
    if Path(src).resolve() == Path(dst).resolve() or (os.path.exists(dst) and os.path.samefile(src, dst)):
        raise ValueError("refusing to edit the input file in place")

    def once(dst: str) -> dict:
        # Publish only complete, incrementally saved edits, including on retries.
        with tempfile.TemporaryDirectory(dir=Path(dst).parent) as tmp:
            staged = os.path.join(tmp, "edit.pdf")
            with overlay.open_copy(src, staged, operation=pdfsec.OP_EDIT_TEXT) as doc:
                report = edit_text_document(doc, page, rect, new_text, align=align, allow_identity=True,
                                            reflow=reflow)
                if report.get("status") == "no_room":
                    return report
                overlay.save_incremental(doc)
            os.replace(staged, dst)
        return report

    # Refused with downloaded or supplied faces on hand: as 0.5.1 would write it.
    return fonts.released_fallback(once, src, dst)
