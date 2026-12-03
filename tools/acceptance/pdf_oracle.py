"""Inspect acceptance fixtures and check downloaded PDFs. JSON request on stdin."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing
import ctypes
import inspect
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

import numpy as np
from PIL import Image
import pymupdf as pdf

from pdf_patch import fields, ocr
from pdf_patch.geometry import PixelRect, placements
from pdf_patch.inspector import text_spans

if __package__:
    from .fidelity import blank_reference, compare_fidelity
    from .layout_oracle import compare_native, compare_scan, edit_spec, paragraph_rows
else:
    if __name__ == "__main__":
        # The runner uses python -I. Load the adjacent oracle from this checkout.
        sys.path.append(str(Path(__file__).resolve().parent))
    from layout_oracle import compare_native, compare_scan, edit_spec, paragraph_rows
    from fidelity import blank_reference, compare_fidelity


SCALE = 2  # 144 dpi. Allow one device sample for rounding / interpolation.

# Writing areas read from the two pages of the Hancom form, in unrotated pt.
# Keep labels, the unused cell beside the account holder, intake strip, receipt
# instructions and consent information tables out of the applicant inventory.
# The scan of page 1 is deskewed differently by up to ~2 pt.
AREAS = {
    1: [
        (207, 172, 340, 197), (414, 172, 537, 197), (171, 197, 340, 245),
        (383, 197, 537, 221), (414, 221, 537, 245), (168, 245, 340, 269),
        (383, 245, 537, 269), (180, 269, 340, 294), (395, 269, 537, 294),
        (190, 294, 340, 318),
        (239, 347, 255, 360), (292, 347, 310, 360),
        (435, 347, 452, 360), (489, 347, 506, 360),
        (178, 373, 340, 397), (412, 373, 537, 397),
        (168, 397, 340, 422), (383, 397, 537, 422),
        (135, 422, 204, 446), (214, 422, 243, 446), (253, 422, 282, 446),
        (348, 422, 415, 446), (425, 422, 454, 446), (464, 422, 492, 446),
        (135, 446, 538, 470), (405, 502, 456, 521), (465, 502, 487, 521),
        (496, 502, 519, 521), (337, 518, 529, 542),
    ],
    2: [
        (424, 331, 442, 345), (476, 331, 494, 345),
        (424, 597, 442, 612), (476, 597, 494, 612),
        (413, 664, 463, 683), (472, 664, 495, 683), (504, 664, 528, 683),
        (339, 689, 531, 714),
    ],
}
APPLICANT = {"applicant", "signature", "checkbox"}
# Fixture 6's body column, including room for a fourth baseline. The cell
# below the paragraph and both side margins must render byte-for-byte the same.
PARAGRAPH = pdf.Rect(40, 70, 330, 146)
BLANK_TEXT = "2026. 11. 30. 확인"


def blank_site(page: pdf.Page, number: int) -> dict:
    """Use the empty continuation of a known printed line in each owner's fixture."""
    if number == 3:
        # The last word of the large heading is 위임장. Its ink is visible only in the scan.
        reference = pdf.Rect(361, 80, 413, 101)
        at = [423, 90]
        if page.get_text("words") or not page.get_images():
            raise ValueError("fixture 3 must be an image-only scan")
    elif number == 4:
        reference, = page.search_for("바랍니다.")
        at = [reference.x1 + 13, (reference.y0 + reference.y1) / 2]
        if not visible_fonts(page, reference):
            raise ValueError("expected a visible final body line in the plain document")
    else:
        raise ValueError("blank typing requires fixture 3 or 4")
    return {"at": at, "reference": list(reference), "reference_text": "위임장" if number == 3 else "바랍니다.",
            "text": BLANK_TEXT, "scan": number == 3}


def plan(src: str, number: int, item: int | None = None) -> dict:
    """Identify the intended word independently of the UI hit-test or output."""
    with pdf.open(src) as doc:
        page = doc[0]
        if any(pg.rotation for pg in doc):
            raise ValueError("the checklist fixtures must be unrotated")
        targets = {}
        result = {"sizes": [list(pg.rect.br) for pg in doc], "targets": targets}
        if number == 9:
            lines = page.get_text("blocks")
            first, = [b for b in lines if b[4].startswith("관련 부서에서는")]
            second, = [b for b in lines if b[4].startswith("한 내 미제출")]
            targets["paragraph"] = list(pdf.Rect(first[:4]) | pdf.Rect(second[:4]))
            targets["first"] = list(page.search_for("부서에서는")[0])
            targets["name"] = list(page.search_for("김영희")[0])
            result["prefill"] = first[4].strip() + " " + second[4].strip()
            result["second"] = list(second[:4])
        if item == 15:
            site = blank_site(page, number)
            x, y = site["at"]
            # Allow pointer rounding to CSS pixels, and check every detected purpose.
            probe = pdf.Rect(x - 2, y - 2, x + 2, y + 2)
            if any(pdf.Rect(f.rect).intersects(probe) for f in fields.detect_fields(doc, 0, signatures=True)):
                raise ValueError("blank click intersects a detected field")
            h = pdf.Rect(site["reference"]).height / 2
            blank = pdf.Rect(x, y - h, min(x + 220, page.rect.x1), y + h)
            paper = page.get_pixmap(clip=blank, matrix=pdf.Matrix(SCALE, SCALE), colorspace=pdf.csGRAY)
            gray = np.frombuffer(paper.samples, np.uint8)
            if np.any(gray < np.percentile(gray, 90) - 40):
                raise ValueError("expected empty paper beside the reference line")
            targets.update(blank=list(blank), reference=site["reference"])
            return {**result, "edit": site}
        if number in (1, 2):
            # Main bold title, below the running header which also says 위임장.
            matches = [r for r in page.search_for("위임장") if 70 < r.y0 < 100]
            if len(matches) != 1:
                raise ValueError("expected one 위임장 in the main title")
            targets["title"] = list(matches[0])
        if number == 3:
            if page.get_text("words") or not page.get_images():
                raise ValueError("fixture 3 must be an image-only scan")
            targets["title"] = [361, 80, 413, 101]
        if number == 4:
            for key, word in [("amount", "1,250,000,000원"), ("name", "홍길동")]:
                hits = page.search_for(word)
                if len(hits) != 1:
                    raise ValueError(f"expected one {word}")
                targets[key] = list(hits[0])
        cases = {5: {"form_word": "방문"}, 6: {"paragraph": "신청서"},
                 7: {"outline": "접수증", "reference": "100"}}
        for key, token in cases.get(number, {}).items():
            word, = [w for w in page.get_text("words") if w[4] == token]
            targets[key] = list(word[:4])
        if number == 5 and (not page.get_xobjects() or any(f[6] == 0 for f in page.get_fonts(full=True))):
            raise ValueError("fixture 5 must paint its text inside a Form XObject")
        if number == 7:
            box = pdf.Rect(targets["outline"])
            if visible_fonts(page, box) or not any(d["rect"].intersects(box) for d in page.get_drawings()):
                raise ValueError("fixture 7 must paint the searchable word as vector outlines")
        if number == 6:
            result["paragraph_box"] = list(PARAGRAPH)
        if item in (12, 13, 14):
            result["edit"] = edit_spec(page, item)
            result["targets"]["edit_region"] = result["edit"]["region"]
        return result


def audit_offers(src: str, offered: list[dict]) -> dict:
    """Intersect actual UI offers with classified fields and hand-read writing areas."""
    issues = []
    source = "UI purpose"
    with pdf.open(src) as doc:
        classified = {}
        if (any(item.get("purpose") is None for item in offered)
                and "purpose" in inspect.signature(fields.detect_fields).parameters):
            for page in doc:
                classified[page.number + 1] = fields.detect_fields(doc, page.number, purpose="applicant")
        for item in offered:
            page, box = item["page"], pdf.Rect(item["rect"])
            reason = []
            if box.is_empty or not any(
                (pdf.Rect(area) + (-2, -2, 2, 2)).contains(box) for area in AREAS.get(page, [])
            ):
                reason.append("outside applicant writing areas")
            purpose = item.get("purpose")
            if purpose is not None:
                if purpose not in APPLICANT:
                    reason.append(f"purpose={purpose}")
            elif classified:
                source = "local detect_fields(purpose='applicant') + fixture geometry"
                if not any(abs(box & r) / max(abs(box | r), .01) >= .85
                           for f in classified.get(page, []) if (r := pdf.Rect(f.rect))):
                    reason.append("not in applicant purpose API result")
            else:
                source = "purpose API unavailable; checked hand-read fixture geometry"
            if reason:
                issues.append({"id": item["id"], "label": item["label"], "page": page,
                               "rect": list(box), "reason": ", ".join(reason)})
    return {"count": len(offered), "purpose_source": source, "unexpected": issues}


def raster(page: pdf.Page) -> np.ndarray:
    pix = page.get_pixmap(matrix=pdf.Matrix(SCALE, SCALE), colorspace=pdf.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


def pixels(rect: pdf.Rect, shape: tuple) -> tuple[slice, slice]:
    return (slice(max(0, math.floor(rect.y0 * SCALE)), min(shape[0], math.ceil(rect.y1 * SCALE))),
            slice(max(0, math.floor(rect.x0 * SCALE)), min(shape[1], math.ceil(rect.x1 * SCALE))))


def allowed_box(page: pdf.Page, box: pdf.Rect, images: list) -> pdf.Rect:
    """Snap only to the source JPEG's actual MCU grid. Never trust an output log."""
    allowed = pdf.Rect(box)
    for pl in images:
        if not pl.xref or not pl.bbox.intersects(box):
            continue
        if "DCTDecode" not in page.parent.xref_get_key(pl.xref, "Filter")[1]:
            continue
        with Image.open(io.BytesIO(page.parent.extract_image(pl.xref)["image"])) as im:
            w = 8 * max(layer[1] for layer in im.layer)
            h = 8 * max(layer[2] for layer in im.layer)
        pr = pl.pixel_rect_for(box)
        mcu = PixelRect(pr.x0 // w * w, pr.y0 // h * h,
                        min(pl.width, -(-pr.x1 // w) * w), min(pl.height, -(-pr.y1 // h) * h))
        allowed |= pl.page_rect_of(mcu)
    margin = 1 / SCALE
    return allowed + (-margin, -margin, margin, margin)


def visible_fonts(page: pdf.Page, box: pdf.Rect) -> set[str]:
    result = set()
    for span in text_spans(page):
        if span.visibility != "visible":
            continue
        for ch, _, rect in span.chars:
            r = pdf.Rect(rect)
            if not ch.isspace() and box.contains((r.tl + r.br) / 2):
                result.add(re.sub(r"^[A-Z]{6}\+", "", span.font))
    return result


def replacement_in_order(before: pdf.Page, after: pdf.Page, old: str, new: str) -> bool:
    """Check the complete page in extraction order, allowing whitespace from wrapping."""
    original, saved, old, new = ("".join(text.split()) for text in (before.get_text(), after.get_text(), old, new))
    start = original.find(old)
    while old and start >= 0:
        if original[:start] + new + original[start + len(old):] == saved:
            return True
        start = original.find(old, start + 1)
    return False


def _type3_charprocs(page: pdf.Page) -> dict:
    """Resolve explicit Type 3 character codes that name real glyph procedures."""
    valid = {}
    doc = pdf._as_pdf_document(page.parent)
    for xref, _, kind, family, name, _, owner in page.get_fonts(full=True):
        if kind != "Type3":
            continue
        if xref:
            obj = pdf.mupdf.pdf_new_indirect(doc, xref, 0)
        else:
            resources = (pdf.mupdf.pdf_new_indirect(doc, owner, 0).pdf_dict_gets("Resources") if owner
                         else pdf.mupdf.pdf_page_resources(pdf._as_pdf_page(page.this)))
            obj = resources.pdf_dict_gets("Font").pdf_dict_gets(name)
        diff = obj.pdf_dict_gets("Encoding").pdf_dict_gets("Differences")
        procedures = obj.pdf_dict_gets("CharProcs")
        codes = set()
        code = 0
        for i in range(diff.pdf_array_len()):
            item = diff.pdf_array_get(i)
            if item.pdf_is_int():
                code = item.pdf_to_int()
            elif item.pdf_is_name():
                if item.pdf_to_name() != ".notdef" and procedures.pdf_dict_get(item).pdf_is_stream():
                    codes.add(code)
                code += 1
        for key in (family, name, f"Type3 ({xref} 0 R)"):
            valid[key] = codes if key not in valid else valid[key] & codes
    return valid


def _logical_glyphs(page, box):
    glyphs, fills, paired = [], {}, set()
    for index, (span, visibility) in enumerate(zip(page.get_texttrace(), text_spans(page))):
        if visibility.visibility != "visible":
            continue
        seq, font, chars = span["seqno"], span["font"], span["chars"]
        if span["type"] == 0:
            fills[seq, font, chars] = index
        elif span["type"] == 1 and (seq - 1, font, chars) in fills:
            # Confirm the paired run's actual Tr in PDFium before accepting it.
            paired.add(fills.pop((seq - 1, font, chars)))
            continue
        for u, gid, _, bounds in chars:
            r = pdf.Rect(bounds)
            if not chr(u).isspace() and (r.tl + r.br) / 2 in box:
                glyphs.append((chr(u), gid, r, font, index))
    return glyphs, paired


def native_glyph_ink(page: pdf.Page, box: pdf.Rect, expected: str) -> dict:
    """Require each logical glyph to contribute visible pixels in the saved composition."""
    import pypdfium2 as pdfium

    glyphs, paired = _logical_glyphs(page, box)
    result = {"glyphs": len(glyphs), "fill_stroke_glyphs": sum(g[-1] in paired for g in glyphs), "ink_px": []}
    if "".join(ch for ch, *_ in glyphs) != "".join(expected.split()) or not glyphs:
        return dict(result, error="visible glyph sequence differs")
    type3 = _type3_charprocs(page)
    for _, gid, _, font, _ in glyphs:
        # In Type 3 text the trace carries a character code, which can start
        # at zero. In ordinary fonts glyph index zero denotes .notdef.
        mapped = gid in type3[font] if font in type3 else gid > 0
        if not mapped:
            return dict(result, error="replacement contains .notdef or an unmapped glyph")
    with pdf.open() as single:
        single.insert_pdf(page.parent, from_page=page.number, to_page=page.number, links=False)
        data = single.tobytes()
    with closing(pdfium.PdfDocument(data)) as doc, closing(doc[0]) as pg, closing(pg.get_textpage()) as tp:
        left, bottom, right, top = pg.get_bbox()
        unit = (page.rect * page.derotation_matrix).width / (right - left)
        matrix = pdf.Matrix(unit, 0, 0, -unit, -left * unit, top * unit)
        by_letter, by_object = defaultdict(list), defaultdict(list)
        for i in range(tp.count_chars()):
            obj = pdfium.raw.FPDFText_GetTextObject(tp, i)
            if not obj:  # PDFium's inferred spaces and line breaks have no show.
                continue
            addr = ctypes.cast(obj, ctypes.c_void_p).value
            bounds = pdf.Rect(tp.get_charbox(i)) * matrix
            by_object[addr].append((i, bounds))
            ch = chr(pdfium.raw.FPDFText_GetUnicode(tp, i))
            by_letter[ch].append((i, obj, addr, bounds))

        used, selected = set(), defaultdict(list)
        for ch, _, r, _, index in glyphs:
            candidates = [v for v in by_letter[ch] if v[0] not in used and r.intersects(v[3])]
            if not candidates:
                return dict(result, error=f"no PDFium glyph for {ch}")
            i, obj, addr, bounds = max(candidates, key=lambda v: abs(r & v[3]) / abs(r | v[3]))
            if index in paired and pdfium.raw.FPDFTextObj_GetTextRenderMode(obj) not in (2, 6):
                return dict(result, error="fill and stroke came from separate text shows")
            used.add(i)
            selected[addr].append((i, obj, r, bounds))

        scale = 300 / 72
        zoom = scale * page.rect.width / pg.get_width()
        w, h = math.ceil(pg.get_width() * zoom), math.ceil(pg.get_height() * zoom)
        display = page.rotation_matrix * pdf.Matrix(scale, scale)
        clip = (box * display).irect & pdf.IRect(0, 0, w, h)
        if clip.is_empty:
            return dict(result, error="replacement is outside the page")
        crop = tuple(max(0., v - .25) / zoom for v in (clip.x0, h - clip.y1, w - clip.x1, clip.y0))

        def render():
            with closing(pg.render(scale=zoom, crop=crop, draw_annots=True)) as bm:
                return bm.to_numpy().astype(np.int16)

        painted = render()
        for addr, chars in selected.items():
            obj = chars[0][1]
            mode = pdfium.raw.FPDFTextObj_GetTextRenderMode(obj)
            if mode not in (0, 1, 2, 4, 5, 6) or not pdfium.raw.FPDFPageObj_SetIsActive(obj, False):
                return dict(result, error="PDFium text object has no paint")
            try:
                changed = (np.abs(painted - render()) > 16).any(axis=2)
            finally:
                pdfium.raw.FPDFPageObj_SetIsActive(obj, True)
            for i, _, r, bounds in chars:
                # For a multi-character Tj/TJ, exclude every sibling's ink box
                # (and its antialiasing fringe) before crediting any changed pixel.
                extent = ((r & bounds) * display).irect & clip
                mask = changed[extent.y0-clip.y0:extent.y1-clip.y0,
                               extent.x0-clip.x0:extent.x1-clip.x0].copy()
                for j, sibling in by_object[addr]:
                    if j != i and not sibling.is_empty:
                        overlap = ((sibling * display).irect + (-1, -1, 1, 1)) & extent
                        if not overlap.is_empty:
                            mask[overlap.y0-extent.y0:overlap.y1-extent.y0,
                                 overlap.x0-extent.x0:overlap.x1-extent.x0] = False
                count = int(mask.sum()) if not extent.is_empty else 0
                result["ink_px"].append(count)
                if not count:
                    return dict(result, error="glyph knockout produced no visible pixels")
    return result


# The native checklist title consists of full-width Hangul syllables. Its
# ink bottom and syllable-body height are the visual baseline and cap height.
TITLE_SCALE = 12


def _glyph_metrics(ink: np.ndarray) -> dict:
    y, _ = np.nonzero(ink)
    height = int(y.max() - y.min() + 1)
    rows = np.pad(ink, 2)
    reach = max(2, round(.03 * height))
    widths = []
    for i in range(reach, len(rows) - reach, 2):
        for l, r in np.flatnonzero(np.diff(rows[i])).reshape(-1, 2):
            # Measure uprights away from turns, serifs and crossbar joins.
            if 1 < r - l < height / 3 and all(
                line[l + 1] and line[r] and not line[l - 1] and not line[r + 1]
                for line in (rows[i - reach], rows[i + reach])
            ):
                widths.append(r - l)
    if not widths:
        raise ValueError("no measurable upright stem")
    stem = float(np.median(widths))

    # On the longest upright of each title syllable, Gothic terminals end
    # nearly level. Myeongjo has a swept entrance or a tapered exit.
    columns = []
    for column in rows.T:
        runs = np.flatnonzero(np.diff(column)).reshape(-1, 2)
        columns.append(max(runs, key=lambda run: run[1] - run[0], default=(0, 0)))
    tops, bottoms = np.array(columns).T
    lengths = bottoms - tops
    peak = lengths.argmax()
    wide = lengths >= .9 * lengths[peak]
    first, last = next((a, b) for a, b in np.flatnonzero(np.diff(np.pad(wide, 1))).reshape(-1, 2)
                       if a <= peak < b)
    taper = max(np.ptp(edge[first:last]) for edge in (tops, bottoms))
    return {"class": "serif" if taper > .30 * stem else "sans", "stem_pt": stem / TITLE_SCALE,
            "height_pt": height / TITLE_SCALE, "bottom_px": int(y.max() + 1)}


def _title_metrics(page: pdf.Page, box: pdf.Rect, count: int) -> dict:
    pix = page.get_pixmap(matrix=pdf.Matrix(TITLE_SCALE, TITLE_SCALE), clip=box + (-2, -2, 2, 2),
                          colorspace=pdf.csGRAY, alpha=False)
    ink = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128
    occupied = np.flatnonzero(ink.any(axis=0))
    if count < 1 or not len(occupied):
        raise ValueError("empty title")
    left, right = int(occupied[0]), int(occupied[-1] + 1)
    pitch = (right - left) / count
    cuts = [left]
    spaces = np.flatnonzero(~ink.any(axis=0))
    for i in range(1, count):
        expected = left + i * pitch
        near = spaces[np.abs(spaces - expected) < .25 * pitch]
        if not len(near):
            raise ValueError("no gutter between title syllables")
        cuts.append(int(min(near, key=lambda x: abs(x - expected))))
    cuts.append(right)
    glyphs = []
    for l, r in zip(cuts, cuts[1:]):
        if not ink[:, l:r].any():
            raise ValueError("empty title syllable")
        glyph = _glyph_metrics(ink[:, l:r])
        glyph["baseline_pt"] = (pix.y + glyph.pop("bottom_px")) / TITLE_SCALE
        glyphs.append(glyph)
    allowed = (box * TITLE_SCALE).irect
    overflow = max(0, allowed.x0 - (pix.x + left), pix.x + right - allowed.x1)
    return {"glyphs": glyphs, "overflow_pt": overflow / TITLE_SCALE}


def compare_title(before, after, box, old, new):
    a = _title_metrics(before, box, len(old))
    b = _title_metrics(after, box, len(new))
    source = a["glyphs"]
    stem, height, baseline = (float(np.median([g[k] for g in source]))
                              for k in ("stem_pt", "height_pt", "baseline_pt"))
    failures = []
    for ch, glyph in zip(new, b["glyphs"]):
        glyph["stem_ratio"] = glyph["stem_pt"] / stem
        glyph["height_ratio"] = glyph["height_pt"] / height
        glyph["baseline_offset_pt"] = glyph["baseline_pt"] - baseline
        if any(glyph["class"] != g["class"] for g in source):
            failures.append(f"{ch} face class")
        if not .85 <= glyph["stem_ratio"] <= 1.15:
            failures.append(f"{ch} stem width")
        if not .95 <= glyph["height_ratio"] <= 1.05:
            failures.append(f"{ch} ink height")
        if abs(glyph["baseline_offset_pt"]) > .5:
            failures.append(f"{ch} visual baseline")
    if b["overflow_pt"]:
        failures.append("width overflow")
    return {"before": a, "after": b}, failures


def search_here(page: pdf.Page, text: str, box: pdf.Rect) -> list[pdf.Rect]:
    return [r for r in page.search_for(text) if abs(r & box) >= .65 * abs(r) and abs(r) > 0]


def texture(gray: np.ndarray) -> dict:
    # Relative contrast and edge softness tolerate the different shapes of Hangul glyphs.
    paper = float(np.percentile(gray, 90))
    ink = gray[gray < paper - 24]
    contrast = paper - float(np.percentile(ink, 10)) if ink.size else 0
    edges = float(np.mean(ink > paper - .75 * contrast)) if ink.size else 0
    return {"contrast": round(contrast, 2), "edge_fraction": round(edges, 3)}


def word_center(word: tuple) -> pdf.Point:
    rect = pdf.Rect(word[:4])
    return (rect.tl + rect.br) / 2


def compare_blank(page: pdf.Page, target: dict, box: pdf.Rect, reference: np.ndarray,
                  gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[dict, list[str]]:
    """Compare painted Hangul bodies and the four searchable tokens at the paper click."""
    errors = []
    x, y = target["at"]
    if not (box + (-2, -2, 2, 2)).contains(pdf.Point(x, y)):
        errors.append("typed box missed the paper click")
    contrast = texture(reference)["contrast"]
    threshold = max(24., .5 * contrast)
    ref_ink = reference < np.percentile(reference, 90) - threshold
    ink = gray_a - gray_b > threshold

    def height(mask):
        rows = np.flatnonzero(mask.any(axis=1))
        return (int(rows[-1] - rows[0]) + 1) / SCALE if rows.size else 0.

    ref_height = height(ref_ink)
    # Check visible ink against each token, including the Hangul suffix. Search
    # metrics on a hidden layer can extend above and below the actual scan ink.
    words = [w for w in page.get_text("words") if box.contains(word_center(w))]
    if [w[4] for w in words] != BLANK_TEXT.split():
        errors.append("typed box does not contain exactly the four expected searchable words")
    elif np.ptp([word_center(w).y for w in words]) > ref_height / 2:
        errors.append("expected the phrase on one line")
    origin = pdf.Point(math.floor(box.x0 * SCALE) / SCALE, math.floor(box.y0 * SCALE) / SCALE)
    phrase = pdf.Rect()
    new_height = 0.
    for w in words:
        local = pdf.Rect(w[:4]) - (origin.x, origin.y, origin.x, origin.y)
        region = pixels(local, ink.shape)
        if not ink[region].any():
            errors.append(f"no visible ink at searchable word {w[4]}")
        if w[4] == "확인":
            new_height = height(ink[region])
        phrase |= local
    if ink.any():
        ys, xs = np.nonzero(ink)
        # The hidden font may have slightly different bearings from the scan.
        bounds = pdf.Rect(xs.min() / SCALE, ys.min() / SCALE, (xs.max() + 1) / SCALE, (ys.max() + 1) / SCALE)
        margin = max(1., ref_height * .25)
        if phrase.is_empty or not (phrase + (-margin, -margin, margin, margin)).contains(bounds):
            errors.append("visible ink detached from searchable phrase")
        left = origin.x + xs.min() / SCALE
        center_y = origin.y + (ys.min() + ys.max() + 1) / (2 * SCALE)
        if max(abs(left - x), abs(center_y - y)) > max(2., ref_height / 2):
            errors.append("visible text displaced from click")
    ratio = new_height / ref_height if ref_height else 0.
    if not .8 <= ratio <= 1.2:
        errors.append(f"Hangul ink height {new_height:g} pt vs nearby {ref_height:g} pt exceeds ±20%")

    if target["scan"]:
        if any(kind not in ("fill-image", "ignore-text") and pdf.Rect(bounds).intersects(box)
               for kind, bounds in page.get_bboxlog()):
            errors.append("visible overlay drawn on the scan")
    else:
        visible = "".join(c for span in text_spans(page) if span.visibility == "visible"
                          for c, _, r in span.chars if box.contains((pdf.Rect(r).tl + pdf.Rect(r).br) / 2))
        if "".join(visible.split()) != "".join(BLANK_TEXT.split()) or any(
            pdf.Rect(im["bbox"]).intersects(box) for im in page.get_image_info()
        ):
            errors.append("expected the typed phrase as visible vector text")
    return {"reference_rect": target["reference"], "click_pt": [x, y], "reference_height_pt": ref_height,
            "typed_height_pt": new_height, "height_ratio": ratio}, errors


def paragraph_words(page: pdf.Page, space: float) -> Iterator[tuple]:
    """Read visible words, including ones separated only by text positioning."""
    for block in page.get_text("rawdict", clip=PARAGRAPH)["blocks"]:
        for line in block.get("lines", []):
            chars, box = [], pdf.Rect()
            for span in line["spans"]:
                if not span["alpha"] or not span["char_flags"] & (8 | 16):  # filled or stroked
                    continue
                for char in span["chars"]:
                    rect, c = pdf.Rect(char["bbox"]), char["c"]
                    if chars and (c.isspace() or rect.x0 - box.x1 > space / 2):
                        yield (*box, "".join(chars))
                        chars, box = [], pdf.Rect()
                    if not c.isspace():
                        chars.append(c)
                        box |= rect
            if chars:
                yield (*box, "".join(chars))


def compare_paragraph(before: pdf.Page, after: pdf.Page, target: dict) -> tuple[dict, list[str]]:
    """Check the full word sequence, displacement, collisions and measured spacing."""
    tolerance = pdf.Rect(target["rect"]).height * .4
    original = paragraph_rows(before.get_text("words", clip=PARAGRAPH), tolerance)
    normal = median(b[0] - a[2] for row in original for a, b in zip(row, row[1:]))
    edited = paragraph_rows(paragraph_words(after, normal), tolerance)
    source = [w for row in original for w in row]
    output = [w for row in edited for w in row]
    expected = [w[4] for w in source]
    i = expected.index(target["old"])
    expected[i] = target["text"]
    measured = [b[0] - a[2] for row in edited for a, b in zip(row, row[1:])]
    stats = {"source_rows": [[w[4] for w in row] for row in original],
             "output_rows": [[w[4] for w in row] for row in edited],
             "normal_gap_pt": normal, "max_gap_pt": max(measured, default=None)}
    errors = []
    if target["paragraph"] == "short" and measured and max(measured) > 1.5 * normal:
        errors.append(f"largest gap {max(measured):.2f} pt exceeds 1.5 × {normal:.2f} pt")
    for j, w in enumerate(output):
        for other in output[:j]:
            overlap = pdf.Rect(w[:4]) & pdf.Rect(other[:4])
            if overlap.width > .01 and overlap.height > .01:
                errors.append(f"overlapping word boxes: {other[4]} / {w[4]}")
    if expected != [w[4] for w in output]:
        return stats, errors + ["paragraph words missing, duplicated or out of reading order"]

    # A long word should move its immediate neighbour along the first line
    # and push a later word over the line break. A short one pulls the next
    # word back into the vacated space. Measure against the untouched input.
    following = []
    for old, new in zip(source[i + 1:], output[i + 1:]):
        dx = new[0] - old[0]
        dy = (new[1] + new[3] - old[1] - old[3]) / 2
        following.append({"word": old[4], "dx_pt": dx, "dy_pt": dy})
    stats["following"] = following
    neighbor = following[0]
    if target["paragraph"] == "long":
        if neighbor["dx_pt"] <= 1 or abs(neighbor["dy_pt"]) > tolerance:
            errors.append("next word did not move right on the first line")
        original_tail = {w[4] for w in original[0][i + 1:]}
        if len(edited) < 2 or not original_tail.intersection(w[4] for w in edited[1]):
            errors.append("no following word wrapped from the first line")
        if any(d["dy_pt"] < -tolerance or (abs(d["dy_pt"]) <= tolerance and d["dx_pt"] < -1)
               for d in following):
            errors.append("a following word moved backwards during expansion")
    elif neighbor["dx_pt"] >= -1 or abs(neighbor["dy_pt"]) > tolerance:
        errors.append("next word did not close the space left by the shorter replacement")
    return stats, errors


def _phrase_words(page: pdf.Page, value: str, box: pdf.Rect) -> list[tuple]:
    """Locate the complete requested phrase in the independently bounded area."""
    tokens = value.split()
    words = [w for w in page.get_text("words") if word_center(w) in box]
    for i in range(len(words)):
        group = words[i:i+len(tokens)]
        if [w[4] for w in group] == tokens:
            return group
    # Position-only spaces and substrings within a token are common in forms.
    if len(tokens) == 1:
        return [(*r, value) for r in page.search_for(value) if (r.tl+r.br)/2 in box][:1]
    return []


def verify(src: str, dest: str, targets: list[dict], directory: str) -> dict:
    """Compare all pages, including untouched pages, and measure every target separately."""
    errors, stats, page_stats = [], [], []
    prefix = Path(dest).read_bytes().startswith(Path(src).read_bytes())
    with pdf.open(src) as before, pdf.open(dest) as after:
        revisions = [before.version_count, after.version_count]
        if not prefix:
            errors.append("download lost original byte prefix")
        if after.is_repaired or revisions[1] != revisions[0] + 1:
            errors.append(f"expected one appended revision; found {revisions}")
        if len(before) != len(after):
            errors.append(f"page count {len(before)} → {len(after)}")
        if not targets or any(not 1 <= t["page"] <= len(before) for t in targets):
            errors.append("empty or out-of-range target inventory")
        for index in range(min(len(before), len(after))):
            pa, pb = before[index], after[index]
            a, b = raster(pa), raster(pb)
            if a.shape != b.shape or pa.rect != pb.rect or pa.rotation != pb.rotation or pa.cropbox != pb.cropbox:
                errors.append(f"page {index + 1} geometry changed")
                continue
            changed = np.any(a != b, axis=2)
            allowed = np.zeros_like(changed)
            images = placements(pa)
            for t in [t for t in targets if t["page"] == index + 1]:
                item = t.get("checklist")
                if item == 15:
                    t = {**t, **blank_site(pa, t["fixture"])}
                if item in (12, 13, 14):
                    if item == 14:
                        areas, detail, failures = compare_scan(pb, a, b, SCALE)
                    else:
                        areas, detail, failures = compare_native(pa, pb, item, SCALE)
                    for area in areas:
                        allowed[pixels(area, a.shape)] = True
                    stats.append({"key": t["key"], "page": index + 1, "allowed": [list(r) for r in areas],
                                  **detail})
                    errors.extend(f"{t['key']}: {f}" for f in failures)
                    spec = edit_spec(pa, item)
                    checks = ([(spec["rect"], spec["region"], spec["old"], spec["new"], 0.)] if item == 14 else
                              [(block["source"], block["output"], old, text, block["dy_pt"])
                               for block, old, text in zip(detail["blocks"], spec["original"], spec["expected"])
                               if block["text_changed"]])
                    stats[-1]["fidelity"] = []
                    for source, output, old, text, dy in checks:
                        group = _phrase_words(pb, text, pdf.Rect(output))
                        measured, failures = compare_fidelity(pa, pb, source, group, scan=item == 14,
                            original_text=old, shift_y=dy, leading=detail.get("source_leading_pt"),
                            paragraph=item in (12, 13),
                            scan_edit=t.get("scan_edit"), stencil=t.get("stencil"))
                        stats[-1]["fidelity"].append(measured)
                        errors.extend(f"{t['key']}: {f}" for f in failures)
                    for block in detail.get("blocks", []):
                        if block["text_changed"]:
                            crop = pixels(pdf.Rect(block["source"]) | pdf.Rect(block["output"]), a.shape)
                            if not changed[crop].any():
                                errors.append(f"{t['key']}: edited block has no visible change")
                    continue
                key, box = t["key"], PARAGRAPH if t.get("paragraph") else pdf.Rect(t["rect"])
                if box.is_empty or not pa.rect.contains(box):
                    errors.append(f"{key}: invalid target {box}")
                    continue
                outer = box if t.get("paragraph") else allowed_box(pa, box, images)
                allowed[pixels(outer, a.shape)] = True
                region = pixels(box, a.shape)
                aa, bb = a[region], b[region]
                gray_a, gray_b = aa.mean(axis=2), bb.mean(axis=2)
                added = int(np.count_nonzero(gray_a - gray_b > 16))
                erased = int(np.count_nonzero(gray_b - gray_a > 16))
                stat = {"key": key, "page": index + 1, "rect": list(box), "allowed": list(outer),
                        "changed_px": int(changed[region].sum()), "darker_px": added, "lighter_px": erased}
                stats.append(stat)
                if t.get("old") or item == 15:
                    source = pdf.Rect(t.get("reference", t["rect"]))
                    group = _phrase_words(pb, t["text"], box)
                    stat["fidelity"], failures = compare_fidelity(pa, pb, source, group,
                        scan=t.get("scan", False), original_text="" if item == 16 else t.get("reference_text", t.get("old", "")),
                        blank_at=t.get("at") if item == 15 else None, paragraph=item == 16, scan_edit=t.get("scan_edit"),
                        stencil=t.get("stencil"))
                    errors.extend(f"{key}: {f}" for f in failures)
                elif t.get("text"):
                    # Applicant fields start empty. Use the nearest printed
                    # exemplar, when the original sheet actually contains one.
                    candidates = pa.get_text("words") or (ocr.page_words(pa) if images else [])
                    point = ((box.tl+box.br)/2) * pa.rotation_matrix
                    ref = blank_reference(candidates, point, pa.rotation_matrix)
                    if ref:
                        source = pdf.Rect(ref[:4])
                        stat["fidelity"], failures = compare_fidelity(pa, pb, source,
                            _phrase_words(pb, t["text"], box), scan=not visible_fonts(pa, source),
                            original_text=ref[4], blank_at=point)
                        errors.extend(f"{key}: {f}" for f in failures)
                    elif candidates:
                        errors.append(f"{key}: no body-sized source type reference for blank insertion")
                    else:
                        stat["fidelity"] = {"reference_words": 0, "note": "No printed type on the source page"}
                if item == 16:
                    words = [w[4] for w in pb.get_text("words", sort=True) if box.contains(word_center(w))]
                    if "".join(words) != "".join(t["text"].split()):
                        errors.append(f"{key}: unexpected remaining text in the paragraph")
                    if np.min(b[pixels(pdf.Rect(t["second"]), b.shape)]) != 255:
                        errors.append(f"{key}: second visual line still contains ink")
                reference = gray_a
                if item == 15:
                    reference = a[pixels(pdf.Rect(t["reference"]), a.shape)].mean(axis=2)
                    stat["blank"], failures = compare_blank(pb, t, box, reference, gray_a, gray_b)
                    errors.extend(f"{key}: {f}" for f in failures)
                if t.get("paragraph"):
                    stat["layout"], failures = compare_paragraph(pa, pb, t)
                    errors.extend(f"{key}: {f}" for f in failures)
                for label, arr in [("before", a), ("after", b)]:
                    crop = pixels(box + (-8, -8, 8, 8), a.shape)
                    Image.fromarray(arr[crop]).save(Path(directory) / f"{key}-{label}.png")
                if added < 4 or (t.get("old") and erased < 4):
                    errors.append(f"{key}: insufficient visible ink change (+{added}/-{erased} pixels)")
                if t.get("text"):
                    # Blank typing's searchable phrase still belongs to the editor box.
                    search_box = box if item == 15 else outer
                    if not search_here(pb, t["text"], search_box):
                        errors.append(f"{key}: replacement not searchable in target")
                    if search_here(pa, t["text"], search_box):
                        errors.append(f"{key}: replacement already present in original target")
                if t.get("old") and search_here(pb, t["old"], outer):
                    errors.append(f"{key}: original text still searchable in target")
                if t.get("suffix"):
                    if not pb.search_for(t["text"] + t["suffix"]):
                        errors.append(f"{key}: adjacent text {t['suffix']} lost")
                if t.get("match_style"):
                    try:
                        stat["visual_style"], failures = compare_title(pa, pb, box, t["old"], t["text"])
                        errors.extend(f"{key}: {failure}" for failure in failures)
                    except ValueError as exc:
                        errors.append(f"{key}: cannot measure title ink ({exc})")
                if t.get("scan"):
                    old, new = texture(reference), texture(gray_b)
                    stat["texture"] = [old, new]
                    if (not old["contrast"] or not .60 <= new["contrast"] / old["contrast"] <= 1.4
                            or abs(old["edge_fraction"] - new["edge_fraction"]) > .3):
                        errors.append(f"{key}: ink contrast or edge softness differs from source")
                    if visible_fonts(pb, box):
                        errors.append(f"{key}: visible font drawn over scan")
                    # Both acceptance scans contain one opaque, page-sized source image.
                    new_images = placements(pb)
                    if len(images) != 1 or len(new_images) != 1 or images[0].bbox != new_images[0].bbox:
                        errors.append(f"{key}: full-page scan placement changed")
                    elif before.xref_stream_raw(images[0].xref) == after.xref_stream_raw(new_images[0].xref):
                        errors.append(f"{key}: original raster untouched")
                if t.get("seal"):
                    # The supplied seal is red. Black text or any random dark rectangle must fail.
                    rb = bb[:, :, 0].astype(int) - bb[:, :, 1].astype(int)
                    red = int(np.count_nonzero((rb > 35) & changed[region]))
                    stat["seal_red_px"] = red
                    if red < 8:
                        errors.append(f"{key}: red seal missing in placement")
            exterior = int((changed & ~allowed).sum())
            if any(t.get("checklist") == 15 for t in targets):
                boxes = [pdf.Rect(t["rect"]) for t in targets if t["page"] == index + 1]

                def untouched_words(page):
                    return [w[:5] for w in page.get_text("words")
                            if not any(r.contains(word_center(w)) for r in boxes)]

                if untouched_words(pa) != untouched_words(pb):
                    errors.append(f"page {index + 1}: searchable text changed outside the typed box")
            page_stats.append({"page": index + 1, "outside_changed_px": exterior})
            if exterior:
                errors.append(f"page {index + 1}: {exterior} changed pixels outside targets")
    return {"prefix": prefix, "revisions": revisions, "targets": stats, "pages": page_stats, "errors": errors}


if __name__ == "__main__":
    pdf.TOOLS.mupdf_display_errors(False)
    operation = {"plan": plan, "offers": audit_offers, "verify": verify}[sys.argv[1]]
    print(json.dumps(operation(**json.load(sys.stdin)), ensure_ascii=False))
