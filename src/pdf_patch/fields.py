"""Detect fillable fields on a page and infer the text style to use in each.

One raster pipeline serves born-digital and scanned forms: render the page as displayed,
extract long horizontal/vertical strokes morphologically, then
  - cell      : empty region enclosed by ruled lines
  - gap       : large bounded gap inside a cell ("금 ______ 원") or before 년/월/일
  - underline : horizontal rule that is not a table border, with room above it
  - checkbox  : small isolated square or empty printed bracket pair
Text comes from the PDF when present, or optionally from local OCR on image-only
scans. Ink analysis also works without either word source.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import ImageFont

from .geometry import page_box, rect_to_displayed
from .inspector import Span, _coverage_union, text_spans

S = 3.0  # analysis resolution, pixels per point (216 dpi)
DATE_TOKENS = ("년", "월", "일", "원")
SIGN_TOKENS = ("(서명", "(인)", "(날인", "(인", "서명", "날인")
SEAL_TOKENS = SIGN_TOKENS + ("(법인인감", "(인감", "(직인")
VALID_PURPOSES = ("applicant", "office", "signature", "checkbox", "not_a_field")
APPLICANT_PURPOSES = frozenset({"applicant", "signature", "checkbox"})


def is_unit_token(t: str) -> bool:
    """Word right after a blank on Korean forms: 년/월/일/원, 시/분 (also 분부터, 시간)."""
    return t[:1] in DATE_TOKENS or t in ("시", "분") or t.startswith(("분부터", "분까지", "시간", "시부터", "시까지"))


@dataclass
class Field:
    id: str
    page: int  # 1-based
    kind: str
    rect: list[float]  # unrotated page space, points
    label: str = ""
    context: str = ""  # row label left of the field, e.g. "신청금액" for "금 ___ 원"
    style: dict = field(default_factory=dict)
    confidence: float = 1.0
    purpose: str = "applicant"  # applicant | office | signature | checkbox | not_a_field
    purpose_confidence: float = 1.0
    reason: str = ""

    def to_dict(self, *, include_purpose: bool = False) -> dict:
        data = asdict(self)
        if not include_purpose:
            data.pop("purpose", None)
            data.pop("purpose_confidence", None)
            data.pop("reason", None)
        return data


# ------------------------------------------------------------------ helpers
def fix_mojibake(name: str) -> str:
    """'ÈÞ¸Õ¸íÁ¶' (EUC-KR bytes read as Latin-1) -> '휴먼명조'."""
    if name and any(0x80 <= ord(c) <= 0xFF for c in name):
        try:
            return name.encode("latin-1").decode("cp949")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return name
    return name


def render_gray(page: pymupdf.Page, scale: float = S) -> np.ndarray:
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def _ink(gray: np.ndarray) -> np.ndarray:
    thr = min(170, int(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]))
    return (gray < max(1, thr)).astype(np.uint8)


def line_masks(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = int(14 * S)
    h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    # bridge small breaks typical of scans
    h = cv2.morphologyEx(h, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (int(3 * S), 1)))
    v = cv2.morphologyEx(v, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(3 * S))))
    return h, v


def _scan_angle(gray: np.ndarray) -> float:
    """Measure rule slope by concentrating fragments into horizontal projection peaks."""
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    paper = cv2.blur(small, (1, 15))
    dark = (small < cv2.subtract(paper, 8)).astype(np.uint8)
    runs = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, 18), np.uint8))
    y, x = np.nonzero(runs[:, ::4])
    if len(x) < 20 or np.ptp(x) * 4 < 50 * S:
        return 0.0
    x = x * 4 - small.shape[1] / 2

    def score(angle: float) -> float:
        offset = y - np.tan(np.deg2rad(angle)) * x + small.shape[1]
        lower = offset.astype(int)
        part = offset - lower
        n = small.shape[0] + 2 * small.shape[1] + 2
        counts = np.bincount(lower, 1 - part, minlength=n)
        counts += np.bincount(lower + 1, part, minlength=n)
        return float(counts @ counts)

    coarse = max(np.arange(-2, 2.01, 0.2), key=score)
    angle = max(np.arange(coarse - 0.16, coarse + 0.17, 0.02), key=score)
    return float(angle) if score(angle) > 1.015 * score(0) else 0.0


def _scan_rules(gray: np.ndarray, bilevel: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Connect collinear rule fragments after removing short strokes of text."""
    def along_rows(image: np.ndarray, bridge: int, seed_length: int) -> np.ndarray:
        dark = (image < cv2.subtract(cv2.blur(image, (1, 17)), 8)).astype(np.uint8)
        seeds = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, seed_length), np.uint8))
        seeds = cv2.dilate(seeds, np.ones((3, 1), np.uint8))
        joined = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, np.ones((1, bridge), np.uint8),
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
        # A long fax closing kernel erodes observed endpoints near the page edge.
        # Keep the measured strokes as well as the bridges between fragments.
        if bilevel:
            joined |= seeds
        return cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, 45), np.uint8))

    # Consecutive Hangul labels often have aligned vertical stems. Require a
    # taller divider in gray scans, where the rules survive between glyphs.
    horizontal = along_rows(gray, 147 if bilevel else 15, 31)
    vertical = along_rows(gray.T, 51 if bilevel else 15, 31 if bilevel else 39)
    return horizontal, vertical.T.copy()


def _despeckle_fax(gray: np.ndarray) -> np.ndarray:
    """Remove isolated fax dots only when the page has a scattered noise floor."""
    _, components, stats, _ = cv2.connectedComponentsWithStats((gray < 225).astype(np.uint8))
    small = (stats[:, 2] <= 4) & (stats[:, 3] <= 4) & (stats[:, 4] <= 8)
    small[0] = False
    height, width = gray.shape
    margin = ((stats[:, 0] < .04 * width) | (stats[:, 0] > .96 * width) |
              (stats[:, 1] < .04 * height) | (stats[:, 1] > .96 * height))
    if np.count_nonzero(small) > max(50, gray.size * .0002) and np.count_nonzero(small & margin) > 12:
        # Include the resampling fringe but preserve neighboring strokes.
        isolated = small[components]
        spots = cv2.dilate(isolated.astype(np.uint8), np.ones((3, 3), np.uint8))
        return np.where(spots.astype(bool) & ((components == 0) | isolated), 255, gray)
    return gray


def _join_fax_fragments(gray: np.ndarray, horizontal: np.ndarray) -> None:
    """Low vertical sampling leaves separated, collinear dashes along a sloped rule."""
    thin = np.zeros_like(horizontal)
    thin[5:-5] = (gray[5:-5] < 220) & (gray[:-10] > 235) & (gray[10:] > 235)
    thin = cv2.morphologyEx(thin, cv2.MORPH_OPEN, np.ones((1, 26), np.uint8))
    joined = cv2.dilate(thin, np.ones((3, 1), np.uint8)) | horizontal
    segments = [(y + h // 2, x, x + w) for x, y, w, h, _ in cv2.connectedComponentsWithStats(joined)[2][1:]
                if w >= 26 and h <= 11]
    for row in _group_rows(segments, lambda r: r[0], lambda r: r[0], 4):
        left, right = min(r[1] for r in row), max(r[2] for r in row)
        if (len(row) >= 2 and right - left > .36 * gray.shape[1] and
                sum(b - a for _, a, b in row) > .20 * (right - left)):
            y = round(np.median([r[0] for r in row]))
            horizontal[max(0, y - 1):y + 2, left:right] = 1


def _rect_pt(x, y, w, h) -> list[float]:
    return [round(x / S, 2), round(y / S, 2), round((x + w) / S, 2), round((y + h) / S, 2)]


def _words_in(words, r: pymupdf.Rect):
    out = []
    for w in words:
        wr = pymupdf.Rect(w[:4])
        c = (wr.tl + wr.br) / 2
        if r.contains(c):
            out.append(w)
    return out


def _displayed_textpage(page: pymupdf.Page) -> pymupdf.TextPage:
    # Measure upright runs before MuPDF builds their boxes. Rotating an already
    # measured, reversed run can leave its ascender below the displayed baseline.
    return page.get_textpage(matrix=page.rotation_matrix, clip=page.rect, flags=pymupdf.TEXTFLAGS_WORDS)


def _style_spans(textpage: pymupdf.TextPage, visibility: list[Span], to_analysis: pymupdf.Matrix,
                 deskew: pymupdf.Matrix = pymupdf.Identity) -> tuple[list[dict], list[pymupdf.Rect]]:
    blocks = textpage.extractDICT()["blocks"]
    spans = [sp for b in blocks for line in b.get("lines", []) for sp in line["spans"] if sp["text"].strip()]
    hidden = [pymupdf.Rect(s.bbox) * to_analysis for s in visibility if s.visibility != "visible"]
    if deskew != pymupdf.Identity:
        for sp in spans:
            sp["bbox"] = list(pymupdf.Rect(sp["bbox"]) * deskew)
            sp["origin"] = list(pymupdf.Point(sp["origin"]) * deskew)
    return spans, hidden


def _field_to_page(f: Field, page: pymupdf.Page, to_page: pymupdf.Matrix) -> None:
    """Return analysis geometry to the unrotated crop box, including deskew."""
    if to_page == pymupdf.Identity:
        return
    r = pymupdf.Rect(f.rect)
    box = r * to_page & page_box(page)
    if "baseline_y" in f.style:
        x = (r.x0 + r.x1) / 2 if f.kind == "gap" else r.x0
        baseline = pymupdf.Point(x, f.style.pop("baseline_y")) * to_page
        if page.rotation:
            # Distance from the displayed top works even for a vertical baseline in storage.
            by = (baseline * page.rotation_matrix).y
            f.style["baseline_offset"] = round(by - rect_to_displayed(page, box).y0, 2)
        else:
            f.style["baseline_y"] = round(baseline.y, 2)
    f.rect = [round(v, 2) for v in box]


# ------------------------------------------------------------------ detection
def _sign_markers(words) -> list[tuple[pymupdf.Rect, pymupdf.Rect]]:
    """Locate the marker next to the blank and the final seal glyph within it."""
    markers = []
    tokens = (
        "(서명또는인)", "(서명또는날인)", "(서명,인)", "(서명·인)", "(서명․인)", "(서명/인)",
        "(서명)", "(날인)", "(인)", "(법인인감)", "서명", "날인",
    )
    compound_tokens = ("(서명또는인)", "(서명또는날인)", "(서명,인)", "(서명·인)", "(서명․인)", "(서명/인)")
    for row in _group_rows(words, lambda w: w[1], lambda w: w[3], 3):
        row.sort(key=lambda w: w[0])
        for i, word in enumerate(row):
            # PDF/OCR can split the marker at spaces or join the entire phrase.
            label = ""
            last = word
            for part in row[i:i + 8]:
                if part[0] - last[2] > 1.5 * (part[3] - part[1]):
                    break
                label += part[4].replace(" ", "").replace("（", "(").replace("）", ")")
                last = part
                if label in tokens:
                    marker = pymupdf.Rect(word[:4]) | pymupdf.Rect(part[:4])
                    anchor = pymupdf.Rect(part[:4])
                    if label in compound_tokens:
                        anchor.x0 = max(anchor.x0, anchor.x1 - 1.4 * anchor.height)
                    markers.append((marker, anchor))
                    break
                if not any(s.startswith(label) for s in tokens):
                    break
    return markers


def detect_applicant_fields(
    doc: pymupdf.Document,
    pno: int,
    *,
    ocr: bool = False,
    purpose: str | tuple[str, ...] | set[str] | frozenset[str] | list[str] | None = "applicant",
) -> list[Field]:
    """Detect fields intended for the applicant (including signatures and checkboxes)."""
    return detect_fields(doc, pno, ocr=ocr, signatures=True, purpose=purpose)


def detect_fields(
    doc: pymupdf.Document,
    pno: int,
    *,
    ocr: bool = False,
    signatures: bool = False,
    purpose: str | tuple[str, ...] | set[str] | frozenset[str] | list[str] | None = None,
) -> list[Field]:
    """Detect geometric blanks and classify who fills each field.

    With signatures=True, identify signature targets (`kind="sign"`) as well.
    With purpose="applicant", return only applicant/signature/checkbox fields;
    purpose=None (default) returns all detected geometric blanks with `.purpose` set.
    """
    page = doc[pno]
    textpage = _displayed_textpage(page)
    words = [w for w in textpage.extractWORDS() if w[4].strip()]
    pr = page_box(page)
    images = page.get_image_info()
    image_rects = [pymupdf.Rect(i["bbox"]) for i in images]
    img_area = sum(abs(r & pr) for r in image_rects)
    scanned = img_area >= 0.85 * abs(pr)
    if scanned and len(images) > 1:
        scanned = _coverage_union(image_rects, pr) >= 0.85
    gray = render_gray(page)
    deskew = pymupdf.Identity
    # A full-page image can also be a background under born-digital form text.
    visibility = text_spans(page)
    scan_layout = scanned and not any(span.visibility == "visible" for span in visibility)
    recognized = False
    if ocr and scan_layout and not words:
        try:
            from .ocr import page_words
        except ImportError:
            pass
        else:
            words = [w for w in page_words(page) if w[4].strip()]
            recognized = bool(words)
    use_words = not scanned or scan_layout
    bilevel = scan_layout and all(i["bpc"] == 1 for i in images)
    coarse_fax = bilevel and sum(
        abs(box & pr) for i, box in zip(images, image_rects)
        if min(i["width"] / max(.01, np.hypot(*i["transform"][:2])),
               i["height"] / max(.01, np.hypot(*i["transform"][2:4]))) < 1.8) > .5 * abs(pr)
    if scan_layout:
        angle = _scan_angle(gray) if min(gray.shape) >= 4 else 0
        if angle:
            H, W = gray.shape
            affine = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1)
            gray = cv2.warpAffine(gray, affine, (W, H), borderMode=cv2.BORDER_REPLICATE)
            a, b, tx, c, d, ty = affine.ravel()
            deskew = pymupdf.Matrix(a, c, b, d, tx / S, ty / S)
        if bilevel:
            gray = _despeckle_fax(gray)
        hmask, vmask = _scan_rules(gray, bilevel)
        if coarse_fax:
            _join_fax_fragments(gray, hmask)
    else:
        paper_level = float(np.median(gray))
        faint = (gray < paper_level - 25).astype(np.uint8)
        hmask, vmask = line_masks(faint)
    to_analysis = page.rotation_matrix * deskew
    # Local OCR returns unrotated crop coordinates. PDF words are already displayed.
    word_matrix = to_analysis if recognized else deskew
    if word_matrix != pymupdf.Identity:
        words = [(*tuple(pymupdf.Rect(w[:4]) * word_matrix), *w[4:]) for w in words]
    ink = _ink(gray)
    checkbox_ink = ink
    shade_limit = 232
    if scan_layout:
        shade_limit = min(shade_limit, np.median(gray[::8, ::8]) - 9)
        ink = ink | (gray < cv2.subtract(cv2.blur(gray, (25, 25)), 21)).astype(np.uint8)
    lines = cv2.dilate(hmask | vmask, np.ones((3, 3), np.uint8))
    text_ink = ink & (1 - lines)
    ink_boxes = [pymupdf.Rect(_rect_pt(*box)) for box in _ink_words(text_ink)] if scan_layout else []
    # open-sided tables (no outer left/right border) are common: close them for region finding
    bands, open_bands = _ruled_bands(hmask, coarse_fax) if bilevel else ([], [])
    closed = lines | close_table_sides(hmask, vmask)
    if bilevel:
        label_boxes = _fax_label_boxes(ink_boxes, words)
        anchors = [b for b in label_boxes if b.height >= 4 and b.width >= 2]
        _close_dotted_grids(closed, ink, vmask, bands, anchors)
        _repair_label_columns(closed, vmask, bands, anchors)
    out: list[Field] = []

    # --- enclosed regions (all of them define table edges; only some are field candidates)
    stats = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)[2]
    H, W = ink.shape
    # A scan of just a grid has no text to establish a reading direction. Keep
    # its original cell sizes and IDs when a viewer turns the page sideways.
    rotated_grid = bool(page.rotation) and scan_layout and not words and not ink_boxes
    regions: list[pymupdf.Rect] = []
    cells: list[pymupdf.Rect] = []
    for x, y, w, h, area in stats[1:]:
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1 or area < 0.85 * w * h:
            continue
        r = pymupdf.Rect(_rect_pt(x - 1, y - 1, w + 2, h + 2))
        if w >= 6 * S and h >= 5 * S:
            regions.append(r)
        sideways_cell = rotated_grid and page.rotation in (90, 270) and h >= 14 * S and 9 * S <= w <= 160 * S
        if (w >= 14 * S and 9 * S <= h <= 160 * S) or sideways_cell:
            cells.append(r)

    if scan_layout:
        cells = _split_at_dividers(cells, ink, words)
    brackets = bracket_checkboxes(page, deskew, textpage=textpage) if words and not recognized else []
    if scan_layout:
        brackets.extend(_ink_brackets(checkbox_ink))
    ink_brackets = brackets
    brackets = [b for b in brackets if any(r.contains(pymupdf.Rect(b)) for r in regions)
                or (bilevel and _between_rules(b, hmask, 220) and
                    any((abs(other[0] - b[0]) > 10 and abs(other[1] - b[1]) < 3) or
                        (abs(other[0] - b[0]) < 4 and 8 < abs(other[1] - b[1]) < 52) for other in brackets))]
    if recognized:
        for box in _word_brackets(words):
            # A line recognizer can place brackets several points into their
            # caption. Prefer the printed strokes when both sources see a box.
            r = pymupdf.Rect(box)
            nearby = [b for b in ink_brackets if abs((b[1] + b[3] - r.y0 - r.y1) / 2) < r.height * .6
                      and abs((b[0] + b[2] - r.x0 - r.x1) / 2) < r.height * 1.5]
            if nearby:
                box = min(nearby, key=lambda b: abs(b[0] - r.x0))
            if box not in brackets:
                brackets.append(box)
    checkbox_rects = find_checkboxes(ink, lines, words) + brackets
    for r in checkbox_rects:
        fb = Field("", pno + 1, "checkbox", [round(v, 2) for v in r], confidence=0.8)
        if r in brackets:
            fb.style["box"] = "bracket"
        out.append(fb)

    for r in cells:
        inner = r + (2, 2, -2, -2)
        xi, yi = int(inner.x0 * S), int(inner.y0 * S)
        sub = text_ink[yi:int(inner.y1 * S), xi:int(inner.x1 * S)]
        if not sub.size:
            continue
        paper = gray[yi:int(inner.y1 * S), xi:int(inner.x1 * S)][sub == 0]
        if paper.size and float(np.median(paper)) < shade_limit:
            continue  # shaded cell: on Korean public forms these are for the office, not the applicant
        wds = _words_in(words, inner)
        has_box = any(pymupdf.Rect(cb).intersects(inner) for cb in checkbox_rects)
        if has_box:
            continue
        if wds and use_words:
            gaps = gaps_from_words(pno, r, wds)
            if not recognized or sub.mean() < 0.002:
                out.extend(gaps or label_in_cell(pno, r, _union([pymupdf.Rect(w_[:4]) for w_ in wds]), "".join(w_[4] for w_ in wds)))
                continue
            out.extend(f for f in gaps if _clear_gap(f, text_ink))
        if sub.mean() < 0.002:
            out.append(Field("", pno + 1, "cell", [round(v, 2) for v in r]))
            continue
        gaps = []
        if ink_boxes:
            row_boxes = [b for b in ink_boxes if inner.contains((b.tl + b.br) / 2)]
            gaps = _scan_text_gaps(pno, row_boxes, text_ink, r)
        gaps = gaps or gaps_from_ink(pno, r, sub, xi, yi)
        if gaps:
            out.extend(gaps)
        else:
            if recognized:
                # Numbered lists of required documents often leave their right
                # half blank. That whitespace belongs to the printed list.
                markers = [w[1] for w in wds if re.match(r"^\d{1,2}[.)]", w[4])]
                if len(markers) >= 2 and max(markers) - min(markers) > 5:
                    continue
            ys, xs = np.nonzero(sub)
            ib = pymupdf.Rect((xi + xs.min()) / S, (yi + ys.min()) / S, (xi + xs.max() + 1) / S, (yi + ys.max() + 1) / S)
            label = "".join(w[4] for w in wds) if recognized else ""
            out.extend(label_in_cell(pno, r, ib, label))

    # --- underlines: horizontal rules that are not table edges and not text strokes
    nh, _, hst, _ = cv2.connectedComponentsWithStats(hmask, connectivity=8)
    edges = [(r.y0, r.x0, r.x1) for r in regions] + [(r.y1, r.x0, r.x1) for r in regions]
    word_rects = [pymupdf.Rect(w_[:4]) for w_ in words]
    for i in range(1, nh):
        x, y, w, h, _ = hst[i]
        if w < 30 * S or h > 3 * S:
            continue
        ly, lx0, lx1 = (y + h / 2) / S, x / S, (x + w) / S
        covered = sum(max(0.0, min(lx1, ex1) - max(lx0, ex0)) for ey, ex0, ex1 in edges if abs(ly - ey) < 3)
        if covered > 0.4 * (lx1 - lx0):  # union of adjacent region edges -> table rule
            continue
        if scan_layout and not _scan_underline(gray, ink, hmask, hst[1:], (x, y, w, h)):
            continue
        stroke = pymupdf.Rect(lx0, y / S, lx1, (y + h) / S)
        if any(wr.intersects(stroke) for wr in word_rects):  # heavy glyph strokes (titles)
            continue
        above = pymupdf.Rect(lx0, ly - 16, lx1, ly - 1)
        if _words_in(words, above):
            continue
        out.append(Field("", pno + 1, "underline", [round(lx0, 2), round(ly - 15, 2), round(lx1, 2), round(ly, 2)], confidence=0.8))

    # --- date gaps on free text lines: from text when present, else from ink
    if words and use_words:
        out.extend(f for f in date_gaps(pno, words, cells) if not recognized or _clear_gap(f, text_ink))
    if scan_layout:
        free = [b for b in ink_boxes if not any(c.contains((b.tl + b.br) / 2) for c in cells)]
        for f in _scan_text_gaps(pno, free, text_ink):
            # Respect rows in an embedded layer. Local OCR can miss a single
            # unit in an otherwise recognized row, so also retain its ink gaps.
            if recognized or not any(f.rect[1] - 2 <= (w[1] + w[3]) / 2 <= f.rect[3] + 2 for w in words):
                out.append(f)
    elif not (words and use_words):
        out.extend(date_gaps_ink(pno, text_ink, cells))

    if bilevel and label_boxes:
        for band in bands:
            if _intake_strip(band, ink_boxes, text_ink):
                out = [f for f in out if not band.contains((pymupdf.Rect(f.rect).tl + pymupdf.Rect(f.rect).br) / 2)]
                continue
            out.extend(_label_fields(pno, band, label_boxes, cells, checkbox_rects, text_ink))
        for band in open_bands:
            out.extend(_label_fields(pno, band, label_boxes, cells, checkbox_rects, text_ink, paired=True))
    out = dedupe(out)
    to_page = ~to_analysis
    if scan_layout:
        def order_box(f):
            return pymupdf.Rect(f.rect) * to_page if rotated_grid else f.rect
        rows = _group_rows(out, lambda f: order_box(f)[1], lambda f: order_box(f)[1], 3.0)
        out = [f for row in rows for f in sorted(row, key=lambda f: order_box(f)[0])]
    else:
        out.sort(key=lambda f: (round(f.rect[1] / 6), f.rect[0]))
    spans, hidden_boxes = _style_spans(textpage, visibility, to_analysis, deskew)
    if recognized:
        words = [w for w in words if w[4].strip("[]［］ ")]
    sign_markers = _sign_markers(words)
    for i, f in enumerate(out):
        f.id = f"p{pno + 1}-f{i + 1:02d}"
        if not f.label and f.kind == "gap" and words:
            f.label = unit_after(f, words)
        f.context = row_context(f, words)
        f.label = f.label or guess_label(f, words) or f.context
        f.style = {**infer_style(f, spans, hidden_boxes, gray, ink, lines), **f.style}
        if signatures and f.kind in ("gap", "underline", "cell"):
            r = pymupdf.Rect(f.rect)
            is_unit_gap = f.kind == "gap" and is_unit_token(f.label)
            matches = (
                [] if is_unit_gap else [
                    (m, anchor) for m, anchor in sign_markers
                    if min(m.y1, r.y1) - max(m.y0, r.y0) >= 0.35 * min(m.height, r.height)
                    and -3 <= m.x0 - r.x1 <= 24
                ]
            )
            if matches:
                _, anchor = min(matches, key=lambda pair: abs(pair[0].x0 - r.x1))
                f.kind = "sign"
                f.style["sign_marker"] = list(anchor * to_page)
            elif re.fullmatch(r"[(（]?(서명|날인|인|서명또는인|서명또는날인)[)）]?", f.label.replace(" ", "")):
                f.kind = "sign"
            elif scan_layout and not words and f.kind == "underline":
                # A signature rule below date units, flanked by a signer label and
                # a short ink marker. Both are needed on scans without a text layer.
                after = [b for b in ink_boxes if -2 <= b.x0 - r.x1 <= 18 and b.y0 < r.y1 and b.y1 > r.y0]
                before = any(-2 <= r.x0 - b.x1 <= 25 and b.y0 < r.y1 and b.y1 > r.y0 for b in ink_boxes)
                date_above = any(g.label in ("년", "월", "일") and 0 < r.y0 - g.rect[3] < 90 for g in out[:i])
                if after and before and date_above:
                    f.kind = "sign"
                    f.style["sign_marker"] = list(min(after, key=lambda b: b.x0) * to_page)
            elif scan_layout and not words and f.kind == "gap" and not f.label:
                after = [b for b in ink_boxes if -2 <= b.x0 - r.x1 <= 22 and b.y0 < r.y1 and b.y1 > r.y0]
                before = any(-2 <= r.x0 - b.x1 <= 30 and b.y0 < r.y1 and b.y1 > r.y0 for b in ink_boxes)
                date_above = any(g.label in ("년", "월", "일") and 2 < r.y0 - g.rect[3] < 55 for g in out[:i])
                if date_above and before and r.width >= 35 and (after or r.x0 > 0.35 * gray.shape[1] / S):
                    f.kind = "sign"
                    if after:
                        f.style["sign_marker"] = list(min(after, key=lambda b: b.x0) * to_page)
    purpose_ctx = _build_purpose_context(
        page, gray, ink, text_ink, shade_limit, scan_layout, words, spans,
        regions, cells, ink_boxes, sign_markers, to_analysis,
    )
    _classify_fields_with_context(out, purpose_ctx)
    for f in out:
        _field_to_page(f, page, to_page)
    out = restore_logged_fields(doc, pno, out)
    return _filter_by_purpose(out, purpose)


_LOG_RE = re.compile(r"<pdfpatch:page>(\d+)</pdfpatch:page>\s*<pdfpatch:rect>([-\d. ]+)</pdfpatch:rect>\s*<pdfpatch:mode>([^<]*)</pdfpatch:mode>")


LOGGED_ENTRY_MODES = {"fill", "erase+fill", "erase"}


def logged_rects(doc: pymupdf.Document, pno: int) -> list[pymupdf.Rect]:
    """Field rectangles pdf-patch filled earlier on this page (from its own XMP edit log)."""
    try:
        xmp = doc.get_xml_metadata() or ""
    except Exception:  # noqa: BLE001
        return []
    out: list[pymupdf.Rect] = []
    for m in _LOG_RE.finditer(xmp):
        # only edits that wrote an entry into a field (not e.g. "make-fillable" or "edit-native")
        if int(m.group(1)) != pno + 1 or m.group(3).strip() not in LOGGED_ENTRY_MODES:
            continue
        vals = [float(v) for v in m.group(2).split()]
        if len(vals) == 4:
            r = pymupdf.Rect(vals)
            if not r.is_empty and all(max(abs(a - b) for a, b in zip(r, o)) > 0.5 for o in out):
                out.append(r)
    return out


def restore_logged_fields(doc: pymupdf.Document, pno: int, fields: list[Field]) -> list[Field]:
    """Re-opening a PDF that pdf-patch filled: the earlier entry sits inside its field, so detection
    sees it as a label and shrinks the field. Restore the logged field geometry instead, and take
    the label from text left of it (never the entry itself)."""
    logged = logged_rects(doc, pno)
    if not logged:
        return fields
    page = doc[pno]
    words = [w for w in page.get_text("words") if w[4].strip()]
    for lr in logged:
        outside = [w for w in words if not lr.contains((pymupdf.Rect(w[:4]).tl + pymupdf.Rect(w[:4]).br) / 2)]
        hits = [f for f in fields if f.kind in ("cell", "gap", "underline", "sign", "free") and pymupdf.Rect(f.rect).intersects(lr)]
        if hits:
            f = max(hits, key=lambda h: abs(pymupdf.Rect(h.rect) & lr))
            if abs(pymupdf.Rect(f.rect) & lr) >= 0.9 * abs(lr) and abs(pymupdf.Rect(f.rect)) <= 1.2 * abs(lr):
                continue  # detection already matches the logged field
            fields = [g for g in fields if g is f or not lr.contains(pymupdf.Rect(g.rect))]
        else:
            f = Field(f"p{pno + 1}-m{len(fields) + 1:02d}", pno + 1, "cell", [], confidence=0.9)
            fields.append(f)
        f.rect = [round(v, 2) for v in lr]
        f.label = guess_label(f, outside) or f.label
        f.context = row_context(f, outside) or f.context
        f.style.pop("baseline_y", None)  # recompute from the restored box at fill time
        if f.purpose not in APPLICANT_PURPOSES:
            f.purpose = "signature" if f.kind == "sign" else ("checkbox" if f.kind == "checkbox" else "applicant")
            f.purpose_confidence = 0.95
            f.reason = "logged_applicant_field"
    return fields


PRIORITY = {"checkbox": 0, "underline": 1, "gap": 2, "cell": 3}


def _split_at_dividers(cells: list[pymupdf.Rect], ink: np.ndarray, words) -> list[pymupdf.Rect]:
    """Split a low table row at short dividers the rule detector found too short.

    Such a divider joins the rules above and below the row, so its column is
    inked over the cell's full height. A glyph stroke leaves paper between
    itself and the rules, and no recognized word may sit on a divider."""
    out = []
    for r in cells:
        x0, x1 = int((r.x0 + 2) * S), int((r.x1 - 2) * S)
        y0, y1 = int(r.y0 * S) + 1, int(r.y1 * S) - 1
        sub = ink[y0:y1, x0:x1]
        if r.height > 40 or sub.shape[0] < 3 or sub.shape[1] < 3:
            out.append(r)
            continue
        full = np.flatnonzero(sub.mean(axis=0) >= 0.97)
        cuts = []
        for run in np.split(full, np.flatnonzero(np.diff(full) > 1) + 1) if full.size else []:
            if run[-1] - run[0] + 1 > 2 * S:
                continue
            xc = (x0 + (run[0] + run[-1]) / 2) / S
            if not any(w[0] - 1 <= xc <= w[2] + 1 and w[1] < r.y1 and w[3] > r.y0 for w in words):
                cuts.append(xc)
        edges = [r.x0, *cuts, r.x1]
        pieces = [pymupdf.Rect(a, r.y0, b, r.y1) for a, b in zip(edges, edges[1:])]
        out.extend(pieces if len(pieces) > 1 and all(p.width >= 14 for p in pieces) else [r])
    return out


def dedupe(fields: list[Field]) -> list[Field]:
    """Drop fields mostly covered by a more specific one (checkbox > underline > gap > cell)."""
    keep: list[Field] = []
    for f in sorted(fields, key=lambda f: PRIORITY.get(f.kind, 9)):
        r = pymupdf.Rect(f.rect)
        dup = False
        for k in keep:
            other = pymupdf.Rect(k.rect)
            inter = r & other
            if inter.is_empty:
                continue
            # OCR and ink can describe the same unit gap with different height
            # and width. Their centres still locate the same writing position.
            same_gap = (k.kind == f.kind == "gap" and k.label == f.label and f.label
                        and r.contains((other.tl + other.br) / 2) and other.contains((r.tl + r.br) / 2))
            if same_gap or abs(inter) >= 0.6 * min(abs(r), abs(other)):
                dup = True
                break
        if not dup:
            keep.append(f)
    return keep


def close_table_sides(hmask: np.ndarray, vmask: np.ndarray) -> np.ndarray:
    """Virtual vertical rules joining the ends of two consecutive long horizontal rules that
    share an x end — only when a real vertical rule spans between them (same table)."""
    out = np.zeros_like(hmask)
    n, _, st, _ = cv2.connectedComponentsWithStats(hmask, connectivity=8)
    segs = sorted(((st[i][0], st[i][0] + st[i][2], st[i][1] + st[i][3] // 2) for i in range(1, n) if st[i][2] >= 100 * S),
                  key=lambda s: s[2])
    tol, max_gap = int(3 * S), int(220 * S)
    for i, a in enumerate(segs):
        for b in segs[i + 1:]:
            if b[2] - a[2] > max_gap:
                break
            if b[2] - a[2] <= 2 * S:
                continue
            ov0, ov1 = max(a[0], b[0]), min(a[1], b[1])
            if ov1 - ov0 < 50 * S:
                continue
            band = vmask[a[2] + int(2 * S):b[2] - int(2 * S), ov0:ov1]
            if band.size == 0 or not (band.mean(axis=0) >= 0.9).any():
                break  # next rule below belongs to another block
            for side in (0, 1):
                if abs(a[side] - b[side]) <= tol:
                    x = int((a[side] + b[side]) / 2) - (1 if side else 0)
                    out[a[2]:b[2] + 1, max(0, x - 1):x + 1] = 1
            break  # only the next rule down
    return out


def _scan_underline(gray, ink, hmask, rules, box) -> bool:
    """Require a continuous stroke clear of glyphs and surviving table borders."""
    x, y, w, h = box
    pad = int(2 * S)
    lo, hi = max(0, y - int(5 * S)), y + h + pad
    nearby = ink[lo:hi, x:x + w].copy()
    nearby[max(0, y - lo - pad):y + h - lo + pad] = 0
    if nearby.any(axis=0).mean() > 0.16:
        return False
    stroke = gray[y:y + h, x:x + w].min(axis=0)
    paper = gray[max(0, y - pad):hi, x:x + w].max(axis=0)
    if (paper.astype(np.int16) - stroke > 12).mean() < 0.82:
        return False
    if w >= 0.65 * ink.shape[1]:
        # Faxing can remove every perpendicular divider while leaving full-width rules.
        matches = ((abs(rules[:, 0] - x) < 6 * S) & (abs(rules[:, 0] + rules[:, 2] - x - w) < 6 * S)
                   & (abs(rules[:, 1] - y) > 2 * S))
        # A partially erased edge may align at only one end. Look for two
        # neighboring rules with the same span before rejecting an underline.
        aligned = (abs(rules[:, 0] - x) < 3 * S) | (abs(rules[:, 0] + rules[:, 2] - x - w) < 3 * S)
        overlap = np.minimum(x + w, rules[:, 0] + rules[:, 2]) - np.maximum(x, rules[:, 0])
        distance = abs(rules[:, 1] - y)
        repeated = aligned & (2 * S < distance) & (distance < 220 * S) & (overlap > 0.85 * np.maximum(w, rules[:, 2]))
        if matches.any() or np.count_nonzero(repeated) >= 2:
            return False
    ly = (y + h / 2) / S
    return not _between_rules([x / S, ly, (x + w) / S, ly], hmask)


def _between_rules(box, hmask: np.ndarray, reach: float = 95) -> bool:
    """Is the box within a band of the table that still has a top and bottom edge?"""
    x0, y0, x1, y1 = (int(v * S) for v in box)
    # Probe across the box, so a horizontal stroke inside a nearby word cannot enclose it.
    x0, x1 = max(0, x0 - int(10 * S)), min(hmask.shape[1], x1 + int(10 * S))
    if x1 <= x0:
        return False
    above = hmask[max(0, y0 - int(reach * S)):max(0, y0 - int(2 * S)), x0:x1]
    below = hmask[y1 + int(2 * S):y1 + int(reach * S), x0:x1]
    return bool((above.mean(axis=1) > 0.93).any() and (below.mean(axis=1) > 0.93).any())


def _ruled_bands(hmask: np.ndarray, coarse: bool) -> tuple[list[pymupdf.Rect], list[pymupdf.Rect]]:
    """Table bands in points. A coarse fax can lose even the outermost rules."""
    stats = cv2.connectedComponentsWithStats(hmask)[2][1:]
    rules = sorted(((y + h / 2, x, x + w) for x, y, w, h, _ in stats
                    if w >= 0.48 * hmask.shape[1] and h <= 3 * S))
    bands, open_bands = [], []
    for (y, x, end), (bot, xx, stop) in zip(rules, rules[1:]):
        if not (10 * S < bot - y < 450 * S and min(end, stop) - max(x, xx) > .70 * max(end - x, stop - xx)):
            continue
        band = pymupdf.Rect(min(x, xx) / S, y / S, max(end, stop) / S, bot / S)
        if coarse or band.height <= 225:
            bands.append(band)
        else:
            open_bands.append(band)
    if rules:
        y, x, end = rules[0]
        open_bands.append(pymupdf.Rect(x / S, max(0, y / S - 350), end / S, y / S))
        y, x, end = rules[-1]
        open_bands.append(pymupdf.Rect(x / S, y / S, end / S, min(hmask.shape[0] / S, y / S + 350)))
    return bands, open_bands


def _close_dotted_grids(closed: np.ndarray, ink: np.ndarray, vmask: np.ndarray,
                        bands: list[pymupdf.Rect], boxes: list[pymupdf.Rect]) -> None:
    """On thresholded paper two pale rules may leave ink only where they cross."""
    merged = cv2.dilate(ink, np.ones((9, 9), np.uint8))
    stats = cv2.connectedComponentsWithStats(merged)[2][1:]
    dots = [(x + w // 2, y + h // 2) for x, y, w, h, _ in stats if w <= 20 and h <= 20]
    for band in bands:
        left, top, right, bottom = (int(v * S) for v in band)
        pts = [(x, y) for x, y in dots if left < x < right and top < y < bottom]
        rows = [r for r in _group_rows(pts, lambda p: p[1], lambda p: p[1], S)
                if len(r) >= 3 and max(x for x, _ in r) - min(x for x, _ in r) >= 70 * S]
        if len(rows) < 2:
            # One dotted separator can survive below a row of centred headings.
            # Each proposed column needs a heading and a blank beneath it.
            if rows:
                row = sorted(rows[0])
                xs = [x for x, _ in row] + [right]
                y = round(np.median([py for _, py in row]))
                if (top + 9 * S < y < bottom - 9 * S and min(np.diff(xs)) > 20 * S and
                        all(_heading_over_blank(x / S, xx / S, band.y0, y / S, band.y1, boxes)
                            for x, xx in zip(xs, xs[1:]))):
                    closed[y - 1:y + 2, xs[0]:right + 1] = 1
                    for x in xs:
                        closed[y:bottom + 1, x - 1:x + 2] = 1
            continue
        cols = _group_rows([p for row in rows for p in row], lambda p: p[0], lambda p: p[0], S)
        xs = [round(np.mean([x for x, _ in col])) for col in cols if np.ptp([y for _, y in col]) > 8 * S]
        ys = [round(np.mean([y for _, y in row])) for row in rows]
        if len(xs) < 3 or min(np.diff(xs)) < 9 * S or min(np.diff(ys)) < 8 * S:
            continue
        dx, dy = np.median(np.diff(xs)), np.median(np.diff(ys))
        # Extend to the next surviving side. A wide stub column often sits on the left.
        visible = np.flatnonzero(vmask[ys[0]:ys[-1]].mean(axis=0) > 0.20)
        lefts = [x for x in (left, *visible) if 8 * S < xs[0] - x <= 2.2 * dx]
        rights = [x for x in (right, *visible) if 8 * S < x - xs[-1] <= 2.2 * dx]
        if lefts:
            xs.insert(0, max(lefts))
        if rights:
            xs.append(min(rights))
        if 8 * S < ys[0] - top < 1.5 * dy:
            ys.insert(0, top)
        if 8 * S < bottom - ys[-1] < 1.5 * dy:
            ys.append(bottom)
        for y in ys:
            closed[max(0, y - 1):y + 2, xs[0]:xs[-1] + 1] = 1
        for x in xs:
            closed[ys[0]:ys[-1] + 1, max(0, x - 1):x + 2] = 1


def _fax_label_boxes(boxes: list[pymupdf.Rect], words: list[tuple]) -> list[pymupdf.Rect]:
    """Use OCR for missing anchors. Its taller line boxes can span two measured columns."""
    if not words:
        return boxes
    result = list(boxes)
    measured = np.asarray([tuple(b) for b in boxes if b.width >= 2]).reshape(-1, 4)
    areas = (measured[:, 2] - measured[:, 0]) * (measured[:, 3] - measured[:, 1])
    for word in words:
        box = pymupdf.Rect(word[:4])
        extent = np.minimum(measured[:, 2:], word[2:4]) - np.maximum(measured[:, :2], word[:2])
        overlap = np.maximum(extent, 0).prod(axis=1)
        if not box.is_empty and not np.any(overlap > .35 * np.minimum(areas, abs(box))):
            result.append(box)
    return result


def _heading_over_blank(left: float, right: float, top: float, divider: float, bottom: float,
                        boxes: list[pymupdf.Rect]) -> bool:
    column = [b for b in boxes if left + 1 < (b.x0 + b.x1) / 2 < right - 1 and
              top < (b.y0 + b.y1) / 2 < bottom]
    if not column or max(b.y1 for b in column) > divider + 1:
        return False
    label = _union(column)
    return abs(label.x0 + label.x1 - left - right) < .3 * (right - left)


def _repair_label_columns(closed: np.ndarray, vertical: np.ndarray, bands: list[pymupdf.Rect],
                          anchors: list[pymupdf.Rect]) -> None:
    """Close a label stub and its writing column at the pitch of adjacent ruled rows."""
    segments = [(round((x + w / 2) / S, 1), y / S, (y + h) / S)
                for x, y, w, h, _ in cv2.connectedComponentsWithStats(vertical)[2][1:]
                if w <= 3 * S and h >= 25 * S]
    for band in bands:
        nearby = [b.height for b in bands if b is not band and 10 <= b.height <= 36 and
                  min(abs(b.y1 - band.y0), abs(b.y0 - band.y1)) < 65 and
                  min(b.x1, band.x1) - max(b.x0, band.x0) > band.width * .65]
        if not nearby:
            continue
        pitch = float(np.median(nearby))
        tracks = [(x, top, bottom) for x, top, bottom in segments if
                  band.x0 - 40 <= x <= band.x1 + 2 and bottom >= band.y0 - pitch and top <= band.y1 + pitch]
        walls = []
        for col in _group_rows(tracks, lambda t: t[0], lambda t: t[0], 1.5):
            coverage = sum(max(0, min(band.y1, b) - max(band.y0, a)) for _, a, b in col)
            if coverage >= .55 * band.height and max(b - a for _, a, b in col) >= 2 * pitch:
                walls.append(float(np.median([x for x, _, _ in col])))
        inside = [b for b in anchors if band.y0 < (b.y0 + b.y1) / 2 < band.y1]
        for left, middle, right in zip(walls, walls[1:], walls[2:]):
            if not (18 < middle - left <= 100 and right - middle >= max(45, 1.35 * (middle - left))):
                continue
            stubs = [b for b in inside if left - 1 <= b.x0 and b.x1 <= middle + 1]
            rows = [_union(row) for row in _rows_by_overlap(stubs)]
            if not rows or any(r.height > 1.4 * pitch for r in rows):
                continue
            # A pair of walls alone does not make an entry. Look for a blank on the
            # right of a printed row, and veto walls which would cut through labels.
            if any(b.x0 + 2 < wall < b.x1 - 2 for b in inside for wall in (left, middle, right)):
                continue
            writing_column = [b for b in inside if middle + 2 < b.x0 < right - 2]
            if all(any(b.y1 > row.y0 and b.y0 < row.y1 for b in writing_column) for row in rows):
                continue
            centers = [(r.y0 + r.y1) / 2 for r in rows]
            if len(centers) > 1:
                peers = [(b.y0 + b.y1) / 2 for b in inside if b.width >= 5 and
                         (b.x1 <= left or b.x0 >= middle) and b.height < 1.25 * pitch]
                if sum(any(abs(c - p) < .3 * pitch for p in peers) for c in centers) < 2:
                    continue  # a wrapped stub beside a single tall writing area
            if len(centers) == 1 and band.height > 1.45 * pitch:
                continue
            if any(b - a < .75 * pitch for a, b in zip(centers, centers[1:])):
                continue
            splits = [band.y0]
            for a, b in zip(centers, centers[1:]):
                # A tall merged row can precede a run of ordinary one-line rows.
                splits.append(b - pitch / 2 if b - a > 1.5 * pitch else (a + b) / 2)
            splits.append(band.y1)
            if any(b.x1 > left + 1 and b.x0 < right - 1 and b.y0 + 1 < y < b.y1 - 1
                   for y in splits for b in inside):
                continue
            x0, xm, x1 = (round(x * S) for x in (left, middle, right))
            y0, y1 = round(band.y0 * S), round(band.y1 * S)
            for x in (x0, xm, x1):
                closed[y0:y1 + 1, max(0, x - 1):x + 2] = 1
            for pos in splits:
                y = round(pos * S)
                closed[y - 1:y + 2, x0:x1 + 1] = 1


def _single_label_row(pno: int, band: pymupdf.Rect, labels, cells, checkboxes) -> list[Field]:
    """One ruled row with a short left stub, or two widely separated stubs."""
    blanks = []
    if len(labels) == 2 and 12 <= band.height <= 36:
        left, right = labels
        if (left.x1 < band.x0 + .3 * band.width and right.x0 > band.x0 + .40 * band.width
                and right.x0 - left.x1 > 50 and band.x1 - right.x1 > 50
                and max(left.width, right.width) < .2 * band.width
                and abs(left.y0 - right.y0) < 3 and min(left.width, right.width) >= 8):
            blanks = [(left.x1 + 4, right.x0 - 4), (right.x1 + 4, band.x1 - 4)]
    if not blanks and band.height >= 22 and band.width >= 200:
        label = _union(labels)
        if (8 <= label.width < .3 * band.width and label.x1 < band.x0 + .35 * band.width
                and label.height < .65 * band.height
                and abs(label.y0 + label.y1 - band.y0 - band.y1) < .4 * band.height):
            blanks.append((label.x1 + 5, band.x1 - 3))
    fields = []
    for start, end in blanks:
        r = pymupdf.Rect(start, band.y0 + 1, end, band.y1 - 1)
        if not any(r.intersects(c) for c in cells) and not any(r.intersects(b) for b in checkboxes):
            fields.append(Field("", pno + 1, "cell", [round(v, 2) for v in r], confidence=0.5))
    return fields


def _label_fields(pno: int, band: pymupdf.Rect, boxes, cells, checkboxes, ink: np.ndarray, *,
                  paired: bool = False) -> list[Field]:
    """Recover entry space after repeated left-aligned labels when faxing erased the rules."""
    parts = [b for b in boxes if band.contains((b.tl + b.br) / 2)]
    rows = []
    for row in _rows_by_overlap(parts):
        chunks = []
        for b in sorted(row, key=lambda b: b.x0):
            if chunks and b.x0 - chunks[-1].x1 < 12:
                chunks[-1] |= b
            else:
                chunks.append(pymupdf.Rect(b))
        rows.append(chunks)
    if len(rows) == 1:
        return [] if paired else _single_label_row(pno, band, rows[0], cells, checkboxes)
    # Two left-aligned rows are evidence of a column. A heading and body text with
    # the same page margin alone are insufficient: require a second column beside it.
    labels = [label for row in rows for label in row]
    anchors = []
    for row in rows:
        for b in row:
            if not 10 <= b.width <= 0.38 * band.width:
                continue
            if any(abs(b.x0 - x) < 3 for x in anchors):
                continue
            for other in rows:
                if not any(c.width >= 10 and abs(c.x0 - b.x0) < 3 and 10 < abs(b.y0 - c.y0) < 65
                           for c in other):
                    continue
                # A flush-left label can sit at the actual table margin. Require
                # a second label column repeating on both rows to exclude prose.
                if b.x0 < band.x0 + 14 and not any(
                        a.x0 - b.x1 >= 44 and abs(a.x0 - c.x0) < 3
                        for a in row for c in other):
                    continue
                anchors.append(b.x0)
                break
    anchors = [x for x in anchors if any(any(abs(b.x0 - x) < 3 for b in row) and
               any(abs(c.x0 - x) > 60 and c.width >= 8 and c.x0 > band.x0 + 12 for c in row)
               for row in rows)]
    if not anchors:
        return []
    out = []
    for index, row in enumerate(rows):
        if paired and not any(other is not row and 10 < abs(row[0].y0 - other[0].y0) < 45 and
                              sum(any(abs(a.x0 - b.x0) < 3 and a.width >= 10 and b.width >= 10 for b in other)
                                  for a in row) >= 2 for other in rows):
            continue
        if any(abs(cb[1] - label.y0) <= label.height * .7 for label in row for cb in checkboxes):
            continue
        # Group headings above several narrower subcolumns leave whitespace after
        # their titles. It is only the body of the table that can take entries.
        below = [b for lower in rows[index + 1:index + 3] for b in lower]
        if sum(sum(label.x0 - 2 <= b.x0 < label.x1 and 0 < b.y0 - label.y1 < 2 * label.height
                   for b in below) >= 2 for label in row) >= 2:
            continue
        # A final merged entry row may have only its centred stub label left.
        # Look for the same stub in the two preceding rows at the table's pitch.
        stub = False
        if len(row) == 1 and index >= 2:
            first, second = rows[index - 2:index]
            label = row[0]
            cx = (label.x0 + label.x1) / 2
            pitch = second[0].y0 - first[0].y0
            stub = (len(first) > 1 and len(second) > 1 and label.x1 < min(first[1].x0, second[1].x0) and
                    all(abs((prev.x0 + prev.x1) / 2 - cx) <= 3 for prev in (first[0], second[0])) and
                    label.height < pitch < 4 * label.height and
                    abs(label.y0 - second[0].y0 - pitch) < .35 * pitch)
        if len(row) > 5 or not (stub or any(any(abs(b.x0 - x) < 3 for x in anchors) for b in row)):
            continue
        for i, label in enumerate(row):
            if len(row) == 1 and label.width > 9 * label.height:
                continue  # a sentence beginning at the same margin as the stubs
            aligned = any(abs(label.x0 - x) < 3 for x in anchors)
            if label.width < 7 or (not stub and not aligned and
                                   (not i or label.x0 < band.x0 + 12 or label.width < 1.1 * label.height)):
                continue
            if any(c.contains((label.tl + label.br) / 2) for c in cells):
                continue
            edge = row[i + 1].x0 if i + 1 < len(row) else band.x1
            if (i + 1 < len(row) and row[i + 1].y0 > label.y0 + .65 * label.height
                    and any(abs(b.x0 - label.x0) < 3 and 0 < b.y0 - label.y1 < label.height for b in below)):
                continue  # wrapped stub, with a vertically centred neighbor
            right = edge - 4
            if i + 1 == len(row) and not stub:
                right = min([c.x0 - 5 for c in labels if
                             abs(c.y0 - label.y0) < 32 and label.x1 + 35 < c.x0 < right and
                             any(abs(c.x0 - x) < 3 for x in anchors)] + [right])
            if right - label.x1 < 44:
                continue
            # Avoid a date column, explanatory text, or labels above a list of choices.
            if label.width > 0.4 * band.width or any(
                    label.x0 - 2 < cb[0] < right and -6 < cb[1] - label.y0 < 34 for cb in checkboxes):
                continue
            if any(abs(c.x0 - label.x0) < 3 and 0 < c.y0 - label.y0 < 1.5 * label.height for c in labels):
                # The label wraps onto a second line.
                continue
            rect = pymupdf.Rect(label.x1 + 4, max(band.y0 + 1, label.y0 - 2),
                                right, min(band.y1 - 1, label.y1 + 6))
            if any(rect.contains((b.tl + b.br) / 2) for b in parts):
                continue  # text from an offset or multi-line neighboring row occupies the proposed field
            if any((rect & c).get_area() > 0.4 * rect.get_area() for c in cells):
                continue
            kind, unit = "cell", ""
            if i + 1 < len(row) and .6 < row[i + 1].width / row[i + 1].height < 1.45:
                if _matches_print(row[i + 1], ink, ("원",)):
                    kind, unit = "gap", "원"
            out.append(Field("", pno + 1, kind, [round(v, 2) for v in rect], label=unit, confidence=0.5))
            # Two bracketing label rows at the same pitch can retain the position of
            # an entirely blank trailing cell. Do not extrapolate past either end.
            if len(row) == 1 and aligned and 0 < index < len(rows) - 1:
                prev, nxt = rows[index - 1], rows[index + 1]
                if (len(prev) == len(nxt) == 2 and
                        all(abs(r[0].x0 - label.x0) < 3 for r in (prev, nxt)) and
                        abs(prev[1].x0 - nxt[1].x0) < 3 and abs(right + 4 - nxt[1].x0) < 3 and
                        abs(prev[0].y0 + nxt[0].y0 - 2 * label.y0) < label.height * .5):
                    tail = pymupdf.Rect(right + 1, rect.y0, band.x1 - 3, rect.y1)
                    if not any(tail.intersects(b) for b in (*parts, *cells, *checkboxes)):
                        out.append(Field("", pno + 1, "cell", [round(v, 2) for v in tail], confidence=0.5))
    return out


def _ink_brackets(ink: np.ndarray) -> list[list[float]]:
    """Pair narrow vertical stems with inward-facing serifs and an empty interior."""
    pieces = []
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(ink)[2][1:]:
        if not (4 * S <= h <= 18 * S and 2 <= w <= 0.36 * h):
            continue
        glyph = ink[y:y + h, x:x + w]
        if glyph.sum(axis=0).max() < 0.85 * h:
            continue  # curved parentheses, e.g. "(   )개"
        mid = np.nonzero(glyph[h // 4:-h // 4])[1]
        if not mid.size or np.ptp(mid) > max(3, 0.19 * h):
            continue
        top = np.nonzero(glyph[:max(2, h // 5)])[1]
        bottom = np.nonzero(glyph[-max(2, h // 5):])[1]
        center = mid.mean()
        inward = min(top.max(), bottom.max()) - center
        outward = center - max(top.min(), bottom.min())
        if max(inward, outward) >= 1:
            pieces.append((x, y, w, h, inward - outward))

    pieces.sort(key=lambda p: p[0])
    found = []
    for i, (x, y, w, h, stem) in enumerate(pieces):
        if stem < 0.35:
            continue
        for right, top, width, height, other in pieces[i + 1:]:
            if right - x > 3.1 * h:
                break
            if other > -0.35 or right - x - w < 0.36 * h or abs(y - top) > S or abs(y + h - top - height) > S:
                continue
            if not ink[max(y, top):min(y + h, top + height), x + w:right].any():
                y0, y1 = min(y, top), max(y + h, top + height)
                found.append(_rect_pt(x, y0, right + width - x, y1 - y0))
                break
    return found


def find_checkboxes(ink: np.ndarray, lines: np.ndarray, words) -> list[list[float]]:
    found = []
    cnts, hier = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (6 * S <= w <= 16 * S and 6 * S <= h <= 16 * S and abs(w - h) <= 0.2 * max(w, h)):
            continue
        approx = cv2.approxPolyDP(c, 0.08 * cv2.arcLength(c, True), True)
        if len(approx) != 4 or cv2.contourArea(c) < 0.88 * w * h:  # circles (○) fill ~0.785
            continue
        inner = ink[y + int(0.25 * h):y + int(0.75 * h), x + int(0.25 * w):x + int(0.75 * w)]
        if inner.size == 0 or inner.mean() > 0.05:
            continue
        pad = int(1.5 * S)
        ring = ink[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad].copy()
        ring[pad:pad + h, pad:pad + w] = 0
        if ring.mean() > 0.01:  # touching other ink -> part of a glyph or table
            continue
        r = pymupdf.Rect(_rect_pt(x, y, w, h))
        bad = [wd for wd in _words_in(words, r + (-1, -1, 1, 1)) if wd[4] not in ("□", "☐")]
        if bad:
            continue
        if not any(abs(r.x0 - f[0]) < 2 and abs(r.y0 - f[1]) < 2 for f in found):
            found.append(list(r))
    return found


def _union(rects: list[pymupdf.Rect]) -> pymupdf.Rect:
    u = pymupdf.Rect(rects[0])
    for r in rects[1:]:
        u |= r
    return u


def label_in_cell(pno: int, cell: pymupdf.Rect, text_box: pymupdf.Rect, label: str) -> list[Field]:
    """Government-form style: a small label at the cell's left/top, the rest is the entry area."""
    if text_box.x0 - cell.x0 > max(15.0, 0.2 * cell.width):
        return []  # centred text = a label cell, not label + entry area
    free_right = cell.x1 - text_box.x1
    if free_right >= max(40.0, 0.3 * cell.width):
        return [Field("", pno + 1, "cell", [round(text_box.x1 + 4, 2), round(cell.y0 + 1, 2), round(cell.x1 - 2, 2), round(cell.y1 - 1, 2)],
                      label=label, confidence=0.6)]
    free_below = cell.y1 - text_box.y1
    if free_below >= max(14.0, 1.3 * text_box.height):
        return [Field("", pno + 1, "cell", [round(cell.x0 + 2, 2), round(text_box.y1 + 2, 2), round(cell.x1 - 2, 2), round(cell.y1 - 1, 2)],
                      label=label, confidence=0.5)]
    return []


def bracket_checkboxes(page: pymupdf.Page, to_analysis: pymupdf.Matrix = pymupdf.Identity,
                       *, textpage: pymupdf.TextPage | None = None) -> list[list[float]]:
    """'[ ]동의 [ ]미동의' — bracket pairs with only blanks between, common on Korean forms."""
    out = []
    raw = page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES, textpage=textpage)
    for b in raw["blocks"]:
        for ln in b.get("lines", []):
            chars = [c for sp in ln["spans"] for c in sp["chars"]]
            for i, c in enumerate(chars):
                if c["c"] not in "[［":
                    continue
                for j in range(i + 1, min(i + 6, len(chars))):
                    cj = chars[j]["c"]
                    if cj in "]］":
                        r0 = pymupdf.Rect(c["bbox"]) * to_analysis
                        r1 = pymupdf.Rect(chars[j]["bbox"]) * to_analysis
                        if 0 < r1.x0 - r0.x1 <= 20:
                            out.append([round(r0.x0, 2), round(min(r0.y0, r1.y0), 2), round(r1.x1, 2), round(max(r0.y1, r1.y1), 2)])
                        break
                    if cj.strip():
                        break
    return out


def _word_brackets(words) -> list[list[float]]:
    """Locate empty bracket pairs when OCR supplies word boxes but no character boxes."""
    boxes = []
    for row in _group_rows(words, lambda w: w[1], lambda w: w[3], 3.0):
        row.sort(key=lambda w: w[0])
        opening = None
        for n, (x0, y0, x1, y1, text, *_) in enumerate(row):
            # Use exact word edges for standalone brackets. Within a word, use
            # narrower advances for ASCII than for the neighboring Korean text.
            widths = [0.5 if c.isascii() else 1.0 for c in text]
            scale = (x1 - x0) / sum(widths)
            left = x0
            for i, (ch, width) in enumerate(zip(text, widths)):
                right = left + scale * width
                if ch in "[［":
                    opening = pymupdf.Rect(left, y0, right, y1)
                elif ch in "]］" and opening is not None:
                    caption = text[i + 1:].lstrip()
                    if not caption and n + 1 < len(row) and row[n + 1][0] - right < y1 - y0:
                        caption = row[n + 1][4]
                    # "[ ]에는 ... 표를 합니다" illustrates the mark in instructions.
                    if (left - opening.x1 <= 20 and right > opening.x0
                            and not caption.startswith(("에는", "안에"))):
                        boxes.append(list(opening | pymupdf.Rect(left, y0, right, y1)))
                    opening = None
                elif not ch.isspace():
                    opening = None
                left = right
    return boxes


def _clear_gap(f: Field, ink: np.ndarray) -> bool:
    """Incomplete OCR can skip a printed unit and propose writing across it."""
    x0, y0, x1, y1 = (round(v * S) for v in f.rect)
    area = ink[max(0, y0):y1, max(0, x0):x1]
    return bool(area.size and (area.sum(axis=0) >= 2).mean() < 0.05)


def gaps_from_words(pno: int, cell: pymupdf.Rect, wds) -> list[Field]:
    out = []
    for row in _group_rows(wds, lambda w: w[1], lambda w: w[3], 3.0):
        out.extend(_row_gaps(pno, cell, sorted(row, key=lambda w: w[0])))
    return out


def _row_gaps(pno: int, cell: pymupdf.Rect, wds) -> list[Field]:
    out = []
    first = wds[0]
    if is_unit_token(first[4]) and first[0] - cell.x0 >= 20:  # "[____]년" at the start of a cell
        out.append(Field("", pno + 1, "gap", [round(cell.x0 + 3, 2), round(first[1] - 1, 2), round(first[0] - 2, 2), round(first[3] + 1, 2)],
                         label=first[4][:1], confidence=0.6))
    wide = [(a, b) for a, b in zip(wds, wds[1:]) if b[0] - a[2] >= 40]
    # "업체명 ___ 대표자 ___ (법인인감)": every signer on a sealed line gets its blank.
    sealed = len(wide) <= 3 and any(b[4].startswith(SEAL_TOKENS) for _, b in wide)
    for a, b in zip(wds, wds[1:]):
        gap = b[0] - a[2]
        y0, y1 = min(a[1], b[1]) - 1, max(a[3], b[3]) + 1
        if gap >= 15 and is_unit_token(b[4]):
            out.append(Field("", pno + 1, "gap", [round(a[2] + 2, 2), round(y0, 2), round(b[0] - 2, 2), round(y1, 2)], label=b[4][:2], confidence=0.7))
        elif gap >= 40 and (b[4].startswith(SIGN_TOKENS) or sealed and not is_unit_token(a[4])):
            out.append(Field("", pno + 1, "gap", [round(a[2] + 3, 2), round(y0, 2), round(b[0] - 3, 2), round(y1, 2)], label=a[4].rstrip(":"), confidence=0.7))
        elif gap >= max(30.0, 0.25 * cell.width):
            out.append(Field("", pno + 1, "gap", [round(a[2] + 2, 2), round(cell.y0 + 2, 2), round(b[0] - 2, 2), round(cell.y1 - 2, 2)], label=a[4], confidence=0.7))
    last = wds[-1]
    if last[4].endswith(":") and cell.x1 - last[2] >= 40 and cell.height <= 60:
        out.append(Field("", pno + 1, "gap", [round(last[2] + 3, 2), round(cell.y0 + 2, 2), round(cell.x1 - 2, 2), round(cell.y1 - 2, 2)], label=last[4].rstrip(":"), confidence=0.6))
    return out


def gaps_from_ink(pno: int, cell: pymupdf.Rect, sub: np.ndarray, xi: int, yi: int) -> list[Field]:
    cols = np.nonzero(sub.sum(0) > 0)[0]
    if cols.size < 2:
        return []
    out = []
    jumps = np.nonzero(np.diff(cols) > max(30 * S, 0.25 * cell.width * S))[0]
    for j in jumps:
        g0, g1 = (xi + cols[j]) / S, (xi + cols[j + 1]) / S
        out.append(Field("", pno + 1, "gap", [round(g0 + 2, 2), round(cell.y0 + 2, 2), round(g1 - 2, 2), round(cell.y1 - 2, 2)], confidence=0.6))
    return out


def _group_rows(items, key_y0, key_y1, tol: float):
    """Group items into rows by vertical centre (geometry only; PDF block order is unreliable)."""
    rows: list[list] = []
    for it in sorted(items, key=lambda t: (key_y0(t) + key_y1(t)) / 2):
        cy = (key_y0(it) + key_y1(it)) / 2
        if rows and abs(rows[-1][0] - cy) <= tol:
            rows[-1][1].append(it)
        else:
            rows.append([cy, [it]])
    return [r[1] for r in rows]


def date_gaps(pno: int, words, cells: list[pymupdf.Rect]) -> list[Field]:
    free = [w for w in words if not any(c.contains((pymupdf.Rect(w[:4]).tl + pymupdf.Rect(w[:4]).br) / 2) for c in cells)]
    out = []
    for ws in _group_rows(free, lambda w: w[1], lambda w: w[3], 3.0):
        ws.sort(key=lambda w: w[0])
        wide = [(a, b) for a, b in zip(ws, ws[1:]) if b[0] - a[2] >= 40]
        # "업체명 ___ 대표자 ___ (법인인감)": every signer on a sealed line gets its blank.
        sealed = len(wide) <= 3 and any(b[4].startswith(SEAL_TOKENS) for _, b in wide)
        for a, b in zip(ws, ws[1:]):
            y0, y1 = min(a[1], b[1]), max(a[3], b[3])
            if b[0] - a[2] >= 15 and is_unit_token(b[4]):
                out.append(Field("", pno + 1, "gap", [round(a[2] + 2, 2), round(y0, 2), round(b[0] - 2, 2), round(y1, 2)], label=b[4][:1], confidence=0.7))
            elif b[0] - a[2] >= 40 and (b[4].startswith(SIGN_TOKENS) or sealed and not is_unit_token(a[4])):  # 신청인 ______ (서명 또는 인)
                out.append(Field("", pno + 1, "gap", [round(a[2] + 3, 2), round(y0, 2), round(b[0] - 3, 2), round(y1, 2)], label=a[4].rstrip(":"), confidence=0.7))
    return out


def _ink_words(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Merge glyph components (hangul jamo are separate blobs) into word boxes, in pixels."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (int(2.2 * S), int(1.2 * S)))
    merged = cv2.dilate(ink.astype(np.uint8), k)
    n, _, st, _ = cv2.connectedComponentsWithStats(merged)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if 4 * S <= h <= 40 * S:
            dx, dy = int(1.1 * S), int(0.6 * S)
            out.append((x + dx, y + dy, max(1, w - 2 * dx), max(1, h - 2 * dy)))
    return out


def _rows_by_overlap(boxes: list[pymupdf.Rect]) -> list[list[pymupdf.Rect]]:
    """Text rows by vertical overlap, so jamo fragments of one line stay together."""
    rows: list[list] = []
    for b in sorted(boxes, key=lambda r: r.y0):
        for row in rows:
            y0, y1 = row[0]
            ov = min(y1, b.y1) - max(y0, b.y0)
            if ov >= 0.4 * min(b.height, y1 - y0):
                row[0] = (min(y0, b.y0), max(y1, b.y1))
                row[1].append(b)
                break
        else:
            rows.append([(b.y0, b.y1), [b]])
    return [r[1] for r in rows]


def _merge_close(row: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    row = sorted(row, key=lambda r: r.x0)
    h = max(r.height for r in row)
    out = [pymupdf.Rect(row[0])]
    for b in row[1:]:
        if b.x0 - out[-1].x1 < 0.6 * h:
            out[-1] |= b
        else:
            out.append(pymupdf.Rect(b))
    return out


def _glyph_profile(mask: np.ndarray) -> np.ndarray:
    """Low-resolution ink density, insensitive to the scanned font size."""
    y, x = np.nonzero(mask)
    if not len(x):
        return np.zeros((20, 20), np.float32)
    tight = mask[y.min():y.max() + 1, x.min():x.max() + 1].astype(np.float32)
    return cv2.GaussianBlur(cv2.resize(tight, (20, 20), interpolation=cv2.INTER_AREA), (5, 5), 1.1)


@lru_cache(maxsize=4)
def _print_profiles(tokens: tuple[str, ...]) -> list[list[np.ndarray]]:
    """Reference ink shapes in the bundled Korean print faces."""
    fonts = [ImageFont.truetype(BytesIO(pymupdf.Font("korea").buffer), 48)]
    directory = Path(__file__).parent / "assets" / "fonts"
    for name in ("NanumMyeongjo-Regular.ttf", "NanumGothic-Regular.ttf"):
        if (directory / name).is_file():
            fonts.append(ImageFont.truetype(directory / name, 48))
    profiles = []
    for font in fonts:
        face = []
        for token in tokens:
            mask = font.getmask(token, mode="L")
            face.append(_glyph_profile(np.asarray(mask).reshape(mask.size[::-1]) > 96))
        profiles.append(face)
    return profiles


def _resembles_unit(ink: np.ndarray, box: pymupdf.Rect, unit_index: int) -> bool:
    x0, y0, x1, y1 = (round(v * S) for v in box)
    glyph = _glyph_profile(ink[max(0, y0):y1, max(0, x0):x1])
    for face in _print_profiles(tuple("년월일시분")):
        scores = [cv2.matchTemplate(glyph, ref, cv2.TM_CCOEFF_NORMED)[0, 0] for ref in face]
        if scores[unit_index] > 0.25 and scores[unit_index] >= max(scores) - 0.14:
            return True
    return False


def _matches_print(box: pymupdf.Rect, ink: np.ndarray, tokens: tuple[str, ...]) -> bool:
    x, y, right, bottom = (round(v * S) for v in box)
    patch = _glyph_profile(ink[max(0, y):bottom, max(0, x):right])
    return any(cv2.matchTemplate(patch, ref, cv2.TM_CCOEFF_NORMED)[0, 0] >= .70
               for face in _print_profiles(tokens) for ref in face)


def _intake_strip(band: pymupdf.Rect, boxes, ink: np.ndarray) -> bool:
    """A fax loses the gray fill of the office-only receipt number/date strip."""
    if band.y0 > ink.shape[0] / S * .3 or band.height > 28:
        return False
    rows = _rows_by_overlap([b for b in boxes if band.contains((b.tl + b.br) / 2)])
    if len(rows) != 1:
        return False
    labels = _merge_close(rows[0])
    if len(labels) < 2 or labels[1].x0 - labels[0].x1 < 35:
        return False
    return _matches_print(labels[0], ink, ("접수번호",)) and _matches_print(labels[1], ink, ("접수일", "접수일자"))


def _scan_text_gaps(pno: int, boxes: list[pymupdf.Rect], ink: np.ndarray,
                    cell: pymupdf.Rect | None = None) -> list[Field]:
    """Find evenly spaced date/time units and the signature line below a date."""
    out = []
    last_date = None
    for parts in _rows_by_overlap(boxes):
        row = _merge_close(parts)
        height = float(np.median([b.height for b in row]))
        small = [0.38 * height <= b.width <= 1.5 * height for b in row]
        runs = {}
        for i in range(1, len(row) - 1):
            year, month, day = row[i - 1:i + 2]
            pitch = day.x0 - month.x0
            if not (small[i] and small[i + 1] and 1.8 * height < pitch <= 8 * height
                    and 0.55 * pitch <= month.x0 - year.x1 + month.width <= 1.7 * pitch):
                continue
            if not (_resembles_unit(ink, month, 1) and _resembles_unit(ink, day, 2)):
                continue
            runs.update({i: "월", i + 1: "일"})
            if small[i - 1] and (cell or i > 1) and _resembles_unit(ink, year, 0):
                runs[i - 1] = "년"
            if cell and i + 2 < len(row) and abs(row[i + 2].x0 - day.x0 - pitch) < 0.24 * pitch:
                runs[i + 2] = "시"
                if i + 3 < len(row) and abs(row[i + 3].x0 - row[i + 2].x0 - pitch) < 0.24 * pitch:
                    runs[i + 3] = "분"
        if runs:
            for i in sorted(runs):
                b = row[i]
                if i == 0 and cell is None:
                    continue
                left = row[i - 1].x1 if i else cell.x0
                # Include short marks such as the tilde separating two date triplets.
                y0, y1 = int(b.y0 * S), int(b.y1 * S)
                x0, x1 = int(left * S) + 2, int(b.x0 * S) - 2
                if x1 <= x0:
                    continue
                cols = np.flatnonzero(ink[y0:y1, x0:x1].any(0))
                if cols.size:
                    left = (x0 + cols[-1]) / S
                if b.x0 - left >= max(13, 1.25 * height):
                    out.append(Field("", pno + 1, "gap", [round(left + 2, 2), b.y0 - 1, b.x0 - 2, b.y1 + 1], label=runs[i], confidence=0.65))
            last_date = row[-1]
        elif last_date is not None and 2 < row[0].y0 - last_date.y1 <= 42:
            gaps = [(a, b) for a, b in zip(row, row[1:]) if b.x0 - a.x1 >= 40]
            # One signer ("신청인 ___ (인)") or several on one line ("업체명 ___ 대표자 ___ (인)").
            if 1 <= len(gaps) <= 3 and len(row) <= 2 + 4 * len(gaps):
                for a, b in gaps:
                    # Widely tracked labels such as "성 명" often form two ink boxes.
                    before = row[:row.index(a)]
                    tracked = before and 0 <= a.x0 - before[-1].x1 <= 1.6 * height
                    if a.width > 1.5 * height or tracked:
                        out.append(Field("", pno + 1, "gap", [a.x1 + 3, min(a.y0, b.y0) - 1, b.x0 - 3,
                                                              max(a.y1, b.y1) + 1], confidence=0.55))
            elif len(row) == 1 and row[0].width >= 2 * height and row[0].x0 > 0.35 * ink.shape[1] / S:
                # A light grey signature hint may vanish in a fax. The label below
                # the date still anchors the entry; reserve space for the lost hint.
                a = row[0]
                end = last_date.x1 - 5 * height
                if end - a.x1 >= 50:
                    out.append(Field("", pno + 1, "gap", [a.x1 + 3, a.y0 - 1, end, a.y1 + 1], confidence=0.5))
            last_date = None
    return out


def date_gaps_ink(pno: int, text_ink: np.ndarray, cells: list[pymupdf.Rect]) -> list[Field]:
    """'2026년 ___ 월 ___ 일' without a text layer: a short gap before a one-character word."""
    boxes = []
    for x, y, w, h in _ink_words(text_ink):
        r = pymupdf.Rect(_rect_pt(x, y, w, h))
        if not any(c.contains((r.tl + r.br) / 2) for c in cells):
            boxes.append(r)
    if not boxes:
        return []
    out = []
    rows = _rows_by_overlap(boxes)
    words_rows = [_merge_close(r) for r in rows]
    body_h = float(np.median([b.height for r in words_rows for b in r]))
    for row in words_rows:
        cand = []
        for a, b in zip(row, row[1:]):
            hgt = max(a.height, b.height)
            gap = b.x0 - a.x1
            if hgt <= 1.3 * body_h and 2.2 * hgt <= gap <= 8 * hgt and b.width <= 1.4 * hgt:
                cand.append(Field("", pno + 1, "gap", [round(a.x1 + 2, 2), round(min(a.y0, b.y0), 2), round(b.x0 - 2, 2), round(max(a.y1, b.y1), 2)], confidence=0.5))
        if len(cand) >= 2:  # "년 ___ 월 ___ 일" pattern
            out.extend(cand)
    return out


def unit_after(f: Field, words) -> str:
    """The unit word right after a gap (년/월/일/원/시/분), from the text layer."""
    r = pymupdf.Rect(f.rect)
    for w in sorted(words, key=lambda w: w[0]):
        cy = (w[1] + w[3]) / 2
        if r.y0 - 3 <= cy <= r.y1 + 3 and 0 <= w[0] - r.x1 <= 8 and is_unit_token(w[4]):
            return w[4][:2] if w[4].startswith(("분부", "분까", "시간")) else w[4][:1]
    return ""


def row_context(f: Field, words) -> str:
    """Label words at the start of the field's row (left of the field, skipping unit tokens)."""
    r = pymupdf.Rect(f.rect)
    row = sorted((w for w in words if r.y0 - 3 <= (w[1] + w[3]) / 2 <= r.y1 + 3 and w[2] <= r.x0 + 2), key=lambda w: w[0])
    row = [w for w in row if not is_unit_token(w[4]) and not w[4].replace(",", "").replace(".", "").isdigit()]
    chunks: list[list] = []
    for w in reversed(row):  # split into chunks at gaps > 25 pt, nearest first
        if chunks and chunks[-1][0][0] - w[2] <= 25:
            chunks[-1].insert(0, w)
        else:
            chunks.append([w])
    for ch in chunks:  # skip 1-char prefixes such as "금" in "금 ___ 원"
        text = "".join(w[4] for w in ch).rstrip(":")
        if len(text) >= 2:
            return text
    return ""


def guess_label(f: Field, words) -> str:
    r = pymupdf.Rect(f.rect)
    best, bd = "", 1e9
    for w in words:
        wr = pymupdf.Rect(w[:4])
        cy = (wr.y0 + wr.y1) / 2
        if f.kind == "checkbox":
            # word right of the box; bracket boxes share their ']' with the word ("]동의")
            if r.y0 - 4 <= cy <= r.y1 + 4 and wr.x1 > r.x1 + 2 and wr.x0 >= r.x0 - 1 and wr.x0 - r.x1 < 40:
                d = max(0.0, wr.x0 - r.x1)
                if d < bd:
                    best, bd = w[4].strip("[]［］ "), d
            continue
        if r.y0 - 2 <= cy <= r.y1 + 2 and wr.x1 <= r.x0 + 2:
            d = r.x0 - wr.x1
            if d < bd:
                best, bd = w[4], d
    if f.kind in ("cell", "gap", "underline") and best:
        # join the label words left of the field ("성 명" -> "성명"), up to the previous gap
        left = sorted((w for w in words if r.y0 - 2 <= (w[1] + w[3]) / 2 <= r.y1 + 2 and w[2] <= r.x0 + 2
                       and r.x0 - w[2] < 90), key=lambda w: w[0])
        if left:
            chunk = [left[-1]]
            for w in reversed(left[:-1]):
                if chunk[0][0] - w[2] > 25:
                    break
                chunk.insert(0, w)
            best = "".join(w[4] for w in chunk)
    return best.rstrip(":")


# ------------------------------------------------------------------ style
def infer_style(f: Field, spans: list[dict], hidden_boxes: list[pymupdf.Rect], gray, ink, lines) -> dict:
    """Font/size/colour/baseline to use for text typed into field `f`."""
    r = pymupdf.Rect(f.rect)
    row = [s for s in spans if r.y0 - 3 <= (s["bbox"][1] + s["bbox"][3]) / 2 <= r.y1 + 3]
    left = [s for s in row if s["bbox"][2] <= r.x0 + 2]  # the field's own label(s) sit to its left
    pool = left or row or spans
    if pool:
        def dist(s):
            sb = pymupdf.Rect(s["bbox"])
            return abs((sb.y0 + sb.y1) / 2 - (r.y0 + r.y1) / 2) * 3 + max(0.0, r.x0 - sb.x1, sb.x0 - r.x1)
        sp = min(pool, key=dist)  # geometry (baseline) from the nearest label span
        main = max((s for s in pool if abs(s["origin"][1] - sp["origin"][1]) < 2), key=lambda s: len(re.sub(r"[^\w가-힣]", "", s["text"])), default=sp)
        font = fix_mojibake(main["font"].split("+")[-1])  # font/size from the dominant span, not "(*)"
        style = {"font_name": font, "size_pt": round(main["size"], 2), "color": main.get("color", 0),
                 "source": "text", "font_class": font_class(font)}
        sb = pymupdf.Rect(sp["bbox"])
        if row and sb.y0 >= r.y0 - 3 and sb.y1 <= r.y1 + 3:
            style["baseline_y"] = round(sp["origin"][1], 2)
        if any(hb.intersects(sb) for hb in hidden_boxes):  # OCR layer: trust its geometry less, measure ink instead
            style.update(_ink_style(r, gray, ink, lines, free=f.kind == "free"))
            style.update({"source": "ocr+ink", "font_name": "", "font_class": "serif"})  # OCR font says nothing about print
        return style
    st = _ink_style(r, gray, ink, lines, free=f.kind == "free")
    st.update({"font_name": "", "font_class": "serif", "source": "ink"})
    return st


def _ink_style(r: pymupdf.Rect, gray, ink, lines, *, free: bool = False) -> dict:
    """Measure printed text in the same row: glyph height, baseline, ink grey."""
    # measure on a taller band so glyphs of this row are never cut, but keep only glyphs
    # whose centre lies inside the field's row
    m = max(4.0, 0.6 * r.height)
    band = (max(0, int((r.y0 - m) * S)), int((r.y1 + m) * S))
    band_slice = slice(*band)
    sub = ink[band_slice] & (1 - lines[band_slice])
    lo, hi = (r.y0 - 1) * S - band[0], (r.y1 + 1) * S - band[0]
    out: dict = {}
    # 1) vertical ink profile of the row, outside the field itself: robust to hangul jamo
    #    being separate blobs (주 = ㅈ over ㅜ)
    prof_src = sub.copy()
    prof_src[:, max(0, int(r.x0 * S)):int(r.x1 * S)] = 0
    prof = prof_src.sum(axis=1)
    runs, start = [], None
    for i, v in enumerate(np.append(prof, 0)):
        if v > 0 and start is None:
            start = i
        elif v == 0 and start is not None:
            runs.append((start, i, float(prof[start:i].sum())))
            start = None
    runs = [ru for ru in runs if lo <= (ru[0] + ru[1]) / 2 <= hi and 4 * S <= ru[1] - ru[0] <= 30 * S]
    if runs:
        y0, y1, _ = max(runs, key=lambda ru: ru[2])
        hh = (y1 - y0) / S
        out["size_pt"] = round(hh / 1.0, 2)  # line extent of hangul ≈ 0.92 em, +~8% scan bleed
        out["baseline_y"] = round((band[0] + y1) / S - 0.12 * hh, 2)
    boxes = [(x, y, w, h) for x, y, w, h in _ink_words(sub) if h <= 30 * S and lo <= y + h / 2 <= hi]
    if boxes and "size_pt" not in out:
        top = max(h for *_, h in boxes)
        keep = [b for b in boxes if b[3] >= 0.6 * top]  # drop rule-crossing fragments and dots
        hh = float(np.median([b[3] for b in keep])) / S
        out["size_pt"] = round(hh / 0.88, 2)  # hangul glyph box ≈ 0.88 em
        out["baseline_y"] = round((band[0] + float(np.median([b[1] + b[3] for b in keep]))) / S - 0.12 * hh, 2)
    # A page-wide projection can join a two-line heading in a different cell.
    # Limit the estimate by the ink extent of the nearest printed label or word.
    anchor = r.x0 * S
    candidates = [b for b in boxes if b[2] >= 2 * S and
                  (free or b[0] + b[2] <= anchor + S or b[0] >= r.x1 * S)]
    if candidates:
        center = (lo + hi) / 2
        def distance(box):
            x, y, w, h = box
            gap = max(0, anchor - x - w, x - (anchor if free else r.x1 * S))
            return gap + 3 * abs(y + h / 2 - center)
        near = min(candidates, key=distance)
        if distance(near) < 95 * S:
            x, y, w, h = near
            group = [b for b in candidates if max(x - b[0] - b[2], b[0] - x - w) < 10 * S
                     and abs(b[1] + b[3] / 2 - y - h / 2) < .4 * max(h, b[3])]
            # A rule can swallow a glyph's lower stroke (스 keeps only ㅅ). Widely
            # tracked labels ("팩    스") keep a whole syllable close by.
            peers = [b[3] for b in candidates if max(x - b[0] - b[2], b[0] - x - w) < 40 * S]
            tallest = max(peers)
            # Stacked jamo (스 = ㅅ over ㅡ) are separate blobs of one syllable,
            # but never taller than a whole syllable: lines above or below stay out.
            grown = True
            while grown:
                grown = False
                for b in candidates:
                    if b in group:
                        continue
                    top = min(b[1], *(g[1] for g in group))
                    bottom = max(b[1] + b[3], *(g[1] + g[3] for g in group))
                    if bottom - top > 1.1 * tallest:
                        continue
                    for g in group:
                        overlap = min(b[0] + b[2], g[0] + g[2]) - max(b[0], g[0])
                        gap = max(b[1] - g[1] - g[3], g[1] - b[1] - b[3])
                        if overlap >= .5 * min(b[2], g[2]) and gap <= .35 * max(b[3], g[3]):
                            group.append(b)
                            grown = True
                            break
            height = (max(b[1] + b[3] for b in group) - min(b[1] for b in group)) / S
            if height < .6 * tallest / S:
                height = tallest / S
            local_em = height / (.82 if free else .88)
            if out.get("size_pt", 0) > 1.25 * local_em:
                out["size_pt"] = round(local_em, 2)
                out["baseline_y"] = round((band[0] + y + h) / S - .1 * height, 2)
    dark = gray[band[0]:band[1], :][sub.astype(bool)]
    if dark.size:
        out["ink_gray"] = int(np.median(np.sort(dark)[: max(1, dark.size // 3)]))
    return out


SERIF_HINTS = ("명조", "바탕", "batang", "myeongjo", "myungjo", "serif", "신명", "times", "궁서", "hcr batang", "haansoft batang")
SANS_HINTS = ("돋움", "굴림", "고딕", "dotum", "gulim", "gothic", "malgun", "sans", "헤드라인", "hy", "arial", "helvetica")


def font_class(name: str) -> str:
    n = name.lower()
    if any(h in n for h in SERIF_HINTS):
        return "serif"
    if any(h in n for h in SANS_HINTS):
        return "sans"
    return "serif"


# ------------------------------------------------------------------ preview
def preview(doc: pymupdf.Document, pno: int, fields: list[Field], path: str, scale: float = 1.5) -> None:
    colors = {"cell": (0, 160, 0), "gap": (0, 120, 255), "underline": (200, 0, 200), "checkbox": (255, 120, 0)}
    page = doc[pno]
    g = render_gray(page, scale)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for f in fields:
        x0, y0, x1, y1 = [int(v * scale) for v in rect_to_displayed(page, f.rect)]
        c = colors.get(f.kind, (0, 0, 255))
        cv2.rectangle(img, (x0, y0), (x1, y1), c[::-1], 2)
        cv2.putText(img, f.id.split("-")[1], (x0 + 2, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c[::-1], 1)
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if not ok:
        raise OSError(f"could not encode field preview for {path}")
    with open(path, "wb") as fh:
        fh.write(buf)


# ------------------------------------------------------------------ free placement
def infer_style_at(doc: pymupdf.Document, pno: int, pt: pymupdf.Point, fid: str) -> Field:
    """A free field at an unrotated page point, styled like its displayed row."""
    page = doc[pno]
    pt = pt * page.rotation_matrix
    gray = render_gray(page)
    ink = _ink(gray)
    faint = (gray < float(np.median(gray)) - 25).astype(np.uint8)
    hmask, vmask = line_masks(faint)
    lines = cv2.dilate(hmask | vmask, np.ones((3, 3), np.uint8))
    spans, hidden = _style_spans(_displayed_textpage(page), text_spans(page), page.rotation_matrix)
    f = Field(fid, pno + 1, "free", [round(pt.x, 2), round(pt.y - 7, 2), round(pt.x + 220, 2), round(pt.y + 7, 2)])
    f.style = infer_style(f, spans, hidden, gray, ink, lines)
    size = float(f.style.get("size_pt") or 10.0)
    f.style["baseline_y"] = round(pt.y + 0.35 * size, 2)  # the click marks the middle of the text
    box = pymupdf.Rect(pt.x, pt.y - 0.8 * size, pt.x + 260, pt.y + 0.5 * size) & page.rect
    f.rect = [round(v, 2) for v in box]
    _field_to_page(f, page, page.derotation_matrix)
    return f


# ------------------------------------------------------------------ purpose classification
_NORM_KR_RE = re.compile(r"[\s·ㆍ․•‧・:：※*()（）\[\]［］\-–—,/\"'‘’“”<>《》「」『』]+")

_OFFICE_FIELD_KWS = (
    "접수번호", "접수일자", "접수일시", "접수일", "접수부서", "접수자", "접수기관", "접수처",
    "접수확인", "민원접수",
    "처리기간", "처리일자", "처리일", "처리번호", "처리부서", "처리담당", "처리결과", "처리의견", "처리기관",
    "담당공무원", "확인공무원", "접수담당", "담당자확인", "담당자의견", "처리담당자", "기관담당자", "민원담당자",
    "기관기재", "기관작성", "행정기관기재", "심사위원", "평가점수", "심사결과", "결정내용", "처분내용",
    "직인", "관인",
)
_OFFICE_APPROVAL_SHORT_KWS = ("결재", "기안", "검토자", "확인자", "승인자", "전결", "주무관", "팀장", "과장", "국장")
_OFFICE_INTAKE_SHORT_KWS = ("접수", "처리기간", "수수료", "결재", "기관기재")
_OFFICE_APPLICANT_REF_KWS = ("신고접수번호", "기존접수번호", "당초접수번호", "이전접수번호")
_OFFICE_SECTION_KWS = (
    "기관기재란", "기관기재", "처리기관기재", "행정기관기재", "접수기관기재", "기관작성란",
    "담당자확인란", "담당공무원기재", "결재란", "심사평가", "검토의견란", "처리결과기재",
)
_APPLICANT_SECTION_KWS = (
    "신청인", "청구인", "신고인", "대리인", "위임인", "수임인", "대상자", "보호자", "가구원",
    "신청내용", "청구내용", "참가기업", "업체현황", "단체현황", "인적사항", "기본정보",
    "소득", "재산", "금융", "동의서", "서약서", "확약서", "경력", "학력",
)
_APPLICANT_LABEL_KWS = (
    "성명", "이름", "생년월일", "주민등록번호", "주민번호", "외국인등록번호", "성별",
    "주소", "소재지", "우편번호", "연락처", "전화", "휴대폰", "휴대전화", "핸드폰",
    "이메일", "email", "팩스", "fax", "홈페이지",
    "사업자", "업체명", "기업명", "단체명", "법인명", "대표자", "관계", "세대주",
    "신청인", "청구인", "신고인", "대리인", "위임인", "수임인", "보호자", "실무담당자",
    "계좌", "은행", "예금주", "금액", "단가", "수량", "소계", "총계", "임차료", "장치비", "홍보비",
    "사업명", "목적", "사유", "내용", "기간", "장소", "행사명", "전시품", "전시품목",
    "학교", "학과", "학년", "경력", "자격", "지원분야", "부서", "직위", "업력", "종업원", "회원수",
    "등록기관", "등록번호", "등록일", "주최", "주관", "주관기관", "참가목적",
    "소득", "재산", "부채", "보증금", "월세", "전세", "차량", "토지", "건축물", "금융", "연금", "보험",
    "세목", "비고", "기타", "비율", "해당자", "기대효과", "제품특성", "경쟁력",
)
_INFO_TABLE_HEADERS = (
    "수집이용항목", "수집항목", "수집이용목적", "수집목적", "보유기간", "보유및이용기간", "보유이용기간",
    "제공받는자", "제공받는기관", "제공하는개인정보", "제공항목", "제공목적", "수집이용정보",
    "처리근거", "법적근거", "제공근거", "개인정보항목", "보유및파기",
)
_INTERACTIVE_COL_HEADERS = ("확인", "동의", "부동의", "미동의", "여부", "선택", "체크")
_INSTRUCTION_ROW_KWS = (
    "첨부서류", "제출서류", "구비서류", "담당공무원확인사항", "공무원확인사항",
    "행정정보공동이용", "유의사항", "작성방법", "작성요령", "참고사항", "안내사항", "처리절차",
)
_NOTICE_TITLE_KWS = ("통지서", "결정통지", "처분서")
_APPLICANT_TITLE_KWS = ("신청서", "청구서", "신고서", "동의서", "위임장", "계획서", "지원서", "확약서", "소개서", "서약서", "변경서")
_OFFICE_ISSUER_KWS = ("귀하의", "통보하여드", "통지합니다", "결정하였음을", "결정되었음을", "직인", "처분취소", "기각", "각하")
_APPROVAL_ROLE_KWS = ("결재", "기안", "검토", "승인", "전결", "담당", "팀장", "과장", "국장", "협조")
_UNIT_ONLY_KWS = ("원", "천원", "만원", "억원", "백만원", "만불", "명", "건", "개", "회", "일", "개월", "년", "월", "시", "분", "㎡", "%")
_SPLIT_WORD_PAIRS = frozenset({
    ("구", "분"), ("처", "분"), ("신", "분"), ("지", "분"), ("성", "분"), ("부", "분"), ("배", "분"),
    ("시", "설"), ("시", "기"), ("시", "행"), ("시", "험"), ("시", "청"), ("시", "군"), ("시", "도"),
    ("일", "자"), ("일", "반"), ("일", "정"), ("일", "련"), ("일", "시"),
    ("월", "별"), ("년", "도"), ("원", "인"),
    ("성", "원"), ("회", "원"), ("직", "원"), ("인", "원"), ("재", "원"), ("지", "원"), ("민", "원"),
    ("신", "원"), ("임", "원"), ("가", "원"), ("의", "원"),
})
_CHECKBOX_CONSENT_KWS = (
    "동의함", "동의하지", "동의합니다", "동의여부", "미동의", "부동의",
    "확인함", "확인합니다", "해당함", "해당없음", "희망함", "원합니다", "예", "아니오",
)
_DISCLOSURE_HEADING_KWS = (
    "개인정보활용목적", "활용할개인정보", "동의요청범위", "보유및파기", "개인정보보유",
    "수집이용목적", "수집이용항목", "보유및이용기간", "제3자제공",
)
_PROSE_BULLET_KWS = (
    "귀하", "결정사항", "통보", "행정심판", "행정소송", "청구할수", "유의", "참고",
    "안내", "바랍니다", "드립니다", "있습니다", "보유및파기", "활용목적", "동의요청범위",
)
_SUB_BULLET_PREFIXES = ("-", "·", "ㆍ", "○", "◦", "•", "※", "▪", "▸", "▶", "1.", "2.", "①", "②")
_CIRCLED_NUMS = "①②③④⑤⑥⑦⑧⑨⑩"
_LIC_FIELD_LABEL_EXACT = frozenset({
    "성명", "성명법인명", "이름", "생년월일", "주민등록번호", "주민번호", "외국인등록번호", "성별",
    "주소", "소재지", "주소소재지", "우편번호", "연락처", "전화번호", "전화", "휴대전화번호",
    "휴대폰", "휴대폰번호", "핸드폰", "이메일", "전자우편주소", "email", "팩스", "팩스번호", "fax",
    "홈페이지", "은행명", "계좌번호", "예금주명", "예금주", "소속", "소속기관",
    "사업자등록번호", "법인등록번호", "대표자", "대표자성명", "업체명", "기업명", "단체명", "법인명",
    "학교명", "학교", "현재다니는학교", "학과", "학년", "반", "관계", "학생과의관계", "신청인과의관계",
    "부서", "직위", "직책", "부서직위", "부서명", "금액", "신청금액",
    "통보서수령일", "해당자", "접수번호", "접수부서", "접수일자", "접수일", "청구인성명", "신청인성명",
    "name", "address", "phone", "email", "birthday", "dateofbirth",
})
_LIC_FIELD_LABEL_SUFFIXES = (
    "성명", "등록번호", "전화번호", "계좌번호", "팩스번호", "주민번호", "우편번호",
    "주소", "은행명", "예금주명", "학교명", "소속기관", "생년월일", "연락처", "과의관계", "수령일",
)
_ROW_INDEX_RE = re.compile(r"^[0-9①-⑩]{1,2}\.?$")
_VALUE_DATE_RE = re.compile(r"\d{2,4}[.\-/년]\s*\d{1,2}[.\-/월]\s*\d{1,2}일?")
_VALUE_PHONE_RE = re.compile(r"\d{2,4}-\d{3,4}-\d{4}")
_VALUE_EMAIL_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
_VALUE_NUM_UNIT_RE = re.compile(
    r"(?:[₩$€£¥]\s*\d[\d,.]*|\d[\d,.]*\s*(?:원|천원|만원|억원|백만원|달러|%|명|개|건|회|일|개월|시간|분|㎡|kg|km|cm|mm))"
)
_VALUE_NUMBER_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+\.\d+|\d{3,})$")
_INCOMPLETE_DATE_RE = re.compile(r"(?:^|[^\d])\s*[월일](?:$|[^\w가-힣])|(?:년\s+월|월\s+일)")
_PLACEHOLDER_RE = re.compile(r"(?:[Oo○〇]{2,}|_{2,}|\(\s*\)|\[\s*\]|［\s*］|□|☐)")


def _is_writing_prompt_text(raw: str, norm: str) -> bool:
    raw_lstrip = raw.lstrip()
    if re.match(r"^\([A-Za-z0-9가-힣]\)", raw_lstrip):
        return False
    return (
        raw_lstrip.startswith(("※", "o ", "o’", "o'", "○", "("))
        and any(k in norm for k in ("기재", "작성", "특성", "경쟁력", "효과", "금액", "해당자", "창립", "추진"))
    )


def _is_explicit_prompt_text(raw: str, norm: str) -> bool:
    """True when cell text is clearly an inline form prompt/placeholder, not a filled value or header."""
    stripped = raw.strip()
    if not stripped:
        return False
    if _is_writing_prompt_text(raw, norm):
        return True
    if (
        "(*)" in stripped
        or stripped.endswith((":", "："))
        or " :" in stripped
        or ": " in stripped
        or bool(re.search(r"[:：]\s*[)）]", stripped))
    ):
        return True
    if _PLACEHOLDER_RE.search(stripped):
        return True
    if len(stripped) == 1 and stripped in _CIRCLED_NUMS:
        return True
    return False


def _is_filled_value_text(raw: str, norm: str) -> bool:
    """True when cell text is unmistakably a concrete filled value (amount, date, phone, email, number)."""
    stripped = raw.strip()
    if not stripped or not norm or "※" in stripped:
        return False
    if _is_explicit_prompt_text(raw, norm):
        return False
    if norm in _UNIT_ONLY_KWS or _ROW_INDEX_RE.fullmatch(stripped):
        return False
    if re.match(r"^\s*[*※]?\s*\d{1,2}[.)]\s+\S", stripped):
        return False
    if _INCOMPLETE_DATE_RE.search(stripped):
        return False
    if _VALUE_DATE_RE.search(stripped) or _VALUE_PHONE_RE.search(stripped) or _VALUE_EMAIL_RE.search(stripped):
        return True
    if len(norm) <= 24 and _VALUE_NUM_UNIT_RE.search(stripped):
        return True
    if _VALUE_NUMBER_RE.fullmatch(stripped):
        return True
    return False


def _is_lic_form_label(raw: str, norm: str) -> bool:
    """True when text matches a compact form-field label typically used in label-in-cell grids."""
    if not norm or _is_filled_value_text(raw, norm):
        return False
    if norm in _LIC_FIELD_LABEL_EXACT:
        return True
    if len(norm) <= 18 and norm.endswith(_LIC_FIELD_LABEL_SUFFIXES):
        return True
    return False


def _norm_kr(text: str) -> str:
    return _NORM_KR_RE.sub("", text or "").lower()


def _has_any_kw(norm_text: str, kws: tuple[str, ...]) -> bool:
    return bool(norm_text) and any(k in norm_text for k in kws)


@dataclass
class _RegionTable:
    bbox: pymupdf.Rect
    region_indices: list[int]
    is_info_table: bool
    is_office_table: bool
    header_y1: float


@dataclass
class _PurposeContext:
    page_w: float
    page_h: float
    gray: np.ndarray
    ink: np.ndarray
    text_ink: np.ndarray
    shade_limit: float
    scan_layout: bool
    words: list[tuple]
    spans: list[dict]
    regions: list[pymupdf.Rect]
    cells: list[pymupdf.Rect]
    ink_boxes: list[pymupdf.Rect]
    sign_markers: list[tuple[pymupdf.Rect, pymupdf.Rect]]
    median_font_size: float
    text_rows: list[tuple[float, float, list[tuple], str]]
    office_notice_page: bool
    receipt_stub_y: float | None
    has_shading_note: bool
    region_tables: list[_RegionTable]
    region_to_table: dict[int, int]
    section_bands: list[tuple[float, str, str]]
    vector_shaded: list[tuple[pymupdf.Rect, bool]]  # (rect, is_neutral_gray)
    region_words: list[list[tuple]]
    region_norm_text: list[str]
    region_empty: list[bool]


def _vector_shaded_rects(page: pymupdf.Page, to_analysis: pymupdf.Matrix) -> list[tuple[pymupdf.Rect, bool]]:
    """Extract filled non-white vector rectangles (e.g. gray office cells, colored headers)."""
    out: list[tuple[pymupdf.Rect, bool]] = []
    try:
        drawings = page.get_drawings()
    except Exception:  # noqa: BLE001
        return out
    for d in drawings:
        fill = d.get("fill")
        rect = d.get("rect")
        if not fill or rect is None:
            continue
        if isinstance(fill, (int, float)):
            rgb = (float(fill), float(fill), float(fill))
        elif len(fill) == 1:
            rgb = (float(fill[0]), float(fill[0]), float(fill[0]))
        elif len(fill) >= 3:
            rgb = (float(fill[0]), float(fill[1]), float(fill[2]))
        else:
            continue
        # Ignore white paper fills and near-black thick rule bars.
        if min(rgb) >= 0.96 or max(rgb) < 0.30:
            continue
        r = pymupdf.Rect(rect) * to_analysis
        if r.width < 8 or r.height < 6:
            continue
        is_neutral = (max(rgb) - min(rgb)) <= 0.08
        out.append((r, is_neutral))
    return out


def _box_shading(r: pymupdf.Rect, ctx: _PurposeContext) -> tuple[bool, bool]:
    """Return (is_shaded, is_neutral_gray) combining vector fills and raster paper brightness."""
    ra = max(1e-6, abs(r))
    for vr, is_neutral in ctx.vector_shaded:
        inter = r & vr
        if not inter.is_empty and abs(inter) >= 0.65 * ra:
            return True, is_neutral
    inner = r + (2, 2, -2, -2)
    if inner.width >= 4 and inner.height >= 4:
        x0, y0 = max(0, int(inner.x0 * S)), max(0, int(inner.y0 * S))
        x1, y1 = min(ctx.gray.shape[1], int(inner.x1 * S)), min(ctx.gray.shape[0], int(inner.y1 * S))
        if x1 > x0 and y1 > y0:
            sub_ink = ctx.text_ink[y0:y1, x0:x1]
            paper = ctx.gray[y0:y1, x0:x1][sub_ink == 0]
            if paper.size >= 16 and float(np.median(paper)) < ctx.shade_limit:
                return True, True
    return False, False


def _box_ink_mean(r: pymupdf.Rect, text_ink: np.ndarray) -> float:
    inner = r + (2, 2, -2, -2)
    if inner.width < 2 or inner.height < 2:
        return 0.0
    x0, y0 = max(0, int(inner.x0 * S)), max(0, int(inner.y0 * S))
    x1, y1 = min(text_ink.shape[1], int(inner.x1 * S)), min(text_ink.shape[0], int(inner.y1 * S))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(text_ink[y0:y1, x0:x1].mean())


def _build_region_tables(
    regions: list[pymupdf.Rect],
    region_norm_text: list[str],
    region_empty: list[bool],
) -> tuple[list[_RegionTable], dict[int, int]]:
    """Group bordering regions into connected tables and detect info/office tables."""
    n = len(regions)
    adj: list[list[int]] = [[] for _ in range(n)]
    expanded = [r + (-3, -3, 3, 3) for r in regions]
    for i in range(n):
        ei = expanded[i]
        for j in range(i + 1, n):
            if ei.intersects(regions[j]):
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    tables: list[_RegionTable] = []
    reg_to_tbl: dict[int, int] = {}
    for i in range(n):
        if seen[i]:
            continue
        stack = [i]
        seen[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        bbox = _union([regions[k] for k in comp])
        top_y = bbox.y0
        header_idxs = [k for k in comp if regions[k].y0 <= top_y + 6]
        header_y1 = max((regions[k].y1 for k in header_idxs), default=top_y)
        # Also include a second header row if row 1 is a single spanning title bar.
        if len(header_idxs) == 1 and len(comp) >= 3:
            row2 = [k for k in comp if abs(regions[k].y0 - header_y1) <= 6]
            if len(row2) >= 2:
                header_idxs = header_idxs + row2
                header_y1 = max(regions[k].y1 for k in header_idxs)

        header_texts = [region_norm_text[k] for k in header_idxs if region_norm_text[k]]
        has_interactive_col = any(
            t in _INTERACTIVE_COL_HEADERS or any(t.startswith(h) and len(t) <= 6 for h in _INTERACTIVE_COL_HEADERS)
            for t in header_texts
        )
        info_hits = sum(1 for t in header_texts if _has_any_kw(t, _INFO_TABLE_HEADERS))
        strong_info = any(
            k in t for t in header_texts for k in ("수집이용목적", "보유기간", "보유및이용기간", "제공받는자", "수집이용정보")
        )
        is_info_table = (not has_interactive_col) and (info_hits >= 2 or (strong_info and len(header_idxs) >= 2))

        # Small approval stamp table (결재 / 기안 / 검토 / 승인 / 담당 / 팀장 / 과장)
        all_texts = [region_norm_text[k] for k in comp if region_norm_text[k]]
        matched_roles = {
            k for k in _APPROVAL_ROLE_KWS
            if any(t == k or (k != "담당" and len(t) <= 4 and k in t) for t in all_texts)
        }
        has_contact_labels = any(
            t in ("성명", "연락처", "전화", "전화번호", "팩스", "핸드폰", "휴대폰", "이메일", "주소", "부서직위")
            for t in all_texts
        )
        office_only_header = bool(header_texts) and all(
            _has_any_kw(t, _OFFICE_FIELD_KWS) or _has_any_kw(t, ("접수", "처리기간", "수수료", "결재"))
            for t in header_texts
        )
        is_office_table = (len(matched_roles) >= 2 and bbox.height <= 90 and not has_contact_labels) or (
            office_only_header and len(comp) <= 8 and bbox.height <= 65
        )
        t_idx = len(tables)
        tables.append(_RegionTable(bbox, comp, is_info_table, is_office_table, header_y1))
        for k in comp:
            reg_to_tbl[k] = t_idx
    return tables, reg_to_tbl


def _build_purpose_context(
    page: pymupdf.Page,
    gray: np.ndarray,
    ink: np.ndarray,
    text_ink: np.ndarray,
    shade_limit: float,
    scan_layout: bool,
    words: list[tuple],
    spans: list[dict],
    regions: list[pymupdf.Rect],
    cells: list[pymupdf.Rect],
    ink_boxes: list[pymupdf.Rect],
    sign_markers: list[tuple[pymupdf.Rect, pymupdf.Rect]],
    to_analysis: pymupdf.Matrix,
) -> _PurposeContext:
    page_h, page_w = gray.shape[0] / S, gray.shape[1] / S
    span_sizes = [float(sp["size"]) for sp in spans if sp.get("size")]
    median_font_size = float(np.median(span_sizes)) if span_sizes else 10.0

    text_rows: list[tuple[float, float, list[tuple], str]] = []
    for row in _group_rows(words, lambda w: w[1], lambda w: w[3], 3.5):
        row.sort(key=lambda w: w[0])
        y0 = min(w[1] for w in row)
        y1 = max(w[3] for w in row)
        norm = _norm_kr("".join(w[4] for w in row))
        text_rows.append((y0, y1, row, norm))

    full_norm = "".join(r[3] for r in text_rows)
    top_norm = "".join(r[3] for r in text_rows if r[0] < 0.28 * page_h)
    has_shading_note = any(
        k in full_norm for k in (
            "색상이어두운", "어두운난은", "어두운칸은", "음영부분은", "신청인이작성하지않",
            "신청인이작성하지아니", "작성하지않습니다", "적지않습니다", "적지마십시오",
        )
    )

    # Office-issued notice detection (통지서 / 결정통지서 / 처분서 without applicant submission signature).
    has_notice_title = _has_any_kw(top_norm, _NOTICE_TITLE_KWS) and not _has_any_kw(top_norm, _APPLICANT_TITLE_KWS)
    has_issuer_body = sum(1 for k in _OFFICE_ISSUER_KWS if k in full_norm) >= 2
    has_applicant_sig = bool(sign_markers) and any(
        k in full_norm for k in ("신청인", "청구인", "신고인", "위임인", "보호자")
    ) and "귀하" in full_norm and "귀하의" not in full_norm
    office_notice_page = has_notice_title and has_issuer_body and not has_applicant_sig

    # Tear-off receipt stub detection (접수증 / 자르는 선 / 절취선).
    receipt_stub_y: float | None = None
    for y0, y1, row, norm in text_rows:
        if y0 < 0.30 * page_h:
            continue
        if ("자르는선" in norm or "절취선" in norm) or (
            "접수증" in norm and len(norm) <= 18
            and not any(k in norm for k in ("첨부", "제출", "구비", "발급"))
        ):
            below_norm = "".join(r[3] for r in text_rows if r[0] > y0)
            if any(k in below_norm for k in ("접수번호", "접수부서", "접수자", "접수기관", "접수되었", "직인")):
                receipt_stub_y = y0 - 4.0
                break

    # Region-level cached text & emptiness.
    region_words = [_words_in(words, reg + (1.5, 1.5, -1.5, -1.5)) for reg in regions]
    region_norm_text = [_norm_kr("".join(w[4] for w in sorted(rw, key=lambda w: (round(w[1] / 5), w[0])))) for rw in region_words]
    region_empty = [
        (not rw) and _box_ink_mean(reg, text_ink) < 0.002
        for reg, rw in zip(regions, region_words)
    ]
    region_tables, region_to_table = _build_region_tables(regions, region_norm_text, region_empty)

    # Section bands (top-to-bottom horizontal section headers).
    section_bands: list[tuple[float, str, str]] = []
    for y0, y1, row, norm in text_rows:
        if not norm or len(norm) > 28:
            continue
        if _has_any_kw(norm, _OFFICE_SECTION_KWS):
            section_bands.append((y0, "office", norm))
        elif any(norm.startswith(k) or norm == k for k in _APPLICANT_SECTION_KWS):
            section_bands.append((y0, "applicant", norm))

    vector_shaded = _vector_shaded_rects(page, to_analysis)
    return _PurposeContext(
        page_w=page_w,
        page_h=page_h,
        gray=gray,
        ink=ink,
        text_ink=text_ink,
        shade_limit=shade_limit,
        scan_layout=scan_layout,
        words=words,
        spans=spans,
        regions=regions,
        cells=cells,
        ink_boxes=ink_boxes,
        sign_markers=sign_markers,
        median_font_size=median_font_size,
        text_rows=text_rows,
        office_notice_page=office_notice_page,
        receipt_stub_y=receipt_stub_y,
        has_shading_note=has_shading_note,
        region_tables=region_tables,
        region_to_table=region_to_table,
        section_bands=section_bands,
        vector_shaded=vector_shaded,
        region_words=region_words,
        region_norm_text=region_norm_text,
        region_empty=region_empty,
    )


def _parent_region_idx(r: pymupdf.Rect, regions: list[pymupdf.Rect]) -> int | None:
    """Smallest enclosed region mostly containing `r`."""
    ra = max(1e-6, abs(r))
    best_idx: int | None = None
    best_area = float("inf")
    for idx, reg in enumerate(regions):
        inter = reg & r
        if inter.is_empty:
            continue
        if abs(inter) >= 0.72 * ra:
            area = abs(reg)
            if area < best_area:
                best_area = area
                best_idx = idx
    return best_idx


def _region_neighbors(idx: int, regions: list[pymupdf.Rect]) -> dict[str, list[int]]:
    reg = regions[idx]
    out: dict[str, list[int]] = {"left": [], "right": [], "above": [], "below": []}
    for j, nb in enumerate(regions):
        if j == idx:
            continue
        v_ov = min(reg.y1, nb.y1) - max(reg.y0, nb.y0)
        h_ov = min(reg.x1, nb.x1) - max(reg.x0, nb.x0)
        if v_ov >= max(4.0, 0.35 * min(reg.height, nb.height)):
            if -2.0 <= nb.x0 - reg.x1 <= 8.0:
                out["right"].append(j)
            elif -2.0 <= reg.x0 - nb.x1 <= 8.0:
                out["left"].append(j)
        if h_ov >= max(6.0, 0.45 * min(reg.width, nb.width)):
            if -2.0 <= nb.y0 - reg.y1 <= 8.0:
                out["below"].append(j)
            elif -2.0 <= reg.y0 - nb.y1 <= 8.0:
                out["above"].append(j)
    return out


def _is_unit_or_value_cell(idx: int, ctx: _PurposeContext) -> bool:
    """True when region `idx` is an empty value cell or holds only a unit/placeholder."""
    if ctx.region_empty[idx]:
        return True
    norm = ctx.region_norm_text[idx]
    if not norm:
        return False
    if norm in _UNIT_ONLY_KWS:
        return True
    # E.g. "( 원)", "( %)", "천원( %)", "금 원"
    stripped = norm
    for u in _UNIT_ONLY_KWS:
        stripped = stripped.replace(u, "")
    return stripped in ("", "금", "약")


def _active_section_at(y: float, ctx: _PurposeContext) -> str | None:
    kind: str | None = None
    for by, sk, _ in ctx.section_bands:
        if by <= y:
            kind = sk
        else:
            break
    return kind


def _classify_checkbox(
    f: Field,
    r: pymupdf.Rect,
    parent_idx: int | None,
    all_checkboxes: list[pymupdf.Rect],
    ctx: _PurposeContext,
) -> tuple[str, float, str]:
    # Bracket pairs [ ] are explicit interactive choices (unless on an office notice/stub).
    if f.style.get("box") == "bracket":
        if ctx.office_notice_page:
            return "office", 0.94, "office_notice_form"
        if ctx.receipt_stub_y is not None and (r.y0 + r.y1) / 2 >= ctx.receipt_stub_y:
            return "office", 0.94, "office_receipt_stub"
        return "checkbox", 0.94, "checkbox_bracket"

    # Ignore a region that is simply the checkbox square itself (not an enclosing table cell).
    if parent_idx is not None:
        pbox = ctx.regions[parent_idx]
        if pbox.width < 2.2 * r.width and pbox.height < 2.2 * r.height:
            parent_idx = None

    # Words on the same row to the right of this square, bounded by parent cell if any.
    parent_box = ctx.regions[parent_idx] if parent_idx is not None else None
    max_x = parent_box.x1 if parent_box is not None else ctx.page_w
    right_words = sorted(
        (w for w in ctx.words if r.y0 - 4 <= (w[1] + w[3]) / 2 <= r.y1 + 4 and w[0] >= r.x1 - 2 and w[2] <= max_x + 4),
        key=lambda w: w[0],
    )
    right_raw = " ".join(w[4] for w in right_words)
    right_norm = _norm_kr(right_raw)
    has_row_sibling = any(
        cb is not r and abs((cb.y0 + cb.y1) / 2 - (r.y0 + r.y1) / 2) <= max(r.height, cb.height) * 0.8
        and abs(cb.x0 - r.x0) > 10
        and (parent_box is None or parent_box.contains((cb.tl + cb.br) / 2))
        for cb in all_checkboxes
    )
    has_close_col_sibling = any(
        cb is not r and abs(cb.x0 - r.x0) <= 6 and 6 <= abs(cb.y0 - r.y0) <= 24
        for cb in all_checkboxes
    )
    has_consent_kw = _has_any_kw(right_norm, _CHECKBOX_CONSENT_KWS)

    if not has_row_sibling and not has_consent_kw:
        # 1) Prose notice bullet at left margin (e.g. "□ 귀하의 이의신청에 대하여 ...").
        if (
            len(right_norm) >= 18
            and _has_any_kw(right_norm, _PROSE_BULLET_KWS)
            and "(" not in right_raw[-8:]
            and not any(u in right_raw[-8:] for u in ("원)", "개)", "회)"))
        ):
            return "not_a_field", 0.92, "prose_bullet"

        # 2) Large standalone heading square outside tables (e.g. "□ 사 업 명 :", "□ 사업개요").
        right_spans = [
            sp for sp in ctx.spans
            if r.y0 - 4 <= (sp["bbox"][1] + sp["bbox"][3]) / 2 <= r.y1 + 4
            and sp["bbox"][0] >= r.x1 - 2 and sp["bbox"][0] <= r.x1 + 120
        ]
        right_font = max((float(sp.get("size", 0)) for sp in right_spans), default=0.0)
        if parent_idx is None and not has_close_col_sibling:
            is_large_box = max(r.width, r.height) >= 11.5
            is_heading_font = right_font >= max(12.5, 1.18 * ctx.median_font_size)
            ends_with_colon = right_raw.rstrip().endswith((":", "："))
            if is_large_box or is_heading_font or (ends_with_colon and r.x0 < 120):
                return "not_a_field", 0.93, "section_bullet"

        # 3) Sub-heading bullet inside a disclosure cell followed by indented sub-bullets / prose.
        if parent_idx is not None:
            parent = ctx.regions[parent_idx]
            if parent.width >= 180:
                is_disclosure_heading = _has_any_kw(right_norm, _DISCLOSURE_HEADING_KWS)
                if is_disclosure_heading:
                    return "not_a_field", 0.92, "section_bullet"
                below_lines = [
                    row for y0, y1, row, _ in ctx.text_rows
                    if r.y1 + 1 <= y0 <= min(parent.y1, r.y1 + 26)
                    and any(parent.x0 <= w[0] <= parent.x1 for w in row)
                ]
                if below_lines:
                    first_below = [w for w in below_lines[0] if parent.x0 <= w[0] <= parent.x1]
                    if first_below and first_below[0][4].strip().startswith(_SUB_BULLET_PREFIXES):
                        return "not_a_field", 0.91, "section_bullet"

    # Interactive checkbox: assign office vs applicant checkbox.
    if ctx.office_notice_page:
        return "office", 0.94, "office_notice_form"
    if ctx.receipt_stub_y is not None and (r.y0 + r.y1) / 2 >= ctx.receipt_stub_y:
        return "office", 0.94, "office_receipt_stub"
    if parent_idx is not None:
        t_idx = ctx.region_to_table.get(parent_idx)
        if t_idx is not None and ctx.region_tables[t_idx].is_office_table:
            return "office", 0.90, "office_table"
    return "checkbox", 0.93, "checkbox_option"


def _classify_underline(
    f: Field,
    r: pymupdf.Rect,
    has_sig_marker: bool,
    ctx: _PurposeContext,
) -> tuple[str, float, str]:
    cy = (r.y0 + r.y1) / 2
    ly = r.y1
    # Check if there is a left field label on the same row.
    left_words = [
        w for w in ctx.words
        if r.y0 - 4 <= (w[1] + w[3]) / 2 <= r.y1 + 4 and w[2] <= r.x0 + 3 and r.x0 - w[2] <= 70
    ]
    has_left_label = bool(left_words)
    if not has_left_label and ctx.scan_layout and not ctx.words:
        has_left_label = any(
            b.y0 < r.y1 and b.y1 > r.y0 and -2 <= r.x0 - b.x1 <= 30
            for b in ctx.ink_boxes
        )

    if has_sig_marker or f.kind == "sign":
        if ctx.office_notice_page:
            return "office", 0.94, "office_notice_form"
        if ctx.receipt_stub_y is not None and cy >= ctx.receipt_stub_y:
            return "office", 0.94, "office_receipt_stub"
        return "signature", 0.95, "sign_marker"

    # Header/footer/edge horizontal rules and wide divider lines without a left label.
    if not has_left_label:
        if ly < 0.12 * ctx.page_h or ly > 0.87 * ctx.page_h:
            return "not_a_field", 0.95, "divider_underline"
        if r.x0 < 15 or r.x1 > ctx.page_w - 15:
            return "not_a_field", 0.94, "divider_underline"
        if r.width >= 0.55 * ctx.page_w:
            # Allow a wide writing underline only if a prompt/colon sits directly above it
            # and there is no title/table chrome making it a divider rule.
            above_rows = [
                row for y0, y1, row, _ in ctx.text_rows
                if r.y0 - 18 <= y1 <= r.y0 + 2
            ]
            above_text = " ".join(w[4] for row in above_rows for w in row).strip()
            if not above_text.endswith((":", "：")):
                return "not_a_field", 0.94, "divider_underline"

    if ctx.office_notice_page:
        return "office", 0.94, "office_notice_form"
    if ctx.receipt_stub_y is not None and cy >= ctx.receipt_stub_y:
        return "office", 0.94, "office_receipt_stub"
    norm_lbl = _norm_kr(f.label + f.context)
    if _has_any_kw(norm_lbl, _OFFICE_FIELD_KWS):
        return "office", 0.92, "office_label"
    if _has_any_kw(norm_lbl, _APPLICANT_LABEL_KWS):
        return "applicant", 0.92, "applicant_label"
    return "applicant", 0.78, "applicant_underline"


def _is_split_word_gap(f: Field, r: pymupdf.Rect, parent_idx: int | None, ctx: _PurposeContext) -> bool:
    """Reject tracked 2-char Korean headers (e.g. '구   분', '시   설') mistaken for time/unit gaps."""
    if f.kind != "gap" or not is_unit_token(f.label):
        return False
    unit = f.label[:1]
    row_words = sorted(
        (w for w in ctx.words if r.y0 - 4 <= (w[1] + w[3]) / 2 <= r.y1 + 4),
        key=lambda w: w[0],
    )
    if parent_idx is not None:
        p = ctx.regions[parent_idx]
        row_words = [w for w in row_words if p.x0 - 2 <= (w[0] + w[2]) / 2 <= p.x1 + 2]
    if not row_words:
        return False
    # If the row has >= 2 distinct date/time units (e.g. 년/월/일/시/분), it is a genuine date/time row.
    unit_chars = {w[4][:1] for w in row_words if is_unit_token(w[4])}
    if len(unit_chars) >= 2 and unit_chars & {"년", "월", "일"}:
        return False
    before = [w for w in row_words if w[2] <= r.x0 + 3]
    after = [w for w in row_words if w[0] >= r.x1 - 3]
    if before and after:
        a_txt = before[-1][4].strip()
        b_txt = after[0][4].strip()
        if len(a_txt) == 1 and len(b_txt) >= 1 and (a_txt, b_txt[:1]) in _SPLIT_WORD_PAIRS:
            return True
    if not before and len(after) >= 2 and parent_idx is not None:
        a_txt = after[0][4].strip()
        b_txt = after[1][4].strip()
        if len(a_txt) == 1 and len(b_txt) == 1 and (a_txt, b_txt) in _SPLIT_WORD_PAIRS:
            return True
    return False


def _has_sign_marker_right(f: Field, r: pymupdf.Rect, ctx: _PurposeContext) -> bool:
    if f.kind == "sign":
        return True
    if f.kind == "gap" and is_unit_token(f.label):
        return False
    for m, _ in ctx.sign_markers:
        if min(m.y1, r.y1) - max(m.y0, r.y0) >= 0.35 * min(m.height, r.height) and -3 <= m.x0 - r.x1 <= 24:
            return True
    norm_lbl = _norm_kr(f.label)
    if norm_lbl in ("서명", "날인", "서명또는인", "서명또는날인", "인"):
        return True
    return False


def _scan_instruction_list(parent: pymupdf.Rect, left: list[int], ctx: _PurposeContext) -> bool:
    """Recognize a numbered list beside an instruction heading before OCR is available."""
    rows = _rows_by_overlap([b for b in ctx.ink_boxes if parent.contains((b.tl + b.br) / 2)])
    if len(rows) < 2:
        return False
    first, second = (_union(row) for row in rows[:2])
    if abs(first.x0 - second.x0) > 2:
        return False
    for line, markers in ((first, ("1.", "1)")), (second, ("2.", "2)"))):
        if line.width < 4 * line.height:
            return False
        prefix = pymupdf.Rect(line.x0 - 1, line.y0 - 1, line.x0 + line.height + 1, line.y1 + 1)
        if not _matches_print(prefix, ctx.text_ink, markers):
            return False
    for j in left:
        header = ctx.regions[j]
        words = [b for b in ctx.ink_boxes if header.contains((b.tl + b.br) / 2)]
        for row in _rows_by_overlap(words):
            if _matches_print(_union(row), ctx.text_ink, _INSTRUCTION_ROW_KWS):
                return True
    return False


@dataclass
class _TableRoles:
    header_regions: set[int]
    filled_value_regions: set[int]
    filled_table_regions: set[int]
    row_label_regions: set[int]


def _analyze_table_roles(
    fields: list[Field],
    rects: list[pymupdf.Rect],
    parents: list[int | None],
    ctx: _PurposeContext,
) -> _TableRoles:
    """Classify table regions into column headers, already-filled data cells, and fully-filled tables."""
    n = len(ctx.regions)
    header_regions: set[int] = set()
    filled_value_regions: set[int] = set()
    filled_table_regions: set[int] = set()
    row_label_regions: set[int] = set()
    if not n:
        return _TableRoles(header_regions, filled_value_regions, filled_table_regions, row_label_regions)

    raw_texts = [
        " ".join(w[4] for w in sorted(ctx.region_words[k], key=lambda w: (round(w[1] / 5), w[0])))
        for k in range(n)
    ]

    # Identify regions with label_in_cell sub-cells vs true blank/gap/checkbox fields.
    lic_regions: set[int] = set()
    blank_field_regions: set[int] = {
        k for k in range(n)
        if ctx.region_empty[k]
        or _is_unit_or_value_cell(k, ctx)
        or (ctx.scan_layout and _box_ink_mean(ctx.regions[k], ctx.text_ink) < 0.002)
    }
    for f, r, pidx in zip(fields, rects, parents):
        if pidx is None:
            continue
        p = ctx.regions[pidx]
        if f.kind == "cell":
            if abs(r) < 0.88 * abs(p):
                lic_regions.add(pidx)
            elif ctx.region_empty[pidx]:
                blank_field_regions.add(pidx)
        elif f.kind == "gap":
            if not _is_split_word_gap(f, r, pidx, ctx):
                if is_unit_token(f.label) or not _is_filled_value_text(raw_texts[pidx], ctx.region_norm_text[pidx]):
                    blank_field_regions.add(pidx)
        elif f.kind == "checkbox":
            # Count bracket checkboxes and table-cell checkboxes (exclude standalone heading boxes).
            if f.style.get("box") == "bracket" or not (p.width < 2.2 * r.width and p.height < 2.2 * r.height):
                if not _has_any_kw(_norm_kr(f.label), _DISCLOSURE_HEADING_KWS):
                    blank_field_regions.add(pidx)
        elif f.kind == "sign":
            blank_field_regions.add(pidx)

    has_sig_region = [
        any(ctx.regions[k].contains((m.tl + m.br) / 2) for m, _ in ctx.sign_markers)
        for k in range(n)
    ]

    def is_lic_form_cell(k: int) -> bool:
        if k not in lic_regions:
            return False
        raw = raw_texts[k]
        norm = ctx.region_norm_text[k]
        if not raw:
            return True  # Scanned cell without OCR: cannot rule out a label-in-cell entry.
        if _is_filled_value_text(raw, norm):
            return False
        return _is_explicit_prompt_text(raw, norm) or _is_lic_form_label(raw, norm)

    # Mark concrete filled value cells everywhere (independent of table size).
    for k in range(n):
        if k in blank_field_regions or has_sig_region[k]:
            continue
        if _is_filled_value_text(raw_texts[k], ctx.region_norm_text[k]):
            filled_value_regions.add(k)

    for tbl in ctx.region_tables:
        if tbl.is_info_table or tbl.is_office_table or len(tbl.region_indices) < 2:
            continue
        comp = tbl.region_indices
        col_above: dict[int, list[int]] = {}
        col_below: dict[int, list[int]] = {}
        same_row: dict[int, list[int]] = {}
        for k in comp:
            rk = ctx.regions[k]
            above_k: list[int] = []
            below_k: list[int] = []
            row_k: list[int] = []
            for j in comp:
                rj = ctx.regions[j]
                if j != k and abs(rj.x0 - rk.x0) <= 6.0 and abs(rj.x1 - rk.x1) <= 6.0:
                    if rj.y1 <= rk.y0 + 4.0:
                        above_k.append(j)
                    elif rj.y0 >= rk.y1 - 4.0:
                        below_k.append(j)
                if abs(rj.y0 - rk.y0) <= 5.0 and abs(rj.y1 - rk.y1) <= 5.0:
                    row_k.append(j)
            above_k.sort(key=lambda j: ctx.regions[j].y0)
            below_k.sort(key=lambda j: ctx.regions[j].y0)
            row_k.sort(key=lambda j: ctx.regions[j].x0)
            col_above[k] = above_k
            col_below[k] = below_k
            same_row[k] = row_k

        # Detect key-value value columns first (e.g. | 성명 | 홍길동 | / | 부서 | 기획팀 | / | 주소 | ... |)
        # where the left column holds >= 2 form labels and the right column holds values/blanks (zero form labels).
        kv_value_cols: set[int] = set()
        kv_label_regions: set[int] = set()
        seen_cols: set[tuple[int, ...]] = set()
        for k in comp:
            col_cells = tuple(col_above[k] + [k] + col_below[k])
            if len(col_cells) < 2 or col_cells in seen_cols:
                continue
            seen_cols.add(col_cells)
            if any(is_lic_form_cell(c) or has_sig_region[c] for c in col_cells):
                continue
            if any(
                raw_texts[c] and _is_explicit_prompt_text(raw_texts[c], ctx.region_norm_text[c])
                for c in col_cells
            ):
                continue
            # Require at least one non-blank filled cell in this column.
            if not any(c not in blank_field_regions and raw_texts[c] for c in col_cells):
                continue
            # Must not be labeling an empty column directly to its right.
            if any(
                j in blank_field_regions
                for c in col_cells
                for j in same_row[c]
                if j != c and -2.0 <= ctx.regions[j].x0 - ctx.regions[c].x1 <= 8.0
            ):
                continue
            left_peers: list[int] = []
            for c in col_cells:
                rc = ctx.regions[c]
                lps = [
                    j for j in same_row[c]
                    if j != c and -2.0 <= rc.x0 - ctx.regions[j].x1 <= 8.0
                ]
                if len(lps) == 1:
                    left_peers.append(lps[0])
            if len(left_peers) < 2 or any(l in blank_field_regions for l in left_peers):
                continue
            if any(ctx.regions[l].width <= 45.0 and _ROW_INDEX_RE.fullmatch(raw_texts[l].strip()) for l in left_peers):
                continue
            n_label_left = sum(
                1 for l in left_peers
                if _is_lic_form_label(raw_texts[l], ctx.region_norm_text[l])
                or _has_any_kw(ctx.region_norm_text[l], _APPLICANT_LABEL_KWS)
            )
            if n_label_left >= 2 and n_label_left * 2 >= len(left_peers):
                kv_value_cols.update(col_cells)
                kv_label_regions.update(left_peers)

        # Pass 1: Leaf column headers (top of their column, multi-column non-blank header row,
        # sitting above empty/blank or filled data cells rather than label-in-cell form rows).
        tbl_headers: set[int] = set()
        for k in comp:
            if k in kv_value_cols or k in kv_label_regions:
                continue
            if k in blank_field_regions or has_sig_region[k] or col_above[k] or not col_below[k]:
                continue
            raw_k, norm_k = raw_texts[k], ctx.region_norm_text[k]
            if raw_k and (
                _is_explicit_prompt_text(raw_k, norm_k)
                or _is_filled_value_text(raw_k, norm_k)
                or _ROW_INDEX_RE.fullmatch(raw_k.strip())
            ):
                continue
            peers = same_row[k]
            if len(peers) < 2:
                continue
            if any(
                p in blank_field_regions
                or has_sig_region[p]
                or (
                    raw_texts[p]
                    and (
                        _is_explicit_prompt_text(raw_texts[p], ctx.region_norm_text[p])
                        or _ROW_INDEX_RE.fullmatch(raw_texts[p].strip())
                    )
                )
                for p in peers
            ):
                continue
            # Repeated template rows (e.g. | 1 | 성명 | 학교명 | 학년 | repeated 3x) are not headers.
            if norm_k and any(ctx.region_norm_text[j] == norm_k for j in col_below[k]):
                continue
            # If the column or the immediate row below contains genuine label-in-cell form cells
            # or signature markers, this is a label-in-cell form grid, not a columnar table.
            row1_below = {col_below[p][0] for p in peers if col_below[p]}
            if any(is_lic_form_cell(j) or has_sig_region[j] for j in col_below[k]):
                continue
            if any(is_lic_form_cell(j) or has_sig_region[j] for j in row1_below):
                continue
            tbl_headers.add(k)

        # Pass 2: Spanning group headers directly above >= 2 column headers, and vertically-merged
        # sibling header cells beside detected column headers.
        if tbl_headers:
            for k in comp:
                if k in tbl_headers or k in blank_field_regions or has_sig_region[k] or col_above[k]:
                    continue
                raw_k, norm_k = raw_texts[k], ctx.region_norm_text[k]
                if raw_k and (_is_explicit_prompt_text(raw_k, norm_k) or _is_filled_value_text(raw_k, norm_k)):
                    continue
                rk = ctx.regions[k]
                sub_children = [
                    j for j in comp
                    if j != k
                    and -2.0 <= ctx.regions[j].y0 - rk.y1 <= 8.0
                    and ctx.regions[j].x0 >= rk.x0 - 6.0
                    and ctx.regions[j].x1 <= rk.x1 + 6.0
                ]
                if len(sub_children) >= 2 and all(j in tbl_headers for j in sub_children):
                    tbl_headers.add(k)
                    continue
                if col_below[k] and not any(is_lic_form_cell(j) or has_sig_region[j] for j in col_below[k]):
                    if any(
                        min(rk.y1, ctx.regions[h].y1) - max(rk.y0, ctx.regions[h].y0) >= 6.0
                        for h in tbl_headers
                    ):
                        tbl_headers.add(k)

        header_regions.update(tbl_headers)

        # Pass 3: Already-filled data cells below detected headers or in key-value value columns.
        tbl_filled: set[int] = set()
        for k in comp:
            if k in tbl_headers or k in blank_field_regions or has_sig_region[k]:
                continue
            if k in filled_value_regions or k in kv_value_cols:
                tbl_filled.add(k)
                continue
            if any(a in tbl_headers for a in col_above[k]) and not is_lic_form_cell(k):
                tbl_filled.add(k)

        # Single-row or non-stacked key-value filled cells (beside a solid left row-label cell).
        for k in comp:
            if k in tbl_headers or k in tbl_filled or k in blank_field_regions or has_sig_region[k]:
                continue
            raw_k, norm_k = raw_texts[k], ctx.region_norm_text[k]
            if not raw_k or is_lic_form_cell(k) or _is_explicit_prompt_text(raw_k, norm_k):
                continue
            rk = ctx.regions[k]
            same_row_left = [
                j for j in same_row[k]
                if j != k and -2.0 <= rk.x0 - ctx.regions[j].x1 <= 8.0
            ]
            same_row_right = [
                j for j in same_row[k]
                if j != k and -2.0 <= ctx.regions[j].x0 - rk.x1 <= 8.0
            ]
            if any(j in blank_field_regions for j in same_row_right):
                continue
            has_row_label_left = any(
                j not in blank_field_regions
                and j not in lic_regions
                and ctx.regions[j].width > 45.0
                and raw_texts[j]
                and not _ROW_INDEX_RE.fullmatch(raw_texts[j].strip())
                for j in same_row_left
            )
            if has_row_label_left:
                tbl_filled.add(k)

        filled_value_regions.update(tbl_filled)
        row_label_regions.update(kv_label_regions)

        # Pass 4: A table with >= 4 cells, a header row or filled value column, and zero blank or
        # genuine label-in-cell entry cells is a fully-filled data table, not a form.
        if len(comp) >= 4 and (tbl_headers or len(tbl_filled) >= 2):
            has_any_blank = any(k in blank_field_regions or has_sig_region[k] for k in comp)
            has_any_lic_entry = any(
                k not in tbl_headers and k not in kv_label_regions and is_lic_form_cell(k)
                for k in comp
            )
            if not has_any_blank and not has_any_lic_entry and tbl_filled:
                filled_table_regions.update(comp)

    return _TableRoles(header_regions, filled_value_regions, filled_table_regions, row_label_regions)


def _classify_single_field(
    f: Field,
    r: pymupdf.Rect,
    parent_idx: int | None,
    all_checkboxes: list[pymupdf.Rect],
    lic_value_regions: set[int],
    table_roles: _TableRoles,
    ctx: _PurposeContext,
) -> tuple[str, float, str]:
    cy = (r.y0 + r.y1) / 2

    # 1. Checkboxes (interactive choice vs section/prose bullet vs office checkbox).
    if f.kind == "checkbox":
        return _classify_checkbox(f, r, parent_idx, all_checkboxes, ctx)

    # 2. Underlines (signature rule vs divider rule vs writing underline).
    has_sig = _has_sign_marker_right(f, r, ctx)
    if f.kind == "underline":
        return _classify_underline(f, r, has_sig, ctx)

    # 3. Split-word false unit gaps (e.g. "구   분", "시   설").
    if _is_split_word_gap(f, r, parent_idx, ctx):
        return "not_a_field", 0.94, "split_word_gap"

    # Gather parent/neighbor structural signals.
    parent = ctx.regions[parent_idx] if parent_idx is not None else None
    nbs = _region_neighbors(parent_idx, ctx.regions) if parent_idx is not None else {"left": [], "right": [], "above": [], "below": []}
    is_sub_cell = (
        f.kind == "cell" and parent is not None
        and abs(r) < 0.88 * abs(parent)
    )
    parent_norm = ctx.region_norm_text[parent_idx] if parent_idx is not None else ""
    parent_raw = " ".join(
        w[4] for w in sorted(ctx.region_words[parent_idx], key=lambda w: (round(w[1] / 5), w[0]))
    ) if parent_idx is not None else ""
    left_norms = [ctx.region_norm_text[j] for j in nbs["left"] if ctx.region_norm_text[j]]
    above_norms = [ctx.region_norm_text[j] for j in nbs["above"] if ctx.region_norm_text[j]]
    own_words = _words_in(ctx.words, r + (2, 2, -2, -2))
    own_norm = _norm_kr("".join(w[4] for w in own_words))
    # Combine field label + context + immediate left/parent label for keyword matching.
    label_norm = _norm_kr(f.label)
    ctx_norm = _norm_kr(f.context)
    combined_label = " ".join(x for x in (own_norm, label_norm, ctx_norm, *left_norms) if x)

    # 4. Informational disclosure tables (e.g. 개인정보 수집·이용 내역 / 제3자 제공 내역).
    if parent_idx is not None:
        t_idx = ctx.region_to_table.get(parent_idx)
        if t_idx is not None and ctx.region_tables[t_idx].is_info_table:
            return "not_a_field", 0.95, "info_table"

    # 5. Shaded box check (critical for both visible_box probes and scanned/unfiltered boxes).
    is_shaded, is_neutral_gray = _box_shading(r, ctx)
    if is_shaded:
        # Check if office label inside or directly left/above.
        office_shade_text = "".join((own_norm, label_norm, ctx_norm, *left_norms, *above_norms))
        if _has_any_kw(office_shade_text, _OFFICE_FIELD_KWS) or _has_any_kw(office_shade_text, _OFFICE_INTAKE_SHORT_KWS):
            return "office", 0.96, "office_shaded"
        # Empty neutral-gray shaded cell in intake band or on a form with shading disclaimer -> office.
        box_empty = (not own_words) and _box_ink_mean(r, ctx.text_ink) < 0.002
        if box_empty and is_neutral_gray and (ctx.has_shading_note or r.y0 < 0.25 * ctx.page_h):
            return "office", 0.90, "office_shaded"
        # Colored or gray label/header box filled with static label text -> not_a_field.
        if own_words or not box_empty:
            return "not_a_field", 0.92, "shaded_label_cell"

    # 6. Full text-filled box check (primarily for arbitrary visible_box probes passed to classify_field_purpose).
    if f.kind == "cell" and not is_sub_cell and own_words:
        # Office notice fields that carry printed placeholders like "<별지 작성 가능>" or "직인".
        if ctx.office_notice_page and (
            "별지작성" in own_norm or "직인" in own_norm or any(k in "".join(left_norms) for k in ("사유", "내용", "결정", "처분"))
        ):
            return "office", 0.94, "office_notice_form"
        # Explicit office intake / processing-period / seal boxes (e.g. "처리기간", "15일" below "처리기간", "직인").
        if not _has_any_kw(own_norm, _OFFICE_APPLICANT_REF_KWS):
            if _has_any_kw(own_norm, ("직인", "관인", "기관기재")):
                return "office", 0.94, "office_label"
            if r.y0 < 0.25 * ctx.page_h and _has_any_kw(own_norm, ("접수번호", "접수일자", "접수일", "처리기간", "처리일")):
                return "office", 0.94, "office_label"
        if any("처리기간" in a for a in above_norms) and len(own_norm) <= 10:
            return "office", 0.93, "office_label"
        if ctx.receipt_stub_y is not None and cy >= ctx.receipt_stub_y and _has_any_kw(own_norm, ("직인", "접수번호", "접수일자")):
            return "office", 0.94, "office_receipt_stub"
        # Otherwise, a full box occupied by printed label/header/text is not a blank field.
        return "not_a_field", 0.93, "filled_label_or_text_cell"

    # 6b. Gap inside an already-filled value cell or filled data table (e.g. "₩   35,000,000원" / "35,000,000   원").
    if f.kind == "gap" and not has_sig and parent_idx is not None:
        is_date_time_gap = is_unit_token(f.label) and f.label[:1] in ("년", "월", "일", "시", "분")
        if not is_date_time_gap:
            if parent_idx in table_roles.header_regions:
                return "not_a_field", 0.94, "column_header"
            if parent_idx in table_roles.filled_table_regions:
                return "not_a_field", 0.94, "filled_data_table"
            if not is_unit_token(f.label) and parent_idx in table_roles.filled_value_regions:
                return "not_a_field", 0.93, "filled_data_cell"
            if f.label[:1] == "원":
                before_gap = sorted(
                    (w for w in ctx.region_words[parent_idx] if r.y0 - 4 <= (w[1] + w[3]) / 2 <= r.y1 + 4 and w[2] <= r.x0 + 3),
                    key=lambda w: w[0],
                )
                if before_gap and re.search(r"\d$", before_gap[-1][4].strip()):
                    return "not_a_field", 0.93, "filled_data_cell"

    # 7. label_in_cell sub-rect structural & textual non-field filters.
    if is_sub_cell and parent is not None and parent_idx is not None:
        is_free_below = r.y0 > parent.y0 + 6.0 and r.x0 <= parent.x0 + 8.0
        is_free_right = r.x0 > parent.x0 + 10.0

        # 7a. Title banner trailing space at top of page.
        if parent.y0 < 0.16 * ctx.page_h:
            p_spans = [
                sp for sp in ctx.spans
                if parent.contains((pymupdf.Rect(sp["bbox"]).tl + pymupdf.Rect(sp["bbox"]).br) / 2)
            ]
            max_sz = max((float(sp.get("size", 0)) for sp in p_spans), default=0.0)
            if (max_sz >= max(14.5, 1.40 * ctx.median_font_size) or _has_any_kw(parent_norm, _APPLICANT_TITLE_KWS + _NOTICE_TITLE_KWS)) and ":" not in parent_raw and "：" not in parent_raw:
                return "not_a_field", 0.94, "title_banner"

        # 7b. Attachment / officer-verification / instruction rows with printed lists/sentences.
        row_hdr_norm = "".join((*left_norms, parent_norm))
        if _has_any_kw(row_hdr_norm, _INSTRUCTION_ROW_KWS):
            return "not_a_field", 0.93, "instruction_cell"
        if is_free_right and ctx.scan_layout and not parent_raw and nbs["left"]:
            if _scan_instruction_list(parent, nbs["left"], ctx):
                return "not_a_field", 0.90, "instruction_cell"
        raw_lstrip = parent_raw.lstrip()
        is_writing_prompt = _is_writing_prompt_text(parent_raw, parent_norm)
        if not is_writing_prompt:
            if re.match(r"^\s*[*※]?\s*1\.\s*\S", parent_raw) and len(parent_norm) >= 12:
                return "not_a_field", 0.91, "instruction_cell"
            if len(parent_norm) >= 14 and any(parent_norm.endswith(end) for end in ("취소함", "합니다", "바랍니다", "드립니다", "않습니다", "없습니다")):
                return "not_a_field", 0.90, "instruction_cell"

        # 7c. Circled multiple-choice option rows (e.g. | ① 재직 | ② 무직 | ③ 은퇴 |).
        if raw_lstrip[:1] in _CIRCLED_NUMS and len(parent_norm) >= 3:
            if not any(k in parent_raw for k in (":", "：", "( )", "(  )", "기타")) and not re.search(r"[Oo0○〇]{2,}", parent_raw):
                row_peers = nbs["left"] + nbs["right"]
                if any(
                    ctx.region_words[j] and ctx.region_words[j][0][4].lstrip()[:1] in _CIRCLED_NUMS
                    for j in row_peers
                ):
                    return "not_a_field", 0.93, "circled_choice"

        # 7d. free_below inside a column header, row-label stub, or narrow row-index cell.
        if is_free_below:
            # Column header directly above an empty data cell with matching column x-edges.
            for j in nbs["below"]:
                nb = ctx.regions[j]
                if abs(nb.x0 - parent.x0) <= 6 and abs(nb.x1 - parent.x1) <= 6 and ctx.region_empty[j]:
                    return "not_a_field", 0.94, "column_header"
            # Narrow row-index cell ("1", "2", "3").
            if parent.width <= 45 and _ROW_INDEX_RE.fullmatch(parent_raw.strip()):
                return "not_a_field", 0.93, "label_cell_artifact"
            # Left/row label stub with value cell(s) to its right.
            if nbs["right"]:
                if len(nbs["right"]) >= 2:
                    return "not_a_field", 0.94, "label_cell_artifact"
                if any(_is_unit_or_value_cell(j, ctx) for j in nbs["right"]):
                    return "not_a_field", 0.94, "label_cell_artifact"
                if parent.width <= 95 and any(ctx.regions[j].width >= 1.2 * parent.width for j in nbs["right"]):
                    if not is_writing_prompt:
                        return "not_a_field", 0.92, "label_cell_artifact"

        # 7e. free_right inside a row-label cell that has a dedicated empty/unit value cell right next to it.
        if (
            is_free_right
            and f.confidence > 0.5
            and nbs["right"]
            and ":" not in parent_raw and "：" not in parent_raw
            and "(*)" not in parent_raw
            and not is_writing_prompt
            and not _is_filled_value_text(parent_raw, parent_norm)
        ):
            same_row_right = [
                j for j in nbs["right"]
                if abs(ctx.regions[j].y0 - parent.y0) <= 5 and abs(ctx.regions[j].y1 - parent.y1) <= 5
            ]
            if same_row_right and all(_is_unit_or_value_cell(j, ctx) for j in same_row_right):
                # Exclude an unused empty spacer on the right (like kr-form-01's label-in-cell grid).
                right_is_value_col = any(
                    (not ctx.region_empty[j])  # explicit unit like "원"
                    or any(
                        _is_unit_or_value_cell(k, ctx) or k in table_roles.filled_value_regions
                        for k in (_region_neighbors(j, ctx.regions)["above"] + _region_neighbors(j, ctx.regions)["below"])
                    )
                    for j in same_row_right
                )
                if right_is_value_col:
                    return "not_a_field", 0.92, "row_label_trailing_space"

        # 7f. Table header rows, already-filled data cells, and fully-filled data tables.
        if parent_idx in table_roles.header_regions:
            return "not_a_field", 0.95, "column_header"
        if parent_idx in table_roles.filled_value_regions:
            reason = "filled_data_table" if parent_idx in table_roles.filled_table_regions else "filled_data_cell"
            return "not_a_field", 0.95 if reason == "filled_data_table" else 0.94, reason
        if parent_idx in table_roles.filled_table_regions:
            return "not_a_field", 0.95, "filled_data_table"
        if (
            is_free_right
            and f.confidence > 0.5
            and nbs["right"]
            and ":" not in parent_raw and "：" not in parent_raw
            and "(*)" not in parent_raw
            and not is_writing_prompt
        ):
            same_row_right = [
                j for j in nbs["right"]
                if abs(ctx.regions[j].y0 - parent.y0) <= 5 and abs(ctx.regions[j].y1 - parent.y1) <= 5
            ]
            if same_row_right and all(j in table_roles.filled_value_regions for j in same_row_right):
                return "not_a_field", 0.93, "row_label_trailing_space"

    # 8. Empty spacer rows / unused empty cells in label-in-cell grids.
    if f.kind == "cell" and not is_sub_cell and parent is not None and parent_idx is not None:
        t_idx = ctx.region_to_table.get(parent_idx)
        # 8a. Full-width thin empty spacer band wedged between multi-column rows.
        if t_idx is not None:
            tbl = ctx.region_tables[t_idx]
            if (
                parent.width >= 0.90 * tbl.bbox.width
                and parent.width >= 240
                and parent.height <= 24
                and not left_norms
                and (len(nbs["above"]) >= 2 or len(nbs["below"]) >= 2)
            ):
                return "not_a_field", 0.92, "empty_spacer"
        # 8b. Unused empty right-half cell in a label-in-cell layout table (left AND above cells
        #     already contain their own label_in_cell fields, so neither labels this empty cell).
        if nbs["left"] and nbs["above"]:
            if any(j in lic_value_regions for j in nbs["left"]) and any(j in lic_value_regions for j in nbs["above"]):
                return "not_a_field", 0.92, "empty_spacer"

    # 9. Office rules (document-level, section-level, table-level, and field-level cues).
    if ctx.office_notice_page:
        return "office", 0.95, "office_notice_form"
    if ctx.receipt_stub_y is not None and cy >= ctx.receipt_stub_y:
        return "office", 0.95, "office_receipt_stub"
    if parent_idx is not None:
        t_idx = ctx.region_to_table.get(parent_idx)
        if t_idx is not None and ctx.region_tables[t_idx].is_office_table:
            return "office", 0.92, "office_table"

    # Direct office label check (including unshaded "※접수번호" cell next to shaded "※접수번호").
    if not _has_any_kw(combined_label, _OFFICE_APPLICANT_REF_KWS):
        if _has_any_kw(combined_label, _OFFICE_FIELD_KWS):
            return "office", 0.94, "office_label"
        short_label_parts = [x for x in (own_norm, label_norm, *left_norms) if x and len(x) <= 8]
        if any(_has_any_kw(part, _OFFICE_APPROVAL_SHORT_KWS) for part in short_label_parts):
            return "office", 0.92, "office_label"
    # Column-header office inheritance ONLY when this cell has no applicant label of its own
    # and shares exact column x-edges with a pure office column header directly above it.
    has_own_applicant_lbl = _has_any_kw(own_norm + label_norm, _APPLICANT_LABEL_KWS)
    if parent is not None and not has_own_applicant_lbl:
        for j in nbs["above"]:
            nb = ctx.regions[j]
            if abs(nb.x0 - parent.x0) <= 6 and abs(nb.x1 - parent.x1) <= 6:
                anorm = ctx.region_norm_text[j]
                if _has_any_kw(anorm, ("처리기간", "결재", "기관기재", "심사결과", "검토의견")):
                    return "office", 0.92, "office_label"
                if len(anorm) <= 8 and _has_any_kw(anorm, _OFFICE_APPROVAL_SHORT_KWS):
                    return "office", 0.91, "office_label"
                if nb.width <= 120 and _has_any_kw(anorm, ("접수번호", "접수일자", "접수일")):
                    return "office", 0.91, "office_label"
    if r.y0 < 0.22 * ctx.page_h and r.height <= 28:
        # Top intake strip: shaded left neighbor or scan print match for 접수번호/접수일자/처리기간.
        for j in nbs["left"]:
            nb_shaded, nb_gray = _box_shading(ctx.regions[j], ctx)
            if nb_shaded and nb_gray and (not ctx.words or _has_any_kw(ctx.region_norm_text[j], _OFFICE_FIELD_KWS + _OFFICE_INTAKE_SHORT_KWS)):
                return "office", 0.90, "office_shaded_neighbor"
            if ctx.scan_layout and not ctx.words and _matches_print(ctx.regions[j], ctx.text_ink, ("접수번호", "접수일", "접수일자", "처리기간")):
                return "office", 0.82, "office_intake_print"
    if _active_section_at(cy, ctx) == "office":
        return "office", 0.90, "office_section"

    # 10. Signature rules.
    if has_sig:
        return "signature", 0.95, "sign_marker"

    # 11. Applicant field rules (with calibrated confidence & reason).
    if f.kind == "gap" and is_unit_token(f.label):
        return "applicant", 0.93, "applicant_date_or_unit"
    if _has_any_kw(combined_label, _APPLICANT_LABEL_KWS) or any(_has_any_kw(a, _APPLICANT_LABEL_KWS) for a in above_norms):
        return "applicant", 0.95, "applicant_label"
    if parent_idx is not None and (nbs["left"] or nbs["above"]):
        return "applicant", 0.88, "applicant_table_cell"
    return "applicant", 0.78, "applicant_default_blank"


def _classify_fields_with_context(fields: list[Field], ctx: _PurposeContext) -> None:
    """Assign `.purpose`, `.purpose_confidence`, and `.reason` to fields in analysis coordinates."""
    rects = [pymupdf.Rect(f.rect) for f in fields]
    parents = [_parent_region_idx(r, ctx.regions) for r in rects]
    all_checkboxes = [r for f, r in zip(fields, rects) if f.kind == "checkbox"]
    table_roles = _analyze_table_roles(fields, rects, parents, ctx)

    # Track regions that already contain their own wide label_in_cell value area
    # (exclude headers, filled data cells/tables, and row labels beside value cells).
    non_lic_roles = (
        table_roles.header_regions
        | table_roles.filled_value_regions
        | table_roles.filled_table_regions
        | table_roles.row_label_regions
    )
    lic_value_regions: set[int] = set()
    for f, r, pidx in zip(fields, rects, parents):
        if f.kind == "cell" and pidx is not None:
            if pidx in non_lic_roles:
                continue
            p = ctx.regions[pidx]
            if abs(r) < 0.88 * abs(p) and p.width >= 100 and r.x0 > p.x0 + 8:
                lic_value_regions.add(pidx)

    for f, r, pidx in zip(fields, rects, parents):
        purpose, conf, reason = _classify_single_field(
            f, r, pidx, all_checkboxes, lic_value_regions, table_roles, ctx,
        )
        f.purpose = purpose
        f.purpose_confidence = round(conf, 3)
        f.reason = reason


def _filter_by_purpose(
    fields: list[Field],
    purpose: str | tuple[str, ...] | set[str] | frozenset[str] | list[str] | None,
) -> list[Field]:
    if purpose is None or purpose == "all":
        return fields
    if isinstance(purpose, str):
        if purpose == "applicant":
            return [f for f in fields if f.purpose in APPLICANT_PURPOSES]
        if purpose not in VALID_PURPOSES:
            raise ValueError(f"unknown purpose filter {purpose!r}; expected one of {VALID_PURPOSES} or 'all'")
        return [f for f in fields if f.purpose == purpose]
    allowed = set(purpose)
    bad = allowed - set(VALID_PURPOSES)
    if bad:
        raise ValueError(f"unknown purpose values {sorted(bad)}; expected subset of {VALID_PURPOSES}")
    return [f for f in fields if f.purpose in allowed]


def classify_field_purpose(
    doc: pymupdf.Document,
    pno: int,
    fields: list[Field],
    *,
    ocr: bool = False,
) -> list[Field]:
    """Classify `.purpose`, `.purpose_confidence`, and `.reason` for arbitrary boxes on a page.

    Accepts `Field` objects whose `.rect` is in unrotated page space (matching `detect_fields`
    output or custom/visible boxes). Updates each `Field` in place and returns the list.
    """
    if not fields:
        return fields
    page = doc[pno]
    textpage = _displayed_textpage(page)
    words = [w for w in textpage.extractWORDS() if w[4].strip()]
    pr = page_box(page)
    images = page.get_image_info()
    image_rects = [pymupdf.Rect(i["bbox"]) for i in images]
    img_area = sum(abs(r & pr) for r in image_rects)
    scanned = img_area >= 0.85 * abs(pr)
    if scanned and len(images) > 1:
        scanned = _coverage_union(image_rects, pr) >= 0.85
    gray = render_gray(page)
    deskew = pymupdf.Identity
    visibility = text_spans(page)
    scan_layout = scanned and not any(span.visibility == "visible" for span in visibility)
    recognized = False
    if ocr and scan_layout and not words:
        try:
            from .ocr import page_words
        except ImportError:
            pass
        else:
            words = [w for w in page_words(page) if w[4].strip()]
            recognized = bool(words)
    bilevel = scan_layout and all(i["bpc"] == 1 for i in images)
    if scan_layout:
        angle = _scan_angle(gray) if min(gray.shape) >= 4 else 0
        if angle:
            H, W = gray.shape
            affine = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1)
            gray = cv2.warpAffine(gray, affine, (W, H), borderMode=cv2.BORDER_REPLICATE)
            a, b, tx, c, d, ty = affine.ravel()
            deskew = pymupdf.Matrix(a, c, b, d, tx / S, ty / S)
        if bilevel:
            gray = _despeckle_fax(gray)
        hmask, vmask = _scan_rules(gray, bilevel)
    else:
        paper_level = float(np.median(gray))
        faint = (gray < paper_level - 25).astype(np.uint8)
        hmask, vmask = line_masks(faint)
    to_analysis = page.rotation_matrix * deskew
    word_matrix = to_analysis if recognized else deskew
    if word_matrix != pymupdf.Identity:
        words = [(*tuple(pymupdf.Rect(w[:4]) * word_matrix), *w[4:]) for w in words]
    ink = _ink(gray)
    shade_limit = 232
    if scan_layout:
        shade_limit = min(shade_limit, np.median(gray[::8, ::8]) - 9)
        ink = ink | (gray < cv2.subtract(cv2.blur(gray, (25, 25)), 21)).astype(np.uint8)
    lines = cv2.dilate(hmask | vmask, np.ones((3, 3), np.uint8))
    text_ink = ink & (1 - lines)
    ink_boxes = [pymupdf.Rect(_rect_pt(*box)) for box in _ink_words(text_ink)] if scan_layout else []
    closed = lines | close_table_sides(hmask, vmask)
    stats = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)[2]
    H, W = ink.shape
    regions: list[pymupdf.Rect] = []
    cells: list[pymupdf.Rect] = []
    for x, y, w, h, area in stats[1:]:
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1 or area < 0.85 * w * h:
            continue
        r = pymupdf.Rect(_rect_pt(x - 1, y - 1, w + 2, h + 2))
        if w >= 6 * S and h >= 5 * S:
            regions.append(r)
        if w >= 14 * S and 9 * S <= h <= 160 * S:
            cells.append(r)
    spans, _ = _style_spans(textpage, visibility, to_analysis, deskew)
    if recognized:
        words = [w for w in words if w[4].strip("[]［］ ")]
    sign_markers = _sign_markers(words)
    ctx = _build_purpose_context(
        page, gray, ink, text_ink, shade_limit, scan_layout, words, spans,
        regions, cells, ink_boxes, sign_markers, to_analysis,
    )
    saved_rects = [list(f.rect) for f in fields]
    if to_analysis != pymupdf.Identity:
        for f in fields:
            f.rect = [round(v, 2) for v in (pymupdf.Rect(f.rect) * to_analysis)]
    try:
        _classify_fields_with_context(fields, ctx)
    finally:
        for f, orig in zip(fields, saved_rects):
            f.rect = orig
    return fields
