"""Inspect acceptance fixtures and check downloaded PDFs. JSON request on stdin."""

from __future__ import annotations

import inspect
import io
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
import pymupdf as pdf

from pdf_patch import fields
from pdf_patch.geometry import PixelRect, placements
from pdf_patch.inspector import text_spans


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


def plan(src: str, number: int) -> dict:
    """Identify the intended word independently of the UI hit-test or output."""
    with pdf.open(src) as doc:
        page = doc[0]
        targets = {}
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
        if any(pg.rotation for pg in doc):
            raise ValueError("the four checklist fixtures must be unrotated")
        return {"sizes": [list(pg.rect.br) for pg in doc], "targets": targets}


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
                key, box = t["key"], pdf.Rect(t["rect"])
                if box.is_empty or not pa.rect.contains(box):
                    errors.append(f"{key}: invalid target {box}")
                    continue
                outer = allowed_box(pa, box, images)
                allowed[pixels(outer, a.shape)] = True
                region = pixels(box, a.shape)
                aa, bb = a[region], b[region]
                gray_a, gray_b = aa.mean(axis=2), bb.mean(axis=2)
                added = int(np.count_nonzero(gray_a - gray_b > 16))
                erased = int(np.count_nonzero(gray_b - gray_a > 16))
                stat = {"key": key, "page": index + 1, "rect": list(box), "allowed": list(outer),
                        "changed_px": int(changed[region].sum()), "darker_px": added, "lighter_px": erased}
                stats.append(stat)
                for label, arr in [("before", a), ("after", b)]:
                    crop = pixels(box + (-8, -8, 8, 8), a.shape)
                    Image.fromarray(arr[crop]).save(Path(directory) / f"{key}-{label}.png")
                if added < 4 or (t.get("old") and erased < 4):
                    errors.append(f"{key}: insufficient visible ink change (+{added}/-{erased} pixels)")
                if t.get("text"):
                    if not search_here(pb, t["text"], outer):
                        errors.append(f"{key}: replacement not searchable in target")
                    if search_here(pa, t["text"], outer):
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
                    old, new = texture(gray_a), texture(gray_b)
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
            page_stats.append({"page": index + 1, "outside_changed_px": exterior})
            if exterior:
                errors.append(f"page {index + 1}: {exterior} changed pixels outside targets")
    return {"prefix": prefix, "revisions": revisions, "targets": stats, "pages": page_stats, "errors": errors}


if __name__ == "__main__":
    pdf.TOOLS.mupdf_display_errors(False)
    operation = {"plan": plan, "offers": audit_offers, "verify": verify}[sys.argv[1]]
    print(json.dumps(operation(**json.load(sys.stdin)), ensure_ascii=False))
