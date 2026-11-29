"""Evaluate original OCR layers. Run with .venv/bin/python -I tools/eval_real_ocr.py."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import fnmatch
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import traceback

import cv2
import numpy as np
from PIL import Image
import pymupdf

from pdf_patch import clone_edit, fields, inspector, overlay, policy, verify
from pdf_patch.fill import fill
from pdf_patch.geometry import PixelRect, page_box, placements, rect_to_displayed

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ("ia-book-*", "oth-ia-*", "us-ia-04", "us-nasa-0[1345]", "kr-ia-0[34]", "kr-assembly-*")
ZOOM = 2
OUTSIDE_LIMIT = 0
Rect = pymupdf.Rect


@dataclass(frozen=True)
class Sample:
    """One real printed row and adjacent free space, in unrotated PDF points."""

    page: int
    word: str
    field_x: float
    field_width: float
    digit_word: str = ""
    digit_page: int = 0
    erase_word: str = ""
    printed: str = ""  # transcription when the OCR of the reference word is wrong


# Anchors are fixed before editing. A token denotes its first exact word on this page.
# Sample both sparse covers and densely grouped Capture spans. Several covers have
# numbers in the scan but no corresponding digits in the first two OCR layers.
SAMPLES = {
    "ia-book-01": Sample(2, "HolHnger", 236, 50, "F3-1955", printed="Hollinger"),
    "ia-book-03": Sample(1, "TX7Z5-", 96, 110, "TX7Z5-", printed="TX725"),
    "ia-book-04": Sample(1, "wall", 267, 31, "604"),
    "ia-book-06": Sample(1, "AL", 124, 56),
    "kr-ia-03": Sample(2, "메시지", 254, 62, ":4S163", 1),
    "kr-ia-04": Sample(1, "2002", 232, 31, "2002"),
    "oth-ia-01": Sample(1, "Commerce", 181, 82, "1985", erase_word="6,614"),
    "oth-ia-02": Sample(1, "Issued", 420, 40, "1988", erase_word="1,981"),
    "oth-ia-03": Sample(2, "COLLECTION", 595, 118),
    "oth-ia-04": Sample(2, "ART", 1956, 80, "4"),
    "oth-ia-05": Sample(1, "RaflJLKcH«U", 104, 65, printed="Rand McNally"),
    "us-ia-04": Sample(2, "Boston", 97, 36),
    "us-nasa-01": Sample(1, "Center", 244, 68, "1964"),
    "us-nasa-03": Sample(2, "AIRCRAFT", 330, 98, "1500"),
    "us-nasa-04": Sample(2, "MODELS", 410, 75, "D-1363"),
    "us-nasa-05": Sample(1, "Robinson", 357, 84, "111"),
}


# Independently marked on the rendered pages. In particular "MODELS" extends
# beyond Capture's OCR box and the top of the "2002" stamp is above Lura's box.
# The two table selections intentionally cross the vertical rule beside the number.
PRINT_REGIONS = {
    "ia-book-01": (289, 409, 335, 420),
    "ia-book-03": (1, 3.8, 90, 30.5),
    "ia-book-04": (237, 135.2, 263.5, 145.3),
    "ia-book-06": (104.5, 45, 118, 53.2),
    "kr-ia-03": (195.5, 79, 252.5, 99.4),
    "kr-ia-04": (205, 393, 229.5, 407),
    "oth-ia-01": (328.5, 335, 351, 342),
    "oth-ia-02": (308.4, 342.4, 332.6, 350.4),
    "oth-ia-03": (497, 444.2, 588.7, 458.5),
    "oth-ia-04": (1906, 709, 1950.6, 730),
    "oth-ia-05": (17, 635.5, 49.5, 643),
    "us-ia-04": (77.7, 151.9, 93.8, 157),
    "us-nasa-01": (177.6, 586.3, 232.6, 603.4),
    "us-nasa-03": (273.5, 182.5, 322.7, 191.7),
    "us-nasa-04": (367.4, 173.7, 403.8, 184),
    "us-nasa-05": (301.4, 190.8, 349.8, 200),
}


# Two badly registered layers put a numeral's search box over a different glyph.
# Use the printed number as the edit selection, and keep its OCR transcription
# separately so the number probe cannot accidentally pass by editing a letter.
PRINT_NUMBERS = {
    # (printed number, OCR text, printed bounds, replacement)
    "ia-book-03": ("725", "7Z5-", (44, 6, 89.5, 27), "752"),
    "oth-ia-04": ("二", "1", (909, 303, 937, 322), "3"),
}


def word_rect(page: pymupdf.Page, token: str) -> Rect:
    for w in page.get_text("words"):
        if w[4] == token:
            return Rect(w[:4])
    raise ValueError(f"sample word {token!r} missing on page {page.number + 1}")


def local_hits(page: pymupdf.Page, token: str, rect: Rect) -> list[Rect]:
    """Search the whole page, then locate each hit. Clip-based extraction can truncate OCR."""
    return [hit for hit in page.search_for(token, flags=pymupdf.TEXTFLAGS_SEARCH & ~pymupdf.TEXT_DEHYPHENATE)
            if rect.contains((hit.tl + hit.br) / 2)]


def render(page: pymupdf.Page) -> np.ndarray:
    pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), colorspace=pymupdf.csRGB, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)


def pixels(page: pymupdf.Page, rect: Rect, array: np.ndarray) -> tuple[slice, slice]:
    r = (rect_to_displayed(page, rect) * ZOOM).irect
    return (slice(max(0, r.y0), min(array.shape[0], r.y1)),
            slice(max(0, r.x0), min(array.shape[1], r.x1)))


def delta(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return cv2.absdiff(before, after).max(axis=2)


def prefix(src: Path, dst: Path) -> bool:
    with src.open("rb") as original, dst.open("rb") as edited:
        while chunk := original.read(1 << 20):
            if edited.read(len(chunk)) != chunk:
                return False
        return bool(edited.read(1))


def strokes(image: np.ndarray) -> np.ndarray:
    """Estimate dark letter strokes against local paper, including tinted paper."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    paper = np.percentile(gray, 85)
    return gray < paper - max(18, (paper - np.percentile(gray, 2)) * 0.32)


def vertical_extent(mask: np.ndarray) -> tuple[int, int] | None:
    ys = np.where(mask.any(axis=1))[0]
    return (int(ys[0]), int(ys[-1]) + 1) if len(ys) else None


def image_differences(page: pymupdf.Page, edited: pymupdf.Page, rect: Rect) -> tuple[list, list]:
    """Check changed image samples against source geometry independently of the XMP log."""
    old, new = page.parent, edited.parent
    original = page.get_images(full=True)
    final = {row[0]: row for row in edited.get_images(full=True)}
    checked, expansions = [], []
    for row in original:
        # Redaction cleanup can rename the same resource Im001 -> Im2.
        other = final.get(row[0])
        if other is None:
            src_placements, dst_placements = placements(page), placements(edited)
            seq = next(p.seq for p in src_placements if p.xref == row[0])
            other = final[dst_placements[seq].xref]
        for src, dst in zip(row[:2], other[:2]):  # carrier and optional hard/soft mask
            if not src:
                continue
            raw = old.xref_stream_raw(src)
            payload = new.xref_stream_raw(dst)
            if raw == payload and old.xref_object(src) == new.xref_object(dst):
                continue
            before = overlay.decode_pixels(old, src)
            after = overlay.decode_pixels(new, dst)
            delta = np.any(before != after, axis=2)
            form = next(p for p in placements(page) if p.xref == row[0])
            h, w = before.shape[:2]
            pl = replace(form, xref=src, width=w, height=h)
            filt = old.xref_get_key(src, "Filter")[1]
            if filt == "/DCTDecode":
                jpeg = Image.open(io.BytesIO(raw))
                mx = 8 * max(c[1] for c in jpeg.layer) if jpeg.layers > 1 else 8
                my = 8 * max(c[2] for c in jpeg.layer) if jpeg.layers > 1 else 8
                p = pl.pixel_rect_for(rect)
                grid = PixelRect(p.x0 // mx * mx, p.y0 // my * my,
                                 min(w, -(-p.x1 // mx) * mx), min(h, -(-p.y1 // my) * my))
                expansions.append(pl.page_rect_of(grid))
                delta[grid.y0:grid.y1, grid.x0:grid.x1] = False
                spill = int(delta.sum())
            else:
                yy, xx = np.nonzero(delta)
                m = pl.matrix
                cx = (xx + .5) * (m.a / w) + (yy + .5) * (m.c / h) + m.e
                cy = (xx + .5) * (m.b / w) + (yy + .5) * (m.d / h) + m.f
                hx = .5 * (abs(m.a / w) + abs(m.c / h))
                hy = .5 * (abs(m.b / w) + abs(m.d / h))
                spill = int(((cx - hx < rect.x0 - 1e-4) | (cx + hx > rect.x1 + 1e-4) |
                             (cy - hy < rect.y0 - 1e-4) | (cy + hy > rect.y1 + 1e-4)).sum())
            checked.append(dict(xref=src, source_filter=filt, output_filter=new.xref_get_key(dst, "Filter")[1],
                                source_bytes=len(raw), output_bytes=len(payload), outside_changed_px=spill))
    return checked, expansions


class Result(dict):
    def __init__(self, page: int | None):
        super().__init__(status="pass", page=page, failures=[])

    def check(self, condition: bool, module: str, message: str, *, page: int | None = None) -> None:
        if not condition:
            self["status"] = "fail"
            self["failures"].append({"module": module, "detail": message, "page": page or self["page"]})


class Probe:
    def __init__(self, src: Path, doc: pymupdf.Document, work: Path, out: Path):
        self.src, self.doc, self.work, self.out = src, doc, work, out

    def measure(self, result: Result, page: pymupdf.Page, edited: pymupdf.Page, rect: Rect,
                name: str, *, context: Rect | None = None, exact: bool = False) -> tuple[np.ndarray, np.ndarray]:
        before, after = render(page), render(edited)
        diff = delta(before, after)
        area = pixels(page, rect, diff)
        inside = diff[area]
        result["rect"] = list(rect)
        result["inside_changed_px"] = int((inside > 10).sum())
        outside = diff.copy()
        outside[area] = 0
        result["selection_outside_max"] = int(outside.max())
        result["selection_outside_changed_px"] = int(np.count_nonzero(outside))
        images, expansions = image_differences(page, edited, rect)
        result["images"] = images
        for record in images:
            result.check(record["outside_changed_px"] == 0, "image samples",
                         f"xref {record['xref']} changed {record['outside_changed_px']} exterior samples")
        if not exact:
            for allowed in expansions:
                outside[pixels(page, allowed, diff)] = 0
        limit = OUTSIDE_LIMIT
        result.update(outside_max=int(outside.max()), outside_mean=round(float(outside.mean()), 5),
                      outside_changed_px=int(np.count_nonzero(outside)), tolerance=limit,
                      outside_over_tolerance_px=int((outside > limit).sum()), whole_page_max=int(diff.max()))
        padded = rect + (-2, -2, 2, 2)
        outside[pixels(page, padded, diff)] = 0
        result["outside_2pt_max"] = int(outside.max())
        ctx = (context or rect) + (-12, -9, 12, 9)
        where = pixels(page, ctx, before)
        stem = f"{self.src.stem}-p{page.number + 1}-{name}"
        result["crops"] = {}
        for label, img in (("before", before), ("after", after)):
            filename = f"{stem}-{label}.png"
            Image.fromarray(img[where]).save(self.out / filename)
            result["crops"][label] = filename
        return before, after

    def outside_check(self, result: Result, module: str) -> None:
        if result["outside_2pt_max"] <= result["tolerance"]:
            module += " (raster selection edge / renderer sampling)"
        elif result["tolerance"]:
            module = "overlay.reencode_for_page (lossy image re-encoding)"
        result.check(result["outside_over_tolerance_px"] == 0, module,
                     f"outside max {result['outside_max']}, {result['outside_over_tolerance_px']} px "
                     f"> {result['tolerance']} (max beyond 2 pt {result['outside_2pt_max']})")

    def edited_text(self, result: Result, before: pymupdf.Page, after: pymupdf.Page, old: str,
                    new: str, target: Rect, new_area: Rect, module: str) -> None:
        old_before = len(local_hits(before, old, target))
        old_after = len(local_hits(after, old, target))
        added = len(local_hits(after, new, new_area)) - len(local_hits(before, new, new_area))
        result.update(old=old, new=new, old_before=old_before, old_after=old_after, new_hits_added=added)
        result.check(old_before > 0 and old_after == 0, module, f"old local hits {old_before} -> {old_after}")
        result.check(added == 1, module, f"new local search hit delta {added}, expected 1")

        # Match unchanged words by content AND location, even when the same year occurs twice.
        # Ignore tokenization changes (e.g. redaction merging two untouched words) by searching
        # for a missing word locally a second time.
        words_after: dict[str, list[Rect]] = {}
        for w in after.get_text("words"):
            words_after.setdefault(w[4], []).append(Rect(w[:4]))
        checked, lost = 0, []
        for w in before.get_text("words"):
            r = Rect(w[:4])
            if r.contains((target.tl + target.br) / 2) and old in w[4]:
                continue
            checked += 1
            area = r + (-0.5, -0.5, 0.5, 0.5)
            if not any(area.contains((hit.tl + hit.br) / 2) for hit in words_after.get(w[4], [])):
                if not local_hits(after, w[4], area):
                    lost.append({"text": w[4], "rect": list(r)})
        result.update(neighbours_checked=checked, neighbours_lost=lost)
        result.check(not lost, module, f"{len(lost)}/{checked} non-target words lost at original positions")

    def number(self, result: Result, sample: Sample, *, clone: bool) -> None:
        page = self.doc[result["page"] - 1]
        token = sample.digit_word
        rect = word_rect(page, token)
        if clone and self.src.stem in PRINT_NUMBERS:
            printed, token, bounds, new = PRINT_NUMBERS[self.src.stem]
            rect = Rect(bounds)
            result["printed_number"] = printed
        elif clone:
            number = max(re.findall(r"[0-9]+", token), key=len)
            rect = local_hits(page, number, rect)[0]
            token = number
            new = number[1:] + number[:1]
            if new == number:
                new = new[:-1] + str((int(new[-1]) + 1) % 10)
        else:
            new = "QZ87"
        name = "edit_printed" if clone else "swap"
        dst = self.work / f"{name}.pdf"
        if clone:
            info = clone_edit.edit_printed(str(self.src), str(dst), result["page"], rect, new, ocr=False)
            result.update({k: info[k] for k in ("cloned", "rendered", "cloned_count", "rendered_count",
                                                 "text_source", "route", "encoding", "overflow")})
            result.check(info["cloned_count"] + info["rendered_count"] == len(new), "clone_edit",
                         "replacement glyph count differs from requested length")
        else:
            with overlay.open_copy(str(self.src), str(dst)) as doc:
                overlay.swap_hidden_text(doc[page.number], rect, new)
                overlay.save_incremental(doc)
        result.check(prefix(self.src, dst), "overlay", "input revision lost")
        with pymupdf.open(dst) as edited:
            final = edited[page.number]
            module = "clone_edit / overlay" if clone else "overlay.swap_hidden_text"
            self.measure(result, page, final, rect, name, exact=not clone)
            self.edited_text(result, page, final, token, new, rect, rect, module)
            if clone:
                self.outside_check(result, module)
                result.check(result["inside_changed_px"] > 0, module, "no visible change inside number")
            else:
                result.check(result["whole_page_max"] == 0, module,
                             f"hidden swap changed page render, max {result['whole_page_max']}")

    def free_field(self, sample: Sample) -> tuple[fields.Field, Rect, str]:
        page = self.doc[sample.page - 1]
        ref = word_rect(page, sample.word) if sample.erase_word else Rect(PRINT_REGIONS[self.src.stem])
        img = render(page)
        area = pixels(page, ref, img)
        extent = vertical_extent(strokes(img[area]))
        # Click at the middle of the printed ink, as in the free-placement UI.
        y = ((area[0].start + sum(extent) / 2) / ZOOM if extent else (ref.y0 + ref.y1) / 2)
        f = fields.infer_style_at(self.doc, page.number, pymupdf.Point(sample.field_x, y), "row")
        f.rect[2] = min(f.rect[2], sample.field_x + sample.field_width)
        return f, ref, sample.printed or sample.word

    def free_fill(self, result: Result, sample: Sample) -> None:
        page = self.doc[sample.page - 1]
        f, ref, value = self.free_field(sample)
        rect, dst = Rect(f.rect), self.work / "fill.pdf"
        entry, = fill(str(self.src), str(dst), {f.id: value}, fields=[f])
        result.update(entry=entry, style=f.style, reference=list(ref), value=value)
        result.check(prefix(self.src, dst), "overlay", "input revision lost")
        with pymupdf.open(dst) as edited:
            final = edited[page.number]
            before, after = self.measure(result, page, final, rect, "fill", context=rect | ref)
            self.outside_check(result, "fill / overlay.reencode_for_page")
            added = len(local_hits(final, value, rect)) - len(local_hits(page, value, rect))
            result.update(new_hits_added=added)
            # OCR sizes can encode horizontal stretch. Retain nominal layout offsets
            # alongside the independent visible ink offsets, without grading against them.
            ocr_box = word_rect(page, sample.word)
            chars = [(sp["size"], ch[2][1]) for sp in page.get_texttrace() for ch in sp["chars"]
                     if ch[0] > 32 and ocr_box.contains((Rect(ch[3]).tl + Rect(ch[3]).br) / 2)]
            if chars and "size" in entry and "origin" in entry:
                size, baseline = np.median(chars, axis=0)
                result.update(ocr_size_pt=float(size), ocr_baseline_pt=float(baseline),
                              layout_size_minus_ocr_pt=round(entry["size"] - float(size), 3),
                              layout_baseline_minus_ocr_pt=round(entry["origin"][1] - float(baseline), 3))
            result.check(added == 1, "fill / overlay", f"new local search hit delta {added}, expected 1")
            rref, area = pixels(page, ref, before), pixels(page, rect, before)
            source = vertical_extent(strokes(before[rref]))
            # Only newly darkened pixels count toward the visible value.
            darkened = cv2.cvtColor(before[area], cv2.COLOR_RGB2GRAY).astype(int) - cv2.cvtColor(after[area], cv2.COLOR_RGB2GRAY)
            ink = vertical_extent(darkened > 25)
            result.check(ink is not None, "fill.write_raster", "zero new ink pixels >25 levels darker")
            if source is None or ink is None:
                result["style_measurement"] = "no measurable reference or new ink"
                result.check(source is not None, "sample", "no reference ink for style comparison")
                return
            height = (source[1] - source[0]) / ZOOM
            dh = (ink[1] - ink[0]) / ZOOM - height
            dy = (area[0].start + ink[1] - rref[0].start - source[1]) / ZOOM
            # Ink bottom is a baseline proxy. Matching reference/value letters keeps
            # ascenders and descenders comparable without trusting hidden OCR font sizes.
            htol, ytol = max(1.5, height * .25), max(1.5, height * .2)
            result.update(reference_ink_height_pt=height, ink_height_offset_pt=dh, ink_bottom_offset_pt=dy,
                          height_tolerance_pt=htol, bottom_tolerance_pt=ytol)
            result.check(abs(dh) <= htol and abs(dy) <= ytol, "fields.infer_style_at / fill.layout",
                         f"ink height offset {dh:+g} pt (limit {htol:g}), bottom {dy:+g} pt (limit {ytol:g})")

    def erase_fill(self, result: Result, sample: Sample) -> None:
        page = self.doc[sample.page - 1]
        old = sample.erase_word or sample.word
        target = word_rect(page, old)
        rect = Rect(PRINT_REGIONS[self.src.stem]) & page_box(page)
        result["ocr_rect"] = list(target)
        f = fields.Field("entry", sample.page, "free", list(rect),
                         style={"size_pt": min(12, .85 * target.height)})
        new = "3" if old != "3" else "7"
        erased, dst = self.work / "erase.pdf", self.work / "corrected.pdf"
        # The blank control exposes surviving old strokes even where new ink covers them.
        for path, value in ((erased, ""), (dst, new)):
            fill(str(self.src), str(path), {f.id: value}, fields=[f], erase={f.id})
            result.check(prefix(self.src, path), "overlay", f"{path.name} lost the original revision")
        with pymupdf.open(dst) as edited, pymupdf.open(erased) as control:
            final = edited[page.number]
            before, after = self.measure(result, page, final, rect, "erase_fill")
            blank = render(control[page.number])
            ctx = pixels(page, rect + (-12, -9, 12, 9), blank)
            name = f"{self.src.stem}-p{sample.page}-erase_fill-cleared.png"
            Image.fromarray(blank[ctx]).save(self.out / name)
            result["crops"]["cleared"] = name
            self.edited_text(result, page, final, old, new, target, rect, "fill / overlay.swap_hidden_text")
            self.outside_check(result, "fill / overlay.reencode_for_page")
            # A rule must continue beyond the selection. Measure its surviving dark
            # samples inside as well as the independently measured full-page outside.
            pad = pixels(page, rect + (-20, -20, 20, 20), before)
            mask = strokes(before[pad]).astype(np.uint8)
            area = pixels(page, rect, before)
            height, width = before[area].shape[:2]
            h = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, width + 16), np.uint8))
            v = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((height + 16, 1), np.uint8))
            y, x = area[0].start - pad[0].start, area[1].start - pad[1].start
            rules = (h | v)[y:y + height, x:x + width].astype(bool)
            old_ink = strokes(before[area]) & ~rules
            # Use the same paper/ink threshold in all three renders.
            gray = cv2.cvtColor(before[area], cv2.COLOR_RGB2GRAY)
            paper = np.percentile(gray, 85)
            cutoff = paper - max(18, (paper - np.percentile(gray, 2)) * .32)
            cleared = cv2.cvtColor(blank[area], cv2.COLOR_RGB2GRAY)
            corrected = cv2.cvtColor(after[area], cv2.COLOR_RGB2GRAY)
            residual = int((old_ink & (cleared < cutoff)).sum())
            rules &= gray < cutoff
            lost_rules = int((rules & (corrected >= cutoff)).sum())
            added = int((cleared.astype(int) - corrected > 25).sum())
            count = int(old_ink.sum())
            result.update(old_ink_px=count, remaining_old_ink_px=residual, rule_px=int(rules.sum()),
                          lost_rule_px=lost_rules, replacement_ink_px=added)
            result.check(count > 0 and residual <= .05 * count, "fill.write_raster / erase.erase_patch",
                         f"erase-only control retains {residual}/{count} old ink pixels (limit 5%)")
            result.check(lost_rules == 0, "erase / fill", f"{lost_rules}/{int(rules.sum())} rule pixels lost")
            result.check(added > 0, "fill.write_raster", "replacement has no new ink after erasure")

    def verify_policy(self, result: Result, sample: Sample) -> None:
        f, _, value = self.free_field(sample)
        rect = Rect(f.rect)
        pol = policy.Policy(fields=[policy.PolicyField(name=f.id, page=f.page, rect=f.rect)])
        issued, inside, outside = (self.work / f"{s}.pdf" for s in ("issued", "inside", "outside"))
        policy.embed(self.src, issued, pol)
        result.check(prefix(self.src, issued) and policy.read(issued) == pol, "policy.embed", "policy round trip failed")
        fill(str(issued), str(inside), {f.id: value}, fields=[f])
        page = self.doc[f.page - 1]
        mark = Rect(18, 18, 31, 30)
        if (mark + (-4, -4, 4, 4)).intersects(rect):
            mark += (0, 60, 0, 60)
        # Independent negative control, so a failed inside fill cannot satisfy this check.
        with overlay.open_copy(str(issued), str(outside)) as doc:
            doc[page.number].draw_rect(mark, color=(1, 0, 1), fill=(1, 0, 1))
            overlay.save_incremental(doc)
        result.update(allowed_rect=f.rect, outside_rect=list(mark))
        for label, path, region in (("inside", inside, rect), ("outside", outside, mark)):
            result.check(prefix(issued, path), "overlay", f"{label} lost issued revision")
            with pymupdf.open(path) as edited:
                metrics = Result(f.page)
                self.measure(metrics, page, edited[page.number], region, f"policy_{label}")
                result.check(metrics["inside_changed_px"] > 0, "fill" if label == "inside" else "probe",
                             f"{label} control did not visibly change")
            report = verify.verify(path)
            violations = report["violations"]
            result[label] = {"status": report["status"], "crops": metrics["crops"],
                             "changed_in_control_px": metrics["inside_changed_px"],
                             "violations": [{k: v for k, v in item.items() if k != "regions"} for item in violations]}
            if label == "inside":
                result.check(report["ok"], "verify / fill", f"inside returned {report['status']}: {result[label]['violations']}")
            else:
                localized = any(v["code"] == "outside_edit" and v.get("page") == f.page and
                                any(Rect(r["rect"]).intersects(mark) for r in v["regions"]) for v in violations)
                result.check(not report["ok"] and localized, "verify",
                             f"outside returned {report['status']}; localized outside_edit={localized}")


def inventory(doc: pymupdf.Document, sample: Sample | None) -> tuple[list[dict], Result]:
    pages, result = [], Result(None)
    for index in range(min(2, len(doc))):
        page = doc[index]
        log, images = page.get_bboxlog(), placements(page)
        spans = inspector.text_spans(page, log)
        words = page.get_text("words")
        counts = Counter(s.visibility for s in spans)
        visibility = {key: counts[key] for key in ("invisible", "under_image", "transparent", "visible")}
        # Identify OCR candidates independently of classify_region's result. This corpus
        # consists of scans; a painted image with extractable words warrants probing.
        has_layer = bool(images and words)
        params = {"plc": images, "bboxlog": log, "spans": spans}
        route = inspector.classify_region(doc, page, page_box(page), **params).route
        info = {"page": index + 1, "words": len(words), "has_layer": has_layer, "route": route,
                "visibility": visibility, "fonts": sorted({(f[3], f[2], f[5]) for f in page.get_fonts()}),
                "images": len(images), "tz_operators": len(re.findall(rb"\bTz\b", page.read_contents())),
                "digit_words": sum(any(c.isdecimal() for c in w[4]) for w in words), "targets": []}
        expected = inspector.SCAN_WITH_TEXT_LAYER if has_layer else inspector.SCAN_IMAGE_ONLY
        result.check(route == expected, "inspector.classify_region", f"page route {route}, expected {expected}", page=index + 1)
        if has_layer:
            result.check(any(s.text.strip() and s.visibility != "visible" for s in spans), "inspector.text_spans",
                         "extractable scan text, no hidden span", page=index + 1)
            tokens = []
            if sample and sample.page == index + 1:
                tokens.extend([sample.word, sample.erase_word or sample.word])
            if sample and (sample.digit_page or sample.page) == index + 1 and sample.digit_word:
                tokens.append(sample.digit_word)
            for token in dict.fromkeys(tokens or [words[0][4]]):
                r = word_rect(page, token)
                actual = inspector.classify_region(doc, page, r, **params).route
                info["targets"].append({"word": token, "rect": list(r), "route": actual})
                result.check(actual == expected, "inspector.classify_region",
                             f"{token!r} route {actual}, expected {expected}", page=index + 1)
        pages.append(info)
    return pages, result


STEPS = ("inspect", "swap", "fill", "erase_fill", "edit_printed", "policy")


def evaluate(src: Path, out: Path, selected: set[str]) -> dict:
    record = {"id": src.stem, "steps": {}}
    sample = SAMPLES.get(src.stem)
    with pymupdf.open(src) as doc, tempfile.TemporaryDirectory() as tmp:
        meta = doc.metadata or {}
        metadata = " ".join(meta.get(k) or "" for k in ("creator", "producer")) + " " + doc.get_xml_metadata()
        engine = re.search(r"(?:Acrobat Capture|Adobe Paper Capture|Pdf\.Capture(?: version)?|"
                           r"ABBYY FineReader|OCRmyPDF|Tesseract)(?: [\d.]+)?", metadata, re.I)
        pages, inspection = inventory(doc, sample)
        record.update(producer=meta.get("producer"), creator=meta.get("creator"), pages=pages,
                      ocr_engine=engine[0] if engine else None, total_pages=len(doc))
        record["steps"]["inspect"] = inspection
        if not any(p["has_layer"] for p in pages):
            record["scope"] = "no OCR layer in first two pages"
            return record
        if sample is None:
            raise ValueError("OCR found but no original-page sample defined")
        if src.stem in PRINT_NUMBERS:
            printed, ocr_token, _, _ = PRINT_NUMBERS[src.stem]
            record["source_note"] = f"Printed number {printed!r} is transcribed as {ocr_token!r} in the source OCR."
        if src.stem == "oth-ia-05":
            record["source_note"] = "Only OCR token covers part of a faint printer credit; transcription is inaccurate."
        probe = Probe(src, doc, Path(tmp), out)
        for step in STEPS[1:]:
            if step not in selected:
                continue
            numeric = step in ("swap", "edit_printed")
            pno = (sample.digit_page or sample.page) if numeric else sample.page
            result = Result(pno)
            record["steps"][step] = result
            if numeric and not sample.digit_word:
                if any(p["digit_words"] for p in pages):
                    result.check(False, "probe", "OCR contains digits but sample has no number")
                else:
                    result.update(status="skip", reason="no searchable digit in first two pages")
                continue
            try:
                if numeric:
                    probe.number(result, sample, clone=step == "edit_printed")
                elif step == "fill":
                    probe.free_fill(result, sample)
                elif step == "erase_fill":
                    probe.erase_fill(result, sample)
                else:
                    probe.verify_policy(result, sample)
            except Exception as exc:
                frames = traceback.extract_tb(exc.__traceback__)
                owner = next((Path(f.filename).stem + "." + f.name for f in reversed(frames)
                              if "/pdf_patch/" in f.filename), "probe." + frames[-1].name)
                result.check(False, owner, f"{type(exc).__name__}: {exc}")
    return record


def summarize(cases: list[dict]) -> dict:
    """Collect every failed check without losing per-probe evidence."""
    failures = []
    counts = {step: Counter() for step in STEPS}
    for case in cases:
        for step, result in case["steps"].items():
            counts[step][result["status"]] += 1
            for failure in result.get("failures", []):
                failures.append({"id": case["id"], "step": step, "page": result.get("page"), **failure})
    return {
        "render_dpi": ZOOM * 72,
        "outside_tolerance": OUTSIDE_LIMIT,
        "pymupdf": pymupdf.VersionBind,
        "files": cases,
        "counts": counts,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="manifest ID (repeatable)")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "real_ocr")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS,
                        help="run selected probes; inventory always runs")
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.error("use python -I when opening the raw corpus")
    entries = json.loads((ROOT / "corpus/manifest.json").read_text())
    files = {row["id"]: ROOT / row["path"] for row in entries if any(fnmatch.fnmatchcase(row["id"], p) for p in PATTERNS)}
    if args.case and set(args.case) - files.keys():
        parser.error(f"unknown corpus ID: {sorted(set(args.case) - files.keys())}")
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    columns = " ".join(f"{step:12s}" for step in STEPS)
    print(f"{'document':17s} {'OCR pages':10s} {columns}  cloned/rendered  ink height/bottom Δpt", flush=True)
    for name in sorted(args.case or files):
        try:
            item = evaluate(files[name], args.out, set(args.steps))
        except Exception as exc:
            item = {"id": name, "pages": [], "steps": {"inspect": {"status": "fail", "failures": [
                {"module": "inventory", "detail": f"{type(exc).__name__}: {exc}"}]}}}
        cases.append(item)
        pages = ",".join(str(p["page"]) for p in item["pages"] if p["has_layer"])
        outcomes = item["steps"]
        statuses = " ".join(f"{outcomes.get(step, {}).get('status', '—'):12s}" for step in STEPS)
        printed, filled = outcomes.get("edit_printed", {}), outcomes.get("fill", {})
        glyphs = f"{printed['cloned_count']}/{printed['rendered_count']}" if "cloned_count" in printed else "—"
        offsets = (f"{filled['ink_height_offset_pt']:+g}/{filled['ink_bottom_offset_pt']:+g}"
                   if "ink_height_offset_pt" in filled else "—")
        print(f"{name:17s} {pages or '—':10s} {statuses}  {glyphs:15s}  {offsets}", flush=True)
    report = summarize(cases)
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(report['failures'])} failed checks. Full metrics and crops in {args.out}", flush=True)


if __name__ == "__main__":
    main()
