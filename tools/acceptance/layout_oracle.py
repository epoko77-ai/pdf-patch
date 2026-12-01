"""Independent geometry and ink measurements for acceptance items 12–14."""

from __future__ import annotations

import re
from collections.abc import Iterable
from statistics import median

import cv2
import numpy as np
import pymupdf as pdf


PARAGRAPH_TEXT = (
    "안내 창구에서 신청서와 증빙 서류를 함께 받습니다. 담당자는 창구에 제출한 원본의 서명과 연락처를 차례로 확인합니다. "
    "접수 번호를 받은 신청인에게는 처리 일정과 최종 심사 결과를 우편으로 안내합니다."
)
PAGE_EDITS = [
    ("개편합니다.", "개편합니다. 신청인은 새 안내 자료에서 접수 일정과 변경 내용을 확인할 수 있습니다."),
    ("홍길동", "김민수"),
    ("주무관.", "주무관. 문의하실 때에는 접수 번호를 함께 알려 주시기 바랍니다."),
]
SCAN_WORDS = [("접수", (41, 69, 74, 91)), ("서류", (79, 69, 112, 91)), ("확인", (118, 69, 151, 91))]
SCAN_BAND = (40, 67, 330, 93)
SCAN_NEW = "접수신청서"


def normalized(text: str) -> str:
    return " ".join(text.split())


def text_blocks(page: pdf.Page) -> list[dict]:
    blocks = page.get_text("dict", flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)["blocks"]
    return sorted((b for b in blocks if b["type"] == 0), key=lambda b: (b["bbox"][1], b["bbox"][0]))


def source_text(block: dict) -> str:
    return "\n".join("".join(s["text"] for s in line["spans"]) for line in block["lines"])


def edit_spec(page: pdf.Page, item: int) -> dict:
    """Get expected text from the pristine fixture. Never infer it from the edited PDF."""
    if item == 14:
        if page.get_text("words") or len(page.get_image_info()) != 1:
            raise ValueError("item 14 requires the image-only scan-line fixture")
        return {"rect": SCAN_WORDS[0][1], "region": SCAN_BAND, "old": SCAN_WORDS[0][0], "new": SCAN_NEW}
    blocks = text_blocks(page)
    original = [source_text(b) for b in blocks]
    expected = original.copy()
    if item == 12:
        if len(blocks) != 2 or len(blocks[0]["lines"]) < 2:
            raise ValueError("expected a multi-line paragraph before the ruled cell")
        expected[0] = PARAGRAPH_TEXT
        first, *_, last = page.get_text("words", clip=pdf.Rect(blocks[0]["bbox"]) + (-1, -1, 1, 1))
        return {"original": original, "expected": expected, "prefill": original[0], "new": expected[0],
                "first": first[:4], "last": last[:4], "region": (40, 70, 330, 176)}
    if item != 13 or len(blocks) != 5:
        raise ValueError("expected the title and four paragraphs of the plain document")
    for old, new in PAGE_EDITS:
        if sum(t.count(old) for t in original) != 1:
            raise ValueError(f"expected one occurrence of {old!r} on the plain page")
        expected = [t.replace(old, new) for t in expected]
    return {"original": original, "expected": expected, "prefill": "\n\n".join(original), "edits": PAGE_EDITS,
            "region": list(pdf.Rect(blocks[1]["bbox"]) | pdf.Rect(blocks[-1]["bbox"]))}


def paragraph_rows(words: Iterable[tuple], line_tolerance: float = 1.5) -> list[list[tuple]]:
    """Group physical rows without relying on block IDs or stream order after an edit."""
    result = []
    for w in sorted(words, key=lambda w: (w[1] + w[3]) / 2):
        if not result or abs((w[1] + w[3] - result[-1][0][1] - result[-1][0][3]) / 2) > line_tolerance:
            result.append([])
        result[-1].append(w)
    return [sorted(row, key=lambda w: w[0]) for row in result]


def block_box(words: list[tuple]) -> pdf.Rect:
    box = pdf.Rect()
    for word in words:
        box |= pdf.Rect(word[:4])
    return box


def font_name(name: str) -> str:
    return re.sub(r"^[A-Z]{6}\+|[- ]?Regular$", "", name)


def compare_native(before: pdf.Page, after: pdf.Page, item: int, scale: int) -> tuple[list, dict, list[str]]:
    """Check complete readback, physical layout and original typography per block."""
    spec = edit_spec(before, item)
    expected = normalized(" ".join(spec["expected"]))
    readback = normalized(after.get_text())
    physical = [w for row in paragraph_rows(after.get_text("words")) for w in row]
    stats = {"readback": readback, "blocks": []}
    errors = []
    if readback != expected:
        errors.append("PDF text readback differs after whitespace normalization")
    if [w[4] for w in physical] != expected.split():
        return [], stats, errors + ["word boxes contain missing, extra or out-of-order text"]

    source = text_blocks(before)
    original_words = before.get_text("words")
    spans = {(b["number"], i): line["spans"] for b in text_blocks(after)
             for i, line in enumerate(b["lines"])}
    # The source plain document has a 10.56 pt baseline interval for an 11 pt
    # font. Its metric boxes intrude by 0.44 pt even though the ink is separate.
    source_leads = [b["lines"][1]["spans"][0]["origin"][1] - b["lines"][0]["spans"][0]["origin"][1]
                    for b in source if len(b["lines"]) > 1]
    leading = median(source_leads)
    stats["source_leading_pt"] = leading
    areas, cursor, growth = [], 0, 0.
    previous_bottom = 0.
    for i, (b, old, new) in enumerate(zip(source, spec["original"], spec["expected"])):
        count = len(new.split())
        group = physical[cursor:cursor + count]
        cursor += count
        original_box, box = pdf.Rect(b["bbox"]), block_box(group)
        src_span = b["lines"][0]["spans"][0]
        em_height = pdf.Rect(src_span["bbox"]).height
        block_rows = paragraph_rows(group)
        dy = box.y0 - original_box.y0
        info = {"source": list(original_box), "output": list(box), "dy_pt": round(dy, 3),
                "rows": len(block_rows), "text_changed": old != new}
        stats["blocks"].append(info)
        if item == 12 and i == 1:
            if any(abs(x - y) > .01 for x, y in zip(box, original_box)):
                errors.append("the ruled cell moved")
        else:
            right = spec["region"][2] if item == 12 else before.rect.width - original_box.x0
            bottom = spec["region"][3] if item == 12 else before.rect.height
            if (abs(box.x0 - original_box.x0) > .5 or box.x1 > right + .5 or box.y1 > bottom
                    or dy < -.5 or dy > growth + .5):
                errors.append(f"block {i + 1} left its column or moved beyond preceding text growth")
            if old != new or abs(dy) > .01:
                # Only old/new extents of edited or legitimately displaced blocks.
                # NanumMyeongjo's hinted ink extends one device sample above
                # its extracted metric box on the plain-document fixture.
                fringe = 1 / scale
                for extent in (original_box, box):
                    areas.append(extent + (-fringe, -fringe, fringe, fringe))
            if old == new:
                prior = [w for w in original_words if w[5] == b["number"]]
                if any(abs(x - y) > .05 for a, z in zip(prior, group)
                       for x, y in zip(pdf.Rect(a[:4]) + (0, dy, 0, dy), z[:4])):
                    errors.append(f"block {i + 1} was distorted during displacement")
        if box.y0 < previous_bottom - .01:
            errors.append(f"block {i + 1} overlaps the preceding block")
        previous_bottom = box.y1
        growth += max(0., box.height - original_box.height)
        tops = [min(w[1] for w in row) for row in block_rows]
        distances = [y - x for x, y in zip(tops, tops[1:])]
        info["leading_pt"] = [round(v, 3) for v in distances]
        if any(abs(v - leading) > .5 for v in distances):
            errors.append(f"block {i + 1} changed line leading")
        # Compare vertical em height: horizontal condensation can change the
        # scalar 'size' returned by MuPDF without changing the painted height.
        bad_style = False
        for j, w in enumerate(group):
            rect = pdf.Rect(w[:4])
            hits = [s for s in spans[w[5], w[6]] if (pdf.Rect(s["bbox"]) & rect).width > .01]
            if not hits or any(s["alpha"] != src_span["alpha"] or s["color"] != src_span["color"]
                               or not s["char_flags"] & (8 | 16)
                               or font_name(s["font"]) != font_name(src_span["font"])
                               or abs(pdf.Rect(s["bbox"]).height - em_height) > .5 for s in hits):
                bad_style = True
            for other in group[:j]:
                overlap = rect & pdf.Rect(other[:4])
                same_line = abs(w[1] - other[1]) < 1.5
                slack = .01 if same_line else max(0., em_height - leading) + .01
                if overlap.width > .01 and overlap.height > slack:
                    errors.append(f"overlapping words {other[4]!r} and {w[4]!r}")
        if bad_style:
            errors.append(f"block {i + 1} changed font, vertical size or visibility")
    return areas, stats, errors


def compare_scan(after: pdf.Page, a: np.ndarray, b: np.ndarray, scale: int) -> tuple[list, dict, list[str]]:
    """Locate each unchanged suffix by its source ink, independently of the OCR boxes."""
    left, top, right, bottom = (v * scale for v in SCAN_BAND)
    src = (a.mean(axis=2) < 170).astype(np.uint8)
    dst = (b.mean(axis=2) < 170).astype(np.uint8)
    band = dst[top:bottom, left:right]
    errors, shifts = [], []
    remaining = band.copy()
    last_right = left
    first_suffix = None
    for word, (x0, y0, x1, y1) in SCAN_WORDS[1:]:
        crop = src[y0 * scale:y1 * scale, x0 * scale:x1 * scale]
        x, y, width, height = cv2.boundingRect(crop)
        glyphs = crop[y:y + height, x:x + width]
        if not glyphs.size:
            raise ValueError(f"empty source ink for {word}")
        scores = cv2.matchTemplate(band, glyphs, cv2.TM_CCOEFF_NORMED)
        _, score, _, (col, row) = cv2.minMaxLoc(scores)
        dx, dy = left + col - (x0 * scale + x), top + row - (y0 * scale + y)
        shifts.append({"word": word, "dx_px": dx, "dy_px": dy, "correlation": round(score, 4)})
        if score < .90 or dx < 2 or abs(dy) > 1:
            errors.append(f"{word}: suffix ink missing, stationary or off baseline")
        # A second disjoint match is a copy left behind by a partial move.
        scores[:, max(0, col - width + 1):col + width] = -1
        if scores.max() >= .90:
            errors.append(f"{word}: duplicate suffix ink")
        if left + col <= last_right:
            errors.append(f"{word}: shifted ink overlaps the preceding word")
        if first_suffix is None:
            first_suffix = col
        last_right = left + col + width - 1
        remaining[max(0, row - 1):row + height + 1, max(0, col - 1):col + width + 1] = 0

    # Only the edited word needs a new OCR entry on this originally layerless
    # page. If the writer also supplies boxes for neighbours, verify those too.
    words = [w for w in after.get_text("words") if pdf.Rect(SCAN_BAND).intersects(pdf.Rect(w[:4]))]
    texts = [w[4] for w in words]
    suffixes = [word for word, _ in SCAN_WORDS[1:] if word in texts]
    if texts != [SCAN_NEW, *suffixes]:
        errors.append("OCR layer does not read back the replacement at the edited word")
    for first, second in zip(words, words[1:]):
        if second[0] < first[2] - .01:
            errors.append("OCR word boxes overlap or are out of order")
    ink_x, ink_y, ink_w, ink_h = cv2.boundingRect(remaining)
    old_x0, old_y0, old_x1, old_y1 = SCAN_WORDS[0][1]
    old = src[old_y0 * scale:old_y1 * scale, old_x0 * scale:old_x1 * scale]
    ox, oy, ow, oh = cv2.boundingRect(old)
    if (ink_x + ink_w >= first_suffix or ink_w <= ow + scale or not ink_h
            or abs(left + ink_x - (old_x0 * scale + ox)) > 3 * scale
            or abs(top + ink_y + ink_h - (old_y0 * scale + oy + oh)) > 2 * scale):
        errors.append("replacement ink is missing, overlaps the suffix or left the baseline")
    for w in words:
        if w[4] == SCAN_NEW:
            ink_box = pdf.Rect(left + ink_x, top + ink_y, left + ink_x + ink_w, top + ink_y + ink_h)
            ink_box = ink_box / pdf.Matrix(scale, scale)
            if w[2] * scale > left + first_suffix + 1 or band[:, max(0, first_suffix - 1)].any():
                errors.append("replacement overlaps the first shifted word")
        else:
            match = next((s for s in shifts if s["word"] == w[4]), None)
            if not match:
                continue
            source_box = pdf.Rect(dict(SCAN_WORDS)[w[4]])
            dx = match["dx_px"] / scale
            ink_box = source_box + (dx, 0, dx, 0)
        word_box = pdf.Rect(w[:4])
        overlap = word_box & ink_box
        # The standard hidden font can have much taller ascender/descender
        # metrics than the painted Hangul. Its centre and width locate the hit.
        if (overlap.width < .70 * max(ink_box.width, word_box.width)
                or not ink_box.y0 - 1 <= (word_box.y0 + word_box.y1) / 2 <= ink_box.y1 + 1):
            errors.append(f"{w[4]}: OCR box is detached from its ink")
    if any(s["type"] in (0, 1) and s["opacity"] and pdf.Rect(s["bbox"]).intersects(pdf.Rect(SCAN_BAND))
           for s in after.get_texttrace()):
        errors.append("visible text drawn over the image-only scan")
    area = pdf.Rect(SCAN_BAND)
    area.x1 = max(SCAN_WORDS[-1][1][2], min(right, last_right + 2) / scale)
    return [area], {"shifts": shifts, "ocr": [w[:5] for w in words]}, errors
