"""Korean DB detection and CTC recognition via the worker's single-thread ORT sessions."""
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path

import cv2
import js as _js
import numpy as np
import pymupdf
from js import run_ocr_model

from pdf_patch import ocr
from pdf_patch.geometry import page_box, rect_from_displayed

_REGION_MAX_RENDER = 768
_REGION_DET_LIMIT = 512
_REGION_LOW_DET_LIMIT = 370
_FULL_DET_LIMIT = 1280
_REGION_MAX_BOXES = 12
_REGION_MAX_REC_W = 1024
_CACHE_MAX = 8
_PARTIAL_MAX = 2
_CACHE: OrderedDict[tuple, list[tuple]] = OrderedDict()
_PARTIAL_CACHE: OrderedDict[tuple, dict] = OrderedDict()


class OCRPreempted(BaseException):
    """Raised when background page OCR yields to an interactive worker request."""


def _is_background() -> bool:
    fn = getattr(_js, "ocr_is_background", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001
            return False
    return False


def _should_preempt() -> bool:
    fn = getattr(_js, "ocr_should_preempt", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001
            return False
    return False


async def _yield_turn() -> None:
    """Yield one macrotask turn so worker onmessage can enqueue interactive requests."""
    fn = getattr(_js, "yield_worker_turn", None)
    if callable(fn):
        try:
            await fn()
        except Exception:  # noqa: BLE001
            pass


def _emit_progress(stage: str, done: int = 0, total: int = 0) -> None:
    fn = getattr(_js, "report_ocr_progress", None)
    if callable(fn):
        try:
            fn(stage, int(done), int(total))
        except Exception:  # noqa: BLE001
            pass


def _corners(rect):
    points = cv2.boxPoints(rect)
    tl, bl = sorted(sorted(points, key=lambda p: p[0])[:2], key=lambda p: p[1])
    tr, br = sorted(sorted(points, key=lambda p: p[0])[2:], key=lambda p: p[1])
    return np.float32([tl, tr, br, bl])


def _boxes(prob, width, height):
    bitmap = cv2.dilate(np.uint8(prob > .3), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    scale = [width / prob.shape[1], height / prob.shape[0]]
    boxes = []
    for contour in contours[:1000]:
        center, (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < 3:
            continue
        points = _corners((center, (w, h), angle))
        lo = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
        hi = np.minimum(prob.shape[::-1], np.ceil(points.max(axis=0)).astype(int) + 1)
        patch = prob[lo[1]:hi[1], lo[0]:hi[0]]
        mask = np.zeros(patch.shape, np.uint8)
        cv2.fillPoly(mask, [(points - lo).astype(np.int32)], 1)
        if cv2.mean(patch, mask)[0] < .5:
            continue
        # Bounding rectangle of the DB round offset. Avoid Clipper's integer rounding.
        grow = 1.5 * w * h / (2 * (w + h))
        if min(w, h) + 2 * grow < 5:
            continue
        quad = _corners((center, (w + 2 * grow, h + 2 * grow), angle))
        quad = np.float32(np.clip(np.rint(quad * scale), [0, 0], [width-1, height-1]))
        if min(np.linalg.norm(quad[0] - quad[k]) for k in (1, 3)) >= 4:
            boxes.append(quad)
    return boxes


def _crop(img, q):
    w = int(max(np.linalg.norm(q[0]-q[1]), np.linalg.norm(q[2]-q[3])))
    h = int(max(np.linalg.norm(q[0]-q[3]), np.linalg.norm(q[1]-q[2])))
    dest = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    cropped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dest), (w, h),
                                  flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.rot90(cropped) if h >= 1.5*w else cropped


def _paper_border_color(img):
    """Estimate local background tone along image borders (polarity-agnostic)."""
    if img is None or not img.size:
        return (255, 255, 255)
    samples = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]], axis=0)
    vals = np.median(samples, axis=0)
    if np.ndim(vals) == 0:
        v = int(vals)
        return (v, v, v)
    return tuple(int(v) for v in vals)


def _char_items_from_spans(quad, spans, total_steps, valid_steps):
    """Convert CTC character step spans into RapidOCR-style `(char, score, quad)` items.

    CTC decoding emits narrow 1-step spikes around each character's peak activation,
    leaving empty blank steps between adjacent characters. Expand narrow spikes
    symmetrically using the local inter-character step pitch (clamped at midpoints
    between neighbors) so adjacent Hangul/Latin letters touch while genuine word
    spaces remain distinct gaps.
    """
    if not spans or total_steps <= 0 or valid_steps <= 0:
        return None
    lx0, ly0, lx1, ly1 = ocr._quad_bbox(quad)
    lw, lh = max(1.0, lx1 - lx0), max(1.0, ly1 - ly0)
    vertical = lh >= 1.5 * lw
    denom = float(max(1, valid_steps))
    entries = []
    had_space = False
    for entry in spans:
        if not isinstance(entry, (list, tuple)) or len(entry) < 4:
            continue
        token, score, s0, s1 = entry[0], float(entry[1]), float(entry[2]), float(entry[3])
        if not token:
            continue
        token_str = str(token)
        if not token_str.strip():
            had_space = True
            continue
        f0 = max(0.0, min(1.0, s0 / denom))
        f1 = max(f0 + 1.0 / denom, min(1.0, s1 / denom))
        chars = [c for c in token_str if not c.isspace()]
        if not chars:
            had_space = True
            continue
        n = len(chars)
        for idx, ch in enumerate(chars):
            u0 = f0 + (f1 - f0) * (idx / n)
            u1 = f0 + (f1 - f0) * ((idx + 1) / n)
            entries.append((ch, score, u0, u1, had_space and idx == 0))
        had_space = False

    if not entries:
        return None

    mids = [0.5 * (e[2] + e[3]) for e in entries]
    raw_widths = [e[3] - e[2] for e in entries]
    est_pitch = min(1.0, (lw / lh) if vertical else (lh / lw))
    adj_diffs = [mids[i] - mids[i - 1] for i in range(1, len(entries)) if not entries[i][4] and mids[i] > mids[i - 1]]
    if len(entries) >= 2 and float(np.median(raw_widths)) < 0.65 * est_pitch:
        if adj_diffs:
            pitch = min(float(np.percentile(adj_diffs, 40)), 1.15 * est_pitch)
        else:
            pitch = min(1.0, est_pitch)
        hw = 0.5 * max(pitch, 1.0 / denom)
    else:
        hw = 0.0

    items = []
    n_ent = len(entries)
    for i, (ch, score, f0, f1, _) in enumerate(entries):
        if hw > 0.0:
            mid = mids[i]
            u0 = min(f0, mid - hw)
            u1 = max(f1, mid + hw)
            left_lim = 0.5 * (mids[i - 1] + mid) if i > 0 else 0.0
            right_lim = 0.5 * (mid + mids[i + 1]) if i + 1 < n_ent else 1.0
            u0 = max(0.0, left_lim, u0)
            u1 = min(1.0, right_lim, u1)
            if u1 <= u0:
                u1 = min(1.0, u0 + 0.5 / denom)
        elif n_ent == 1 and (f1 - f0) < 0.5 * est_pitch:
            # Single-character line: expand around its spike up to expected glyph width.
            half = 0.5 * min(1.0, est_pitch)
            u0 = max(0.0, min(f0, mids[0] - half))
            u1 = min(1.0, max(f1, mids[0] + half))
        else:
            u0, u1 = f0, f1
        if vertical:
            # np.rot90 rotates CCW: left-to-right in rotated crop is top-to-bottom on page.
            cy0 = ly0 + lh * u0
            cy1 = ly0 + lh * u1
            cquad = [[lx0, cy0], [lx1, cy0], [lx1, cy1], [lx0, cy1]]
        else:
            cx0 = lx0 + lw * u0
            cx1 = lx0 + lw * u1
            cquad = [[cx0, ly0], [cx1, ly0], [cx1, ly1], [cx0, ly1]]
        items.append((ch, score, cquad))
    return items or None


def _cache_key(page, dpi, confidence, region):
    doc = getattr(page, "parent", None)
    if doc is None or getattr(doc, "is_dirty", False):
        return None
    raw = getattr(doc, "stream", None)
    if raw is None:
        name = getattr(doc, "name", "") or ""
        if not name:
            return None
        try:
            raw = Path(name).read_bytes()
        except OSError:
            return None
    if not isinstance(raw, (bytes, bytearray, memoryview)) or not raw:
        return None
    digest = hashlib.blake2b(raw, digest_size=16).digest()
    return (digest, len(raw), int(page.number), int(page.rotation), int(dpi), bool(confidence), bool(region))


async def recognize(page, dpi=200, *, confidence=False, region=False):
    key = _cache_key(page, dpi, confidence, region)
    if key is not None and key in _CACHE:
        _CACHE.move_to_end(key)
        return list(_CACHE[key])

    if not region:
        await _yield_turn()
        if _should_preempt():
            raise OCRPreempted("preempted before detection")

    partial = _PARTIAL_CACHE.pop(key, None) if (key is not None and not region) else None
    if partial is not None:
        img = partial["img"]
        left = partial["left"]
        top = partial["top"]
        pad = partial["pad"]
        scale = partial["scale"]
        boxes = partial["boxes"]
        crops = partial["crops"]
        order = partial["order"]
        texts = partial["texts"]
        start_at = partial["next_start"]
    else:
        max_render = _REGION_MAX_RENDER if region else 2048
        det_limit = _REGION_DET_LIMIT if region else _FULL_DET_LIMIT
        scale = min(dpi / 72, max_render / max(page.rect.width, page.rect.height, 1))
        if region:
            scale = max(scale, min(dpi / 72, 1.5))
        if region or not _is_background():
            _emit_progress("detect", 0, 1)
        img, left, top = ocr._page_image(page, scale)
        height, width = img.shape[:2]
        pad = 0
        if height <= 30 or width > 8 * height:
            pad = abs(max(width // 8, 30) * 2 - height) // 2
            img = cv2.copyMakeBorder(img, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=_paper_border_color(img))
        height, width = img.shape[:2]
        ratio = min(1, det_limit / max(height, width))
        w, h = (max(32, round(int(v * ratio) / 32) * 32) for v in (width, height))
        interp = cv2.INTER_AREA if (w < width or h < height) else cv2.INTER_LINEAR
        resized = cv2.resize(img, (w, h), interpolation=interp).astype(np.float32) * np.float32(1/255)
        tensor = np.ascontiguousarray(((resized - .5) / .5).transpose(2, 0, 1)[None])
        output = await run_ocr_model("detector", tensor)
        prob = np.frombuffer(output.to_py(), np.float32).reshape(h, w)
        boxes = _boxes(prob, width, height)
        if region:
            cx, cy = 0.5 * width, 0.5 * height
            tol_c = max(6.0, 0.03 * min(width, height))
            has_center = any(
                (float(q[:, 0].min()) - tol_c <= cx <= float(q[:, 0].max()) + tol_c
                 and float(q[:, 1].min()) - tol_c <= cy <= float(q[:, 1].max()) + tol_c)
                for q in boxes
            )
            max_dim_pt = max(page.rect.width, page.rect.height, 1.0)
            low_scale = min(scale * 0.60, float(_REGION_LOW_DET_LIMIT) / max_dim_pt)
            if not has_center and low_scale >= 0.9 and low_scale < scale * 0.85:
                sub_chk = img[pad:height-pad if pad else height]
                if sub_chk.size and ocr._fallback_ink_mask(sub_chk) is not None:
                    img_lo, left_lo, top_lo = ocr._page_image(page, low_scale)
                    h_lo, w_lo = img_lo.shape[:2]
                    pad_lo = 0
                    if h_lo <= 30 or w_lo > 8 * h_lo:
                        pad_lo = abs(max(w_lo // 8, 30) * 2 - h_lo) // 2
                        img_lo = cv2.copyMakeBorder(
                            img_lo, pad_lo, pad_lo, 0, 0, cv2.BORDER_CONSTANT, value=_paper_border_color(img_lo),
                        )
                    h_lo, w_lo = img_lo.shape[:2]
                    wl, hl = (max(32, round(v / 32) * 32) for v in (w_lo, h_lo))
                    interp_lo = cv2.INTER_AREA if (wl < w_lo or hl < h_lo) else cv2.INTER_LINEAR
                    res_lo = cv2.resize(img_lo, (wl, hl), interpolation=interp_lo).astype(np.float32) * np.float32(1/255)
                    ten_lo = np.ascontiguousarray(((res_lo - .5) / .5).transpose(2, 0, 1)[None])
                    out_lo = await run_ocr_model("detector", ten_lo)
                    prob_lo = np.frombuffer(out_lo.to_py(), np.float32).reshape(hl, wl)
                    existing_rects = [
                        pymupdf.Rect(float(q[:, 0].min()), float(q[:, 1].min()),
                                     float(q[:, 0].max()), float(q[:, 1].max()))
                        for q in boxes
                    ]
                    for q_lo in _boxes(prob_lo, w_lo, h_lo):
                        q_hi = np.empty_like(q_lo, dtype=np.float32)
                        q_hi[:, 0] = np.clip(((q_lo[:, 0] + left_lo) / low_scale) * scale - left, 0.0, width - 1.0)
                        q_hi[:, 1] = np.clip(((q_lo[:, 1] - pad_lo + top_lo) / low_scale) * scale - top + pad, 0.0, height - 1.0)
                        rl = pymupdf.Rect(float(q_hi[:, 0].min()), float(q_hi[:, 1].min()),
                                          float(q_hi[:, 0].max()), float(q_hi[:, 1].max()))
                        if any(abs(rl & er) > 0.35 * max(abs(rl), 1e-6) for er in existing_rects):
                            continue
                        boxes.append(q_hi)
                        existing_rects.append(rl)
        if not region and dpi >= 180 and 0 < len(boxes) <= 2:
            # Sparse cover pages (e.g. a single giant >36 pt display word at 200 dpi) can miss
            # medium 12-34 pt body/cover lettering until retried at ~144 dpi (matching ocr.py).
            has_body = any(
                4.0 <= ((float(q[:, 1].max()) - float(q[:, 1].min())) / scale) <= 36.0
                and (float(q[:, 0].max()) - float(q[:, 0].min())) >= 0.25 * (float(q[:, 1].max()) - float(q[:, 1].min()))
                for q in boxes
            )
            low_scale = min(scale * 0.72, 144.0 / 72.0)
            if not has_body and low_scale < scale - 0.15 and low_scale >= 1.0:
                img_lo, left_lo, top_lo = ocr._page_image(page, low_scale)
                h_lo, w_lo = img_lo.shape[:2]
                pad_lo = 0
                if h_lo <= 30 or w_lo > 8 * h_lo:
                    pad_lo = abs(max(w_lo // 8, 30) * 2 - h_lo) // 2
                    img_lo = cv2.copyMakeBorder(
                        img_lo, pad_lo, pad_lo, 0, 0, cv2.BORDER_CONSTANT, value=_paper_border_color(img_lo),
                    )
                h_lo, w_lo = img_lo.shape[:2]
                ratio_lo = min(1, _FULL_DET_LIMIT / max(h_lo, w_lo))
                wl, hl = (max(32, round(int(v * ratio_lo) / 32) * 32) for v in (w_lo, h_lo))
                interp_lo = cv2.INTER_AREA if (wl < w_lo or hl < h_lo) else cv2.INTER_LINEAR
                res_lo = cv2.resize(img_lo, (wl, hl), interpolation=interp_lo).astype(np.float32) * np.float32(1/255)
                ten_lo = np.ascontiguousarray(((res_lo - .5) / .5).transpose(2, 0, 1)[None])
                out_lo = await run_ocr_model("detector", ten_lo)
                prob_lo = np.frombuffer(out_lo.to_py(), np.float32).reshape(hl, wl)
                existing_rects = [
                    pymupdf.Rect(float(q[:, 0].min()), float(q[:, 1].min()),
                                 float(q[:, 0].max()), float(q[:, 1].max()))
                    for q in boxes
                ]
                for q_lo in _boxes(prob_lo, w_lo, h_lo):
                    q_hi = np.empty_like(q_lo, dtype=np.float32)
                    q_hi[:, 0] = np.clip(((q_lo[:, 0] + left_lo) / low_scale) * scale - left, 0.0, width - 1.0)
                    q_hi[:, 1] = np.clip(((q_lo[:, 1] - pad_lo + top_lo) / low_scale) * scale - top + pad, 0.0, height - 1.0)
                    rl = pymupdf.Rect(float(q_hi[:, 0].min()), float(q_hi[:, 1].min()),
                                      float(q_hi[:, 0].max()), float(q_hi[:, 1].max()))
                    if any(abs(rl & er) > 0.35 * max(abs(rl), 1e-6) for er in existing_rects):
                        continue
                    boxes.append(q_hi)
                    existing_rects.append(rl)
        if region and len(boxes) > _REGION_MAX_BOXES:
            # Keep the boxes containing or nearest to the crop center so dense crops finish < 2 s.
            cx, cy = 0.5 * width, 0.5 * height

            def _box_priority(q):
                dx = max(float(q[:, 0].min()) - cx, cx - float(q[:, 0].max()), 0.0)
                dy = max(float(q[:, 1].min()) - cy, cy - float(q[:, 1].max()), 0.0)
                return (dx * dx + dy * dy, (float(q[:, 0].mean()) - cx) ** 2 + (float(q[:, 1].mean()) - cy) ** 2)

            boxes.sort(key=_box_priority)
            boxes = boxes[:_REGION_MAX_BOXES]
        if region and not boxes:
            # The user already located the word. Tiny standalone words can miss the
            # detector threshold but still form a valid single-line recognizer input.
            # Guard against solid dark backgrounds (e.g. black book covers), strip synthetic
            # white crop padding around toned covers, and localize to the central ink cluster.
            sub_img = img[pad:height-pad if pad else height]
            gray = cv2.cvtColor(sub_img, cv2.COLOR_BGR2GRAY) if sub_img.size else sub_img
            ix0, iy0, ix1, iy1 = ocr._strip_white_pad_bounds(gray) if gray.size else (0, 0, 0, 0)
            interior = sub_img[iy0:iy1, ix0:ix1] if sub_img.size else sub_img
            ink_fb = ocr._fallback_ink_mask(interior) if interior.size else None
            if ink_fb is not None:
                bbox = ocr._central_ink_bbox(ink_fb)
                if bbox is not None:
                    bx0, by0, bx1, by1 = bbox
                    ih, iw = interior.shape[:2]
                    if not ((bx1 - bx0) >= int(0.85 * iw) and (by1 - by0) >= int(0.85 * ih)):
                        x0, x1 = max(0, bx0 + ix0), min(width - 1, bx1 + ix0)
                        y0, y1 = max(0, by0 + iy0 + pad), min(height - 1, by1 + iy0 + pad)
                        boxes = [np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])]
        crops = [_crop(img, q) for q in boxes]
        order = sorted(range(len(boxes)), key=lambda i: crops[i].shape[1] / crops[i].shape[0])
        texts = [("", [], None, 0, 0)] * len(boxes)
        start_at = 0

    batch_size = 6 if region else 4
    rec_max_w = _REGION_MAX_REC_W if region else 2048
    for start in range(start_at, len(order), batch_size):
        if not region:
            await _yield_turn()
            if _should_preempt():
                if key is not None:
                    _PARTIAL_CACHE[key] = {
                        "img": img, "left": left, "top": top, "pad": pad, "scale": scale,
                        "boxes": boxes, "crops": crops, "order": order, "texts": texts,
                        "next_start": start,
                    }
                    _PARTIAL_CACHE.move_to_end(key)
                    while len(_PARTIAL_CACHE) > _PARTIAL_MAX:
                        _PARTIAL_CACHE.popitem(last=False)
                raise OCRPreempted("preempted during recognition")
        if region or not _is_background():
            _emit_progress("recognize", start, len(order))
        indices = order[start:start + batch_size]
        widths = [48 * crops[i].shape[1] / crops[i].shape[0] for i in indices]
        # ORT materializes steps × alphabet scores. Bound wide lines before
        # allocation so a single detector box cannot exhaust the worker heap.
        longest = min(rec_max_w, max(320, math.ceil(max(widths))))
        batch = np.zeros((len(indices), 3, 48, longest), np.float32)
        filled_widths = []
        for j, (i, ratio_width) in enumerate(zip(indices, widths)):
            n = min(longest, math.ceil(ratio_width))
            filled_widths.append(n)
            patch = cv2.resize(crops[i], (n, 48)).astype(np.float32)
            batch[j, :, :, :n] = ((patch / 255 - .5) / .5).transpose(2, 0, 1)
        try:
            lines = json.loads(await run_ocr_model("recognizer", batch, True, True))
        except TypeError:
            raw_lines = json.loads(await run_ocr_model("recognizer", batch, confidence))
            lines = [(ln[0], ln[1], None, 0) if confidence else (ln, [], None, 0) for ln in raw_lines]
        for i, line, fill_w in zip(indices, lines, filled_widths):
            if isinstance(line, (list, tuple)) and len(line) >= 4:
                text, scores, spans, total_steps = line[0], line[1], line[2], int(line[3])
                valid_steps = max(1, round(total_steps * (fill_w / float(longest)))) if total_steps > 0 else 0
                texts[i] = (text, scores, spans, total_steps, valid_steps)
            elif isinstance(line, (list, tuple)) and len(line) >= 2:
                texts[i] = (line[0], line[1], None, 0, 0)
            else:
                texts[i] = (str(line), [], None, 0, 0)
    if region or not _is_background():
        _emit_progress("ready", len(order), len(order))
    rows = sorted(zip(boxes, texts), key=lambda pair: (
        round((pair[0][:, 1].mean() + top - pad) / max(6, .08 * scale * 72)), pair[0][:, 0].min()))
    words = []
    for line, (quad, (text, char_scores, char_spans, total_steps, valid_steps)) in enumerate(rows):
        position = 0
        char_items = _char_items_from_spans(quad, char_spans, total_steps, valid_steps)
        split = ocr._split_line_words(quad, text, char_items, img_bgr=img)
        if ocr._refine_word_boxes_to_ink is ocr._REFINE_WORD_BOXES_IMPL:
            split = ocr._refine_word_boxes_to_ink(img, quad, split, char_items=char_items)
        else:
            split = ocr._refine_word_boxes_to_ink(img, quad, split)
        for j, (x0, y0, x1, y1, token) in enumerate(split):
            display = pymupdf.Rect((x0+left)/scale, (y0+top-pad)/scale,
                                   (x1+left)/scale, (y1+top-pad)/scale) & page.rect
            box = rect_from_displayed(page, display) & page_box(page)
            word = (*box, token, line, 0, j)
            if confidence:
                start = text.find(token, position)
                end = start + len(token)
                scores = char_scores[start:end] if start >= 0 else []
                if not scores:
                    scores = [0.0]
                word += (sum(scores) / len(scores), min(scores))
                position = max(position, end)
            if not box.is_empty:
                words.append(word)
    if key is not None:
        _CACHE[key] = list(words)
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return words
