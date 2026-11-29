"""Korean DB detection and CTC recognition via the worker's single-thread ORT sessions."""
import json
import math

import cv2
import numpy as np
import pymupdf
from js import run_ocr_model

from pdf_patch import ocr
from pdf_patch.geometry import page_box, rect_from_displayed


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
        grow = 1.6 * w * h / (2 * (w + h))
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


async def recognize(page, dpi=200, *, confidence=False, region=False):
    scale = min(dpi / 72, 2400 / max(page.rect.width, page.rect.height, 1))
    img, left, top = ocr._page_image(page, scale)
    height, width = img.shape[:2]
    pad = 0
    if height <= 30 or width > 8 * height:
        pad = abs(max(width // 8, 30) * 2 - height) // 2
        img = cv2.copyMakeBorder(img, pad, pad, 0, 0, cv2.BORDER_CONSTANT)
    height, width = img.shape[:2]
    ratio = min(1, 1408 / max(height, width))
    w, h = (max(32, round(int(v * ratio) / 32) * 32) for v in (width, height))
    resized = cv2.resize(img, (w, h)).astype(np.float32) * np.float32(1/255)
    tensor = np.ascontiguousarray(((resized - .5) / .5).transpose(2, 0, 1)[None])
    output = await run_ocr_model("detector", tensor)
    prob = np.frombuffer(output.to_py(), np.float32).reshape(h, w)
    boxes = _boxes(prob, width, height)
    if region and not boxes:
        # The user already located the word. Tiny standalone words can miss the
        # detector threshold but still form a valid single-line recognizer input.
        gray = cv2.cvtColor(img[pad:height-pad if pad else height], cv2.COLOR_BGR2GRAY)
        ys, xs = np.nonzero(gray < min(210, np.percentile(gray, 90) - 24))
        if xs.size >= 4 and xs.max() > xs.min() and ys.max() > ys.min():
            x0, x1 = max(0, xs.min()-2), min(width-1, xs.max()+2)
            y0, y1 = max(0, ys.min()+pad-2), min(height-1, ys.max()+pad+2)
            boxes = [np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])]
    crops = [_crop(img, q) for q in boxes]
    order = sorted(range(len(boxes)), key=lambda i: crops[i].shape[1] / crops[i].shape[0])
    texts = [("", [])] * len(boxes)
    for start in range(0, len(order), 6):
        indices = order[start:start + 6]
        widths = [48 * crops[i].shape[1] / crops[i].shape[0] for i in indices]
        # ORT materializes steps × alphabet scores. Bound wide lines before
        # allocation so a single detector box cannot exhaust the worker heap.
        longest = min(2048, max(320, math.ceil(max(widths))))
        batch = np.zeros((len(indices), 3, 48, longest), np.float32)
        for j, (i, ratio_width) in enumerate(zip(indices, widths)):
            n = min(longest, math.ceil(ratio_width))
            patch = cv2.resize(crops[i], (n, 48)).astype(np.float32)
            batch[j, :, :, :n] = ((patch / 255 - .5) / .5).transpose(2, 0, 1)
        lines = json.loads(await run_ocr_model("recognizer", batch, confidence))
        for i, line in zip(indices, lines):
            texts[i] = line if confidence else (line, [])
    rows = sorted(zip(boxes, texts), key=lambda pair: (
        round((pair[0][:, 1].mean() + top - pad) / max(6, .08 * scale * 72)), pair[0][:, 0].min()))
    words = []
    for line, (quad, (text, char_scores)) in enumerate(rows):
        position = 0
        for j, (x0, y0, x1, y1, token) in enumerate(ocr._split_line_words(quad, text)):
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
    return words
