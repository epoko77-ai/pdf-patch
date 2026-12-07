"""Register OCR nominations against complete components on the original scan grid."""
from __future__ import annotations

from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property, wraps
import hashlib
import math
import os
from threading import Lock

import cv2
import numpy as np
import pymupdf

from . import ocr, scan_synth


# Inspection and reflow measurement share the planner. Page OCR is enabled
# only inside an actual writer operation, including its measured trials.
active = ContextVar("ocr_donor_apply", default=False)


def at_apply(fn):
    @wraps(fn)
    def apply(*args, **kwargs):
        token = active.set(True)
        try:
            return fn(*args, **kwargs)
        finally:
            active.reset(token)
    return apply


# A staged PDF gets a new path on each apply. Reuse only OCR nominations
# for the same visible page and coordinate frame. Every glyph is remeasured.
_observations = OrderedDict()
_observation_lock = Lock()


def observation_key(page):
    rect = page.rect
    limit = ocr.REGION_MAX_SIDE_PX if rect.width <= 460 and rect.height <= 220 else ocr._MAX_RENDER_SIDE
    scale = min(200/72, limit/max(rect.width, rect.height, 1.))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
    return (page.number, page.rotation, tuple(page.cropbox), tuple(page.rotation_matrix),
            pix.width, pix.height, hashlib.sha256(pix.samples_mv).digest(), os.getenv("PDF_PATCH_OCR_MODELS"))


def observed(key):
    with _observation_lock:
        words = _observations.get(key)
        if words is not None:
            _observations.move_to_end(key)
        return words


def remember(key, words):
    if words:
        with _observation_lock:
            _observations[key] = tuple(tuple(w) for w in words)
            _observations.move_to_end(key)
            if len(_observations) > 16:
                _observations.popitem(last=False)


def page_words(page):
    key = observation_key(page)
    words = observed(key)
    if words is None:
        words = ocr.page_words(page)
        remember(key, words)
    return words


@dataclass
class Letter:
    char: str
    box: tuple[int, int, int, int]
    alpha: np.ndarray
    core: np.ndarray
    height: int
    width: int
    core_left: int
    bottom: int


@dataclass
class Word:
    text: str
    rect: pymupdf.Rect
    image: object
    letters: list[Letter]


def _partition(stats, chars):
    """Find physical gutters. A multipart grapheme needs a distinct interletter gap."""
    count = len(chars)
    intervals = sorted((x, x+w, i) for i, (x, _, w, _, _) in stats)
    runs = []
    for left, right, label in intervals:
        if runs and left <= runs[-1][1]:
            runs[-1][1] = max(right, runs[-1][1])
            runs[-1][2].append(label)
        else:
            runs.append([left, right, [label]])
    if len(runs) < count:
        return []
    if len(runs) > count and not all(scan_synth.glyph_class(c) == "cjk" for c in chars):
        return []
    gaps = sorted(((b[0]-a[1], i+1) for i, (a, b) in enumerate(zip(runs, runs[1:]))), reverse=True)
    if 1 < count < len(runs) and gaps[count-2][0] < 2*gaps[count-1][0]:
        return []
    cuts = [0, *sorted(i for _, i in gaps[:count-1]), len(runs)]
    return [[label for _, _, labels in runs[a:b] for label in labels] for a, b in zip(cuts, cuts[1:])]


def register(image, rect, text, estimate_paper):
    chars = scan_synth.graphemes(text)
    if not chars or not image.axis_aligned or any(c.isspace() for c in chars):
        return None
    x, y, r, b = image.disp_to_upright(rect)
    w, h = r-x, b-y
    if min(w, h) < 2 or w*h > 500_000:
        return None
    margin = max(3, math.ceil(.22*h))
    iw, ih = image.upright_size()
    left, top = max(0, math.floor(x)-margin), max(0, math.floor(y)-margin)
    right, bottom = min(iw, math.ceil(r)+margin), min(ih, math.ceil(b)+margin)
    if left >= right or top >= bottom:
        return None
    crop = image.upright[top:bottom, left:right]
    paper = estimate_paper(crop, crop.shape[2] == 4)
    depth = np.abs(crop-paper).max(axis=2)
    ink = depth[depth > 16]
    if not ink.size:
        return None
    peak = float(np.percentile(ink, 95))
    # Label down to the scan's noise floor so joined strokes and antialiasing
    # have exactly one owner. Never cut a component at an OCR box edge.
    _, labels, stats, centers = cv2.connectedComponentsWithStats((depth >= max(8., .10*peak)).astype('uint8'))
    owned = []
    exterior = []
    for i, (dx, dy, width, height, area) in enumerate(stats[1:], 1):
        cx, cy = centers[i]
        if not (x <= left+cx <= r and y <= top+cy <= b):
            continue
        if dx == 0 or dy == 0 or dx+width == right-left or dy+height == bottom-top:
            # A table rule traversing the whole word is exterior. If it also
            # owns a letter there will be too few bodies to certify the spelling.
            if width >= w or height > 1.5*h:
                exterior.append((dx,dy,dx+width,dy+height))
                continue
            return None
        owned.append((i, stats[i]))
    groups = _partition(owned, chars)
    if not groups:
        return None
    letters = []
    for char, ids in zip(chars, groups):
        selected = stats[ids]
        x0, y0 = selected[:, :2].min(axis=0)
        x1, y1 = (selected[:, :2]+selected[:, 2:4]).max(axis=0)
        mask = np.isin(labels[y0:y1, x0:x1], ids)
        alpha = (np.minimum(1., depth[y0:y1, x0:x1]/peak)*mask).astype(np.float32)
        core = alpha >= .5
        ys, xs = np.nonzero(core)
        if not len(xs):
            return None
        l, t, rr, bb = int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1
        box = tuple(map(int,(left+x0, top+y0, left+x1, top+y1)))
        letters.append(Letter(char, box, alpha, core[t:bb, l:rr], bb-t, rr-l, l, box[1]+bb))
    for a,b,r,z in exterior:
        if any(max(a+left,g.box[0]) < min(r+left,g.box[2]) and
               max(b+top,g.box[1]) < min(z+top,g.box[3]) for g in letters):
            return None
    return Word(text, rect, image, letters)


def _overlap(a, b):
    """Dice of two native silhouettes under a one-sample registration uncertainty."""
    ah, aw = a.shape
    bh, bw = b.shape
    if abs(ah-bh) > max(2., .06*ah) or abs(aw-bw) > max(2., .08*aw):
        return 0.
    height, width = max(ah, bh)+4, max(aw, bw)+4
    # Only translate. A condensed, enlarged or heavier witness must stand on its own.
    first = np.zeros((height, width), np.uint8)
    y, x = (height-ah)//2, (width-aw)//2
    first[y:y+ah, x:x+aw] = a
    y, x = (height-bh)//2, (width-bw)//2
    hits = cv2.matchTemplate(first[y-1:y+bh+1, x-1:x+bw+1], b.astype('uint8'), cv2.TM_CCORR)
    return min(1., 2.*float(hits.max())/int(a.sum()+b.sum()))


def _line_neighbour(a, b):
    h = min(a.height, b.height)
    gap = max(0., a.x0-b.x1, b.x0-a.x1)
    return h > 0 and abs(a.y1-b.y1) <= .24*h and gap <= 1.4*h


class Nominations:
    def __init__(self, page, rect, spelling, image_at, target_image, estimate_paper, stroke,
                 source_cells=(), target_pen=None):
        self.page = page
        self.rect = rect
        self.spelling = spelling
        self.image_at = image_at
        self.target_image = target_image
        self.estimate_paper = estimate_paper
        self.stroke = stroke
        self.source_cells = source_cells
        self.target_pen = target_pen
        self.registered = {}
        self.pens = {}

    @cached_property
    def labels(self):
        try:
            words = page_words(self.page)
        except (ValueError, RuntimeError, OSError):
            # OCR is optional. A failed nomination leaves the ordinary stock path available.
            return []
        return [(w[4], pymupdf.Rect(w[:4])*self.page.rotation_matrix, tuple(w[5:7]))
                for w in words if w[4].strip()]

    @cached_property
    def target_lines(self):
        return {line for text, rect, line in self.labels if text == self.spelling
                and abs(rect & self.rect) > .6*max(abs(rect), abs(self.rect))}

    def word(self, text, rect):
        key = (text, tuple(rect))
        if key not in self.registered:
            image = self.image_at((rect.tl+rect.br)/2)
            registered = None
            if image and abs(image.sx-self.target_image.sx) < .001 and abs(image.sy-self.target_image.sy) < .001:
                registered = register(image, rect, text, self.estimate_paper)
            self.registered[key] = registered
        return self.registered[key]

    def pen(self, word, glyph):
        key = id(glyph)
        if key not in self.pens:
            self.pens[key] = self.stroke(np.pad(glyph.alpha, 2), bilevel=word.image.bilevel)
        return self.pens[key]

    def line(self, word):
        yield word
        for text, rect, _ in self.labels:
            if not rect.intersects(word.rect) and _line_neighbour(word.rect, rect):
                adjacent = self.word(text, rect)
                if adjacent:
                    yield adjacent

    def witness(self, target, donor, char):
        # An adjacent word may witness a singleton only when its print is in
        # the same size and pen population as the word it represents.
        def compatible(anchor, neighbour):
            if anchor is neighbour:
                return True
            for a in anchor.letters:
                for b in neighbour.letters:
                    if scan_synth.glyph_class(a.char) != scan_synth.glyph_class(b.char):
                        continue
                    if abs(a.height-b.height) > max(1., .05*a.height):
                        continue
                    pa, pb = self.pen(anchor, a), self.pen(neighbour, b)
                    if pa > 0 and abs(pa-pb) <= .18*pa:
                        return True
            return False

        for t in self.line(target):
            if not compatible(target, t):
                continue
            for s in self.line(donor):
                if t.rect.intersects(s.rect) or not compatible(donor, s):
                    continue
                for a in t.letters:
                    if a.char == char or not a.char.isalpha() or a.width < .28*a.height:
                        continue
                    for b in s.letters:
                        if b.char != a.char or abs(a.height-b.height) > max(1., .05*a.height):
                            continue
                        overlap = _overlap(a.core, b.core)
                        if overlap < .85:
                            continue
                        pa, pb = self.pen(t, a), self.pen(s, b)
                        if min(pa,pb) <= 0 or abs(pa-pb) > .18*max(pa,pb):
                            continue
                        return dict(shape=a.char, target_word=t.text, donor_word=s.text,
                                    target_box=list(a.box), donor_box=list(b.box),
                                    dice=round(overlap, 3), pen_px=[round(pa, 2), round(pb, 2)],
                                    height_px=[a.height, b.height])
        return None

    @cached_property
    def source(self):
        whole = self.word(self.spelling, self.rect)
        if whole:
            return whole
        # A joined run may still have independently owned singleton cells.
        # They can witness the source face without splitting the joined ink.
        letters = []
        for char, rect in self.source_cells:
            cell = self.word(char, rect)
            if cell:
                letters.extend(cell.letters)
        if letters:
            return Word(self.spelling, self.rect, self.target_image, letters)
        return None

    def choose(self, char, height, reference):
        target = self.source
        if not height or not target:
            return None
        candidates = []
        for text, rect, line in self.labels:
            if char not in text or rect.intersects(self.rect):
                continue
            word = self.word(text, rect)
            if not word:
                continue
            same = line in self.target_lines or _line_neighbour(self.rect, rect)
            for letter in word.letters:
                if letter.char != char or abs(letter.height-height) > .05*height:
                    continue
                box = word.image.upright_to_disp_rect(*letter.box)
                distance = abs((box.tl+box.br)/2-reference)
                candidates.append((not same, distance, word, letter))
        for _, distance, word, letter in sorted(candidates, key=lambda item: item[:2]):
            target_pen = self.target_pen or np.median([self.pen(target, g) for g in target.letters])
            donor_pen = self.pen(word, letter)
            if min(target_pen, donor_pen) <= 0 or abs(donor_pen-target_pen) > .28*target_pen:
                continue
            evidence = self.witness(target, word, char)
            if evidence:
                evidence["line_and_letter_pen_px"] = [round(float(target_pen), 2), round(donor_pen, 2)]
                return word, letter, distance, evidence
        return None
