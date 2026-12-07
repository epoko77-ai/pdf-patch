"""Choose among the writer's stock outlines using labelled, registered source ink."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from functools import lru_cache, wraps
import math
from threading import Lock

import cv2
import numpy as np

from . import scancheck, scan_synth as synth

LATIN = ("helv", "hebo", "tiro", "tibo", "cour", "cobo")
HANGUL = ("NanumGothic-Regular.ttf", "NanumMyeongjo-Regular.ttf")
MARGIN = .18


class InadmissibleFace(Exception):
    """A proposed face misses the native height or connectivity requirement."""


@dataclass(frozen=True)
class Fit:
    face: str
    margin: float
    width_scale: float
    samples: int


def _components(mask):
    return cv2.connectedComponents(np.ascontiguousarray(mask, dtype=np.uint8), connectivity=8)[0] - 1


@lru_cache(maxsize=512)
def outline_components(face, char):
    raster = synth._pil(face, 128).getmask(char, mode="L")
    return _components(np.asarray(raster).reshape(raster.size[::-1]) >= 128)


def check_placement(face, char, coverage, heights=None):
    n = _components(coverage)
    if not n or n > outline_components(face, char):
        raise InadmissibleFace()
    if heights is not None:
        cls = scancheck._char_height_class(char)
        expected = scancheck._class_body_height(heights, cls)
        if expected is None:
            raise InadmissibleFace()
        rows = np.flatnonzero(coverage.any(axis=1))
        extent = rows[-1] - rows[0] + 1
        if abs(extent - expected) > scancheck._height_tolerance(expected):
            raise InadmissibleFace()


def _trim(gray):
    rows, cols = np.nonzero(gray >= .5)
    if rows.size == 0:
        return None
    return gray[rows.min():rows.max()+1, cols.min():cols.max()+1]


def _controls(window, reg, chars, parts, hints, held, cjk):
    depth, _ = synth._depth(window, reg)
    if not reg.own.any():
        return {}
    peak = max(1., float(np.percentile(depth[reg.own], 95)))
    coverage = np.minimum(depth / peak, 1.).astype(np.float32)
    controls = {}

    def add(char, ink):
        if char in controls or len(char) != 1 or not char.isalnum() or synth._is_cjk_codepoint(char) != cjk:
            return
        body = _trim(ink)
        if body is not None and min(body.shape) >= 3 and max(body.shape) <= 256:
            controls[char] = body

    for i, char in enumerate(chars):
        cell = parts.get((i,))
        if cell is not None and cell is not held:
            l, t, r, b = cell.bbox
            add(char, coverage[t:b, l:r] * cell.mask)
        if len(controls) >= 6:
            return controls
    l, t, r, b = reg.snapped
    # Complete labelled neighbours on the clicked baseline can supply letters
    # that touch or repeat inside the selected word.
    core = (coverage >= .5) & ~reg.foreign
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    for word, box in sorted(hints, key=lambda item: abs(item[1][0]-l)):
        if box[3] <= t or box[1] >= b or (box[2] > l and box[0] < r):
            continue
        peer = synth._peer_bodies(labels, stats, box, (t, b), b-t)
        if peer is None:
            continue
        mask, x, y = peer
        if not .65*(b-t) <= mask.shape[0] <= 1.4*(b-t):
            continue
        gray = coverage[y:y+mask.shape[0], x:x+mask.shape[1]] * mask
        for char, (left, right) in synth._labelled_cells(mask, word):
            add(char, gray[:, left:right])
            if len(controls) >= 6:
                return controls
    return controls


def _distance(source, drawn):
    h, w = source.shape
    scale = min(1., 32/h)
    size = (max(2, round(w*scale)), max(2, round(h*scale)))
    real = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
    model = cv2.resize(drawn, size, interpolation=cv2.INTER_AREA)
    # Register within one sampling interval. Normalized correlation preserves
    # terminal shape while allowing a shifted antialiased edge.
    padded = cv2.copyMakeBorder(real, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    corr = cv2.matchTemplate(padded, model, cv2.TM_CCORR_NORMED)
    return max(0., 1. - float(corr.max()))


def _fit(renderer, controls):
    cjk = renderer.edit_has_cjk
    original = renderer.cjk if cjk else renderer.latin
    candidates = HANGUL if cjk else LATIN
    ranks, widths = {}, {}
    # Each face goes through the same two-axis pen, class-height correction,
    # measured edge blur and native threshold as the glyph about to be placed.
    trial = copy(renderer)
    for face in candidates:
        if cjk:
            trial.cjk = face
        else:
            trial.latin = face
        distances, ratios = [], []
        for char, source in controls.items():
            if not synth._stock(face).has_glyph(ord(char)):
                break
            drawn = _trim(trial.render(char).alpha)
            if drawn is None:
                break
            distances.append(_distance(source, drawn))
            ratios.append((source.shape[1]/source.shape[0])/(drawn.shape[1]/drawn.shape[0]))
        if len(distances) == len(controls):
            ranks[face] = float(np.median(distances))
            widths[face] = ratios
    if original not in ranks or len(ranks) < 2:
        return Fit(original, 0., 1., len(controls))
    winner = min(ranks, key=ranks.get)
    family = (lambda face: face) if cjk else (lambda face: LATIN.index(face)//2)
    margin = (ranks[original] - ranks[winner])/max(.001, ranks[original])
    if winner != original and family(winner) != family(original):
        runner = min(s for face, s in ranks.items() if family(face) != family(winner))
        margin = min(margin, (runner-ranks[winner])/max(.001, runner))
    if margin < MARGIN or ranks[winner] > .24:
        return Fit(original, margin, 1., len(controls))
    ratios = widths[winner]
    scale = float(np.median(ratios))
    if cjk or abs(scale-1) < .08 or np.median(np.abs(np.log(ratios) - math.log(scale))) > .12:
        scale = 1.
    return Fit(winner, margin, float(np.clip(scale, .6, 1.4)), len(controls))


# Retain only numerical decisions, never glyph rasters. The revision and
# optical size/pen tier keep sparse lines from borrowing another document's fit.
_clusters = OrderedDict()
_cluster_lock = Lock()


class _RetryFace(Exception):
    def __init__(self, index, incumbent):
        self.index = index
        self.incumbent = incumbent


class _RetryWithoutTail(Exception):
    def __init__(self, index):
        self.index = index


class _Revision:
    def __init__(self, decisions, without_tail, initial):
        self.decisions = decisions
        self.without_tail = without_tail
        self.next_edit = 0
        self.clusters = initial.copy()
        self.learned = {}


_revision = ContextVar("stock_face_revision", default=None)
_edit = ContextVar("stock_face_edit", default=None)


def _record(clusters, key, fit):
    prior = clusters.get(key, fit)
    clusters[key] = fit if prior and fit and prior.face == fit.face else None


def _remember(key, fit):
    _record(_clusters, key, fit)
    _clusters.move_to_end(key)
    if len(_clusters) > 256:
        _clusters.popitem(last=False)


def verified_writes(publish):
    """Discard an entire private PDF stage before trying the incumbent for one edit."""
    @wraps(publish)
    def run(*args, **kwargs):
        with _cluster_lock:
            initial = _clusters.copy()
        decisions = {}
        without_tail = set()
        while True:
            attempt = _Revision(decisions, without_tail, initial)
            token = _revision.set(attempt)
            try:
                result = publish(*args, **kwargs)
            except _RetryFace as retry:
                decisions[retry.index] = retry.incumbent
            except _RetryWithoutTail as retry:
                without_tail.add(retry.index)
                # Let the parent run its own face selection on the pristine
                # input, even if the abandoned edit had retried its face.
                decisions.pop(retry.index, None)
            else:
                with _cluster_lock:
                    for key, fit in attempt.learned.items():
                        _remember(key, fit)
                return result
            finally:
                _revision.reset(token)
    return run


@dataclass
class _Edit:
    index: int
    incumbent: bool | None
    checked: bool = False


@contextmanager
def checked_edit():
    revision = _revision.get()
    if revision is None:
        yield
        return
    index = revision.next_edit
    revision.next_edit += 1
    edit = _Edit(index, revision.decisions.get(index))
    token = _edit.set(edit)
    try:
        yield
        if edit.incumbent and not edit.checked:
            raise _RetryFace(index, False)
    except ValueError:
        if edit.incumbent:
            raise _RetryFace(index, False) from None
        raise
    finally:
        _edit.reset(token)


def use_incumbent():
    edit = _edit.get()
    return bool(edit and edit.incumbent)


def tail_disabled():
    edit, revision = _edit.get(), _revision.get()
    return edit is None or revision is None or edit.index in revision.without_tail


def retry_without_tail():
    """Discard this stage; replay the current edit with the incumbent layout."""
    raise _RetryWithoutTail(_edit.get().index)


def reject_unverified_tail(inputs):
    if not tail_disabled() and any(getattr(g.plan, "tail", None) is not None for g in inputs):
        retry_without_tail()


def readback(inputs, verdict):
    edit = _edit.get()
    if edit is None:
        return
    if verdict.get("ok") is not True:
        reject_unverified_tail(inputs)
    if edit.incumbent:
        if verdict.get("ok") is not True:
            raise _RetryFace(edit.index, False)
        edit.checked = True
    elif edit.incumbent is None and any(g.plan.switched_face for g in inputs):
        if any(f["code"] == "style_mismatch" for f in verdict["failures"]):
            raise _RetryFace(edit.index, True)


def choose(renderer, window, reg, chars, parts, hints, held, revision, cache):
    cjk = renderer.edit_has_cjk
    original = renderer.cjk if cjk else renderer.latin
    site = (window.revision, reg.snapped, tuple(chars), held.bbox if held else None,
            tuple(renderer.metrics.class_heights.items()), renderer.metrics.stroke_v,
            renderer.metrics.stroke_h, renderer.stroke, original, cjk)
    if site in cache:
        return cache[site]
    controls = _controls(window, reg, chars, parts, hints, held, cjk)
    m = renderer.metrics
    body = m.class_heights.get("cjk" if cjk else "cap") or m.samples_per_xheight
    body = max(1., body)
    cross_pt = math.hypot(window.to_page[2], window.to_page[3])
    cluster = (revision, original, cjk, m.mono, m.bilevel, round(math.log2(max(.1, body*cross_pt))*4),
               round(m.stroke_v/body*20), round(m.stroke_h/body*20))
    broad = {char: mask for char, mask in controls.items() if mask.shape[1] >= .27*mask.shape[0]}
    if len(broad) >= 2:
        controls = broad
    if len(controls) >= 2:
        fit = _fit(renderer, controls)
        if held is None and revision:
            transaction = _revision.get()
            if transaction is None:
                with _cluster_lock:
                    _remember(cluster, fit)
            else:
                _record(transaction.clusters, cluster, fit)
                _record(transaction.learned, cluster, fit)
    else:
        fit = None
        if revision and held is None:
            transaction = _revision.get()
            if transaction is None:
                with _cluster_lock:
                    fit = _clusters.get(cluster)
            else:
                fit = transaction.clusters.get(cluster)
        fit = fit or Fit(original, 0., 1., len(controls))
    cache[site] = fit
    return fit
