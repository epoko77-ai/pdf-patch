"""Choose among the writer's stock outlines using labelled, registered source ink."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache, wraps
from hashlib import sha256
import math
from threading import Lock
import unicodedata

import cv2
import numpy as np

from . import scancheck, scan_synth as synth

LATIN = ("helv", "hebo", "tiro", "tibo", "cour", "cobo")
HANGUL = ("NanumGothic-Regular.ttf", "NanumMyeongjo-Regular.ttf")
MARGIN = .18

# Diagonals have straight sides but no bowl. For Hangul the table also
# identifies ring consonants and jamo drawn solely with bars or diagonals.
_STROKE_CLASSES = {c: kind for kind, letters in (
    ("straight", scancheck._STEM_CHARS | {"U", "u"}),
    ("round", "acegosCGOQS0235689ᄋᄒᆼᇂ"),
    ("diagonal", "AVWXYZvwxyz7ᅳᄉᄊᄌᄍᄎᆺᆻᆽᆾ"),
) for c in letters}


def _stroke_class(char):
    char = unicodedata.normalize("NFC", char)
    if len(char) != 1:
        return None
    parts = unicodedata.normalize("NFD", char)
    if 0xAC00 <= ord(char) <= 0xD7A3:
        classes = {_STROKE_CLASSES.get(jamo, "straight") for jamo in parts}
        if "straight" in classes:
            return "straight"
        return "round" if "round" in classes else "diagonal"
    return _STROKE_CLASSES.get(parts[0])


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


def _controls(window, reg, chars, parts, hints, held, cjk, *, advances=None, samples=None):
    depth, _ = synth._depth(window, reg)
    if not reg.own.any():
        return {}
    peak = max(1., float(np.percentile(depth[reg.own], 95)))
    coverage = np.minimum(depth / peak, 1.).astype(np.float32)
    controls = {}

    def add(char, ink, own_box=None):
        if len(char) != 1 or not char.isalnum() or synth._is_cjk_codepoint(char) != cjk:
            return
        if samples is None and char in controls:
            return
        body = _trim(ink)
        if body is not None and min(body.shape) >= 3 and max(body.shape) <= 256:
            controls.setdefault(char, body)
            if samples is not None:
                samples.append((char, body, own_box))

    for i, char in enumerate(chars):
        cell = parts.get((i,))
        if cell is not None and cell is not held:
            l, t, r, b = cell.bbox
            add(char, coverage[t:b, l:r] * cell.mask, cell.bbox)
            following = parts.get((i+1,))
            if advances is not None and following is not None and following is not held:
                if i+1 < len(chars) and not chars[i+1].isspace() and following.bbox[0] > l:
                    advances.append((char, following.bbox[0]-l))
        if advances is None and len(controls) >= 6:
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
        cells = tuple(synth._labelled_cells(mask, word))
        for index, (char, (left, right)) in enumerate(cells):
            add(char, gray[:, left:right])
            if advances is not None and index + 1 < len(cells):
                advances.append((char, cells[index+1][1][0]-left))
            if advances is None and len(controls) >= 6:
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
            drawn = _trim(trial._render_stock(char).alpha)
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
    def gain(score):
        return (ranks[original] - score)/max(.001, ranks[original])
    margin = gain(ranks[winner])
    if winner != original and family(winner) != family(original):
        # The winner's family must beat every family that could still be the
        # original's equal. A family that also beats the original by the margin
        # agrees the original is wrong; it does not argue for keeping it.
        runner = min(s for face, s in ranks.items() if family(face) != family(winner) and gain(s) < MARGIN)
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


class _RetrySize(Exception):
    def __init__(self, index):
        self.index = index


class _RetrySizePen(Exception):
    """The saved resize missed the line's registered stroke for these letters."""
    def __init__(self, index, chars):
        self.index = index
        self.chars = chars


class _RetryFace(Exception):
    def __init__(self, index, incumbent):
        self.index = index
        self.incumbent = incumbent


class _RetryWithoutTail(Exception):
    def __init__(self, index):
        self.index = index


class _RetryWeight(Exception):
    def __init__(self, index, requests):
        self.index = index
        self.requests = requests


class _Revision:
    def __init__(self, decisions, without_tail, initial, weights, lines, original_sizes, size_pens):
        self.decisions = decisions
        self.without_tail = without_tail
        self.next_edit = 0
        self.clusters = initial.copy()
        self.learned = {}
        self.weights = weights
        self.original_sizes = original_sizes
        self.size_pens = size_pens
        self.resized = set()
        self.lines = lines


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
        weights, lines = {}, {}
        original_sizes = set()
        size_pens = {}
        while True:
            attempt = _Revision(decisions, without_tail, initial, weights, lines, original_sizes, size_pens)
            token = _revision.set(attempt)
            try:
                result = publish(*args, **kwargs)
                reports = result if isinstance(result, list) else [result]
                if attempt.resized:
                    for report in reports:
                        if isinstance(report, dict) and (
                            report.get("status") == "no_room" or report.get("scale_x", 1.) < 1.
                            or report.get("size_scale", 1.) < 1.
                            or (report.get("scan_gate") or {}).get("status") == "error"
                        ):
                            raise _RetrySize(min(attempt.resized))
            except (_RetrySize, ValueError) as error:
                # Session can turn no_room into a refusal outside checked_edit.
                # Restart on the clean input, with all of the parent's choices.
                if isinstance(error, _RetrySize):
                    index = error.index
                elif attempt.resized:
                    index = min(attempt.resized)
                else:
                    raise
                original_sizes.add(index)
                decisions.pop(index, None)
                weights.pop(index, None)
                without_tail.discard(index)
            except _RetrySizePen as retry:
                size_pens[retry.index] = retry.chars
            except _RetryFace as retry:
                decisions[retry.index] = retry.incumbent
            except _RetryWeight as retry:
                weights[retry.index] = retry.requests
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
    requests: dict | None = None
    draws: dict = field(default_factory=dict)
    column_cells: dict = field(default_factory=dict)
    column_text: dict = field(default_factory=dict)
    weight_checked: bool = False
    layout: _Layout | None = None
    held_for_size: dict = field(default_factory=dict)
    size_targets: dict = field(default_factory=dict)
    size_readback_ok: bool = True

    def changed_weight(self):
        return any(changed for _, changed in self.draws.values())


@contextmanager
def checked_edit():
    revision = _revision.get()
    if revision is None:
        yield
        return
    index = revision.next_edit
    revision.next_edit += 1
    edit = _Edit(index, revision.decisions.get(index), requests=revision.weights.get(index))
    token = _edit.set(edit)
    provider = scancheck.stroke_target_provider.set(stroke_targets)
    observer = scancheck.stroke_layout_observer.set(_observe_layout)
    size_observer = scancheck.size_observer.set(None)
    try:
        yield
        if not edit.size_readback_ok:
            raise _RetrySize(index)
        if edit.changed_weight() and not edit.weight_checked:
            raise _RetryWeight(index, {})
        if edit.incumbent and not edit.checked:
            raise _RetryFace(index, False)
    except (ValueError, _RetryFace, _RetryWeight, _RetryWithoutTail) as exc:
        if index in revision.resized:
            # A resize changes the extent, not the pen. When the saved resize
            # misses the line's stroke, redraw the same size once with the
            # weight trial's candidates before restoring the original size.
            if isinstance(exc, _RetryWeight) and exc.requests and index not in revision.size_pens:
                raise _RetrySizePen(index, frozenset(char for _, char in exc.requests)) from None
            raise _RetrySize(index) from None
        if not isinstance(exc, ValueError):
            raise
        if edit.changed_weight():
            raise _RetryWeight(index, {}) from None
        if edit.incumbent:
            raise _RetryFace(index, False) from None
        raise
    finally:
        scancheck.size_observer.reset(size_observer)
        scancheck.stroke_layout_observer.reset(observer)
        scancheck.stroke_target_provider.reset(provider)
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


@dataclass(frozen=True)
class _StrokeLine:
    key: tuple
    evidence: scancheck.RegisteredStroke | None
    advances: tuple
    controls: dict
    samples: tuple = ()
    origin: tuple = (0, 0)


def _line_key(window, reg):
    ox, oy = window.origin
    l, t, r, b = reg.snapped
    return window.page, l+ox, t+oy, r+ox, b+oy


def observe_column(window, reg, chars, parts, depth):
    """Keep the source cells already identified by the column writer."""
    edit = _edit.get()
    if edit is None:
        return
    cells = []
    peak = max(1., float(np.percentile(depth[reg.own], 95)))
    axis = int(reg.frame.advance == "y")
    for i, char in enumerate(chars):
        cell = parts.get((i,))
        if cell is None:
            continue
        l, t, r, b = cell.bbox
        ink = cell.mask & (depth[t:b,l:r] >= .5*peak)
        upright = np.rot90(ink, k=(-reg.frame.glyph_rot//90) % 4)
        cells.append((i, char, upright, cell.bbox))
    key = window.revision, _line_key(window, reg)
    edit.column_cells[key] = axis, cells
    edit.column_text[key] = tuple(chars)


def _column_line(renderer, char, key):
    axis, cells = _edit.get().column_cells.get((renderer.source_window.revision, key), (0, ()))
    # The requested glyph is never its own control, including held-out
    # redraws. Only advances between complete neighbouring peers are usable.
    peers = [(c, mask.astype(np.float32), box) for _, c, mask, box in cells
             if c != char and len(c) == 1 and c.isalnum()]
    controls = [(c, mask) for c, mask, _ in peers]
    evidence = scancheck.registered_stroke(controls, renderer.metrics.samples_per_xheight)
    if evidence is None:
        return None
    advances = [(a, abs(y[axis]-x[axis])) for (i,a,_,x),(j,b,_,y) in zip(cells, cells[1:])
                if j == i+1 and char not in (a,b) and x[axis] != y[axis]]
    return _StrokeLine(key, evidence, tuple(advances), dict(controls), tuple(peers), renderer.source_window.origin)


def _observe_line(renderer, window, reg, chars, parts, hints, held):
    edit = _edit.get()
    if edit is None:
        return
    known = _revision.get().lines
    key = _line_key(window, reg)
    # The larger gate window may have a different revision hash. The
    # measurement cache belongs only to this staged edit and source window.
    site = (edit.index, window.revision, key, held.bbox if held else None)
    if site not in known:
        advances, samples = [], []
        controls = _controls(window, reg, chars, parts, hints, held, renderer.edit_has_cjk,
                             advances=advances, samples=samples)
        evidence = scancheck.registered_stroke(((c, ink) for c, ink, _ in samples), renderer.metrics.samples_per_xheight)
        known[site] = _StrokeLine(key, evidence, tuple(advances), controls, tuple(samples), window.origin)
    renderer.size_samples = known[site].samples
    renderer.source_chars = tuple(chars)
    renderer.stroke_line = known[site] if known[site].evidence is not None else None


def _peer_advance(line, char, face):
    exact = [step for c, step in line.advances if c == char]
    if exact:
        return float(np.median(exact))
    # Transfer measured advances within the same height class. A narrow I
    # contributes its proportional stock advance rather than a full cap cell.
    ref = synth._pil(face, 256)
    target = ref.getlength(char)
    estimates = [step*target/ref.getlength(c) for c, step in line.advances
                 if synth.glyph_class(c) == synth.glyph_class(char) and ref.getlength(c) > 0]
    return float(np.median(estimates)) if estimates else None


def _family_loss(renderer, controls):
    losses = []
    for letter, source in controls.items():
        face = renderer.cjk if renderer.edit_has_cjk or synth._is_cjk_codepoint(letter) else renderer.latin
        if not synth._stock(face).has_glyph(ord(letter)):
            return math.inf
        drawn = _trim(renderer._render_stock(letter).alpha)
        if drawn is None:
            return math.inf
        losses.append(_distance(source, drawn))
    return float(np.median(losses))


def _round_controls(line, before, plan):
    """Only surviving source letters count as independent bowl evidence."""
    dx = line.origin[0] - before.origin[0]
    dy = line.origin[1] - before.origin[1]
    controls = {}
    for char, body, box in line.samples:
        if char in controls or _stroke_class(char) != "round":
            continue
        if box is not None:
            # The two registered windows can have different origins. The
            # saved-parent plan has removed retained letters from its erase mask.
            l, t, r, b = box
            own = plan.registration.own
            if not (0 <= l+dx < r+dx <= own.shape[1] and 0 <= t+dy < b+dy <= own.shape[0]):
                continue
            if own[t+dy:b+dy, l+dx:r+dx].any():
                continue
        ink = _trim(body)
        if ink is not None:
            controls[char] = ink
    return controls


def _fit_advance(trial, char, target):
    """Fit the advance after the pen and class-height correction have run."""
    glyph = trial._render_stock(char)
    best_error = abs(glyph.advance-target)
    best_scale = trial.width_scale
    if trial.metrics.mono and trial.metrics.pitch:
        return glyph
    for _ in range(5):
        if best_error <= .5:
            break
        scale = float(np.clip(best_scale*target/glyph.advance, .6, 1.4))
        if scale == best_scale:
            break
        trial.width_scale = scale
        proposed = trial._render_stock(char)
        error = abs(proposed.advance-target)
        if error >= best_error:
            break
        glyph, best_error, best_scale = proposed, error, scale
    trial.width_scale = best_scale
    return glyph


# The weight trial's pens, also used when a resize must keep the line's stroke.
_PENS = (1., (3/4)**.5, (4/3)**.5, 3/4, 4/3)


def _stock_weights(face):
    """The face, then the other stock weight of its family (U26/U30 families)."""
    if face in LATIN:
        family = LATIN.index(face)//2
        return (face, *(f for f in LATIN[2*family:2*family+2] if f != face))
    return (face,)


def _weight_glyph(renderer, char, original, line, parent):
    faces = HANGUL if original.font in HANGUL else LATIN
    if original.font not in faces:
        return original, None
    shape = _stroke_class(char)
    round_controls = parent.get("round_controls", {})
    if shape is None or (shape == "round" and not round_controls):
        return original, None
    # Consider the same stock outlines as U26. An alternative family must
    # also contradict the incumbent on the shapes of the source letters.
    family = lambda face: face if faces == HANGUL else LATIN.index(face)//2
    controls = {c:a for c,a in line.controls.items() if a.shape[1] >= .27*a.shape[0]}
    family_loss = None
    best = None
    winner, selection, chosen_renderer = original, None, None
    for face in faces:
        if not all(synth._stock(face).has_glyph(ord(c)) for c in char):
            continue
        advance = _peer_advance(line, char, face)
        if not advance:
            continue
        for pen in _PENS:
            trial = copy(renderer)
            if faces == HANGUL:
                trial.cjk = face
            else:
                trial.latin = face
            trial.pen_multiplier = pen
            glyph = _fit_advance(trial, char, min(advance, original.advance))
            if abs(glyph.advance - advance) > synth.advance_tolerance(advance):
                continue
            mask = glyph.alpha >= .5
            ink = _trim(mask)
            if ink is None or ink.shape[1] > parent["ink_width"]:
                continue
            if ink.shape[0] != parent["ink_height"]:
                continue
            try:
                check_placement(face, char, ink, trial.metrics.class_heights)
            except InadmissibleFace:
                continue
            stem = line.evidence.read(ink)
            if stem is None or abs(stem - line.evidence.expected) > line.evidence.tolerance:
                continue
            new_family = family(face) != family(original.font)
            if new_family:
                if len(controls) < 2:
                    continue
                if family_loss is None:
                    family_loss = _family_loss(renderer, controls)
                loss = _family_loss(trial, controls)
                if not math.isfinite(family_loss) or loss > .24 or family_loss-loss < MARGIN*max(.001, family_loss):
                    continue
            score = (abs(stem-line.evidence.expected), new_family, face != original.font,
                     abs(glyph.advance-advance), abs(math.log(pen)))
            if best is None or score < best:
                selection = dict(face=face, pen_multiplier=pen, advance=glyph.advance,
                                 peer_advance=advance, advance_tolerance=synth.advance_tolerance(advance),
                                 width_scale=trial.width_scale, parent_stem=parent["measured"],
                                 rendered_stem=stem)
                winner, chosen_renderer, best = glyph, trial, score
    if chosen_renderer is not None and shape == "round":
        # Compare the actual U30 winner, including its fitted width and pen,
        # to the original drawing path. Equal fits give no reason to switch.
        prior = _family_loss(renderer, round_controls)
        proposed = _family_loss(chosen_renderer, round_controls)
        if not (math.isfinite(prior) and proposed < prior):
            return original, None
        selection.update(round_peers=tuple(round_controls), round_parent_loss=prior, round_trial_loss=proposed)
    if selection and not renderer.metrics.mono:
        # A narrower outline can keep its existing tracking. Do so when the
        # next cell holds translated source ink and the original advance
        # already agrees with the measured peers.
        cells = parent["layout"].cells if parent.get("layout") else ()
        tracks_retained = any(i+1 < len(cells) and cells[i+1].moved_from is not None
                              for i in parent.get("placements", ()))
        if tracks_retained and abs(original.advance-selection["peer_advance"]) <= selection["advance_tolerance"]:
            winner = replace(winner, advance=original.advance)
            selection["advance"] = original.advance
    return winner, selection


def exclude_held_size_sample(reg, cell):
    edit = _edit.get()
    if edit is not None:
        edit.held_for_size[id(reg)] = cell.bbox


def _body_size(alpha):
    ink = _trim(alpha)
    return (ink.shape[1], ink.shape[0]) if ink is not None else None


def _drawn_widths(renderer, face):
    """Measure a peer letter exactly as this writer measures its own output.

    The same face, line height, two-axis pen, blur and native threshold apply.
    A bare outline omits the pen, which is a constant added to every letter:
    transferring from a broader peer through outline ratios then undershoots.
    """
    trial = copy(renderer)
    known = {}

    def width(char):
        if char not in known:
            known[char] = None
            if len(char) == 1 and synth._stock(face).has_glyph(ord(char)):
                # A peer the writer cannot draw in this face is no evidence.
                try:
                    glyph = trial._render_stock(char)
                except synth.ScanRefusal:
                    return None
                size = _body_size(glyph.alpha)
                if glyph.font == face and size:
                    known[char] = size[0]
        return known[char]
    return width


def _size_target(samples, char, width, drawn):
    """Same-letter peers first; otherwise same-class peers in the writer's units.

    ``width`` is the measured ink width of the letter as drawn here; ``drawn``
    gives the width of any other letter drawn the same way in the same face.
    """
    cls = scancheck._char_height_class(char)
    if cls is None:
        return None
    peers = [(c, size) for c, ink, _ in samples
             if scancheck._char_height_class(c) == cls and (size := _body_size(ink))]
    if not peers:
        return None
    same = [size for c, size in peers if c == char]
    if same:
        widths, heights = zip(*same)
    else:
        if cls == "cjk":
            from .clone_edit import _is_full_height_cjk
            peers = [(c, size) for c, size in peers if _is_full_height_cjk(c) == _is_full_height_cjk(char)]
        # Each peer scales the letter's own drawn width by the ratio of the
        # printed to the drawn peer. Both widths carry the same pen, so a
        # broad peer cannot pull a narrower letter below its drawn proportion.
        eligible = [(size, drawn(c)) for c, size in peers]
        widths = [w * width / ref for (w, _), ref in eligible if ref]
        heights = [h for (_, h), ref in eligible if ref]
    if not widths:
        return None
    # The peers must agree on which direction to correct. An incumbent
    # supported by any measured peer band keeps its printed proportions.
    if not (all(width > w + synth.advance_tolerance(w) for w in widths)
            or all(width < w - synth.advance_tolerance(w) for w in widths)):
        return None
    return float(np.median(widths)), float(np.median(heights))


def size_draw(renderer, char, parent):
    """Fit the body inside its existing allocation, with its native pen and baseline."""
    edit = _edit.get()
    reg = renderer.source_registration
    if (edit is None or reg is None or edit.index in _revision.get().original_sizes
            or edit.requests is not None):
        return parent
    samples = getattr(renderer, "size_samples", ())
    source_chars = getattr(renderer, "source_chars", ())
    held = edit.held_for_size.get(id(reg))
    if reg.frame.glyph_rot or reg.frame.advance != "x":
        key = renderer.source_window.revision, _line_key(renderer.source_window, reg)
        _, cells = edit.column_cells.get(key, (0, ()))
        source_chars = edit.column_text.get(key, ())
        samples = [(c, ink, box) for _, c, ink, box in cells if box != held]
    # A stock request names a character, not an occurrence. If the selected
    # source already contains it, a retained occurrence could share this draw.
    # An explicitly withheld source cell is independently identified.
    if char in source_chars and held is None:
        return parent
    if not samples:
        return parent
    body = _body_size(parent.alpha)
    if body is None:
        return parent
    target = _size_target(samples, char, body[0], _drawn_widths(renderer, parent.font))
    if target is None:
        return parent
    width, height = target
    if abs(body[1] - height) > scancheck._height_tolerance(height):
        return parent
    stroke_line = getattr(renderer, "stroke_line", None)
    evidence = stroke_line.evidence if stroke_line is not None else None
    previous = evidence.read(parent.alpha) if evidence else None
    if evidence and previous is None:
        return parent
    # Ink comes in whole native samples. Aim at the nearest whole width that
    # does not pass the target, so rounding never adds to the correction.
    goal = math.ceil(width) if width < body[0] else math.floor(width)

    def drawn(face, pen, start=None):
        trial = copy(renderer)
        if face in HANGUL:
            trial.cjk = face
        elif face in LATIN:
            trial.latin = face
        trial.pen_multiplier = pen
        return _fit_width(trial, char, face, body, width, goal, start)

    incumbent = parent.font, renderer.pen_multiplier
    if char in _revision.get().size_pens.get(edit.index, ()):
        # The saved resize missed the line's registered stroke. A resize
        # changes the extent, not the pen: redraw the same size with the weight
        # trial's own candidates (the face's stock weights and pens). Keep the
        # first that meets the stroke, no worse than the parent; else the parent.
        if not evidence:
            return parent

        def keeps_pen(glyph):
            stem = evidence.read(glyph.alpha)
            return stem is not None and abs(stem - evidence.expected) <= min(
                evidence.tolerance, abs(previous - evidence.expected))

        candidates = ((face, pen) for face in _stock_weights(parent.font) for pen in _PENS
                      if (face, pen) != incumbent and all(synth._stock(face).has_glyph(ord(c)) for c in char))
        glyph = next((g for g in (drawn(face, pen) for face, pen in candidates)
                      if g is not None and keeps_pen(g)), None)
    else:
        glyph = drawn(*incumbent, parent)
        if glyph is not None and evidence:
            stem = evidence.read(glyph.alpha)
            if stem is None or abs(stem - evidence.expected) > abs(previous - evidence.expected):
                glyph = None
    if glyph is None:
        return parent
    if _components(glyph.alpha >= .5) != _components(parent.alpha >= .5):
        return parent
    alpha = _in_parent_frame(parent, glyph)
    if alpha is None:
        return parent
    _revision.get().resized.add(edit.index)
    edit.size_targets[char] = (width, height)
    scancheck.size_observer.set(_check_saved_size)
    return replace(parent, alpha=alpha, font=glyph.font)


def _fit_width(trial, char, face, body, width, goal, start=None):
    """Approach the goal width in one face and pen, at the incumbent's height."""
    glyph = start if start is not None else trial._render_stock(char)
    size = _body_size(glyph.alpha)
    if not size or glyph.font != face or size[1] != body[1]:
        return None
    measured = size[0]
    chosen = glyph if abs(measured - width) <= synth.advance_tolerance(width) else None
    # Pen expansion follows outline scaling. Measure the raster at each fit,
    # as in the advance fitter, instead of assuming the two scale together.
    # The tolerance accepts a drawing; it is not the goal. Keep approaching
    # while each drawing comes closer, in the same face and height.
    for _ in range(5):
        if measured == goal:
            break
        trial.width_scale *= goal / measured
        glyph = trial._render_stock(char)
        proposed = _body_size(glyph.alpha)
        if (not proposed or glyph.font != face or proposed[1] != body[1]
                or abs(proposed[0] - goal) >= abs(measured - goal)):
            break
        measured = proposed[0]
        if abs(measured - width) <= synth.advance_tolerance(width):
            chosen = glyph
    return chosen


def _in_parent_frame(parent, glyph):
    """Keeping the raster frame, advance and bearings exact prevents a narrower
    body from reflowing its neighbours. Never squeeze a run to make it fit."""
    h, w = glyph.alpha.shape
    ph, pw = parent.alpha.shape
    # Hinting the narrower outline can change the face's top bearing by a
    # sample even at identical ink height. Register the actual ink top to
    # the incumbent. Both drawings then share the printed baseline.
    old_y = np.flatnonzero((parent.alpha >= .5).any(axis=1))[0]
    new_y = np.flatnonzero((glyph.alpha >= .5).any(axis=1))[0]
    x = (pw - w) // 2
    y = old_y - new_y
    if x < 0 or y < 0 or y + h > ph:
        return None
    alpha = np.zeros_like(parent.alpha)
    alpha[y:y+h, x:x+w] = glyph.alpha
    return alpha


def _check_saved_size(plan, original, saved, core):
    edit = _edit.get()
    if not edit.size_targets:
        return
    reg = plan.registration
    moved = set()
    for move in plan.moves:
        l, t, r, b = reg.clusters[move.cluster].bbox
        dx, dy = move.shift
        moved.add((l+dx, t+dy, r+dx, b+dy))
    for char, box in plan.placements:
        if char not in edit.size_targets or box in moved:
            continue
        l, t, r, b = box
        if np.array_equal(original[t:b,l:r], saved[t:b,l:r]):
            continue
        mask = core[t:b,l:r] & ~reg.foreign[t:b,l:r]
        body = _body_size(np.rot90(mask, k=(-reg.frame.glyph_rot//90) % 4))
        width, height = edit.size_targets[char]
        if (body is None or abs(body[0]-width) > synth.advance_tolerance(width)
                or abs(body[1]-height) > scancheck._height_tolerance(height)):
            edit.size_readback_ok = False
            return


def measured_draw(renderer, char, original):
    edit = _edit.get()
    if edit is None or renderer.source_registration is None:
        return original
    line = renderer.stroke_line
    reg = renderer.source_registration
    if line is None and (reg.frame.glyph_rot or reg.frame.advance != "x"):
        line = _column_line(renderer, char, _line_key(renderer.source_window, reg))
    elif line is None and renderer.source_window is not None:
        # A U26 readback replay uses r41's stock directly. Reuse only the
        # source evidence established by this edit at the identical location.
        w = renderer.source_window
        prefix = (edit.index, w.revision, _line_key(w, reg))
        previous = [line if line.evidence is not None else None
                    for site, line in _revision.get().lines.items() if site[:3] == prefix]
        if len(previous) == 1:
            line = previous[0]
    if line is None:
        return original
    key = (line.key, char)
    request = (edit.requests or {}).get(key)
    glyph, selection = _weight_glyph(renderer, char, original, line, request) if request else (original, None)
    edit.draws[key] = line, selection
    return glyph


def _placement_lines(before, plan):
    edit = _edit.get()
    key = _line_key(before, plan.registration)
    matches = {}
    for (source, char), entry in edit.draws.items():
        if source[0] != key[0]:
            continue
        # Registration can tighten a box when the writer reopens its local
        # window. Require the same selected native ink, with an unambiguous line.
        left, top = max(source[1], key[1]), max(source[2], key[2])
        right, bottom = min(source[3], key[3]), min(source[4], key[4])
        def centre_inside(rect):
            return (2*left <= rect[1]+rect[3] < 2*right and
                    2*top <= rect[2]+rect[4] < 2*bottom)
        if not (centre_inside(source) and centre_inside(key)):
            continue
        matches[char] = entry if char not in matches else None
    return matches


def stroke_targets(before, plan):
    lines = _placement_lines(before, plan)
    retained = set()
    for move in plan.moves:
        l, t, r, b = plan.registration.clusters[move.cluster].bbox
        dx, dy = move.shift
        retained.add((l+dx,t+dy,r+dx,b+dy))
    result = {}
    for i, (char, box) in enumerate(plan.placements):
        if lines.get(char) and tuple(box) not in retained:
            line, selection = lines[char]
            result[i] = line.evidence, bool(selection)
    return result


@dataclass(frozen=True)
class _Cell:
    char: str
    box: tuple
    moved_from: tuple | None
    samples: bytes
    source_exact: bool


@dataclass(frozen=True)
class _Layout:
    cells: tuple
    peer_moves: frozenset
    axis: int
    pitch: float | None


def _observe_layout(before, plan, original, saved):
    """Snapshot the writer's actual placements and decoded ink in document coordinates."""
    ox, oy = before.origin
    def absolute(box):
        l, t, r, b = box
        return l+ox, t+oy, r+ox, b+oy

    # The verifier has already checked the native ink of each rigid move.
    moves = {}
    for move in plan.moves:
        source = absolute(plan.registration.clusters[move.cluster].bbox)
        l, t, r, b = source
        dx, dy = move.shift
        moves[l+dx, t+dy, r+dx, b+dy] = source
    cells = []
    for char, box in plan.placements:
        l, t, r, b = box
        patch = saved[t:b, l:r]
        dest = absolute(box)
        cells.append(_Cell(char, dest, moves.pop(dest, None), sha256(patch.tobytes()).digest(),
                           np.array_equal(patch, original[t:b, l:r])))
    metrics = plan.metrics
    pitch = (metrics.pitch or 0.) if metrics and metrics.mono else None
    _edit.get().layout = _Layout(tuple(cells), frozenset(moves.items()),
                                 int(plan.registration.frame.advance == "y"), pitch)


def _keeps_pitch(line, pitch, axis, original, proposed, advance):
    # Use registered body centres, as in the writer's fixed-pitch measurement.
    # Each projects the same lattice onto the incumbent's cell, including
    # when an edit has inserted a run longer than the original word.
    centre = (original[axis]+original[axis+2])/2
    projected = []
    for _, _, box in line.samples:
        if box is not None:
            source = line.origin[axis] + (box[axis]+box[axis+2])/2
            projected.append(source + round((centre-source)/pitch)*pitch)
    if not projected:
        return False
    tolerance = synth.advance_tolerance(pitch)
    new_centre = (proposed[axis]+proposed[axis+2])/2
    return (abs(advance-pitch) <= tolerance
            and abs(new_centre-float(np.median(projected))) <= tolerance)


def _keeps_layout(parent, trial, changed):
    if (parent is None or trial is None or parent.peer_moves != trial.peer_moves or parent.pitch != trial.pitch
            or parent.axis != trial.axis or len(parent.cells) != len(trial.cells)):
        return False
    for i, (old, new) in enumerate(zip(parent.cells, trial.cells)):
        if old.char != new.char:
            return False
        if i in changed:
            if old.moved_from is not None or new.moved_from is not None:
                return False
            if old.source_exact and (old.box != new.box or old.samples != new.samples):
                return False
            line, selection = changed[i]
            if parent.pitch is not None:
                if parent.pitch <= 0 or not _keeps_pitch(line, parent.pitch, parent.axis,
                                                         old.box, new.box, selection["advance"]):
                    return False
        elif old.box != new.box or old.moved_from != new.moved_from or old.samples != new.samples:
            # The retained-run fitter can put previously displaced source ink
            # back at its exact original position (e.g. after removing an overhang).
            if not (old.moved_from == new.box and new.moved_from is None and new.source_exact):
                return False
    return True


def readback(inputs, verdict):
    edit = _edit.get()
    if edit is None:
        return
    readings = verdict.get("stroke_readback", ())
    if edit.changed_weight():
        if len(inputs) != 1 or verdict.get("ok") is not True:
            raise _RetryWeight(edit.index, {})
        lines = _placement_lines(inputs[0].before, inputs[0].plan)
        checked = set()
        changed = {}
        for reading in readings:
            char = reading["char"]
            entry = lines.get(char)
            if not entry or not entry[1]:
                continue
            key = entry[0].key, char
            parent = edit.requests[key]
            if (reading["placement"] not in parent["placements"] or not reading["within_tolerance"]
                    or reading["ink_width"] > parent["ink_width"]
                    or reading["ink_height"] != parent["ink_height"]
                    or reading["components"] > outline_components(entry[1]["face"], char)):
                raise _RetryWeight(edit.index, {})
            reading["selection"] = entry[1]
            changed[reading["placement"]] = entry
            checked.add(key)
        if checked != {key for key, (_, changed) in edit.draws.items() if changed}:
            raise _RetryWeight(edit.index, {})
        parent_layout = next(iter(edit.requests.values()))["layout"]
        if not _keeps_layout(parent_layout, edit.layout, changed):
            raise _RetryWeight(edit.index, {})
        edit.weight_checked = True
    if verdict.get("ok") is not True:
        if edit.index in _revision.get().resized:
            raise _RetrySize(edit.index)
        reject_unverified_tail(inputs)
    if edit.incumbent:
        if verdict.get("ok") is not True:
            raise _RetryFace(edit.index, False)
        edit.checked = True
    elif edit.incumbent is None and any(g.plan.switched_face for g in inputs):
        if any(f["code"] == "style_mismatch" for f in verdict["failures"]):
            raise _RetryFace(edit.index, True)
    # Finish U26's own face retries first. Only the actual saved-parent
    # stroke, measured against registered peers, can start a weight trial.
    if edit.requests is None and readings and len(inputs) == 1:
        lines = _placement_lines(inputs[0].before, inputs[0].plan)
        requests = {}
        for reading in readings:
            entry = lines.get(reading["char"])
            if entry and reading["status"] == "measured" and not reading["within_tolerance"]:
                line = entry[0]
                key = line.key, reading["char"]
                if key not in requests:
                    requests[key] = dict(reading, layout=edit.layout, placements=set(),
                                         round_controls=_round_controls(line, inputs[0].before, inputs[0].plan))
                requests[key]["placements"].add(reading["placement"])
        if requests:
            raise _RetryWeight(edit.index, requests)


def choose(renderer, window, reg, chars, parts, hints, held, revision, cache):
    _observe_line(renderer, window, reg, chars, parts, hints, held)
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


# Raised inside a verified write to ask for another attempt: not a refusal.
RETRIES = (_RetryFace, _RetryWeight, _RetryWithoutTail)
