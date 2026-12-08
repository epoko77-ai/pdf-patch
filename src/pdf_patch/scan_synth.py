"""Edit-local grapheme registration and raster synthesis from aggregate line measurements."""
from __future__ import annotations

import io
import math
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from . import fonts, morph, scan_move
from .scan_types import Box, Cluster, LineMetrics, Registration, ScanRefusal, Window


def graphemes(text: str) -> list[str]:
    """Keep combining marks, Hangul jamo, emoji modifiers and joiner sequences together."""
    result = []
    for ch in text:
        cp = ord(ch)
        join = (unicodedata.category(ch).startswith("M") or ch == "\u200d"
                or 0x1f3fb <= cp <= 0x1f3ff or 0xe0020 <= cp <= 0xe007f)
        if result:
            prev = result[-1]
            join |= (prev.endswith("\u200d") or
                     len(unicodedata.normalize("NFC", prev+ch)) < len(unicodedata.normalize("NFC", prev))+1 or
                     0x1f1e6 <= cp <= 0x1f1ff and len(prev) == 1 and 0x1f1e6 <= ord(prev) <= 0x1f1ff)
        if result and join:
            result[-1] += ch
        else:
            result.append(ch)
    return result


def alignment(old: list[str], new: list[str]) -> dict[int, int]:
    """Map output indices to source indices in a longest ordered common subsequence."""
    a = [unicodedata.normalize("NFC", c) for c in old]
    b = [unicodedata.normalize("NFC", c) for c in new]
    # Hunt–Szymanski: sparse matches, with earlier output occurrences preferred on ties.
    prefix = 0
    while prefix < min(len(a), len(b)) and a[prefix] == b[prefix]:
        prefix += 1
    # Keep a common suffix in one piece when an alternative LCS would insert
    # an extra copy of its first character into a physically joined source run.
    end_a, end_b = len(a), len(b)
    while end_a > prefix and end_b > prefix and a[end_a-1] == b[end_b-1]:
        end_a -= 1
        end_b -= 1
    if len(a)-end_a == 1:
        # One matching letter has no tracking relationship to preserve.
        end_a, end_b = len(a), len(b)
    indices = {}
    for j in range(prefix, end_b):
        c = b[j]
        indices.setdefault(c, []).append(j)
    ends, paths = [], []
    for i in range(prefix, end_a):
        for j in reversed(indices.get(a[i], ())):
            k = bisect_left(ends, j)
            node = (i, j, paths[k-1] if k else None)
            if k == len(ends):
                ends.append(j)
                paths.append(node)
            elif j < ends[k]:
                ends[k], paths[k] = j, node
    matches = {j: j for j in range(prefix)}
    matches.update((end_b+k, end_a+k) for k in range(len(a)-end_a))
    node = paths[-1] if paths else None
    while node is not None:
        i, j, node = node
        matches[j] = i
    return matches


def glyph_class(ch: str) -> str:
    c = unicodedata.normalize("NFC", ch)[0]
    if unicodedata.east_asian_width(c) in ("W", "F"):
        return "cjk"
    if c.isdigit():
        return "digit"
    if c.isupper():
        return "cap"
    if c in "bdfhiklt":
        return "asc"
    if c in "gjpqy":
        return "desc"
    return "x" if c.islower() else "other"


def _depth(window: Window, reg: Registration):
    raw = window.layers[window.ink_layer]
    if window.kind == "mrc":
        return raw.astype(float)*255, 0.
    tile = raw.reshape(*window.shape, -1)
    stock = scan_move._paper_model(tile, reg.snapped)
    depth = np.abs(tile.astype(np.int16)-stock).max(axis=2)
    quiet = depth[reg.labels == 0]
    return depth, float(np.median(quiet)/.6745) if quiet.size else 0.


def _runs(mask):
    return np.flatnonzero(np.diff(np.pad(mask.astype(bool), 1))).reshape(-1, 2)


def _separate_bodies(stats, text, height):
    """Identify distinct, ordered Latin bodies despite overlapping horizontal bearings."""
    if any(glyph_class(c) == "cjk" or not c.isalnum() for c in text):
        return None
    bodies = sorted((i for i, s in enumerate(stats, 1) if s[3] >= .34*height),
                    key=lambda i: stats[i-1, 0] + .5*stats[i-1, 2])
    if len(bodies) != len(text):
        return None
    for i, j in zip(bodies, bodies[1:]):
        x, _, w, _, _ = stats[i-1]
        z, _, v, _, _ = stats[j-1]
        if x+w-z > .45*min(w, v):
            return None
    return bodies


def source_parts(window: Window, reg: Registration, text: list[str], boxes=()) -> dict[tuple[int, ...], Cluster]:
    """Assign whole bodies and their fringe to ordered source cells; record physical joins."""
    if not text or not reg.own.any():
        return {}
    x, y, r, b = scan_move._bounds(reg.own)
    sl = np.s_[y:b, x:r]
    own = reg.own[sl]
    depth, _ = _depth(window, reg)
    v = depth[sl]
    core = own & (v >= max(1., .45*np.percentile(v[own], 93)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    if n <= 1:
        return {}
    # Disjoint vertical projections give exact gutters, including dotted letters.
    # When projections overlap, prefer actual character hints. For unlabelled
    # touching print, place boundaries in narrow valleys near the expected cells.
    bodies = stats[1:]
    eligible = (bodies[:, 4] >= max(1., .004*(b-y)**2))
    columns = np.zeros(r-x, bool)
    for left, _, width, _, _ in bodies[eligible]:
        columns[left:left+width] = True
    runs = _runs(columns)
    separate = None
    column_ids = None
    if reg.frame.glyph_rot in (90,270) and all(glyph_class(c) == "cjk" for c in text):
        cells = column_cells(core)
        if cells:
            column_ids = _column_labels(core, cells, text, reg.frame.glyph_rot)
            if column_ids is None and len(cells) > len(text):
                raise ScanRefusal("ambiguous_target", {"reason": "unregistered_column_letters"})
    if column_ids is not None:
        cuts = [z for _,z in cells[:-1]]
    elif len(runs) == len(text):
        cuts = (runs[1:, 0] + runs[:-1, 1])/2
    elif (separate := _separate_bodies(bodies, text, b-y)) is not None:
        parts = bodies[np.asarray(separate)-1]
        cuts = (parts[:-1, 0]+parts[:-1, 2]+parts[1:, 0])/2
    elif len(boxes) == len(text) and all(a[0] < z[0] for a, z in zip(boxes, boxes[1:])):
        cuts = []
        gutters = _runs(~core.any(axis=0))
        midpoints = gutters.mean(axis=1)
        for a, z in zip(boxes, boxes[1:]):
            cut = (a[2]+z[0])/2-x
            # OCR bearings can put the box edge inside a detached body (or a
            # speck on striped stock). A nearby empty column proves separation.
            reach = .22*min(a[2]-a[0], z[2]-z[0])
            nearby = midpoints[np.abs(midpoints-cut) <= reach]
            cuts.append(nearby[np.argmin(abs(nearby-cut))] if nearby.size else cut)
    else:
        pitch = (r-x)/len(text)
        projection = core.sum(axis=0)
        cuts = []
        for i in range(1, len(text)):
            center = i*pitch
            low, high = max(0, int(center-.38*pitch)), min(r-x, math.ceil(center+.38*pitch))
            candidates = np.arange(low, high)
            cost = projection[low:high] + abs(candidates-center)/max(1., pitch)
            cuts.append(candidates[np.argmin(cost)])
    # Fringe can bridge two otherwise distinct stems on JPEG. Assign each
    # fringe sample to the nearest physical core on the native grid.
    _, nearest = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(nearest.max()+1, np.int32)
    lut[nearest[core]] = labels[core]
    attached = lut[nearest] * own
    owners = []
    for idx in range(1, n):
        left, top, width, tall, _ = stats[idx]
        if separate is not None and idx in separate:
            owners.append({separate.index(idx)})
            continue
        if not eligible[idx-1]:
            # A detached dot or background speck can cross a boundary between
            # bodies. Its own mask travels intact, but cannot weld those bodies.
            owners.append({int(np.searchsorted(cuts, left+width/2))})
            continue
        cols = left + np.nonzero(labels[top:top+tall,left:left+width] == idx)[1]
        slots, counts = np.unique(np.searchsorted(cuts, cols+.5), return_counts=True)
        # A bearing may overhang a neighbouring cell. A fused letter pair has
        # a substantial ink body on both sides of the cut.
        ids = slots[counts >= max(1, .16*len(cols))]
        if len(ids) == 0:
            ids = [int(np.searchsorted(cuts, left+width/2))]
        # A connected component reaching both sides of a narrow letter
        # physically crosses that intervening cell, even if its area is small.
        owners.append(set(range(int(ids[0]), int(ids[-1])+1)))
    # Detached components belonging to one of the fused cells travel together.
    groups = []
    for ids in owners:
        matching = [g for g in groups if g & ids]
        for g in matching:
            ids = ids | g
            groups.remove(g)
        groups.append(ids)
    if window.kind not in ("bilevel", "mrc") and len(groups) > 1:
        # A half-contrast valley can separate two centres even though the
        # printed shoulders are physically joined. Keep the shoulder with
        # both letters, and reserve the fusion exception for native ink.
        shoulder = own & (v >= max(6., .32*np.percentile(v[own], 90)))
        _, connected = cv2.connectedComponents(shoulder.astype(np.uint8))
        touching = {}
        for i, ids in enumerate(owners, 1):
            for label in np.unique(connected[labels == i]):
                if label:
                    touching.setdefault(int(label), set()).update(ids)
        for joined in touching.values():
            matches = [g for g in groups if g & joined]
            if len(matches) > 1:
                for g in matches:
                    groups.remove(g)
                groups.append(set.union(*matches))
    parts = {}
    for group in groups:
        mask = np.isin(attached, [i for i, ids in enumerate(owners, 1) if ids & group])
        l, t, right, bottom = scan_move._bounds(mask)
        box = (x+l, y+t, x+right, y+bottom)
        indices = group if column_ids is None else {
            column_ids[i] if column_ids[i] is not None else -1 for i in group}
        if indices != {-1}:
            parts[tuple(sorted(indices))] = Cluster(box, mask[t:bottom,l:right].copy(), "peer", 0)
    if reg.frame.glyph_rot or reg.frame.advance != "x":
        from . import scan_face
        scan_face.observe_column(window, reg, text, parts, depth)
    return parts


def _peer_bodies(labels, stats, box, band, height):
    """Snap a text hint to complete nearby components on this line."""
    x, y, right, bottom = box
    lo, hi = band
    ids = []
    for i, (l, t, w, h, area) in enumerate(stats[1:], 1):
        if not x <= l+w/2 < right or t >= bottom or t+h <= y:
            continue
        if not lo-.22*height < t+h/2 < hi+.22*height or h > 1.65*height or w > 2*height:
            continue
        if area >= max(1., .0008*height**2):
            ids.append(i)
    if not ids:
        return None
    components = stats[ids]
    l,t = components[:,:2].min(axis=0)
    r,b = (components[:,:2]+components[:,2:4]).max(axis=0)
    if t == 0 or b == labels.shape[0]:
        return None
    return np.isin(labels[t:b,l:r], ids), l, t


def _labelled_cells(mask, word):
    """Pair a word's graphemes with columns separated by measured paper gutters."""
    chars = graphemes(word)
    runs = _runs(mask.any(axis=0))
    if len(chars) > 1 and all(glyph_class(ch) == "cjk" for ch in chars):
        # A Hangul cell can contain multiple detached jamo. Internal gutters
        # near typographic cell boundaries separate syllables in the source.
        gutters = (runs[1:, 0]+runs[:-1, 1])/2
        pitch = mask.shape[1]/len(chars)
        cuts = [min(gutters, key=lambda z: abs(z-i*pitch), default=-mask.shape[1])
                for i in range(1, len(chars))]
        if all(abs(cut-i*pitch) < .29*pitch for i, cut in enumerate(cuts, 1)):
            edges = [0, *map(round, cuts), mask.shape[1]]
            runs = list(zip(edges, edges[1:]))
    return zip(chars, runs) if len(chars) == len(runs) else ()


def column_cells(mask, *, touching_edges=False):
    """Find equally spaced upright syllables from native paper in a rotated column."""
    runs = _runs(mask.any(axis=0))
    if len(runs) < 2:
        return [(0, mask.shape[1])] if mask.any() else []
    h, w = mask.shape
    gaps = runs[1:, 0]-runs[:-1, 1]
    mid = (runs[1:, 0]+runs[:-1, 1])/2
    if touching_edges:
        # Two disconnected syllables can occupy adjacent x columns without a
        # single empty column. A cut between them must cross no native body.
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        joins = np.zeros(w+1, np.int32)
        for l, _, width, _, _ in stats[1:]:
            joins[l+1] += 1
            joins[l+width] -= 1
        cols = mask.any(axis=0)
        edges = 1+np.flatnonzero((np.cumsum(joins)[1:w] == 0) & cols[:-1] & cols[1:])
        if not len(edges):
            return []
        mid = np.concatenate((mid, edges))
        gaps = np.concatenate((gaps, np.zeros(len(edges))))
        order = np.argsort(mid)
        mid, gaps = mid[order], gaps[order]
    choices = []
    for count in range(max(1, int(w/(2.2*h))), min(len(mid)+1, int(w/(.55*h))+1)+1):
        pitch = w/count
        ideal = np.arange(1, count)*pitch
        # Wide gutters provide stronger evidence than one missing sample
        # inside a jamo. Permit a little irregularity from scan registration.
        div = [int(np.argmin(abs(mid-x)/pitch-.2*np.minimum(gaps/pitch, .5))) for x in ideal]
        if len(set(div)) != len(div) or (len(div) and np.max(abs(mid[div]-ideal)) > .38*pitch):
            continue
        cuts = [0, *np.rint(mid[div]).astype(int), w]
        cells = list(zip(cuts, cuts[1:]))
        cost = []
        for l,r in cells:
            y,x = np.where(mask[:, l:r])
            if not len(x):
                break
            aspect = (np.ptp(x)+1)/(np.ptp(y)+1)
            inner = gaps[(mid > l) & (mid < r)]
            # Two syllables in one cell have a wide aspect and a broad
            # interior crossing of paper; a split syllable is usually narrow.
            penalty = max(0., .60-aspect, aspect-1.35)*2 + .45*abs(math.log(aspect))
            cost.append(penalty + (2*max(0., inner.max()/pitch-.15) if len(inner) else 0.))
        if len(cost) == count:
            drift = np.mean(abs(mid[div]-ideal))/pitch if div else 0.
            choices.append((float(np.mean(cost)+.4*max(cost)+1.2*drift), cells))
    choices.sort(key=lambda v: v[0])
    if not choices or choices[0][0] > 1.0 or (len(choices) > 1 and choices[1][0]-choices[0][0] < .2):
        return [] if touching_edges else column_cells(mask, touching_edges=True)
    return choices[0][1]


def _column_labels(core, cells, chars, rot):
    """Locate an incomplete OCR spelling on whole, already measured syllable cells."""
    if len(cells) == len(chars):
        return list(range(len(chars)))
    if not chars or len(cells) < len(chars):
        return None

    def signature(mask):
        l,t,r,b = scan_move._bounds(mask)
        a = cv2.resize(mask[t:b,l:r].astype(np.float32), (32,32), interpolation=cv2.INTER_AREA)
        a = cv2.GaussianBlur(a, (0,0), 1.3)
        return a.ravel()/max(1.e-6, np.linalg.norm(a))

    # A single fixed OFL recognition template locates an omitted cell. No
    # face is selected from a source letter, and source masks are edit-local.
    face = _pil("NanumMyeongjo-Regular.ttf", 64)
    templates = []
    for c in chars:
        if not _stock("NanumMyeongjo-Regular.ttf").has_glyph(ord(c[0])):
            return None
        old = face.getmask(c, mode="L")
        templates.append(signature(np.asarray(old).reshape(old.size[::-1]) >= 128))
    observed = [signature(np.rot90(core[:,l:r], -rot//90)) for l,r in cells]
    scores = np.asarray(templates) @ np.asarray(observed).T

    # Each OCR grapheme consumes one optical cell. Extra optical cells may be
    # omitted by OCR, but two physical bodies can never own one retained glyph.
    n, m = scores.shape
    weight = np.full((n+1,m+1), -np.inf)
    weight[0, :] = 0.
    matched = np.zeros((n+1,m+1), bool)
    for i in range(1,n+1):
        for j in range(i,m+1):
            take = weight[i-1,j-1]+scores[i-1,j-1]
            matched[i,j] = take >= weight[i,j-1]
            weight[i,j] = take if matched[i,j] else weight[i,j-1]
    indices = [None]*m
    i, j = n, m
    while i and j:
        if matched[i,j]:
            indices[j-1] = i-1
            i -= 1
        j -= 1
    if i or weight[n,m]/n < .55:
        return None
    return indices


def advance_tolerance(pitch):
    """Native tolerance used to recognize equal measured advances."""
    return max(1., .09*pitch)


def _fixed_pitch(parts, height):
    """Require equally spaced centres across bodies with visibly different widths."""
    parts = sorted(parts, key=lambda s: s[0])
    steps = np.diff([s[0]+s[2]/2 for s in parts])
    steps = steps[(steps > .25*height) & (steps < 1.35*height)]
    if len(steps) < 4:
        return None
    pitch = float(np.median(steps))
    widths = [s[2] for s in parts]
    if max(widths)-min(widths) >= .22*pitch and np.mean(abs(steps-pitch) <= advance_tolerance(pitch)) >= .8:
        return pitch
    return None


def _edge_sigma(depth, line, peak):
    """Estimate extra Gaussian spread from native 10–90% straight-edge profiles."""
    if not line.any() or peak < 5:
        return 0.
    l,t,r,b = scan_move._bounds(line)
    crop = np.s_[max(0,t-10):b+10,max(0,l-10):r+10]
    contrast = depth[crop].astype(np.float32)/peak
    mask = line[crop]
    widths = []
    for samples, ink in ((contrast, mask), (contrast.T, mask.T)):
        for v, m in ((samples, ink), (samples[:,::-1], ink[:,::-1])):
            ys, xs = np.nonzero((v[:,:-1] < .5) & (v[:,1:] >= .5) & m[:,1:])
            # At steeply oblique or intersecting edges the scanline overstates
            # edge blur. The neighbouring rows should show the same transition.
            stride = max(1, len(ys)//256)
            for y,x in zip(ys[::stride], xs[::stride]):
                if y <= 0 or y+1 >= len(v) or x == 0 or x+2 >= v.shape[1]:
                    continue
                if np.max(np.abs(v[y-1,x:x+2]-v[y+1,x:x+2])) > .3:
                    continue
                profile = v[y]
                a, e = x, x+1
                while a > 0 and x-a < 8 and profile[a] > .1:
                    a -= 1
                while e+1 < len(profile) and e-x < 9 and profile[e] < .9:
                    e += 1
                if profile[a] > .1 or profile[e] < .9 or np.any(np.diff(profile[a:e+1]) < -.08):
                    continue
                low = a + (.1-profile[a])/max(.001,profile[a+1]-profile[a])
                high = e - (profile[e]-.9)/max(.001,profile[e]-profile[e-1])
                widths.append(high-low)
    if not widths:
        return 0.
    # Area downsampling of our stock outlines already supplies a pixel aperture.
    sigma = np.median(widths)/2.563
    return float(math.sqrt(max(0., sigma*sigma-.42**2)))


def _line_components(core, snapped):
    l, t, r, b = snapped
    height = max(1., b-t)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    near = [s for s in stats[1:] if .3*height <= s[3] <= 1.65*height
            and s[1] < b and s[1]+s[3] > t and s[2] <= 2*height]
    return labels, stats, near


def _line_mask(core, near, own):
    line = np.zeros_like(core)
    for x,y,w,h,_ in near:
        line[y:y+h, x:x+w] |= core[y:y+h, x:x+w]
    return line if line.any() else own & core


def _held_out_stems(depth, reg, cell):
    """Measure r41's two line pens on the native samples outside one owned cell."""
    from .clone_edit import _measure_stem_hv
    from . import scan_face
    scan_face.exclude_held_size_sample(reg, cell)
    remaining = reg.own.copy()
    patch = scan_move._slice(cell.bbox)
    remaining[patch] &= ~cell.mask
    samples = depth[remaining]
    if not samples.size:
        _, t, _, b = reg.snapped
        samples = depth[t:b][(reg.labels[t:b] != 0) & ~reg.own[t:b]]
    peak = float(np.percentile(samples, 95)) if samples.size else 255.
    core = depth >= max(5., .5*peak)
    core[patch] &= ~cell.mask
    _, _, near = _line_components(core, reg.snapped)
    return _measure_stem_hv(_line_mask(core, near, remaining))


def _adapter(window, reg, hints):
    """T1 measurement adapter over the scanstyle stem, edge and body measurements."""
    from . import clone_edit as ce
    depth, noise = _depth(window, reg)
    vals = depth[reg.own]
    peak = float(np.percentile(vals, 95)) if vals.size else 255.
    core = depth >= max(5., .5*peak)
    l, t, r, b = reg.snapped
    height = max(1., b-t)
    labels, stats, near = _line_components(core, reg.snapped)
    measured = []
    full_ascenders = {False: [], True: []}
    for group, (word, (x, y, right, bottom)) in enumerate(hints):
        if bottom <= t or y >= b or x >= right or y >= bottom:
            continue
        own = x < r and right > l
        snapped = _peer_bodies(labels, stats, (x,y,right,bottom), (t,b), height)
        if snapped is None:
            continue
        mask, x, y = snapped
        if own:
            mask &= reg.own[y:y+mask.shape[0],x:x+mask.shape[1]]
        for c, (a, e) in _labelled_cells(mask, word):
            rows = np.nonzero(mask[:,a:e])[0]
            if rows.size and (glyph_class(c) != "cjk" or ce._is_full_height_cjk(c)):
                measured.append((glyph_class(c), int(rows.min())+y, int(rows.max())+y+1,
                                 own, x+(a+e)/2, group))
                if glyph_class(c) == "asc" and c != "t":
                    full_ascenders[own].append(int(np.ptp(rows))+1)
    # A touching pair can invalidate a word-level projection even though most
    # letters have complete, independently labelled bodies. Their size and
    # baseline distinguish a stamp from small form print on the same row.
    for group, (word, box) in enumerate(hints):
        if not (word.isascii() and word.isalpha() and box[0] < r and box[2] > l
                and box[1] < b and box[3] > t) or any(o and i==group for _,_,_,o,_,i in measured):
            continue
        classes = [glyph_class(c) for c in word]
        if not {"x", "asc", "cap"}.issubset(classes):
            continue
        singles, joined = [], []
        for ids, body in source_parts(window, reg, list(word)).items():
            if ids[0] < 0:
                continue
            cl, ct, cr, cb = body.bbox
            ink = core[ct:cb,cl:cr] & body.mask
            _, _, segments, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
            if len(segments) != 2:
                continue
            x,y,w,h,_ = segments[1]
            low, high = ct+y, ct+y+h
            if low <= 0 or high >= window.shape[0] or low < box[1]-.10*height or high > box[3]+.10*height:
                continue
            record = (classes[ids[0]], low, high, True, cl+x+w/2, group)
            if len(ids) == 1 and classes[ids[0]] in {"x","asc","cap"}:
                singles.append((word[ids[0]], record))
            elif {classes[i] for i in ids} == {"cap", "x"}:
                joined.append(record)
        if len(singles) < 3 or len({s[0] for _,s in singles}) < 2:
            continue
        bottoms = [s[2] for _,s in singles]
        if np.ptp(bottoms) > max(2., .13*height):
            continue
        measured.extend(s for _,s in singles)
        tall = [s[2]-s[1] for c,s in singles if s[0] in {"cap","asc"} and c != "t"]
        full_ascenders[True].extend(s[2]-s[1] for c,s in singles if s[0] == "asc" and c != "t")
        for _,low,high,own,cx,i in joined:
            if tall and .85*np.median(tall) <= high-low <= 1.18*np.median(tall) and abs(high-np.median(bottoms)) <= .13*height:
                measured.append(("cap",low,high,own,cx,i))
    bases = [(cx,z,i) for cls,_,z,_,cx,i in measured if cls in ("x", "asc", "cap", "digit")]
    feet = [(x+w/2, y+h, int((x+w/2)//(2*height))) for x,y,w,h,_ in near]
    skew = scan_move._peer_skew(bases or feet, height, reg.frame.skew)
    reg = replace(reg, frame=replace(reg.frame, skew=skew))
    slope = math.tan(skew)
    observations = np.asarray([z-cx*slope for cx,z,_ in bases or feet])
    if observations.size:
        bins, counts = np.unique(np.rint(observations), return_counts=True)
        mode = bins[counts.argmax()]
        baseline = float(np.median(observations[np.abs(observations-mode) <= 1.]))
    else:
        baseline = b-(l+r)/2*slope
    heights, sources = {}, {}
    for cls in ("x", "cap", "asc", "desc", "digit", "cjk"):
        for own, name in ((False, "peer"), (True, "own")):
            obs = [(z-baseline-cx*slope if cls == "desc" else z-y)
                   for k,y,z,o,cx,_ in measured if k == cls and own == o]
            if cls == "asc" and full_ascenders[own]:
                # A t generally ends between x-height and a full ascender.
                # A visible full ascender (including the dot of i) takes priority.
                obs = full_ascenders[own]
            if obs and np.median(obs) > 0:
                heights[cls], sources[cls] = float(np.median(obs)), name
                break
        else:
            heights[cls], sources[cls] = None, "unknown"
    # A damaged dictionary hint can still identify a clean, complete capital
    # or digit in the original word. Exclude fragments, ink touching the window
    # edge and components protruding from the OCR word (e.g. a handwritten
    # line joined to X). A sparse speckle cannot set the top or baseline.
    for word, box in hints:
        chars = graphemes(word.strip())
        if not chars or not all(glyph_class(c) in ("digit", "cap") for c in chars):
            continue
        if not (box[0] < r and box[2] > l and box[1] < b and box[3] > t):
            continue
        controls = {"cap": [], "digit": []}
        dominant = max(1, min(box[3]-box[1], b-t))
        for ids, body in source_parts(window, reg, chars).items():
            if len(ids) != 1:
                continue
            cl,ct,cr,cb = body.bbox
            mask = core[ct:cb,cl:cr] & body.mask
            _, _, components, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            substantial = [s for s in components[1:] if s[3] >= .45*dominant
                           and s[4] >= max(3., .06*s[2]*s[3])]
            if len(substantial) != 1:
                continue
            x,y,w,h,_ = substantial[0]
            top, bottom = ct+y, ct+y+h
            if top == 0 or bottom == window.shape[0] or top < box[1]-.12*dominant or bottom > box[3]+.12*dominant:
                continue
            controls[glyph_class(chars[ids[0]])].append(float(h))
        for cls, values in controls.items():
            if values and sources[cls] != "peer":
                heights[cls], sources[cls] = float(np.median(values)), "own"
    # Unlabelled bodies still supply a baseline and upper/lower tiers. In
    # typewriter print lowercase ascenders often stand distinctly above the
    # capitals. Preserve those two high modes instead of pooling them.
    peers = [s for s in near if s[0]+s[2] <= l or s[0] >= r]
    visible = np.array([h for x,y,w,h,_ in peers if abs(y+h-baseline-(x+w/2)*slope) <= .09*height])
    has_latin = any(cls in ("x","asc","desc","cap","digit") for cls,*_ in measured)
    if len(visible) and (has_latin or not any(glyph_class(c) == "cjk" for word,_ in hints for c in word)):
        xheight = heights["x"] or np.percentile(visible, 25)
        upper = visible[visible > 1.16*xheight]
        if len(upper):
            # Restrict the taller tier to the dominant full-height band.
            upper = upper[upper >= .88*np.median(upper)]
            classes = {"cap": np.quantile(upper, .25, method="lower"),
                       "asc": np.quantile(upper, .75, method="higher")}
            lower = visible[visible <= 1.16*xheight]
            if len(lower):
                classes["x"] = np.median(lower)
            for cls, value in classes.items():
                if heights[cls] is None:
                    heights[cls], sources[cls] = float(value), "peer"
    line = _line_mask(core, near, reg.own)
    crop = line[scan_move._slice(scan_move._bounds(line))] if line.any() else core
    if crop.size == 0:
        crop = np.zeros((1,1), bool)
    sv, sh = ce._measure_stem_hv(crop)
    # Constant centre pitch across visibly different body widths is evidence
    # of a typewriter face. Word gaps and dots do not vote.
    pitch = _fixed_pitch(near, height)
    mono = pitch is not None
    serif = bool(mono or (sv and sh and sh < .73*sv))
    raw = window.layers[window.ink_layer]
    colour_samples = None
    if window.kind == "mrc":
        if "fg" in window.layers and line.any():
            iy, ix = scan_move.layer_indices(window, "fg", *np.nonzero(line))
            colour_samples = window.layers["fg"][iy,ix]
    else:
        dark = line & (depth >= .9*peak)
        if dark.any():
            colour_samples = raw[dark]
    colour, spread = (0.,), 0.
    if colour_samples is not None:
        from .scancheck import _ciede2000_batch
        samples = colour_samples.reshape(len(colour_samples), -1)
        colour = tuple(np.median(samples, axis=0))
        samples = samples[::max(1,len(samples)//2048)]
        spread = float(np.percentile(_ciede2000_batch(samples, np.asarray(colour)), 90))
    bilevel = window.kind in ("bilevel", "mrc")
    blur = 0. if bilevel else _edge_sigma(depth,line,peak)
    metrics = LineMetrics(baseline, heights, sources, sh, sv, colour, spread, blur, noise, pitch if mono else None,
                          mono, serif, heights["x"] or height*.72, bilevel)
    if heights["asc"] and not full_ascenders[sources["asc"] == "own"] and any(k == "asc" for k,*_ in measured):
        latin, _ = stock_faces(metrics)
        face = _pil(latin,256)
        def natural_height(c):
            _,y,_,b = face.getbbox(c,anchor="ls")
            return b-y
        heights["asc"] *= natural_height("h")/natural_height("t")
    return reg, metrics


def _registered_capital_line(reg, hint, hints):
    """Keep detached marks outside a corroborated run of plain capital bodies fixed."""
    if reg.frame.advance != "x" or reg.frame.glyph_rot:
        return reg
    words = [word for word, box in hints if tuple(box) == tuple(hint)]
    if len(words) != 1 or not words[0] or not all("A" <= c <= "Z" for c in words[0]):
        return reg
    box = reg.snapped
    _, labels, stats, _ = cv2.connectedComponentsWithStats(reg.own[scan_move._slice(box)].astype(np.uint8))
    bodies = stats[1:]
    if len(bodies) <= len(words[0]):
        return reg
    # A letter may be fused to its neighbour. Several substantial bodies
    # sharing both physical edges still establish the printed band.
    x,y,w,h,area = bodies.T
    votes = []
    for top, tall in zip(y,h):
        if tall < .30*(hint[3]-hint[1]):
            continue
        same = (abs(y-top) <= max(1., .09*tall)) & (abs(y+h-top-tall) <= max(1., .09*tall))
        if same.sum() >= max(3, math.ceil(.5*len(words[0]))):
            extent = max((x+w)[same])-min(x[same])
            if extent >= .8*(box[2]-box[0]):
                votes.append((int(area[same].sum()), float(np.median(y[same])), float(np.median(h[same]))))
    if not votes:
        return reg
    _, top, tall = max(votes)
    outside = ((y+h <= top+.06*tall) | (y >= top+.94*tall)) & (h < .8*tall)
    # A single upper mark can belong to a diacritic omitted by OCR. Widespread
    # detached debris across the printed run is required for this correction.
    if outside.sum() < 3 or np.ptp(x[outside]) < .5*(box[2]-box[0]):
        return reg
    debris = np.zeros_like(reg.own)
    debris[scan_move._slice(box)] = np.isin(labels, 1+np.flatnonzero(outside))
    own = reg.own & ~debris
    source = scan_move._bounds(own)
    clusters = tuple(replace(c, bbox=source, mask=own[scan_move._slice(source)].copy())
                     if c.kind == "own" else c for c in reg.clusters)
    return replace(reg, own=own, foreign=reg.foreign | debris, clusters=clusters, snapped=source,
                   confidence={**reg.confidence, "capital_band":"measured"})


def observe(window: Window, hint: Box, hints, *, struck: bool = False) -> tuple[Registration, LineMetrics]:
    try:
        from .scanreg import line_metrics, register
    except ModuleNotFoundError as exc:
        if exc.name != __package__ + ".scanreg":
            raise
        reg = scan_move.register_clusters(window, hint, [], "left", struck=struck)
        return _adapter(window, _registered_capital_line(reg, hint, hints), hints)
    reg = _registered_capital_line(register(window, hint, hints), hint, hints)
    metrics = line_metrics(window, reg, hints)
    if reg.frame.advance == "x" and reg.frame.glyph_rot == 0 and not metrics.mono and not metrics.class_heights.get("cjk"):
        # Low-contrast contours can join adjacent serifs or split a narrow
        # letter. The strong cores furnish a second, unlabelled pitch witness.
        depth, _ = _depth(window, reg)
        if reg.own.any():
            peak = float(np.percentile(depth[reg.own], 95))
            _, _, stats, _ = cv2.connectedComponentsWithStats((depth >= max(5., .5*peak)).astype(np.uint8))
            l, t, r, b = reg.snapped
            height = max(1., b-t)
            parts = [s for s in stats[1:] if .3*height <= s[3] <= 1.65*height and
                     s[1] < b and s[1]+s[3] > t and s[2] <= 2*height]
            pitch = _fixed_pitch(parts, height)
            if pitch is not None:
                metrics = replace(metrics, mono=True, pitch=pitch)
    axis = 0 if reg.frame.advance == "x" else 1
    middle = .5*(reg.snapped[axis]+reg.snapped[axis+2])
    # scanreg reports the baseline at the selected cluster centre. The layout
    # uses its intercept at coordinate zero to place glyphs at different x.
    return reg, replace(metrics, baseline=metrics.baseline-middle*math.tan(reg.frame.skew))


def control_metrics(window: Window, reg: Registration, metrics: LineMetrics, text: str, *, hints=None) -> LineMetrics:
    """Measure pre-edit source controls with the saved-pixel checker's visible-ink contour.

    Synthesis uses the half-contrast pen and body. A scanner fringe can change
    visible width and height by several native samples. Compare saved output
    to source glyphs under the same detector, retaining the physical measurement
    for every class for which a complete source control cannot be identified.
    """
    from . import scancheck
    from .clone_edit import _is_full_height_cjk as _full_cjk

    if reg.frame.advance != "x" or reg.frame.glyph_rot:
        return metrics
    hints = window.words if hints is None else hints
    l, t, r, b = reg.snapped
    size = max(1., b-t)
    model = scancheck._build_paper_model(window, reg, reg.own)
    _, visible, depth = scancheck._ink_mask_and_depth(window, model)
    if not reg.own.any() or not visible.any():
        return metrics
    if metrics.bilevel:
        core = visible
    else:
        peak = float(np.percentile(depth[reg.own], 95))
        core = visible & (depth >= max(model.ink_threshold, .5*peak))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8))
    if len(stats) < 2:
        return metrics
    # Assign the visible fringe to its nearest physical body. A gutter between
    # distinct cores can close at the lower contrast threshold.
    _, nearest = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(nearest.max()+1, np.int32)
    lut[nearest[core]] = labels[core]
    owners = np.where(visible, lut[nearest], 0)

    controls = []
    used = set()
    def record(char, cls, ids, own):
        ids = np.unique(ids[ids > 0])
        if not len(ids) or any(i in used for i in ids):
            return
        parts = stats[ids]
        x, y = parts[:, :2].min(axis=0)
        right, bottom = (parts[:, :2]+parts[:, 2:4]).max(axis=0)
        pad = max(3, int(math.ceil(4*metrics.blur_sigma)))
        x0, y0 = max(0, x-pad), max(0, y-pad)
        x1, y1 = min(window.shape[1], right+pad), min(window.shape[0], bottom+pad)
        patch = np.isin(owners[y0:y1, x0:x1], ids)
        if not patch.any() or patch[0].any() or patch[-1].any() or patch[:,0].any() or patch[:,-1].any():
            return
        gx, gy, gr, gb = scan_move._bounds(patch)
        if gb-gy < .22*size or gr-gx > 2*size:
            return
        patch = patch[gy:gb, gx:gr]
        pen = scancheck._median_stem_width(patch)
        if pen is None:
            return
        cx = x0+(gx+gr)/2
        controls.append((char, cls, own, gb-gy, y0+gb-cx*math.tan(reg.frame.skew), pen))
        used.update(ids)

    for word, box in hints:
        if box[1] >= b or box[3] <= t:
            continue
        group = _peer_bodies(labels, stats, box, (t,b), size)
        if group is None:
            continue
        mask, x, y = group
        local = labels[y:y+mask.shape[0], x:x+mask.shape[1]]
        for char, (a, e) in _labelled_cells(mask, word):
            cls = scancheck._char_height_class(char)
            if cls:
                ids = local[:, a:e][mask[:, a:e]]
                record(char, cls, ids, x+a < r and x+e > l)

    # For an image-only line, a complete isolated component gives a stroke
    # control even when its letter is unknown. Infer a height class only when
    # the physical core and baseline uniquely identify that class.
    for i, (x,y,w,h,area) in enumerate(stats[1:], 1):
        if i in used or not (.45*size <= h <= 1.55*size and w <= 1.7*size and y < b and y+h > t):
            continue
        if area < .06*h*w:
            continue
        baseline = metrics.baseline + (x+.5*w)*math.tan(reg.frame.skew)
        possible = [k for k in ("x", "cap", "asc", "digit") if metrics.class_heights.get(k)
                    and abs(h-metrics.class_heights[k]) <= max(1., .045*h)]
        cls = possible[0] if len(possible) == 1 and abs(y+h-baseline) <= max(1., .05*h) else None
        record(None, cls, np.asarray([i]), x < r and x+w > l)

    if not controls:
        return metrics
    def matching(cls, chars):
        group = [s for s in controls if s[1] == cls]
        if cls in ("cap","digit") and heights.get(cls):
            # A handwritten stroke fused to a printed capital is an ownership
            # constraint, not a source specimen for the typography of new ink.
            consistent = [s for s in group if abs(s[3]-heights[cls]) <= max(2., .18*heights[cls])]
            group = consistent
        if cls == "cjk" and (not chars or any(_full_cjk(ch) for ch in chars)):
            group = [sample for sample in group if sample[0] and _full_cjk(sample[0])] or group
        # Prioritize the untouched line. For the checker’s shape-dependent
        # run statistic, compare the same printed letter when a peer supplies it.
        group = [s for s in group if not s[2]] or group
        return [s for s in group if s[0] in chars] or group

    new_chars = graphemes(text)
    heights, sources = dict(metrics.class_heights), dict(metrics.class_source)
    for cls in heights:
        chars = {ch for ch in new_chars if scancheck._char_height_class(ch) == cls}
        group = matching(cls, chars)
        if group and heights[cls] is not None:
            if cls == "desc":
                values = [s[4]-metrics.baseline for s in group if s[4] > metrics.baseline]
            else:
                values = [s[3] for s in group]
            if values:
                heights[cls] = float(np.median(values))
                sources[cls] = "own" if group[0][2] else "peer"
    pens = []
    for ch in new_chars:
        cls = scancheck._char_height_class(ch)
        if cls is not None:
            group = matching(cls, {ch})
            if group:
                pens.append(np.median([s[5] for s in group]))
    if not pens:
        # With no labelled control of the requested class, the source run is
        # the only directly identified piece of print at the selected location.
        pens = [s[5] for s in controls if s[2]] or [s[5] for s in controls]
    bases = [s for s in controls if s[1] in ("x","cap","asc","digit") and
             abs(s[4]-metrics.baseline) <= max(2., .12*size)]
    bases = [s for s in bases if not s[2]] or bases
    baseline = float(np.median([s[4] for s in bases])) if bases else metrics.baseline
    return replace(metrics, baseline=baseline, class_heights=heights, class_source=sources,
                   stroke_v=float(np.median(pens)))


def _is_cjk_codepoint(char):
    """The replacement's Han, Hangul, kana or related script selects its stock bank."""
    return unicodedata.name(char, "").startswith((
        "CJK ", "IDEOGRAPHIC ", "KANGXI ", "HANGUL ", "HALFWIDTH HANGUL ",
        "HIRAGANA ", "KATAKANA ", "HALFWIDTH KATAKANA ", "BOPOMOFO ", "TANGUT ", "NUSHU ", "KHITAN ",
    ))


@dataclass(frozen=True)
class _ReplacementMetrics(LineMetrics):
    latin_serif: bool | None
    cjk_serif: bool | None
    edit_has_cjk: bool


def replacement_metrics(metrics, new_text):
    """Record the active family for readback while retaining both observed stock banks."""
    latin = getattr(metrics, "latin_serif", metrics.serif)
    cjk = getattr(metrics, "cjk_serif", metrics.serif)
    if cjk is None:
        if metrics.mono:
            cjk = True
        elif metrics.stroke_h > 0 and metrics.stroke_v > 0:
            cjk = metrics.stroke_h < .73*metrics.stroke_v
    has_cjk = any(map(_is_cjk_codepoint, new_text))
    data = {f.name: getattr(metrics, f.name) for f in fields(LineMetrics)}
    reported_latin = latin if latin is not None else cjk
    if metrics.mono:
        reported_latin = True
    data["serif"] = cjk if has_cjk else reported_latin
    return _ReplacementMetrics(**data, latin_serif=latin, cjk_serif=cjk, edit_has_cjk=has_cjk)


def stock_faces(metrics: LineMetrics) -> tuple[str, str]:
    """Choose a Latin and CJK face once from the line's aggregate measurements."""
    heights = metrics.class_heights
    body = heights.get("cap") or heights.get("digit") or heights.get("cjk") or metrics.samples_per_xheight/.73
    bold = metrics.stroke_v > .16*max(1., body)
    serif = getattr(metrics, "latin_serif", metrics.serif)
    if serif is None:
        if metrics.mono:
            serif = True
        elif metrics.stroke_h > 0 and metrics.stroke_v > 0:
            serif = metrics.stroke_h < .73*metrics.stroke_v
        else:
            raise ScanRefusal("no_matching_typeface", {"reason": "unmeasured_line_class"})
    latin = ("cour", "cobo") if metrics.mono else ("tiro", "tibo") if serif else ("helv", "hebo")
    cjk_serif = getattr(metrics, "cjk_serif", serif)
    return latin[int(bold)], "NanumMyeongjo-Regular.ttf" if cjk_serif else "NanumGothic-Regular.ttf"


@lru_cache(maxsize=16)
def _stock(name):
    if "." not in name:
        return pymupdf.Font(name)
    path = Path(__file__).with_name("assets")/"fonts"/name
    # pack_python expands the four compressed subsets into this same resource
    # directory for WASM. No system font directories participate.
    if path.suffix == ".xz" and path.is_file():
        data = fonts._unpack(str(path))
    else:
        data = (path.with_suffix("") if path.suffix == ".xz" else path).read_bytes()
    return pymupdf.Font(fontbuffer=data)


@lru_cache(maxsize=128)
def _pil(name, size):
    return ImageFont.truetype(io.BytesIO(_stock(name).buffer), size)


@lru_cache(maxsize=512)
def _stroke_contrast(name, text, reference):
    """The stock face's stroke ratio between ``text`` and ``reference`` in its reference grid."""
    from .clone_edit import _measure_stroke_width
    stock = _stock(name)
    if not all(stock.has_glyph(ord(c)) for c in text+reference if not c.isspace()):
        return 1.
    face = _pil(name, 256)
    def weight(probe):
        mask = face.getmask(probe, mode="L")
        alpha = np.asarray(mask, np.float32).reshape(mask.size[::-1])/255
        return _measure_stroke_width(alpha) if alpha.any() else 0.
    drawn, measured = weight(text), weight(reference)
    return drawn/measured if drawn > 0 and measured > 0 else 1.


@lru_cache(maxsize=16)
def _reference_pen(name, probe):
    """Measure the two stock outline pens in the same reference grid as its body."""
    from .clone_edit import _measure_stem_hv
    mask = _pil(name, 256).getmask(probe, mode="L")
    return _measure_stem_hv(np.asarray(mask).reshape(mask.size[::-1]) >= 128)


@dataclass(frozen=True)
class Glyph:
    alpha: np.ndarray
    left: int
    top: int
    advance: float
    font: str


class Renderer:
    """Rasterize stock outlines at 4x and degrade on the original sampling grid."""

    def __init__(self, metrics: LineMetrics, *, stroke: float | None = None, new_text: str | None = None,
                 window: Window | None = None, registration: Registration | None = None):
        self.metrics = metrics
        self.face_fit = None
        self.stroke_line = None
        self.pen_multiplier = 1.
        self.source_window = window
        self.source_registration = registration
        self.width_scale = 1.
        self.stroke = stroke
        self.stroke_text = None   # the source letters ``stroke`` was measured on, when known
        self.latin, self.cjk = stock_faces(metrics)
        self.edit_has_cjk = (getattr(metrics, "edit_has_cjk", False) if new_text is None
                             else any(map(_is_cjk_codepoint, new_text)))
        self.original_face = self.cjk if self.edit_has_cjk else self.latin
        self.levels = 255
        self.visible_threshold = .5
        self.visible_heights = metrics.class_heights
        if window is not None and registration is not None and not metrics.bilevel and registration.own.any():
            from . import scancheck
            model = scancheck._build_paper_model(window, registration, registration.own)
            _, _, depth = scancheck._ink_mask_and_depth(window, model)
            peak = float(np.percentile(depth[registration.own], 95))
            if peak > 2*model.ink_threshold:
                self.visible_threshold = model.ink_threshold/peak
                self.visible_heights = control_metrics(window, registration, metrics, "").class_heights
        if window is not None and registration is not None and not (window.lossy or metrics.bilevel):
            # A discrete source palette is measurable only above the paper-noise
            # floor. Recognise regular native level steps, including a gray image
            # carrying thresholded ink. Never quantise to a sparse glyph histogram.
            depth, noise = _depth(window, registration)
            values = np.unique(depth[registration.own])
            if noise < .5 and 0 < len(values) <= 32 and values[-1] >= 16:
                steps = values.astype(float)/values[-1]
                for n in (1,3,7,15,31):
                    if np.max(abs(steps-np.rint(steps*n)/n))*values[-1] <= 1:
                        self.levels = n
                        break

    def render(self, char: str) -> Glyph:
        glyph = self._render_stock(char)
        from . import scan_face
        return scan_face.size_draw(self, char, scan_face.measured_draw(self, char, glyph))

    def _render_stock(self, char: str) -> Glyph:
        text = unicodedata.normalize("NFC", char)
        cls = glyph_class(text)
        name = self.cjk if self.edit_has_cjk or any(map(_is_cjk_codepoint, text)) else self.latin
        if not all(_stock(name).has_glyph(ord(c)) for c in text):
            serif = name in ("NanumMyeongjo-Regular.ttf", "tiro", "tibo", "cour", "cobo")
            preference = ("FormSerifKR", "FormSansKR") if serif else ("FormSansKR", "FormSerifKR")
            candidates = (self.cjk, *(p+".ttf.xz" for p in (*preference, "FormLatin", "FormSymbols")))
            name = next((p for p in candidates if all(_stock(p).has_glyph(ord(c)) for c in text)), None)
            if name is None:
                raise ScanRefusal("no_matching_typeface", {
                    "reason": "missing_stock_glyph",
                    "codepoints": [f"U+{ord(c):04X}" for c in text
                                   if not any(_stock(p).has_glyph(ord(c)) for p in candidates)],
                })
        ref = _pil(name, 256)
        heights = self.metrics.class_heights
        probes = {"x":"x", "cap":"H", "asc":"h", "digit":"8", "cjk":"한"}
        target = "x" if cls == "desc" else cls
        # Missing classes derive from this stock face's ratios, never from a
        # different class's measured pixel height used directly as a target.
        preferred = [target, "x", "cap", "asc", "digit", "cjk"]
        key = next((k for k in preferred if k in probes and heights.get(k)), "x")
        probe = probes[key]
        if not _stock(name).has_glyph(ord(probe)):
            probe = "H"
            aim = (heights.get("cjk") or self.metrics.samples_per_xheight)*.84
        else:
            aim = heights.get(key) or max(1., self.metrics.samples_per_xheight)
        def ink_height(s):
            _, y, _, b = ref.getbbox(s, anchor="ls")
            return max(1., b-y)
        em = aim*256/ink_height(probe)
        if cls == key == "cjk":
            # The peer body includes its pen on both outer edges. Recover
            # the stock centreline span before adding the observed print pen.
            sv, sh = _reference_pen(name, probe)
            if sv and sh and self.metrics.stroke_v and self.metrics.stroke_h:
                pen = .5*(self.metrics.stroke_v + self.metrics.stroke_h)
                em = 256*max(1.,aim-pen)/max(1.,ink_height(probe)-.5*(sv+sh))
        if cls == "desc" and heights.get("desc") and heights.get("x"):
            em = (heights["x"]+heights["desc"])*256/ink_height(text)
        from . import scancheck
        from .clone_edit import _is_full_height_cjk
        # The measured class is actual ink extent, including the two outer
        # edges. Curved glyphs overshoot the stock x and H probes. Measure the
        # native printed result after the scan pen and threshold, then correct
        # the em proportionally. Short open-vowel syllables keep their bearings.
        desired = None
        if cls == "desc" and heights.get("x") and heights.get("desc"):
            desired = heights["x"]+heights["desc"]
        elif key == cls and scancheck._char_height_class(text) and (
                cls != "cjk" or _is_full_height_cjk(text)):
            desired = aim
        glyph = self._raster(name, text, cls, em)
        if desired is not None and desired >= 5:
            outer = self.visible_heights.get(cls)
            if cls == "desc" and outer is not None and self.visible_heights.get("x"):
                outer += self.visible_heights["x"]
            outer = outer or desired

            def errors(candidate):
                errors = []
                for cutoff, target in ((.5, desired), (self.visible_threshold, outer)):
                    rows = np.flatnonzero((candidate.alpha >= cutoff).any(axis=1))
                    extent = rows[-1]-rows[0]+1 if len(rows) else 0
                    errors.append(extent-target)
                return np.asarray(errors)

            residual = errors(glyph)
            best = (max(abs(residual)), sum(abs(residual)))
            # Bracket and bisect the sampled size. Hinting and scan pen
            # quantization can keep the same ink extent across several em sizes.
            if best[0] >= 1:
                signed = (max(residual)+min(residual))*.5
                step = max(1., best[0]+1)*em/desired
                lo, hi = (max(1., em-step), em) if signed >= 0 else (em, em+step)
                for _ in range(5):
                    mid = (lo+hi)*.5
                    candidate = self._raster(name, text, cls, mid)
                    trial = errors(candidate)
                    score = (max(abs(trial)), sum(abs(trial)))
                    if score < best:
                        glyph, best = candidate, score
                    if best[0] <= .5 or hi-lo < .25:
                        break
                    if max(trial)+min(trial) >= 0:
                        hi = mid
                    else:
                        lo = mid
        return glyph

    def _raster(self, name, text, cls, em):
        face = _pil(name, max(4, round(em*4)))
        l,t,r,b = face.getbbox(text, anchor="ls")
        pad = max(2, math.ceil(3*self.metrics.blur_sigma))
        left, top = math.floor(l/4)-pad, math.floor(t/4)-pad
        w, h = max(1, math.ceil(r/4)+pad-left), max(1, math.ceil(b/4)+pad-top)
        image = Image.new("L", (4*w, 4*h))
        ImageDraw.Draw(image).text((-4*left, -4*top), text, font=face, fill=255, anchor="ls")
        hi = np.asarray(image)
        if self.width_scale != 1.:
            w = max(1, round(w*self.width_scale))
            hi = cv2.resize(hi, (4*w, 4*h), interpolation=cv2.INTER_AREA)
            left = round(left*self.width_scale)
        # The stock body and advance scale proportionally. Pen width can differ
        # in the two directions, especially in serif or horizontally bled print.
        from .clone_edit import _measure_stem_hv
        if cls == "cjk" and name == self.cjk:
            # A syllable's inherent stroke contrast varies with its jamo.
            # Apply one line pen to the regular stock face; fitting a different
            # offset to every syllable makes dense or diagonal ones too heavy.
            sv_ref, sh_ref = _reference_pen(name, "한글문서법원")
            sv, sh = sv_ref*face.size/256, sh_ref*face.size/256
        else:
            sv, sh = _measure_stem_hv(hi >= 128)
        limit = max(1, round(em*(.09 if cls == "cjk" else .045)*4))
        # A native horizontal or vertical run has integer sample width. When
        # the CJK reference pen rounds to the observed run on this grid, adding
        # a quarter-pixel dilation exaggerates broad and diagonal Hangul strokes.
        deltas = [int(np.clip(round(goal*4-got), -limit, limit))
                  if goal > 0 and got > 0 and not (cls == "cjk" and abs(goal-got/4) <= .5) else 0
                  for goal,got in ((self.pen_multiplier*self.metrics.stroke_v,sv),
                                   (self.pen_multiplier*self.metrics.stroke_h,sh))]
        # morph gives cv2's values with a large elliptical pen; WebAssembly OpenCV is slow there.
        for sign, operation in ((1,morph.dilate), (-1,morph.erode)):
            width, tall = (max(0,sign*delta)+1 for delta in deltas)
            if width > 1 or tall > 1:
                kernel = (np.ones((tall,width), np.uint8) if min(width,tall) == 1 else
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(width,tall)))
                hi = operation(hi,kernel)
        alpha = cv2.resize(hi, (w,h), interpolation=cv2.INTER_AREA).astype(np.float32)/255
        if self.metrics.blur_sigma > .05:
            alpha = cv2.GaussianBlur(alpha, (0,0), self.metrics.blur_sigma)
        # For a CJK pen at or below two native samples, subpixel placement
        # alone can shift its measured diameter by a full sample. Use native
        # feedback there; resolved print keeps its shared two-axis line pen.
        pens = [p for p in (self.metrics.stroke_h, self.metrics.stroke_v) if p > 0]
        undersampled = bool(pens and min(pens) <= 2)
        # A distance-ridge diameter mixes adjacent strokes when a lowercase
        # body has fewer than three pen widths across it. On low-resolution
        # antialiased print the extra dilation can close both counters and
        # apertures. The two source-axis pen widths have already been applied.
        crowded = (bool(pens) and self.visible_threshold < .25 and
                   self.metrics.samples_per_xheight <= 3 * min(pens))
        if self.stroke and self.stroke > 0 and (cls != "cjk" or undersampled) and not crowded:
            from .clone_edit import _apply_morph_weight, _measure_stroke_width
            # Fit the measured pen on the destination sampling grid. Rounding a
            # small outline to one bit can change its pen by an entire sample.
            def candidate(delta):
                trial = _apply_morph_weight(alpha, delta, bilevel=self.metrics.bilevel)
                weight = _measure_stroke_width(trial, bilevel=self.metrics.bilevel)
                return trial, weight
            # Calibrate the outline pen once, on the two axes above. The
            # independent full-glyph width measured on the original scan
            # stays the target for r41's native distance-transform feedback.
            # That width belongs to the letters it was measured on: a glyph
            # keeps the stock face's own stroke ratio to them, so a diagonal or
            # high-contrast letter is not fitted to the word's average pen.
            goal = self.stroke
            if self.stroke_text and cls != "cjk":
                contrast = _stroke_contrast(name, text, self.stroke_text)
                # A ratio inside the fit's own tolerance is the same pen.
                if abs(contrast-1) > .06:
                    goal *= contrast
            best, weight = candidate(0.)
            error = abs(weight-goal)
            if error > .06*goal:
                lower, upper = (-1.6, 0.) if weight > goal else (0., 2.)
                for _ in range(5):
                    mid = (upper+lower)/2
                    trial, weight = candidate(mid)
                    if abs(weight-goal) < error:
                        best, error = trial, abs(weight-goal)
                    if weight < goal:
                        lower = mid
                    else:
                        upper = mid
            alpha = best
        if self.metrics.bilevel:
            alpha = (alpha >= .5).astype(np.float32)
        else:
            alpha = np.rint(alpha*self.levels)/self.levels
            alpha[alpha*255 < min(self.metrics.noise, 8.)] = 0.
        if alpha.any():
            x,y,r,b = scan_move._bounds(alpha > 0)
            alpha, left, top = alpha[y:b,x:r], left+x, top+y
        return Glyph(alpha, left, top, self.metrics.pitch if self.metrics.mono and self.metrics.pitch
                     else self.width_scale*face.getlength(text)/4, name)
