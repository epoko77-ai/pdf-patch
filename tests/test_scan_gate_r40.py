"""Unit and integration tests for the R40 M5 closed-loop scan gate and refusal plumbing."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
import pytest

from pdf_patch import cli, clone_edit, i18n, scan_writer, scancheck, session, ui
from pdf_patch.scan_types import (
    Cluster,
    EditPlan,
    Failure,
    Frame,
    GateInput,
    HiddenOp,
    LineMetrics,
    Move,
    REFUSAL_CODES,
    Registration,
    ScanRefusal,
    Verdict,
    Window,
)
from scan_fixtures import build_scan_fixture


def _synthetic_gray_scene(
    *,
    lossy: bool = False,
    with_metrics: bool = True,
) -> tuple[Window, Window, EditPlan]:
    """Build a clean synthetic before/after Window pair + EditPlan with:
    - target word `own` at x=22..35, y=24..44 (height 20 px, baseline y=44)
    - crossing diagonal foreign strike across x=14..50
    - moved neighbour word (with a descender down to y=52 and a comma) at x=58..81 -> shifted +14 px to x=72..95
    - hidden words for target and neighbour
    """
    h, w = 80, 140
    paper_val = 242
    ink_val = 26
    strike_val = 78

    before_img = np.full((h, w, 1), paper_val, dtype=np.uint8)
    own = np.zeros((h, w), dtype=bool)
    foreign = np.zeros((h, w), dtype=bool)
    labels = np.zeros((h, w), dtype=np.int32)

    # Target word: two stems at y=24..44 (cap/digit height = 20, stem width = 3).
    own[24:44, 22:25] = True
    own[24:44, 32:35] = True
    own[24:27, 22:35] = True

    # Neighbour cluster at x=58..81: x-height body y=30..44 + descender y=44..52 + comma at x=79..81, y=42..49.
    nb_full = np.zeros((h, w), dtype=bool)
    nb_full[30:44, 58:61] = True
    nb_full[30:44, 65:68] = True
    nb_full[30:52, 65:68] = True  # descender tail below baseline y=44
    nb_full[42:49, 79:81] = True  # trailing comma

    # Foreign diagonal strike crossing target word (x=14..50).
    for idx, sx in enumerate(range(14, 50)):
        sy = 42 - idx // 2
        foreign[sy : sy + 2, sx] = True

    own &= ~foreign
    before_img[own, 0] = ink_val
    before_img[nb_full, 0] = ink_val
    before_img[foreign, 0] = strike_val

    labels[own] = 1
    labels[nb_full] = 2
    labels[foreign] = 3

    own_bbox = (22, 24, 35, 44)
    nb_bbox = (58, 30, 81, 52)
    shift = (14, 0)

    clusters = (
        Cluster(bbox=own_bbox, mask=own[24:44, 22:35].copy(), kind="own", order=0),
        Cluster(bbox=nb_bbox, mask=nb_full[30:52, 58:81].copy(), kind="peer", order=1),
        Cluster(bbox=(14, 24, 50, 44), mask=foreign[24:44, 14:50].copy(), kind="foreign", order=-1),
    )
    frame = Frame(advance="x", sign=1, glyph_rot=0, skew=0.0)
    reg = Registration(
        frame=frame,
        band=(24, 44),
        labels=labels,
        own=own,
        foreign=foreign,
        clusters=clusters,
        snapped=own_bbox,
        expanded=False,
        straddle=(),
        alignment="left",
        confidence={"ownership": "measured", "direction": "measured"},
    )

    after_img = before_img.copy()
    after_img[own, 0] = paper_val
    after_img[nb_full, 0] = paper_val

    placements = (
        ("N", (22, 24, 29, 44)),
        ("E", (31, 24, 38, 44)),
        ("W", (40, 24, 48, 44)),
    )
    new_ink = np.zeros((h, w), dtype=bool)
    for _ch, (gx0, gy0, gx1, gy1) in placements:
        new_ink[gy0:gy1, gx0 : gx0 + 3] = True
        new_ink[gy0:gy1, gx1 - 3 : gx1] = True
        new_ink[gy1 - 3 : gy1, gx0:gx1] = True
    new_ink &= ~foreign
    after_img[new_ink, 0] = ink_val

    nb_dst = np.zeros((h, w), dtype=bool)
    ny, nx = np.nonzero(nb_full)
    nb_dst[ny + shift[1], nx + shift[0]] = True
    after_img[nb_dst, 0] = before_img[nb_full, 0]
    after_img[foreign, 0] = before_img[foreign, 0]

    permitted = own | new_ink | nb_full | nb_dst
    for _ch, (gx0, gy0, gx1, gy1) in placements:
        permitted[gy0:gy1, gx0:gx1] = True

    metrics = (
        LineMetrics(
            baseline=44.0,
            class_heights={"x": 14.0, "cap": 20.0, "asc": 20.0, "desc": 8.0, "digit": 20.0, "cjk": None},
            class_source={"x": "peer", "cap": "own", "asc": "peer", "desc": "peer", "digit": "peer", "cjk": "unknown"},
            stroke_h=3.0,
            stroke_v=3.0,
            color=(float(ink_val),),
            color_spread=2.0,
            blur_sigma=0.4,
            noise=1.0,
            pitch=None,
            mono=None,
            serif=None,
            samples_per_xheight=14.0,
            bilevel=False,
        )
        if with_metrics
        else None
    )

    to_page = (0.5, 0.0, 0.0, 0.5, 10.0, 20.0)
    before_words = (
        ("OLD", own_bbox),
        ("group,", nb_bbox),
    )
    after_nb_bbox = (nb_bbox[0] + shift[0], nb_bbox[1] + shift[1], nb_bbox[2] + shift[0], nb_bbox[3] + shift[1])
    after_words = (
        ("NEW", (22, 24, 48, 44)),
        ("group,", after_nb_bbox),
    )
    hidden_ops = (
        HiddenOp(
            kind="delete",
            text="OLD",
            rect_pt=(21.0, 32.0, 27.5, 42.0),
            source_rect_pt=(21.0, 32.0, 27.5, 42.0),
            shift_pt=(0.0, 0.0),
        ),
        HiddenOp(
            kind="insert",
            text="NEW",
            rect_pt=(21.0, 32.0, 34.0, 42.0),
            source_rect_pt=None,
            shift_pt=(0.0, 0.0),
        ),
        HiddenOp(
            kind="shift",
            text="group,",
            rect_pt=(39.0 + 7.0, 35.0, 50.5 + 7.0, 46.0),
            source_rect_pt=(39.0, 35.0, 50.5, 46.0),
            shift_pt=(7.0, 0.0),
        ),
    )

    before_win = Window(
        page=1,
        shape=(h, w),
        sources=((5, 0, (0, 0, w, h)),),
        layers={"image": before_img},
        ink_layer="image",
        layer_to_window={"image": (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)},
        kind="gray",
        lossy=lossy,
        to_page=to_page,
        origin=(0, 0),
        revision="rev0",
        words=before_words,
    )
    after_win = Window(
        page=1,
        shape=(h, w),
        sources=((5, 0, (0, 0, w, h)),),
        layers={"image": after_img},
        ink_layer="image",
        layer_to_window={"image": (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)},
        kind="gray",
        lossy=lossy,
        to_page=to_page,
        origin=(0, 0),
        revision="rev1",
        words=after_words,
    )
    plan = EditPlan(
        registration=reg,
        metrics=metrics,
        new_text="NEW",
        placements=placements,
        moves=(Move(cluster=1, shift=shift),),
        permitted=permitted,
        hidden_ops=hidden_ops,
    )
    return before_win, after_win, plan


def _synthetic_mrc_scene() -> tuple[Window, Window, EditPlan]:
    """Build a synthetic 3-layer MRC scene (mask at 1x, fg & bg at 1/2 resolution)."""
    h, w = 64, 120
    bh, bw = h // 2, w // 2
    mask_b = np.zeros((h, w), dtype=bool)
    own = np.zeros((h, w), dtype=bool)
    nb = np.zeros((h, w), dtype=bool)
    foreign = np.zeros((h, w), dtype=bool)
    labels = np.zeros((h, w), dtype=int)

    own[18:38, 16:19] = True
    own[18:38, 24:27] = True
    nb[24:38, 48:51] = True
    nb[24:46, 54:57] = True  # descender
    mask_b |= own | nb
    labels[own] = 1
    labels[nb] = 2
    labels = labels.astype(np.int32)

    bg_b = np.full((bh, bw, 3), (244, 240, 228), dtype=np.uint8)
    fg_b = np.full((bh, bw, 3), (198, 172, 180), dtype=np.uint8)
    iy, ix = np.nonzero(mask_b)
    fg_b[iy // 2, ix // 2] = (32, 36, 80)

    shift = (16, 0)
    mask_a = np.zeros((h, w), dtype=bool)
    placements = (("A", (16, 18, 24, 38)), ("B", (26, 18, 34, 38)))
    for _ch, (gx0, gy0, gx1, gy1) in placements:
        mask_a[gy0:gy1, gx0 : gx0 + 3] = True
        mask_a[gy0:gy1, gx1 - 3 : gx1] = True
    ny, nx = np.nonzero(nb)
    nb_dst = np.zeros((h, w), dtype=bool)
    nb_dst[ny + shift[1], nx + shift[0]] = True
    mask_a |= nb_dst

    bg_a = bg_b.copy()
    fg_a = fg_b.copy()
    ay, ax = np.nonzero(mask_a)
    fg_a[ay // 2, ax // 2] = (32, 36, 80)

    permitted = own | nb | nb_dst | mask_a
    for _ch, (gx0, gy0, gx1, gy1) in placements:
        permitted[gy0:gy1, gx0:gx1] = True

    reg = Registration(
        frame=Frame(advance="x", sign=1, glyph_rot=0, skew=0.0),
        band=(18, 38),
        labels=labels,
        own=own,
        foreign=foreign,
        clusters=(
            Cluster(bbox=(16, 18, 27, 38), mask=own[18:38, 16:27].copy(), kind="own", order=0),
            Cluster(bbox=(48, 24, 57, 46), mask=nb[24:46, 48:57].copy(), kind="peer", order=1),
        ),
        snapped=(16, 18, 27, 38),
        expanded=False,
        straddle=(),
        alignment="left",
        confidence={"ownership": "measured"},
    )
    metrics = LineMetrics(
        baseline=38.0,
        class_heights={"x": 14.0, "cap": 20.0, "asc": 20.0, "desc": 8.0, "digit": 20.0, "cjk": None},
        class_source={"x": "peer", "cap": "own"},
        stroke_h=3.0,
        stroke_v=3.0,
        color=(32.0, 36.0, 80.0),
        color_spread=2.0,
        blur_sigma=0.0,
        noise=0.0,
        pitch=None,
        mono=None,
        serif=None,
        samples_per_xheight=14.0,
        bilevel=True,
    )
    l2w = {
        "mask": (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        "fg": (2.0, 0.0, 0.0, 2.0, 0.0, 0.0),
        "bg": (2.0, 0.0, 0.0, 2.0, 0.0, 0.0),
    }
    before_win = Window(
        page=1,
        shape=(h, w),
        sources=((7, 0, (0, 0, w, h)),),
        layers={"mask": mask_b, "fg": fg_b, "bg": bg_b},
        ink_layer="mask",
        layer_to_window=l2w,
        kind="mrc",
        lossy=False,
        to_page=(0.5, 0.0, 0.0, 0.5, 0.0, 0.0),
        origin=(0, 0),
        revision="m0",
        words=(("HI", (16, 18, 27, 38)), ("yp", (48, 24, 57, 46))),
    )
    after_win = Window(
        page=1,
        shape=(h, w),
        sources=((7, 0, (0, 0, w, h)),),
        layers={"mask": mask_a, "fg": fg_a, "bg": bg_a},
        ink_layer="mask",
        layer_to_window=l2w,
        kind="mrc",
        lossy=False,
        to_page=(0.5, 0.0, 0.0, 0.5, 0.0, 0.0),
        origin=(0, 0),
        revision="m1",
        words=(("AB", (16, 18, 34, 38)), ("yp", (64, 24, 73, 46))),
    )
    plan = EditPlan(
        registration=reg,
        metrics=metrics,
        new_text="AB",
        placements=placements,
        moves=(Move(cluster=1, shift=shift),),
        permitted=permitted,
        hidden_ops=(),
    )
    return before_win, after_win, plan


def test_clean_cases_pass_and_t1_without_metrics_marks_unverified_style():
    before, after, plan = _synthetic_gray_scene(lossy=False, with_metrics=True)
    verdict = scancheck.check(before, after, plan)
    assert verdict.ok is True
    assert verdict.failures == ()
    assert verdict.retry_knob is None
    assert verdict.unchecked == ()

    b_no_m, a_no_m, p_no_m = _synthetic_gray_scene(lossy=False, with_metrics=False)
    v_no_m = scancheck.check(b_no_m, a_no_m, p_no_m)
    assert v_no_m.ok is True
    assert v_no_m.failures == ()
    assert v_no_m.unchecked == ("unverified_style",)

    b_mrc, a_mrc, p_mrc = _synthetic_mrc_scene()
    v_mrc = scancheck.check(b_mrc, a_mrc, p_mrc)
    assert v_mrc.ok is True
    assert v_mrc.failures == ()


def test_verdict_dict_serializer_contract():
    v_ok = Verdict(ok=True, failures=(), retry_knob=None, unchecked=())
    assert scancheck.verdict_dict(v_ok) == {
        "status": "ok",
        "ok": True,
        "failures": [],
        "unchecked": [],
        "retry_knob": None,
    }

    v_unc = Verdict(ok=True, failures=(), retry_knob=None, unchecked=("unverified_style",))
    assert scancheck.verdict_dict(v_unc) == {
        "status": "unchecked",
        "ok": True,
        "failures": [],
        "unchecked": ["unverified_style"],
        "retry_knob": None,
    }

    f_h = Failure("style_mismatch", "height", 30.0, 20.0, 1.6)
    v_fail = Verdict(ok=False, failures=(f_h,), retry_knob="size", unchecked=("unverified_style",))
    d_fail = scancheck.verdict_dict([v_unc, v_fail])
    assert d_fail["status"] == "failed"
    assert d_fail["ok"] is False
    assert d_fail["retry_knob"] == "size"
    assert d_fail["failures"][0]["code"] == "style_mismatch"
    assert d_fail["failures"][0]["metric"] == "height"
    json.dumps(d_fail)

    assert scancheck.verdict_dict(None, status="no_plan") == {
        "status": "no_plan",
        "ok": None,
        "failures": [],
        "unchecked": ["no_plan"],
        "retry_knob": None,
    }
    assert scancheck.verdict_dict(None, status="error", unchecked=("gate_error",), error="ValueError") == {
        "status": "error",
        "ok": None,
        "failures": [],
        "unchecked": ["gate_error"],
        "retry_knob": None,
        "error": "ValueError",
    }


def test_inject_1_5x_glyph_exceeding_declared_cell_yields_height_failure():
    # 1. Glyph painted 1.5x taller (y=14..44) than its declared placement cell (22, 24, 29, 44),
    # with permitted covering it (both with metrics and with metrics=None).
    for with_m in (True, False):
        before, after, plan = _synthetic_gray_scene(with_metrics=with_m)
        bad_img = after.layers["image"].copy()
        bad_img[14:24, 22:25, 0] = 26
        bad_perm = plan.permitted.copy()
        bad_perm[14:44, 22:29] = True
        bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})
        bad_plan = EditPlan(**{**plan.__dict__, "permitted": bad_perm})

        verdict = scancheck.check(before, bad_after, bad_plan)
        assert verdict.ok is False
        assert any(f.code == "style_mismatch" and f.metric == "height" for f in verdict.failures)

    # 2. Declared cell widened to (22, 14, 29, 44) with 1.5x glyph inside: fails height with retry_knob='size'.
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    bad_img2 = after.layers["image"].copy()
    bad_img2[14:24, 22:25, 0] = 26
    bad_perm2 = plan.permitted.copy()
    bad_perm2[14:44, 22:29] = True
    bad_placements2 = (("N", (22, 14, 29, 44)), *plan.placements[1:])
    v2 = scancheck.check(
        before,
        Window(**{**after.__dict__, "layers": {"image": bad_img2}}),
        EditPlan(**{**plan.__dict__, "placements": bad_placements2, "permitted": bad_perm2}),
    )
    assert v2.ok is False
    assert any(f.code == "style_mismatch" and f.metric == "height" for f in v2.failures)
    assert v2.retry_knob == "size"


def test_lossy_far_exterior_wiped_line_fails_with_untouched_controls():
    """Hole 2a: lossy far-exterior tolerance comes from untouched source controls, never tested samples."""
    b, a, p = _synthetic_gray_scene(lossy=False, with_metrics=True)
    rng = np.random.default_rng(7)
    h, w = 400, 400

    b400 = np.full((h, w, 1), 242, dtype=np.uint8)
    b400[:80, :140] = b.layers["image"]
    b400[200:220, 40:244, 0] = 26  # 4,080 ink samples (>2.5% of far field) on another printed line

    labels400 = np.zeros((h, w), dtype=np.int32)
    labels400[:80, :140] = p.registration.labels
    labels400[200:220, 40:244] = 9
    own400 = np.zeros((h, w), dtype=bool)
    own400[:80, :140] = p.registration.own
    for400 = np.zeros((h, w), dtype=bool)
    for400[:80, :140] = p.registration.foreign
    perm400 = np.zeros((h, w), dtype=bool)
    perm400[:80, :140] = p.permitted

    a400 = b400.copy()
    a400[:80, :140] = a.layers["image"]
    reg400 = Registration(**{**p.registration.__dict__, "labels": labels400, "own": own400, "foreign": for400})
    p400 = EditPlan(**{**p.__dict__, "registration": reg400, "permitted": perm400})
    bw400 = Window(
        **{
            **b.__dict__,
            "shape": (h, w),
            "sources": ((5, 0, (0, 0, w, h)),),
            "layers": {"image": b400},
            "lossy": True,
        }
    )

    codec_noise = rng.integers(-2, 3, size=(h, w, 1), dtype=np.int16)
    a400_noisy = np.clip(a400.astype(np.int16) + codec_noise, 0, 255).astype(np.uint8)
    a400_noisy[perm400] = a400[perm400]
    a400_noisy[for400] = b400[for400]

    # Genuine ±2 codec noise in far exterior passes.
    aw_clean = Window(**{**bw400.__dict__, "layers": {"image": a400_noisy}, "words": a.words, "revision": "r1"})
    assert scancheck.check(bw400, aw_clean, p400).ok is True

    # Wiping the other printed line to paper MUST fail (both noise-free and with ±2 codec noise).
    for base_after in (a400.copy(), a400_noisy.copy()):
        base_after[200:220, 40:244, 0] = 242
        aw_wiped = Window(**{**bw400.__dict__, "layers": {"image": base_after}, "words": a.words, "revision": "r2"})
        verdict = scancheck.check(bw400, aw_wiped, p400)
        assert verdict.ok is False
        assert any(f.code == "exterior_damage" and f.metric == "exterior" for f in verdict.failures)


def test_plan_permitted_and_cluster_masks_validated_against_source():
    """Hole 2b: neither `plan.permitted` nor `Cluster.mask` is trusted blindly."""
    before, after, plan = _synthetic_gray_scene(with_metrics=True)

    # 1. `permitted` set to all-True with another line painted -> fails `permitted` / `exterior_damage`.
    painted_other = after.layers["image"].copy()
    painted_other[68:74, 20:50, 0] = 26
    v_all_perm = scancheck.check(
        before,
        Window(**{**after.__dict__, "layers": {"image": painted_other}}),
        EditPlan(**{**plan.__dict__, "permitted": np.ones(before.shape, dtype=bool)}),
    )
    assert v_all_perm.ok is False
    assert any(f.code == "exterior_damage" and f.metric == "permitted" for f in v_all_perm.failures)

    # 2. Moving a peer cluster onto another line (dy=+24 on an unskewed horizontal line) -> fails Guardrail 3.
    cl = plan.registration.clusters[1]
    ry, rx = np.nonzero(cl.mask)
    off_line_img = after.layers["image"].copy()
    off_line_img[cl.bbox[1] + ry, cl.bbox[0] + 14 + rx, 0] = 242
    off_line_img[cl.bbox[1] + 24 + ry, cl.bbox[0] + 14 + rx, 0] = 26
    off_perm = plan.permitted.copy()
    off_perm[cl.bbox[1] + 24 + ry, cl.bbox[0] + 14 + rx] = True
    v_offline = scancheck.check(
        before,
        Window(**{**after.__dict__, "layers": {"image": off_line_img}}),
        EditPlan(**{**plan.__dict__, "moves": (Move(cluster=1, shift=(14, 24)),), "permitted": off_perm}),
    )
    assert v_offline.ok is False
    assert any(f.code == "exterior_damage" and f.metric == "permitted" for f in v_offline.failures)

    # 3. Leaving a descender (y=44..52) out of a peer's Cluster.mask -> fails `cluster_mask` (`neighbour_risk`).
    severed_peer = Cluster(bbox=(58, 30, 81, 44), mask=cl.mask[:14, :].copy(), kind="peer", order=1)
    severed_reg = Registration(
        **{
            **plan.registration.__dict__,
            "clusters": (plan.registration.clusters[0], severed_peer, plan.registration.clusters[2]),
        }
    )
    v_severed = scancheck.check(before, after, EditPlan(**{**plan.__dict__, "registration": severed_reg}))
    assert v_severed.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "cluster_mask" for f in v_severed.failures)


def test_moved_grey_and_rgb_per_sample_core_colour_catches_45_percent_fade():
    """Hole 2c: per-sample core colour & coverage catches a 45% fade (where median is unchanged) while keeping CIEDE2000 < 12."""
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    cl = plan.registration.clusters[1]
    x0, y0, _x1, _y1 = cl.bbox
    dx, dy = plan.moves[0].shift
    ry, rx = np.nonzero(cl.mask)

    # 1. Lossless grey: fade 45% of moved cluster pixels from depth 216 (val=26) to depth 40 (val=202).
    # Median remains 26 because 55% of pixels stay at 26, yet per-sample check fails!
    faded_gray = after.layers["image"].copy()
    n45 = int(0.45 * len(ry))
    faded_gray[y0 + dy + ry[:n45], x0 + dx + rx[:n45], 0] = 242 - 40
    v_fade = scancheck.check(before, Window(**{**after.__dict__, "layers": {"image": faded_gray}}), plan)
    assert v_fade.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "moved_colour" for f in v_fade.failures)
    assert v_fade.retry_knob is None

    # 2. Lossy RGB: genuinely equal ink within CIEDE2000 < 12 passes; 45% hue/lightness shift >= 12 fails.
    b_rgb = np.repeat(before.layers["image"], 3, axis=2)
    a_rgb = np.repeat(after.layers["image"], 3, axis=2)
    b_rgb[b_rgb[:, :, 0] == 26] = (28, 34, 68)
    a_rgb[a_rgb[:, :, 0] == 26] = (32, 38, 74)  # slight lossy shift: CIEDE2000 ~ 2.6 < 12
    metrics_rgb = LineMetrics(**{**plan.metrics.__dict__, "color": (28.0, 34.0, 68.0)})
    plan_rgb = EditPlan(**{**plan.__dict__, "metrics": metrics_rgb})
    bw_rgb = Window(**{**before.__dict__, "layers": {"image": b_rgb}, "kind": "rgb", "lossy": True})
    aw_rgb_ok = Window(**{**after.__dict__, "layers": {"image": a_rgb}, "kind": "rgb", "lossy": True})
    assert scancheck.check(bw_rgb, aw_rgb_ok, plan_rgb).ok is True

    a_rgb_fade = a_rgb.copy()
    a_rgb_fade[y0 + dy + ry[:n45], x0 + dx + rx[:n45]] = (150, 155, 175)
    v_rgb_fade = scancheck.check(
        bw_rgb, Window(**{**aw_rgb_ok.__dict__, "layers": {"image": a_rgb_fade}}), plan_rgb
    )
    assert v_rgb_fade.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "moved_colour" for f in v_rgb_fade.failures)

    # 3. 3-layer MRC moved word where 45% of destination foreground cells stayed pale background colour.
    b_mrc, a_mrc, p_mrc = _synthetic_mrc_scene()
    bad_fg = a_mrc.layers["fg"].copy()
    cl_mrc = p_mrc.registration.clusters[1]
    mry, mrx = np.nonzero(cl_mrc.mask)
    mn45 = max(2, int(0.45 * len(mry)))
    bad_fg[(cl_mrc.bbox[1] + mry[:mn45]) // 2, (cl_mrc.bbox[0] + 16 + mrx[:mn45]) // 2] = (198, 172, 180)
    v_mrc = scancheck.check(b_mrc, Window(**{**a_mrc.__dict__, "layers": {**a_mrc.layers, "fg": bad_fg}}), p_mrc)
    assert v_mrc.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "moved_colour" for f in v_mrc.failures)


def test_inject_chopped_descender_yields_moved_failure():
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    bad_img = after.layers["image"].copy()
    bad_img[44:52, 70:96, 0] = 242
    bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})

    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "moved" for f in verdict.failures)
    assert verdict.retry_knob is None


def test_inject_erased_strike_yields_foreign_failure():
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    bad_img = after.layers["image"].copy()
    struck_inside = plan.registration.foreign & plan.permitted
    assert struck_inside.any()
    bad_img[struck_inside, 0] = 242
    bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})

    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert any(f.code == "inseparable_ink" and f.metric == "foreign" for f in verdict.failures)
    assert verdict.retry_knob is None


def test_17_level_ghost_of_old_ink_fails_from_measured_paper_noise():
    """Hole 2d: a 17-level ghost (at vacated peer position or residual own position) fails."""
    before, after, plan = _synthetic_gray_scene(with_metrics=True)

    # 1. 17-level ghost of moved word at its vacated position.
    cl = plan.registration.clusters[1]
    ry, rx = np.nonzero(cl.mask)
    vac_y, vac_x = cl.bbox[1] + ry, cl.bbox[0] + rx
    dst_mask = np.zeros(before.shape, dtype=bool)
    dst_mask[vac_y, vac_x + 14] = True
    only_vac = ~dst_mask[vac_y, vac_x]
    ghost_vac = after.layers["image"].copy()
    ghost_vac[vac_y[only_vac], vac_x[only_vac], 0] = 242 - 17
    v_vac = scancheck.check(before, Window(**{**after.__dict__, "layers": {"image": ghost_vac}}), plan)
    assert v_vac.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "vacated" for f in v_vac.failures)
    assert v_vac.retry_knob is None

    # 2. 17-level ghost of target `own` stem outside short replacement cell -> fails `residual` with retry_knob='erase'.
    short_placements = (("I", (22, 24, 29, 44)),)
    ghost_own = after.layers["image"].copy()
    ghost_own[24:44, 30:48, 0] = 242
    ghost_own[24:44, 32:35, 0] = 242 - 17  # 17-level ghost of old stem!
    ghost_own[plan.registration.foreign, 0] = before.layers["image"][plan.registration.foreign, 0]
    short_perm = np.zeros(before.shape, dtype=bool)
    short_perm |= plan.registration.own
    short_perm[24:44, 22:29] = True
    short_perm[vac_y, vac_x] = True
    short_perm[vac_y, vac_x + 14] = True
    short_words = (("I", (22, 24, 29, 44)), after.words[1])
    short_hops = (
        plan.hidden_ops[0],
        HiddenOp(kind="insert", text="I", rect_pt=(21.0, 32.0, 24.5, 42.0), source_rect_pt=None, shift_pt=(0.0, 0.0)),
        plan.hidden_ops[2],
    )
    v_own = scancheck.check(
        before,
        Window(**{**after.__dict__, "layers": {"image": ghost_own}, "words": short_words}),
        EditPlan(
            **{
                **plan.__dict__,
                "new_text": "I",
                "placements": short_placements,
                "permitted": short_perm,
                "hidden_ops": short_hops,
            }
        ),
    )
    assert v_own.ok is False
    assert any(f.code == "inseparable_ink" and f.metric == "residual" for f in v_own.failures)
    assert v_own.retry_knob == "erase"


def test_hidden_text_stationary_unchanged_delete_verified_and_5px_move_error_fails():
    """Hole 2e: stationary hidden words, `delete` ops, and max(1.5 pt, 2 px) moved-word tolerance."""
    before, after, plan = _synthetic_gray_scene(with_metrics=True)

    # 1. Stationary word outside edit preserved -> passes; deleted or displaced by 40 px -> fails `exterior_damage`.
    b_with_stat = Window(**{**before.__dict__, "words": (("HEADER", (4, 4, 18, 16)), *before.words)})
    a_with_stat = Window(**{**after.__dict__, "words": (("HEADER", (4, 4, 18, 16)), *after.words)})
    assert scancheck.check(b_with_stat, a_with_stat, plan).ok is True

    v_deleted_stat = scancheck.check(b_with_stat, after, plan)
    assert v_deleted_stat.ok is False
    assert any(f.code == "exterior_damage" and f.metric == "hidden_text" for f in v_deleted_stat.failures)

    a_displaced_stat = Window(**{**after.__dict__, "words": (("HEADER", (44, 4, 58, 16)), *after.words)})
    v_disp_stat = scancheck.check(b_with_stat, a_displaced_stat, plan)
    assert v_disp_stat.ok is False
    assert any(f.code == "exterior_damage" and f.metric == "hidden_text" for f in v_disp_stat.failures)

    # 2. Old hidden word "OLD" still present after replacement (duplicate searchable text) -> fails `hidden_text`.
    a_dup = Window(**{**after.__dict__, "words": (("OLD", (22, 24, 35, 44)), *after.words)})
    v_dup = scancheck.check(before, a_dup, plan)
    assert v_dup.ok is False
    assert any(f.code == "ambiguous_target" and f.metric == "hidden_text" for f in v_dup.failures)

    # 3. Moved hidden word off by 5 px (= 2.5 pt > 1.5 pt = 3.0 px tolerance) -> fails `neighbour_risk` / `hidden_text`.
    a_off5 = Window(**{**after.__dict__, "words": (after.words[0], ("group,", (72 + 5, 30, 95 + 5, 52)))})
    v_off5 = scancheck.check(before, a_off5, plan)
    assert v_off5.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "hidden_text" for f in v_off5.failures)
    assert v_off5.retry_knob is None


@pytest.mark.parametrize("lossy", [False, True])
def test_inject_one_changed_exterior_pixel_yields_exterior_failure(lossy: bool):
    before, after, plan = _synthetic_gray_scene(lossy=lossy, with_metrics=True)
    bad_img = after.layers["image"].copy()
    assert not plan.permitted[6, 6]
    bad_img[6, 6, 0] = 180
    bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})

    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert any(f.code == "exterior_damage" and f.metric == "exterior" for f in verdict.failures)
    assert verdict.retry_knob is None


def test_patent_guardrail3_permitted_includes_same_line_moved_neighbours_only():
    """Guardrail 3 (R40): EditPlan.permitted covers target + integer-shifted same-line neighbours;
    any change on another line or column (whether outside or inside a forged permitted mask) is rejected."""
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    assert scancheck.check(before, after, plan).ok is True

    # 1. Touching one pixel on a second line (y=68, x=30) outside plan.permitted fails.
    other_line = after.layers["image"].copy()
    other_line[68, 30, 0] = 40
    bad_after = Window(**{**after.__dict__, "layers": {"image": other_line}})
    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert verdict.failures[0].code == "exterior_damage"
    assert verdict.failures[0].metric == "exterior"

    # 2. Even if `plan.permitted` claims permission on that second line (y=68, x=30), plan validation rejects it!
    forged_perm = plan.permitted.copy()
    forged_perm[68, 30] = True
    verdict_forged = scancheck.check(before, bad_after, EditPlan(**{**plan.__dict__, "permitted": forged_perm}))
    assert verdict_forged.ok is False
    assert verdict_forged.failures[0].code == "exterior_damage"
    assert verdict_forged.failures[0].metric == "permitted"


def test_session_apply_per_op_gate_report_only_and_enforce_leaves_no_output(tmp_path: Path, monkeypatch):
    fx = build_scan_fixture("flate_gray", scenario="horizontal", with_ocr=True)
    src = fx.write(tmp_path / "src.pdf")
    w0 = fx.word("2024", line=0)
    w1 = fx.word("1420", line=1)

    b_clean, a_clean, p_clean = _synthetic_gray_scene(with_metrics=True)
    bad_img = a_clean.layers["image"].copy()
    bad_img[6, 6, 0] = 100
    a_bad = Window(**{**a_clean.__dict__, "layers": {"image": bad_img}})

    real_edit_scan = scan_writer.edit_scan
    reopen_queue: list[Window] = []
    seen_doc_states: list[bool] = []

    def fake_reopen(doc, before_win: Window) -> Window:
        seen_doc_states.append(not doc.is_closed)
        return reopen_queue.pop(0)

    monkeypatch.setattr(clone_edit, "reopen_window", fake_reopen, raising=False)

    def edit_scan_clean(doc, op, layer_rect, spelling):
        rep = real_edit_scan(doc, op, layer_rect, spelling)
        rep["scan_gate"] = (GateInput(before=b_clean, plan=p_clean),)
        return rep

    # 1. Two clean ops on the same page in report-only mode.
    reopen_queue[:] = [a_clean, a_clean]
    dst_ok = tmp_path / "out_ok.pdf"
    with patch.object(scan_writer, "edit_scan", side_effect=edit_scan_clean):
        reports = session.apply(
            src,
            dst_ok,
            [
                session.TextEdit(1, list(w0.rect_pt), "2042", "edit_printed", scope="word"),
                session.TextEdit(1, list(w1.rect_pt), "1424", "edit_printed", scope="word"),
            ],
        )
    assert seen_doc_states == [True, True]
    assert len(reports) == 2
    for rep in reports:
        assert rep["scan_gate"]["status"] == "ok"
        assert rep["scan_gate"]["ok"] is True
        assert rep["writer"] in ("clone", "reflow", "barcode")
        json.dumps(rep["scan_gate"])
    with pymupdf.open(dst_ok) as saved:
        xmp = saved.get_xml_metadata() or ""
        assert "2042" not in xmp and "1424" not in xmp and "2024" not in xmp

    # 2. Failing gate in default report-only mode (enforce=False): records failure, still writes output.
    reopen_queue[:] = [a_bad]
    dst_rep_only = tmp_path / "out_report_only.pdf"
    with patch.object(scan_writer, "edit_scan", side_effect=edit_scan_clean):
        rep_fail = session.apply(
            src,
            dst_rep_only,
            [session.TextEdit(1, list(w0.rect_pt), "2042", "edit_printed", scope="word")],
        )
    assert dst_rep_only.is_file()
    assert rep_fail[0]["scan_gate"]["status"] == "failed"
    assert rep_fail[0]["scan_gate"]["failures"][0]["code"] == "exterior_damage"
    assert rep_fail[0]["scan_gate"]["failures"][0]["metric"] == "exterior"

    # 3. Failing gate in enforce=True mode: raises ScanRefusal('exterior_damage'), leaves NO output file!
    reopen_queue[:] = [a_bad]
    dst_absent = tmp_path / "must_not_exist.pdf"
    with patch.object(scan_writer, "edit_scan", side_effect=edit_scan_clean):
        with pytest.raises(ScanRefusal) as exc_info:
            session.apply(
                src,
                dst_absent,
                [session.TextEdit(1, list(w0.rect_pt), "2042", "edit_printed", scope="word")],
                enforce=True,
            )
    assert exc_info.value.code == "exterior_damage"
    assert exc_info.value.code in REFUSAL_CODES
    assert not dst_absent.exists()

    # 4. Enforce=True with a pre-existing destination file: keeps pre-existing bytes untouched!
    reopen_queue[:] = [a_bad]
    dst_existing = tmp_path / "preexisting.pdf"
    sentinel = b"%PDF-1.4\n%pre-existing-destination-sentinel\n%%EOF\n"
    dst_existing.write_bytes(sentinel)
    with patch.object(scan_writer, "edit_scan", side_effect=edit_scan_clean):
        with pytest.raises(ScanRefusal):
            session.apply(
                src,
                dst_existing,
                [session.TextEdit(1, list(w0.rect_pt), "2042", "edit_printed", scope="word")],
                enforce=True,
            )
    assert dst_existing.read_bytes() == sentinel


def test_session_apply_report_only_guards_gate_exception_and_enforce_refuses(tmp_path: Path, monkeypatch):
    """Item 1: report-only never breaks a save on reopen_window/check exceptions; records status='error' with type only."""
    fx = build_scan_fixture("flate_gray", scenario="horizontal", with_ocr=True)
    src = fx.write(tmp_path / "src.pdf")
    w0 = fx.word("2024", line=0)

    def boom_reopen(doc, before_win):
        raise ValueError("scan window outside the selected image: SECRET_USER_STRING_77")

    monkeypatch.setattr(clone_edit, "reopen_window", boom_reopen)

    # 1. Report-only mode: save succeeds, status='error', exception class recorded, zero text/value leakage.
    dst_saved = tmp_path / "saved_despite_gate_error.pdf"
    reports = session.apply(
        src,
        dst_saved,
        [session.TextEdit(1, list(w0.rect_pt), "2042", "edit_printed", scope="word")],
        enforce=False,
    )
    assert dst_saved.is_file()
    assert dst_saved.read_bytes().startswith(fx.pdf_bytes)
    gate = reports[0]["scan_gate"]
    assert gate["status"] == "error"
    assert gate["ok"] is None
    assert gate["error"] == "ValueError"
    assert gate["unchecked"] == ["gate_error"]
    assert "SECRET_USER_STRING_77" not in json.dumps(reports)
    with pymupdf.open(dst_saved) as saved:
        assert "SECRET_USER_STRING_77" not in (saved.get_xml_metadata() or "")

    # 2. Enforce mode: exception becomes ScanRefusal and writes no output file.
    dst_refused = tmp_path / "refused_on_gate_error.pdf"
    with pytest.raises(ScanRefusal) as exc_info:
        session.apply(
            src,
            dst_refused,
            [session.TextEdit(1, list(w0.rect_pt), "2042", "edit_printed", scope="word")],
            enforce=True,
        )
    assert exc_info.value.code == "unverified_style"
    assert exc_info.value.detail.get("error") == "ValueError"
    assert "SECRET_USER_STRING_77" not in json.dumps(exc_info.value.detail)
    assert not dst_refused.exists()


def test_jpx_revision_prefix_marks_unchecked_never_passed(tmp_path: Path):
    """Item 5: GateInput whose before.revision starts with 'jpx-' is recorded as 'unchecked' (reason 'jpx'), never 'ok'."""
    fx = build_scan_fixture("flate_gray", scenario="horizontal", with_ocr=True)
    src = fx.write(tmp_path / "src.pdf")
    dst = tmp_path / "dst.pdf"
    w0 = fx.word("2024", line=0)

    b_clean, _a_clean, p_clean = _synthetic_gray_scene(with_metrics=True)
    b_jpx = Window(**{**b_clean.__dict__, "revision": "jpx-0123456789abcdef"})
    real_edit_scan = scan_writer.edit_scan

    def edit_scan_jpx_prefix(doc, op, layer_rect, spelling):
        rep = real_edit_scan(doc, op, layer_rect, spelling)
        rep["scan_gate"] = (GateInput(before=b_jpx, plan=p_clean),)
        return rep

    with patch.object(scan_writer, "edit_scan", side_effect=edit_scan_jpx_prefix):
        reports = session.apply(
            src,
            dst,
            [session.TextEdit(1, list(w0.rect_pt), "2042", "edit_printed", scope="word")],
            enforce=True,
        )
    gate = reports[0]["scan_gate"]
    assert gate["status"] == "unchecked"
    assert gate["ok"] is None
    assert gate["unchecked"] == ["jpx"]


def test_refusal_codes_plumbed_across_locales_ui_js_worker_and_cli(tmp_path: Path, capsys):
    ko_cat = i18n.catalog("ko")
    en_cat = i18n.catalog("en")

    # 1. Every code in REFUSAL_CODES (including exterior_damage and style_mismatch) has Korean & English copy + hints.
    for code in sorted(REFUSAL_CODES):
        assert f"ui.{code}" in ko_cat and f"ui.{code}Hint" in ko_cat
        assert f"ui.{code}" in en_cat and f"ui.{code}Hint" in en_cat
        err_ko = ui.scan_refusal_error(ScanRefusal(code, {"metric": "moved"}), "ko")
        err_en = ui.scan_refusal_error(ScanRefusal(code, {"metric": "moved"}), "en")
        assert err_ko["code"] == err_en["code"] == code
        assert "저장하지 않았습니다" in err_ko["message_ko"]
        assert "nothing was saved" in err_en["message_en"]

    # 2. CLI returns failure exit code 1 with localized message and writes no output file.
    fx = build_scan_fixture("ccitt", scenario="horizontal", with_ocr=True)
    src = fx.write(tmp_path / "cli_src.pdf")
    dst = tmp_path / "cli_out.pdf"
    r = fx.word("2024", line=0).rect_pt
    for test_code in ("neighbour_risk", "exterior_damage", "style_mismatch"):
        with patch("pdf_patch.clone_edit.edit_printed", side_effect=ScanRefusal(test_code)):
            rc_ko = cli.main(
                [
                    "--lang",
                    "ko",
                    "edit-printed",
                    str(src),
                    "--page",
                    "1",
                    "--rect",
                    *(str(v) for v in r),
                    "--text",
                    "2042",
                    "-o",
                    str(dst),
                ]
            )
            err_out_ko = capsys.readouterr().err
            assert rc_ko == 1
            assert ko_cat[f"ui.{test_code}"] in err_out_ko
            assert not dst.exists()

            rc_en = cli.main(
                [
                    "--lang",
                    "en",
                    "edit-printed",
                    str(src),
                    "--page",
                    "1",
                    "--rect",
                    *(str(v) for v in r),
                    "--text",
                    "2042",
                    "-o",
                    str(dst),
                ]
            )
            err_out_en = capsys.readouterr().err
            assert rc_en == 1
            assert en_cat[f"ui.{test_code}"] in err_out_en
            assert not dst.exists()

    # 3. scan.js AND web/worker.js parity + live execution of worker.js refusal branch on uncaught Pyodide PythonError!
    node = shutil.which("node")
    if node:
        repo_root = Path(__file__).resolve().parents[1]
        scan_js = (repo_root / "src/pdf_patch/ui_static/scan.js").as_uri()
        worker_js_path = str(repo_root / "web/worker.js")
        ko_expected = {c: [ko_cat[f"ui.{c}"], ko_cat[f"ui.{c}Hint"]] for c in sorted(REFUSAL_CODES)}
        en_expected = {c: [en_cat[f"ui.{c}"], en_cat[f"ui.{c}Hint"]] for c in sorted(REFUSAL_CODES)}
        script = f"""
            import fs from 'node:fs';
            import vm from 'node:vm';
            import {{ SCAN_REFUSAL_CODES, refusalMessage }} from {json.dumps(scan_js)};

            const expectedCodes = {json.dumps(sorted(REFUSAL_CODES))};
            const koExpected = {json.dumps(ko_expected, ensure_ascii=False)};
            const enExpected = {json.dumps(en_expected, ensure_ascii=False)};

            const got = [...SCAN_REFUSAL_CODES].sort();
            if (JSON.stringify(got) !== JSON.stringify(expectedCodes)) {{
              throw new Error('scan.js codes mismatch: ' + got);
            }}
            for (const code of expectedCodes) {{
              const ko = refusalMessage({{ code, message: code }}, 'ko');
              const en = refusalMessage({{ code, message: code }}, 'en');
              if (ko !== koExpected[code][0]) throw new Error('scan.js ko mismatch for ' + code);
              if (en !== enExpected[code][0]) throw new Error('scan.js en mismatch for ' + code);
            }}

            // Execute web/worker.js in a sandboxed VM and test BOTH catalog parity and uncaught PythonError refusal handling.
            const workerSrc = fs.readFileSync({json.dumps(worker_js_path)}, 'utf8');
            const outbox = [];
            let throwMode = null;
            const selfObj = {{
              location: {{ href: 'https://local.test/v/test/worker.js' }},
              postMessage(msg) {{ outbox.push(msg); }},
              importScripts() {{}},
            }};
            selfObj.loadPyodide = async () => ({{
              async loadPackage() {{}},
              FS: {{ mkdir() {{}} }},
              unpackArchive() {{}},
              runPython() {{
                return async () => {{
                  if (throwMode) throw throwMode();
                  return {{ status: 200, headers: {{ 'Content-Type': 'application/json' }}, body: new Uint8Array(2) }};
                }};
              }},
            }});
            const ctx = vm.createContext({{
              self: selfObj,
              importScripts: selfObj.importScripts,
              loadPyodide: selfObj.loadPyodide,
              URL,
              Response,
              Request,
              TextEncoder,
              TextDecoder,
              MessageChannel,
              Uint8Array,
              ArrayBuffer,
              setTimeout,
              clearTimeout,
            }});
            vm.runInContext(workerSrc, ctx);

            await new Promise((resolve) => {{
              selfObj.postMessage = (msg) => {{
                outbox.push(msg);
                if (msg.id === 1 && !msg.startup) resolve();
              }};
              selfObj.onmessage({{ data: {{ id: 1, op: 'boot', wheel: 'pkg.whl', buffers: {{ 'python.zip': new ArrayBuffer(0) }} }} }});
            }});

            // Test every code in REFUSAL_CODES via uncaught Pyodide PythonError (no .code property on Error!) in ko and en.
            let reqId = 10;
            for (const code of expectedCodes) {{
              for (const [lang, cat] of [['ko', koExpected], ['en', enExpected]]) {{
                const id = ++reqId;
                throwMode = () => {{
                  const pyErr = new Error('PythonError: Traceback (most recent call last):\\n  File \"clone_edit.py\", line 1\\npdf_patch.scan_types.ScanRefusal: ' + code);
                  pyErr.name = 'PythonError';
                  return pyErr;
                }};
                const reply = await new Promise((resolve) => {{
                  selfObj.postMessage = (msg) => {{ if (msg.id === id) resolve(msg); }};
                  selfObj.onmessage({{
                    data: {{
                      id,
                      op: 'request',
                      method: 'POST',
                      path: '/api/edit-text',
                      headers: {{ 'accept-language': lang }},
                      bytes: new TextEncoder().encode('{{}}').buffer,
                    }},
                  }});
                }});
                if (reply.status !== 400) throw new Error('Expected 400 from worker refusal branch, got ' + reply.status + ' for ' + code);
                const body = JSON.parse(new TextDecoder().decode(reply.bytes));
                if (body.code !== code) throw new Error('Worker code mismatch: ' + body.code + ' != ' + code);
                if (body.message_ko !== koExpected[code][0]) throw new Error('Worker message_ko mismatch for ' + code);
                if (body.message_en !== enExpected[code][0]) throw new Error('Worker message_en mismatch for ' + code);
                if (body.suggestion !== cat[code][1]) throw new Error('Worker suggestion mismatch for ' + code + ' (' + lang + ')');
              }}
            }}
            console.log('WORKER_AND_SCAN_JS_OK');
        """
        out = subprocess.check_output([node, "--input-type=module", "-e", script], text=True, encoding="utf-8")
        assert "WORKER_AND_SCAN_JS_OK" in out


def test_r44_u0_session_rsr_hook_guard_payload_and_ui_web_isolation(tmp_path: Path, monkeypatch):
    """R44 U0 (M2): `session.apply(..., rsr=k)` requires `PDF_PATCH_TEST_HOOKS=1` and a single
    `edit_printed` op; allows unchanged spelling and returns `rsr = {cell_box, source_ink,
    drawn_alpha, font, window_kind, lossy, glyph_rot}`; ordinary `apply` is byte-identical;
    and `ui.py`, `cli.py`, `ui_static/`, and `web/` never pass or reference `rsr`.
    """
    import ast
    import io as _io

    fx = build_scan_fixture("flate_gray", scenario="horizontal", with_ocr=True)
    w_target = fx.word("formed", line=0)
    src = fx.write(tmp_path / "rsr_src.pdf")
    dst_blocked = tmp_path / "rsr_blocked.pdf"
    op_same = session.TextEdit(1, list(w_target.rect_pt), "formed", "edit_printed", scope="word")

    # 1. Blocked unless PDF_PATCH_TEST_HOOKS == "1".
    monkeypatch.delenv("PDF_PATCH_TEST_HOOKS", raising=False)
    with pytest.raises(ValueError, match="PDF_PATCH_TEST_HOOKS=1"):
        session.apply(src, dst_blocked, [op_same], rsr=1)
    assert not dst_blocked.exists()

    monkeypatch.setenv("PDF_PATCH_TEST_HOOKS", "0")
    with pytest.raises(ValueError, match="PDF_PATCH_TEST_HOOKS=1"):
        session.apply(src, dst_blocked, [op_same], rsr=1)
    assert not dst_blocked.exists()

    # 2. Enabled with PDF_PATCH_TEST_HOOKS=1: validate type, range, and single edit_printed op.
    monkeypatch.setenv("PDF_PATCH_TEST_HOOKS", "1")
    for bad_rsr in (True, False, -1, "1"):
        with pytest.raises(ValueError, match="non-negative int"):
            session.apply(src, dst_blocked, [op_same], rsr=bad_rsr)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="single edit_printed"):
        session.apply(src, dst_blocked, [op_same, op_same], rsr=0)
    with pytest.raises(ValueError, match="single edit_printed"):
        session.apply(
            src,
            dst_blocked,
            [session.TextEdit(1, list(w_target.rect_pt), "formed", "edit_text", scope="word")],
            rsr=0,
        )

    # 3. Unchanged-spelling forced redraw (`"formed"` -> `"formed"`, `rsr=1` redraws `'o'`) succeeds
    #    and returns exact `rsr` dictionary with native arrays matching saved pixels.
    dst_rsr = tmp_path / "rsr_ok.pdf"
    reports = session.apply(src, dst_rsr, [op_same], rsr=1)
    assert len(reports) == 1
    rep = reports[0]
    assert "rsr" in rep
    rsr_data = rep["rsr"]
    assert set(rsr_data.keys()) == {
        "cell_box",
        "source_ink",
        "drawn_alpha",
        "font",
        "window_kind",
        "lossy",
        "glyph_rot",
    }
    l_px, t_px, r_px, b_px = rsr_data["cell_box"]
    src_ink = rsr_data["source_ink"]
    drawn_alpha = rsr_data["drawn_alpha"]
    assert isinstance(src_ink, np.ndarray) and src_ink.dtype == np.bool_
    assert isinstance(drawn_alpha, np.ndarray) and drawn_alpha.dtype == np.float32
    assert src_ink.shape == drawn_alpha.shape
    assert src_ink.any() and int(src_ink.sum()) == int(src_ink[t_px:b_px, l_px:r_px].sum())
    assert 0.0 <= float(drawn_alpha.min()) < float(drawn_alpha.max()) <= 1.0
    assert rep["rendered"] == ["o"]

    # Ordinary edit omits `rsr` even when PDF_PATCH_TEST_HOOKS=1 is set.
    dst_ord = tmp_path / "ord_ok.pdf"
    rep_ord = session.apply(
        src,
        dst_ord,
        [session.TextEdit(1, list(w_target.rect_pt), "forged", "edit_printed", scope="word")],
    )
    assert "rsr" not in rep_ord[0]

    # 4. AST + source + HTTP check: `ui.py`, `cli.py`, `ui_static/`, and `web/` never pass `rsr`.
    repo_root = Path(__file__).resolve().parents[1]
    for rel_py in ("src/pdf_patch/ui.py", "src/pdf_patch/cli.py", "web/editor.py"):
        tree = ast.parse((repo_root / rel_py).read_text(encoding="utf-8"), filename=rel_py)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                assert "rsr" not in kw_names, f"{rel_py} must never pass rsr=... in call at line {node.lineno}"
    for rel_js in ("src/pdf_patch/ui_static/scan.js", "src/pdf_patch/ui_static/app.js", "web/worker.js", "web/app.mjs"):
        p_js = repo_root / rel_js
        if p_js.exists():
            js_txt = p_js.read_text(encoding="utf-8")
            assert "rsr" not in js_txt, f"{rel_js} must not reference test-only rsr hook"

    seen_apply_kwargs: list[dict] = []
    real_apply = ui.applicant.apply

    def _spy_apply(s, d, ops_list, **kwargs):
        seen_apply_kwargs.append(dict(kwargs))
        return real_apply(s, d, ops_list, **kwargs)

    monkeypatch.setattr(ui.applicant, "apply", _spy_apply)
    ui_sess = ui.Session(str(src), allow_ocr=False)
    try:
        handler_cls = ui.make_handler(ui_sess, "tok", 8123)
        raw_body = json.dumps(
            {"page": 1, "rect": list(w_target.rect_pt), "value": "forged", "scope": "word", "rsr": 1}
        ).encode()

        h = handler_cls.__new__(handler_cls)
        h.command = "POST"
        h.path = "/api/edit-text"
        h.headers = {
            "X-Token": "tok",
            "Host": "127.0.0.1:8123",
            "Content-Type": "application/json",
            "Content-Length": str(len(raw_body)),
        }
        h.rfile = _io.BytesIO(raw_body)
        h.wfile = _io.BytesIO()
        status_holder: list[int] = []
        h.send_response = lambda code, _msg=None: status_holder.append(code)
        h.send_header = lambda _k, _v: None
        h.end_headers = lambda: None
        h.do_POST()
        assert status_holder == [200]
        assert seen_apply_kwargs and all("rsr" not in kw for kw in seen_apply_kwargs)
    finally:
        ui_sess.close()


def _kerned_move_scene() -> tuple[Window, Window, EditPlan]:
    """Synthetic HAT -> YAT scene where fresh 'Y' kerns 3 columns into moved retained 'A''s box."""
    from dataclasses import replace

    h, w = 80, 140
    paper_val = 242
    ink_val = 26

    before_img = np.full((h, w, 1), paper_val, dtype=np.uint8)
    own_h = np.zeros((h, w), dtype=bool)
    ret_a = np.zeros((h, w), dtype=bool)
    ret_t = np.zeros((h, w), dtype=bool)
    foreign = np.zeros((h, w), dtype=bool)
    labels = np.zeros((h, w), dtype=np.int32)

    # Source 'H' (replaced own cluster) at x=22..33, y=24..44 (height=20, stem=3).
    own_h[24:44, 22:25] = True
    own_h[24:44, 30:33] = True
    own_h[33:36, 22:33] = True

    # Source retained 'A' at x=38..50, y=24..44: apex at x=42..46, legs widen below y=30 so
    # upper-left corner (x=38..41, y=24..29) is empty paper where 'Y' will kern after shift=(-2, 0).
    ret_a[24:30, 42:46] = True
    ret_a[30:44, 38:41] = True
    ret_a[30:44, 47:50] = True
    ret_a[35:38, 38:50] = True

    # Source retained 'T' at x=53..65, y=24..44 -> shifted (-2, 0) to (51, 24, 63, 44).
    ret_t[24:27, 53:65] = True
    ret_t[24:44, 58:61] = True

    before_img[own_h, 0] = ink_val
    before_img[ret_a, 0] = ink_val
    before_img[ret_t, 0] = ink_val

    labels[own_h] = 1
    labels[ret_a] = 2
    labels[ret_t] = 3

    h_bbox = (22, 24, 33, 44)
    a_src_bbox = (38, 24, 50, 44)
    t_src_bbox = (53, 24, 65, 44)
    shift = (-2, 0)
    a_dst_bbox = (36, 24, 48, 44)
    t_dst_bbox = (51, 24, 63, 44)
    y_box = (22, 24, 39, 44)  # Overlaps a_dst_bbox on columns x=36..39!

    clusters = (
        Cluster(bbox=h_bbox, mask=own_h[24:44, 22:33].copy(), kind="own", order=0),
        Cluster(bbox=a_src_bbox, mask=ret_a[24:44, 38:50].copy(), kind="peer", order=1),
        Cluster(bbox=t_src_bbox, mask=ret_t[24:44, 53:65].copy(), kind="peer", order=2),
    )
    reg = Registration(
        frame=Frame(advance="x", sign=1, glyph_rot=0, skew=0.0),
        band=(24, 44),
        labels=labels,
        own=own_h,
        foreign=foreign,
        clusters=clusters,
        snapped=h_bbox,
        expanded=False,
        straddle=(),
        alignment="left",
        confidence={"ownership": "measured", "direction": "measured"},
    )

    after_img = before_img.copy()
    after_img[own_h | ret_a | ret_t, 0] = paper_val

    # Fresh 'Y' at x=22..39, y=24..44: upper arms at y=24..28 span x=22..25 and x=36..39
    # (overhanging 3 columns into moved 'A''s empty top-left corner x=36..39, y=24..28),
    # stem at x=29..32, y=28..44 (total height 20 px, stem width 3 px).
    y_ink = np.zeros((h, w), dtype=bool)
    y_ink[24:29, 22:25] = True
    y_ink[24:29, 36:39] = True
    y_ink[28:32, 25:36] = True
    y_ink[31:44, 29:32] = True

    a_dst = np.zeros((h, w), dtype=bool)
    ay, ax = np.nonzero(ret_a)
    a_dst[ay + shift[1], ax + shift[0]] = True

    t_dst = np.zeros((h, w), dtype=bool)
    ty, tx = np.nonzero(ret_t)
    t_dst[ty + shift[1], tx + shift[0]] = True

    assert not (y_ink & a_dst).any(), "kerned 'Y' shares columns with 'A' without colliding ink"
    after_img[y_ink, 0] = ink_val
    after_img[a_dst, 0] = before_img[ret_a, 0]
    after_img[t_dst, 0] = before_img[ret_t, 0]

    placements = (
        ("Y", y_box),
        ("A", a_dst_bbox),
        ("T", t_dst_bbox),
    )
    permitted = own_h | ret_a | ret_t | y_ink | a_dst | t_dst
    for _ch, (gx0, gy0, gx1, gy1) in placements:
        permitted[gy0:gy1, gx0:gx1] = True

    metrics = LineMetrics(
        baseline=44.0,
        class_heights={"x": 14.0, "cap": 20.0, "asc": 20.0, "desc": 8.0, "digit": 20.0, "cjk": None},
        class_source={"x": "peer", "cap": "peer", "asc": "peer", "desc": "peer", "digit": "peer", "cjk": "unknown"},
        stroke_h=3.0,
        stroke_v=3.0,
        color=(float(ink_val),),
        color_spread=2.0,
        blur_sigma=0.4,
        noise=1.0,
        pitch=None,
        mono=None,
        serif=None,
        samples_per_xheight=14.0,
        bilevel=False,
    )
    to_page = (0.5, 0.0, 0.0, 0.5, 10.0, 20.0)
    before = Window(
        page=1,
        shape=(h, w),
        sources=((5, 0, (0, 0, w, h)),),
        layers={"image": before_img},
        ink_layer="image",
        layer_to_window={"image": (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)},
        kind="gray",
        lossy=False,
        to_page=to_page,
        origin=(0, 0),
        revision="rev-u3-0",
        words=(("HAT", (22, 24, 65, 44)),),
    )
    after = replace(before, layers={"image": after_img}, revision="rev-u3-1", words=(("YAT", (22, 24, 63, 44)),))
    plan = EditPlan(
        registration=reg,
        metrics=metrics,
        new_text="YAT",
        permitted=permitted,
        moves=(Move(cluster=1, shift=shift), Move(cluster=2, shift=shift)),
        placements=placements,
        hidden_ops=(
            HiddenOp(kind="delete", text="HAT", rect_pt=(21.0, 32.0, 42.5, 42.0), source_rect_pt=(21.0, 32.0, 42.5, 42.0), shift_pt=(0.0, 0.0)),
            HiddenOp(kind="insert", text="YAT", rect_pt=(21.0, 32.0, 41.5, 42.0), source_rect_pt=None, shift_pt=(0.0, 0.0)),
        ),
    )
    return before, after, plan


def test_r44_u3_kerned_retained_letter_passes_readback():
    """U3 (P6): kerned fresh glyph overhanging into a moved retained letter's box passes readback."""
    before, after, plan = _kerned_move_scene()
    y_box = dict(plan.placements)["Y"]
    a_box = dict(plan.placements)["A"]
    assert y_box[2] > a_box[0]
    verdict = scancheck.check(before, after, plan)
    assert verdict.ok and not verdict.unchecked, verdict


@pytest.mark.parametrize(("destroy", "expected_metric"), [("A", "moved"), ("Y", "height")])
def test_r44_u3_damaged_moved_or_fresh_letter_fails_readback(destroy: str, expected_metric: str):
    """U3 (P6): destroying moved 'A' fails `moved`, and destroying overhanging fresh 'Y' fails `height`."""
    from dataclasses import replace

    before, after, plan = _kerned_move_scene()
    boxes = dict(plan.placements)
    samples = after.layers["image"].copy()
    l, t, r, b = boxes[destroy]
    damaged_mask = np.zeros(after.shape, dtype=bool)
    damaged_mask[t : (t + b) // 2, l:r] = True
    if destroy == "Y":
        for mv in plan.moves:
            cl = plan.registration.clusters[mv.cluster]
            ry, rx = np.nonzero(cl.mask)
            damaged_mask[cl.bbox[1] + mv.shift[1] + ry, cl.bbox[0] + mv.shift[0] + rx] = False
    samples[damaged_mask, 0] = 242
    damaged = replace(after, layers={"image": samples})
    verdict = scancheck.check(before, damaged, plan)
    assert not verdict.ok
    assert any(f.metric == expected_metric for f in verdict.failures), verdict


def test_r44_u3_unassigned_free_ink_in_moved_box_fails_permitted():
    """U3 (P6): stray free ink inside a moved glyph box outside overlapping fresh placements fails `permitted`."""
    from dataclasses import replace

    before, after, plan = _kerned_move_scene()
    samples = after.layers["image"].copy()
    # Paint 4 unassigned pixels at x=43..45, y=25..27 inside moved 'A' (36, 24, 48, 44):
    # outside moved 'A''s mask (apex is x=40..44 after -2 shift -> use x=45..47!) and outside 'Y' (22, 24, 39, 44).
    samples[25:27, 45:47, 0] = 26
    tainted = replace(after, layers={"image": samples})
    verdict = scancheck.check(before, tainted, plan)
    assert not verdict.ok
    assert any(f.code == "exterior_damage" and f.metric == "permitted" and f.measured == 4.0 for f in verdict.failures), verdict


def test_r44_u3_all_retained_moves_without_fresh_glyph_rejects_unassigned_ink():
    """U3 (P6): when all placements are moved retained clusters (`fresh_coverage` empty), clean moves pass and stray ink fails."""
    from dataclasses import replace

    before, after, plan = _kerned_move_scene()
    # Erase fresh 'Y' so only moved 'A' and 'T' remain (pure deletion HAT -> AT).
    samples = after.layers["image"].copy()
    samples[24:44, 22:36, 0] = 242
    samples[24:29, 36:39, 0] = 242
    after_at = replace(after, layers={"image": samples}, words=(("AT", (36, 24, 63, 44)),))
    plan_at = replace(
        plan,
        new_text="AT",
        placements=(("A", (36, 24, 48, 44)), ("T", (51, 24, 63, 44))),
        hidden_ops=(
            HiddenOp(kind="delete", text="HAT", rect_pt=(21.0, 32.0, 42.5, 42.0), source_rect_pt=(21.0, 32.0, 42.5, 42.0), shift_pt=(0.0, 0.0)),
            HiddenOp(kind="insert", text="AT", rect_pt=(28.0, 32.0, 41.5, 42.0), source_rect_pt=None, shift_pt=(0.0, 0.0)),
        ),
    )
    clean_v = scancheck.check(before, after_at, plan_at)
    assert clean_v.ok and not clean_v.unchecked, clean_v

    bad_samples = samples.copy()
    bad_samples[25:27, 45:47, 0] = 26
    bad_v = scancheck.check(before, replace(after_at, layers={"image": bad_samples}), plan_at)
    assert not bad_v.ok
    assert any(f.code == "exterior_damage" and f.metric == "permitted" and f.measured == 4.0 for f in bad_v.failures), bad_v


def _jpx_reopen_scan(path: Path, mask_kind: str | None) -> dict[str, pymupdf.Rect]:
    import io as _io
    from PIL import Image, ImageDraw, ImageFont
    from pdf_patch import overlay

    width, height = 432, 86
    face = ImageFont.truetype(_io.BytesIO(pymupdf.Font("helv").buffer), 26)
    mask = Image.new("L", (width, height))
    boxes: dict[str, pymupdf.Rect] = {}
    for x, word in ((28, "HILL"), (141, "FIELD"), (260, "HILLS")):
        body = Image.new("L", mask.size)
        ImageDraw.Draw(body).text((x, 52), word, font=face, anchor="ls", fill=255)
        mask.paste(255, mask=body)
        boxes[word] = pymupdf.Rect(body.getbbox())
    alpha = np.asarray(mask)
    with pymupdf.open() as doc:
        page = doc.new_page(width=width, height=height)

        def jpx(pixels: np.ndarray) -> None:
            buf = _io.BytesIO()
            Image.fromarray(pixels).save(buf, "JPEG2000")
            page.insert_image(page.rect, stream=buf.getvalue())

        if mask_kind:
            jpx(np.full(alpha.shape, 241, np.uint8))
            jpx(np.full(alpha.shape, 25, np.uint8))
            fg = page.get_images()[-1][0]
            if mask_kind == "Mask":
                data = np.packbits(alpha < 128, axis=1)
                options = "/ImageMask true /BitsPerComponent 1"
            else:
                data = alpha
                options = "/ColorSpace /DeviceGray /BitsPerComponent 8"
            mask_ref = overlay.new_stream_object(
                doc,
                f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} {options} >>",
                data.tobytes(),
                compress=True,
            )
            doc.xref_set_key(fg, mask_kind, f"{mask_ref} 0 R")
        else:
            jpx(241 - np.rint(alpha.astype(float) * (241 - 25) / 255).astype(np.uint8))
        for word, rect in boxes.items():
            overlay.insert_hidden_text(page, rect, word)
        doc.save(path)
    return boxes


def _jpx_page_ink(page: pymupdf.Page) -> np.ndarray:
    pm = page.get_pixmap(colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width) < 128


@pytest.mark.parametrize("mask_kind", [None, "Mask", "SMask"])
def test_r44_u2_session_save_reopen_edit_jpx(tmp_path: Path, mask_kind: str | None):
    """U2 (K2): session.apply restages finalized JPX Forms across successive save/reopen/edit rounds."""
    src, first, second = (tmp_path / name for name in ("scan.pdf", "first.pdf", "second.pdf"))
    boxes = _jpx_reopen_scan(src, mask_kind)
    with pymupdf.open(src) as doc:
        before = clone_edit.upright_window(doc, 1, boxes["HILL"], area=doc[0].rect)
        original = _jpx_page_ink(doc[0])

    for old, new, source, output in (("HILL", "ILL", src, first), ("ILL", "IL", first, second)):
        with pymupdf.open(source) as doc:
            (rect,) = [pymupdf.Rect(w[:4]) for w in doc[0].get_text("words") if w[4] == old]
        op = session.TextEdit(1, list(rect), new, "edit_printed", layer_rect=list(rect))
        session.apply(source, output, [op])
        with pymupdf.open(output) as doc:
            page = doc[0]
            assert new in [w[4] for w in page.get_text("words")]
            win = clone_edit.reopen_window(doc, before)
            painted = _jpx_page_ink(page)
            assert win.shape == before.shape and win.kind == before.kind
            native = win.layers[win.ink_layer]
            if mask_kind:
                if mask_kind == "Mask":
                    np.testing.assert_array_equal(native, painted)
                else:
                    assert np.all(native[painted])
                    np.testing.assert_array_equal(native[:, 115:], before.layers["mask"][:, 115:])
            else:
                np.testing.assert_array_equal(native[..., 0] < 128, painted)
            np.testing.assert_array_equal(painted[:, 115:], original[:, 115:])
            assert painted[:, :115].sum() < original[:, :115].sum()
            occupied = np.r_[False, painted[:, :115].any(axis=0)]
            assert np.count_nonzero(occupied[1:] & ~occupied[:-1]) == len(new)
            original = painted


@pytest.mark.parametrize("mask_kind", ["Mask", "SMask"])
def test_r44_u2_session_second_edit_beyond_previous_jpx_patch(tmp_path: Path, mask_kind: str):
    """U2 (K2): session.apply edits a different word beyond a previous masked JPX patch without losing prior patch ink."""
    src, first, second = (tmp_path / name for name in ("scan.pdf", "first.pdf", "second.pdf"))
    boxes = _jpx_reopen_scan(src, mask_kind)
    for old, new, source, output in (("HILL", "ILL", src, first), ("FIELD", "FELD", first, second)):
        rect = list(boxes[old])
        session.apply(source, output, [session.TextEdit(1, rect, new, "edit_printed", layer_rect=rect)])
    with pymupdf.open(first) as a, pymupdf.open(second) as b:
        old_ink = _jpx_page_ink(a[0])
        new_ink = _jpx_page_ink(b[0])
        np.testing.assert_array_equal(new_ink[:, :120], old_ink[:, :120])
        np.testing.assert_array_equal(new_ink[:, 225:], old_ink[:, 225:])
        assert new_ink[:, 120:225].sum() < old_ink[:, 120:225].sum()
        assert {"ILL", "FELD", "HILLS"} == {w[4] for w in b[0].get_text("words")}


def test_r44_u2_session_then_standalone_writer_reopens_masked_jpx(tmp_path: Path):
    """U2 (K2): standalone clone_edit.edit_printed reopens a masked JPX previously saved by session.apply."""
    src, first, second = (tmp_path / name for name in ("scan.pdf", "first.pdf", "second.pdf"))
    boxes = _jpx_reopen_scan(src, "Mask")
    rect = list(boxes["HILL"])
    session.apply(src, first, [session.TextEdit(1, rect, "ILL", "edit_printed", layer_rect=rect)])
    clone_edit.edit_printed(str(first), str(second), 1, boxes["FIELD"], "FELD", ocr=False)
    with pymupdf.open(first) as a, pymupdf.open(second) as b:
        old_ink, new_ink = _jpx_page_ink(a[0]), _jpx_page_ink(b[0])
        np.testing.assert_array_equal(new_ink[:, :120], old_ink[:, :120])
        np.testing.assert_array_equal(new_ink[:, 225:], old_ink[:, 225:])
        assert new_ink[:, 120:225].sum() < old_ink[:, 120:225].sum()
