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
    Frame,
    GateInput,
    HiddenOp,
    LineMetrics,
    Move,
    REFUSAL_CODES,
    Registration,
    ScanRefusal,
    Window,
)
from scan_fixtures import build_scan_fixture


def _synthetic_gray_scene(
    *,
    lossy: bool = False,
    with_metrics: bool = True,
) -> tuple[Window, Window, EditPlan]:
    """Build a clean synthetic before/after Window pair + EditPlan with:
    - target word `own` at x=20..44, y=24..44 (height 20 px, baseline y=44)
    - crossing diagonal foreign strike across x=14..52
    - moved neighbour word (with a descender down to y=52 and a comma) at x=56..82 -> shifted +14 px to x=70..96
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

    # Neighbour cluster at x=56..82: x-height body y=30..44 + descender y=44..52 + comma at x=79..81, y=42..49.
    nb_full = np.zeros((h, w), dtype=bool)
    nb_full[30:44, 58:61] = True
    nb_full[30:44, 65:68] = True
    nb_full[30:52, 65:68] = True  # descender tail below baseline y=44!
    nb_full[42:49, 79:81] = True  # trailing comma!

    # Foreign diagonal strike crossing target word (x=14..50).
    for idx, sx in enumerate(range(14, 50)):
        sy = 42 - idx // 2
        foreign[sy : sy + 2, sx] = True

    # Foreign pixels stay protected (never owned).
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

    # Compose clean `after` image: erase `own` and vacated `nb_full`, paint new 3-char word "NEW"
    # at x=22..48, y=24..44 (cap height 20, stem width 3), shift `nb_full` by (+14, 0), keep `foreign` intact.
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
    # Foreign strike remains untouched on top.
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
    labels = np.zeros((h, w), dtype=np.int32)

    own[18:38, 16:19] = True
    own[18:38, 24:27] = True
    nb[24:38, 48:51] = True
    nb[24:46, 54:57] = True  # descender
    mask_b |= own | nb
    labels[own] = 1
    labels[nb] = 2

    bg_b = np.full((bh, bw, 3), (244, 240, 228), dtype=np.uint8)
    fg_b = np.full((bh, bw, 3), (198, 172, 180), dtype=np.uint8)  # un-inked pale pink-grey elsewhere
    iy, ix = np.nonzero(mask_b)
    fg_b[iy // 2, ix // 2] = (32, 36, 80)  # dark navy ink under original mask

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

    # T1 mode (metrics=None): passes pixel/move/foreign/exterior/hidden invariants and records unverified_style.
    b_no_m, a_no_m, p_no_m = _synthetic_gray_scene(lossy=False, with_metrics=False)
    v_no_m = scancheck.check(b_no_m, a_no_m, p_no_m)
    assert v_no_m.ok is True
    assert v_no_m.failures == ()
    assert v_no_m.unchecked == ("unverified_style",)

    # Clean 3-layer MRC case.
    b_mrc, a_mrc, p_mrc = _synthetic_mrc_scene()
    v_mrc = scancheck.check(b_mrc, a_mrc, p_mrc)
    assert v_mrc.ok is True
    assert v_mrc.failures == ()


def test_inject_1_5x_glyph_yields_height_failure():
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    bad_img = after.layers["image"].copy()
    # Inflate first replacement glyph 'N' from 20 px (y=24..44) to 30 px (1.5x, y=14..44).
    bad_img[14:24, 22:25, 0] = 26
    bad_perm = plan.permitted.copy()
    bad_perm[14:44, 22:29] = True
    bad_placements = (("N", (22, 14, 29, 44)), *plan.placements[1:])
    bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})
    bad_plan = EditPlan(**{**plan.__dict__, "placements": bad_placements, "permitted": bad_perm})

    verdict = scancheck.check(before, bad_after, bad_plan)
    assert verdict.ok is False
    assert any(f.code == "height" and f.metric == "height" for f in verdict.failures)
    assert verdict.retry_knob == "size"


def test_inject_recoloured_moved_word_yields_moved_colour_failure():
    # 1. Single-image moved word recoloured from ink=26 to pale grey=160.
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    bad_img = after.layers["image"].copy()
    cl = plan.registration.clusters[1]
    x0, y0, x1, y1 = cl.bbox
    dx, dy = plan.moves[0].shift
    ry, rx = np.nonzero(cl.mask)
    bad_img[y0 + dy + ry, x0 + dx + rx, 0] = 160
    bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})

    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "moved_colour" for f in verdict.failures)
    assert verdict.retry_knob is None

    # 2. 3-layer MRC moved word whose mask shifted cleanly but foreground stayed pale pink-grey.
    b_mrc, a_mrc, p_mrc = _synthetic_mrc_scene()
    bad_fg = b_mrc.layers["fg"].copy()  # un-updated foreground at destination!
    bad_mrc_after = Window(**{**a_mrc.__dict__, "layers": {**a_mrc.layers, "fg": bad_fg}})
    v_mrc = scancheck.check(b_mrc, bad_mrc_after, p_mrc)
    assert v_mrc.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "moved_colour" for f in v_mrc.failures)


def test_inject_chopped_descender_yields_moved_failure():
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    bad_img = after.layers["image"].copy()
    # Chop the moved neighbour's descender below the line band (y=44..52 at shifted x=72..82).
    bad_img[44:52, 70:96, 0] = 242
    bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})

    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert any(f.code == "neighbour_risk" and f.metric == "moved" for f in verdict.failures)
    assert verdict.retry_knob is None


def test_inject_erased_strike_yields_foreign_failure():
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    bad_img = after.layers["image"].copy()
    # Wipe crossing strike pixels inside the permitted target area to paper.
    struck_inside = plan.registration.foreign & plan.permitted
    assert struck_inside.any()
    bad_img[struck_inside, 0] = 242
    bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})

    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert any(f.code == "inseparable_ink" and f.metric == "foreign" for f in verdict.failures)
    assert verdict.retry_knob is None


def test_inject_displaced_hidden_word_yields_hidden_text_failure():
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    # Leave the moved neighbour's hidden word at its old unshifted coordinates instead of +14 px.
    unshifted_words = (
        after.words[0],
        ("group,", (58, 30, 81, 52)),
    )
    bad_after = Window(**{**after.__dict__, "words": unshifted_words})

    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert any(f.code == "hidden_text" and f.metric == "hidden_text" for f in verdict.failures)
    assert verdict.retry_knob is None


@pytest.mark.parametrize("lossy", [False, True])
def test_inject_one_changed_exterior_pixel_yields_exterior_failure(lossy: bool):
    before, after, plan = _synthetic_gray_scene(lossy=lossy, with_metrics=True)
    bad_img = after.layers["image"].copy()
    # Flip a single exterior control pixel at (y=6, x=6), well outside plan.permitted.
    assert not plan.permitted[6, 6]
    bad_img[6, 6, 0] = 180
    bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})

    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert any(f.code == "exterior" and f.metric == "exterior" for f in verdict.failures)
    assert verdict.retry_knob is None


def test_inject_residual_own_ink_yields_residual_failure():
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    # Replacement covers only x=22..29, leaving old `own` stem at x=32..35 un-erased!
    short_placements = (("I", (22, 24, 29, 44)),)
    bad_img = after.layers["image"].copy()
    bad_img[24:44, 30:48, 0] = 242
    bad_img[24:44, 32:35, 0] = 26  # surviving old `own` stem outside new placement!
    bad_img[plan.registration.foreign, 0] = before.layers["image"][plan.registration.foreign, 0]
    bad_after = Window(**{**after.__dict__, "layers": {"image": bad_img}})
    bad_plan = EditPlan(**{**plan.__dict__, "new_text": "I", "placements": short_placements})

    verdict = scancheck.check(before, bad_after, bad_plan)
    assert verdict.ok is False
    assert any(f.code == "residual" and f.metric == "residual" for f in verdict.failures)
    assert verdict.retry_knob == "erase"


def test_patent_guardrail3_permitted_includes_same_line_moved_neighbours_only():
    """Guardrail 3 (R40): EditPlan.permitted covers target + integer-shifted same-line neighbours;
    any change on another line or column outside EditPlan.permitted is rejected."""
    before, after, plan = _synthetic_gray_scene(with_metrics=True)
    # Same-line moved neighbour inside plan.permitted passes.
    assert scancheck.check(before, after, plan).ok is True

    # Touching even one pixel on a second line (y=68, x=30) outside plan.permitted fails.
    other_line = after.layers["image"].copy()
    other_line[68, 30, 0] = 40
    bad_after = Window(**{**after.__dict__, "layers": {"image": other_line}})
    verdict = scancheck.check(before, bad_after, plan)
    assert verdict.ok is False
    assert verdict.failures[0].code == "exterior"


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
        # Prove reopen_window is called on the live open staged Document inside the op loop.
        seen_doc_states.append(not doc.is_closed)
        return reopen_queue.pop(0)

    monkeypatch.setattr(clone_edit, "reopen_window", fake_reopen, raising=False)

    # 1. Two clean ops on the same page in report-only mode: each judged per-op, GateInput popped, XMP clean.
    def edit_scan_clean(doc, op, layer_rect, spelling):
        rep = real_edit_scan(doc, op, layer_rect, spelling)
        rep["scan_gate"] = (GateInput(before=b_clean, plan=p_clean),)
        return rep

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
        # Ensure JSON-serializable (no Window/ndarray leaked).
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
    assert rep_fail[0]["scan_gate"]["failures"][0]["code"] == "exterior"

    # 3. Failing gate in enforce=True mode: raises ScanRefusal, leaves NO output file!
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


def test_refusal_codes_plumbed_across_locales_ui_js_and_cli(tmp_path: Path, capsys):
    ko_cat = i18n.catalog("ko")
    en_cat = i18n.catalog("en")

    # Every code in REFUSAL_CODES has plain Korean and English messages + hints.
    for code in sorted(REFUSAL_CODES):
        assert f"ui.{code}" in ko_cat and f"ui.{code}Hint" in ko_cat
        assert f"ui.{code}" in en_cat and f"ui.{code}Hint" in en_cat
        err_ko = ui.scan_refusal_error(ScanRefusal(code, {"metric": "moved"}), "ko")
        err_en = ui.scan_refusal_error(ScanRefusal(code, {"metric": "moved"}), "en")
        assert err_ko["code"] == err_en["code"] == code
        assert "저장하지 않았습니다" in err_ko["message_ko"]
        assert "nothing was saved" in err_en["message_en"]

    # CLI returns failure exit code 1 with localized message and writes no output file.
    fx = build_scan_fixture("ccitt", scenario="horizontal", with_ocr=True)
    src = fx.write(tmp_path / "cli_src.pdf")
    dst = tmp_path / "cli_out.pdf"
    r = fx.word("2024", line=0).rect_pt
    with patch("pdf_patch.clone_edit.edit_printed", side_effect=ScanRefusal("neighbour_risk")):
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
        assert "저장하지 않았습니다" in err_out_ko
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
        assert "nothing was saved" in err_out_en
        assert not dst.exists()

    # scan.js exports matching SCAN_REFUSAL_CODES and refusalMessage for Korean and English.
    node = shutil.which("node")
    if node:
        scan_js = (Path(__file__).resolve().parents[1] / "src/pdf_patch/ui_static/scan.js").as_uri()
        script = f"""
            import {{ SCAN_REFUSAL_CODES, refusalMessage }} from {json.dumps(scan_js)};
            const expected = {json.dumps(sorted(REFUSAL_CODES))};
            const got = [...SCAN_REFUSAL_CODES].sort();
            if (JSON.stringify(got) !== JSON.stringify(expected)) throw new Error('codes mismatch: ' + got);
            for (const code of expected) {{
              const ko = refusalMessage({{ code, message: code }}, 'ko');
              const en = refusalMessage({{ code, message: code }}, 'en');
              if (!ko || !ko.includes('저장하지 않았습니다')) throw new Error('bad ko for ' + code + ': ' + ko);
              if (!en || !en.includes('nothing was saved')) throw new Error('bad en for ' + code + ': ' + en);
            }}
            console.log('SCAN_JS_OK');
        """
        out = subprocess.check_output([node, "--input-type=module", "-e", script], text=True)
        assert "SCAN_JS_OK" in out
