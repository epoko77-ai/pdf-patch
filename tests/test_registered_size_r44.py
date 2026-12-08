from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest

from pdf_patch import scan_face as face, scan_synth as synth


def body(w, h=18):
    return np.ones((h, w), np.float32)


def test_width_transfer_uses_drawn_widths_and_requires_consistent_peers():
    # The letter itself is drawn 20 wide; peers drawn the same way: I 8, H 24.
    drawn = {"I": 8, "H": 24}.get
    samples = (("I", body(4), None), ("H", body(12), None))
    assert face._size_target(samples, "X", 20, drawn) == (10, 18)
    # Peers printed exactly as drawn leave the letter inside their band.
    assert face._size_target((("I", body(8), None), ("H", body(24), None)), "X", 20, drawn) is None
    # A printed I as wide as the drawn one supports the incumbent proportions.
    assert face._size_target((*samples, ("I", body(8), None)), "X", 20, drawn) is None
    # A directly measured X supersedes any transfer from another letter.
    assert face._size_target((*samples, ("X", body(14), None)), "X", 20, drawn) == (14, 18)
    assert face._size_target(samples, "a", 20, drawn) is None
    # A peer the writer cannot draw in this face carries no evidence.
    assert face._size_target(samples, "X", 20, {"H": 24}.get) == (10, 18)
    assert face._size_target(samples, "X", 20, lambda c: None) is None


def test_class_transfer_carries_the_pen_of_both_drawings():
    """r44 open cell 152: s among a, m, e in Courier Bold, true width 23 px."""
    printed = (("a", body(24, 23), None), ("m", body(28, 22), None), ("e", body(24, 23), None))
    drawn = {"a": 29, "m": 36, "e": 29}.get
    width, height = face._size_target(printed, "s", 26, drawn)
    assert (round(width, 2), height) == (round(24 * 26 / 29, 2), 23)
    assert abs(width - 23) <= max(1, .08 * 23)
    # r44 open cell 32: a 3 drawn 24 beside a 0 drawn 22, both printed at
    # those widths. Bare outlines of 3 and 0 are equally wide; the drawn
    # proportion keeps the incumbent 3.
    assert face._size_target((("0", body(22, 37), None),) * 2, "3", 24, {"0": 22}.get) is None


def test_drawn_widths_measure_the_writer_raster():
    calls = []

    class Writer:
        width_scale = 1.

        def _render_stock(self, char):
            calls.append(char)
            if char == "b":
                raise synth.ScanRefusal("no_matching_typeface", {"reason": "unmeasured_line_class"})
            font = "helv" if char != "W" else "cour"
            return synth.Glyph(np.pad(body({"a": 9, "W": 11}.get(char, 7), 10), 2), 0, -10, 8., font)

    measure = face._drawn_widths(Writer(), "helv")
    assert measure("a") == 9 and measure("a") == 9
    assert measure("W") is None          # drawn in another face
    assert measure("\u0378") is None    # no outline in this face
    assert measure("ab") is None         # not one letter
    assert measure("b") is None          # refused by the writer: no evidence, no refusal
    assert calls == ["a", "W", "b"]


def test_fit_preserves_cell_baseline_and_advance():
    parent = synth.Glyph(np.pad(body(12), ((1, 0), (0, 0))), 1, -19, 16., "helv")
    reg = SimpleNamespace(frame=SimpleNamespace(advance="x", glyph_rot=0))
    writer = SimpleNamespace(size_samples=(("X", body(8), None),), source_chars=("T",),
                             source_registration=reg, stroke_line=None, width_scale=1., pen_multiplier=1.,
                             _render_stock=lambda c: replace(parent, top=-18, alpha=body(8)))
    @face.verified_writes
    def draw():
        with face.checked_edit():
            glyph = face.size_draw(writer, "X", parent)
            assert glyph.alpha.shape == parent.alpha.shape
            assert (glyph.left, glyph.top, glyph.advance) == (parent.left, parent.top, parent.advance)
            assert np.array_equal(glyph.alpha[1:, 2:10], body(8))
            assert not glyph.alpha[0].any()
            assert not glyph.alpha[:, :2].any() and not glyph.alpha[:, 10:].any()
    draw()


def test_width_fit_measures_after_pen_expansion():
    parent = synth.Glyph(body(24), 0, -18, 24., "helv")
    reg = SimpleNamespace(frame=SimpleNamespace(advance="x", glyph_rot=0))

    class Renderer:
        size_samples = (("X", body(12), None),)
        source_chars = ("T",)
        source_registration = reg
        stroke_line = None
        width_scale = 1.
        pen_multiplier = 1.

        def _render_stock(self, char):
            # Four samples of pen survive outline scaling.
            return replace(parent, alpha=body(round(20 * self.width_scale) + 4))

    @face.verified_writes
    def draw():
        with face.checked_edit():
            glyph = face.size_draw(Renderer(), "X", parent)
            assert abs(face._body_size(glyph.alpha)[0] - 12) <= synth.advance_tolerance(12)
            assert glyph.advance == parent.advance

    draw()


@pytest.mark.parametrize("printed, parent_width, drawn", [
    ((22, 23), 26, 23),  # narrowing to 22.5: rounding stops at 23, not 22
    ((23, 24), 20, 23),  # widening to 23.5: rounding stops at 23, not 24
])
def test_rounding_never_adds_to_the_correction(printed, parent_width, drawn):
    # The raster frame keeps room on both sides; the advance stays put.
    parent = synth.Glyph(np.pad(body(parent_width), ((0, 0), (4, 4))), 0, -18, 30., "helv")
    reg = SimpleNamespace(frame=SimpleNamespace(advance="x", glyph_rot=0))

    class Renderer:
        size_samples = tuple(("X", body(w), None) for w in printed)
        source_chars = ("T",)
        source_registration = reg
        stroke_line = None
        width_scale = 1.
        pen_multiplier = 1.

        def _render_stock(self, char):
            return replace(parent, alpha=body(round(parent_width * self.width_scale)))

    @face.verified_writes
    def draw():
        with face.checked_edit():
            glyph = face.size_draw(Renderer(), "X", parent)
            assert face._body_size(glyph.alpha)[0] == drawn
            assert glyph.advance == parent.advance

    draw()


def test_fit_keeps_approaching_inside_the_tolerance():
    """r44 target rows 31/34: the first X within tolerance was 56 for a 53.1 target."""
    parent = synth.Glyph(np.pad(body(69), ((0, 0), (4, 4))), 0, -18, 80., "helv")
    reg = SimpleNamespace(frame=SimpleNamespace(advance="x", glyph_rot=0))

    class Renderer:
        size_samples = (("X", body(53), None),)
        source_chars = ("T",)
        source_registration = reg
        stroke_line = None
        width_scale = 1.
        pen_multiplier = 1.

        def _render_stock(self, char):
            # Eight samples of pen survive outline scaling.
            return replace(parent, alpha=body(round(61 * self.width_scale) + 8))

    @face.verified_writes
    def draw():
        with face.checked_edit():
            glyph = face.size_draw(Renderer(), "X", parent)
            # 69 -> 55 is already within tolerance of 53; the fit goes on to 53.
            assert face._body_size(glyph.alpha)[0] == 53

    draw()


def test_stock_weights_are_the_weight_trial_families():
    assert face._stock_weights("cobo") == ("cobo", "cour")
    assert face._stock_weights("helv") == ("helv", "hebo")
    assert face._stock_weights("tibo") == ("tibo", "tiro")
    assert face._stock_weights("NanumGothic-Regular.ttf") == ("NanumGothic-Regular.ttf",)


def _weighted_writer(printed, natural, stems):
    """A Courier line: the bold incumbent reads a heavier stem than the print."""
    parent = synth.Glyph(np.pad(body(natural["cobo"], 41), ((0, 0), (3, 3))), 0, -41, 40., "cobo")
    reg = SimpleNamespace(frame=SimpleNamespace(advance="x", glyph_rot=0))
    marks = {"cobo": 1., "cour": .9}
    evidence = SimpleNamespace(expected=6., tolerance=1.2,
                               read=lambda a: next(stems[f] for f, m in marks.items() if np.isclose(a.max(), m)))

    class Renderer:
        size_samples = (("X", body(printed, 41), None),)
        source_chars = ("T",)
        source_registration = reg
        stroke_line = SimpleNamespace(evidence=evidence)
        width_scale = 1.
        pen_multiplier = 1.
        latin = "cobo"

        def _render_stock(self, char):
            width = round(natural[self.latin] * self.width_scale)
            return synth.Glyph(body(width, 41) * marks[self.latin], 0, -41, 40., self.latin)

    return Renderer(), parent


def _write(renderer, parent, saved_stem):
    """Run size_draw as the writer does. Like the stroke readback, a saved
    resize whose stem misses the line's 6 +- 1.2 raises a weight request."""
    drawings = []

    @face.verified_writes
    def publish():
        with face.checked_edit():
            glyph = face.size_draw(renderer, "X", parent)
            drawings.append(glyph)
            edit, revision = face._edit.get(), face._revision.get()
            if edit.index in revision.resized and abs(saved_stem(glyph) - 6.) > 1.2:
                raise face._RetryWeight(edit.index, {(("line",), "X"): {"measured": saved_stem(glyph)}})
            return glyph

    return publish(), drawings


def _stem(stems):
    return lambda glyph: stems[glyph.font]


def test_saved_resize_that_misses_the_pen_redraws_in_the_faces_weights():
    """#389: Courier Bold X reads 9 against the line's 6; Courier reads 7."""
    stems = {"cobo": 9., "cour": 7.}
    renderer, parent = _weighted_writer(38, {"cobo": 42, "cour": 37}, stems)
    glyph, drawings = _write(renderer, parent, _stem(stems))
    assert [g.font for g in drawings] == ["cobo", "cour"]
    assert glyph.font == "cour" and face._body_size(glyph.alpha) == (38, 41)
    assert glyph.alpha.shape == parent.alpha.shape
    assert (glyph.left, glyph.top, glyph.advance) == (parent.left, parent.top, parent.advance)


def test_saved_resize_keeps_the_parent_when_no_weight_meets_the_pen():
    stems = {"cobo": 9., "cour": 8.}
    renderer, parent = _weighted_writer(38, {"cobo": 42, "cour": 37}, stems)
    glyph, drawings = _write(renderer, parent, _stem(stems))
    assert glyph is parent and len(drawings) == 2


def test_second_saved_pen_miss_restores_the_original_size():
    renderer, parent = _weighted_writer(38, {"cobo": 42, "cour": 37}, {"cobo": 9., "cour": 7.})
    glyph, drawings = _write(renderer, parent, lambda _: 9.)
    assert [g.font for g in drawings] == ["cobo", "cour", "cobo"]
    assert glyph is parent


def test_resize_in_the_incumbent_weight_when_its_saved_pen_holds():
    stems = {"cobo": 6., "cour": 7.}
    renderer, parent = _weighted_writer(38, {"cobo": 42, "cour": 37}, stems)
    glyph, drawings = _write(renderer, parent, _stem(stems))
    assert len(drawings) == 1
    assert glyph.font == "cobo" and face._body_size(glyph.alpha) == (38, 41)


@pytest.mark.parametrize("failure", ["refused", "no_room", "readback", "condensed"])
def test_size_failure_replays_the_original_writer(failure):
    calls = []
    @face.verified_writes
    def publish():
        with face.checked_edit():
            rev, edit = face._revision.get(), face._edit.get()
            trial = edit.index not in rev.original_sizes
            calls.append(trial)
            if trial:
                rev.resized.add(edit.index)
                if failure == "refused":
                    raise ValueError("would refuse")
                if failure == "no_room":
                    return {"status": "no_room"}
                if failure == "condensed":
                    return {"status": "saved", "scale_x": .8}
                edit.size_readback_ok = False
            return {"status": "saved", "raster": b"original"}
    assert publish() == {"status":"saved", "raster":b"original"}
    assert calls == [True, False]
