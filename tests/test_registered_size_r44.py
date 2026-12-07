from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest

from pdf_patch import scan_face as face, scan_synth as synth


def body(w, h=18):
    return np.ones((h, w), np.float32)


def test_width_transfer_uses_ink_and_requires_consistent_peers(monkeypatch):
    widths = {"I": 4, "H": 12, "X": 10}
    monkeypatch.setattr(face, "_outline_width", lambda _, c: widths[c])
    samples = (("I", body(8), None), ("H", body(24), None))
    assert face._size_target(samples, "X", "helv", 30) == (20, 18)
    assert face._size_target(samples, "X", "helv", 20) is None
    assert face._size_target((*samples, ("I", body(12), None)), "X", "helv", 30) is None
    # A directly measured X supersedes any transfer from another letter.
    assert face._size_target((*samples, ("X", body(14), None)), "X", "helv", 30) == (14, 18)
    assert face._size_target(samples, "a", "helv", 28) is None


def test_fit_preserves_cell_baseline_and_advance():
    parent = synth.Glyph(np.pad(body(12), ((1, 0), (0, 0))), 1, -19, 16., "helv")
    reg = SimpleNamespace(frame=SimpleNamespace(advance="x", glyph_rot=0))
    writer = SimpleNamespace(size_samples=(("X", body(8), None),), source_chars=("T",),
                             source_registration=reg, stroke_line=None, width_scale=1.,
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
