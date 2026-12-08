"""U37: drawn glyphs land inside the source's own measured envelope."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pdf_patch import clone_edit, reflow, scan_face, scan_synth
from pdf_patch.scan_types import LineMetrics


def metrics(**k):
    heights = dict(cap=34., x=24., asc=34., digit=34.)
    base = LineMetrics(40., heights, {}, 4., 4., (0.,), 0., 0., 0., None, False, False, 24., False)
    return replace(base, **k)


# C. A glyph keeps the stock face's own stroke ratio to the letters the pen was measured on.

def test_high_contrast_letter_keeps_face_ratio_to_measured_word():
    assert scan_synth._stroke_contrast("tiro", "X", "ExDir") < .94
    writer = scan_synth.Renderer(metrics(), stroke=5.)
    writer.latin = "tiro"
    word_pen = writer.render("X").alpha
    writer.stroke_text = "ExDir"
    face_pen = writer.render("X").alpha
    measure = clone_edit._measure_stroke_width
    assert measure(face_pen) < measure(word_pen)


def test_monoline_ratio_inside_fit_tolerance_is_the_same_pen():
    assert abs(scan_synth._stroke_contrast("helv", "X", "UNDER")-1) <= .06
    writer = scan_synth.Renderer(metrics(), stroke=5.)
    before = writer.render("X").alpha
    writer.stroke_text = "UNDER"
    assert np.array_equal(writer.render("X").alpha, before)


# D. A family switch must beat every family that could still be the original's equal.

def fit_with(monkeypatch, original, ranks):
    monkeypatch.setattr(scan_synth.Renderer, "_render_stock",
                        lambda self, char: SimpleNamespace(alpha=np.full((24, 17), ranks[self.latin])))
    monkeypatch.setattr(scan_face, "_trim", lambda alpha: alpha)
    monkeypatch.setattr(scan_face, "_distance", lambda source, drawn: float(drawn[0, 0]))
    writer = scan_synth.Renderer(metrics(), stroke=4.)
    writer.latin = original
    return scan_face._fit(writer, {c: np.ones((24, 17)) for c in "ExDr"})


def test_two_families_that_both_reject_the_original_do_not_keep_it(monkeypatch):
    ranks = dict(helv=.31, hebo=.28, tiro=.12, tibo=.23, cour=.146, cobo=.16)
    assert fit_with(monkeypatch, "helv", ranks).face == "tiro"


def test_family_the_original_could_still_equal_blocks_the_switch(monkeypatch):
    ranks = dict(helv=.15, hebo=.2, tiro=.12, tibo=.2, cour=.14, cobo=.2)
    fit = fit_with(monkeypatch, "helv", ranks)
    assert fit.face == "helv" and fit.margin < scan_face.MARGIN


# B. Every drawn body sits on the tilted line's measured slope at its own place.

def test_level_line_keeps_the_median_body_baseline():
    line = reflow._sloped_baseline(50., 0., 100., [(80., 60.), (100., 61.), (120., 60.)])
    assert line(10.) == line(300.) == 60.


def test_tilted_line_baseline_follows_its_slope_from_reference_bodies():
    slope = -.0125
    bodies = [(x, 1909.+slope*(x-1920.)) for x in (1879., 1908., 1935., 1961.)]
    line = reflow._sloped_baseline(1900., slope, 1920., bodies)
    assert line(1920.) == pytest.approx(1909.)
    assert line(1889.) == pytest.approx(1909.+.3875)
    assert line(2066.) == pytest.approx(1909.-1.825)


def test_without_bodies_the_measured_level_holds_at_its_place():
    line = reflow._sloped_baseline(80., .01, 40.)
    assert line(40.) == 80. and line(140.) == pytest.approx(81.)
