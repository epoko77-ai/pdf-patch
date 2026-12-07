"""The final stock selection uses source shapes and checks the placed native matte."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pdf_patch import clone_edit, scan_face, scan_synth
from pdf_patch.scan_types import LineMetrics


def renderer():
    heights = dict(cap=34., x=24., asc=34., digit=34.)
    metrics = LineMetrics(40., heights, {}, 4., 4., (0.,), 0., .4, 0., None,
                          False, False, 24., False)
    return scan_synth.Renderer(metrics, stroke=4.)


def test_draw_known_faces_with_line_pen_and_height():
    writer = renderer()
    writer.latin = "cour"
    controls = {c: scan_face._trim(writer.render(c).alpha) for c in "PERM"}
    fit = scan_face._fit(renderer(), controls)
    assert fit.face == "cour" and fit.margin >= scan_face.MARGIN
    assert fit.width_scale == pytest.approx(1.)


def test_indistinguishable_faces_keep_original(monkeypatch):
    monkeypatch.setattr(scan_face, "_distance", lambda *args: .1)
    writer = renderer()
    writer.latin = "tibo"
    fit = scan_face._fit(writer, {"P": np.ones((24, 17)), "R": np.ones((25, 19))})
    assert (fit.face, fit.margin, fit.width_scale) == ("tibo", 0., 1.)


def test_sparse_line_borrows_only_from_its_revision_and_tier(monkeypatch):
    writer = renderer()
    target = scan_face.Fit("cour", .55, .85, 2)
    controls = {"P": np.ones((24, 16)), "R": np.ones((24, 18))}
    monkeypatch.setattr(scan_face, "_controls", lambda *args: controls)
    monkeypatch.setattr(scan_face, "_fit", lambda *args: target)
    reg = SimpleNamespace(snapped=(0, 0, 24, 24))
    window = SimpleNamespace(revision="source-site", to_page=(1,0,0,1,0,0))

    def select(revision):
        return scan_face.choose(writer, window, reg, list(controls), {}, (), None, revision, {})

    assert select("source-a") == target
    del controls["R"]
    assert select("source-a") == target
    assert select("source-b").face == "helv"
    writer.metrics = replace(writer.metrics, stroke_h=8)
    assert select("source-a").face == "helv"


def test_prewrite_split_replans_with_original_face_only():
    complete = np.eye(9, dtype=bool)
    split = complete.copy()
    split[4] = False
    attempts = []

    @clone_edit._scan_operation
    def apply():
        original = clone_edit._scan_samples.get().get("original_faces", False)
        attempts.append(original)
        scan_face.check_placement("helv", "X", complete if original else split)
        return "saved"

    assert apply() == "saved"
    assert attempts == [False, True]
    assert clone_edit._scan_samples.get() is None
    scan_face.check_placement("helv", "i", split)
