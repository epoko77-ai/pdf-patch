"""Exact native foreground ownership under signed rational-lattice translations."""
from dataclasses import replace

import numpy as np
import pymupdf as pdf
import pytest

from pdf_patch import clone_edit, overlay, reflow, scan_move
from pdf_patch.scan_types import Move, ScanRefusal
from test_scan_writer_r40 import _fixture


def test_aligned_foreground_shift_preserves_stationary_collisions(tmp_path):
    path = tmp_path / "mrc.pdf"
    _, words, _ = _fixture(path, "mrc")
    with pdf.open(path) as doc:
        win = clone_edit.upright_window(doc, 1, words[0][1], area=doc[0].rect)
    reg = scan_move.register_clusters(win, tuple(words[0][1].irect), [tuple(words[1][1].irect)], "left")
    index = next(i for i, c in enumerate(reg.clusters) if c.kind == "peer")
    vector = scan_move.layer_aligned_shift(win, reg.frame, 3, 1)
    assert vector == (4, 0)
    _, dest = scan_move.footprints(reg, (Move(index, vector),))
    y, x = np.argwhere(dest)[0]
    forbidden = reg.foreign.copy()
    forbidden[y, x] = True
    with pytest.raises(ScanRefusal) as error:
        scan_move.transplant(win, (Move(index, vector),), replace(reg, foreign=forbidden))
    assert error.value.detail["reason"] == "stationary_ink_collision"



def test_signed_foreground_period_uses_both_native_axes(tmp_path):
    path = tmp_path / "mrc.pdf"
    _, words, _ = _fixture(path, "mrc")
    with pdf.open(path) as doc:
        win = clone_edit.upright_window(doc, 1, words[0][1], area=doc[0].rect)
    # The period of 5/2 along x is 5 mask samples. Along y it is 3.
    mapping = dict(win.layer_to_window, fg=(2.5, 0., 0., 1.5, 0.25, -0.5))
    window = replace(win, layer_to_window=mapping)
    reg = scan_move.register_clusters(win, tuple(words[0][1].irect), [], "left")
    frame = replace(reg.frame, skew=np.arctan(.45))
    for distance, side, expected in [(7, 1, (10, 6)), (-7, 1, (-5, -3)),
                                     (7, -1, (5, 3)), (-7, -1, (-10, -6))]:
        assert scan_move.layer_aligned_shift(window, frame, distance, side) == expected
    assert scan_move.layer_aligned_shift(window, replace(frame, advance="y"), 4, 1) == (5, 6)
    rotated = replace(window, layer_to_window=dict(mapping, fg=(0., 2.5, 1.5, 0., 0., 0.)))
    assert scan_move.layer_aligned_shift(rotated, frame, 7, 1) == scan_move._shift(frame, 7)


def test_rational_foreground_peer_pigment_survives_save(tmp_path):
    path, dst = tmp_path / "mrc.pdf", tmp_path / "edited.pdf"
    _, words, _ = _fixture(path, "mrc")
    with pdf.open(path) as doc:
        foreground = clone_edit.placements(doc[0])[-1]
        # A 640-sample mask over 384 foreground samples repeats every 5 mask samples.
        fw, fh = 384, foreground.height
        shade = np.arange(fw) % 17
        fg = np.broadcast_to(shade[None, :, None] + np.array([64, 72, 80]), (fh, fw, 3)).astype(np.uint8)
        doc.xref_set_key(foreground.xref, "Width", str(fw))
        doc.update_stream(foreground.xref, fg.tobytes())
        doc.saveIncr()
    with overlay.open_copy(path, dst) as doc:
        report = reflow.edit_scan_document(doc, 1, words[0][1], "older print", use_ocr=False, align="left")
        gate, = report["scan_gate"]
        assert gate.plan.moves
        overlay.save_incremental(doc)
    with pdf.open(dst) as doc:
        saved = clone_edit.reopen_window(doc, gate.before)
    for move in gate.plan.moves:
        assert move.shift[0] > 0 and move.shift[0] % 5 == 0
        sy, sx, dy, dx = scan_move._indices(gate.plan.registration, move)
        np.testing.assert_array_equal(
            saved.layers["fg"][scan_move.layer_indices(saved, "fg", dy, dx)],
            gate.before.layers["fg"][scan_move.layer_indices(gate.before, "fg", sy, sx)])
    np.testing.assert_array_equal(saved.layers["bg"], gate.before.layers["bg"])
