from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pdf_patch import scan_face


def cell(char, x, *, width=8, ink=b"printed", source=None):
    return scan_face._Cell(char, (x, 0, x+width, 14), source, ink, False)


def layout(*cells, pitch=None, moves=()):
    return scan_face._Layout(cells, frozenset(moves), 0, pitch)


def proposal(advance=20.):
    # The source window has a native origin of (100,0). The two observed
    # bodies centre on x=104 and x=124, fixing the phase of this 20px line.
    peers = (("H", None, (0, 0, 8, 14)), ("I", None, (22, 0, 26, 14)))
    line = scan_face._StrokeLine((), None, (), {}, peers, (100, 0))
    return {0: (line, {"advance": advance})}


def test_nominal_pitch_cannot_displace_a_cloned_neighbour():
    parent = layout(cell("X", 100), cell("T", 120), pitch=20)
    trial = layout(cell("X", 101, width=6), cell("T", 117), pitch=20)
    assert not scan_face._keeps_layout(parent, trial, proposal())


@pytest.mark.parametrize("x,advance,allowed", [(101,20,True), (104,20,False), (120,20,False), (100,23,False)])
def test_monospaced_draw_uses_measured_pitch_and_original_cell(x, advance, allowed):
    parent = layout(cell("E", 100), pitch=20.)
    trial = layout(cell("E", x), pitch=20.)
    assert scan_face._keeps_layout(parent, trial, proposal(advance)) == allowed


def test_retained_ink_can_return_to_its_source_verbatim():
    original_box = (125, 0, 133, 14)
    parent = layout(cell("X", 100), cell("T", 126, source=original_box))
    fresh = cell("X", 100, width=7, ink=b"new")
    restored = replace(cell("T", 125), source_exact=True)
    assert scan_face._keeps_layout(parent, layout(fresh, restored), proposal())
    assert not scan_face._keeps_layout(parent, layout(fresh, replace(restored, source_exact=False)), proposal())
    # A changed bitmap in the incumbent location also fails.
    altered = replace(parent.cells[1], samples=b"redrawn")
    assert not scan_face._keeps_layout(parent, layout(fresh, altered), proposal())


def test_layout_observer_uses_saved_native_samples_and_document_coordinates():
    before = SimpleNamespace(origin=(12, 40))
    reg = SimpleNamespace(frame=SimpleNamespace(advance="x"), clusters=[SimpleNamespace(bbox=(0, 0, 3, 6))])
    plan = SimpleNamespace(registration=reg, moves=[SimpleNamespace(cluster=0, shift=(3, 0))],
                           placements=[("T", (3, 0, 6, 6))], metrics=None)
    source = np.zeros((6, 6, 1), np.uint8)
    saved = source.copy()
    saved[2:5, 4] = 127
    edit = SimpleNamespace(layout=None)
    token = scan_face._edit.set(edit)
    try:
        scan_face._observe_layout(before, plan, source, saved)
        first, = edit.layout.cells
        assert first.box == (15, 40, 18, 46) and first.moved_from == (12, 40, 15, 46)
        assert not first.source_exact
        saved[3, 4] = 128
        scan_face._observe_layout(before, plan, source, saved)
        assert edit.layout.cells[0].samples != first.samples
    finally:
        scan_face._edit.reset(token)


@pytest.mark.parametrize("parent_advance, placed_advance", [(20., 20.), (25., 19.)])
def test_stroke_refit_keeps_valid_tracking_before_a_retained_run(monkeypatch, parent_advance, placed_advance):
    from pdf_patch import scan_synth, scancheck

    class Writer:
        latin = "tiro"
        edit_has_cjk = False
        width_scale = 1.
        metrics = SimpleNamespace(mono=False, class_heights={})

        def _render_stock(self, char):
            # A solid shaft with a measured width of three pixels.
            return scan_synth.Glyph(np.ones((16, 3)), 0, -16, 19., self.latin)

    writer = Writer()
    monkeypatch.setattr(scan_face, "LATIN", ("tiro",))
    monkeypatch.setattr(scan_face, "check_placement", lambda *args: None)
    evidence = scancheck.RegisteredStroke(3., 1., (("I", 3.),))
    line = scan_face._StrokeLine((), evidence, (("H", 19.),), {})
    original = replace(writer._render_stock("H"), advance=parent_advance)
    parent = dict(ink_width=4, ink_height=16, measured=5., placements={0},
                  layout=layout(cell("H", 100), cell("I", 120, source=(118, 0, 126, 14))))
    glyph, decision = scan_face._weight_glyph(writer, "H", original, line, parent)
    assert decision and decision["advance"] == glyph.advance == placed_advance
