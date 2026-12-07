import numpy as np
import pytest

from pdf_patch import scan_tail


def test_transport_slope_reassembles_broken_letters_on_the_native_grid():
    labels = np.zeros((85, 230), dtype=np.int32)
    for i, x in enumerate(range(15, 216, 25)):
        top = 35 - 2*i
        # Neither half is tall enough to witness this line's slope alone.
        labels[top:top+6, x:x+6] = 2*i+1
        labels[top+9:top+15, x:x+6] = 2*i+2
    source = labels.copy()
    slope = scan_tail._transport_slope(labels, (60, 26, 95, 46), 0.)
    assert slope == pytest.approx(-2/25)
    assert [round(slope*advance) for advance in (150, 100, 50)] == [-12, -8, -4]
    assert np.array_equal(labels, source)


def test_transport_slope_keeps_level_cap_line_with_varying_glyph_feet():
    labels = np.zeros((75, 240), dtype=np.int32)
    for i, x in enumerate(range(10, 220, 22)):
        labels[27:38+i, x:x+6] = i+1
    assert scan_tail._transport_slope(labels, (10, 26, 42, 46), .03) == 0.


def test_transport_slope_keeps_registration_without_enough_line_ink():
    labels = np.zeros((45, 105), dtype=np.int32)
    labels[14:27, 5:22] = 1
    assert scan_tail._transport_slope(labels, (4, 12, 24, 29), -.031) == -.031


@pytest.mark.parametrize("placement_slope, retained_cross", [(0., 0), (.05, 1)])
def test_tail_vector_leaves_the_selected_letters_in_their_placement_frame(
        monkeypatch, placement_slope, retained_cross):
    from dataclasses import replace
    from types import SimpleNamespace

    import pymupdf
    from pdf_patch import clone_edit, scan_move
    from pdf_patch.scan_types import Cluster, Window

    pixels = np.full((48, 100), 255, np.uint8)
    own = (6, 18, 12, 30)
    word = scan_tail.Word(40, 18, 47, 30)
    pixels[18:30, 6:12] = pixels[18:30, 40:47] = 0
    identity = pymupdf.Matrix(1, 1)
    window = Window(1, pixels.shape, (), {"image": pixels}, "image", {}, "bilevel", False,
                    tuple(identity), (0, 0), "", ())
    monkeypatch.setattr(clone_edit, "upright_window", lambda *a, **kw: window)
    reg, _ = scan_move.register_components(window, own, [], "left")
    kept = Cluster(own, reg.own[18:30, 6:12].copy(), "peer", 0)
    glyph = SimpleNamespace(char="I", retained=kept, source_xy=(6, 18))
    tail = scan_tail.allocate([word], 20, -.1, 95, 5)
    tail = replace(tail, placement_slope=placement_slope, masks=(np.ones((12, 7), dtype=bool),))
    image = SimpleNamespace(raw=pixels, m_d2u=identity,
                            placement=SimpleNamespace(matrix=pymupdf.Matrix(100, 48)))
    page = SimpleNamespace(rotation_matrix=identity, derotation_matrix=identity)
    gate = clone_edit._make_gate(None, page, image, pymupdf.Rect(own), own,
                                 pymupdf.Rect(0, 0, 100, 48), [(word.box, 20)], "left",
                                 "XI", [], retained=[(glyph, 26, 18)], tail=tail)
    moves = {gate.plan.registration.clusters[m.cluster].bbox: m.shift for m in gate.plan.moves}
    assert moves == {word.box: (20, -2), own: (20, retained_cross)}
