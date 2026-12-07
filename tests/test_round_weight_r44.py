from types import SimpleNamespace

import numpy as np
import pytest

from pdf_patch import scan_face, scan_synth, scancheck


def bowl(thickness):
    ink = np.ones((20, 15), np.float32)
    ink[thickness:-thickness, thickness:-thickness] = 0
    ink[[0, -1], :2] = ink[[0, -1], -2:] = 0
    return ink


class BowlRenderer:
    latin = "tiro"
    edit_has_cjk = False
    width_scale = 1.
    metrics = SimpleNamespace(mono=True, pitch=16., class_heights={"x": 20.})

    def _render_stock(self, char):
        # c has the same outline in both faces. It supplies a genuine tie.
        width = 1 if self.latin == "tiro" or char == "c" else 3
        return scan_synth.Glyph(bowl(width), 0, -20, 16., self.latin)


@pytest.mark.parametrize("peers, accepted", [
    ({}, False), ({"e": bowl(1)}, False), ({"c": bowl(1)}, False), ({"e": bowl(3)}, True),
])
def test_a_round_weight_switch_requires_better_same_class_ink(monkeypatch, peers, accepted):
    monkeypatch.setattr(scan_face, "LATIN", ("tiro", "tibo"))
    writer = BowlRenderer()
    original = writer._render_stock("o")
    evidence = scancheck.RegisteredStroke(3., 1., (("l", 3.),))
    line = scan_face._StrokeLine((), evidence, (("o", 16.),), peers)
    observed = dict(measured=1., ink_width=15, ink_height=20, round_controls=peers)
    glyph, decision = scan_face._weight_glyph(writer, "o", original, line, observed)
    if accepted:
        assert glyph.font == "tibo"
        assert decision["round_peers"] == ("e",)
        assert decision["round_trial_loss"] < decision["round_parent_loss"]
    else:
        assert glyph is original and decision is None


def test_replaced_ink_cannot_verify_its_own_class():
    erased = np.zeros((30, 45), bool)
    erased[4:24, 6:21] = True
    samples = (("e", bowl(3), (1, 1, 16, 21)), ("e", bowl(1), (19, 1, 34, 21)),
               ("T", bowl(3), None), ("a", bowl(2), None))
    line = scan_face._StrokeLine((), None, (), {}, samples, (100, 200))
    plan = SimpleNamespace(registration=SimpleNamespace(own=erased))
    controls = scan_face._round_controls(line, SimpleNamespace(origin=(95, 197)), plan)
    assert set(controls) == {"e", "a"}
    np.testing.assert_array_equal(controls["e"], bowl(1))


def test_bowls_shafts_and_diagonals_have_distinct_evidence_classes():
    assert all(scan_face._stroke_class(c) == "round" for c in "oecasgéOQSC0689응")
    assert all(scan_face._stroke_class(c) == "straight" for c in "IlTHELdbhknmurijftpq이")
    assert all(scan_face._stroke_class(c) == "diagonal" for c in "Xv7스")
