"""A source shaft and its saved stock glyph are measured on native ink."""
import numpy as np
import pytest
from dataclasses import replace

from pdf_patch import scancheck
from test_scan_gate_r40 import _synthetic_gray_scene


def upright_stem(width):
    mask = np.zeros((30,22), bool)
    mask[:,8:8+width] = True
    mask[:3,2:20] = True
    return mask


def test_only_printed_shafts_supply_the_registered_pen():
    crossing = np.eye(30,dtype=bool) | np.fliplr(np.eye(30,dtype=bool))
    assert scancheck.registered_stroke([("H",crossing),("X",crossing)],20) is None
    control = scancheck.registered_stroke([("T",upright_stem(4)),("가",upright_stem(6))],20)
    assert control.peers == (("T",4.),("가",6.))
    assert control.expected == 5.
    assert control.tolerance == 1.
    assert control.read(np.pad(upright_stem(7),((3,9),(6,1)))) == 7.


@pytest.mark.parametrize("enforce", [False,True])
def test_independent_saved_pen_is_reported_with_unchecked_style(enforce):
    before,after,plan = _synthetic_gray_scene(with_metrics=False)
    parent = scancheck.verdict_dict(scancheck.check(before,after,plan))
    reference = scancheck.registered_stroke([("T",upright_stem(7))],20)
    token = scancheck.stroke_target_provider.set(lambda win,p:{0:(reference,enforce)})
    try:
        result = scancheck.verdict_dict(scancheck.check(before,after,plan))
    finally:
        scancheck.stroke_target_provider.reset(token)
    assert "stroke_readback" not in parent
    assert "unverified_style" in result["unchecked"]
    row, = result.pop("stroke_readback")
    assert row["char"] == "N" and row["status"] == "measured" and row["placement"] == 0
    assert row["expected"] == 7 and row["measured"] == 3
    # The fixture's stationary diagonal strike cuts both vertical legs of
    # this placed glyph; excluding its pixels leaves three ink components.
    assert row["ink_width"] == 7 and row["ink_height"] == 20 and row["components"] == 3
    assert row["within_tolerance"] is False
    if enforce:
        assert any(f["metric"]=="stroke" and f["measured"]==3 for f in result["failures"])
    else:
        assert result == parent


def test_overlapping_fresh_placements_cannot_supply_a_saved_stem():
    before, after, plan = _synthetic_gray_scene(with_metrics=False)
    plan = replace(plan, placements=plan.placements + (plan.placements[0],))
    reference = scancheck.registered_stroke([("T",upright_stem(3))],20)
    parent = scancheck.verdict_dict(scancheck.check(before,after,plan))
    token = scancheck.stroke_target_provider.set(lambda win,p:{0:(reference,False)})
    try:
        assert scancheck.verdict_dict(scancheck.check(before,after,plan)) == parent
    finally:
        scancheck.stroke_target_provider.reset(token)
