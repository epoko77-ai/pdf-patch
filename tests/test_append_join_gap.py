"""Letters appended after intact source letters keep the source's letter gap (접수 -> 접수신청서)."""
import numpy as np

from pdf_patch import clone_edit
from pdf_patch.clone_edit import _GlyphPlan, _close_append_joins


def _alpha(width, left=0, right=0, height=10):
    a = np.zeros((height, left + width + right), np.float32)
    a[:, left:left + width] = 1.
    return a


def _retained(x, width):
    return _GlyphPlan(char="x", source="cloned", alpha=_alpha(width), core_left=0, core_w=width,
                      dy_top=0., advance_px=float(width), ink_color=None, retained=object(),
                      source_xy=(float(x), 0.))


def _rendered(width, bearing):
    # A rendered letter's alpha includes its side bearings; core_w spans the whole alpha.
    a = _alpha(width, bearing, bearing)
    return _GlyphPlan(char="y", source="rendered", alpha=a, core_left=0, core_w=a.shape[1],
                      dy_top=0., advance_px=float(a.shape[1]), ink_color=None)


def test_added_letters_close_to_the_source_letter_gap():
    plans = [_retained(0, 20), _retained(24, 20), _rendered(18, 3), _rendered(18, 3)]
    groups = [[0, 1], [2], [3]]
    # Source gap between the two intact letters is 4. The first added letter's ink starts at
    # 44 + 3 + 6 = 53, a gap of 9 after the intact ink ending at 44.
    fitted = [(0, 0), (24, 0), (50, 0), (74, 0)]
    out = _close_append_joins(plans, groups, fitted, left=0)
    assert out[:2] == fitted[:2]
    first_ink = out[2][0] + 3
    assert first_ink - 44 == 4  # the source gap (4) is above the 2-sample floor
    # The following added letter moves by the same amount, keeping its own spacing.
    assert out[3][0] - out[2][0] == fitted[3][0] - fitted[2][0]


def test_never_pushes_right_or_moves_intact_letters():
    plans = [_retained(0, 20), _retained(24, 20), _rendered(18, 3)]
    groups = [[0, 1], [2]]
    tight = [(0, 0), (24, 0), (42, 0)]  # ink at 45: gap 1, tighter than the source
    assert _close_append_joins(plans, groups, tight, left=0) == tight


def test_without_a_measured_source_gap_nothing_moves():
    plans = [_retained(0, 20), _rendered(18, 3)]
    fitted = [(0, 0), (40, 0)]
    assert _close_append_joins(plans, [[0], [1]], fitted, left=0) == fitted
    assert clone_edit._close_append_joins is _close_append_joins


def test_insertions_between_intact_letters_stay_put():
    plans = [_retained(0, 20), _retained(24, 20), _rendered(18, 3), _retained(80, 20)]
    groups = [[0, 1], [2], [3]]
    fitted = [(0, 0), (24, 0), (50, 0), (80, 0)]
    assert _close_append_joins(plans, groups, fitted, left=0) == fitted
