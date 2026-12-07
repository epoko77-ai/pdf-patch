"""Admissibility on the final grid and a transaction scoped to the failing edit."""
from types import SimpleNamespace

import numpy as np
import pytest

from pdf_patch import scan_face


def test_placed_face_must_keep_measured_class_height():
    # Both rectangles are connected, including after the two rows are clipped.
    matte = np.ones((21, 4), dtype=bool)
    scan_face.check_placement("helv", "1", matte, {"digit": 21.})
    scan_face.check_placement("helv", "1", matte[1:], {"digit": 21.})
    with pytest.raises(scan_face.InadmissibleFace):
        scan_face.check_placement("helv", "1", matte[2:], {"digit": 21.})


@pytest.mark.parametrize("incumbent_ok, expected", [(True, [False, True]), (False, [False, True, False])])
def test_writer_style_readback_selects_only_a_passing_incumbent(incumbent_ok, expected):
    inputs = [SimpleNamespace(plan=SimpleNamespace(switched_face=True))]
    good = dict(ok=True, failures=[], status="unchecked", unchecked=["unverified_style"])
    bad = dict(ok=False, failures=[dict(code="style_mismatch", metric="stroke")])
    attempted = []

    @scan_face.verified_writes
    def publish():
        with scan_face.checked_edit():
            assert not scan_face.use_incumbent()
            scan_face.readback(inputs, good)
        with scan_face.checked_edit():
            incumbent = scan_face.use_incumbent()
            attempted.append(incumbent)
            scan_face.readback(inputs, good if incumbent and incumbent_ok else bad)
        return incumbent

    assert publish() is incumbent_ok
    assert attempted == expected
    assert not scan_face.use_incumbent()
