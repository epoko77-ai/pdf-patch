"""Painted native mask centres determine the coarse pigment cells to update."""
import numpy as np
import pymupdf as pdf
import pytest

from pdf_patch import clone_edit, overlay
from test_scan_writer_r40 import _fixture, _samples


@pytest.mark.parametrize("last", [0, 3])
def test_reopened_pigment_covers_first_and_last_painted_rows(tmp_path, last):
    path, dst = tmp_path / "source.pdf", tmp_path / "saved.pdf"
    _fixture(path, "mrc")
    with overlay.open_copy(path, dst) as doc:
        page = doc[0]
        fg, mask, parent, *_ = clone_edit._resolve_scan_placement(doc, clone_edit.placements(page))
        before, pigment, backing = _samples(doc, "mrc")
        # Both strokes stop within a coarse foreground cell. For last=0 the
        # entire paint rectangle is shorter than one foreground sample.
        paint = np.zeros(before.shape, bool)
        paint[55, 45] = True
        paint[55+last, 50] = True
        rect = pdf.Rect(44, 55, 52, 56+last)
        color = np.array([18, 37, 59], np.uint8)
        dirty = {}
        clone_edit._contrast_mrc_foreground(doc, page, parent, fg, rect, dirty,
                                            target_ink=color, paint_mask_raw=paint, mask_placement=mask)
        overlay.reencode_in_place(doc, parent, dirty[parent][0])
        overlay.save_incremental(doc)
    with pdf.open(dst) as doc:
        saved_mask, saved_fg, saved_bg = _samples(doc, "mrc")
    expected = pigment.copy()
    expected[55//2, 45//2] = color
    expected[(55+last)//2, 50//2] = color
    np.testing.assert_array_equal(saved_fg, expected)
    np.testing.assert_array_equal(saved_mask, before)
    np.testing.assert_array_equal(saved_bg, backing)


def test_empty_paint_support_does_not_colour_the_rect(tmp_path):
    path = tmp_path / "mrc.pdf"
    _, words, _ = _fixture(path, "mrc")
    with pdf.open(path) as doc:
        page = doc[0]
        fg, mask, parent, *_ = clone_edit._resolve_scan_placement(doc, clone_edit.placements(page))
        dirty = {}
        clone_edit._contrast_mrc_foreground(doc, page, parent, fg, words[0][1], dirty,
                                            target_ink=np.array([18, 37, 59]),
                                            paint_mask_raw=np.zeros((mask.height, mask.width), bool),
                                            mask_placement=mask)
        assert not dirty
