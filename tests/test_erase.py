"""Array-level restoration and lossless PDF round trip for a filled scan."""

import numpy as np
import pymupdf
import pytest

from pdf_patch import overlay
from pdf_patch.erase import erase_region
from pdf_patch.fields import Field
from pdf_patch.fill import fill
from pdf_patch.geometry import placements


def test_colour_paper_gradient_grain_and_region_bounds():
    y, x = np.mgrid[:120, :180]
    tone = np.stack((150 + x / 3, 210 + y / 6, 205 - x / 5), axis=-1)
    noise = np.random.default_rng(42).normal(0, 2.5, tone.shape)
    page = np.rint(tone + noise).astype(np.uint8)
    # A coloured stroke with a faint antialiased fringe crosses the left edge of the selection.
    page[45:58, 40:76] = (61, 79, 104)
    page[58:60, 40:76] -= 5
    original = page.copy()
    rect = (46, 30, 98, 75)
    erased = erase_region(page, rect, seed=32)
    outside = np.ones(page.shape[:2], bool)
    outside[30:75, 46:98] = False
    np.testing.assert_array_equal(erased[outside], original[outside])
    np.testing.assert_array_equal(page, original)
    np.testing.assert_array_equal(erased, erase_region(page, rect, seed=32))
    assert not np.array_equal(erased, erase_region(page, rect, seed=33))
    residual = (erased - tone)[45:60, 46:76]
    assert np.max(np.abs(residual.mean(axis=(0, 1)))) < 1
    assert np.all((residual.std(axis=(0, 1)) > 2) & (residual.std(axis=(0, 1)) < 3.1))


@pytest.mark.parametrize("degrees,vertical", [(1, False), (-1, False), (1, True), (-1, True)])
def test_skewed_rule_profile_through_dark_stroke(degrees, vertical):
    y, x = np.mgrid[:100, :320]
    coverage = np.clip(2 - np.abs(y - 48 - (x - 160) * np.tan(np.deg2rad(degrees))), 0, 1)
    # Finite, light-gray rule with both partial-coverage edges.
    coverage[:, :20] = 0
    coverage[:, 300:] = 0
    blank = np.rint(240 - 92 * coverage).astype(np.uint8)
    page = blank.copy()
    page[34:65, 153:162] = 24
    region = (15, 28, 305, 70)
    if vertical:
        blank, page = blank.T, page.T
        region = (28, 15, 70, 305)
    restored = erase_region(page[..., None], region)[..., 0]
    diff = np.abs(restored.astype(int) - blank)
    # A subpixel edge is interpolated through the pen; the exposed rule stays exact.
    assert diff.max() <= 10
    along = diff.T if vertical else diff
    assert not along[:, :151].any() and not along[:, 164:].any()
    without_lines = erase_region(page[..., None], region, protect_lines=False)
    assert np.all(without_lines == 240)


def test_aligned_short_strokes_and_dense_ink():
    page = np.full((160, 180, 1), 230, np.uint8)
    page[36:38, 16:47] = 45
    page[36:38, 47:55] = 218  # a weak halo between two short character bars
    page[36:38, 55:90] = 45
    page[60:102, 60:102] = 25
    assert np.all(erase_region(page, (10, 25, 115, 112)) == 230)


def test_colour_rule_and_overprint_with_same_darkest_channel():
    blank = np.empty((90, 180, 3), np.uint8)
    blank[:] = (244, 232, 220)
    blank[39:42] = (30, 170, 195)
    page = blank.copy()
    page[39:42, 74:88] = (30, 60, 70)
    page[31:54, 111:118] = (30, 60, 70)
    restored = erase_region(page, (65, 27, 124, 60))
    np.testing.assert_array_equal(restored, blank)


def test_binary_grid_and_crossing():
    blank = np.full((120, 150, 1), 255, np.uint8)
    blank[50:53, :] = 0
    blank[:, 75:77] = 0
    page = blank.copy()
    for i in range(32):
        page[36 + i, 60 + i:63 + i] = 0
    rect = (45, 27, 110, 80)
    np.testing.assert_array_equal(erase_region(page, rect), blank)
    assert np.all(erase_region(page, rect, protect_lines=False)[27:80, 45:110] == 255)


def test_clipped_rect_and_rule_at_page_edge():
    blank = np.full((60, 80, 1), 255, np.uint8)
    blank[0] = 0
    page = blank.copy()
    page[0:20, 10:14] = 0
    restored = erase_region(page, (-3, -5, 85, 62))
    np.testing.assert_array_equal(restored, blank)
    for empty in [(100, 0, 101, 4), (2, 8, 6, 8), (8, 2, 3, 9)]:
        restored = erase_region(page, empty)
        np.testing.assert_array_equal(restored, page)
        assert not np.shares_memory(restored, page)


def test_fill_erase_incremental_ccitt(tmp_path):
    src, filled, corrected = (tmp_path / name for name in ("blank.pdf", "filled.pdf", "corrected.pdf"))
    blank = np.full((160, 360, 1), 255, np.uint8)
    blank[35:37, 19:333] = blank[115:117, 19:333] = 0
    blank[35:117, 19:21] = blank[35:117, 331:333] = 0
    with pymupdf.open() as doc:
        page = doc.new_page(width=180, height=80)
        image = overlay.make_image_xobject(doc, blank, colorspace="/DeviceGray", encoding="flate1")
        overlay.place_image(doc, page, image, pymupdf.Matrix(180, 0, 0, 80, 0, 0))
        doc.save(src)

    field = Field("name", 1, "cell", [10, 18, 166, 58], label="성명")
    report = fill(str(src), str(filled), {field.id: "홍길동"}, fields=[field])
    assert report[0]["mode"] == "raster"
    with overlay.open_copy(str(filled), str(corrected)) as doc:
        p, = placements(doc[0])
        r = p.pixel_rect_for(pymupdf.Rect(field.rect), pad_px=3)
        before = overlay.decode_pixels(doc, p.xref)
        restored = erase_region(before, (r.x0, r.y0, r.x1, r.y1))
        assert overlay.reencode_in_place(doc, p.xref, restored) == "ccitt-g4"
        overlay.save_incremental(doc)
    with pymupdf.open(corrected) as doc:
        after = overlay.decode_pixels(doc, placements(doc[0])[0].xref)
    roi = np.s_[r.y0:r.y1, r.x0:r.x1]
    added = (before[roi] == 0) & (blank[roi] == 255)
    assert added.sum() > 100
    assert np.all(after[roi][added] == 255)
    assert np.mean(after[roi] == blank[roi]) >= 0.995
    np.testing.assert_array_equal(after, restored)
    assert corrected.read_bytes().startswith(filled.read_bytes())
