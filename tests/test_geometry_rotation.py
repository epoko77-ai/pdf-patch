"""Content placed in page space must land exactly there on rotated pages with a crop box offset."""

import pymupdf
import pytest

from pdf_patch.geometry import _FLIP_V, fmt_matrix, page_matrix_to_cm, pdf_to_page_matrix
from pdf_patch.native_edit import edit_text

MEDIA = (None, "[10 20 610 820]", "[-50 -30 550 770]")
CROPS = (None, (30, 40, 500, 700))


def _page(media, crop, rot):
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    if media:
        doc.xref_set_key(page.xref, "MediaBox", media)
        page = doc[0]
    if crop:
        page.set_cropbox(pymupdf.Rect(crop))
    page.set_rotation(rot)
    return doc, page


@pytest.mark.parametrize("media", MEDIA)
@pytest.mark.parametrize("crop", CROPS)
@pytest.mark.parametrize("rot", (0, 90, 180, 270))
def test_page_matrix_to_cm_places_image_exactly(media, crop, rot):
    doc, page = _page(media, crop, rot)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 10), False)
    pix.clear_with(128)
    page.insert_image(pymupdf.Rect(0, 0, 10, 10), pixmap=pix)
    name = page.get_images()[0][7]
    target = pymupdf.Rect(100, 120, 200, 170)
    cm = page_matrix_to_cm(page, pymupdf.Matrix(target.width, 0, 0, target.height, target.x0, target.y0))
    for xref in page.get_contents():
        doc.update_stream(xref, b"")
    doc.update_stream(page.get_contents()[0], f"q {fmt_matrix(cm)} cm /{name} Do Q".encode())
    got = pymupdf.Rect(doc[0].get_image_info()[0]["bbox"])
    assert all(abs(a - b) < 0.01 for a, b in zip(got, target)), (got, target)
    if rot == 0:
        assert pdf_to_page_matrix(doc[0]) == doc[0].transformation_matrix


@pytest.mark.parametrize("rot", (90, 180, 270))
def test_native_edit_on_rotated_cropped_page(tmp_path, rot):
    """Guard: native text edits stay in place on rotated pages with a crop offset."""
    doc, page = _page(None, (30, 40, 500, 700), rot)
    tw = pymupdf.TextWriter(page.rect)
    font = pymupdf.Font("helv")
    tw.append(pymupdf.Point(120, 300) * page.rotation_matrix, "2026", font=font, fontsize=14)
    tw.write_text(page)
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    doc.save(src)
    before = pymupdf.open(src)[0]
    word = next(w for w in before.get_text("words") if w[4] == "2026")
    rect_displayed = pymupdf.Rect(word[:4])
    edit_text(str(src), str(dst), 1, tuple(rect_displayed), "2028")
    after = pymupdf.open(dst)[0]
    new = [w for w in after.get_text("words") if w[4] == "2028"]
    assert new, after.get_text("words")
    assert not [w for w in after.get_text("words") if w[4] == "2026"]
    got = pymupdf.Rect(new[0][:4])
    assert abs(got.x0 - rect_displayed.x0) < 1.5 and abs(got.y0 - rect_displayed.y0) < 1.5, (got, rect_displayed)
