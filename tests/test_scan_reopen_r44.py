"""A finalized JPX Form represents a single native colour plane, with optional opacity."""
import io

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import clone_edit, overlay, reflow, session


def _scan(path, mask_kind):
    width, height = 432, 86
    face = ImageFont.truetype(io.BytesIO(pymupdf.Font("helv").buffer), 26)
    mask = Image.new("L", (width, height))
    boxes = {}
    for x, word in ((28, "HILL"), (141, "FIELD"), (260, "HILLS")):
        body = Image.new("L", mask.size)
        ImageDraw.Draw(body).text((x, 52), word, font=face, anchor="ls", fill=255)
        mask.paste(255, mask=body)
        boxes[word] = pymupdf.Rect(body.getbbox())
    alpha = np.asarray(mask)
    with pymupdf.open() as doc:
        page = doc.new_page(width=width, height=height)
        def jpx(pixels):
            buf = io.BytesIO()
            Image.fromarray(pixels).save(buf, "JPEG2000")
            page.insert_image(page.rect, stream=buf.getvalue())
        if mask_kind:
            jpx(np.full(alpha.shape, 241, np.uint8))
            jpx(np.full(alpha.shape, 25, np.uint8))
            fg = page.get_images()[-1][0]
            if mask_kind == "Mask":
                data = np.packbits(alpha < 128, axis=1)
                options = "/ImageMask true /BitsPerComponent 1"
            else:
                data = alpha
                options = "/ColorSpace /DeviceGray /BitsPerComponent 8"
            mask_ref = overlay.new_stream_object(doc, f"<< /Type /XObject /Subtype /Image /Width {width} "
                                                 f"/Height {height} {options} >>", data.tobytes(), compress=True)
            doc.xref_set_key(fg, mask_kind, f"{mask_ref} 0 R")
        else:
            jpx(241 - np.rint(alpha.astype(float) * (241-25) / 255).astype(np.uint8))
        for word, rect in boxes.items():
            overlay.insert_hidden_text(page, rect, word)
        doc.save(path)
    return boxes


def _page_ink(page):
    pm = page.get_pixmap(colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width) < 128


@pytest.mark.parametrize("mask_kind", [None, "Mask", "SMask"])
def test_save_reopen_edit_jpx(tmp_path, mask_kind):
    src, first, second = (tmp_path / name for name in ("scan.pdf", "first.pdf", "second.pdf"))
    boxes = _scan(src, mask_kind)
    with pymupdf.open(src) as doc:
        before = clone_edit.upright_window(doc, 1, boxes["HILL"], area=doc[0].rect)
        original = _page_ink(doc[0])

    for old, new, source, output in (("HILL", "ILL", src, first), ("ILL", "IL", first, second)):
        with pymupdf.open(source) as doc:
            rect, = [pymupdf.Rect(w[:4]) for w in doc[0].get_text("words") if w[4] == old]
        op = session.TextEdit(1, list(rect), new, "edit_printed", layer_rect=list(rect))
        if source == src:
            session.apply(source, output, [op])
        else:
            clone_edit.edit_printed(str(source), str(output), 1, rect, new, ocr=False)
        with pymupdf.open(output) as doc:
            page = doc[0]
            assert new in [w[4] for w in page.get_text("words")]
            win = clone_edit.reopen_window(doc, before)
            painted = _page_ink(page)
            # Read the same logical occurrence before and after the one-to-two paint split.
            assert win.shape == before.shape and win.kind == before.kind
            assert win.lossy and win.revision.startswith("jpx-")
            native = win.layers[win.ink_layer]
            if mask_kind:
                # An SMask may have nonzero but sub-half-contrast AA at its edges.
                if mask_kind == "Mask":
                    np.testing.assert_array_equal(native, painted)
                else:
                    assert np.all(native[painted])
                    np.testing.assert_array_equal(native[:, 115:], before.layers["mask"][:, 115:])
            else:
                np.testing.assert_array_equal(native[..., 0] < 128, painted)
            np.testing.assert_array_equal(painted[:, 115:], original[:, 115:])
            assert painted[:, :115].sum() < original[:, :115].sum()
            occupied = np.r_[False, painted[:, :115].any(axis=0)]
            assert np.count_nonzero(occupied[1:] & ~occupied[:-1]) == len(new)
            original = painted



@pytest.mark.parametrize("writer", [clone_edit.edit_printed, reflow.reflow_scan_line])
def test_standalone_writer_reopens_masked_jpx(tmp_path, writer):
    src, first, second = (tmp_path / name for name in ("scan.pdf", "first.pdf", "second.pdf"))
    boxes = _scan(src, "Mask")
    rect = list(boxes["HILL"])
    session.apply(src, first, [session.TextEdit(1, rect, "ILL", "edit_printed", layer_rect=rect)])
    opts = {"ocr": False} if writer == clone_edit.edit_printed else {"use_ocr": False}
    writer(str(first), str(second), 1, boxes["FIELD"], "FELD", **opts)
    with pymupdf.open(first) as a, pymupdf.open(second) as b:
        old, new = _page_ink(a[0]), _page_ink(b[0])
        np.testing.assert_array_equal(new[:, :120], old[:, :120])
        if writer == clone_edit.edit_printed:
            np.testing.assert_array_equal(new[:, 225:], old[:, 225:])
        else:
            # Reflow moves the following word while retaining its printed shape.
            old_suffix, new_suffix = old[:, 225:], new[:, 225:]
            np.testing.assert_array_equal(old_suffix[:, old_suffix.any(axis=0)],
                                          new_suffix[:, new_suffix.any(axis=0)])
        assert new[:, 120:225].sum() < old[:, 120:225].sum()
        assert {"ILL", "FELD", "HILLS"} == {w[4] for w in b[0].get_text("words")}


def test_reopen_shared_nested_jpx_uses_selected_native_grid(tmp_path):
    src, first, repeated, output = (tmp_path / name for name in ("src.pdf", "first.pdf", "twice.pdf", "output.pdf"))
    box = list(_scan(src, "Mask")["HILL"])
    session.apply(src, first, [session.TextEdit(1, box, "ILL", "edit_printed", layer_rect=box)])
    with pymupdf.open(first) as stock, pymupdf.open() as doc:
        cell = stock[0].rect
        page = doc.new_page(width=cell.width, height=2*cell.height)
        page.show_pdf_page(cell, stock)
        page.show_pdf_page(cell + (0, cell.height, 0, cell.height), stock)
        doc.save(repeated)
    with pymupdf.open(repeated) as doc:
        page = doc[0]
        _, selected = [pymupdf.Rect(w[:4]) for w in page.get_text("words") if w[4] == "FIELD"]
        before = clone_edit.upright_window(doc, page, selected, area=page.rect)
        stock_ink = _page_ink(page)
    clone_edit.edit_printed(repeated, output, 1, selected, "FELD", ocr=False)
    with pymupdf.open(output) as doc:
        saved = _page_ink(doc[0])
        height = int(cell.height)
        np.testing.assert_array_equal(saved[:height], stock_ink[:height])
        assert saved[height:, 120:225].sum() < stock_ink[height:, 120:225].sum()
        after = clone_edit.reopen_window(doc, before)
        assert after.kind == before.kind == "mrc"
        np.testing.assert_array_equal(after.layers["mask"], saved[height:])


@pytest.mark.parametrize("writer", [clone_edit.edit_printed, reflow.reflow_scan_line])
def test_standalone_writer_checks_page_before_restage(tmp_path, writer):
    src, dst = tmp_path / "scan.pdf", tmp_path / "edited.pdf"
    boxes = _scan(src, None)
    for page in (0, 2):
        with pytest.raises(ValueError, match="page number"):
            writer(str(src), str(dst), page, boxes["HILL"], "ILL")
        assert not dst.exists()
