"""Write-path robustness tests for shared images, colour spaces, JPX, MRC,
rotated/flipped/general-affine placements, and CMYK JPEGs.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import geometry, overlay
from pdf_patch.fields import Field
from pdf_patch.fill import fill
from pdf_patch.geometry import placements

ROOT = Path(__file__).resolve().parent.parent
SYNTH_DIR = ROOT / "corpus" / "synthetic"


def _render_mupdf(path: str, pno: int = 0, z: float = 1.5, *, gray: bool = True) -> np.ndarray:
    doc = pymupdf.open(path)
    cs = pymupdf.csGRAY if gray else pymupdf.csRGB
    pix = doc[pno].get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=cs, alpha=False)
    arr = np.frombuffer(pix.samples, np.uint8)
    shape = (pix.height, pix.width) if gray else (pix.height, pix.width, 3)
    out = arr.reshape(shape).astype(int).copy()
    doc.close()
    return out


def _render_pdfium(path: str, pno: int = 0, z: float = 1.5, *, gray: bool = True) -> np.ndarray:
    pdf = pdfium.PdfDocument(path)
    arr = pdf[pno].render(scale=z, grayscale=gray).to_numpy()
    if gray:
        arr = arr.reshape(arr.shape[0], arr.shape[1])
    return arr.astype(int).copy()


def _jpeg_bytes(arr: np.ndarray, *, mode: str = "L", quality: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _make_blank_scan_image(w: int = 400, h: int = 300, *, rgb: bool = False) -> np.ndarray:
    rng = np.random.default_rng(7)
    if rgb:
        base = np.full((h, w, 3), (246, 242, 232), np.float32) + rng.normal(0, 1.5, (h, w, 3))
    else:
        base = np.full((h, w), 245.0, np.float32) + rng.normal(0, 1.5, (h, w))
    return np.clip(base, 0, 255).astype(np.uint8)


def _field(fid: str, page: int, rect: tuple[float, float, float, float], *, kind: str = "cell", size_pt: float = 14.0) -> Field:
    return Field(
        id=fid,
        page=page,
        kind=kind,
        rect=rect,
        label=fid,
        style={"size_pt": size_pt, "font_class": "sans", "ink_gray": 25},
    )


def _new_jpeg_xobject(doc: pymupdf.Document, arr: np.ndarray, *, quality: int = 80) -> int:
    h, w = arr.shape[:2]
    is_rgb = arr.ndim == 3 and arr.shape[2] == 3
    mode = "RGB" if is_rgb else "L"
    cs = "/DeviceRGB" if is_rgb else "/DeviceGray"
    jb = _jpeg_bytes(arr if is_rgb else arr.reshape(h, w), mode=mode, quality=quality)
    return overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace {cs} /BitsPerComponent 8 >>",
        jb,
        filter="/DCTDecode",
    )


# ---------------------------------------------------------------- 1. Shared images
def _build_shared_pdf(path: str, layout_kind: str) -> tuple[int, tuple[float, float, float, float]]:
    """Build a 2-page PDF sharing one scanned image across both pages under `layout_kind`."""
    w_pt, h_pt = 200.0, 150.0
    arr = _make_blank_scan_image(400, 300)
    doc = pymupdf.open()
    doc.new_page(width=w_pt, height=h_pt)
    doc.new_page(width=w_pt, height=h_pt)
    img_x = _new_jpeg_xobject(doc, arr)

    if layout_kind == "direct":
        for i in (0, 1):
            px = doc.page_xref(i)
            doc.xref_set_key(px, "Resources", f"<< /XObject << /Im0 {img_x} 0 R >> >>")
            c = overlay.new_stream_object(doc, "<<>>", f"q {w_pt} 0 0 {h_pt} 0 0 cm /Im0 Do Q".encode())
            doc.xref_set_key(px, "Contents", f"{c} 0 R")
    elif layout_kind == "indirect_shared":
        xobj_dict = doc.get_new_xref()
        doc.update_object(xobj_dict, f"<< /Im0 {img_x} 0 R >>")
        res_dict = doc.get_new_xref()
        doc.update_object(res_dict, f"<< /XObject {xobj_dict} 0 R >>")
        for i in (0, 1):
            px = doc.page_xref(i)
            doc.xref_set_key(px, "Resources", f"{res_dict} 0 R")
            c = overlay.new_stream_object(doc, "<<>>", f"q {w_pt} 0 0 {h_pt} 0 0 cm /Im0 Do Q".encode())
            doc.xref_set_key(px, "Contents", f"{c} 0 R")
    elif layout_kind == "inherited":
        parent_xref = int(doc.xref_get_key(doc.page_xref(0), "Parent")[1].split()[0])
        doc.xref_set_key(parent_xref, "Resources", f"<< /XObject << /Im0 {img_x} 0 R >> >>")
        for i in (0, 1):
            px = doc.page_xref(i)
            doc.xref_set_key(px, "Resources", "null")
            c = overlay.new_stream_object(doc, "<<>>", f"q {w_pt} 0 0 {h_pt} 0 0 cm /Im0 Do Q".encode())
            doc.xref_set_key(px, "Contents", f"{c} 0 R")
    elif layout_kind == "form_xobject":
        inner = overlay.new_stream_object(
            doc,
            f"<< /Type /XObject /Subtype /Form /BBox [0 0 {w_pt} {h_pt}] /Resources << /XObject << /Im0 {img_x} 0 R >> >> >>",
            f"q {w_pt} 0 0 {h_pt} 0 0 cm /Im0 Do Q".encode(),
            compress=True,
        )
        outer = overlay.new_stream_object(
            doc,
            f"<< /Type /XObject /Subtype /Form /BBox [0 0 {w_pt} {h_pt}] /Resources << /XObject << /FmIn {inner} 0 R >> >> >>",
            b"q /FmIn Do Q",
            compress=True,
        )
        for i in (0, 1):
            px = doc.page_xref(i)
            doc.xref_set_key(px, "Resources", f"<< /XObject << /FmOut {outer} 0 R >> >>")
            c = overlay.new_stream_object(doc, "<<>>", b"q /FmOut Do Q")
            doc.xref_set_key(px, "Contents", f"{c} 0 R")
    else:
        raise ValueError(layout_kind)

    doc.save(path)
    doc.close()
    return img_x, (30.0, 55.0, 170.0, 95.0)


@pytest.mark.parametrize("layout_kind", ["direct", "indirect_shared", "inherited", "form_xobject"])
def test_shared_image_repointing_preserves_other_page(tmp_path, layout_kind):
    src = str(tmp_path / f"shared_{layout_kind}.pdf")
    dst = str(tmp_path / f"shared_{layout_kind}_out.pdf")
    _, rect = _build_shared_pdf(src, layout_kind)

    f1 = _field("p1-f01", 1, rect)
    rep = fill(src, dst, {"p1-f01": "PAGE1"}, fields=[f1])
    assert rep[0]["mode"] == "raster"
    assert open(dst, "rb").read().startswith(open(src, "rb").read())

    # Page 1 changed inside rect and is searchable; Page 2 is byte-identical in rendering.
    p1_diff = np.abs(_render_mupdf(src, 0) - _render_mupdf(dst, 0))
    p2_diff = np.abs(_render_mupdf(src, 1) - _render_mupdf(dst, 1))
    assert p1_diff.max() > 80
    assert p2_diff.max() == 0
    assert np.abs(_render_pdfium(src, 1) - _render_pdfium(dst, 1)).max() == 0

    d_out = pymupdf.open(dst)
    assert d_out[0].search_for("PAGE1")
    assert not d_out[1].search_for("PAGE1")
    assert placements(d_out[0])[0].xref != placements(d_out[1])[0].xref
    d_out.close()


def test_shared_image_both_pages_edited_independently(tmp_path):
    src = str(tmp_path / "shared_both.pdf")
    dst = str(tmp_path / "shared_both_out.pdf")
    _, rect = _build_shared_pdf(src, "indirect_shared")

    f1 = _field("p1-f01", 1, rect)
    f2 = _field("p2-f01", 2, rect)
    rep = fill(src, dst, {"p1-f01": "FIRST", "p2-f01": "SECOND"}, fields=[f1, f2])
    assert {r["mode"] for r in rep} == {"raster"}

    d_out = pymupdf.open(dst)
    assert d_out[0].search_for("FIRST") and not d_out[0].search_for("SECOND")
    assert d_out[1].search_for("SECOND") and not d_out[1].search_for("FIRST")
    assert placements(d_out[0])[0].xref != placements(d_out[1])[0].xref
    d_out.close()
    assert np.abs(_render_mupdf(dst, 0) - _render_mupdf(dst, 1)).max() > 80


def test_shared_mrc_smask_repointing(tmp_path):
    """Editing an MRC page whose foreground+SMask is shared with page 2 must leave page 2 untouched."""
    w_pt, h_pt = 200.0, 150.0
    mw, mh = 300, 225
    doc = pymupdf.open()
    doc.new_page(width=w_pt, height=h_pt)
    doc.new_page(width=w_pt, height=h_pt)
    bg = np.full((75, 100, 3), (245, 240, 228), np.uint8)
    fg = np.full((mh, mw, 3), (35, 30, 25), np.uint8)
    bg_x = _new_jpeg_xobject(doc, bg, quality=85)
    mask_x = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} /ColorSpace /DeviceGray /BitsPerComponent 1 /Decode [1 0] >>",
        np.packbits(np.ones((mh, mw), np.uint8), axis=1).tobytes(),
        compress=True,
    )
    fg_x = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask {mask_x} 0 R >>",
        _jpeg_bytes(fg, mode="RGB", quality=80),
        filter="/DCTDecode",
    )
    for i in (0, 1):
        px = doc.page_xref(i)
        doc.xref_set_key(px, "Resources", f"<< /XObject << /Bg {bg_x} 0 R /Fg {fg_x} 0 R >> >>")
        c = overlay.new_stream_object(
            doc, "<<>>", f"q {w_pt} 0 0 {h_pt} 0 0 cm /Bg Do Q q {w_pt} 0 0 {h_pt} 0 0 cm /Fg Do Q".encode()
        )
        doc.xref_set_key(px, "Contents", f"{c} 0 R")
    src = str(tmp_path / "shared_mrc.pdf")
    dst = str(tmp_path / "shared_mrc_out.pdf")
    doc.save(src)
    doc.close()

    f1 = _field("p1-f01", 1, (30.0, 55.0, 170.0, 95.0))
    rep = fill(src, dst, {"p1-f01": "ONLY_P1"}, fields=[f1])
    assert rep[0]["mode"] == "raster"
    assert np.abs(_render_mupdf(src, 0) - _render_mupdf(dst, 0)).max() > 100
    assert np.abs(_render_mupdf(src, 1) - _render_mupdf(dst, 1)).max() == 0
    assert np.abs(_render_pdfium(src, 1) - _render_pdfium(dst, 1)).max() == 0


# ---------------------------------------------------------------- 2. Colour spaces
def test_indexed_colorspace_identity_and_edit(tmp_path):
    # Palette of 4 colours (bpc=4): paper, light gray, dark gray, near-black.
    palette_hex = "F8F4E8C0BCB4606060181818"
    h, w = 160, 240
    idx = np.zeros((h, w), np.uint8)
    idx[20:40, 20:100] = 3  # dark bar
    idx[60:80, 20:100] = 1  # light bar
    packed = overlay._pack_subbyte(idx, 4)

    src = str(tmp_path / "indexed4.pdf")
    doc = pymupdf.open()
    page = doc.new_page(width=240, height=160)
    x = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent 4 "
        f"/ColorSpace [/Indexed /DeviceRGB 3 <{palette_hex}>] >>",
        packed,
        compress=True,
    )
    overlay.place_image(doc, page, x, pymupdf.Matrix(240, 0, 0, 160, 0, 0))
    doc.save(src)
    doc.close()

    # Identity re-encode preserves /Indexed and gives zero render diff.
    dst_id = str(tmp_path / "indexed4_id.pdf")
    d = overlay.open_copy(src, dst_id)
    ix = placements(d[0])[0].xref
    enc = overlay.reencode_in_place(d, ix, overlay.decode_pixels(d, ix))
    overlay.save_incremental(d)
    d.close()
    assert enc == "indexed-flate"
    d_chk = pymupdf.open(dst_id)
    assert "Indexed" in d_chk.xref_get_key(ix, "ColorSpace")[1]
    assert d_chk.xref_get_key(ix, "BitsPerComponent")[1] == "4"
    d_chk.close()
    assert np.abs(_render_mupdf(src, gray=False) - _render_mupdf(dst_id, gray=False)).max() == 0
    assert np.abs(_render_pdfium(src, gray=False) - _render_pdfium(dst_id, gray=False)).max() == 0

    # Filling text onto the Indexed scan re-quantizes to the palette and preserves /Indexed.
    dst_edit = str(tmp_path / "indexed4_edit.pdf")
    f = _field("p1-f01", 1, (30.0, 100.0, 210.0, 135.0))
    rep = fill(src, dst_edit, {"p1-f01": "TEST99"}, fields=[f])
    assert rep[0]["mode"] == "raster"
    d_ed = pymupdf.open(dst_edit)
    ex = placements(d_ed[0])[0].xref
    assert "Indexed" in d_ed.xref_get_key(ex, "ColorSpace")[1]
    assert d_ed[0].search_for("TEST99")
    d_ed.close()
    diff = np.abs(_render_mupdf(src) - _render_mupdf(dst_edit))
    assert diff.max() > 100


def test_calrgb_and_iccbased_colorspaces_preserved(tmp_path):
    from PIL import ImageCms

    h, w = 80, 120
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:, :60] = (180, 120, 90)
    rgb[:, 60:] = (235, 225, 200)

    # (a) CalRGB with strong non-sRGB gamma so falling back to DeviceRGB would cause large render diff.
    src_cal = str(tmp_path / "calrgb.pdf")
    doc = pymupdf.open()
    page = doc.new_page(width=120, height=80)
    x_cal = overlay.new_stream_object(
        doc,
        "<< /Type /XObject /Subtype /Image /Width 120 /Height 80 /BitsPerComponent 8 "
        "/ColorSpace [/CalRGB << /WhitePoint [0.9505 1 1.089] /Gamma [2.8 1.4 0.8] >>] >>",
        rgb.tobytes(),
        compress=True,
    )
    overlay.place_image(doc, page, x_cal, pymupdf.Matrix(120, 0, 0, 80, 0, 0))
    doc.save(src_cal)
    doc.close()

    dst_cal = str(tmp_path / "calrgb_id.pdf")
    d = overlay.open_copy(src_cal, dst_cal)
    cx = placements(d[0])[0].xref
    overlay.reencode_in_place(d, cx, overlay.decode_pixels(d, cx))
    overlay.save_incremental(d)
    d.close()
    d_chk = pymupdf.open(dst_cal)
    assert "CalRGB" in d_chk.xref_get_key(cx, "ColorSpace")[1]
    d_chk.close()
    assert np.abs(_render_mupdf(src_cal, gray=False) - _render_mupdf(dst_cal, gray=False)).max() == 0
    assert np.abs(_render_pdfium(src_cal, gray=False) - _render_pdfium(dst_cal, gray=False)).max() == 0

    # (b) ICCBased: indirect profile stream stays referenced as-is without duplication.
    icc_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    src_icc = str(tmp_path / "icc.pdf")
    doc = pymupdf.open()
    page = doc.new_page(width=120, height=80)
    icc_xref = overlay.new_stream_object(doc, "<< /N 3 /Alternate /DeviceRGB >>", icc_bytes, compress=True)
    cs_xref = doc.get_new_xref()
    doc.update_object(cs_xref, f"[/ICCBased {icc_xref} 0 R]")
    jb = _jpeg_bytes(rgb, mode="RGB", quality=85)
    x_icc = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width 120 /Height 80 /BitsPerComponent 8 /ColorSpace {cs_xref} 0 R >>",
        jb,
        filter="/DCTDecode",
    )
    overlay.place_image(doc, page, x_icc, pymupdf.Matrix(120, 0, 0, 80, 0, 0))
    doc.save(src_icc)
    doc.close()

    dst_icc = str(tmp_path / "icc_id.pdf")
    d = overlay.open_copy(src_icc, dst_icc)
    ix = placements(d[0])[0].xref
    orig_cs_val = d.xref_get_key(ix, "ColorSpace")[1]
    enc = overlay.reencode_in_place(d, ix, overlay.decode_pixels(d, ix))
    overlay.save_incremental(d)
    d.close()
    assert enc == "jpeg-same-qtables"
    d_chk = pymupdf.open(dst_icc)
    assert d_chk.xref_get_key(ix, "ColorSpace")[1] == orig_cs_val
    d_chk.close()
    assert np.abs(_render_mupdf(src_icc, gray=False) - _render_mupdf(dst_icc, gray=False)).max() <= 2

    # (c) Indexed over ICCBased
    src_iicc = str(tmp_path / "indexed_icc.pdf")
    doc = pymupdf.open()
    page = doc.new_page(width=120, height=80)
    icc_x2 = overlay.new_stream_object(doc, "<< /N 3 /Alternate /DeviceRGB >>", icc_bytes, compress=True)
    base_cs = doc.get_new_xref()
    doc.update_object(base_cs, f"[/ICCBased {icc_x2} 0 R]")
    pal_bytes = bytes([255, 255, 255, 180, 160, 140, 20, 20, 20])
    pal_x = overlay.new_stream_object(doc, "<<>>", pal_bytes, compress=False)
    ics_x = doc.get_new_xref()
    doc.update_object(ics_x, f"[/Indexed {base_cs} 0 R 2 {pal_x} 0 R]")
    idx_arr = np.zeros((80, 120), np.uint8)
    idx_arr[10:30, 10:60] = 1
    idx_arr[40:60, 10:60] = 2
    xi = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width 120 /Height 80 /BitsPerComponent 8 /ColorSpace {ics_x} 0 R >>",
        idx_arr.tobytes(),
        compress=True,
    )
    overlay.place_image(doc, page, xi, pymupdf.Matrix(120, 0, 0, 80, 0, 0))
    doc.save(src_iicc)
    doc.close()

    dst_iicc = str(tmp_path / "indexed_icc_id.pdf")
    d = overlay.open_copy(src_iicc, dst_iicc)
    ix2 = placements(d[0])[0].xref
    orig_cs2 = d.xref_get_key(ix2, "ColorSpace")[1]
    assert overlay.reencode_in_place(d, ix2, overlay.decode_pixels(d, ix2)) == "indexed-flate"
    overlay.save_incremental(d)
    d.close()
    d_chk2 = pymupdf.open(dst_iicc)
    assert d_chk2.xref_get_key(ix2, "ColorSpace")[1] == orig_cs2
    d_chk2.close()
    assert np.abs(_render_mupdf(src_iicc, gray=False) - _render_mupdf(dst_iicc, gray=False)).max() == 0


# ---------------------------------------------------------------- 3. JPX (JPXDecode)
def test_jpx_reencode_compact_and_accurate(tmp_path):
    if not overlay._has_openjpeg():
        pytest.skip("OpenJPEG not available in Pillow")

    h, w = 600, 480
    rng = np.random.default_rng(11)
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([
        (235 - 0.03 * y + rng.normal(0, 1.5, (h, w))).clip(0, 255),
        (230 - 0.02 * x + rng.normal(0, 1.5, (h, w))).clip(0, 255),
        (215 + rng.normal(0, 1.5, (h, w))).clip(0, 255),
    ], axis=2).astype(np.uint8)
    # Add some crisp dark strokes
    img[80:92, 60:320] = (35, 30, 28)
    img[140:152, 60:260] = (40, 35, 32)

    buf = io.BytesIO()
    Image.fromarray(img, "RGB").save(buf, format="JPEG2000", irreversible=True, quality_mode="rates", quality_layers=[40.0])
    orig_jpx = buf.getvalue()

    src = str(tmp_path / "jpx_scan.pdf")
    doc = pymupdf.open()
    page = doc.new_page(width=240, height=300)
    jx = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 >>",
        orig_jpx,
        filter="/JPXDecode",
    )
    overlay.place_image(doc, page, jx, pymupdf.Matrix(240, 0, 0, 300, 0, 0))
    doc.save(src)
    doc.close()

    # Identity re-encode stays JPX, stream size <= 1.5x original, small render diff.
    dst_id = str(tmp_path / "jpx_id.pdf")
    d = overlay.open_copy(src, dst_id)
    img_xref = placements(d[0])[0].xref
    orig_stream_len = len(d.xref_stream_raw(img_xref))
    enc = overlay.reencode_in_place(d, img_xref, overlay.decode_pixels(d, img_xref))
    overlay.save_incremental(d)
    d.close()
    assert enc == "jpx"

    d_out = pymupdf.open(dst_id)
    assert d_out.xref_get_key(img_xref, "Filter")[1] == "/JPXDecode"
    new_stream_len = len(d_out.xref_stream_raw(img_xref))
    d_out.close()
    assert new_stream_len <= 1.5 * orig_stream_len
    assert np.abs(_render_mupdf(src) - _render_mupdf(dst_id)).mean() < 2.0
    assert np.abs(_render_pdfium(src) - _render_pdfium(dst_id)).mean() < 2.0

    # Fill text onto JPX scan
    dst_fill = str(tmp_path / "jpx_fill.pdf")
    f = _field("p1-f01", 1, (30.0, 150.0, 200.0, 185.0))
    rep = fill(src, dst_fill, {"p1-f01": "2025-11-28"}, fields=[f])
    assert rep[0]["mode"] == "raster"
    d_f = pymupdf.open(dst_fill)
    assert d_f.xref_get_key(placements(d_f[0])[0].xref, "Filter")[1] == "/JPXDecode"
    assert d_f[0].search_for("2025-11-28")
    d_f.close()
    assert np.abs(_render_mupdf(src) - _render_mupdf(dst_fill)).max() > 80


# ---------------------------------------------------------------- 4. MRC pages
def _build_mrc_pdf(path: str, kind: str) -> tuple[int, int, tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Build a synthetic MRC PDF (`stencil` or `smask` or `mask`) with:
    - low-res background (100x75) carrying warm paper AND dark ink bleed under `old_rect`
    - high-res 3x mask (300x225) carrying crisp ink in `old_rect` and blank paper in `new_rect`.
    """
    w_pt, h_pt = 200.0, 150.0
    bw, bh = 100, 75
    mw, mh = 300, 225
    old_rect = (24.0, 26.0, 140.0, 62.0)
    new_rect = (24.0, 88.0, 160.0, 124.0)

    # Low-res background: warm paper (246, 240, 226) + dark ink bleed under old_rect!
    bg = np.full((bh, bw, 3), (246, 240, 226), np.uint8)
    # Paint dark ink-coloured bleed under the old text strokes in bg
    ox0, oy0 = int(old_rect[0] / w_pt * bw) + 4, int(old_rect[1] / h_pt * bh) + 5
    ox1, oy1 = int(old_rect[2] / w_pt * bw) - 10, int(old_rect[3] / h_pt * bh) - 5
    bg[oy0:oy1, ox0:ox1] = (55, 50, 48)

    # High-res mask (ink=0, paper=255) with crisp text drawn in old_rect
    mask_im = Image.new("L", (mw, mh), 255)
    draw = ImageDraw.Draw(mask_im)
    draw.text((int(old_rect[0] / w_pt * mw) + 12, int(old_rect[1] / h_pt * mh) + 12), "OLD99", fill=0)
    mask_arr = np.asarray(mask_im, np.uint8)

    doc = pymupdf.open()
    page = doc.new_page(width=w_pt, height=h_pt)
    bg_x = _new_jpeg_xobject(doc, bg, quality=85)
    full = pymupdf.Matrix(w_pt, 0, 0, h_pt, 0, 0)
    overlay.place_image(doc, page, bg_x, full)

    if kind == "stencil":
        bits = (mask_arr >= 128).astype(np.uint8)
        mask_x = overlay.new_stream_object(
            doc,
            f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} /ImageMask true /BitsPerComponent 1 >>",
            np.packbits(bits, axis=1).tobytes(),
            compress=True,
        )
        overlay.place_image(doc, page, mask_x, full)
    elif kind in ("smask", "mask"):
        # Dark foreground colour layer (like Internet Archive MRC)
        fg = np.full((mh, mw, 3), (38, 32, 26), np.uint8)
        fg_jb = _jpeg_bytes(fg, mode="RGB", quality=80)
        if kind == "smask":
            # 1-bit SMask with /Decode [1 0] (0=opaque/ink via Decode[1 0] -> 1=opaque, like ia-book-01)
            bits = (mask_arr >= 128).astype(np.uint8)  # 0=ink -> Decode[1 0] -> 255 (opaque); 1=paper -> 0 (transparent)
            mask_x = overlay.new_stream_object(
                doc,
                f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} "
                f"/ColorSpace /DeviceGray /BitsPerComponent 1 /Decode [1 0] >>",
                np.packbits(bits, axis=1).tobytes(),
                compress=True,
            )
            fg_x = overlay.new_stream_object(
                doc,
                f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask {mask_x} 0 R >>",
                fg_jb,
                filter="/DCTDecode",
            )
        else:
            bits = (mask_arr >= 128).astype(np.uint8)
            mask_x = overlay.new_stream_object(
                doc,
                f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} /ImageMask true /BitsPerComponent 1 >>",
                np.packbits(bits, axis=1).tobytes(),
                compress=True,
            )
            fg_x = overlay.new_stream_object(
                doc,
                f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Mask {mask_x} 0 R >>",
                fg_jb,
                filter="/DCTDecode",
            )
        overlay.place_image(doc, page, fg_x, full)
    else:
        raise ValueError(kind)

    doc.save(path)
    doc.close()
    return bg_x, mask_x, old_rect, new_rect


@pytest.mark.parametrize("kind", ["stencil", "smask", "mask"])
def test_mrc_write_leaves_background_and_erase_restores_background(tmp_path, kind):
    src = str(tmp_path / f"mrc_{kind}.pdf")
    bg_x, mask_x, old_rect, new_rect = _build_mrc_pdf(src, kind)

    d_orig = pymupdf.open(src)
    orig_bg_raw = d_orig.xref_stream_raw(bg_x)
    d_orig.close()

    # 1. Pure write into blank field writes to mask at mask resolution and leaves background untouched.
    dst_w = str(tmp_path / f"mrc_{kind}_write.pdf")
    f_new = _field("p1-new", 1, new_rect)
    rep = fill(src, dst_w, {"p1-new": "HELLO"}, fields=[f_new])
    assert rep[0]["mode"] == "raster"

    d_w = pymupdf.open(dst_w)
    assert d_w.xref_stream_raw(bg_x) == orig_bg_raw  # background untouched!
    assert d_w[0].search_for("HELLO")
    d_w.close()

    r0 = _render_mupdf(src, z=2.0)
    rw = _render_mupdf(dst_w, z=2.0)
    x0, y0, x1, y1 = [int(v * 2.0) for v in new_rect]
    assert (r0[y0:y1, x0:x1] - rw[y0:y1, x0:x1]).max() > 120  # crisp dark text rendered

    # 2. Erase old text clears mask AND restores ink-stained background to paper!
    dst_e = str(tmp_path / f"mrc_{kind}_erase.pdf")
    f_old = _field("p1-old", 1, old_rect)
    rep_e = fill(src, dst_e, {"p1-old": ""}, fields=[f_old], erase={"p1-old"})
    assert rep_e[0]["mode"] == "erase"

    re = _render_mupdf(dst_e, z=2.0)
    ox0, oy0, ox1, oy1 = [int(v * 2.0) for v in old_rect]
    # Before erase: very dark pixels (< 80) in old_rect; after erase: clean paper (> 200)!
    assert r0[oy0:oy1, ox0:ox1].min() < 80
    assert re[oy0:oy1, ox0:ox1].min() > 195


def test_mrc_syn14_write_and_erase(tmp_path):
    src = str(SYNTH_DIR / "syn14-mrc.pdf")
    if not os.path.exists(src):
        pytest.skip("syn14-mrc.pdf not present")
    d0 = pymupdf.open(src)
    bg_x = placements(d0[0])[0].xref
    orig_bg_raw = d0.xref_stream_raw(bg_x)
    words = [w for w in d0[0].get_text("words") if len(w[4]) >= 4]
    w_rect = tuple(pymupdf.Rect(words[3][:4]) + (-1, -1, 1, 1))
    d0.close()

    # Write into blank bottom margin: background stays untouched
    dst_w = str(tmp_path / "syn14_w.pdf")
    f_blank = _field("p1-b", 1, (80.0, 740.0, 260.0, 770.0))
    rep = fill(src, dst_w, {"p1-b": "2025. 11. 29."}, fields=[f_blank])
    assert rep[0]["mode"] == "raster"
    dw = pymupdf.open(dst_w)
    assert dw.xref_stream_raw(bg_x) == orig_bg_raw
    assert dw[0].search_for("2025. 11. 29.")
    dw.close()

    # Erase existing word: clears mask ink + OCR word
    dst_e = str(tmp_path / "syn14_e.pdf")
    f_old = _field("p1-o", 1, w_rect)
    rep_e = fill(src, dst_e, {"p1-o": ""}, fields=[f_old], erase={"p1-o"})
    assert rep_e[0]["mode"] == "erase"
    r_before = _render_mupdf(src, z=1.5)
    r_after = _render_mupdf(dst_e, z=1.5)
    x0, y0, x1, y1 = [int(v * 1.5) for v in w_rect]
    assert r_before[y0:y1, x0:x1].min() < 80
    assert r_after[y0:y1, x0:x1].min() > 200


# ---------------------------------------------------------------- 5. Rotated / flipped / general affine
def test_write_raster_syn07_rotate90_and_syn08_rotmatrix(tmp_path):
    # (a) syn07-rotate90-noocr.pdf (/Rotate 90)
    src7 = str(SYNTH_DIR / "syn07-rotate90-noocr.pdf")
    if not os.path.exists(src7):
        pytest.skip("synthetic scans not present")
    d7 = pymupdf.open(src7)
    p7 = d7[0]
    assert p7.rotation == 90
    # Blank bottom area in displayed coordinates -> convert to unrotated page space for Field.rect
    r7_disp = pymupdf.Rect(80.0, 730.0, 280.0, 760.0)
    r7_unrot = geometry.rect_from_displayed(p7, r7_disp)
    d7.close()

    dst7 = str(tmp_path / "syn07_fill.pdf")
    f7 = _field("p1-f01", 1, tuple(r7_unrot), size_pt=14.0)
    rep7 = fill(src7, dst7, {"p1-f01": "2025-11-29"}, fields=[f7])
    assert rep7[0]["mode"] == "raster"
    assert open(dst7, "rb").read().startswith(open(src7, "rb").read())

    # Rendered (displayed upright!) diff must lie inside r7_disp and be wider than tall!
    diff7 = np.abs(_render_mupdf(src7, z=1.5) - _render_mupdf(dst7, z=1.5))
    ys, xs = np.nonzero(diff7 > 40)
    assert len(xs) > 50
    bx0, by0, bx1, by1 = xs.min() / 1.5, ys.min() / 1.5, xs.max() / 1.5, ys.max() / 1.5
    assert bx0 >= r7_disp.x0 - 2 and bx1 <= r7_disp.x1 + 2
    assert by0 >= r7_disp.y0 - 2 and by1 <= r7_disp.y1 + 2
    assert (bx1 - bx0) > 2.5 * (by1 - by0)  # horizontal upright text, not sideways!
    d7_out = pymupdf.open(dst7)
    assert d7_out[0].search_for("2025-11-29")
    d7_out.close()

    # (b) syn08-rotmatrix-ocr.pdf (rotated image CTM, /Rotate 0)
    src8 = str(SYNTH_DIR / "syn08-rotmatrix-ocr.pdf")
    dst8 = str(tmp_path / "syn08_fill.pdf")
    r8 = pymupdf.Rect(80.0, 730.0, 280.0, 760.0)
    f8 = _field("p1-f01", 1, tuple(r8), size_pt=14.0)
    rep8 = fill(src8, dst8, {"p1-f01": "2025-11-29"}, fields=[f8])
    assert rep8[0]["mode"] == "raster"
    assert open(dst8, "rb").read().startswith(open(src8, "rb").read())

    diff8 = np.abs(_render_mupdf(src8, z=1.5) - _render_mupdf(dst8, z=1.5))
    ys, xs = np.nonzero(diff8 > 40)
    assert len(xs) > 50
    bx0, by0, bx1, by1 = xs.min() / 1.5, ys.min() / 1.5, xs.max() / 1.5, ys.max() / 1.5
    assert bx0 >= r8.x0 - 2 and bx1 <= r8.x1 + 2
    assert by0 >= r8.y0 - 2 and by1 <= r8.y1 + 2
    assert (bx1 - bx0) > 2.5 * (by1 - by0)
    d8_out = pymupdf.open(dst8)
    assert d8_out[0].search_for("2025-11-29")
    d8_out.close()


@pytest.mark.parametrize(
    "case",
    ["upright", "rot90", "rot180", "rot270", "flip_x", "flip_y", "flip_xy", "affine_15deg"],
)
def test_write_raster_all_orientations_and_affine(tmp_path, case):
    """Verify rendered glyph orientation matches an upright reference for every CTM orientation."""
    w_pt, h_pt = 240.0, 240.0
    # Use a 600x600 image so even a 15-degree rotated placement covers the center cleanly.
    img = _make_blank_scan_image(600, 600)
    cx, cy = w_pt / 2, h_pt / 2
    if case == "upright":
        m = pymupdf.Matrix(w_pt, 0, 0, h_pt, 0, 0)
    elif case == "rot90":
        m = pymupdf.Matrix(0, h_pt, -w_pt, 0, w_pt, 0)
    elif case == "rot180":
        m = pymupdf.Matrix(-w_pt, 0, 0, -h_pt, w_pt, h_pt)
    elif case == "rot270":
        m = pymupdf.Matrix(0, -h_pt, w_pt, 0, 0, h_pt)
    elif case == "flip_x":
        m = pymupdf.Matrix(-w_pt, 0, 0, h_pt, w_pt, 0)
    elif case == "flip_y":
        m = pymupdf.Matrix(w_pt, 0, 0, -h_pt, 0, h_pt)
    elif case == "flip_xy":
        m = pymupdf.Matrix(-w_pt, 0, 0, -h_pt, w_pt, h_pt)
    elif case == "affine_15deg":
        ang = np.deg2rad(15.0)
        c, s = float(np.cos(ang)), float(np.sin(ang))
        # Rotate 300x300 image centered over the 240x240 page by 15 degrees
        span = 340.0
        m = (
            pymupdf.Matrix(span, 0, 0, span, -span / 2, -span / 2)
            * pymupdf.Matrix(c, s, -s, c, cx, cy)
        )
    else:
        raise ValueError(case)

    src = str(tmp_path / f"orient_{case}.pdf")
    dst = str(tmp_path / f"orient_{case}_out.pdf")
    doc = pymupdf.open()
    page = doc.new_page(width=w_pt, height=h_pt)
    ix = _new_jpeg_xobject(doc, img, quality=85)
    overlay.place_image(doc, page, ix, m)
    doc.save(src)
    doc.close()

    # Asymmetric text "L  ." distinguishes all 8 dihedral symmetries (rotations + flips)!
    rect = (60.0, 95.0, 180.0, 135.0)
    f = _field("p1-f01", 1, rect, size_pt=22.0)
    rep = fill(src, dst, {"p1-f01": "L  ."}, fields=[f])
    assert rep[0]["mode"] == "raster"

    r0 = _render_mupdf(src, z=2.0)
    r1 = _render_mupdf(dst, z=2.0)
    diff = np.clip(r0 - r1, 0, 255)
    x0, y0, x1, y1 = [int(v * 2.0) for v in rect]
    crop = diff[y0:y1, x0:x1]
    assert crop.max() > 100
    # Outside rect must have negligible diff (no spillover)
    outside = diff.copy()
    outside[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = 0
    assert outside.max() <= 10

    # "L  ." puts heavy ink in the LEFT half (and bottom-left) and almost none in top-right!
    ch, cw = crop.shape
    left_mass = crop[:, : cw // 2].sum()
    right_mass = crop[:, cw // 2 :].sum()
    top_left_mass = crop[: ch // 2, : cw // 2].sum()
    bot_left_mass = crop[ch // 2 :, : cw // 2].sum()
    assert left_mass > 3.0 * max(right_mass, 1)  # not horizontally flipped or 180-rotated
    assert bot_left_mass > top_left_mass  # L's horizontal foot is at the BOTTOM, not vertically flipped!

    # Also verify erase=True removes the text we just wrote (including under rotated/affine CTMs).
    dst_er = str(tmp_path / f"orient_{case}_erased.pdf")
    rep_er = fill(dst, dst_er, {"p1-f01": ""}, fields=[f], erase={"p1-f01"})
    assert rep_er[0]["mode"] == "erase"
    r_er = _render_mupdf(dst_er, z=2.0)
    assert np.abs(r0[y0:y1, x0:x1] - r_er[y0:y1, x0:x1]).mean() < 5.0
    d_er = pymupdf.open(dst_er)
    assert not d_er[0].search_for("L")
    d_er.close()


# ---------------------------------------------------------------- 6. CMYK JPEG
def _strip_app14(jb: bytes) -> bytes:
    out = bytearray(jb[:2])
    i = 2
    while i < len(jb):
        if jb[i] != 0xFF:
            out.extend(jb[i:])
            break
        m = jb[i + 1]
        if m == 0xDA:
            out.extend(jb[i:])
            break
        ln = (jb[i + 2] << 8) | jb[i + 3]
        if m != 0xEE:
            out.extend(jb[i : i + 2 + ln])
        i += 2 + ln
    return bytes(out)


@pytest.mark.parametrize("adobe_inverted", [True, False])
def test_cmyk_jpeg_reencode_and_fill(tmp_path, adobe_inverted):
    h, w = 160, 240
    cmyk = np.zeros((h, w, 4), np.uint8)  # white paper (0, 0, 0, 0)
    cmyk[10:45, 10:80] = (230, 0, 0, 0)    # Cyan patch
    cmyk[10:45, 90:160] = (0, 220, 0, 0)   # Magenta patch
    cmyk[10:45, 170:230] = (0, 0, 0, 240)  # Black patch

    buf = io.BytesIO()
    if adobe_inverted:
        Image.fromarray(cmyk, "CMYK").save(buf, "JPEG", quality=80)
        jb = buf.getvalue()
        dec = " /Decode [1 0 1 0 1 0 1 0]"
    else:
        Image.fromarray((255 - cmyk).astype(np.uint8), "CMYK").save(buf, "JPEG", quality=80)
        jb = _strip_app14(buf.getvalue())
        dec = ""

    src = str(tmp_path / f"cmyk_{adobe_inverted}.pdf")
    doc = pymupdf.open()
    page = doc.new_page(width=240, height=160)
    cx = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceCMYK /BitsPerComponent 8{dec} >>",
        jb,
        filter="/DCTDecode",
    )
    overlay.place_image(doc, page, cx, pymupdf.Matrix(240, 0, 0, 160, 0, 0))
    doc.save(src)
    doc.close()

    # Identity re-encode stays DCTDecode, matched size, zero/tiny render diff in MuPDF + PDFium.
    dst_id = str(tmp_path / f"cmyk_{adobe_inverted}_id.pdf")
    d = overlay.open_copy(src, dst_id)
    ix = placements(d[0])[0].xref
    enc = overlay.reencode_in_place(d, ix, overlay.decode_pixels(d, ix))
    overlay.save_incremental(d)
    d.close()
    assert enc == "jpeg-cmyk-same-qtables"
    d_chk = pymupdf.open(dst_id)
    assert d_chk.xref_get_key(ix, "Filter")[1] == "/DCTDecode"
    assert d_chk.xref_get_key(ix, "ColorSpace")[1] == "/DeviceCMYK"
    if adobe_inverted:
        assert d_chk.xref_get_key(ix, "Decode")[0] == "array"
    else:
        assert d_chk.xref_get_key(ix, "Decode")[0] == "null"
    d_chk.close()
    m0, m1 = _render_mupdf(src, gray=False), _render_mupdf(dst_id, gray=False)
    p0, p1 = _render_pdfium(src, gray=False), _render_pdfium(dst_id, gray=False)
    assert np.abs(m0 - m1).max() <= 8 and np.abs(m0 - m1).mean() < 0.2
    assert np.abs(p0 - p1).max() <= 8 and np.abs(p0 - p1).mean() < 0.2
    # Verify polarity is NOT inverted: paper stays white, Cyan patch stays cyan (low R, high G/B), Black stays dark.
    assert m1[180, 180].min() > 240  # white paper
    assert m1[40, 60, 0] < 60 and m1[40, 60, 2] > 180  # Cyan patch
    assert m1[40, 300].max() < 60  # Black patch

    # Filling text on CMYK JPEG writes dark K-channel text and keeps /DCTDecode.
    dst_f = str(tmp_path / f"cmyk_{adobe_inverted}_fill.pdf")
    f = _field("p1-f01", 1, (30.0, 90.0, 210.0, 130.0), size_pt=16.0)
    rep = fill(src, dst_f, {"p1-f01": "CMYK2025"}, fields=[f])
    assert rep[0]["mode"] == "raster"
    d_f = pymupdf.open(dst_f)
    assert d_f.xref_get_key(placements(d_f[0])[0].xref, "Filter")[1] == "/DCTDecode"
    assert d_f[0].search_for("CMYK2025")
    d_f.close()
    r0 = _render_mupdf(src, z=1.5)
    rf = _render_mupdf(dst_f, z=1.5)
    x0, y0, x1, y1 = [int(v * 1.5) for v in (30.0, 90.0, 210.0, 130.0)]
    assert (r0[y0:y1, x0:x1] - rf[y0:y1, x0:x1]).max() > 120
