"""Decoded samples, DCT coefficients, and the saved 144 dpi page are independently checked."""

import io
import json
import xml.etree.ElementTree as ET

import numpy as np
import pymupdf
import pytest
from PIL import Image

from pdf_patch import overlay
from pdf_patch.fields import Field
from pdf_patch.fill import fill
from pdf_patch.geometry import PixelRect, placements


def _render(page):
    pm = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
    return np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w, pm.n)


def _fixture(path, kind, dpi=144):
    h, w = 95, 131  # partial MCUs on both lower and right edges
    n = 3 if kind in ("420", "444", "progressive", "jpx") else 1
    arr = np.random.default_rng(17).integers(30, 220, (h, w, n), dtype=np.uint8)
    cs = "/DeviceRGB" if n == 3 else "/DeviceGray"
    head = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h}"
    with pymupdf.open() as doc:
        p = doc.new_page(width=w * 72 / dpi, height=h * 72 / dpi)
        if kind in ("gray", "420", "444", "progressive", "jpx"):
            b = io.BytesIO()
            image = Image.fromarray(arr if n == 3 else arr[..., 0])
            if kind == "jpx":
                image.save(b, "JPEG2000", irreversible=True, quality_mode="rates", quality_layers=[12])
                filt = "/JPXDecode"
            else:
                image.save(b, "JPEG", quality=78, subsampling=0 if kind == "444" else 2,
                           progressive=kind == "progressive", restart_marker_blocks=5)
                filt = "/DCTDecode"
            xref = overlay.new_stream_object(doc, head + f" /ColorSpace {cs} /BitsPerComponent 8 >>",
                                             b.getvalue(), filter=filt)
        elif kind == "stencil":
            xref = overlay.new_stream_object(doc, head + " /ImageMask true /BitsPerComponent 1 >>",
                                             np.packbits(arr[..., 0] > 100, axis=1).tobytes(), compress=True)
        else:
            xref = overlay.make_image_xobject(doc, arr, colorspace=cs, encoding="flate1" if kind == "ccitt" else "flate")
            if kind == "ccitt":
                overlay.reencode_in_place(doc, xref, overlay.decode_pixels(doc, xref))
        overlay.place_image(doc, p, xref, pymupdf.Matrix(p.rect.width, 0, 0, p.rect.height, 0, 0))
        doc.save(path)
    return xref


@pytest.mark.parametrize("kind", ["420", "444", "gray", "progressive", "ccitt", "flate", "jpx", "stencil"])
@pytest.mark.parametrize("dpi", [144, 300])
def test_saved_patch_is_local(tmp_path, kind, dpi):
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    xref = _fixture(src, kind, dpi)
    jpeg = kind in ("420", "444", "gray", "progressive")
    with overlay.open_copy(str(src), str(dst)) as doc:
        old = overlay.decode_pixels(doc, xref)
        prior_render = _render(doc[0])
        raw = doc.xref_stream_raw(xref)
        edited = old.copy()
        pl, = placements(doc[0])
        selection = pl.page_rect_of(PixelRect(38, 23, 53, 38))
        patch = overlay.inward_pixels(pl, selection)
        edited[patch.y0:patch.y1, patch.x0:patch.x1] = 0
        overlay.reencode_for_page(doc, doc[0], xref, edited)
        region, = overlay.changed_region(xref)
        grid = 16 if kind in ("420", "progressive") else 8
        expected = PixelRect(patch.x0 // grid * grid, patch.y0 // grid * grid,
                             -(-patch.x1 // grid) * grid, -(-patch.y1 // grid) * grid) if jpeg else patch
        assert region == expected
        overlay.save_incremental(doc)
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        after = overlay.decode_pixels(doc, xref)
        outside = np.ones(after.shape[:2], bool)
        outside[region.y0:region.y1, region.x0:region.x1] = False
        np.testing.assert_array_equal(old[outside], after[outside])
        display_outside = np.ones(prior_render.shape[:2], bool)
        # A downsampled image (300 dpi shown at 144 dpi) has a 1-device-pixel filter footprint across the MCU edge;
        # verify.py's render pass uses the same 1 pt margin while its native-resolution pass stays exact (asserted above).
        margin = 1.0 if dpi > 144 else 0.0
        bounds = (((placements(doc[0])[0].page_rect_of(region) | selection) + (-margin, -margin, margin, margin)) * 2).irect
        display_outside[bounds.y0:bounds.y1, bounds.x0:bounds.x1] = False
        assert np.any(old[~outside] != after[~outside])
        if jpeg:
            before = overlay._JpegCoefficients(raw, old.shape)
            saved = overlay._JpegCoefficients(doc.xref_stream_raw(xref), old.shape)
            assert before.sampling == saved.sampling
            for q in before.quant:
                np.testing.assert_array_equal(before.quant[q], saved.quant[q])
            for c, (hs, vs, _) in before.sampling.items():
                keep = np.ones(before.planes[c].shape[:2], bool)
                keep[region.y0 // grid * vs:region.y1 // grid * vs,
                     region.x0 // grid * hs:region.x1 // grid * hs] = False
                np.testing.assert_array_equal(before.planes[c][keep], saved.planes[c][keep])
        np.testing.assert_array_equal(prior_render[display_outside], _render(doc[0])[display_outside])


def test_disjoint_edits_log_only_their_mcus(tmp_path):
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    xref = _fixture(src, "420")
    rects = [[3, 4, 21, 18], [41, 27, 61, 43]]
    fields = [Field(str(i), 1, "free", r, style={"size_pt": 8}) for i, r in enumerate(rects)]
    fill(str(src), str(dst), {"0": "11", "1": "22"}, fields)
    with pymupdf.open(dst) as doc:
        root = ET.fromstring(doc.get_xml_metadata().strip())
        ns = {"p": "urn:pdf-patch:ns:1.0", "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#"}
        items = root.findall(".//p:Log/rdf:Seq/rdf:li", ns)
        assert len(items) == 2
        p, = placements(doc[0])
        for li, r in zip(items, rects):
            ident = li.attrib["{" + ns["rdf"] + "}ID"]
            records = json.loads(root.find(f".//rdf:Description[@rdf:about='#{ident}']/p:changedRegion", ns).text)
            assert records
            for record in records:
                region = PixelRect(*record["pixels"])
                assert record["xref"] == xref
                assert region.x0 % 16 == region.y0 % 16 == 0
                assert record["page_rect"] == pytest.approx(list(p.page_rect_of(region)))
                assert pymupdf.Rect(record["page_rect"]).intersects(pymupdf.Rect(r))


def test_fractional_selection_inward_on_skewed_fax(tmp_path):
    src, dst = tmp_path / "fax.pdf", tmp_path / "out.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=92, height=76)
        arr = np.zeros((150, 180, 1), np.uint8)
        arr[::4] = 255
        x = overlay.make_image_xobject(doc, arr, colorspace="/DeviceGray", encoding="flate1")
        overlay.place_image(doc, pg, x, pymupdf.Matrix(86, 4, -3, 69, 4, 1))
        doc.save(src)
    rect = pymupdf.Rect(13.17, 9.41, 68.73, 42.29)
    field = Field("a", 1, "free", list(rect))
    fill(str(src), str(dst), {"a": "7"}, [field], erase={"a"})
    with pymupdf.open(src) as a, pymupdf.open(dst) as b:
        p, = placements(a[0])
        changed = (overlay.decode_pixels(a, x) != overlay.decode_pixels(b, x)).any(axis=2)
        assert changed.any()
        for y, x in zip(*np.where(changed)):
            assert rect.contains(p.page_rect_of(PixelRect(x, y, x + 1, y + 1)))
        mask = np.ones(_render(a[0]).shape[:2], bool)
        r = (rect * 2).irect
        mask[r.y0:r.y1, r.x0:r.x1] = False
        np.testing.assert_array_equal(_render(a[0])[mask], _render(b[0])[mask])
