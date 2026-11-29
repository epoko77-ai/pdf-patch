import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pymupdf
import pytest

from pdf_patch import cli, overlay, stamp
from pdf_patch.assets import samples
from pdf_patch.geometry import placements


ASSETS = Path(samples.__file__).parent
CORPUS = Path(__file__).resolve().parents[1] / "corpus/forms"


@pytest.mark.parametrize("ink", [(160, 30, 40), (16, 50, 155), (38, 37, 38), (27, 128, 30)])
def test_remove_shadow_crop_and_recover_color(ink):
    w, h = 340, 280
    mask = Image.new("L", (w, h))
    draw = ImageDraw.Draw(mask)
    draw.ellipse((105, 64, 255, 214), outline=255, width=5)
    font = ImageFont.truetype(str(ASSETS.parent / "fonts/NanumGothic-Regular.ttf"), 53)
    draw.text((180, 139), "연습", fill=255, font=font, anchor="mm")
    y, x = np.mgrid[:h, :w]
    alpha = np.asarray(mask)[:, :, None] / 255
    background = np.array([250, 246, 235]) - (34*x/w + 25*(y/h)**2)[:, :, None]
    photo = Image.fromarray(np.uint8(background * (1-alpha) + np.array(ink)*alpha))
    rgba, matte = stamp.extract_stamp(photo, deskew=False)
    assert rgba.mode == "RGBA" and matte.mode == "L"
    assert rgba.size == matte.size == (151, 151)
    assert np.array_equal(np.asarray(rgba)[:, :, 3], matte)
    predicted = np.asarray(matte) > 120
    expected = np.asarray(mask.crop((105, 64, 256, 215))) > 120
    assert (predicted & expected).sum() / (predicted | expected).sum() > .99
    color = np.median(np.asarray(rgba)[np.asarray(matte) > 190, :3], axis=0)
    assert np.max(np.abs(color - ink)) < 40


def test_deskew_and_transparent_input():
    path = ASSETS / samples.SEAL
    plain, m = stamp.extract_stamp(path, deskew=False)
    assert 3 <= stamp._deskew(m) <= 6
    clean, matte = stamp.extract_stamp(path)
    assert abs(stamp._deskew(matte)) <= 1
    again, _ = stamp.extract_stamp(clean, deskew=False)
    assert np.array_equal(clean, again)
    with pytest.raises(ValueError, match="no ink"):
        stamp.extract_stamp(Image.new("RGB", (100, 120), "ivory"))


def test_cubic_signature_and_dot():
    path = stamp.signature_path([[(1, 1), (2, 5), (2, 5), (6, 4)], [], [(8, 1)]])
    a, b = path.strokes[0]
    assert a[-1] == b[0] and tuple(a[-1] - a[-2]) == pytest.approx(tuple(b[1] - b[0]))
    assert path.strokes[1] == [(pymupdf.Point(8, 1),)]
    for invalid in ([], [[]], [[(0, float("nan"))]]):
        with pytest.raises(ValueError):
            stamp.signature_path(invalid)


@pytest.mark.parametrize("drawn", [False, True])
def test_native_auto_signature_field(drawn, tmp_path):
    src = ASSETS / samples.SAMPLES["native"]
    dst = tmp_path / "out.pdf"
    photo = ASSETS / samples.SEAL
    if drawn:
        path = tmp_path / "pen.json"
        path.write_text(json.dumps([[[1,2],[5,8],[12,1]], [[16,3]]]), encoding="utf-8")
        args = ["--strokes", str(path)]
    else:
        args = ["--photo", str(photo)]
    assert cli.main(["stamp", str(src), *args, "-o", str(dst)]) == 0
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        assert "<pdfpatch:mode>stamp</pdfpatch:mode>" in doc.get_xml_metadata()
        assert samples.SEAL not in doc.get_xml_metadata()
        assert doc[0].get_text().count("위임인") >= 1
        if drawn:
            drawings = doc[0].get_drawings()
            assert any(i[0] == "c" for d in drawings for i in d["items"])
            assert not doc[0].get_images()
        else:
            image, = doc[0].get_images()
            # One-ink stencil, no soft mask: an /SMask would re-rasterise every glyph on the page through a group.
            assert doc.xref_get_key(image[0], "ImageMask")[1] == "true"
            assert doc.xref_get_key(image[0], "SMask")[0] == "null"
            assert placements(doc[0])[0].bbox.y0 > 680


def test_native_photo_seal_passes_receipt_verification(tmp_path):
    from pdf_patch import policy, verify
    from pdf_patch.fields import detect_fields
    src = ASSETS / samples.SAMPLES["native"]
    with pymupdf.open(src) as d:
        field = next(f for f in detect_fields(d, 0) if "위임인" in f.label)
    issued, stamped = tmp_path / "issued.pdf", tmp_path / "stamped.pdf"
    policy.embed(src, issued, policy.Policy(issuer="t", created="2026-11-29T00:00:00Z",
                                            fields=[policy.PolicyField(name="sig", page=1, rect=field.rect)]))
    assert cli.main(["stamp", str(issued), "--photo", str(ASSETS / samples.SEAL), "--rect",
                     *(str(v) for v in field.rect), "-o", str(stamped)]) == 0
    rep = verify.verify(stamped)
    assert rep["pages"][0]["max_outside_diff"] == 0, rep["violations"]


@pytest.mark.parametrize("name", ["form02-scan-jpeg300", "form03-scan-ccitt200", "form04-scan-jpeg300-ocr"])
def test_scanned_form_composites_in_place(name, tmp_path, forms_dir):
    src = CORPUS / (name + ".pdf")
    if not src.exists():
        src = forms_dir / src.name
    dst = tmp_path / "out.pdf"
    sign = json.loads(src.with_suffix(".fields.json").read_text(encoding="utf-8"))[-1]["rect"]
    art, _ = stamp.extract_stamp(ASSETS / samples.SEAL)
    stamp.place_stamp(src, dst, art, rect=sign)
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(src) as base, pymupdf.open(dst) as doc:
        p, = placements(doc[0])
        assert len(doc[0].get_images()) == len(base[0].get_images())
        assert doc[0].get_text() == base[0].get_text()
        delta = np.abs(overlay.decode_pixels(base, p.xref).astype(int) -
                       overlay.decode_pixels(doc, p.xref).astype(int)).max(axis=2)
        pr = p.pixel_rect_for(pymupdf.Rect(sign))
        assert delta[pr.y0:pr.y1, pr.x0:pr.x1].max() > 90
        # JPEG reconstruction affects the touched blocks, including outside the ink.
        delta[max(0,pr.y0-17):pr.y1+17, max(0,pr.x0-17):pr.x1+17] = 0
        assert not delta.any()
        assert "pdfpatch:changedRegion" in doc.get_xml_metadata()


def test_scan_ink_uses_paper_and_is_repeatable(tmp_path):
    rng = np.random.default_rng(300)
    src = tmp_path / "paper.pdf"
    pixels = np.repeat(rng.integers(205, 244, (160, 220, 1), dtype=np.uint8), 3, axis=2)
    pixels[65:67] = 0
    with pymupdf.open() as d:
        pg = d.new_page(width=220, height=160)
        x = overlay.make_image_xobject(d, pixels, colorspace="/DeviceRGB")
        pg.insert_image(pg.rect, xref=x)
        d.save(src)
    art = Image.new("RGBA", (80,80), (182, 25, 42, 220))
    results = []
    for i in range(2):
        dst = tmp_path / f"stamped-{i}.pdf"
        stamp.place_stamp(src, dst, art, rect=(40, 30, 120, 110))
        with pymupdf.open(dst) as d:
            results.append(overlay.decode_pixels(d, x))
    assert np.array_equal(*results)
    patch = results[0][40:60,50:100]
    assert np.all(patch[:, :, 0] > patch[:, :, 1] + 40)
    assert patch[:, :, 0].std() > 2
    assert not results[0][65:67].any()
    assert np.array_equal(results[0][:25], pixels[:25])


def test_real_sign_kind_and_ambiguous_fields(tmp_path, monkeypatch):
    f = stamp.Field("sig", 1, "sign", [30, 30, 90, 60])
    monkeypatch.setattr(stamp, "detect_fields", lambda *a, **k: [f, stamp.Field("sig2",1,"sign",[100,100,130,115])])
    art = stamp.signature_path([[(0, 0), (5, 4)]])
    src = ASSETS / samples.SAMPLES["native"]
    with pytest.raises(ValueError, match="select one"):
        stamp.place_stamp(src, tmp_path / "bad.pdf", art)
    out = stamp.place_stamp(src, tmp_path / "good.pdf", art, field_id="sig")
    assert out["mode"] == "vector" and out["rect"] == f.rect


def test_extract_cli_outputs_rgba_and_mask(tmp_path):
    out, mask = tmp_path / "seal.png", tmp_path / "ink.png"
    assert cli.main(["stamp-extract", str(ASSETS / samples.SEAL), "-o", str(out), "--mask", str(mask)]) == 0
    with Image.open(out) as rgba, Image.open(mask) as matte:
        assert np.array_equal(rgba.getchannel("A"), matte)


@pytest.mark.parametrize("scanned", [False, True])
def test_rotated_cropped_signature_position_and_shared_images(tmp_path, scanned):
    from pdf_patch.geometry import rect_to_displayed

    src = tmp_path / "source.pdf"
    with pymupdf.open() as doc:
        xref = None
        for _ in range(2):
            page = doc.new_page(width=240, height=350)
            if scanned:
                if xref is None:
                    xref = overlay.make_image_xobject(doc, np.full((350, 240), 246, np.uint8),
                                                       colorspace="/DeviceGray")
                page.insert_image(page.rect, xref=xref)
            page.set_cropbox((15, 30, 225, 330))
            page.set_rotation(90)
        doc.save(src)
    dst = tmp_path / "out.pdf"
    rect = pymupdf.Rect(55, 90, 75, 170)
    art = stamp.signature_path([[(0, 15), (20, 1), (40, 16), (75, 3)]], width=3)
    stamp.place_stamp(src, dst, art, rect=rect)
    with pymupdf.open(src) as base, pymupdf.open(dst) as doc:
        assert base[1].get_pixmap().samples == doc[1].get_pixmap().samples
        pixels = doc[0].get_pixmap(colorspace=pymupdf.csGRAY)
        gray = np.frombuffer(pixels.samples_mv, np.uint8).reshape(pixels.height, pixels.width)
        y, x = np.where(gray < 180)
        box = rect_to_displayed(doc[0], rect)
        assert len(y) > 50 and x.max() - x.min() > 60
        assert min(x) >= box.x0-1 and max(x) <= box.x1+1
        assert min(y) >= box.y0-1 and max(y) <= box.y1+1


def test_disjoint_scan_strips_and_overlapping_layers(tmp_path):
    art = Image.new("RGBA", (40, 40), (160, 20, 35, 255))
    for overlap in (0, 8):
        src = tmp_path / f"strips-{overlap}.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page(width=160, height=120)
            for i, rect in enumerate([(0, 0, 160, 60), (0, 60-overlap, 160, 120)]):
                pixels = np.full((rect[3]-rect[1], 160, 3), 245-i, np.uint8)
                xref = overlay.make_image_xobject(doc, pixels, colorspace="/DeviceRGB")
                page.insert_image(rect, xref=xref)
            doc.save(src)
        dst = tmp_path / "out.pdf"
        if overlap:
            previous = dst.read_bytes()
            with pytest.raises(ValueError, match="unsupported scan layers"):
                stamp.place_stamp(src, dst, art, rect=(50, 40, 90, 80))
            assert dst.read_bytes() == previous
        else:
            stamp.place_stamp(src, dst, art, rect=(50, 40, 90, 80))
            with pymupdf.open(dst) as doc:
                pm = doc[0].get_pixmap()
                rgb = np.frombuffer(pm.samples_mv, np.uint8).reshape(120, 160, 3)
                assert (rgb[45:75, 70, 0] > rgb[45:75, 70, 1] + 50).all()
