"""Measure the saved ink against known label rectangles, independently of label detection."""

import io
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch.fields import Field, detect_fields
from pdf_patch.fill import fill
from pdf_patch.geometry import placements
from pdf_patch.overlay import decode_pixels


def _pixels(path: Path) -> np.ndarray:
    with pymupdf.open(path) as doc:
        return decode_pixels(doc, placements(doc[0])[0].xref)[..., 0]


def _appearance(crop: np.ndarray) -> tuple[float, float]:
    paper = np.percentile(crop, 85)
    x, y, w, h = cv2.boundingRect((crop < paper - 35).astype(np.uint8))
    assert w and h
    gray = crop[y:y + h, x:x + w]
    dark = np.percentile(gray, 2)
    # A second width estimator: twice the area divided by the contour perimeter
    # approaches the physical width of a long stroke. Include all interior holes.
    subpixel = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)
    mask = np.pad((subpixel < (dark + paper) / 2).astype(np.uint8), 1)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    return dark, 2 * mask.sum() / (3 * perimeter)


def test_real_name_cell(tmp_path, korean_font):
    src = Path(__file__).resolve().parents[1] / "corpus/scanned-forms/kr-form-01-jpeg300.pdf"
    if not src.exists():
        pytest.skip("real form scan missing")
    dst = tmp_path / "name.pdf"
    with pymupdf.open(src) as doc:
        field = next(f for f in detect_fields(doc, 0) if pymupdf.Rect(f.rect).contains((230, 183)))
        placement = placements(doc[0])[0]
    fill(str(src), str(dst), {field.id: "홍길동"}, fields=[field])
    assert dst.read_bytes().startswith(src.read_bytes())
    # Known boxes in the scan, excluding table lines and other filled fields.
    label_box = pymupdf.Rect(137, 176, 205, 190)
    name_box = pymupdf.Rect(211, 175, 245, 193)
    with pymupdf.open(dst) as doc:
        pg = doc[0]
        assert pg.search_for("홍길동")
        for scale in (placement.dpi[1] / 72, 2.0):
            metrics = []
            for box in (label_box, name_box):
                pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box, colorspace=pymupdf.csGRAY)
                metrics.append(_appearance(np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)))
            (printed, label_width), (value, width) = metrics
            assert abs(value - printed) <= 15
            assert 0.8 <= width / label_width <= 1.2


def test_local_print_weight_and_manual_override(tmp_path, korean_font):
    # Two rows on the same sheet have different ink tones. The thin black
    # dividers should influence neither estimate. A rule crosses each entry.
    scale = 4
    scan = Image.new("L", (880, 400), 242)
    draw = ImageDraw.Draw(scan)
    font = ImageFont.truetype(korean_font, 39)
    fields = []
    for i, dark in enumerate((58, 137)):
        baseline = 102 + 155 * i
        draw.text((52, baseline), "성명법인", font=font, anchor="ls", fill=dark,
                  stroke_width=1 if i == 0 else 0, stroke_fill=dark)
        draw.line((225, baseline - 52, 225, baseline + 28), fill=0, width=3)
        draw.line((30, baseline + 24, 810, baseline + 24), fill=25, width=2)
        fields.append(Field(str(i), 1, "cell", [58, (baseline - 48) / scale, 195, (baseline + 30) / scale],
                            style={"size_pt": 9.75, "baseline_y": baseline / scale, "ink_gray": 180}))
    # A dark spot under the value tests the darken compositor.
    draw.rectangle((281, 82, 291, 89), fill=9)
    buf = io.BytesIO()
    scan.save(buf, "PNG")
    src = tmp_path / "rows.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=scan.width / scale, height=scan.height / scale)
        page.insert_image(page.rect, stream=buf.getvalue())
        doc.save(src)
    values = {f.id: "홍길동" for f in fields}
    output = tmp_path / "filled.pdf"
    fill(str(src), str(output), values, fields)
    original, filled = _pixels(src), _pixels(output)
    assert np.all(filled <= original)
    for i in range(2):
        y = 102 + 155 * i
        printed, label_width = _appearance(original[y - 46:y + 12, 45:219])
        crop = filled[y - 46:y + 12, 245:410].copy()
        crop[original[y - 46:y + 12, 245:410] < 30] = 242
        value, width = _appearance(crop)
        assert abs(value - printed) <= 15
        assert 0.8 <= width / label_width <= 1.2

    repeated = tmp_path / "repeat.pdf"
    fill(str(src), str(repeated), values, fields)
    assert np.array_equal(filled, _pixels(repeated))
    manual = tmp_path / "manual.pdf"
    fill(str(src), str(manual), values, fields, overrides={"0": {"ink_darkness": 0}, "1": {"ink_darkness": 90}})
    pixels = _pixels(manual)
    assert np.array_equal(pixels[:153], original[:153])
    assert _appearance(pixels[211:269, 245:410])[0] < 60


def test_fax_keeps_binary_samples_and_matches_label_width(forms_dir, tmp_path):
    src = forms_dir / "form03-scan-ccitt200.pdf"
    dst = tmp_path / "fax.pdf"
    with pymupdf.open(src) as doc:
        field = detect_fields(doc, 0)[0]
        placement = placements(doc[0])[0]
    fill(str(src), str(dst), {field.id: "홍길동"}, fields=[field])
    with pymupdf.open(dst) as doc:
        xref = placements(doc[0])[0].xref
        assert doc.xref_get_key(xref, "BitsPerComponent")[1] == "1"
        assert doc.xref_get_key(xref, "Filter")[1] == "/CCITTFaxDecode"
    pixels = _pixels(dst)
    assert set(np.unique(pixels)) == {0, 255}
    widths = []
    for box in ((83, 127, 116, 144), (144, 126, 179, 145)):
        r = placement.pixel_rect_for(pymupdf.Rect(box))
        widths.append(_appearance(pixels[r.y0:r.y1, r.x0:r.x1])[1])
    assert 0.8 <= widths[1] / widths[0] <= 1.2
