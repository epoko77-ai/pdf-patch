"""Check blank scan typing at a JPEG block edge through the editor and acceptance oracle."""

import numpy as np
import pymupdf as pdf

from acceptance.fixtures import make
from acceptance.pdf_oracle import BLANK_TEXT, pixels, plan, raster, verify
from test_ui_edit import client


def test_blank_typing_accepts_jpeg_changes_within_intersecting_mcus(client, tmp_path):
    src, dst = tmp_path / "scan.pdf", tmp_path / "typed.pdf"
    with pdf.open() as scan, pdf.open() as lettering:
        page = scan.new_page(width=595, height=400)
        heading = lettering.new_page(width=595, height=400)
        make.install(heading, "위임장")
        make.write(heading, (361, 96), "위임장", size=16)
        pix = heading.get_pixmap(matrix=pdf.Matrix(2, 2), colorspace=pdf.csGRAY)
        page.insert_image(page.rect, stream=pix.tobytes("jpeg", jpg_quality=75))
        make.save(scan, src)

    x, y = plan(src, 3, 15)["edit"]["at"]
    box = pdf.Rect(x, y - 11, 595, y + 11)
    client("upload", src.read_bytes())
    client("blank", {"page": 1, "x": x, "y": y, "value": BLANK_TEXT})
    dst.write_bytes(client("download"))
    with pdf.open(src) as before, pdf.open(dst) as after:
        changed = np.any(raster(before[0]) != raster(after[0]), axis=2)
        changed[pixels(box, changed.shape)] = False
        assert changed.any()  # The left edge cuts through an 8 × 8 grayscale MCU.

    target = {"page": 1, "checklist": 15, "fixture": 3, "key": "blank", "rect": list(box)}
    result = verify(src, dst, [target], tmp_path)
    # At 2 samples/pt each MCU spans 4 pt. Clip the last MCU at the page edge,
    # then add exactly the one device pixel used by the other scan checks.
    assert result["targets"][0]["allowed"] == [419.5, 75.5, 595.5, 104.5]
    assert result["errors"] == []
    assert result["pages"][0]["outside_changed_px"] == 0
