from pathlib import Path

import numpy as np
from PIL import Image
import pymupdf

from pdf_patch import cli, ui
from pdf_patch.assets import samples
from pdf_patch.fields import detect_fields
from pdf_patch.geometry import placements


ROOT = Path(samples.__file__).parent


def test_sample_size_font_and_scan():
    assert sum((ROOT / n).stat().st_size for n in (*samples.SAMPLES.values(), samples.SEAL)) < 1_500_000
    with pymupdf.open(ROOT / samples.SAMPLES["native"]) as native, pymupdf.open(ROOT / samples.SAMPLES["scan"]) as scan:
        assert len(native) == len(scan) == 1
        p = native[0]
        assert "위 임 장" in p.get_text()
        assert "위임받는 사람" in p.get_text() and "(서명 또는 인)" in p.get_text()
        assert {"성명", "생년월일", "주소"} <= {f.label for f in detect_fields(native, 0)}
        assert all("Nanum" in f[3] for f in p.get_fonts())
        assert not p.get_images() and len(p.get_drawings()) >= 8
        im, = placements(scan[0])
        assert np.allclose(im.dpi, 300, atol=.15)
        assert scan.xref_get_key(im.xref, "Filter")[1] == "/DCTDecode"
        assert not scan[0].get_text().strip()
        # Low-resolution renders should match the layout despite skew and noise.
        arrays = []
        for page in (p, scan[0]):
            pm = page.get_pixmap(colorspace=pymupdf.csGRAY, matrix=pymupdf.Matrix(0.5, 0.5))
            arrays.append(np.array(Image.frombytes("L", (pm.width, pm.height), pm.samples)
                                   .resize((60, 84)), float))
        assert np.corrcoef(arrays[0].ravel(), arrays[1].ravel())[0, 1] > .95
    with Image.open(ROOT / samples.SEAL) as photo:
        assert photo.mode == "RGB" and photo.format == "JPEG"


def test_cli_copies_independent_samples_and_opens_ui(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(samples.tempfile, "tempdir", str(tmp_path))
    opened = []
    monkeypatch.setattr(ui, "serve", lambda *a, **kw: opened.append((a, kw)))
    for args, kind in (([], "native"), (["scan", "--open"], "scan")):
        assert cli.main(["sample", *args]) == 0
        path = Path(capsys.readouterr().out.strip())
        assert path.read_bytes() == (ROOT / samples.SAMPLES[kind]).read_bytes()
        assert path.is_relative_to(tmp_path) and path.with_name(samples.SEAL).exists()
    assert opened == [((str(path), ui.default_output_path(str(path))), {"open_browser": True})]
