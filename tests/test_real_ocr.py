"""End-to-end regressions on original producer OCR. The raw corpus is optional."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_case(name: str, out: Path, *steps: str) -> dict:
    if not (ROOT / "corpus" / "raw" / name / f"{name}.pdf").is_file():
        pytest.skip(f"optional real PDF {name} missing")
    cmd = [sys.executable, "-I", str(ROOT / "tools/eval_real_ocr.py"), "--case", name, "--out", str(out)]
    if steps:
        cmd.extend(["--steps", *steps])
    subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8")
    case, = json.loads((out / "report.json").read_text())["files"]
    assert case["id"] == name
    return case


def test_lura_mrc_table_round_trip(tmp_path):
    case = run_case("oth-ia-01", tmp_path)
    assert all(p["route"] == "scan_with_text_layer" for p in case["pages"])
    assert all(p["images"] >= 2 and p["visibility"]["invisible"] for p in case["pages"])
    results = case["steps"]
    assert set(results) == {"inspect", "swap", "fill", "erase_fill", "edit_printed", "policy"}
    assert all(r["status"] == "pass" for r in results.values()), results

    swap = results["swap"]
    assert swap["old_before"] and swap["old_after"] == 0 and swap["new_hits_added"] == 1
    assert swap["neighbours_checked"] > 300 and swap["whole_page_max"] == 0
    erased = results["erase_fill"]
    assert erased["rule_px"] > 0 and erased["lost_rule_px"] == 0
    assert erased["old_ink_px"] > 20 and erased["replacement_ink_px"] > 0
    assert results["edit_printed"]["cloned_count"] > 0
    assert results["policy"]["inside"]["status"] == "pass"
    assert any(v["code"] == "outside_edit" for v in results["policy"]["outside"]["violations"])
    for path in erased["crops"].values():
        with Image.open(tmp_path / path) as image:
            image.verify()


@pytest.mark.parametrize(("name", "page", "font"), [
    ("ia-book-04", 1, "GlyphLessFont"),
    ("kr-ia-03", 1, "InvisibleOCR"),
    ("us-nasa-04", 2, "Courier"),
])
def test_swap_original_hidden_fonts(tmp_path, name, page, font):
    case = run_case(name, tmp_path, "swap")
    inventory = case["pages"][page - 1]
    assert inventory["route"] == "scan_with_text_layer"
    assert any(f[0] == font for f in inventory["fonts"])
    swap = case["steps"]["swap"]
    assert swap["page"] == page and swap["status"] == "pass", swap
    assert swap["neighbours_checked"] > 0
    assert (swap["whole_page_max"], swap["old_after"], swap["new_hits_added"]) == (0, 0, 1)


def test_assembly_scan_has_no_search_layer(tmp_path):
    case = run_case("kr-assembly-01", tmp_path)
    assert list(case["steps"]) == ["inspect"]
    assert len(case["pages"]) == 2
    assert all(p["route"] == "scan_image_only" and p["words"] == 0 for p in case["pages"])


def test_capture_word_routes_within_a_long_span(tmp_path):
    case = run_case("us-nasa-04", tmp_path, "inspect")
    targets = {t["word"]: t["route"] for page in case["pages"] for t in page["targets"]}
    assert all(targets[word] == "scan_with_text_layer" for word in ("co", "MODELS", "D-1363"))


def test_nearest_printed_word_controls_fill_size(tmp_path):
    fill = run_case("oth-ia-02", tmp_path, "fill")["steps"]["fill"]
    assert fill["status"] == "pass", fill
    assert abs(fill["ink_height_offset_pt"]) <= fill["height_tolerance_pt"]
    assert abs(fill["ink_bottom_offset_pt"]) <= fill["bottom_tolerance_pt"]


def test_address_size_uses_local_label():
    import pymupdf
    from pdf_patch.fields import detect_fields

    src = ROOT / "corpus/scanned-forms/kr-form-04-jpeg300.pdf"
    if not src.is_file():
        pytest.skip("optional scanned form missing")
    row = next(f for f in json.loads(src.with_suffix(".fields.json").read_text()) if f["label"] == "주소")
    with pymupdf.open(src) as doc:
        rect = pymupdf.Rect(row["rect"])
        field = max(detect_fields(doc, 0), key=lambda f: (pymupdf.Rect(f.rect) & rect).get_area())
        assert field.style["size_pt"] == pytest.approx(row["style"]["size_pt"], abs=1)


def test_korean_letter_stems_erase(tmp_path):
    erased = run_case("kr-ia-03", tmp_path, "erase_fill")["steps"]["erase_fill"]
    assert erased["status"] == "pass", erased
    assert erased["remaining_old_ink_px"] <= .05 * erased["old_ink_px"]
    assert erased["outside_max"] == 0


def test_replacement_digit_fits_entire_mrc_selection(tmp_path):
    import numpy as np

    edit = run_case("oth-ia-04", tmp_path, "edit_printed")["steps"]["edit_printed"]
    assert edit["status"] == "pass" and edit["new"] == "3", edit
    # The independently chosen print selection is inset 12 x 9 pt in this 144 dpi crop.
    with Image.open(tmp_path / edit["crops"]["after"]) as im:
        digit = np.asarray(im.convert("L"))[18:-18, 24:-24]
    dark = digit < np.percentile(digit, 85) - 40
    rows, cols = np.nonzero(dark)
    assert 0 < rows.min() < rows.max() < digit.shape[0] - 1
    assert 0 < cols.min() < cols.max() < digit.shape[1] - 1
    assert edit["outside_max"] == 0
