"""Regression controls for the acceptance oracle, independent of the owner's PDFs."""

from pathlib import Path
from io import BytesIO

import pymupdf as pdf
import pytest
from PIL import Image

from pdf_patch import overlay
from pdf_patch.geometry import placements
from pdf_oracle import allowed_box, audit_offers, verify


@pytest.fixture
def original(tmp_path: Path) -> Path:
    src = tmp_path / "original.pdf"
    with pdf.open() as doc:
        doc.new_page()
        doc.new_page().insert_text((80, 80), "untouched page")
        doc.save(src)
    return src


def check(src: Path, dst: Path) -> dict:
    return verify(src, dst, [{"key": "name", "page": 1, "rect": [70, 60, 155, 90],
                              "text": "Mina"}], dst.parent)


def add_text(src: Path, dst: Path, *, invisible: bool = False, outside: bool = False) -> None:
    with overlay.open_copy(str(src), str(dst)) as doc:
        doc[0].insert_text((80, 80), "Mina", render_mode=3 if invisible else 0)
        if outside:
            doc[1].draw_rect((210, 250, 216, 256), fill=(0, 0, 0))
        overlay.save_incremental(doc)


def test_local_visible_fill(original, tmp_path):
    dst = tmp_path / "filled.pdf"
    add_text(original, dst)
    r = check(original, dst)
    assert r["errors"] == []
    assert r["revisions"] == [1, 2]
    assert all((tmp_path / f"name-{phase}.png").is_file() for phase in ("before", "after"))


def test_invisible_only(original, tmp_path):
    dst = tmp_path / "hidden.pdf"
    add_text(original, dst, invisible=True)
    assert any("insufficient visible ink" in e for e in check(original, dst)["errors"])


def test_wrong_searchable_text(original, tmp_path):
    dst = tmp_path / "wrong.pdf"
    with overlay.open_copy(str(original), str(dst)) as doc:
        doc[0].insert_text((80, 80), "Mona")
        overlay.save_incremental(doc)
    assert any("not searchable in target" in e for e in check(original, dst)["errors"])


@pytest.mark.parametrize(("subsampling", "edges"), [(0, (8, 8, 16, 16)), (1, (0, 8, 16, 16)),
                                                    (2, (0, 0, 16, 16))])
def test_allowance_uses_source_mcu(subsampling, edges):
    jpeg = BytesIO()
    Image.new("RGB", (64, 64), "white").save(jpeg, format="JPEG", subsampling=subsampling)
    with pdf.open() as doc:
        page = doc.new_page(width=64, height=64)
        page.insert_image(page.rect, stream=jpeg.getvalue())
        rect = allowed_box(page, pdf.Rect(9, 9, 13, 13), placements(page))
        assert rect == pdf.Rect(edges) + (-.5, -.5, .5, .5)


def test_collateral_on_sibling_page(original, tmp_path):
    dst = tmp_path / "collateral.pdf"
    add_text(original, dst, outside=True)
    r = check(original, dst)
    assert r["pages"][0]["outside_changed_px"] == 0
    assert r["pages"][1]["outside_changed_px"] > 0
    assert any("page 2:" in e for e in r["errors"])


def test_two_appended_revisions(original, tmp_path):
    intermediate, dst = tmp_path / "filled.pdf", tmp_path / "extra.pdf"
    add_text(original, intermediate)
    with overlay.open_copy(str(intermediate), str(dst)) as doc:
        doc.set_metadata({"title": "second revision"})
        overlay.save_incremental(doc)
    r = check(original, dst)
    assert r["prefix"] and r["revisions"] == [1, 3]
    assert any("expected one appended revision" in e for e in r["errors"])


def test_rewritten_output(original, tmp_path):
    dst = tmp_path / "rewritten.pdf"
    with pdf.open(original) as doc:
        doc[0].insert_text((80, 80), "Mina")
        doc.save(dst)
    r = check(original, dst)
    assert not r["prefix"]
    assert any("byte prefix" in e for e in r["errors"])


def test_ui_purpose_and_geometry_are_independent(original):
    offered = [
        dict(id="name", page=1, rect=[210, 174, 338, 196], label="성명", purpose="applicant"),
        dict(id="intake", page=1, rect=[95, 144, 298, 162], label="접수", purpose="applicant"),
        dict(id="office", page=1, rect=[210, 174, 338, 196], label="담당", purpose="office"),
    ]
    r = audit_offers(original, offered)
    assert [f["id"] for f in r["unexpected"]] == ["intake", "office"]


@pytest.mark.parametrize("change,expected", [
    ("same", None), ("weight", "stem width"), ("serif", "face class"),
    ("height", "ink height"), ("baseline", "visual baseline"), ("width", "width overflow"),
])
def test_rendered_title_controls(change, expected):
    from pdf_patch import fonts
    from pdf_oracle import compare_title

    # Use only packaged fonts. The PDFs have unrelated resource names even in
    # the positive control, and the negative controls are changed individually.
    with pdf.open() as before, pdf.open() as after:
        for doc, key in [(before, "Source"), (after, "Replacement")]:
            modified = doc is after
            page = doc.new_page(width=200, height=120)
            family = "serif" if modified and change == "serif" else "sans"
            path = fonts.nanum_fallback(family)
            page.insert_font(fontname=key, fontbuffer=fonts.subset_font(path, "인").buffer)
            page.insert_text((60 + (8 if modified and change == "width" else 0),
                              70 + (1 if modified and change == "baseline" else 0)),
                             "인", fontname=key, fontsize=20 if modified and change == "height" else 16,
                             render_mode=2 if modified and change == "weight" else 0, border_width=.08)
        box = pdf.Rect(58, 47, 77, 77)
        _, problems = compare_title(before[0], after[0], box, "인", "인")
        if expected:
            assert any(expected in reason for reason in problems), problems
        else:
            assert not problems
