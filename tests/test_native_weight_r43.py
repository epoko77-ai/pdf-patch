"""A vector font's declared weight controls master choice across scripts."""
from io import BytesIO
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
import pymupdf
import pytest

from pdf_patch import fonts, native_edit, reflow


@pytest.fixture(scope="module")
def weight_candidates(tmp_path_factory):
    # Deliberately identical outlines make the declared weight the tie breaker.
    # Both temporary candidates come from the regular fonts shipped with r41.
    directory = tmp_path_factory.mktemp("vector_weights")
    for family in ("NanumGothic", "NanumMyeongjo"):
        path = Path(fonts.__file__).parent / "assets/fonts" / f"{family}-Regular.ttf"
        with TTFont(path) as face:
            keep = subset.Subsetter()
            keep.populate(text="OLDH김")
            keep.subset(face)
            for style, weight in (("Regular", 400), ("Bold", 700)):
                face["OS/2"].usWeightClass = weight
                face.save(directory / f"{family}-{style}.ttf")
    return directory


@pytest.mark.parametrize(("face","expected"), [
    ("helv","NanumGothic-Regular.ttf"), ("hebo","NanumGothic-Bold.ttf"),
    ("tiro","NanumMyeongjo-Regular.ttf"), ("tibo","NanumMyeongjo-Bold.ttf"),
])
@pytest.mark.parametrize("writer", [native_edit.edit_text, reflow.reflow_text])
def test_vector_fallback_preserves_regular_or_bold_on_reopen(tmp_path, monkeypatch, weight_candidates, face, expected, writer):
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(weight_candidates))
    src, dst = tmp_path/"original.pdf", tmp_path/"edited.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((30,65), "OLD", fontname=face, fontsize=14)
        box, = page.search_for("OLD")
        doc.save(src)
    writer(str(src), str(dst), 1, box, "김")
    with pymupdf.open(dst) as doc:
        page = doc[0]
        assert page.get_text().strip() == "김"
        font, = (f for f in page.get_fonts() if f[4].startswith("PatchFont"))
        with TTFont(BytesIO(doc.extract_font(font[0])[3])) as subset:
            assert subset["name"].getDebugName(1).endswith(expected.split("-")[0])
            assert subset["OS/2"].usWeightClass == (700 if "Bold" in expected else 400)


@pytest.mark.parametrize(("values","expected"), [
    ("/FontWeight 600 /StemV 95", (600,None)),
    ("/Flags 262144 /StemV 95", (700,None)),
    ("/StemV 95", (None,95/1000)),
])
def test_descriptor_on_descendant_font_supplies_weight_or_stem(values, expected):
    with pymupdf.open() as doc:
        page = doc.new_page()
        fontfile = Path(fonts.__file__).parent / "assets/fonts/NanumGothic-Regular.ttf"
        xref = page.insert_font(fontname="F", fontfile=str(fontfile))
        font = native_edit._Font.load(page,page.get_fonts()[0])
        desc = int(doc.xref_get_key(xref,"DescendantFonts")[1].split()[0][1:])
        fd = int(doc.xref_get_key(desc,"FontDescriptor")[1].split()[0])
        doc.update_object(fd, f"<< /Type /FontDescriptor /FontName /Anonymous {values} >>")
        obj = pymupdf.mupdf.pdf_new_indirect(pymupdf._as_pdf_document(doc), xref, 0)
        assert fonts.pdf_weight(obj,font.desc) == expected
