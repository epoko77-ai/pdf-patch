"""FIXR39 changes kept after independent review: one-bit warp parity and the hidden Helvetica subset."""
import numpy as np


def test_binary_warp_samples_pixel_centers_with_stable_half_ties():
    import pymupdf
    from pdf_patch.reflow import _nearest_samples

    source = np.array([[2, 7, 13], [19, 23, 29]], dtype=np.uint8)
    inverse = pymupdf.Matrix(1, 0, 0, 1, .5, 0)
    np.testing.assert_array_equal(_nearest_samples(source, inverse, 3, 2), [[7, 13, 13], [23, 29, 29]])
    paper = np.full_like(source, 255)
    np.testing.assert_array_equal(_nearest_samples(source, inverse, 3, 2, paper), [[7, 13, 255], [23, 29, 255]])
    assert np.all(paper == 255)



def test_hidden_latin_subset_preserves_physical_font_metrics_and_old_revision(tmp_path):
    import pymupdf
    from pdf_patch import fonts, overlay

    text = "XECRET-25"
    full = pymupdf.Font("helv")
    compact = fonts.subset_font("helv", text)
    assert (compact.ascender, compact.descender) == (full.ascender, full.descender)
    assert compact.has_glyph(ord("X")) and not compact.has_glyph(ord("Q"))
    assert compact.text_length(text, fontsize=11) == full.text_length(text, fontsize=11)
    src, dst = tmp_path/"source.pdf", tmp_path/"edited.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        writer = pymupdf.TextWriter(page.rect)
        writer.append((40, 60), text, font=full, fontsize=11)
        writer.write_text(page, render_mode=3)
        original_font = page.get_fonts()[0][0]
        doc.save(src)
    with overlay.open_copy(src, dst) as doc:
        page = doc[0]
        overlay.write_upright_text(page, pymupdf.Point(40, 90), text, full, 11, render_mode=3)
        overlay.save_incremental(doc)
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        page = doc[0]
        original, added = page.get_text("words")
        assert original[4] == added[4] == text
        np.testing.assert_allclose(np.array(added[:4])-np.array(original[:4]), [0, 30, 0, 30], atol=.0001)
        assert doc.extract_font(original_font)[3] == full.buffer
        new_xref, = [f[0] for f in page.get_fonts() if f[0] != original_font]
        added_font = pymupdf.Font(fontbuffer=doc.extract_font(new_xref)[3])
        assert added_font.glyph_count == compact.glyph_count < full.glyph_count
