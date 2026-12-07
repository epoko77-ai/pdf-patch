"""Native saved-page witnesses for the r41 writer's one-cell redraw hook."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymupdf as pdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import clone_edit, overlay, scan_synth, scan_writer
from pdf_patch.scan_types import ScanRefusal
from test_scan_fixr24 import _make_bilevel_pdf
from test_scan_writer_r40 import _matched_fixture, _samples


def _source(path, encoding):
    # Two identical Ls in the target supply a same-word donor.
    rect, letters, _ = _matched_fixture(
        path, "cour", "MILL", "flate" if encoding == "jpx" else encoding, True
    )
    if encoding == "jpx":
        with pdf.open(path) as doc:
            xref = doc[0].get_images()[0][0]
            codestream = overlay._encode_jpx(overlay.decode_pixels(doc, xref))
            doc.update_stream(xref, codestream, compress=False)
            doc.xref_set_key(xref, "Filter", "/JPXDecode")
            doc.saveIncr()
    return rect, letters


def _saved_samples(doc, encoding):
    if encoding == "mrc":
        # Native mask coverage is independent of the coloured, coarser foreground.
        return _samples(doc, "mrc")[0]
    pix = doc[0].get_pixmap(colorspace=pdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


@pytest.mark.parametrize(("encoding", "kind", "lossy"), [
    ("flate", "gray", False),
    ("ccitt", "bilevel", False),
    ("jpx", "gray", True),
    ("mrc", "mrc", False),
])
def test_forced_repeat_matches_native_source_and_saved_coverage(tmp_path, monkeypatch, encoding, kind, lossy):
    src, dst = tmp_path / "source.pdf", tmp_path / "edited.pdf"
    rect, letters = _source(src, encoding)
    drawn = []
    composite = clone_edit._composite_glyph

    def observe(dst_region, glyph, *args, **kwargs):
        if glyph.source == "rendered":
            drawn.append((glyph.char, glyph.font_name))
        return composite(dst_region, glyph, *args, **kwargs)

    monkeypatch.setattr(clone_edit, "_composite_glyph", observe)
    op = SimpleNamespace(page=1, rect=rect, value="MILL", scope="word")
    with overlay.open_copy(src, dst) as doc:
        if encoding == "jpx":
            assert doc[0].get_images()[0][8] == "JPXDecode"
        before = _saved_samples(doc, encoding)
        result = scan_writer.edit_scan(doc, op, None, "MILL", force_redraw=(3,))
        overlay.save_incremental(doc)

    assert result["rendered"] == ["L"] and result["cloned"] == list("MIL")
    assert [c["source"] for c in result["characters"]] == ["cloned"] * 3 + ["rendered"]
    gate, = result["scan_gate"]
    payload = result["rsr"]
    assert set(payload) == {"cell_box", "source_ink", "drawn_alpha", "font", "window_kind", "lossy", "glyph_rot"}
    assert (payload["window_kind"], payload["lossy"], payload["glyph_rot"]) == (kind, lossy, 0)
    assert drawn == [("L", payload["font"])]
    assert payload["font"] == result["characters"][3]["font"]
    alpha, source = payload["drawn_alpha"], payload["source_ink"]
    assert alpha.dtype == np.float32 and source.dtype == np.bool_
    assert alpha.shape == source.shape == gate.before.shape
    assert np.isfinite(alpha).all() and 0 <= alpha.min() < alpha.max() <= 1
    x, y = gate.before.origin
    h, w = gate.before.shape
    native = np.s_[y:y+h, x:x+w]
    # Fixture letter ownership and decoded source intensity determine the witness
    # independently of the writer. CCITT/MRC quantization can discard a half-tone.
    ink = before > 0 if encoding == "mrc" else before < (249. + 20.) / 2
    np.testing.assert_array_equal(source, (ink & (letters[3] > 0))[native])
    left, top, right, bottom = payload["cell_box"]
    assert 0 <= left < right <= w and 0 <= top < bottom <= h
    assert source.sum() == source[top:bottom, left:right].sum() > 0

    with pdf.open(dst) as saved:
        assert "MILL" in saved[0].get_text().split()
        samples = _saved_samples(saved, encoding)
    # Unforced letters, the other L and the peer line keep every native sample.
    editable = letters[3] > 0
    editable[native] |= alpha > 0
    np.testing.assert_array_equal(samples[~editable], before[~editable])
    # The sole fresh placement has a box in the same native coordinates as the payload.
    # The paper is flat inside that box, so blank counters also test reported zero alpha.
    placed = [box for ch, box in gate.plan.placements if ch == "L" and alpha[box[1]:box[3], box[0]:box[2]].any()]
    assert len(placed) == 1
    l, t, r, b = placed[0]
    assert (alpha[t:b, l:r] > 0).sum() == (alpha > 0).sum()
    coverage = alpha[t:b, l:r]
    if encoding == "mrc":
        predicted = 255 * (coverage >= .5)
    elif encoding == "ccitt":
        predicted = 255 * (coverage < .5)
    else:
        # _matched_fixture draws level 20 on paper level 249.
        predicted = 249. - (249. - 20.) * coverage
    np.testing.assert_allclose(samples[native][t:b, l:r], predicted, atol=1)


@pytest.mark.parametrize("index", [-1, 4, True])
def test_force_redraw_rejects_invalid_index_before_edit(tmp_path, index):
    src = tmp_path / "source.pdf"
    rect, _ = _source(src, "flate")
    op = SimpleNamespace(page=1, rect=rect, value="MILL", scope="word")
    with pdf.open(src) as doc:
        with pytest.raises(ValueError, match="force_redraw"):
            scan_writer.edit_scan(doc, op, None, "MILL", force_redraw=(index,))
        assert not doc.is_dirty


def test_fused_source_refuses_only_when_requested_cell_cannot_be_isolated(tmp_path):
    src = tmp_path / "fused.pdf"
    rect, letters, _ = _matched_fixture(src, "cour", "FIB", "ccitt", True, fuse_first_pair=True)
    op = SimpleNamespace(page=1, rect=rect, value="FIB", scope="word")
    with pdf.open(src) as doc:
        ink = _saved_samples(doc, "ccitt") == 0
        with pytest.raises(ScanRefusal) as exc:
            scan_writer.edit_scan(doc, op, None, "FIB", force_redraw=(1,))
        assert exc.value.detail["reason"] == "rsr_source_cell_unlocated"
        assert not doc.is_dirty
        # B is isolated, so the same page can retain its intact FI pair.
        result = scan_writer.edit_scan(doc, op, None, "FIB", force_redraw=(2,))
    assert result["cloned"] == ["F", "I"] and result["rendered"] == ["B"]
    gate, = result["scan_gate"]
    x, y = gate.before.origin
    h, w = gate.before.shape
    np.testing.assert_array_equal(result["rsr"]["source_ink"], (ink & (letters[2] > 0))[y:y+h, x:x+w])


def test_only_the_other_cells_supply_the_two_axis_and_word_pens(tmp_path, monkeypatch):
    image = Image.new("L", (160, 100), 255)
    draw = ImageDraw.Draw(image)
    # Same letter height, independently known horizontal and vertical stem widths.
    for left, width in [(38, 3), (82, 9)]:
        draw.rectangle((left, 22, left+width-1, 56), fill=0)
        draw.rectangle((left+21, 22, left+21+width-1, 56), fill=0)
        draw.rectangle((left, 38, left+21+width-1, 38+width-1), fill=0)
    src = _make_bilevel_pdf(tmp_path/"stems.pdf", np.asarray(image), page_w=image.width, page_h=image.height)
    op = SimpleNamespace(page=1, rect=pdf.Rect(34, 18, 115, 61), value="HH", scope="word")
    measurements = []
    render = scan_synth.Renderer.render

    def capture(renderer, ch):
        m = renderer.metrics
        measurements.append((renderer.stroke, m.stroke_v, m.stroke_h, m.class_heights["cap"]))
        return render(renderer, ch)

    monkeypatch.setattr(scan_synth.Renderer, "render", capture)
    for index, remaining_pen in enumerate((9., 3.)):
        measurements.clear()
        with overlay.open_copy(src, tmp_path/f"redraw-{index}.pdf") as doc:
            scan_writer.edit_scan(doc, op, None, "HH", force_redraw=(index,))
        assert measurements and all(m == (remaining_pen, remaining_pen, remaining_pen, 35.) for m in measurements)


def test_vertical_hangul_uses_full_source_for_height(tmp_path, monkeypatch):
    word = "한국문서한국문서"
    image = Image.new("L", (180, 430), 255)
    draw = ImageDraw.Draw(image)
    face = ImageFont.truetype(str(Path(scan_synth.__file__).parent/"assets/fonts/NanumGothic-Regular.ttf"), 23)
    for i, ch in enumerate(word):
        draw.text((68, 40 + 36*i), ch, font=face, fill=0, anchor="ls")
    pixels = np.where(np.asarray(image) < 128, 0, 255).astype(np.uint8)
    y, x = np.where(pixels == 0)
    rect = pdf.Rect(x.min(), y.min(), x.max()+1, y.max()+1)
    src = _make_bilevel_pdf(tmp_path/"column.pdf", pixels, page_w=image.width, page_h=image.height)
    observations = []
    initialize = scan_synth.Renderer.__init__

    def capture(renderer, metrics, *, stroke, window, registration):
        observations.append((registration.own.copy(), metrics.class_heights["cjk"], metrics.baseline))
        initialize(renderer, metrics, stroke=stroke, window=window, registration=registration)

    monkeypatch.setattr(scan_synth.Renderer, "__init__", capture)
    for value, force in ((word[:1]+"법"+word[2:], ()), (word, (1,))):
        op = SimpleNamespace(page=1, rect=rect, value=value, scope="word")
        with overlay.open_copy(src, tmp_path/f"column-{len(force)}.pdf") as doc:
            result = scan_writer.edit_scan(doc, op, None, word, force_redraw=force)
            overlay.save_incremental(doc)
        if not force:
            source, height, baseline = observations[-1]
            observations.clear()
    assert result["rendered"] == ["국"] and result["rsr"]["glyph_rot"] == 90
    assert observations and height > 0
    for measured, measured_height, measured_baseline in observations:
        np.testing.assert_array_equal(measured, source)
        assert (measured_height, measured_baseline) == (height, baseline)


def test_blank_has_no_source_cell_to_redraw(tmp_path):
    src = tmp_path / "source.pdf"
    _source(src, "flate")
    op = SimpleNamespace(page=1, rect=pdf.Rect(730, 20, 810, 70), value="MILL", scope="word")
    with pdf.open(src) as doc:
        with pytest.raises(ScanRefusal) as exc:
            scan_writer.edit_scan(doc, op, None, "MILL", force_redraw=(0,))
        assert exc.value.detail["reason"] == "rsr_source_cell_unlocated"
        assert not doc.is_dirty


def test_redraw_uses_the_paper_gutter_inside_a_soft_join(tmp_path):
    src, dst = tmp_path/"soft.pdf", tmp_path/"saved.pdf"
    rect, letters, _ = _matched_fixture(src, "cour", "MIL", "flate", True)
    left, held = letters[:2]
    rows = np.flatnonzero((left > 200).any(axis=1) & (held > 200).any(axis=1))
    row = rows[len(rows)//2]
    with pdf.open(src) as doc:
        xref = doc[0].get_images()[0][0]
        raw = overlay.decode_pixels(doc, xref)
        a, b = np.flatnonzero(left[row] > 200)[-1], np.flatnonzero(held[row] > 200)[0]
        # A gray bridge joins both shoulders but leaves the half-contrast letters distinct.
        raw[row, a+1:b, 0] = 155
        overlay.reencode_in_place(doc, xref, raw)
        doc.saveIncr()
    op = SimpleNamespace(page=1, rect=rect, value="MIL", scope="word")
    with overlay.open_copy(src, dst) as doc:
        result = scan_writer.edit_scan(doc, op, None, "MIL", force_redraw=(1,))
        overlay.save_incremental(doc)
    x, y = result["scan_gate"][0].before.origin
    ink = result["rsr"]["source_ink"]
    h, w = ink.shape
    np.testing.assert_array_equal(ink, ((raw[..., 0] < 135) & (held > 0))[y:y+h, x:x+w])
    assert result["rsr"]["drawn_alpha"].any()
    with pdf.open(dst) as saved:
        assert "MIL" in saved[0].get_text().split()
