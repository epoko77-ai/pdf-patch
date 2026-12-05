"""Tests for scanned printed-content editing (clone_edit.py) and patent guardrails."""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import cli, clone_edit, ocr, overlay
from pdf_patch.clone_edit import edit_printed
from pdf_patch.geometry import placements, rect_to_displayed

ROOT = Path(__file__).resolve().parents[1]


def _word_rect(page: pymupdf.Page, text: str) -> pymupdf.Rect:
    matches = [w for w in page.get_text("words") if w[4] == text]
    assert matches, f"word {text!r} not found on page"
    return pymupdf.Rect(matches[0][:4])


def _render_displayed(path: Path | str, page_no: int = 0, zoom: float = 2.0) -> np.ndarray:
    with pymupdf.open(path) as doc:
        pix = doc[page_no].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).astype(np.int16)


def _assert_edit_invariants(
    src: Path,
    dst: Path,
    rect: pymupdf.Rect,
    old_text: str,
    new_text: str,
    *,
    lossless: bool = False,
    page_no: int = 0,
) -> None:
    # Mandatory incremental save: original file bytes must be an exact prefix.
    orig_bytes = src.read_bytes()
    out_bytes = dst.read_bytes()
    assert out_bytes.startswith(orig_bytes), "output must preserve original revision as byte prefix"

    with pymupdf.open(src) as doc_a, pymupdf.open(dst) as doc_b:
        pa, pb = doc_a[page_no], doc_b[page_no]

        # Mandatory provenance log in XMP; only metadata tags (no old/new strings stored).
        xmp = doc_b.get_xml_metadata() or ""
        assert "<pdfpatch:mode>edit-printed</pdfpatch:mode>" in xmp
        xml_start = xmp.find("<x:xmpmeta")
        xml_end = xmp.rfind("</x:xmpmeta>")
        assert xml_start >= 0 and xml_end > xml_start
        root = ET.fromstring(xmp[xml_start:xml_end + len("</x:xmpmeta>")])
        ns = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "p": "urn:pdf-patch:ns:1.0"}
        items = root.findall(".//p:Log/rdf:Seq/rdf:li", ns)
        assert items, "missing pdfpatch:Log entry in XMP"
        allowed_tags = {f"{{urn:pdf-patch:ns:1.0}}{t}" for t in ("when", "page", "rect", "mode", "tool")}
        assert any(li.findtext("p:mode", "", ns) == "edit-printed" for li in items)
        for li in items:
            assert {child.tag for child in li} <= allowed_tags

        # New text searchable inside edited region; old text gone inside edited region.
        new_hits = [r for r in pb.search_for(new_text) if (r & (rect + (-2, -2, 2, 2))).get_area() > 0]
        assert new_hits, f"expected {new_text!r} to be searchable in {rect}"
        old_hits = [r for r in pb.search_for(old_text) if (r & rect).get_area() > 0.3 * rect.get_area()]
        assert not old_hits, f"old text {old_text!r} remained searchable in {rect}"

        # Visual identity outside the selected region.
        zoom = 2.0
        before = _render_displayed(src, page_no, zoom)
        after = _render_displayed(dst, page_no, zoom)
        diff = np.abs(after - before)

        r_disp = rect_to_displayed(pa, rect)
        # Allow a 16-px JPEG MCU collar (~4 pt at 300 dpi) for lossy DCT re-encode; tighter for lossless.
        pad_pt = 1.0 if lossless else 4.5
        rm = ((r_disp + (-pad_pt, -pad_pt, pad_pt, pad_pt)) * zoom).irect
        y0, y1 = max(0, rm.y0), min(diff.shape[0], rm.y1)
        x0, x1 = max(0, rm.x0), min(diff.shape[1], rm.x1)
        assert diff[y0:y1, x0:x1].max() > 80, "expected visible pixel change inside edited region"

        outside = diff.copy()
        outside[y0:y1, x0:x1] = 0
        limit = 0 if lossless else 6
        assert int(outside.max()) <= limit, f"unexpected pixel diff {outside.max()} outside {rect}"

        # For lossless single-image scans, also verify raw decoded pixels outside pixel_rect are exact.
        if lossless:
            pl_a = placements(pa)[-1]
            pl_b = placements(pb)[-1]
            px_a = overlay.decode_pixels(doc_a, pl_a.xref)
            px_b = overlay.decode_pixels(doc_b, pl_b.xref)
            pr = pl_a.pixel_rect_for(rect)
            mask = np.ones(px_a.shape[:2], dtype=bool)
            mask[pr.y0:pr.y1, pr.x0:pr.x1] = False
            np.testing.assert_array_equal(px_b[mask], px_a[mask])


def _font_file_streams(doc: pymupdf.Document) -> dict[int, tuple[str, str]]:
    """Return {descriptor_xref: (key, font_name)} for every FontFile* reference in ``doc``."""
    out: dict[int, tuple[str, str]] = {}
    for x in range(1, doc.xref_length()):
        for key in ("FontFile", "FontFile2", "FontFile3"):
            t, _ = doc.xref_get_key(x, key)
            if t != "null":
                _, fn = doc.xref_get_key(x, "FontName")
                out[x] = (key, fn)
    return out


# ------------------------------------------------------------------ core cloning on scans
@pytest.mark.parametrize(
    "variant,old_word,new_word,lossless",
    [
        ("syn01-jpeg-gray-ocr", "2026.", "2028.", False),
        ("syn01-jpeg-gray-ocr", "1,200", "1,850", False),
        ("syn01-jpeg-gray-ocr", "42,000,000", "48,500,000", False),
        ("syn04-ccitt-ocr", "1,200", "1,850", True),
        ("syn08-rotmatrix-ocr", "1,200", "1,850", False),
        ("syn14-mrc", "1,200", "1,850", True),
    ],
)
def test_clone_date_and_amount_on_ocr_scans(scans_dir, tmp_path, variant, old_word, new_word, lossless):
    src = scans_dir / f"{variant}.pdf"
    dst = tmp_path / f"{variant}_edited.pdf"
    with pymupdf.open(src) as doc:
        rect = _word_rect(doc[0], old_word)
    rep = edit_printed(str(src), str(dst), 1, rect, new_word)

    assert rep["mode"] == "edit-printed"
    assert rep["text_source"] == "text_layer"
    assert rep["cloned"] == list(new_word)
    assert rep["rendered"] == []
    assert rep["cloned_count"] == len(new_word)
    assert rep["rendered_count"] == 0
    assert rep["overflow"] is False
    _assert_edit_invariants(src, dst, rect, old_word, new_word, lossless=lossless)


def test_corpus_syn01_disk_file(tmp_path):
    src = ROOT / "corpus" / "synthetic" / "syn01-jpeg-gray-ocr.pdf"
    if not src.is_file():
        pytest.skip("corpus/synthetic/syn01-jpeg-gray-ocr.pdf not present")
    dst = tmp_path / "syn01_disk_edited.pdf"
    with pymupdf.open(src) as doc:
        rect = _word_rect(doc[0], "1,200")
    rep = edit_printed(str(src), str(dst), 1, rect, "1,850")
    assert rep["cloned"] == ["1", ",", "8", "5", "0"]
    assert rep["rendered"] == []
    _assert_edit_invariants(src, dst, rect, "1,200", "1,850", lossless=False)


# ------------------------------------------------------------------ fallback rendering & ±10% height
def test_missing_chars_fallback_to_matched_font(forms_dir, scans_dir, tmp_path):
    # On form04, '2','0','2','년' exist at 10.5pt; '5' does not appear anywhere on the page.
    src_form = forms_dir / "form04-scan-jpeg300-ocr.pdf"
    dst_form = tmp_path / "form04_2025.pdf"
    with pymupdf.open(src_form) as doc:
        rect = _word_rect(doc[0], "2026년")
    rep = edit_printed(str(src_form), str(dst_form), 1, rect, "2025년")
    assert rep["cloned"] == ["2", "0", "2", "년"]
    assert rep["rendered"] == ["5"]
    assert rep["fallback_font"] is not None
    # Every cloned source must come from the 10.5pt line, NOT the 18pt title at y < 110.
    for entry in rep["characters"]:
        if entry["source"] == "cloned":
            assert entry["source_bbox"][1] > 300.0
    _assert_edit_invariants(src_form, dst_form, rect, "2026년", "2025년", lossless=False)

    # On syn01, 'X' is missing so '2','0','2','.' clone while 'X' falls back to rendered.
    src_syn = scans_dir / "syn01-jpeg-gray-ocr.pdf"
    dst_syn = tmp_path / "syn01_202X.pdf"
    with pymupdf.open(src_syn) as doc:
        rect2 = _word_rect(doc[0], "2026.")
    rep2 = edit_printed(str(src_syn), str(dst_syn), 1, rect2, "202X.")
    assert rep2["cloned"] == ["2", "0", "2", "."]
    assert rep2["rendered"] == ["X"]
    assert rep2["fallback_font"] is not None
    _assert_edit_invariants(src_syn, dst_syn, rect2, "2026.", "202X.", lossless=False)


def test_height_tolerance_and_nearest_selection(tmp_path, korean_font):
    """Source candidates outside ±10% height must be rejected; among valid ones, nearest wins."""
    dpi = 300
    w_pt, h_pt = 400.0, 260.0
    W, H = round(w_pt * dpi / 72), round(h_pt * dpi / 72)
    img = Image.new("L", (W, H), 245)
    draw = ImageDraw.Draw(img)
    f_small = ImageFont.truetype(korean_font, 44)  # ~10.6 pt
    f_big = ImageFont.truetype(korean_font, 92)  # ~22 pt (+109% -> must be rejected!)

    placed: list[tuple[str, tuple[int, int, int, int]]] = []
    for text, pos, fnt in [
        ("2024", (120, 420), f_small),
        ("7", (120, 120), f_big),        # big '7' — must NOT be cloned into small "2024"
        ("5", (520, 420), f_small),      # closer small '5'
        ("5", (1200, 420), f_small),     # farther small '5'
    ]:
        bb = draw.textbbox(pos, text, font=fnt)
        draw.text(pos, text, font=fnt, fill=25)
        placed.append((text, bb))

    src = tmp_path / "sizes.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=w_pt, height=h_pt)
        xobj = overlay.make_image_xobject(doc, np.asarray(img)[..., None], colorspace="/DeviceGray", encoding="flate")
        overlay.place_image(doc, page, xobj, pymupdf.Matrix(w_pt, 0, 0, h_pt, 0, 0))
        k = 72.0 / dpi
        for text, bb in placed:
            overlay.insert_hidden_text(page, pymupdf.Rect(bb[0] * k, bb[1] * k, bb[2] * k, bb[3] * k), text)
        doc.save(src)

    target_bb = placed[0][1]
    k = 72.0 / dpi
    rect = pymupdf.Rect(target_bb[0] * k - 1, target_bb[1] * k - 1, target_bb[2] * k + 1, target_bb[3] * k + 1)

    # 1) "2024" -> "2027": '7' only exists at +109% height -> must fall back to rendered!
    dst_big = tmp_path / "out_2027.pdf"
    rep_big = edit_printed(str(src), str(dst_big), 1, rect, "2027")
    assert rep_big["cloned"] == ["2", "0", "2"]
    assert rep_big["rendered"] == ["7"]

    # 2) "2024" -> "2025": two valid '5's exist -> must pick the nearer one (x ≈ 125 pt, not 288 pt)!
    dst_near = tmp_path / "out_2025.pdf"
    rep_near = edit_printed(str(src), str(dst_near), 1, rect, "2025")
    assert rep_near["cloned"] == ["2", "0", "2", "5"]
    assert rep_near["rendered"] == []
    five_info = rep_near["characters"][3]
    assert five_info["source"] == "cloned"
    assert five_info["source_bbox"][0] < 180.0  # chose the closer '5' at x=520px (~125pt), not x=1200px (~288pt)


# ------------------------------------------------------------------ patent guardrails
def test_patent_guardrails_no_synthesized_font_or_glyph_library(scans_dir, forms_dir, tmp_path):
    """Guardrail verification (docs/PATENT-NOTES.md):
    - No Type3 or document-derived font program / outline stream is created.
    - Only standard hidden-text fonts (Helvetica / Droid Sans Fallback) may appear in new FontFile streams.
    - Original PDF fonts remain completely untouched.
    - No embedded files / glyph libraries are saved.
    - clone_edit does not import fontTools or build outlines.
    """
    assert "fontTools" not in clone_edit.__dict__

    cases = [
        (scans_dir / "syn01-jpeg-gray-ocr.pdf", "2026.", "2028.", {"/Helvetica"}),
        (
            forms_dir / "form04-scan-jpeg300-ocr.pdf",
            "2026년",
            "2025년",
            {"/Droid Sans Fallback Regular", "/Droid#20Sans#20Fallback#20Regular"},
        ),
    ]
    for idx, (src, old_w, new_w, allowed_names) in enumerate(cases):
        dst = tmp_path / f"guardrail_{idx}.pdf"
        with pymupdf.open(src) as orig:
            rect = _word_rect(orig[0], old_w)
            orig_ff = _font_file_streams(orig)
            orig_fonts = orig[0].get_fonts(full=True)
            orig_font_objs = {f[0]: (orig.xref_object(f[0]), orig.extract_font(f[0])[3]) for f in orig_fonts}
            orig_emb = orig.embfile_count()

        rep = edit_printed(str(src), str(dst), 1, rect, new_w)
        assert rep["mode"] == "edit-printed"
        assert dst.read_bytes().startswith(src.read_bytes())

        with pymupdf.open(dst) as edited:
            # 1. No Type3 fonts created anywhere.
            for f in edited[0].get_fonts(full=True):
                assert f[2] != "Type3", f"unexpected Type3 font created: {f}"

            # 2. Only allowed standard hidden-text FontFile streams may be added.
            after_ff = _font_file_streams(edited)
            new_ff = {k: v for k, v in after_ff.items() if k not in orig_ff}
            for desc_xref, (key, fname) in new_ff.items():
                assert fname in allowed_names, f"unexpected new {key} stream for {fname!r} (xref {desc_xref})"

            # 3. Original fonts untouched.
            for fxref, (obj_str, fbuf) in orig_font_objs.items():
                assert edited.xref_object(fxref) == obj_str
                assert edited.extract_font(fxref)[3] == fbuf

            # 4. No embedded glyph library / attachments.
            assert edited.embfile_count() == orig_emb

            # 5. Mandatory XMP provenance log.
            xmp = edited.get_xml_metadata() or ""
            assert "<pdfpatch:mode>edit-printed</pdfpatch:mode>" in xmp


# ------------------------------------------------------------------ rotations, OCR, length changes, shared images
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotated_scanned_forms(forms_dir, tmp_path, rotation):
    name = f"form04-rot{rotation}-scan-jpeg300-ocr.pdf" if rotation else "form04-scan-jpeg300-ocr.pdf"
    src = forms_dir / name
    dst = tmp_path / f"rot{rotation}_out.pdf"
    with pymupdf.open(src) as doc:
        assert doc[0].rotation == rotation
        rect = _word_rect(doc[0], "2026년")
    rep = edit_printed(str(src), str(dst), 1, rect, "2025년")
    assert rep["cloned"] == ["2", "0", "2", "년"]
    assert rep["rendered"] == ["5"]
    _assert_edit_invariants(src, dst, rect, "2026년", "2025년", lossless=False)


def test_image_only_scan_ocr_and_no_ocr_fallback(scans_dir, tmp_path):
    src = scans_dir / "syn05-mask-noocr.pdf"
    # Known location of "1,200" on synthetic layout (same layout as syn01/syn04).
    rect = pymupdf.Rect(209.0, 294.5, 238.5, 307.0)

    # Without OCR: falls back cleanly to rendered font, lossless outside rect.
    dst_no = tmp_path / "mask_no_ocr.pdf"
    rep_no = edit_printed(str(src), str(dst_no), 1, rect, "1,850", ocr=False)
    assert rep_no["text_source"] == "none"
    assert rep_no["cloned"] == []
    assert rep_no["rendered"] == ["1", ",", "8", "5", "0"]
    _assert_edit_invariants(src, dst_no, rect, "1,200", "1,850", lossless=True)

    # With local offline OCR (when models are installed): clones digits from the same page.
    if ocr.available():
        dst_ocr = tmp_path / "mask_with_ocr.pdf"
        rep_ocr = edit_printed(str(src), str(dst_ocr), 1, rect, "1,850", ocr=True)
        assert rep_ocr["text_source"] == "ocr"
        assert rep_ocr["cloned_count"] >= 4
        _assert_edit_invariants(src, dst_ocr, rect, "1,200", "1,850", lossless=True)


def test_length_change_and_overflow_stay_strictly_inside_rect(scans_dir, tmp_path):
    src = scans_dir / "syn04-ccitt-ocr.pdf"
    with pymupdf.open(src) as doc:
        r_47 = _word_rect(doc[0], "47")

    # Wider rect: "47" -> "128" fits without overflow.
    dst_fit = tmp_path / "fit_128.pdf"
    wider = r_47 + (-14, 0, 0, 0)
    rep_fit = edit_printed(str(src), str(dst_fit), 1, wider, "128")
    assert rep_fit["overflow"] is False
    assert rep_fit["cloned"] == ["1", "2", "8"]
    _assert_edit_invariants(src, dst_fit, wider, "47", "128", lossless=True)

    # Tight rect: "47" -> "12345" overflows and scales horizontally without writing outside rect.
    dst_ovf = tmp_path / "ovf_12345.pdf"
    rep_ovf = edit_printed(str(src), str(dst_ovf), 1, r_47, "12345")
    assert rep_ovf["overflow"] is True
    assert rep_ovf["extra_width_pt"] > 0
    _assert_edit_invariants(src, dst_ovf, r_47, "47", "12345", lossless=True)


def test_shared_image_only_edits_selected_page(scans_dir, tmp_path):
    """Editing page 1 of a 2-page PDF sharing one image XObject must leave page 2 identical."""
    base = scans_dir / "syn04-ccitt-ocr.pdf"
    shared = tmp_path / "shared_2p.pdf"
    with pymupdf.open(base) as orig:
        rect = _word_rect(orig[0], "1,200")
        p0 = orig[0]
        # Duplicate page 0 sharing the exact same image XObject xref.
        im_xref = placements(p0)[-1].xref
        w_pt, h_pt = p0.rect.width, p0.rect.height
        p1 = orig.new_page(width=w_pt, height=h_pt)
        overlay.place_image(orig, p1, im_xref, pymupdf.Matrix(w_pt, 0, 0, h_pt, 0, 0))
        orig.save(shared)

    dst = tmp_path / "shared_edited.pdf"
    edit_printed(str(shared), str(dst), 1, rect, "1,850")
    assert dst.read_bytes().startswith(shared.read_bytes())
    # Page 1 edited; page 2 byte-for-byte visually identical.
    p2_before = _render_displayed(shared, 1, 2.0)
    p2_after = _render_displayed(dst, 1, 2.0)
    np.testing.assert_array_equal(p2_after, p2_before)


def test_rejects_native_text_and_invalid_inputs(scans_dir, tmp_path):
    nat = scans_dir / "syn11-native.pdf"
    dst = tmp_path / "nope.pdf"
    with pymupdf.open(nat) as doc:
        rect = _word_rect(doc[0], "1,200")
    with pytest.raises(ValueError, match="native visible text"):
        edit_printed(str(nat), str(dst), 1, rect, "1,850")
    assert not dst.exists()

    scan = scans_dir / "syn04-ccitt-ocr.pdf"
    with pytest.raises(ValueError, match="in place"):
        edit_printed(str(scan), str(scan), 1, rect, "1,850")
    with pytest.raises(ValueError, match="single line"):
        edit_printed(str(scan), str(dst), 1, rect, "12\n34")
    with pytest.raises(ValueError, match="page number"):
        edit_printed(str(scan), str(dst), 9, rect, "1,850")
    with pytest.raises(ValueError, match="nonempty"):
        edit_printed(str(scan), str(dst), 1, (10, 10, 10, 20), "1,850")


# ------------------------------------------------------------------ CLI subcommand
def test_cli_edit_printed_subcommand(scans_dir, tmp_path, capsys):
    src = scans_dir / "syn01-jpeg-gray-ocr.pdf"
    dst = tmp_path / "cli_out.pdf"
    with pymupdf.open(src) as doc:
        rect = _word_rect(doc[0], "2026.")

    rc = cli.main([
        "edit-printed", str(src),
        "--page", "1",
        "--rect", str(rect.x0), str(rect.y0), str(rect.x1), str(rect.y1),
        "--text", "2028.",
        "-o", str(dst),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["mode"] == "edit-printed"
    assert report["cloned"] == ["2", "0", "2", "8", "."]
    assert report["rendered"] == []
    _assert_edit_invariants(src, dst, rect, "2026.", "2028.", lossless=False)

    # Native text returns exit code 1 with error on stderr.
    nat = scans_dir / "syn11-native.pdf"
    dst2 = tmp_path / "cli_nat.pdf"
    rc2 = cli.main([
        "edit-printed", str(nat),
        "--page", "1",
        "--rect", str(rect.x0), str(rect.y0), str(rect.x1), str(rect.y1),
        "--text", "2028.",
        "-o", str(dst2),
    ])
    assert rc2 == 1
    assert "native visible text" in capsys.readouterr().err
    assert not dst2.exists()


def test_color_matting_preserves_target_paper_tone(tmp_path, korean_font):
    """Cloning a glyph from bright white paper onto warm tinted paper must matte onto the
    erased target paper tone rather than pasting a bright white box."""
    dpi = 300
    w_pt, h_pt = 360.0, 200.0
    W, H = round(w_pt * dpi / 72), round(h_pt * dpi / 72)
    arr = np.empty((H, W, 3), dtype=np.uint8)
    # Left half: cool bright paper; right half: warm cream paper.
    arr[:, : W // 2] = (248, 248, 250)
    arr[:, W // 2 :] = (232, 214, 184)
    im = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(im)
    fnt = ImageFont.truetype(korean_font, 46)
    ink_col = (28, 32, 48)
    bb_src = draw.textbbox((140, 320), "5", font=fnt)
    draw.text((140, 320), "5", font=fnt, fill=ink_col)
    bb_dst = draw.textbbox((920, 320), "2024", font=fnt)
    draw.text((920, 320), "2024", font=fnt, fill=ink_col)

    src = tmp_path / "twotone.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=w_pt, height=h_pt)
        xobj = overlay.make_image_xobject(doc, np.asarray(im), colorspace="/DeviceRGB", encoding="flate")
        overlay.place_image(doc, page, xobj, pymupdf.Matrix(w_pt, 0, 0, h_pt, 0, 0))
        k = 72.0 / dpi
        overlay.insert_hidden_text(page, pymupdf.Rect(bb_src[0] * k, bb_src[1] * k, bb_src[2] * k, bb_src[3] * k), "5")
        overlay.insert_hidden_text(page, pymupdf.Rect(bb_dst[0] * k, bb_dst[1] * k, bb_dst[2] * k, bb_dst[3] * k), "2024")
        doc.save(src)

    k = 72.0 / dpi
    rect = pymupdf.Rect(bb_dst[0] * k - 2, bb_dst[1] * k - 2, bb_dst[2] * k + 2, bb_dst[3] * k + 2)
    dst = tmp_path / "twotone_edited.pdf"
    rep = edit_printed(str(src), str(dst), 1, rect, "2025")
    assert rep["cloned"] == ["2", "0", "2", "5"]
    assert rep["rendered"] == []
    _assert_edit_invariants(src, dst, rect, "2024", "2025", lossless=True)

    # Check the paper pixels inside the pasted '5' slot retained the warm cream background (232, 214, 184),
    # NOT the cool bright source paper (248, 248, 250).
    with pymupdf.open(dst) as doc:
        px = overlay.decode_pixels(doc, placements(doc[0])[-1].xref)
    pr = placements(pymupdf.open(dst)[0])[-1].pixel_rect_for(rect)
    roi = px[pr.y0:pr.y1, pr.x0:pr.x1]
    # Bright (non-ink) pixels in the edited region should sit near (232, 214, 184) with B < 195.
    bright = roi.mean(axis=2) > 180
    assert bright.sum() > 200
    assert float(np.median(roi[bright][:, 2])) < 195.0, "pasted glyph brought source white box instead of matting!"


def test_erase_only_empty_text(scans_dir, tmp_path):
    """Passing empty text erases the region, removes old hidden text, and still logs edit-printed."""
    src = scans_dir / "syn04-ccitt-ocr.pdf"
    dst = tmp_path / "erased_only.pdf"
    with pymupdf.open(src) as doc:
        rect = _word_rect(doc[0], "1,200")
    rep = edit_printed(str(src), str(dst), 1, rect, "")
    assert rep["mode"] == "edit-printed"
    assert rep["cloned"] == [] and rep["rendered"] == []
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        assert not [r for r in doc[0].search_for("1,200") if (r & rect).get_area() > 0]
        assert "<pdfpatch:mode>edit-printed</pdfpatch:mode>" in (doc.get_xml_metadata() or "")


# ------------------------------------------------------------------ Bug A: fallback font chain (Hanja / symbols)
@pytest.mark.parametrize("font_class", ["serif", "sans"])
def test_fallback_chain_renders_hanja_and_symbols_without_notdef(tmp_path, font_class):
    """Rendered fallback in edit-printed must walk fonts.py's fallback chain with per-run faces
    so Hanja ('金') and symbols ('㎡') never draw .notdef from the primary face."""
    from pdf_patch import fonts

    dpi = 300
    w_pt, h_pt = 360.0, 220.0
    W, H = round(w_pt * dpi / 72), round(h_pt * dpi / 72)
    im = Image.new("L", (W, H), 248)
    draw = ImageDraw.Draw(im)
    chain = fonts.resolve("", font_class)
    primary_fnt = ImageFont.truetype(fonts._source(chain.primary), 48)
    # Put '8','4','.','9' and '철','수' on the page, leaving '5', '金', '㎡' uncloned.
    bb_area = draw.textbbox((120, 200), "84.90m2", font=primary_fnt)
    draw.text((120, 200), "84.90m2", font=primary_fnt, fill=20)
    bb_name = draw.textbbox((120, 440), "박철수", font=primary_fnt)
    draw.text((120, 440), "박철수", font=primary_fnt, fill=20)

    src = tmp_path / f"hanja_sym_{font_class}.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=w_pt, height=h_pt)
        xobj = overlay.make_image_xobject(doc, np.asarray(im)[..., None], colorspace="/DeviceGray", encoding="flate")
        overlay.place_image(doc, page, xobj, pymupdf.Matrix(w_pt, 0, 0, h_pt, 0, 0))
        k = 72.0 / dpi
        for text, bb in (("84.90m2", bb_area), ("박철수", bb_name)):
            overlay.insert_hidden_text(page, pymupdf.Rect(bb[0] * k, bb[1] * k, bb[2] * k, bb[3] * k), text)
        doc.save(src)

    k = 72.0 / dpi
    rect_area = pymupdf.Rect(bb_area[0] * k - 2, bb_area[1] * k - 2, bb_area[2] * k + 14, bb_area[3] * k + 2)
    rect_name = pymupdf.Rect(bb_name[0] * k - 2, bb_name[1] * k - 2, bb_name[2] * k + 14, bb_name[3] * k + 2)

    # 1) Mixed per-run fallback: '8','4','.','9' cloned; '5' rendered via primary; '㎡' via fallback face.
    dst_area = tmp_path / f"out_sqm_{font_class}.pdf"
    rep_area = edit_printed(str(src), str(dst_area), 1, rect_area, "84.95㎡", font_class=font_class)
    assert rep_area["cloned"] == ["8", "4", ".", "9"]
    assert rep_area["rendered"] == ["5", "㎡"]
    by_ch_area = {c["char"]: c for c in rep_area["characters"] if c["source"] == "rendered"}
    expected_primary = "tiro" if font_class == "serif" else "helv"
    expected_sqm_face = Path(chain.runs("㎡")[0].path).name
    assert by_ch_area["5"]["font"] == expected_primary
    assert by_ch_area["㎡"]["font"] == expected_sqm_face
    assert expected_sqm_face != expected_primary
    _assert_edit_invariants(src, dst_area, rect_area, "84.90m2", "84.95㎡", lossless=True)

    # 2) Hanja + symbol combined fallback ('金 ㎡') rendered via fallback face and NOT .notdef.
    dst_hanja = tmp_path / f"out_hanja_{font_class}.pdf"
    rep_hanja = edit_printed(str(src), str(dst_hanja), 1, rect_name, "金 ㎡", font_class=font_class)
    assert rep_hanja["cloned"] == []
    assert rep_hanja["rendered"] == ["金", "㎡"]
    by_ch_hanja = {c["char"]: c for c in rep_hanja["characters"] if c["source"] == "rendered"}
    expected_hanja_face = Path(chain.runs("金")[0].path).name
    assert by_ch_hanja["金"]["font"] == expected_hanja_face
    assert by_ch_hanja["㎡"]["font"] == expected_sqm_face
    assert expected_hanja_face != expected_primary
    _assert_edit_invariants(src, dst_hanja, rect_name, "박철수", "金 ㎡", lossless=True)

    # Verify the rendered ink for '金' and '㎡' matches the real fallback glyph, not primary .notdef.
    def _tight_norm(mask: np.ndarray, size: int = 32) -> np.ndarray:
        ys, xs = np.nonzero(mask)
        assert ys.size > 10
        crop = Image.fromarray((mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255))
        return np.asarray(crop.resize((size, size), Image.Resampling.BILINEAR)) > 96

    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.count_nonzero(a & b)) / float(max(1, np.count_nonzero(a | b)))

    for dst_path, rect, ch, side in (
        (dst_hanja, rect_name, "金", "left"),
        (dst_hanja, rect_name, "㎡", "right"),
        (dst_area, rect_area, "㎡", "right"),
    ):
        with pymupdf.open(dst_path) as doc:
            pl = placements(doc[0])[-1]
            px = overlay.decode_pixels(doc, pl.xref)[..., 0]
            pr = pl.pixel_rect_for(rect)
            roi = px[pr.y0:pr.y1, pr.x0:pr.x1] < 160
        # Isolate the left ('金') or right ('㎡') glyph in the edited region.
        xs_all = np.nonzero(roi.any(axis=0))[0]
        assert xs_all.size > 0
        splits = np.where(np.diff(xs_all) >= 4)[0] + 1
        groups = np.split(xs_all, splits)
        glyph_cols = groups[0] if side == "left" else groups[-1]
        actual_norm = _tight_norm(roi[:, glyph_cols[0]:glyph_cols[-1] + 1])

        run = chain.runs(ch)[0]
        real_font = ImageFont.truetype(fonts._source(run.path), 48)
        ref_im = Image.new("L", (128, 128), 0)
        ImageDraw.Draw(ref_im).text((32, 84), ch, font=real_font, fill=255, anchor="ls")
        ref_norm = _tight_norm(np.asarray(ref_im) > 96)

        notdef_im = Image.new("L", (128, 128), 0)
        ImageDraw.Draw(notdef_im).text((32, 84), ch, font=primary_fnt, fill=255, anchor="ls")
        notdef_arr = np.asarray(notdef_im) > 96
        iou_real = _iou(actual_norm, ref_norm)
        iou_notdef = _iou(actual_norm, _tight_norm(notdef_arr)) if notdef_arr.sum() > 10 else 0.0
        assert iou_real > max(0.55, iou_notdef + 0.15), (
            f"{ch} ({font_class}): real IoU={iou_real:.3f}, primary .notdef IoU={iou_notdef:.3f}"
        )

    # 3) Unsupported codepoint must fail cleanly without creating dst.
    dst_bad = tmp_path / f"bad_unicode_{font_class}.pdf"
    with pytest.raises(ValueError, match="U\\+10FFFF"):
        edit_printed(str(src), str(dst_bad), 1, rect_name, "金\U0010ffff", font_class=font_class)
    assert not dst_bad.exists()


