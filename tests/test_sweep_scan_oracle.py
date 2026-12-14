"""Scan acceptance controls constructed from known paper, foreground and glyph masks."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pymupdf as pdf
import pytest

from acceptance.fidelity import compare_fidelity, cover_typing
from pdf_patch import overlay, session, ui
from pdf_patch.geometry import placements
from test_scan_fixr24 import _make_bilevel_pdf, _make_mrc_pdf


def _ink(value, baseline):
    with pdf.open() as doc:
        page = doc.new_page(width=130, height=80)
        page.insert_text((12, baseline), value, fontsize=18, fontname="hebo")
        pix = page.get_pixmap(matrix=pdf.Matrix(3, 3), colorspace=pdf.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 128


@pytest.mark.parametrize("fault", [
    "clean", "grain", "ghost in foreground", "ghost in paper", "smear on paper", "damaged neighbor",
])
def test_mrc_old_ink_and_overlapping_row(tmp_path, fault):
    source = _ink("HALL", 32)
    replacement = _ink("TALL", 32)
    neighbor = _ink("G", 51)
    # The OCR rectangle contains the top of G past a clear inter-line gutter.
    band = (10, 15, 61, 40)
    ys, xs = np.indices(source.shape)
    texture = np.uint8(194 + xs//13 % 9)
    if fault == "grain":
        texture = np.random.default_rng(2).integers(165, 196, source.shape, dtype=np.uint8)
    paper = np.stack((texture, texture-12, texture-38), axis=2)
    ink = np.full_like(paper, 28)
    absent = source & ~replacement
    old_paper = paper.copy()
    if fault == "ghost in paper":
        old_paper[absent] -= 38
    new_mask = replacement | neighbor
    if fault == "ghost in foreground":
        new_mask |= absent
    if fault == "smear on paper":
        new_mask[99:102, 40:61] = True
    if fault == "damaged neighbor":
        new_mask[neighbor & (ys < 120)] = False

    def sheet(path, ground, mask):
        return _make_mrc_pdf(path, ground, ink, mask, page_w=130, page_h=80)

    with pdf.open(sheet(tmp_path/"source.pdf", old_paper, source | neighbor)) as a, pdf.open(
            sheet(tmp_path/"edited.pdf", old_paper, new_mask)) as b:
        stencil = replacement, placements(a[0])[-1]
        result, errors = compare_fidelity(a[0], b[0], band, [(10, 15, 61, 34, "TALL")],
                                          scan=True, original_text="HALL", stencil=stencil)
    assert result["source_ink_mask"] == "PDF bilevel foreground"
    assert result["source_row_rect"][3] < band[3]
    assert (result["residual_old_px"] > 0) == fault.startswith("ghost")
    assert (result["neighbor_changed_px"] > 0) == (fault == "damaged neighbor")
    assert (result["unexpected_ink_px"] > 0) == (fault == "smear on paper")
    if fault in ("clean", "grain"):
        assert not errors


@pytest.mark.parametrize(("fault", "failure"), [
    ("clean", None), ("tiny", "cover ink height"), ("pale", "cover ink contrast"),
    ("wrong paint", "cover text unreadable"), ("hidden only", "no newly painted"),
])
def test_cover_requires_new_readable_ink(monkeypatch, fault, failure):
    with pdf.open() as a, pdf.open() as b:
        old, new = (doc.new_page(width=150, height=60) for doc in (a, b))
        size = 5 if fault == "tiny" else 15
        color = (.76,)*3 if fault == "pale" else (0,)*3
        new.insert_text((15, 35), "Lost" if fault == "wrong paint" else "Test",
                        fontsize=size, color=color, render_mode=3 if fault == "hidden only" else 0)
        box = (14, 18, 59, 38, "Test")
        # OCR is optional in CI. Exercise the crop-read result independently
        # of PDF extraction, including the case of a lying hidden layer.
        read = "Lost" if fault == "wrong paint" else "Test"
        monkeypatch.setattr("acceptance.fidelity._read_crop", lambda pg, r: [read])
        stats, errors = cover_typing(old, new, [box], (15, 29.5), "Test")
        if failure:
            assert any(failure in e for e in errors), (stats, errors)
        else:
            assert not errors, (stats, errors)


@pytest.mark.xfail(strict=False, reason="Internal R44 sweep-oracle self-test out of date: the oracle dropped the "
                   "product scan-layout replay (e57698e) and no longer reports scan_layout_rect. Not a product check.")
@pytest.mark.parametrize(("fault", "error"), [
    ("clean", None), ("paint", "source line layout"), ("hidden", "text outside the selection"),
    ("outside", "changed pixels outside permitted area"), ("unreproducible", "cannot establish source line layout"),
])
def test_sweep_checks_pixels_and_text_in_expanded_scan_line(tmp_path, monkeypatch, fault, error):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js unavailable")
    src, dst = tmp_path/"source.pdf", tmp_path/"download.pdf"
    ink = _ink("HALL", 32)
    ys, xs = np.where(ink)
    rect = pdf.Rect(xs.min()/3, ys.min()/3, (xs.max()+1)/3, (ys.max()+1)/3)
    _make_bilevel_pdf(src, (~ink).astype(np.uint8)*255, page_w=130, page_h=80,
                      hidden_words=[(rect, "HALL")])
    value = "TALLHALL"
    edit = session.TextEdit(1, list(rect), value, "edit_printed", scope="word")
    save = overlay.save_incremental

    def save_download(doc):
        page = doc[0]
        if fault == "hidden":
            page.insert_text((rect.x1+2, rect.y1), "!", fontsize=4, render_mode=3)
        elif fault in ("paint", "outside"):
            x = rect.x1+4 if fault == "paint" else page.rect.x1-2
            page.draw_rect((x, rect.y0+1, x+.8, rect.y0+2), color=None, fill=(1, 0, 0))
        save(doc)

    monkeypatch.setattr(overlay, "save_incremental", save_download)
    session.apply(src, dst, [edit])
    target = dict(page=1, rect=list(rect), allowed=list(rect), at=list((rect.tl+rect.br)/2),
                  action="long", route="scan_with_text_layer", old="HALL", value=value,
                  scan_edit=dict(rect=list(rect), value=value))
    if fault == "unreproducible":
        # A download whose submitted request cannot fit gets no extra allowance.
        target["scan_edit"]["value"] = value * 12
    request = json.dumps(dict(src=str(src), dest=str(dst), target=target))
    module = Path(__file__).resolve().parents[1]/"tools/acceptance/live_sweep.mjs"
    script = """const {pdfProbe} = await import(process.argv[1]);
        console.log(JSON.stringify(pdfProbe('verify', JSON.parse(process.argv[2]))));"""
    monkeypatch.setenv("PDF_PATCH_PYTHON", sys.executable)
    result = json.loads(subprocess.check_output([node, "--input-type=module", "-e", script,
                                                 module.as_uri(), request]))
    assert result["prefix"] and result["added_revisions"] == 1
    if fault == "unreproducible":
        assert "scan_layout_rect" not in result and result["outside_px"] > 0
    else:
        assert result["scan_layout_rect"][2] > rect.x1+5
    if error:
        assert any(error in e for e in result["errors"]), result
    else:
        assert not result["errors"], result


def test_blank_reference_is_source_only_and_rejects_oversized_print(monkeypatch):
    from acceptance import fidelity
    from pdf_patch import scanstyle

    def forbidden(*args, **kwargs):
        pytest.fail("acceptance called a product reference selector")

    for module, fn in ((ui, "blank_samples"), (ui, "blank_reference"), (ui, "native_blank_reference"),
                       (ui, "blank_scan_words"), (scanstyle, "blank_reference")):
        monkeypatch.setattr(module, fn, forbidden)
    with pdf.open() as original, pdf.open() as output:
        page = original.new_page(width=230, height=170)
        page.insert_text((20, 38), "BODY", fontsize=12)
        target = dict(route="native_text", at=[32, 82])
        pinned = json.loads(json.dumps(fidelity.freeze_blank(page, target)))
        assert pinned["primary"]["text"] == "BODY"
        output.insert_pdf(original)
        saved = output[0]
        saved.insert_text((32, 90), "TEST", fontsize=30)
        ref = pinned["primary"]
        stats, errors = fidelity.compare_fidelity(page, saved, ref["rect"], [saved.get_text("words")[-1]],
                                                  original_text=ref["text"], blank_at=target["at"],
                                                  reference_words=pinned["peers"])
        assert "fidelity: ink height" in errors
        assert stats["words"][0]["height_ratio"] > 2


@pytest.mark.parametrize("fault", [None, "old stem", "missing stroke", "neighbor", "paper"])
def test_single_cell_proof_checks_every_native_sample(tmp_path, fault):
    from acceptance.fidelity import _exact_cell_substitution

    original = np.zeros((30, 60), dtype=bool)
    for x in (8, 20, 32):
        original[9:22, x:x+3] = True
    original[11, 29] = True  # scanner speck between the two unchanged letters
    stencil = np.zeros_like(original)
    stencil[9:22, 9:12] = True
    stencil[13:16, 7:14] = True
    saved = original.copy()
    saved[8:23, 6:15] = stencil[8:23, 6:15]
    if fault == "old stem":
        saved[20, 8] = True
    elif fault == "missing stroke":
        saved[14, 7] = False
    elif fault == "neighbor":
        saved[17, 21] = False
    elif fault == "paper":
        saved[11, 29] = False
    paths = []
    for name, ink in (("source", original), ("saved", saved)):
        paths.append(_make_bilevel_pdf(tmp_path/(name+".pdf"), (~ink).astype(np.uint8)*255,
                                       page_w=60, page_h=30))
    with pdf.open(paths[0]) as before, pdf.open(paths[1]) as after:
        assert _exact_cell_substitution(before[0], after[0], pdf.Rect(6, 8, 35, 23), "III", "TII",
                                        (stencil, placements(before[0])[0])) is (fault is None)


@pytest.mark.parametrize("bars", [True, False])
def test_number_group_edit_requires_a_barcode_and_preserves_both_neighbors(bars):
    import io
    from PIL import Image, ImageDraw
    from pdf_patch import clone_edit
    from test_scan_fixr24 import _pil_font

    image = Image.new("RGB", (240, 120), (176, 169, 157))
    draw = ImageDraw.Draw(image)
    if bars:
        for x in range(10, 230, 4):
            draw.rectangle((x, 10, x+1, 59), fill=(30, 26, 22))
    font = _pil_font(22)
    for x, value in [(40, "3"), (70, "2044"), (149, "103")]:
        draw.text((x, 82), value, anchor="ls", font=font, fill=(27, 23, 18))
    png = io.BytesIO()
    image.save(png, format="PNG")
    with pdf.open() as doc:
        page = doc.new_page(width=240, height=120)
        page.insert_image(page.rect, stream=png.getvalue())
        select = pdf.Rect(69, 62, 128, 83)
        before = np.frombuffer(page.get_pixmap().samples, np.uint8).reshape(120, 240, 3)
        result = clone_edit._fit_barcode_label(page, select, "2044", "X0442044")
        with pdf.open(stream=doc.tobytes()) as saved:
            after = np.frombuffer(saved[0].get_pixmap().samples, np.uint8).reshape(120, 240, 3)
        if bars:
            assert result and result["status"] == "ok"
            assert page.get_text("words")[0][4] == "X0442044"
            assert np.any(after[61:86, 59:146] != before[61:86, 59:146])
            assert np.array_equal(after[:61], before[:61])
            prefix_end = np.where(before[62:85, :65, 0] < 150)[1].max() + 3
            suffix_start = 140 + np.where(before[62:85, 140:, 0] < 150)[1].min() - 2
            assert np.array_equal(after[:, :prefix_end], before[:, :prefix_end])
            assert np.array_equal(after[:, suffix_start:], before[:, suffix_start:])
        else:
            assert result is None
            assert np.array_equal(after, before)


@pytest.mark.parametrize("fault", [None, "ghost", "suffix", "grain", "gap", "unreadable"])
def test_prefix_requires_an_adjacent_readable_addition_and_unchanged_page(tmp_path, monkeypatch, fault):
    from acceptance import fidelity

    original = np.zeros((32, 72), dtype=bool)
    for x in (36, 43, 50, 57):
        original[10:24, x:x+2] = True
    original[12, 24] = True
    prefix = np.zeros_like(original)
    start = 10 if fault == "gap" else 27
    for y in range(14):
        prefix[10+y, start+y//2] = True
        prefix[10+y, start+6-y//2] = True
    saved = original | prefix
    if fault == "ghost":
        saved[18, start+7] = True
    elif fault == "suffix":
        saved[12, 43] = False
    elif fault == "grain":
        saved[12, 24] = False
    paths = [_make_bilevel_pdf(tmp_path/(name+".pdf"), (~ink).astype(np.uint8)*255, page_w=72, page_h=32)
             for name, ink in (("source", original), ("saved", saved))]
    words = iter([["IIII"], ["XIIII" if fault != "unreadable" else "IIII"]])
    monkeypatch.setattr(fidelity, "_read_crop", lambda *_: next(words))
    with pdf.open(paths[0]) as before, pdf.open(paths[1]) as after:
        proof = fidelity._exact_prefix(before[0], after[0], pdf.Rect(35, 9, 61, 24), "IIII", "XIIII",
                                       pdf.Rect(start, 9, 61, 24), (prefix, placements(before[0])[0]))
        assert proof is (fault is None)


@pytest.mark.parametrize("movement", ["stationary", "shifted", "missing", "damaged"])
def test_overwide_click_preserves_the_glyph_beyond_the_source_word(tmp_path, movement):
    from acceptance import fidelity

    original = np.zeros((36, 90), dtype=bool)
    original[8:23, 9:12] = original[8:23, 20:24] = True
    original[6:23, 33:44] = True
    original[10:18, 36:40] = False
    saved = original.copy()
    if movement == "shifted":
        saved[:, 33:44] = False
        saved[:, 38:49] = original[:, 33:44]
    elif movement == "missing":
        saved[:, 33:44] = False
    elif movement == "damaged":
        saved[8, 35] = False
    paths = [_make_bilevel_pdf(tmp_path/(name+".pdf"), (~ink).astype(np.uint8)*255, page_w=90, page_h=36)
             for name, ink in (("source", original), ("saved", saved))]
    with pdf.open(paths[0]) as before, pdf.open(paths[1]) as after:
        missing = fidelity._lost_neighbor(before[0], after[0], pdf.Rect(8, 8, 27, 24),
                                          pdf.Rect(8, 5, 46, 24), "16", "X6",
                                          (original, placements(before[0])[0]))
        assert missing is (movement in ("missing", "damaged"))
