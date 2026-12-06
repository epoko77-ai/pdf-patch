"""The new word chooses its stock bank, including in the forced-cell writer."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pymupdf as pdf
import pytest
from PIL import Image, ImageDraw

from pdf_patch import overlay, scan_synth as synth, scan_writer
from pdf_patch.scan_types import LineMetrics, ScanRefusal


def _label(path, word, *, donor=False):
    image = Image.new("L", (520, 105), 249)
    face = synth._pil("NanumGothic-Regular.ttf", 28)
    pen = ImageDraw.Draw(image)
    words = []
    labels = [(18,word), (185,"문서"), (310,"대한")]
    if donor:
        labels.append((420,"5"))
    for x, text in labels:
        pen.text((x,66), text, font=face, anchor="ls", fill=18)
        words.append((text,pdf.Rect(pen.textbbox((x,66),text,font=face,anchor="ls"))))
    with pdf.open() as doc:
        page = doc.new_page(width=image.width, height=image.height)
        pix = pdf.Pixmap(pdf.csGRAY,image.width,image.height,np.asarray(image).tobytes(),False)
        page.insert_image(page.rect,pixmap=pix)
        for text, rect in words:
            overlay.insert_hidden_text(page,rect,text)
        doc.save(path)
    return words[0][1]


@pytest.mark.parametrize(("old","new","index","korean"), [
    ("한국문","한5문",None,True),
    ("한5문","한5문",1,True),
    ("한국문","5",None,False),
])
def test_native_replacement_bank_survives_reopen(tmp_path, old, new, index, korean):
    src, dst = tmp_path/"source.pdf", tmp_path/"saved.pdf"
    rect = _label(src, old)
    op = SimpleNamespace(page=1,rect=rect,value=new,scope="word")
    with overlay.open_copy(src, dst) as doc:
        result = scan_writer.edit_scan(doc,op,rect,old,force_redraw=() if index is None else (index,))
        overlay.save_incremental(doc)
    with pdf.open(dst) as doc:
        assert new in [w[4] for w in doc[0].get_text("words")]
    digit, = [c for c in result["characters"] if c["char"]=="5"]
    assert digit["source"] == "rendered"
    expected = ("NanumGothic-Regular.ttf","NanumMyeongjo-Regular.ttf") if korean else (
        "helv","hebo","tiro","tibo","cour","cobo")
    assert digit["font"] in expected
    gate, = result["scan_gate"]
    assert gate.plan.metrics.serif == (digit["font"] in ("NanumMyeongjo-Regular.ttf","tiro","tibo","cour","cobo"))
    if korean:
        assert result["cloned"] == ["한","문"]
        assert result["rendered"] == ["5"]
    if index is not None:
        assert result["rsr"]["font"] == digit["font"]


def _metrics():
    heights = dict(cap=25.,x=18.,asc=26.,cjk=26.,digit=25.)
    return LineMetrics(30.,heights,{k:"own" for k in heights},2.,2.,(20.,),0.,0.,0.,
                       None,False,False,18.,False)


def test_fallback_keeps_missing_codepoint_refusal_and_reports_real_font():
    metrics = _metrics()
    renderer = synth.Renderer(metrics,new_text="한字")
    glyph = renderer.render("字")
    assert glyph.font == "FormSansKR.ttf.xz"
    assert synth._stock(glyph.font).has_glyph(ord("字"))
    with pytest.raises(ScanRefusal) as error:
        renderer.render("\U0010ffff")
    assert error.value.code == "no_matching_typeface"
    assert error.value.detail["codepoints"] == ["U+10FFFF"]

def test_independent_digit_donor_precedes_mixed_word_bank(tmp_path):
    src, dst = tmp_path/"source.pdf", tmp_path/"saved.pdf"
    rect = _label(src, "한국문", donor=True)
    op = SimpleNamespace(page=1,rect=rect,value="한5문",scope="word")
    with overlay.open_copy(src,dst) as doc:
        result = scan_writer.edit_scan(doc,op,rect,"한국문")
        overlay.save_incremental(doc)
    digit, = [c for c in result["characters"] if c["char"] == "5"]
    assert digit["source"] == "cloned" and not result["rendered"]
    with pdf.open(dst) as doc:
        assert {"한5문","5"} <= {w[4] for w in doc[0].get_text("words")}


def test_reported_family_preserves_both_bank_choices_and_held_out_weight():
    observed = SimpleNamespace(**vars(_metrics()), cjk_serif=True)
    korean = synth.replacement_metrics(observed,"한5")
    latin = synth.replacement_metrics(korean,"5")
    assert korean.serif is True and latin.serif is False
    assert synth.stock_faces(korean) == synth.stock_faces(latin) == ("helv","NanumMyeongjo-Regular.ttf")
    assert synth.Renderer(korean).render("5").font == "NanumMyeongjo-Regular.ttf"
    assert synth.Renderer(latin).render("5").font == "helv"
    heavy = replace(latin,stroke_v=7.)
    assert synth.Renderer(heavy).render("5").font == "hebo"
