"""A rigid tail must be supported by the decoded native source."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pdf_patch import scan_move, scan_tail
from pdf_patch.scan_types import Window


def _source(kind="bilevel", *, solitary=False):
    ink = np.zeros((104, 176), bool)
    for y in ((43,) if solitary else (15,43,71)):
        # The surrounding rows independently establish a right boundary.
        starts = (12,42,72) if y == 43 else (12,42,72,102,132)
        for left in starts:
            for x in (left,left+6,left+12):
                ink[y:y+13,x:x+4] = True
    samples = np.where(ink, 0, 255).astype(np.uint8)
    layers = {"image": samples}
    plane = "image"
    if kind == "gray":
        layers["image"] = np.where(ink, 58, 239).astype(np.uint8)
    elif kind == "rgb":
        layers["image"] = np.repeat(samples[...,None],3,axis=2)
    elif kind == "mrc":
        plane = "mask"
        layers = {"mask": ink, "fg": np.zeros((*ink.shape,3),np.uint8),
                  "bg": np.full((*ink.shape,3),255,np.uint8)}
    to_page = (1.,0.,0.,1.,0.,0.)
    window = Window(1, ink.shape, (), layers, plane, {key:to_page for key in layers},
                    kind, False, to_page, (0,0), "", ())
    hint = (12,43,28,56)
    reg,stats = scan_move.register_components(window,hint,[],"left")
    return window,reg,stats,hint


@pytest.mark.parametrize("encoding,rendered_growth", [
    ("ccitt", 28), ("skew", 32), ("flate", 29), ("mrc", 30), ("jpeg", 31),
])
def test_five_source_encodings_prove_one_native_vector(encoding, rendered_growth):
    import pymupdf as pdf
    from PIL import Image
    from make_synthetic import xobject
    from pdf_patch import clone_edit, overlay

    # Constant JPEG blocks preserve a genuine two-level decode. The source
    # contains other printed lines proving a right margin beyond the tail.
    samples = np.full((128, 320),255,np.uint8)
    for y in (16,56,96):
        for start in ((16,80,144) if y == 56 else (16,80,144,208,272)):
            for x in (start,start+16,start+32):
                samples[y:y+16,x:x+8] = 0
    with pdf.open() as doc:
        page = doc.new_page(width=344,height=168)
        pixels = Image.fromarray(samples)
        matrix = pdf.Matrix(320,0,0,128,0,0)
        if encoding == "skew":
            matrix *= pdf.Matrix(2.)
            matrix *= pdf.Matrix(1,0,0,1,10,0)
        if encoding == "mrc":
            bg = xobject(doc, Image.new("RGB",(80,32),"white"), "flate")
            overlay.place_image(doc,page,bg,matrix)
            mask = xobject(doc,Image.fromarray(255-samples),"flate")
            layer = xobject(doc,Image.new("RGB",(160,64),"black"),"flate")
            doc.xref_set_key(layer,"SMask",f"{mask} 0 R")
        elif encoding in ("ccitt","skew"):
            layer = xobject(doc,pixels.convert("1"),"ccitt")
        else:
            layer = xobject(doc,pixels,encoding,q=100)
        overlay.place_image(doc,page,layer,matrix)
        # Decode a saved PDF using the production native-window reader.
        with pdf.open(stream=doc.tobytes(),filetype="pdf") as saved:
            hint = (16,56,56,72)
            rect = pdf.Rect(hint)*pdf.Matrix(1/320,0,0,1/128,0,0)*matrix
            w = clone_edit.upright_window(saved,1,rect,area=saved[0].rect)
            assert w.origin == (0,0)
            reg,stats = scan_tail.register_source(w,hint,[])
            amount = scan_tail.source_growth(reg,3,5,rendered_growth)
            plan = scan_tail.measure(w,reg,stats,hint,amount,0)
            scan_tail.prove(w,reg,stats,plan)
            assert plan.report()["vectors"] == [(32,0),(32,0)]
            assert plan.line_left == 16 and plan.measured_block_edge == 312


def test_rendered_width_cannot_enlarge_source_reservation():
    _,reg,_,_ = _source()
    with pytest.raises(scan_tail.Unproved, match="exceeds the source-cell"):
        scan_tail.source_growth(reg,3,7,25)
    with pytest.raises(scan_tail.Unproved, match="one ink cell per grapheme"):
        scan_tail.source_growth(reg,4,7,12)


def test_variable_ink_widths_can_still_prove_a_common_source_pitch():
    own = np.zeros((5,40), bool)
    for l,r in [(1,7),(10,14),(16,24),(25,31),(33,39)]:
        own[:,l:r] = True
    src = SimpleNamespace(own=own,snapped=(1,0,39,5))
    # Five distinct letter bodies agree on the common eight-pixel native
    # advance; their widest and narrowest ink bodies differ by four samples.
    assert scan_tail.source_growth(src,5,8,25) == 28
    own[:,10:14] = False
    own[:,8:12] = True
    with pytest.raises(scan_tail.Unproved, match="shared native pitch"):
        scan_tail.source_growth(src,5,8,25)


@pytest.mark.parametrize("dust_x, joins_stroke", [(34,False),(31,True)])
def test_stationary_dust_cannot_join_the_outline_of_a_translated_letter(dust_x, joins_stroke):
    ink = np.zeros((20,60), bool)
    outline = np.ones((10,10), bool)
    outline[1:-1,1:-1] = False
    ink[5:15,10:20] = outline
    ink[9,dust_x] = True
    src = SimpleNamespace(own=np.zeros_like(ink), labels=ink)
    window = SimpleNamespace(origin=(0,0), shape=ink.shape)
    tail = scan_tail.allocate([scan_tail.Word(10,5,20,15)],20,0,60,4)
    tail = replace(tail,masks=(outline,))
    if joins_stroke:
        with pytest.raises(scan_tail.Unproved, match="join a translated word"):
            scan_tail._check_stationary_contacts(window,src,tail)
    else:
        scan_tail._check_stationary_contacts(window,src,tail)


def test_only_printed_line_cannot_certify_a_margin():
    w,reg,stats,hint = _source(solitary=True)
    plan = scan_tail.measure(w,reg,stats,hint,22,0)
    with pytest.raises(scan_tail.Unproved, match="independent source block margin"):
        scan_tail.prove(w,reg,stats,plan)


def test_unresolved_coverage_cannot_certify_a_word_extent():
    w,reg,stats,hint = _source("gray")
    plan = scan_tail.measure(w,reg,stats,hint,22,0)
    w.layers["image"][42,42] = 170  # a third coverage level along a letter edge
    with pytest.raises(scan_tail.Unproved, match="unique bilevel"):
        scan_tail.prove(w,reg,stats,plan)


def test_two_level_colour_channels_must_expose_the_same_ink():
    w,_,_,hint = _source("rgb")
    w.layers["image"][42,42,1] = 0
    with pytest.raises(scan_tail.Unproved, match="colour channels disagree"):
        scan_tail.register_source(w,hint,[])


def test_pigment_grid_cannot_round_the_native_vector():
    w,reg,stats,hint = _source("mrc")
    w.layer_to_window["fg"] = (2.,0.,0.,1.,0.,0.)
    plan = scan_tail.measure(w,reg,stats,hint,21,0)
    assert plan.shifts == (22,22)
    with pytest.raises(scan_tail.Unproved, match="pigment grid"):
        scan_tail.prove(w,reg,stats,plan)


def test_transport_needs_agreement_on_the_integer_cross_shift():
    w,reg,stats,hint = _source()
    plan = scan_tail.measure(w,reg,stats,hint,22,0)
    # Either slope fits a sufficiently small move. The proposed move is long
    # enough for these independent measurements to disagree by one sample.
    plan = replace(plan,placement_slope=.05)
    with pytest.raises(scan_tail.Unproved, match="baseline fits"):
        scan_tail.prove(w,reg,stats,plan)


def test_registered_word_overhang_cannot_spend_an_unproved_gutter():
    w,reg,stats,hint = _source()
    base = scan_tail.measure(w,reg,stats,hint,22,0)
    # The printed body gap is larger than the floor. A detached overhang
    # consumes the spare source gap which the allocation would otherwise use.
    left,right = base.printed
    shifted_right = replace(right,x0=right.x0+8,x1=right.x1+8)
    proposal = scan_tail.allocate([left,shifted_right],22,0,shifted_right.x1,base.floor)
    assert proposal.shifts[0] > proposal.shifts[1]
    plan = replace(base,shifts=proposal.shifts,block_edge=shifted_right.x1,
                   printed=(left,shifted_right),words=(replace(left,x1=left.x1+8),shifted_right))
    with pytest.raises(scan_tail.Unproved, match="component footprints"):
        scan_tail.prove(w,reg,stats,plan)
