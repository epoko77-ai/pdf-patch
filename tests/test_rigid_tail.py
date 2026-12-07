from types import SimpleNamespace

import numpy as np
import pytest

from pdf_patch import scan_tail, scancheck
from pdf_patch.scan_types import Cluster, Move


def words(*gaps):
    boxes = [scan_tail.Word(10, 10, 20, 18)]
    for gap in gaps:
        left = boxes[-1].x1 + gap
        boxes.append(scan_tail.Word(left, 10, left + 10, 18))
    return boxes


@pytest.mark.parametrize("slope, cross", [(.025, 1), (-.025, -1), (0., 0)])
def test_room_gives_every_word_one_native_vector(slope, cross):
    source = words(6, 7, 8)
    plan = scan_tail.allocate(source, 34, slope, source[-1].x1+40, 5)
    assert plan.report()["vectors"] == [(34, cross)] * 4
    assert (plan.room, plan.spent, plan.overrun) == (40, 0, 0)


@pytest.mark.parametrize("growth, shifts, overrun", [
    (12, (12, 12, 8, 5), 0),
    (20, (20, 20, 16, 13), 8),
])
def test_gutters_shrink_only_to_an_intact_gap(growth, shifts, overrun):
    source = words(5, 9, 8)
    plan = scan_tail.allocate(source, growth, 0, source[-1].x1+5, 5)
    assert plan.shifts == shifts
    assert plan.spent == 7
    assert plan.overrun == overrun
    assert plan.report()["warning_code"] == ("margin_overrun" if overrun else None)


def test_reopened_native_word_includes_detached_ink():
    source = words(6)
    origin = 5, 5
    tail = scan_tail.allocate(source, 8, 0, 80, 6)
    cells = []
    after = np.zeros((30, 70), bool)
    for word in source:
        l, t, r, b = word.x0-5, word.y0-5, word.x1-5, word.y1-5
        mask = np.zeros((b-t, r-l), bool)
        mask[2:, 2:4] = True
        mask[0, 2] = True
        cells.append(Cluster((l,t,r,b), mask, "peer", len(cells)))
        after[t:b, l+8:r+8] = mask
    plan = SimpleNamespace(tail=tail, registration=SimpleNamespace(clusters=cells, foreign=np.zeros_like(after)),
                           moves=(Move(0,(8,0)), Move(1,(8,0))))
    window = SimpleNamespace(origin=origin, kind="bilevel")
    assert not scancheck._check_tail(window, plan, after)
    after[5, 15] = False
    assert [f.metric for f in scancheck._check_tail(window, plan, after)] == ["tail_ink"]
    plan.moves = (Move(0,(8,1)), Move(1,(8,0)))
    assert [f.metric for f in scancheck._check_tail(window, plan, after)] == ["tail_vector"]


def test_body_uses_complete_native_components_and_conservative_margin():
    from pdf_patch.scan_types import Window
    from pdf_patch import scan_move

    pixels = np.full((100, 140), 255, np.uint8)
    for y in (10, 40, 70):
        for x in (12, 18, 24, 39, 45, 51, 67, 73, 79):
            pixels[y:y+10, x:x+4] = 0
    pixels[37:40, 40] = 0
    # The peer's ink extends above the clicked band. It still has just one owner.
    w = Window(1, pixels.shape, (), {"image":pixels}, "image", {}, "bilevel", False,
               (1,0,0,1,0,0), (0,0), "", ())
    hint = (12,40,28,50)
    reg, stats = scan_move.register_components(w,hint,[],"left")
    plan = scan_tail.measure(w,reg,stats,hint,15,0)
    assert plan.words[0].y0 == 37
    assert plan.words[-1].x1 == 83
    assert plan.room == 0 and plan.report()["warning_code"] == "margin_overrun"
    bound = scan_tail.bind(reg,w,plan)
    for c in bound.clusters[1:]:
        x,y,r,b = c.bbox
        assert np.array_equal(c.mask, pixels[y:b,x:r]==0)


@pytest.mark.parametrize("rotation", [0, 90])
def test_hidden_moves_original_font_and_each_glyph_origin(rotation):
    import pymupdf
    from pdf_patch import reflow

    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((30,60), "AB CD EF", fontname="cour", fontsize=13, render_mode=3)
        page.set_rotation(rotation)
        words = [pymupdf.Rect(w[:4]) for w in page.get_text("words")]
        def glyphs():
            return [(c[0],span["font"],*c[2],*c[3]) for span in page.get_texttrace()
                    for c in span["chars"] if c[0]!=32]
        before = glyphs()
        reflow.translate_hidden_words(page, [(words[1],words[1]+(8,-1,8,-1)),
                                             (words[2],words[2]+(7,0,7,0))])
        after = glyphs()
        assert len(before) == len(after) == 6
        for i,(a,b) in enumerate(zip(before,after)):
            delta = [(0,0),(8,-1),(7,0)][i//2]
            assert b[:2] == a[:2]
            np.testing.assert_allclose(np.subtract(b[2:],a[2:]),delta*3,atol=.001)


def test_word_ownership_excludes_paper_debris_inside_the_swept_band():
    from pdf_patch import scan_move
    from pdf_patch.scan_types import Window

    source = np.full((78, 175), 255, np.uint8)
    for left in (10, 39, 68):
        for x in (left, left+6, left+12):
            source[32:46, x:x+4] = 0
    source[30:33, 68] = 0       # connected terminal on the last word
    source[42:44, 133:135] = 0  # beyond the measured word gap, inside the sweep
    source[51:53, 75:77] = 0    # isolated below the printed baseline
    source[33, 61] = 0          # sub-pen paper fleck between two letters
    w = Window(1, source.shape, (), {"image":source}, "image", {}, "bilevel", False,
               (1,0,0,1,0,0), (0,0), "", ())
    hint = (10,32,26,46)
    reg, stats = scan_move.register_components(w, hint, [], "left")
    plan = scan_tail.measure(w, reg, stats, hint, 58, 0)
    moved = np.zeros_like(source, dtype=bool)
    for word, mask in zip(plan.words, plan.masks):
        moved[word.y0:word.y1, word.x0:word.x1] |= mask
    assert moved[30,68]
    assert not moved[42,133] and not moved[51,75] and not moved[33,61]
    # The last word lands over the far speck. A pre-existing black sample
    # can supply the destination level without acquiring its source label.
    bound = scan_tail.bind(reg, w, plan)
    moves = tuple(Move(i, vector) for i, vector in enumerate(plan.report()["vectors"], 1))
    clear, dest = scan_move.footprints(bound, moves)
    assert not clear[42,133] and not dest[42,133]
    output = scan_move.transplant(w, moves, bound).layers["image"]
    assert np.array_equal(output[42:44, 133:135], source[42:44, 133:135])
    assert output[51,75] == source[51,75]
