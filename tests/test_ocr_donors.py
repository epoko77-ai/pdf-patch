import cv2
import numpy as np
import pymupdf
import pytest

from pdf_patch import clone_edit, ocr_donors


class Scan:
    axis_aligned = bilevel = True
    sx = sy = 1.

    def __init__(self):
        self.upright = np.full((160, 280, 1), 255, np.uint8)

    def upright_size(self):
        return self.upright.shape[1::-1]

    def disp_to_upright(self, rect):
        return tuple(rect)

    def upright_to_disp_rect(self, *bounds):
        return pymupdf.Rect(bounds)

    def print_word(self, text, x, y, *, scale=1., thickness=2):
        image = self.upright[:, :, 0]
        tile = np.zeros(image.shape, np.uint8)
        for char in text:
            cv2.putText(tile, char, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .8*scale, 255, 1)
            x += round(24*scale)
        tile = cv2.dilate((tile >= 128).astype(np.uint8), np.ones((thickness, thickness), np.uint8))
        image[tile != 0] = 0
        ys, xs = np.nonzero(image[max(0,y-round(28*scale)):y+4, x-round(len(text)*24*scale):x] == 0)
        left, top = x-round(len(text)*24*scale), max(0, y-round(28*scale))
        return pymupdf.Rect(left+int(xs.min()), top+int(ys.min()), left+int(xs.max())+1, top+int(ys.max())+1)


def nominations(monkeypatch, scan, words):
    class Page:
        rotation_matrix = pymupdf.Matrix(1, 1)
    monkeypatch.setattr(ocr_donors, 'page_words',
                        lambda page: [(*box, text, line, 0, i) for i,(text,box,line) in enumerate(words)])
    old, rect, _ = words[0]
    return ocr_donors.Nominations(Page(), rect, old, lambda point: scan, scan,
                                  clone_edit._estimate_paper, clone_edit._measure_stroke_width)


def test_rank_proved_occurrences_by_line_then_distance(monkeypatch):
    scan = Scan()
    target = scan.print_word('AB', 5, 30)
    other = scan.print_word('AX', 7, 63)
    same = scan.print_word('AX', 180, 30)
    farther = scan.print_word('AX', 205, 70)
    words = [('AB', target, 1), ('AX', farther, 3), ('AX', other, 2), ('AX', same, 1)]
    index = nominations(monkeypatch, scan, words)
    height = index.word('AX', other).letters[1].height
    source, glyph, _, witness = index.choose('X', height, target.tl)
    assert source.rect == same and witness['shape'] == 'A' and witness['dice'] > .99
    index = nominations(monkeypatch, scan, words[:-1])
    assert index.choose('X', height, target.tl)[0].rect == other


@pytest.mark.parametrize('label, scale, thickness', [('X', 1., 2), ('AX', .65, 2), ('AX', 1., 4)])
def test_insufficient_face_size_or_pen_uses_stock(monkeypatch, label, scale, thickness):
    scan = Scan()
    target = scan.print_word('AX', 10, 30)
    donor = scan.print_word(label, 100, 120, scale=scale, thickness=thickness)
    index = nominations(monkeypatch, scan, [('AX', target, 0), (label, donor, 1)])
    height = index.word('AX', target).letters[1].height
    assert index.choose('X', height, target.tl) is None


def test_registered_letter_includes_ink_outside_ocr_box_and_rejects_join():
    scan = Scan()
    target = scan.print_word('AX', 15, 70)
    narrow = target + (1, 1, -1, -1)
    word = ocr_donors.register(scan, narrow, 'AX', clone_edit._estimate_paper)
    assert word is not None
    actual = np.zeros(scan.upright.shape[:2], dtype=bool)
    for glyph in word.letters:
        l, t, r, b = glyph.box
        actual[t:b, l:r] |= glyph.alpha > 0
    assert np.array_equal(actual, scan.upright[:, :, 0] == 0)
    cv2.line(scan.upright[:, :, 0], (int(target.x0), 66), (int(target.x1)-1, 66), 0, 2)
    assert ocr_donors.register(scan, narrow, 'AX', clone_edit._estimate_paper) is None


def test_nomination_scope_ends_on_failed_apply():
    @ocr_donors.at_apply
    def fail():
        assert ocr_donors.active.get()
        raise ValueError('invalid edit')
    with pytest.raises(ValueError, match='invalid edit'):
        fail()
    assert not ocr_donors.active.get()


def test_wrong_face_with_matching_size_and_pen(monkeypatch):
    scan = Scan()
    target = scan.print_word('AX', 6, 35)
    source = scan.print_word('AX', 20, 120)
    index = nominations(monkeypatch, scan, [('AX', target, 0), ('AX', source, 1)])
    a = index.word('AX', source).letters[0]
    l,t,r,b = a.box
    scan.upright[t:b,l:r] = scan.upright[t:b,l:r][::-1].copy()
    index = nominations(monkeypatch, scan, [('AX', target, 0), ('AX', source, 1)])
    height = index.word('AX', target).letters[1].height
    assert index.choose('X', height, target.tl) is None


def test_browser_click_observations_survive_staging_and_invalidate_on_pixel_change(tmp_path, monkeypatch):
    from pdf_patch import ui
    src = tmp_path/'source.pdf'
    with pymupdf.open() as doc:
        page = doc.new_page(width=140, height=100)
        page.insert_text((10, 50), 'TEST', fontsize=18)
        doc.save(src)
    words = [(10., 30., 64., 50., 'TEST', 1, 0, 0)]
    with monkeypatch.context() as patch:
        patch.setattr(ui.sys, 'platform', 'emscripten')
        measurement = ui._click_steps(str(src), 1, True, [10.,30.,64.,50.], None, 'TEST', True)
        assert next(measurement) is None
        assert measurement.send(None).number == 0
        with pytest.raises(StopIteration):
            measurement.send(words)
    calls = []
    monkeypatch.setattr(ocr_donors.ocr, 'page_words', lambda pg: calls.append(pg.number) or [])
    with pymupdf.open(stream=src.read_bytes()) as staged:
        page = staged[0]
        assert list(ocr_donors.page_words(page)) == words
        page.insert_text((14, 85), 'CHANGED', fontsize=20)
        assert ocr_donors.page_words(page) == []
        assert calls == [0]
