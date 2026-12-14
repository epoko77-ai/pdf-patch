"""Applicant blanks found missing in the 12/14 Korean form trial."""

import numpy as np
import pymupdf

from pdf_patch import fields as F


def _ink(rect_pt, strokes):
    ink = np.zeros((int(900 * F.S), int(600 * F.S)), np.uint8)
    for x0, y0, x1, y1 in strokes:
        ink[int(y0 * F.S):int(y1 * F.S), int(x0 * F.S):int(x1 * F.S)] = 1
    return ink


def test_low_row_splits_at_short_dividers_but_not_at_glyph_strokes():
    # "성명 [blank] | 성별 | 남/여": two 1 pt dividers span the 13 pt row.
    row = pymupdf.Rect(170, 126, 551, 139)
    ink = _ink(row, [(170, 125.5, 551, 126.5), (170, 138.5, 551, 139.5),  # row rules
                     (365.5, 126, 366.5, 139), (429.5, 126, 430.5, 139),
                     (452, 127.5, 453, 137.5)])  # a glyph stem leaves paper to the rules
    words = [(388, 127, 408, 138, "성별"), (474, 127, 516, 139, "남/여")]
    pieces = F._split_at_dividers([row], ink, words)
    assert [round(p.x1) for p in pieces] == [366, 430, 551]


def test_divider_under_a_recognized_word_is_a_glyph():
    row = pymupdf.Rect(170, 126, 551, 139)
    ink = _ink(row, [(170, 125.5, 551, 126.5), (170, 138.5, 551, 139.5), (399.5, 126, 400.5, 139)])
    assert F._split_at_dividers([row], ink, [(388, 127, 408, 138, "성별")]) == [row]


def test_every_signer_on_a_sealed_line_gets_a_blank():
    words = [(210, 698, 244, 711, "업체명"), (335, 697, 370, 711, "대표자"),
             (444, 697, 496, 710, "(법인인감)")]
    got = F.date_gaps(0, words, [])
    assert [(f.label, round(f.rect[0]), round(f.rect[2])) for f in got] == [("업체명", 247, 332), ("대표자", 373, 441)]
    cell = pymupdf.Rect(61, 606, 534, 758)
    assert [f.label for f in F._row_gaps(0, cell, words)] == ["업체명", "대표자"]


def test_unsealed_line_keeps_its_gaps_closed():
    words = [(210, 698, 244, 711, "업체명"), (335, 697, 370, 711, "대표자"), (444, 697, 496, 710, "확인")]
    assert F.date_gaps(0, words, []) == []
