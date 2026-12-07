from types import SimpleNamespace

import numpy as np
import pymupdf

from pdf_patch import clone_edit, scan_tail


def test_tail_alignment_needs_a_shared_left_edge_or_clear_left_margin():
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=240)
        assert clone_edit._tail_left_aligned(page, pymupdf.Rect(25, 90, 155, 110))
        assert not clone_edit._tail_left_aligned(page, pymupdf.Rect(150, 90, 250, 110))
        assert not clone_edit._tail_left_aligned(page, pymupdf.Rect(245, 90, 375, 110))
        # A nearby shorter line sharing only the right edge overrules the
        # apparent left anchoring of this isolated pair of page margins.
        page.insert_text((129, 135), "end", fontsize=14)
        end = page.get_text("words")[0][2]
        assert not clone_edit._tail_left_aligned(page, pymupdf.Rect(25, 90, end, 110))
        # Another row supplies a shared left edge. Conflicting source evidence
        # remains inconclusive even with a much wider page margin on the right.
        page.insert_text((25, 70), "start", fontsize=14)
        line = pymupdf.Rect(25, 90, end, 110)
        assert clone_edit._block_alignments(page, line, 20) == {"left", "right"}
        assert not clone_edit._tail_left_aligned(page, line)


def test_paper_proof_covers_destination_and_original_word():
    pixels = np.full((30, 80, 3), 255, np.uint8)
    labels = np.zeros(pixels.shape[:2], np.int32)
    labels[10:17, 22:28] = 1
    pixels[labels > 0] = 0
    reg = SimpleNamespace(snapped=(8, 10, 15, 18), labels=labels)
    window = SimpleNamespace(origin=(0, 0), shape=labels.shape, kind="rgb",
                             ink_layer="image", layers={"image": pixels})
    tail = scan_tail.allocate([scan_tail.Word(22, 10, 28, 17)], 18, 0., 65, 7)
    assert clone_edit._tail_paper(window, reg, tail)
    pixels[12, 42] = (255, 241, 211)
    assert not clone_edit._tail_paper(window, reg, tail)
    pixels[12, 42] = 255
    pixels[labels == 0] = 30
    assert not clone_edit._tail_paper(window, reg, tail)
