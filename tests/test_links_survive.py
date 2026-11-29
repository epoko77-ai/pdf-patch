"""Editing text under a hyperlink must keep the link (MuPDF redaction deletes overlapping links by itself)."""

from __future__ import annotations

import pymupdf

from pdf_patch import overlay
from pdf_patch.native_edit import edit_text


def _linked_pdf(path, *, indirect_annots: bool = False) -> pymupdf.Rect:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Apply at 2026 office", fontsize=14)
    link_rect = pymupdf.Rect(70, 85, 260, 105)
    page.insert_link({"kind": pymupdf.LINK_URI, "from": link_rect, "uri": "https://example.org/apply"})
    page.add_text_annot((300, 95), "note")
    if indirect_annots:
        _, arr = doc.xref_get_key(page.xref, "Annots")
        x = doc.get_new_xref()
        doc.update_object(x, arr)
        doc.xref_set_key(page.xref, "Annots", f"{x} 0 R")
    doc.save(path)
    with pymupdf.open(path) as d:
        return next(pymupdf.Rect(w[:4]) for w in d[0].get_text("words") if w[4] == "2026")


def _state(path):
    with pymupdf.open(path) as d:
        p = d[0]
        return ([(l.get("uri"), l.get("xref")) for l in p.get_links()], sorted(a.type[1] for a in p.annots()))


def test_hidden_text_swap_keeps_link(tmp_path):
    for indirect in (False, True):
        src, dst = tmp_path / f"in{indirect}.pdf", tmp_path / f"out{indirect}.pdf"
        word = _linked_pdf(src, indirect_annots=indirect)
        before = _state(src)
        with overlay.open_copy(str(src), str(dst)) as doc:
            overlay.swap_hidden_text(doc[0], word, "2027")
            overlay.save_incremental(doc)
        assert _state(dst) == before  # same link object, same other annotations
        assert dst.read_bytes().startswith(src.read_bytes())


def test_native_edit_keeps_link(tmp_path):
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    word = _linked_pdf(src)
    before = _state(src)
    edit_text(str(src), str(dst), 1, tuple(word), "2027")
    with pymupdf.open(dst) as d:
        assert "2027" in d[0].get_text()
    assert _state(dst) == before
