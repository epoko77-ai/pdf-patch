"""Issuers often publish linearized ("Fast Web View") PDFs; verification must not reject the issuer's own structure."""

from __future__ import annotations

import pymupdf

from pdf_patch import policy, verify
from pdf_patch.fields import Field
from pdf_patch.fill import fill
from pdf_patch.policy import Policy, PolicyField


def _linearized_pdf() -> bytes:
    """Minimal linearized layout: first-page xref near byte 0 pointing forward, main xref at the end whose
    startxref points back to the first-page section (as Acrobat/LuraDocument write them)."""
    content = b"BT /F1 12 Tf 72 720 Td (Name:) Tj ET 0 G 120 712 m 300 712 l S"
    bodies = {
        2: b"<</Type/Catalog/Pages 3 0 R>>",
        3: b"<</Type/Pages/Kids[4 0 R]/Count 1>>",
        4: b"<</Type/Page/Parent 3 0 R/MediaBox[0 0 612 792]/Contents 5 0 R"
           b"/Resources<</Font<</F1 6 0 R>>>>>>",
        5: b"<</Length %d>>stream\n" % len(content) + content + b"\nendstream",
        6: b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    }

    def build(first_xref: int, main_xref: int, length: int) -> bytes:
        out = bytearray(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n")
        lin = b"<</Linearized 1/L %010d/H[0 0]/O 4/E 0/N 1/T %010d>>" % (length, main_xref)
        offsets = {1: len(out)}
        out += b"1 0 obj\n" + lin + b"\nendobj\n"
        first = len(out)
        rows = [b"xref\n1 6\n"]
        offs_placeholder = len(out) + len(rows[0])
        out += rows[0]
        out += b"0000000000 00000 n \n" * 6  # patched below
        out += b"trailer\n<</Size 7/Root 2 0 R/Prev %010d>>\nstartxref\n0\n%%%%EOF\n" % main_xref
        for num, body in bodies.items():
            offsets[num] = len(out)
            out += b"%d 0 obj\n" % num + body + b"\nendobj\n"
        main = len(out)
        out += b"xref\n0 1\n0000000000 65535 f \ntrailer\n<</Size 7>>\nstartxref\n%d\n%%%%EOF\n" % first
        table = b"".join(b"%010d 00000 n \n" % offsets[n] for n in range(1, 7))
        out[offs_placeholder:offs_placeholder + len(table)] = table
        return bytes(out), first, main

    data, first, main = build(0, 0, 0)
    for _ in range(3):  # converge the self-referential lengths/offsets
        data, first, main = build(first, main, len(data))
    return data


def test_linearized_issuer_pdf_verifies_after_legitimate_fill(tmp_path):
    raw = _linearized_pdf()
    assert b"/Linearized" in raw[:200]
    src, pol_pdf, filled = tmp_path / "lin.pdf", tmp_path / "lin.policy.pdf", tmp_path / "lin.filled.pdf"
    src.write_bytes(raw)
    with pymupdf.open(src) as doc:
        assert doc.page_count == 1 and "Name:" in doc[0].get_text()
    rect = [120.0, 64.0, 300.0, 80.0]  # unrotated page space above the rule at y = 792 - 712
    policy.embed(src, pol_pdf, Policy(issuer="test", created="2026-11-29T00:00:00Z",
                                      fields=[PolicyField(name="name", page=1, rect=rect, required=True)]))
    fill(str(pol_pdf), str(filled), {"f1": "Hong"}, fields=[Field(id="f1", page=1, kind="underline", rect=rect)])
    rep = verify.verify(filled)
    assert rep["ok"] is True, [v["code"] + ": " + v["message"] for v in rep["violations"]]
    assert rep["pages"][0]["max_outside_diff"] == 0


def test_linearized_untouched_policy_pdf_passes_and_outside_edit_still_fails(tmp_path):
    src, pol_pdf, bad = tmp_path / "lin.pdf", tmp_path / "lin.policy.pdf", tmp_path / "lin.bad.pdf"
    src.write_bytes(_linearized_pdf())
    rect = [120.0, 64.0, 300.0, 80.0]
    policy.embed(src, pol_pdf, Policy(issuer="test", created="2026-11-29T00:00:00Z",
                                      fields=[PolicyField(name="name", page=1, rect=rect)]))
    assert verify.verify(pol_pdf)["ok"] is True
    outside = [Field(id="x", page=1, kind="underline", rect=[300.0, 300.0, 420.0, 316.0])]
    fill(str(pol_pdf), str(bad), {"x": "999"}, fields=outside)
    rep = verify.verify(bad)
    assert rep["ok"] is False
    assert any(v["code"] == "outside_edit" for v in rep["violations"])


def test_ocr_agreement_three_way():
    from pdf_patch.verify import _ocr_agreement
    assert _ocr_agreement("2O26. 1l. 29.", "2026. 11. 29.") == "match"  # OCR confusables alone never decide
    assert _ocr_agreement("Issucd", "Issued") == "review"                # small difference → a person checks
    assert _ocr_agreement("9,000,000", "1,000,000") == "review"          # tampered digit is not auto-passed
    assert _ocr_agreement("홍길동", "2,500,000") == "mismatch"
    assert _ocr_agreement("", "홍길동") == "mismatch"


def test_xref_stream_revision_listing_itself_is_not_aliasing(tmp_path):
    """Writers that use xref streams list the stream object itself at the revision's xref offset."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Name:")
    src = tmp_path / "xs.pdf"
    doc.save(src, use_objstms=1)  # object streams force an xref stream in the base and in incremental saves
    rect = [120.0, 60.0, 300.0, 76.0]
    pol_pdf, filled = tmp_path / "xs.policy.pdf", tmp_path / "xs.filled.pdf"
    policy.embed(src, pol_pdf, Policy(issuer="t", created="2026-11-29T00:00:00Z",
                                      fields=[PolicyField(name="n", page=1, rect=rect)]))
    fill(str(pol_pdf), str(filled), {"f": "Hong"}, fields=[Field(id="f", page=1, kind="underline", rect=rect)])
    rep = verify.verify(filled)
    assert not [v for v in rep["violations"] if v["code"] == "invalid_xref_chain"], rep["violations"]
