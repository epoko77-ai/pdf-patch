"""Tests for PDF digital signature, DocMDP, encryption/permission inspection and policy enforcement."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from pdf_patch import (
    acroform,
    clone_edit,
    fill,
    inspector,
    native_edit,
    ocr_review,
    overlay,
    pdfsec,
    session,
    stamp,
)
from pdf_patch.assets import samples
from pdf_patch.fields import detect_fields
from pdf_patch.geometry import placements

ASSETS = Path(samples.__file__).parent
MANDATE = ASSETS / samples.SAMPLES["native"]
SEAL = ASSETS / samples.SEAL


# ------------------------------------------------------------------ fixture builders (no external tools)
def _make_signed_pdf(
    src: Path,
    dst: Path,
    *,
    docmdp: int | None = None,
    signer: str | None = "홍길동",
    field_name: str = "Signature1",
    attach_widget: bool = True,
    partial_byte_range: bool = False,
    unsigned_placeholder: bool = False,
    append_existing: bool = False,
) -> Path:
    """Create a structurally valid signed PDF (or unsigned /Sig placeholder) via PyMuPDF only."""
    if not append_existing:
        shutil.copyfile(src, dst)
    with pymupdf.open(dst) as doc:
        page = doc[0]
        cat = doc.pdf_catalog()
        sig_xref: int | None = None
        if not unsigned_placeholder:
            sig_xref = doc.get_new_xref()
            ref_str = ""
            if docmdp is not None:
                ref_str = (
                    " /Reference [<< /Type /SigRef /TransformMethod /DocMDP"
                    f" /TransformParams << /Type /TransformParams /P {docmdp} /V /1.2 >> >>]"
                )
            name_str = f" /Name {pymupdf.get_pdf_str(signer)}" if signer else ""
            contents_hex = "<" + "0" * 128 + ">"
            doc.update_object(
                sig_xref,
                f"<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached{name_str}"
                f" /ByteRange [0 1111111111 2222222222 3333333333]"
                f" /Contents {contents_hex}{ref_str} >>",
            )

        w_xref = doc.get_new_xref()
        v_part = f" /V {sig_xref} 0 R" if sig_xref is not None else ""
        if attach_widget:
            doc.update_object(
                w_xref,
                f"<< /Type /Annot /Subtype /Widget /FT /Sig /T {pymupdf.get_pdf_str(field_name)}"
                f" /Rect [10 10 110 35] /F 4 /P {page.xref} 0 R{v_part} >>",
            )
            at, av = doc.xref_get_key(page.xref, "Annots")
            if at == "array":
                new_annots = av[:-1] + f" {w_xref} 0 R]"
            elif at == "xref":
                ax = int(av.split()[0])
                arr = doc.xref_object(ax, compressed=True)
                doc.update_object(ax, arr[:-1] + f" {w_xref} 0 R]")
                new_annots = av
            else:
                new_annots = f"[{w_xref} 0 R]"
            doc.xref_set_key(page.xref, "Annots", new_annots)
        else:
            # Detached / invisible signature field referenced only from /AcroForm /Fields.
            doc.update_object(
                w_xref,
                f"<< /FT /Sig /T {pymupdf.get_pdf_str(field_name)}{v_part} >>",
            )

        # Merge into /AcroForm /Fields (preserving prior signature fields when appending).
        acro_t, acro_v = doc.xref_get_key(cat, "AcroForm")
        existing_fields: list[str] = []
        if acro_t != "null":
            acro_obj = doc.xref_object(int(acro_v.split()[0]), compressed=True) if acro_t == "xref" else acro_v
            import re
            m = re.search(r"/Fields\s*\[([^\]]*)\]", acro_obj)
            if m and m.group(1).strip():
                existing_fields.append(m.group(1).strip())
        existing_fields.append(f"{w_xref} 0 R")
        sigflags = 0 if unsigned_placeholder else 3
        doc.xref_set_key(cat, "AcroForm", f"<< /Fields [{' '.join(existing_fields)}] /SigFlags {sigflags} >>")
        if docmdp is not None and sig_xref is not None:
            doc.xref_set_key(cat, "Perms", f"<< /DocMDP {sig_xref} 0 R >>")
        doc.save(doc.name, incremental=True, encryption=pymupdf.PDF_ENCRYPT_KEEP)

    if not unsigned_placeholder:
        raw = bytearray(dst.read_bytes())
        sentinel = b"/ByteRange[0 1111111111 2222222222 3333333333]"
        br_pos = raw.rfind(sentinel)
        assert br_pos >= 0
        c_pos = raw.find(b"/Contents<", br_pos)
        c_start = c_pos + len(b"/Contents")
        c_end = raw.find(b">", c_start) + 1
        if partial_byte_range:
            # Deliberately stop well short of %%EOF so covers_whole_file_at_signing must be False.
            tail_len = max(1, (len(raw) - c_end) // 2)
            actual = f"/ByteRange[0 {c_start} {c_end} {tail_len}]".encode("ascii")
        else:
            actual = f"/ByteRange[0 {c_start} {c_end} {len(raw) - c_end}]".encode("ascii")
        assert len(actual) <= len(sentinel)
        actual = actual[:-1] + b" " * (len(sentinel) - len(actual)) + b"]"
        raw[br_pos:br_pos + len(sentinel)] = actual
        dst.write_bytes(raw)
    return dst


def _make_encrypted_pdf(
    src: Path,
    dst: Path,
    *,
    permissions: int,
    owner_pw: str = "owner-secret",
    user_pw: str = "",
    encryption: int = pymupdf.PDF_ENCRYPT_AES_256,
) -> Path:
    with pymupdf.open(src) as doc:
        doc.save(
            str(dst),
            encryption=encryption,
            owner_pw=owner_pw,
            user_pw=user_pw,
            permissions=permissions,
        )
    return dst


def _first_word_rect(path: Path) -> tuple[pymupdf.Rect, str]:
    with pymupdf.open(path) as doc:
        w = doc[0].get_text("words")[0]
        return pymupdf.Rect(w[:4]), w[4]


def _make_mixed_native_and_scan(forms_dir: Path, dst: Path) -> Path:
    """2-page PDF: page 1 native form, page 2 full-page scan."""
    with pymupdf.open(forms_dir / "form01-native.pdf") as native_doc, pymupdf.open(
        forms_dir / "form02-scan-jpeg300.pdf"
    ) as scan_doc:
        native_doc.insert_pdf(scan_doc)
        native_doc.save(str(dst))
    return dst


# ------------------------------------------------------------------ inspect() tests
def test_inspect_plain_and_stream_and_unsigned_placeholder(tmp_path):
    info = pdfsec.inspect(MANDATE)
    assert info == {
        "signed": [],
        "docmdp": None,
        "encrypted": False,
        "needs_pass": False,
        "permissions": {
            "modify": True,
            "annotate": True,
            "fill_forms": True,
            "extract": True,
            "assemble": True,
            "print": True,
        },
    }

    # Stream-opened document gives identical inspection.
    with pymupdf.open(stream=MANDATE.read_bytes(), filetype="pdf") as mem_doc:
        assert pdfsec.inspect(mem_doc) == info

    # Unsigned /FT /Sig placeholder (no /V) must NOT be reported as signed.
    placeholder = _make_signed_pdf(MANDATE, tmp_path / "placeholder.pdf", unsigned_placeholder=True)
    pinfo = pdfsec.inspect(placeholder)
    assert pinfo["signed"] == []
    assert pinfo["docmdp"] is None


def test_inspect_signed_approval_detached_partial_and_multi(tmp_path):
    signed = _make_signed_pdf(MANDATE, tmp_path / "approval.pdf", signer="김서명", field_name="ApproverSig")
    info = pdfsec.inspect(signed)
    assert info["docmdp"] is None
    assert info["encrypted"] is False and info["needs_pass"] is False
    assert len(info["signed"]) == 1
    sig = info["signed"][0]
    assert sig["field"] == "ApproverSig"
    assert sig["revision_end"] == signed.stat().st_size
    assert sig["covers_whole_file_at_signing"] is True
    assert sig["signer_name_if_cheap"] == "김서명"

    # Stream-opened signed PDF computes exact same ByteRange coverage.
    with pymupdf.open(stream=signed.read_bytes(), filetype="pdf") as mem_doc:
        assert pdfsec.inspect(mem_doc) == info

    # Detached /AcroForm /Fields signature without page widget annotation.
    detached = _make_signed_pdf(
        MANDATE, tmp_path / "detached.pdf", attach_widget=False, signer=None, field_name="HiddenSig",
    )
    dinfo = pdfsec.inspect(detached)
    assert len(dinfo["signed"]) == 1
    assert dinfo["signed"][0]["field"] == "HiddenSig"
    assert dinfo["signed"][0]["signer_name_if_cheap"] is None
    assert dinfo["signed"][0]["covers_whole_file_at_signing"] is True

    # Partial ByteRange that does not reach %%EOF or EOF.
    partial = _make_signed_pdf(MANDATE, tmp_path / "partial.pdf", partial_byte_range=True)
    pinfo = pdfsec.inspect(partial)
    assert len(pinfo["signed"]) == 1
    assert pinfo["signed"][0]["covers_whole_file_at_signing"] is False
    assert pinfo["signed"][0]["revision_end"] < partial.stat().st_size

    # Multi-signature: certifying DocMDP P=2 in rev 1 + approval signature in rev 2.
    multi = tmp_path / "multi.pdf"
    _make_signed_pdf(MANDATE, multi, docmdp=2, signer="Certifier", field_name="CertSig")
    rev1_end = multi.stat().st_size
    _make_signed_pdf(multi, multi, docmdp=None, signer="Cosigner", field_name="Cosig", append_existing=True)
    rev2_end = multi.stat().st_size
    assert rev2_end > rev1_end
    minfo = pdfsec.inspect(multi)
    assert minfo["docmdp"] == 2
    assert len(minfo["signed"]) == 2
    by_field = {s["field"]: s for s in minfo["signed"]}
    assert by_field["CertSig"]["revision_end"] == rev1_end
    assert by_field["CertSig"]["covers_whole_file_at_signing"] is True
    assert by_field["CertSig"]["signer_name_if_cheap"] == "Certifier"
    assert by_field["Cosig"]["revision_end"] == rev2_end
    assert by_field["Cosig"]["covers_whole_file_at_signing"] is True
    assert by_field["Cosig"]["signer_name_if_cheap"] == "Cosigner"

    # inspector.survey + summarize pick up signatures accurately.
    surv = inspector.survey(str(multi))
    assert surv["security"]["docmdp"] == 2
    assert inspector.summarize(surv)["signed"] is True


@pytest.mark.parametrize("docmdp", [1, 2, 3])
def test_inspect_docmdp_levels(tmp_path, docmdp):
    p = _make_signed_pdf(MANDATE, tmp_path / f"docmdp_{docmdp}.pdf", docmdp=docmdp)
    info = pdfsec.inspect(p)
    assert info["docmdp"] == docmdp
    assert len(info["signed"]) == 1
    assert info["signed"][0]["covers_whole_file_at_signing"] is True


@pytest.mark.parametrize(
    "enc",
    [
        pymupdf.PDF_ENCRYPT_AES_256,
        pymupdf.PDF_ENCRYPT_AES_128,
        pymupdf.PDF_ENCRYPT_RC4_128,
        pymupdf.PDF_ENCRYPT_RC4_40,
    ],
)
def test_inspect_owner_password_encryption_and_permissions(tmp_path, enc):
    perms_mask = pymupdf.PDF_PERM_PRINT | pymupdf.PDF_PERM_FORM
    enc_pdf = _make_encrypted_pdf(MANDATE, tmp_path / f"enc_{enc}.pdf", permissions=perms_mask, encryption=enc)
    info = pdfsec.inspect(enc_pdf)
    assert info["encrypted"] is True
    assert info["needs_pass"] is False
    assert info["permissions"]["print"] is True
    assert info["permissions"]["fill_forms"] is True
    assert info["permissions"]["modify"] is False
    assert info["permissions"]["annotate"] is False
    assert info["permissions"]["extract"] is False
    assert info["permissions"]["assemble"] is False

    # inspector.survey also detects owner-password-only encryption.
    surv = inspector.survey(str(enc_pdf))
    assert surv["encrypted"] is True
    assert surv["needs_pass"] is False

    # User-password PDF reports needs_pass=True and all permissions False.
    locked = _make_encrypted_pdf(
        MANDATE, tmp_path / f"locked_{enc}.pdf", permissions=pymupdf.PDF_PERM_PRINT, user_pw="u123", encryption=enc,
    )
    linfo = pdfsec.inspect(locked)
    assert linfo["encrypted"] is True
    assert linfo["needs_pass"] is True
    assert linfo["signed"] == [] and linfo["docmdp"] is None
    assert not any(linfo["permissions"].values())


# ------------------------------------------------------------------ policy matrix tests
def test_policy_matrix_signatures_and_permissions(tmp_path):
    locked = _make_encrypted_pdf(MANDATE, tmp_path / "locked.pdf", permissions=0, user_pw="pw")
    for op in pdfsec.ALL_OPERATIONS:
        d = pdfsec.check(locked, op)
        assert not d.allowed and d.reason_code == pdfsec.REASON_NEEDS_PASS

    # Non-incremental save on signed PDF always refused.
    signed_plain = _make_signed_pdf(MANDATE, tmp_path / "signed_plain.pdf")
    for op in pdfsec.ALL_OPERATIONS:
        d_noninc = pdfsec.check(signed_plain, op, incremental=False)
        assert not d_noninc.allowed and d_noninc.reason_code == pdfsec.REASON_SIGNED_NON_INCREMENTAL
        d_inc = pdfsec.check(signed_plain, op, incremental=True)
        assert d_inc.allowed
        assert pdfsec.WARN_SIGNED_MESSAGE in d_inc.warnings

    # DocMDP P=1: refuse everything.
    p1 = _make_signed_pdf(MANDATE, tmp_path / "p1.pdf", docmdp=1)
    for op in pdfsec.ALL_OPERATIONS:
        d = pdfsec.check(p1, op)
        assert not d.allowed and d.reason_code == pdfsec.REASON_SIGNED_DOCMDP_1

    # DocMDP P=2: allow fill/stamp with warning; refuse annotate/edit_text/edit_printed/raster_edit/review_apply/modify.
    p2 = _make_signed_pdf(MANDATE, tmp_path / "p2.pdf", docmdp=2)
    caps2 = pdfsec.capabilities(p2)
    assert caps2["warnings"] == [pdfsec.WARN_SIGNED_MESSAGE]
    for op in (pdfsec.OP_FILL, pdfsec.OP_STAMP):
        assert caps2["operations"][op]["allowed"] is True
        assert pdfsec.WARN_SIGNED_MESSAGE in caps2["operations"][op]["warnings"]
    for op in (
        pdfsec.OP_ANNOTATE,
        pdfsec.OP_EDIT_TEXT,
        pdfsec.OP_EDIT_PRINTED,
        pdfsec.OP_RASTER_EDIT,
        pdfsec.OP_REVIEW_APPLY,
        pdfsec.OP_MODIFY,
    ):
        assert caps2["operations"][op]["allowed"] is False
        assert caps2["operations"][op]["reason_code"] == pdfsec.REASON_SIGNED_DOCMDP_2

    # DocMDP P=3: allow fill/stamp/annotate with warning; refuse edits/raster/review/modify.
    p3 = _make_signed_pdf(MANDATE, tmp_path / "p3.pdf", docmdp=3)
    for op in (pdfsec.OP_FILL, pdfsec.OP_STAMP, pdfsec.OP_ANNOTATE):
        d = pdfsec.check(p3, op)
        assert d.allowed and pdfsec.WARN_SIGNED_MESSAGE in d.warnings
    for op in (
        pdfsec.OP_EDIT_TEXT,
        pdfsec.OP_EDIT_PRINTED,
        pdfsec.OP_RASTER_EDIT,
        pdfsec.OP_REVIEW_APPLY,
        pdfsec.OP_MODIFY,
    ):
        d = pdfsec.check(p3, op)
        assert not d.allowed and d.reason_code == pdfsec.REASON_SIGNED_DOCMDP_3

    # Owner-password-only permission combinations.
    none_perm = _make_encrypted_pdf(MANDATE, tmp_path / "perm_none.pdf", permissions=pymupdf.PDF_PERM_PRINT)
    assert pdfsec.check(none_perm, pdfsec.OP_FILL).reason_code == pdfsec.REASON_PERM_NO_FILL_FORMS
    assert pdfsec.check(none_perm, pdfsec.OP_STAMP).reason_code == pdfsec.REASON_PERM_NO_FILL_FORMS
    assert pdfsec.check(none_perm, pdfsec.OP_ANNOTATE).reason_code == pdfsec.REASON_PERM_NO_ANNOTATE
    for op in (pdfsec.OP_EDIT_TEXT, pdfsec.OP_EDIT_PRINTED, pdfsec.OP_RASTER_EDIT, pdfsec.OP_REVIEW_APPLY, pdfsec.OP_MODIFY):
        assert pdfsec.check(none_perm, op).reason_code == pdfsec.REASON_PERM_NO_MODIFY

    form_perm = _make_encrypted_pdf(MANDATE, tmp_path / "perm_form.pdf", permissions=pymupdf.PDF_PERM_PRINT | pymupdf.PDF_PERM_FORM)
    assert pdfsec.check(form_perm, pdfsec.OP_FILL).allowed is True
    assert pdfsec.check(form_perm, pdfsec.OP_STAMP).allowed is True
    assert pdfsec.check(form_perm, pdfsec.OP_ANNOTATE).reason_code == pdfsec.REASON_PERM_NO_ANNOTATE
    for op in (pdfsec.OP_EDIT_TEXT, pdfsec.OP_EDIT_PRINTED, pdfsec.OP_RASTER_EDIT, pdfsec.OP_REVIEW_APPLY):
        assert pdfsec.check(form_perm, op).reason_code == pdfsec.REASON_PERM_NO_MODIFY

    annot_perm = _make_encrypted_pdf(MANDATE, tmp_path / "perm_annot.pdf", permissions=pymupdf.PDF_PERM_PRINT | pymupdf.PDF_PERM_ANNOTATE)
    assert pdfsec.check(annot_perm, pdfsec.OP_FILL).allowed is True
    assert pdfsec.check(annot_perm, pdfsec.OP_STAMP).allowed is True
    assert pdfsec.check(annot_perm, pdfsec.OP_ANNOTATE).allowed is True
    for op in (pdfsec.OP_EDIT_TEXT, pdfsec.OP_EDIT_PRINTED, pdfsec.OP_RASTER_EDIT, pdfsec.OP_REVIEW_APPLY):
        assert pdfsec.check(annot_perm, op).reason_code == pdfsec.REASON_PERM_NO_MODIFY

    mod_perm = _make_encrypted_pdf(
        MANDATE, tmp_path / "perm_mod.pdf",
        permissions=pymupdf.PDF_PERM_PRINT | pymupdf.PDF_PERM_MODIFY | pymupdf.PDF_PERM_FORM | pymupdf.PDF_PERM_ANNOTATE,
    )
    for op in pdfsec.ALL_OPERATIONS:
        d = pdfsec.check(mod_perm, op)
        assert d.allowed is True and d.warnings == ()

    with pytest.raises(ValueError, match="unknown security operation"):
        pdfsec.check(MANDATE, "not_a_real_op")


# ------------------------------------------------------------------ end-to-end signed PDF enforcement
def test_e2e_signed_approval_allows_incremental_with_warning(forms_dir, tmp_path):
    src_native = forms_dir / "form01-native.pdf"
    signed_native = _make_signed_pdf(src_native, tmp_path / "signed_native.pdf", docmdp=None, signer="SignerA")
    orig_bytes = signed_native.read_bytes()

    dst_fill = tmp_path / "filled.pdf"
    with pytest.warns(pdfsec.SignedDocumentWarning, match="viewers will show the document changed after signing"):
        fill.fill(str(signed_native), str(dst_fill), {"성명": "홍길동"})
    assert dst_fill.read_bytes().startswith(orig_bytes)
    assert pdfsec.last_warnings() == [pdfsec.WARN_SIGNED_MESSAGE]
    after = pdfsec.inspect(dst_fill)
    assert len(after["signed"]) == 1
    assert after["signed"][0]["revision_end"] == len(orig_bytes)
    assert after["signed"][0]["covers_whole_file_at_signing"] is True

    # Signed scanned PDF (approval only, no DocMDP) allows clone_edit incrementally with warning.
    src_scan = forms_dir / "form04-scan-jpeg300-ocr.pdf"
    signed_scan = _make_signed_pdf(src_scan, tmp_path / "signed_scan.pdf", docmdp=None)
    scan_bytes = signed_scan.read_bytes()
    with pymupdf.open(signed_scan) as d:
        rect = pymupdf.Rect(next(w[:4] for w in d[0].get_text("words") if w[4] == "2026년"))
    dst_edit = tmp_path / "scan_edited.pdf"
    with pytest.warns(pdfsec.SignedDocumentWarning, match="viewers will show the document changed after signing"):
        rep = clone_edit.edit_printed(str(signed_scan), str(dst_edit), 1, rect, "2025년")
    assert rep["warnings"] == [pdfsec.WARN_SIGNED_MESSAGE]
    assert dst_edit.read_bytes().startswith(scan_bytes)


def test_e2e_signed_docmdp_1_refuses_all_operations(forms_dir, tmp_path):
    p1_native = _make_signed_pdf(forms_dir / "form01-native.pdf", tmp_path / "p1_native.pdf", docmdp=1)
    p1_scan = _make_signed_pdf(forms_dir / "form04-scan-jpeg300-ocr.pdf", tmp_path / "p1_scan.pdf", docmdp=1)
    art, _ = stamp.extract_stamp(SEAL)
    with pymupdf.open(p1_native) as d:
        f0 = detect_fields(d, 0)[0]
    nat_rect, _ = _first_word_rect(p1_native)
    with pymupdf.open(p1_scan) as d:
        scan_rect = pymupdf.Rect(next(w[:4] for w in d[0].get_text("words") if w[4] == "2026년"))

    for label, fn in [
        ("fill", lambda out: fill.fill(str(p1_native), str(out), {f0.id: "홍길동"}, fields=[f0])),
        ("stamp", lambda out: stamp.place_stamp(p1_native, out, art, rect=(50, 50, 90, 90))),
        ("session", lambda out: session.apply(p1_native, out, [session.Entry(f0, "홍길동")])),
        ("acroform", lambda out: acroform.make_fillable(str(p1_native), str(out), fields=[f0])),
        ("native_edit", lambda out: native_edit.edit_text(str(p1_native), str(out), 1, nat_rect, "수정")),
        ("clone_edit", lambda out: clone_edit.edit_printed(str(p1_scan), str(out), 1, scan_rect, "2025년")),
        ("review_apply", lambda out: ocr_review.apply(str(p1_scan), str(out), [])),
    ]:
        out = tmp_path / f"p1_out_{label}.pdf"
        with pytest.raises(pdfsec.SecurityError) as exc_info:
            fn(out)
        assert exc_info.value.code == pdfsec.REASON_SIGNED_DOCMDP_1, label
        assert not out.exists(), label


def test_e2e_signed_docmdp_2_and_3_per_operation(forms_dir, tmp_path):
    p2_native = _make_signed_pdf(forms_dir / "form01-native.pdf", tmp_path / "p2_native.pdf", docmdp=2)
    p2_scan = _make_signed_pdf(forms_dir / "form04-scan-jpeg300-ocr.pdf", tmp_path / "p2_scan.pdf", docmdp=2)
    p3_native = _make_signed_pdf(forms_dir / "form01-native.pdf", tmp_path / "p3_native.pdf", docmdp=3)
    p3_scan = _make_signed_pdf(forms_dir / "form04-scan-jpeg300-ocr.pdf", tmp_path / "p3_scan.pdf", docmdp=3)
    art, _ = stamp.extract_stamp(SEAL)

    with pymupdf.open(p2_native) as d:
        nat_fields = detect_fields(d, 0)
    nat_rect, _ = _first_word_rect(p2_native)
    with pymupdf.open(p2_scan) as d:
        scan_fields = detect_fields(d, 0)
        scan_rect = pymupdf.Rect(next(w[:4] for w in d[0].get_text("words") if w[4] == "2026년"))

    # DocMDP P=2: native fill, native stamp, native session ALLOWED with warning & byte prefix preserved.
    out_fill = tmp_path / "p2_filled.pdf"
    with pytest.warns(pdfsec.SignedDocumentWarning):
        fill.fill(str(p2_native), str(out_fill), {nat_fields[0].id: "홍길동"}, fields=nat_fields)
    assert out_fill.read_bytes().startswith(p2_native.read_bytes())

    out_stamp = tmp_path / "p2_stamped.pdf"
    with pytest.warns(pdfsec.SignedDocumentWarning):
        stamp.place_stamp(p2_native, out_stamp, art, rect=(50, 50, 90, 90))
    assert out_stamp.read_bytes().startswith(p2_native.read_bytes())

    out_sess = tmp_path / "p2_session.pdf"
    with pytest.warns(pdfsec.SignedDocumentWarning):
        session.apply(p2_native, out_sess, [session.Entry(nat_fields[0], "홍길동")])
    assert out_sess.read_bytes().startswith(p2_native.read_bytes())

    # DocMDP P=2: printed-text edit, scan fill/stamp/clone_edit, review apply, and annotations REFUSED.
    for label, fn in [
        ("native_edit", lambda out: native_edit.edit_text(str(p2_native), str(out), 1, nat_rect, "변경")),
        ("clone_edit", lambda out: clone_edit.edit_printed(str(p2_scan), str(out), 1, scan_rect, "2025년")),
        ("scan_fill", lambda out: fill.fill(str(p2_scan), str(out), {scan_fields[0].id: "홍길동"}, fields=scan_fields)),
        ("scan_stamp", lambda out: stamp.place_stamp(p2_scan, out, art, rect=(50, 50, 90, 90))),
        ("review_apply", lambda out: ocr_review.apply(str(p2_scan), str(out), [])),
        ("acroform", lambda out: acroform.make_fillable(str(p2_native), str(out), fields=[nat_fields[0]])),
    ]:
        out = tmp_path / f"p2_bad_{label}.pdf"
        with pytest.raises(pdfsec.SecurityError) as exc_info:
            fn(out)
        assert exc_info.value.code == pdfsec.REASON_SIGNED_DOCMDP_2, label
        assert not out.exists(), label

    # DocMDP P=3: annotations (acroform.make_fillable) ALLOWED; printed/scan/review still REFUSED.
    out_acro = tmp_path / "p3_acro.pdf"
    with pytest.warns(pdfsec.SignedDocumentWarning):
        acroform.make_fillable(str(p3_native), str(out_acro), fields=[nat_fields[0]])
    assert out_acro.read_bytes().startswith(p3_native.read_bytes())

    for label, fn in [
        ("native_edit", lambda out: native_edit.edit_text(str(p3_native), str(out), 1, nat_rect, "변경")),
        ("clone_edit", lambda out: clone_edit.edit_printed(str(p3_scan), str(out), 1, scan_rect, "2025년")),
        ("scan_fill", lambda out: fill.fill(str(p3_scan), str(out), {scan_fields[0].id: "홍길동"}, fields=scan_fields)),
        ("review_apply", lambda out: ocr_review.apply(str(p3_scan), str(out), [])),
    ]:
        out = tmp_path / f"p3_bad_{label}.pdf"
        with pytest.raises(pdfsec.SecurityError) as exc_info:
            fn(out)
        assert exc_info.value.code == pdfsec.REASON_SIGNED_DOCMDP_3, label
        assert not out.exists(), label


def test_e2e_mixed_pdf_raster_edit_caught_at_save_incremental(forms_dir, tmp_path):
    """On a mixed native+scan PDF with DocMDP P=2, raster re-encode is still blocked at save_incremental."""
    mixed = _make_mixed_native_and_scan(forms_dir, tmp_path / "mixed.pdf")
    signed_mixed = _make_signed_pdf(mixed, tmp_path / "signed_mixed.pdf", docmdp=2)
    dst = tmp_path / "mixed_out.pdf"
    with pytest.warns(pdfsec.SignedDocumentWarning):
        with overlay.open_copy(str(signed_mixed), str(dst), operation=pdfsec.OP_FILL) as doc:
            scan_xref = placements(doc[1])[-1].xref
            px = overlay.decode_pixels(doc, scan_xref)
            px[10:20, 10:20] = 0
            overlay.reencode_in_place(doc, scan_xref, px)
            with pytest.raises(pdfsec.SecurityError) as exc_info:
                overlay.save_incremental(doc)
            assert exc_info.value.code == pdfsec.REASON_SIGNED_DOCMDP_2


# ------------------------------------------------------------------ end-to-end encrypted PDF enforcement
def test_e2e_needs_pass_refused(forms_dir, tmp_path):
    locked = _make_encrypted_pdf(
        forms_dir / "form01-native.pdf", tmp_path / "locked.pdf", permissions=pymupdf.PDF_PERM_PRINT, user_pw="pw",
    )
    out = tmp_path / "out.pdf"
    with pytest.raises(pdfsec.SecurityError) as exc_info:
        overlay.open_copy(str(locked), str(out))
    assert exc_info.value.code == pdfsec.REASON_NEEDS_PASS
    assert not out.exists()


def test_e2e_owner_password_permissions_and_encryption_preserved(forms_dir, tmp_path):
    art, _ = stamp.extract_stamp(SEAL)
    src_native = forms_dir / "form01-native.pdf"
    src_scan = forms_dir / "form04-scan-jpeg300-ocr.pdf"
    with pymupdf.open(src_native) as d:
        nat_fields = detect_fields(d, 0)
    nat_rect, _ = _first_word_rect(src_native)
    with pymupdf.open(src_scan) as d:
        scan_fields = detect_fields(d, 0)
        scan_rect = pymupdf.Rect(next(w[:4] for w in d[0].get_text("words") if w[4] == "2026년"))

    # 1. Print-only (modify=False, fill_forms=False, annotate=False): everything refused.
    enc_print_nat = _make_encrypted_pdf(src_native, tmp_path / "print_nat.pdf", permissions=pymupdf.PDF_PERM_PRINT)
    enc_print_scan = _make_encrypted_pdf(src_scan, tmp_path / "print_scan.pdf", permissions=pymupdf.PDF_PERM_PRINT)
    for label, fn, expected_code in [
        ("fill", lambda o: fill.fill(str(enc_print_nat), str(o), {nat_fields[0].id: "홍길동"}, fields=nat_fields), pdfsec.REASON_PERM_NO_FILL_FORMS),
        ("stamp", lambda o: stamp.place_stamp(enc_print_nat, o, art, rect=(50, 50, 90, 90)), pdfsec.REASON_PERM_NO_FILL_FORMS),
        ("acroform", lambda o: acroform.make_fillable(str(enc_print_nat), str(o), fields=[nat_fields[0]]), pdfsec.REASON_PERM_NO_ANNOTATE),
        ("native_edit", lambda o: native_edit.edit_text(str(enc_print_nat), str(o), 1, nat_rect, "변경"), pdfsec.REASON_PERM_NO_MODIFY),
        ("clone_edit", lambda o: clone_edit.edit_printed(str(enc_print_scan), str(o), 1, scan_rect, "2025년"), pdfsec.REASON_PERM_NO_MODIFY),
        ("scan_fill", lambda o: fill.fill(str(enc_print_scan), str(o), {scan_fields[0].id: "홍길동"}, fields=scan_fields), pdfsec.REASON_PERM_NO_MODIFY),
        ("review_apply", lambda o: ocr_review.apply(str(enc_print_scan), str(o), []), pdfsec.REASON_PERM_NO_MODIFY),
    ]:
        out = tmp_path / f"print_out_{label}.pdf"
        with pytest.raises(pdfsec.SecurityError) as exc_info:
            fn(out)
        assert exc_info.value.code == expected_code, label
        assert not out.exists(), label

    # 2. Form-fill allowed (modify=False, fill_forms=True, annotate=False):
    #    native fill/stamp/session succeed AND preserve encryption + exact permissions + prefix;
    #    edits/scan/review/acroform refused.
    perms_form = pymupdf.PDF_PERM_PRINT | pymupdf.PDF_PERM_FORM
    enc_form_nat = _make_encrypted_pdf(src_native, tmp_path / "form_nat.pdf", permissions=perms_form)
    enc_form_scan = _make_encrypted_pdf(src_scan, tmp_path / "form_scan.pdf", permissions=perms_form)
    with pymupdf.open(enc_form_nat) as orig_doc:
        orig_perms = orig_doc.permissions
        orig_enc_meta = orig_doc.metadata["encryption"]

    out_fill = tmp_path / "form_filled.pdf"
    fill.fill(str(enc_form_nat), str(out_fill), {nat_fields[0].id: "홍길동"}, fields=nat_fields)
    assert out_fill.read_bytes().startswith(enc_form_nat.read_bytes())
    with pymupdf.open(out_fill) as saved:
        assert saved.permissions == orig_perms
        assert saved.metadata["encryption"] == orig_enc_meta
        assert "홍길동" in saved[0].get_text()
    after_info = pdfsec.inspect(out_fill)
    assert after_info["encrypted"] is True and after_info["needs_pass"] is False
    assert after_info["permissions"]["modify"] is False and after_info["permissions"]["fill_forms"] is True

    out_sess = tmp_path / "form_session.pdf"
    session.apply(enc_form_nat, out_sess, [session.Entry(nat_fields[0], "김철수")])
    assert out_sess.read_bytes().startswith(enc_form_nat.read_bytes())
    assert pdfsec.inspect(out_sess)["encrypted"] is True

    for label, fn, expected_code in [
        ("acroform", lambda o: acroform.make_fillable(str(enc_form_nat), str(o), fields=[nat_fields[0]]), pdfsec.REASON_PERM_NO_ANNOTATE),
        ("native_edit", lambda o: native_edit.edit_text(str(enc_form_nat), str(o), 1, nat_rect, "변경"), pdfsec.REASON_PERM_NO_MODIFY),
        ("clone_edit", lambda o: clone_edit.edit_printed(str(enc_form_scan), str(o), 1, scan_rect, "2025년"), pdfsec.REASON_PERM_NO_MODIFY),
        ("scan_fill", lambda o: fill.fill(str(enc_form_scan), str(o), {scan_fields[0].id: "홍길동"}, fields=scan_fields), pdfsec.REASON_PERM_NO_MODIFY),
        ("review_apply", lambda o: ocr_review.apply(str(enc_form_scan), str(o), []), pdfsec.REASON_PERM_NO_MODIFY),
    ]:
        out = tmp_path / f"form_bad_{label}.pdf"
        with pytest.raises(pdfsec.SecurityError) as exc_info:
            fn(out)
        assert exc_info.value.code == expected_code, label
        assert not out.exists(), label

    # 3. Annotate allowed (modify=False, fill_forms=False, annotate=True):
    #    native fill AND acroform.make_fillable succeed with encryption kept; edits/scan refused.
    perms_annot = pymupdf.PDF_PERM_PRINT | pymupdf.PDF_PERM_ANNOTATE
    enc_annot_nat = _make_encrypted_pdf(src_native, tmp_path / "annot_nat.pdf", permissions=perms_annot)
    out_annot_fill = tmp_path / "annot_filled.pdf"
    fill.fill(str(enc_annot_nat), str(out_annot_fill), {nat_fields[0].id: "홍길동"}, fields=nat_fields)
    assert out_annot_fill.read_bytes().startswith(enc_annot_nat.read_bytes())
    assert pdfsec.inspect(out_annot_fill)["encrypted"] is True

    out_annot_acro = tmp_path / "annot_acro.pdf"
    acroform.make_fillable(str(enc_annot_nat), str(out_annot_acro), fields=[nat_fields[0]])
    assert out_annot_acro.read_bytes().startswith(enc_annot_nat.read_bytes())
    assert pdfsec.inspect(out_annot_acro)["encrypted"] is True

    # 4. Modify allowed: scan edits & printed edits succeed AND keep encryption intact.
    perms_mod = pymupdf.PDF_PERM_PRINT | pymupdf.PDF_PERM_MODIFY | pymupdf.PDF_PERM_FORM
    enc_mod_scan = _make_encrypted_pdf(src_scan, tmp_path / "mod_scan.pdf", permissions=perms_mod)
    out_mod_scan = tmp_path / "mod_scan_edited.pdf"
    clone_edit.edit_printed(str(enc_mod_scan), str(out_mod_scan), 1, scan_rect, "2025년")
    assert out_mod_scan.read_bytes().startswith(enc_mod_scan.read_bytes())
    mod_after = pdfsec.inspect(out_mod_scan)
    assert mod_after["encrypted"] is True and mod_after["permissions"]["modify"] is True
