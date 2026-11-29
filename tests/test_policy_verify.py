"""Tests for agency mode editable-region policies and submission verification."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

from pdf_patch import acroform, cli, overlay, policy, provenance, verify
from pdf_patch.fields import detect_fields
from pdf_patch.fill import fill
from pdf_patch.policy import Policy, PolicyField


def _legit(rep: dict) -> bool:
    """A legitimate scanned fill passes when local OCR can compare drawn and hidden text. Without OCR the
    verifier must say "cannot confirm" (never pass, never fail) and nothing outside the fields may differ."""
    from pdf_patch import ocr
    if ocr.available():
        assert rep["ok"] is True, rep
        return True
    assert rep["status"] == "unverifiable", rep
    assert {v["code"] for v in rep["violations"]} == {"value_not_visually_confirmable"}, rep["violations"]
    return False


def _rect_intersects(a: list[float], b: list[float], pad: float = 2.0) -> bool:
    ra = pymupdf.Rect(a) + (-pad, -pad, pad, pad)
    rb = pymupdf.Rect(b)
    return not (ra & rb).is_empty


# ------------------------------------------------------------------ Policy model & validation
def test_policy_json_roundtrip_and_validation(tmp_path):
    pf1 = PolicyField(
        name="성명",
        page=1,
        rect=[140.0, 120.0, 300.0, 150.0],
        kind="text",
        required=True,
        max_len=20,
    )
    pf2 = PolicyField(
        name="주민등록번호",
        page=1,
        rect=[380.0, 120.0, 535.0, 150.0],
        kind="rrn",
        required=True,
    )
    pf3 = PolicyField(
        name="연락처",
        page=1,
        rect=[140.0, 180.0, 300.0, 210.0],
        kind="text",
        pattern=r"010-\d{4}-\d{4}",
    )
    pol = Policy(issuer="○○장학재단 & 본부", created="2026-11-29T00:00:00Z", fields=[pf1, pf2, pf3])

    roundtrip = Policy.from_json(pol.to_json())
    assert roundtrip == pol
    assert roundtrip.canonical_json() == pol.canonical_json()

    pfile = tmp_path / "policy.json"
    pol.save_json(pfile)
    assert Policy.load_json(pfile) == pol

    # Validation failures
    with pytest.raises(ValueError):
        PolicyField(name="  ", page=1, rect=[0, 0, 10, 10])
    with pytest.raises(ValueError):
        PolicyField(name="bad_page", page=0, rect=[0, 0, 10, 10])
    with pytest.raises(ValueError):
        PolicyField(name="bool_page", page=True, rect=[0, 0, 10, 10])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PolicyField(name="bad_rect", page=1, rect=[10, 10, 10, 20])
    with pytest.raises(ValueError):
        PolicyField(name="bad_kind", page=1, rect=[0, 0, 10, 10], kind="email")
    with pytest.raises(ValueError):
        PolicyField(name="bad_regex", page=1, rect=[0, 0, 10, 10], pattern="[unclosed")
    with pytest.raises(ValueError):
        PolicyField(name="bad_maxlen", page=1, rect=[0, 0, 10, 10], max_len=0)
    with pytest.raises(ValueError):
        Policy(version=2, fields=[])
    with pytest.raises(ValueError):
        Policy(fields=[pf1, PolicyField(name="성명", page=1, rect=[10, 10, 20, 20])])
    with pytest.raises(ValueError):
        Policy.from_json("{not json")


def test_validate_values_all_kinds_and_privacy():
    pol = Policy(
        issuer="테스트기관",
        fields=[
            PolicyField(name="성명", page=1, rect=[0, 0, 50, 20], kind="text", required=True, max_len=5),
            PolicyField(name="주민번호", page=1, rect=[0, 20, 50, 40], kind="rrn", required=True),
            PolicyField(name="생년월일", page=1, rect=[0, 40, 50, 60], kind="date", required=True),
            PolicyField(name="금액", page=1, rect=[0, 60, 50, 80], kind="number", required=True),
            PolicyField(name="동의", page=1, rect=[0, 80, 20, 100], kind="checkbox", required=True),
            PolicyField(name="코드", page=1, rect=[0, 100, 50, 120], kind="text", pattern=r"[A-Z]{2}-\d{3}"),
        ],
    )

    # All valid (including masked RRNs and Korean date variants)
    for rrn in ("900101-1234567", "900101-1******", "900101-*******", "900101-123****", "900101-1●●●●●●"):
        for dt in ("2026-11-28", "2001. 3. 14.", "2026/05/01", "2026년 11월 28일", "20010314"):
            errs = policy.validate_values(
                pol,
                {"성명": "홍길동", "주민번호": rrn, "생년월일": dt, "금액": "2,500,000", "동의": "v", "코드": "KR-007"},
            )
            assert errs == [], (rrn, dt, errs)

    # Invalid RRNs
    for bad_rrn in ("9001011234567", "901301-1234567", "900230-1234567", "900101-123456", "900101-***1234"):
        errs = policy.validate_values(
            pol,
            {"성명": "홍길동", "주민번호": bad_rrn, "생년월일": "2026-11-28", "금액": "100", "동의": "v"},
        )
        assert any(e["field"] == "주민번호" and e["code"] == "kind" for e in errs), bad_rrn
        assert bad_rrn not in json.dumps(errs, ensure_ascii=False)

    # Invalid dates, numbers, max_len, pattern, required, unknown field — none leak values
    secret_bad = {
        "성명": "매우긴비밀이름입니다",
        "주민번호": "SECRET_RRN_999",
        "생년월일": "2026-02-30",
        "금액": "1,2",
        "동의": "아니오",
        "코드": "SECRET_CODE_BAD",
        "허가외칸": "SECRET_UNKNOWN",
    }
    errs = policy.validate_values(pol, secret_bad)
    codes = {(e["field"], e["code"]) for e in errs}
    assert ("성명", "max_len") in codes
    assert ("주민번호", "kind") in codes
    assert ("생년월일", "kind") in codes
    assert ("금액", "kind") in codes
    assert ("동의", "required") in codes
    assert ("코드", "pattern") in codes
    assert ("허가외칸", "unknown_field") in codes
    dumped = json.dumps(errs, ensure_ascii=False)
    for v in secret_bad.values():
        assert v not in dumped


# ------------------------------------------------------------------ Embed & read round-trip
@pytest.mark.parametrize("name", ["form01-native", "form02-scan-jpeg300", "form03-scan-ccitt200", "form04-scan-jpeg300-ocr"])
def test_policy_embed_read_roundtrip(forms_dir, tmp_path, name):
    src = forms_dir / f"{name}.pdf"
    dst = tmp_path / f"{name}.policy.pdf"

    assert policy.read(src) is None
    assert policy.read_policy_base(src) is None

    pol = policy.create_from_fields(src, None, issuer="○○장학재단 & <검증>")
    assert len(pol.fields) == 13
    pol.fields[0].required = True
    pol.fields[0].max_len = 20
    pol.fields[0].pattern = r"^[가-힣A-Za-z0-9 &<>]+$"

    info = policy.embed(src, dst, pol)
    assert dst.read_bytes().startswith(src.read_bytes())

    loaded = policy.read(dst)
    assert loaded == pol
    base = policy.read_policy_base(dst)
    assert base == info["policy_base"]
    assert base is not None and len(base) == 64

    # Embedding a second policy on top of an existing policy PDF must be rejected.
    with pytest.raises(ValueError, match="already contains"):
        policy.embed(dst, tmp_path / "double.pdf", pol)


# ------------------------------------------------------------------ Legitimate fills pass verify
def test_verify_legitimate_fill_native(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    filled_pdf = tmp_path / "submitted.pdf"

    pol = policy.create_from_fields(src, None, issuer="○○장학재단")
    by_name = {f.name: f for f in pol.fields}
    by_name["성명"].required = True
    by_name["성명"].max_len = 10
    by_name["생년월일"].required = True
    by_name["신청금액 원"].required = True
    by_name["연락처"].pattern = r"010-\d{4}-\d{4}"
    policy.embed(src, pol_pdf, pol)

    values = {
        "성명": "홍길동",
        "생년월일": "2001. 3. 14.",
        "연락처": "010-1234-5678",
        "신청금액": "2,500,000",
        "신규": "v",
        "월": "11",
        "일": "28",
    }
    fill(str(pol_pdf), str(filled_pdf), values)

    rep = verify.verify(filled_pdf, diff_png=tmp_path / "should_not_exist.png")
    assert rep["ok"] is True, rep
    assert rep["status"] == "pass"
    assert rep["revisions"]["history_present"] is True
    assert rep["revisions"]["policy_intact"] is True
    assert rep["pages"][0]["tolerance"] == 0
    assert rep["pages"][0]["max_outside_diff"] == 0
    assert rep["pages"][0]["print_outside_diff_pixels"] == 0
    assert rep["logs"]["ok"] is True
    assert rep["logs"]["post_policy_count"] == len(values)
    assert rep["diff_pngs"] == []
    assert not (tmp_path / "should_not_exist.png").exists()

    f_status = {f["name"]: f for f in rep["fields"]}
    assert f_status["성명"]["filled"] and f_status["성명"]["valid"] and f_status["성명"]["source"] == "text"
    assert f_status["생년월일"]["filled"] and f_status["생년월일"]["valid"]
    assert f_status["신청금액 원"]["filled"] and f_status["신청금액 원"]["valid"]
    assert f_status["신규"]["filled"] and f_status["신규"]["valid"] and f_status["신규"]["source"] == "ink"
    assert not f_status["계속"]["filled"] and f_status["계속"]["valid"]


def test_verify_legitimate_fill_scanned_lossless_ccitt(forms_dir, tmp_path):
    """Lossless CCITT scan filled with matched raster + hidden text passes at tolerance 0 with OCR confirmation."""
    src = forms_dir / "form03-scan-ccitt200.pdf"
    pol_pdf = tmp_path / "form03.issued.pdf"
    filled_pdf = tmp_path / "form03.submitted.pdf"

    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    pol = policy.create_from_fields(src, det, issuer="○○장학재단")
    pol.fields[0].required = True  # 성명
    pol.fields[1].required = True  # 생년월일
    pol.fields[1].kind = "date"
    pol.fields[7].required = True  # 신청금액
    pol.fields[7].kind = "number"
    policy.embed(src, pol_pdf, pol)

    values = {det[0].id: "홍길동", det[1].id: "2001. 3. 14.", det[7].id: "2,500,000", det[8].id: "v"}
    fill(str(pol_pdf), str(filled_pdf), values, fields=det)

    rep = verify.verify(filled_pdf)
    ocr_ok = _legit(rep)
    assert rep["pages"][0]["tolerance"] == 0
    assert rep["pages"][0]["max_outside_diff"] == 0
    f0 = rep["fields"][0]
    f8 = rep["fields"][8]
    assert f0["filled"] and f0["source"] == "hidden_text" and (f0["valid"] or not ocr_ok)
    assert f8["filled"] and f8["valid"] and f8["source"] == "ink"


def test_verify_legitimate_fill_scanned_lossless_flate_and_jpx(forms_dir, tmp_path):
    """Lossless Flate and reversible JPX scans filled via fill() pass strictly at tolerance 0."""
    src = forms_dir / "form03-scan-ccitt200.pdf"
    with pymupdf.open(src) as d:
        det = detect_fields(d, 0)
        img_xref = int(d[0].get_image_info(xrefs=True)[0]["xref"])
        px = overlay.decode_pixels(d, img_xref)
        pw, ph = d[0].rect.width, d[0].rect.height

    ih, iw = px.shape[:2]
    gray_im = Image.fromarray(px[..., 0], "L")
    rgb_im = gray_im.convert("RGB")

    # (a) Flate lossless grayscale scan
    flate_src = tmp_path / "flate_scan.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=pw, height=ph)
        ix = overlay.new_stream_object(
            doc,
            f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} /ColorSpace /DeviceGray /BitsPerComponent 8 >>",
            px[..., 0].tobytes(),
            compress=True,
        )
        overlay.place_image(doc, pg, ix, pymupdf.Matrix(pw, 0, 0, ph, 0, 0))
        doc.save(str(flate_src))

    flate_pol = tmp_path / "flate.issued.pdf"
    flate_filled = tmp_path / "flate.submitted.pdf"
    pol_f = policy.create_from_fields(flate_src, det, issuer="Flate기관")
    pol_f.fields[0].required = True
    pol_f.fields[1].required = True
    pol_f.fields[1].kind = "date"
    policy.embed(flate_src, flate_pol, pol_f)
    fill(str(flate_pol), str(flate_filled), {det[0].id: "홍길동", det[1].id: "2001. 3. 14."}, fields=det)
    rep_f = verify.verify(flate_filled)
    _legit(rep_f)
    assert rep_f["pages"][0]["tolerance"] == 0
    assert rep_f["pages"][0]["max_outside_diff"] == 0

    # (b) JPX scan (re-encoded losslessly via reversible JPEG 2000 / Flate)
    jpx_buf = io.BytesIO()
    rgb_im.save(jpx_buf, format="JPEG2000", quality_mode="rates", quality_layers=[20])
    jpx_src = tmp_path / "jpx_scan.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=pw, height=ph)
        ix = overlay.new_stream_object(
            doc,
            f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} /ColorSpace /DeviceRGB /BitsPerComponent 8 >>",
            jpx_buf.getvalue(),
            filter="/JPXDecode",
        )
        overlay.place_image(doc, pg, ix, pymupdf.Matrix(pw, 0, 0, ph, 0, 0))
        doc.save(str(jpx_src))

    jpx_pol = tmp_path / "jpx.issued.pdf"
    jpx_filled = tmp_path / "jpx.submitted.pdf"
    pol_j = policy.create_from_fields(jpx_src, det, issuer="JPX기관")
    pol_j.fields[0].required = True
    policy.embed(jpx_src, jpx_pol, pol_j)
    fill(str(jpx_pol), str(jpx_filled), {det[0].id: "홍길동"}, fields=det)
    rep_j = verify.verify(jpx_filled)
    _legit(rep_j)
    assert rep_j["pages"][0]["tolerance"] == 0
    assert rep_j["pages"][0]["max_outside_diff"] == 0


@pytest.mark.parametrize("name", ["form02-scan-jpeg300", "form04-scan-jpeg300-ocr"])
def test_verify_legitimate_fill_scanned_jpeg_acroform(forms_dir, tmp_path, name):
    """JPEG scans filled via AcroForm without touching the background image pass strictly at tolerance 0."""
    src = forms_dir / f"{name}.pdf"
    af_pdf = tmp_path / f"{name}.fillable.pdf"
    pol_pdf = tmp_path / f"{name}.issued.pdf"
    filled_pdf = tmp_path / f"{name}.submitted.pdf"

    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    acroform.make_fillable(str(src), str(af_pdf), fields=det)
    pol = policy.create_from_fields(af_pdf, det, issuer="○○장학재단")
    pol.fields[0].required = True  # 성명
    pol.fields[1].required = True  # 생년월일
    pol.fields[1].kind = "date"
    pol.fields[7].required = True  # 신청금액
    pol.fields[7].kind = "number"
    pol.fields[8].required = True  # 신규 checkbox
    policy.embed(af_pdf, pol_pdf, pol)

    with overlay.open_copy(str(pol_pdf), str(filled_pdf)) as doc:
        page = doc[0]
        widgets = list(page.widgets())
        for w, val in (
            (widgets[0], "홍길동"),
            (widgets[1], "2001. 3. 14."),
            (widgets[7], "2,500,000"),
            (widgets[8], True),
        ):
            w.field_value = val
            w.update()
        overlay.save_incremental(doc)

    rep = verify.verify(filled_pdf)
    assert rep["ok"] is True, rep
    assert rep["pages"][0]["tolerance"] == 0
    assert rep["pages"][0]["max_outside_diff"] == 0
    assert rep["fields"][0]["filled"] and rep["fields"][0]["source"] == "acroform"
    assert rep["fields"][8]["filled"] and rep["fields"][8]["source"] == "acroform"


@pytest.mark.parametrize("name", ["form02-scan-jpeg300", "form04-scan-jpeg300-ocr"])
def test_verify_legitimate_fill_scanned_jpeg(forms_dir, tmp_path, name):
    """Legitimate raster fill on JPEG scans must pass at tolerance 0 with block-preserving DCT write."""
    src = forms_dir / f"{name}.pdf"
    pol_pdf = tmp_path / f"{name}.issued.pdf"
    filled_pdf = tmp_path / f"{name}.submitted.pdf"

    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    pol = policy.create_from_fields(src, det, issuer="○○장학재단")
    pol.fields[0].required = True  # 성명
    pol.fields[1].required = True  # 생년월일
    pol.fields[1].kind = "date"
    pol.fields[7].required = True  # 신청금액
    pol.fields[7].kind = "number"
    policy.embed(src, pol_pdf, pol)

    values = {det[0].id: "홍길동", det[1].id: "2001. 3. 14.", det[7].id: "2,500,000", det[8].id: "v"}
    fill(str(pol_pdf), str(filled_pdf), values, fields=det)

    rep = verify.verify(filled_pdf)
    ocr_ok = _legit(rep)
    assert rep["pages"][0]["tolerance"] == 0
    assert rep["pages"][0]["max_outside_diff"] == 0
    assert rep["pages"][0]["print_outside_diff_pixels"] == 0
    for i in (0, 1, 7):
        assert rep["fields"][i]["filled"] and (rep["fields"][i]["valid"] or not ocr_ok)


def test_verify_dct_sof_mcu_grid_and_block_preserving_edit(tmp_path):
    """Verifier computes MCU grid directly from base JPEG SOF header (8x8, 16x8, 16x16) and enforces exact 0 outside."""
    # Direct SOF header parser unit checks across sampling factors.
    for mode, subsampling, expected_mcu in (
        ("L", 0, (8, 8)),
        ("RGB", 0, (8, 8)),     # 4:4:4 -> Hmax=1, Vmax=1
        ("RGB", 1, (16, 8)),    # 4:2:2 -> Hmax=2, Vmax=1
        ("RGB", 2, (16, 16)),   # 4:2:0 -> Hmax=2, Vmax=2
    ):
        buf = io.BytesIO()
        im = Image.new(mode, (64, 64), 240 if mode == "L" else (240, 240, 240))
        im.save(buf, format="JPEG", quality=90, subsampling=subsampling)
        assert verify._parse_jpeg_mcu_size(buf.getvalue()) == expected_mcu
    assert verify._parse_jpeg_mcu_size(b"not a jpeg") is None
    assert verify._parse_jpeg_mcu_size(b"\xff\xd8\xff\xda") is None

    # End-to-end 16x16 (4:2:0) JPEG block-preserving edit:
    # A uniform flat-color background outside edited MCUs round-trips through matched-qtable JPEG with 0 native diff.
    w_px, h_px = 320, 320
    pw, ph = 320.0, 320.0  # 1 px == 1 pt so coordinates map 1:1
    base_arr = np.full((h_px, w_px, 3), 240, dtype=np.uint8)
    buf0 = io.BytesIO()
    Image.fromarray(base_arr, "RGB").save(buf0, format="JPEG", quality=85, subsampling=2)
    base_jpg = buf0.getvalue()
    assert verify._parse_jpeg_mcu_size(base_jpg) == (16, 16)

    src_pdf = tmp_path / "dct420.pdf"
    with pymupdf.open() as doc:
        pg = doc.new_page(width=pw, height=ph)
        ix = overlay.new_stream_object(
            doc,
            f"<< /Type /XObject /Subtype /Image /Width {w_px} /Height {h_px} /ColorSpace /DeviceRGB /BitsPerComponent 8 >>",
            base_jpg,
            filter="/DCTDecode",
        )
        overlay.place_image(doc, pg, ix, pymupdf.Matrix(pw, 0, 0, ph, 0, 0))
        doc.save(str(src_pdf))

    # Field rect [68, 68, 124, 92] intersects 16x16 MCUs covering [64, 64, 128, 96].
    pol = Policy(
        issuer="MCU검증기관",
        fields=[PolicyField(name="비고", page=1, rect=[68.0, 68.0, 124.0, 92.0], kind="text")],
    )
    pol_pdf = tmp_path / "dct420.issued.pdf"
    policy.embed(src_pdf, pol_pdf, pol)

    # Case A: Edit inside the boundary MCU [64..68) (outside pf.rect, INSIDE base 16x16 MCU grid) -> PASS.
    ok_pdf = tmp_path / "dct420.ok.pdf"
    with overlay.open_copy(str(pol_pdf), str(ok_pdf)) as doc:
        ix = int(doc[0].get_image_info(xrefs=True)[0]["xref"])
        jp = overlay.jpeg_params(doc, ix)
        px = overlay.decode_pixels(doc, ix)
        px[65:95, 65:127] = 40  # touches MCU collar [64..68), strictly inside [64..128) x [64..96)
        jb = overlay._encode_jpeg(px, 3, jp)
        doc.update_stream(ix, jb, compress=False)
        doc.xref_set_key(ix, "Filter", "/DCTDecode")
        overlay.save_incremental(doc)

    rep_ok = verify.verify(ok_pdf)
    assert rep_ok["ok"] is True, rep_ok
    assert rep_ok["pages"][0]["tolerance"] == 0
    assert rep_ok["pages"][0]["max_outside_diff"] == 0

    # Case B: Edit inside adjacent MCU [48..64) (strictly OUTSIDE base 16x16 MCU grid [64..128)) -> FAIL.
    bad_pdf = tmp_path / "dct420.bad.pdf"
    with overlay.open_copy(str(pol_pdf), str(bad_pdf)) as doc:
        ix = int(doc[0].get_image_info(xrefs=True)[0]["xref"])
        jp = overlay.jpeg_params(doc, ix)
        px = overlay.decode_pixels(doc, ix)
        px[65:75, 50:60] = 40  # outside [64..128) MCU boundary
        jb = overlay._encode_jpeg(px, 3, jp)
        doc.update_stream(ix, jb, compress=False)
        doc.xref_set_key(ix, "Filter", "/DCTDecode")
        overlay.save_incremental(doc)

    rep_bad = verify.verify(bad_pdf)
    assert rep_bad["ok"] is False
    codes = {v["code"] for v in rep_bad["violations"]}
    assert "background_reencoded" in codes
    assert "outside_edit" in codes


@pytest.mark.parametrize("rot", [90, 180, 270])
def test_verify_rotated_form_pass_and_outside_fail(forms_dir, tmp_path, rot):
    src = forms_dir / f"form01-rot{rot}-native.pdf"
    pol_pdf = tmp_path / f"rot{rot}.issued.pdf"
    ok_pdf = tmp_path / f"rot{rot}.ok.pdf"
    bad_pdf = tmp_path / f"rot{rot}.bad.pdf"

    pol = policy.create_from_fields(src, None, issuer="회전테스트")
    pol.fields[0].required = True
    policy.embed(src, pol_pdf, pol)

    fill(str(pol_pdf), str(ok_pdf), {"성명": "홍길동", "신규": "v"})
    rep_ok = verify.verify(ok_pdf)
    assert rep_ok["ok"] is True, rep_ok

    # Draw a dark patch outside all allowed fields (unrotated page space).
    tamper_unrot = pymupdf.Rect(20, 20, 60, 45)
    with overlay.open_copy(str(ok_pdf), str(bad_pdf)) as doc:
        doc[0].draw_rect(tamper_unrot, color=(0, 0, 0), fill=(0, 0, 0))
        overlay.save_incremental(doc)

    diff_png = tmp_path / f"rot{rot}.diff.png"
    rep_bad = verify.verify(bad_pdf, diff_png=diff_png)
    assert rep_bad["ok"] is False
    outside = [v for v in rep_bad["violations"] if v["code"] == "outside_edit"]
    assert outside
    assert any(_rect_intersects(r["rect"], list(tamper_unrot), pad=2.0) for r in outside[0]["regions"])
    assert diff_png.exists()


def test_verify_acroform_fill_passes(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    af_pdf = tmp_path / "fillable.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    filled_pdf = tmp_path / "filled.pdf"

    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    acroform.make_fillable(str(src), str(af_pdf), fields=det)
    pol = policy.create_from_fields(af_pdf, det, issuer="AcroForm기관")
    by_name = {f.name: f for f in pol.fields}
    by_name["성명"].required = True
    by_name["신규"].required = True
    policy.embed(af_pdf, pol_pdf, pol)

    with overlay.open_copy(str(pol_pdf), str(filled_pdf)) as doc:
        for w in doc[0].widgets():
            if w.field_name == "성명":
                w.field_value = "홍길동"
                w.update()
            elif w.field_name == "신규":
                w.field_value = True
                w.update()
        overlay.save_incremental(doc)

    rep = verify.verify(filled_pdf)
    assert rep["ok"] is True, rep
    f_status = {f["name"]: f for f in rep["fields"]}
    assert f_status["성명"]["filled"] and f_status["성명"]["source"] == "acroform"
    assert f_status["신규"]["filled"] and f_status["신규"]["source"] == "acroform"


# ------------------------------------------------------------------ Unauthorized edits fail
def test_verify_outside_edit_fails_with_region_and_png(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    filled_pdf = tmp_path / "filled.pdf"
    tampered_pdf = tmp_path / "tampered.pdf"
    diff_png = tmp_path / "diff.png"

    pol = policy.create_from_fields(src, None, issuer="○○장학재단")
    policy.embed(src, pol_pdf, pol)
    fill(str(pol_pdf), str(filled_pdf), {"성명": "홍길동"})

    # Unauthorized visual modification on the printed title area outside every allowed field.
    tamper_rect = [70.0, 55.0, 145.0, 75.0]
    with overlay.open_copy(str(filled_pdf), str(tampered_pdf)) as doc:
        doc[0].draw_rect(pymupdf.Rect(tamper_rect), color=(0, 0, 0), fill=(0, 0, 0))
        overlay.save_incremental(doc)

    rep = verify.verify(tampered_pdf, diff_png=diff_png)
    assert rep["ok"] is False
    assert rep["status"] == "failed"
    outside = [v for v in rep["violations"] if v["code"] == "outside_edit"]
    assert len(outside) == 1
    assert outside[0]["page"] == 1
    assert any(_rect_intersects(reg["rect"], tamper_rect) for reg in outside[0]["regions"])
    assert rep["diff_pngs"] == [str(diff_png)]
    assert diff_png.exists()

    # Check the diff PNG is valid and highlights the tampered region in red.
    img = np.asarray(Image.open(diff_png))
    assert img.ndim == 3 and img.shape[2] == 3
    patch = img[int(tamper_rect[1] * 2) : int(tamper_rect[3] * 2), int(tamper_rect[0] * 2) : int(tamper_rect[2] * 2)]
    assert (patch[..., 0] > 140).any() and (patch[..., 0].astype(int) - patch[..., 1].astype(int) > 100).any()


def test_verify_scanned_outside_edit_fails(forms_dir, tmp_path):
    src = forms_dir / "form04-scan-jpeg300-ocr.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    tampered_pdf = tmp_path / "tampered.pdf"

    pol = policy.create_from_fields(src, None, issuer="스캔기관")
    policy.embed(src, pol_pdf, pol)

    # First do a legitimate fill (triggers JPEG re-encode), then add unauthorized edit outside.
    filled_pdf = tmp_path / "filled.pdf"
    fill(str(pol_pdf), str(filled_pdf), {"성명": "홍길동"})
    tamper_rect = [70.0, 55.0, 150.0, 78.0]
    with overlay.open_copy(str(filled_pdf), str(tampered_pdf)) as doc:
        doc[0].draw_rect(pymupdf.Rect(tamper_rect), color=(0, 0, 0), fill=(0, 0, 0))
        overlay.save_incremental(doc)

    rep = verify.verify(tampered_pdf)
    assert rep["ok"] is False
    outside = [v for v in rep["violations"] if v["code"] == "outside_edit"]
    assert outside and any(_rect_intersects(r["rect"], tamper_rect) for r in outside[0]["regions"])


def test_verify_log_outside_allowed_rect_fails(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    bad_log_pdf = tmp_path / "bad_log.pdf"

    pol = policy.create_from_fields(src, None, issuer="로그검증기관")
    policy.embed(src, pol_pdf, pol)

    # Append a post-policy pdfpatch:Log entry pointing outside all allowed fields (no pixel change).
    with overlay.open_copy(str(pol_pdf), str(bad_log_pdf)) as doc:
        provenance.write_log(doc, [provenance.log_entry(page=1, rect=[10.0, 10.0, 50.0, 30.0], mode="edit")])
        overlay.save_incremental(doc)

    rep = verify.verify(bad_log_pdf)
    assert rep["ok"] is False
    assert rep["logs"]["ok"] is False
    assert any(v["code"] == "log_outside_allowed" for v in rep["violations"])


# ------------------------------------------------------------------ Required & format violations
def test_verify_required_missing_and_pattern_mismatch_fail(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    filled_pdf = tmp_path / "filled.pdf"

    pol = policy.create_from_fields(src, None, issuer="형식검증기관")
    by_name = {f.name: f for f in pol.fields}
    by_name["성명"].required = True
    by_name["주소"].required = True  # will be left empty
    by_name["생년월일"].kind = "date"
    by_name["연락처"].pattern = r"010-\d{4}-\d{4}"
    by_name["신규"].required = True  # will be left unchecked
    policy.embed(src, pol_pdf, pol)

    fill(str(pol_pdf), str(filled_pdf), {"성명": "홍길동", "생년월일": "2026-02-30", "연락처": "123-456"})

    rep = verify.verify(filled_pdf)
    assert rep["ok"] is False
    vcodes = {(v.get("field"), v["code"]) for v in rep["violations"]}
    assert ("주소", "required_missing") in vcodes
    assert ("신규", "required_missing") in vcodes
    assert ("생년월일", "field_kind") in vcodes
    assert ("연락처", "field_pattern") in vcodes


def test_verify_ink_only_fails_required_as_unverifiable_value(forms_dir, tmp_path, capsys):
    """Ink-only marks inside a required field MUST NOT pass; field status must be 'unverifiable value'."""
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    ink_pdf = tmp_path / "ink.pdf"

    pol = policy.create_from_fields(src, None, issuer="서명기관")
    by_name = {f.name: f for f in pol.fields}
    sign_field = by_name["신청인"]
    sign_field.required = True
    policy.embed(src, pol_pdf, pol)

    # Draw a signature stroke inside the allowed rect (no text layer, no AcroForm /V).
    r = pymupdf.Rect(sign_field.rect)
    with overlay.open_copy(str(pol_pdf), str(ink_pdf)) as doc:
        doc[0].draw_polyline(
            [(r.x0 + 10, r.y1 - 3), (r.x0 + 30, r.y0 + 3), (r.x0 + 55, r.y1 - 4)],
            color=(0, 0, 0),
            width=1.5,
        )
        overlay.save_incremental(doc)

    rep = verify.verify(ink_pdf)
    assert rep["ok"] is False
    assert rep["status"] == "unverifiable"
    assert "unverifiable value" in rep["summary"]
    assert any(v["code"] == "unverifiable_value" for v in rep["violations"])
    fs = {f["name"]: f for f in rep["fields"]}
    assert fs["신청인"]["source"] == "ink"
    assert fs["신청인"]["status"] == "unverifiable value"
    assert fs["신청인"]["valid"] is False
    # CLI verify handles unverifiable status cleanly without crashing.
    rc = cli.main(["verify", str(ink_pdf)])
    out = capsys.readouterr().out
    assert rc == 1 and "UNVERIFIABLE" in out


# ------------------------------------------------------------------ Policy tampering & missing history
def test_verify_policy_json_tampering_fails(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    tampered_pdf = tmp_path / "policy_tampered.pdf"

    pol = policy.create_from_fields(src, None, issuer="변조검출기관")
    pol.fields[0].required = True
    info = policy.embed(src, pol_pdf, pol)

    # Append an incremental update altering pdfpatch:Policy JSON while keeping PolicyBase.
    altered = Policy.from_dict(pol.to_dict())
    altered.fields[0].required = False
    altered.fields[0].rect = [0.0, 0.0, 595.0, 840.0]
    with overlay.open_copy(str(pol_pdf), str(tampered_pdf)) as doc:
        new_xmp = (
            '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description rdf:about="" xmlns:pdfpatch="{policy.NS}">'
            f"<pdfpatch:Policy>{altered.canonical_json()}</pdfpatch:Policy>"
            f"<pdfpatch:PolicyBase>{info['policy_base']}</pdfpatch:PolicyBase>"
            '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        doc.set_xml_metadata(new_xmp)
        overlay.save_incremental(doc)

    rep = verify.verify(tampered_pdf)
    assert rep["ok"] is False
    assert rep["revisions"]["policy_intact"] is False
    assert any(v["code"] == "policy_changed" for v in rep["violations"])


def test_verify_policy_removed_fails(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    stripped_pdf = tmp_path / "stripped.pdf"

    pol = policy.create_from_fields(src, None, issuer="삭제검출기관")
    policy.embed(src, pol_pdf, pol)

    with overlay.open_copy(str(pol_pdf), str(stripped_pdf)) as doc:
        doc.set_xml_metadata(
            '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '</rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        overlay.save_incremental(doc)

    rep = verify.verify(stripped_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "policy_removed" for v in rep["violations"])


def test_verify_policy_base_mismatch_fails(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    bad_base_pdf = tmp_path / "bad_base.pdf"

    pol = policy.create_from_fields(src, None, issuer="해시검출기관")
    policy.embed(src, pol_pdf, pol)

    bogus_hash = hashlib.sha256(b"not-a-real-revision").hexdigest()
    with overlay.open_copy(str(pol_pdf), str(bad_base_pdf)) as doc:
        new_xmp = (
            '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description rdf:about="" xmlns:pdfpatch="{policy.NS}">'
            f"<pdfpatch:Policy>{pol.canonical_json()}</pdfpatch:Policy>"
            f"<pdfpatch:PolicyBase>{bogus_hash}</pdfpatch:PolicyBase>"
            '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        doc.set_xml_metadata(new_xmp)
        overlay.save_incremental(doc)

    rep = verify.verify(bad_base_pdf)
    assert rep["ok"] is False
    assert any(v["code"] == "policy_base_mismatch" for v in rep["violations"])


def test_verify_reanchoring_attack_fails(forms_dir, tmp_path):
    """Attacker alters pixels outside allowed rects and re-anchors PolicyBase to a new revision."""
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    tampered = tmp_path / "tampered.pdf"
    reanchored = tmp_path / "reanchored.pdf"

    pol = policy.create_from_fields(src, None, issuer="재앵커방어기관")
    policy.embed(src, pol_pdf, pol)

    with overlay.open_copy(str(pol_pdf), str(tampered)) as doc:
        doc[0].draw_rect(pymupdf.Rect(70, 55, 140, 75), color=(0, 0, 0), fill=(0, 0, 0))
        overlay.save_incremental(doc)

    new_base = hashlib.sha256(tampered.read_bytes()).hexdigest()
    with overlay.open_copy(str(tampered), str(reanchored)) as doc:
        new_xmp = (
            '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description rdf:about="" xmlns:pdfpatch="{policy.NS}">'
            f"<pdfpatch:Policy>{pol.canonical_json()}</pdfpatch:Policy>"
            f"<pdfpatch:PolicyBase>{new_base}</pdfpatch:PolicyBase>"
            '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
        )
        doc.set_xml_metadata(new_xmp)
        overlay.save_incremental(doc)

    rep = verify.verify(reanchored)
    assert rep["ok"] is False
    assert any(v["code"] == "policy_base_changed" for v in rep["violations"])


def test_verify_full_rewrite_without_incremental_history(forms_dir, tmp_path):
    """A file saved WITHOUT incremental history must be reported as 'history missing → cannot verify'."""
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    filled_pdf = tmp_path / "filled.pdf"
    rewritten_pdf = tmp_path / "rewritten.pdf"

    pol = policy.create_from_fields(src, None, issuer="이력검증기관")
    policy.embed(src, pol_pdf, pol)
    fill(str(pol_pdf), str(filled_pdf), {"성명": "홍길동"})

    # Full non-incremental rewrite strips revision history while preserving XMP metadata.
    with pymupdf.open(filled_pdf) as doc:
        doc.save(str(rewritten_pdf), garbage=4, deflate=True)

    rep = verify.verify(rewritten_pdf)
    assert rep["ok"] is False
    assert rep["status"] == "unverifiable"
    assert rep["revisions"]["history_present"] is False
    assert "history missing" in rep["summary"].lower()
    assert "cannot verify" in rep["summary"].lower()
    assert any(v["code"] == "history_missing" for v in rep["violations"])


def test_verify_external_policy_mismatch_fails(forms_dir, tmp_path):
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"

    pol = policy.create_from_fields(src, None, issuer="기관A")
    policy.embed(src, pol_pdf, pol)

    other_pol = policy.create_from_fields(src, None, issuer="기관B")
    rep = verify.verify(pol_pdf, policy=other_pol)
    assert rep["ok"] is False
    assert any(v["code"] == "policy_mismatch" for v in rep["violations"])


# ------------------------------------------------------------------ Privacy guarantee
def test_verify_report_and_cli_never_contain_field_values(forms_dir, tmp_path, capsys):
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    pass_pdf = tmp_path / "pass.pdf"
    fail_pdf = tmp_path / "fail.pdf"
    report_pass = tmp_path / "report_pass.json"
    report_fail = tmp_path / "report_fail.json"

    pol = policy.create_from_fields(src, None, issuer="개인정보보호기관")
    by_name = {f.name: f for f in pol.fields}
    by_name["성명"].required = True
    by_name["성명"].max_len = 8
    by_name["연락처"].kind = "rrn"
    by_name["이메일"].pattern = r"^[a-z]+@example\.kr$"
    policy.embed(src, pol_pdf, pol)

    # Case 1: passing submission with sensitive values.
    pass_secrets = {
        "성명": "김민수비공개",
        "생년월일": "1995-07-19",
        "연락처": "950719-1234567",
        "이메일": "secretuser@example.kr",
    }
    fill(str(pol_pdf), str(pass_pdf), pass_secrets)
    rc = cli.main(["verify", str(pass_pdf), "--report", str(report_pass)])
    io_pass = capsys.readouterr()
    assert rc == 0
    blob_pass = report_pass.read_text(encoding="utf-8") + io_pass.out + io_pass.err
    for secret in pass_secrets.values():
        assert secret not in blob_pass

    # Case 2: failing submission (max_len, rrn, pattern violations) with unique canary values.
    fail_secrets = {
        "성명": "초과길이비밀이름캔어리",
        "연락처": "BAD_RRN_CANARY_999",
        "이메일": "WRONG_EMAIL_CANARY",
    }
    fill(str(pol_pdf), str(fail_pdf), fail_secrets)
    rc2 = cli.main(["verify", str(fail_pdf), "--report", str(report_fail)])
    io_fail = capsys.readouterr()
    assert rc2 == 1
    blob_fail = report_fail.read_text(encoding="utf-8") + io_fail.out + io_fail.err
    for secret in fail_secrets.values():
        assert secret not in blob_fail
    parsed_fail = json.loads(report_fail.read_text(encoding="utf-8"))
    assert not parsed_fail["ok"]
    assert len(parsed_fail["violations"]) >= 3


# ------------------------------------------------------------------ CLI subcommands
def test_cli_policy_and_verify_subcommands(forms_dir, tmp_path, capsys):
    src = forms_dir / "form01-native.pdf"
    fields_json = forms_dir / "form01-native.fields.json"
    pol_detect = tmp_path / "pol_detect.pdf"
    pol_from_json = tmp_path / "pol_json.pdf"
    pol_out_json = tmp_path / "exported_policy.json"
    filled_pdf = tmp_path / "filled.pdf"
    tampered_pdf = tmp_path / "tampered.pdf"
    report_json = tmp_path / "report.json"
    diff_png = tmp_path / "diff.png"

    # policy create --detect
    rc = cli.main(["policy", "create", str(src), "-o", str(pol_detect), "--issuer", "장학재단", "--detect"])
    capsys.readouterr()
    assert rc == 0
    assert pol_detect.exists()

    # policy show (text + --json)
    rc = cli.main(["policy", "show", str(pol_detect)])
    out = capsys.readouterr().out
    assert rc == 0 and "장학재단" in out

    rc = cli.main(["policy", "show", str(pol_detect), "--json"])
    out_json = json.loads(capsys.readouterr().out)
    assert rc == 0 and out_json["issuer"] == "장학재단" and len(out_json["fields"]) == 13

    # policy show on blank PDF -> exit 1
    rc = cli.main(["policy", "show", str(src)])
    capsys.readouterr()
    assert rc == 1

    # policy create --fields fields.json --policy-out exported_policy.json
    rc = cli.main([
        "policy", "create", str(src), "-o", str(pol_from_json),
        "--issuer", "행정기관", "--fields", str(fields_json), "--policy-out", str(pol_out_json),
    ])
    capsys.readouterr()
    assert rc == 0
    assert pol_out_json.exists()

    # verify passing filled PDF -> exit 0
    fill(str(pol_detect), str(filled_pdf), {"성명": "홍길동", "신청금액": "1,000,000"})
    rc = cli.main(["verify", str(filled_pdf), "--report", str(report_json)])
    capsys.readouterr()
    assert rc == 0
    assert json.loads(report_json.read_text(encoding="utf-8"))["ok"] is True

    # verify tampered PDF -> exit 1 + diff.png created
    with overlay.open_copy(str(filled_pdf), str(tampered_pdf)) as doc:
        doc[0].draw_rect(pymupdf.Rect(70, 55, 130, 75), color=(0, 0, 0), fill=(0, 0, 0))
        overlay.save_incremental(doc)
    rc = cli.main(["verify", str(tampered_pdf), "--report", str(report_json), "--png", str(diff_png)])
    capsys.readouterr()
    assert rc == 1
    assert diff_png.exists()
    assert json.loads(report_json.read_text(encoding="utf-8"))["ok"] is False


def test_verify_multipage_and_geometry_tampering(forms_dir, tmp_path):
    """Multi-page diff PNGs split per page; page-count and rotation tampering are caught."""
    src_1p = forms_dir / "form01-native.pdf"
    src_2p = tmp_path / "two_page.pdf"
    with pymupdf.open(src_1p) as d1, pymupdf.open() as d2:
        d2.insert_pdf(d1)
        d2.insert_pdf(d1)
        d2.save(str(src_2p), garbage=3, deflate=True)

    pol_pdf = tmp_path / "two_page.issued.pdf"
    tampered_2p = tmp_path / "two_page.tampered.pdf"
    pol = policy.create_from_fields(src_2p, None, issuer="다페이지기관")
    policy.embed(src_2p, pol_pdf, pol)

    # Tamper outside allowed regions on BOTH page 1 and page 2.
    with overlay.open_copy(str(pol_pdf), str(tampered_2p)) as doc:
        doc[0].draw_rect(pymupdf.Rect(70, 55, 130, 75), color=(0, 0, 0), fill=(0, 0, 0))
        doc[1].draw_rect(pymupdf.Rect(70, 55, 130, 75), color=(0, 0, 0), fill=(0, 0, 0))
        overlay.save_incremental(doc)

    diff_base = tmp_path / "diff.png"
    rep = verify.verify(tampered_2p, diff_png=diff_base)
    assert rep["ok"] is False
    assert len(rep["diff_pngs"]) == 2
    assert (tmp_path / "diff-p1.png").exists() and (tmp_path / "diff-p2.png").exists()

    # Adding an extra page fails with page_count_changed.
    extra_page_pdf = tmp_path / "extra_page.pdf"
    with overlay.open_copy(str(pol_pdf), str(extra_page_pdf)) as doc:
        doc.new_page(width=595, height=842)
        overlay.save_incremental(doc)
    rep_cnt = verify.verify(extra_page_pdf)
    assert rep_cnt["ok"] is False
    assert any(v["code"] == "page_count_changed" for v in rep_cnt["violations"])

    # Changing page rotation fails with page_geometry_changed.
    rot_pdf = tmp_path / "rot_tamper.pdf"
    with overlay.open_copy(str(pol_pdf), str(rot_pdf)) as doc:
        doc[0].set_rotation(90)
        overlay.save_incremental(doc)
    rep_rot = verify.verify(rot_pdf)
    assert rep_rot["ok"] is False
    assert any(v["code"] == "page_geometry_changed" for v in rep_rot["violations"])


def test_verify_sequential_refill_within_revision_limit(forms_dir, tmp_path):
    """Two clean incremental revisions (edit + correction) within max_revisions=2 pass on JPEG scan via AcroForm."""
    src = forms_dir / "form04-scan-jpeg300-ocr.pdf"
    af_pdf = tmp_path / "fillable.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    step1 = tmp_path / "step1.pdf"
    step2 = tmp_path / "step2.pdf"

    with pymupdf.open(src) as doc:
        det = detect_fields(doc, 0)
    acroform.make_fillable(str(src), str(af_pdf), fields=det)
    pol = policy.create_from_fields(af_pdf, det, issuer="재입력기관")
    pol.fields[0].required = True
    policy.embed(af_pdf, pol_pdf, pol)

    with overlay.open_copy(str(pol_pdf), str(step1)) as doc:
        page = doc[0]
        w = next(iter(page.widgets()))
        w.field_value = "홍길동"
        w.update()
        overlay.save_incremental(doc)

    with overlay.open_copy(str(step1), str(step2)) as doc:
        page = doc[0]
        w = next(iter(page.widgets()))
        w.field_value = "김철수"
        w.update()
        overlay.save_incremental(doc)

    rep = verify.verify(step2)
    assert rep["ok"] is True, rep
    assert rep["revisions"]["post_policy_count"] == 2
    assert rep["fields"][0]["filled"] is True and rep["fields"][0]["valid"] is True


def test_verify_no_policy_and_real_kr_form(tmp_path):
    # Blank PDF without policy returns status="no_policy".
    blank = tmp_path / "blank.pdf"
    with pymupdf.open() as doc:
        doc.new_page(width=300, height=300)
        doc.save(str(blank))
    rep_none = verify.verify(blank)
    assert rep_none["ok"] is False
    assert rep_none["status"] == "no_policy"

    # Real Hancom Korean form round-trip (skipped if corpus is absent).
    kr_form = Path(__file__).resolve().parent.parent / "corpus" / "raw" / "kr-form-01" / "kr-form-01.pdf"
    if not kr_form.exists():
        pytest.skip("real corpus not present")
    pol_pdf = tmp_path / "kr01.policy.pdf"
    pol = policy.create_from_fields(kr_form, None, issuer="실서식테스트")
    assert len(pol.fields) > 0
    policy.embed(kr_form, pol_pdf, pol)
    assert policy.read(pol_pdf) == pol
    rep_kr = verify.verify(pol_pdf)
    assert rep_kr["ok"] is True, rep_kr


def test_verify_inplace_byte_tamper_and_readonly_policy(forms_dir, tmp_path):
    """In-place byte tampering inside the policy revision fails PolicyBase; empty policy locks entire page."""
    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    pol = policy.create_from_fields(src, None, issuer="무결성기관")
    policy.embed(src, pol_pdf, pol)

    # Flip one byte inside the first pdfpatch:Policy occurrence (same byte length, valid JSON change).
    raw = bytearray(pol_pdf.read_bytes())
    marker = b'"required":false'
    pos = raw.find(marker)
    assert pos > 0
    raw[pos : pos + len(marker)] = b'"required": true'
    corrupted = tmp_path / "inplace_corrupted.pdf"
    corrupted.write_bytes(bytes(raw))
    rep = verify.verify(corrupted)
    assert rep["ok"] is False
    assert any(v["code"] == "policy_base_mismatch" for v in rep["violations"])

    # Empty policy (0 editable fields) locks the entire document.
    ro_pdf = tmp_path / "readonly.pdf"
    ro_edit = tmp_path / "readonly_edit.pdf"
    ro_pol = Policy(issuer="읽기전용기관", fields=[])
    policy.embed(src, ro_pdf, ro_pol)
    assert verify.verify(ro_pdf)["ok"] is True

    with overlay.open_copy(str(ro_pdf), str(ro_edit)) as doc:
        doc[0].draw_rect(pymupdf.Rect(150, 125, 180, 140), color=(0, 0, 0), fill=(0, 0, 0))
        overlay.save_incremental(doc)
    rep_ro = verify.verify(ro_edit)
    assert rep_ro["ok"] is False
    assert any(v["code"] == "outside_edit" for v in rep_ro["violations"])


def test_verify_native_edit_outside_allowed_triggers_pixel_and_log(forms_dir, tmp_path, capsys):
    """Using pdf-patch edit on printed text outside allowed fields fails both pixel and log checks."""
    from pdf_patch.native_edit import edit_text

    src = forms_dir / "form01-native.pdf"
    pol_pdf = tmp_path / "issued.pdf"
    edited_pdf = tmp_path / "edited.pdf"
    pol_json = tmp_path / "pol.json"

    pol = policy.create_from_fields(src, None, issuer="본문보호기관")
    policy.embed(src, pol_pdf, pol)
    pol.save_json(pol_json)

    # Locate the printed title word "2026년도" outside all allowed fields and edit it.
    with pymupdf.open(pol_pdf) as doc:
        hits = doc[0].search_for("2026년도")
    assert hits
    r = hits[0]
    edit_text(str(pol_pdf), str(edited_pdf), 1, [r.x0, r.y0, r.x1, r.y1], "2027년도")

    rep = verify.verify(edited_pdf, policy=pol_json)
    assert rep["ok"] is False
    codes = {v["code"] for v in rep["violations"]}
    assert "outside_edit" in codes
    assert "log_outside_allowed" in codes

    # CLI verify --policy returns 0 on clean file and 1 on edited file.
    assert cli.main(["verify", str(pol_pdf), "--policy", str(pol_json)]) == 0
    capsys.readouterr()
    assert cli.main(["verify", str(edited_pdf), "--policy", str(pol_json)]) == 1
    capsys.readouterr()


def test_policy_jcs_and_strict_xmp_security():
    """RFC 8785 JCS canonicalization, strict JSON duplicate-key rejection, and hardened XMP parsing (A-M1, A-L1)."""
    # RFC 8785 JCS: whole floats serialize without '.0', -0.0 -> 0, UTF-16BE key order.
    pol = Policy(
        issuer="JCS기관",
        created="2026-11-29T00:00:00Z",
        fields=[PolicyField(name="f1", page=1, rect=[10.0, 20.5, 100.0, 40.0])],
    )
    cjson = pol.canonical_json()
    assert "[10,20.5,100,40]" in cjson
    assert Policy.from_json(cjson) == pol
    assert policy._jcs_number(-0.0) == "0"
    assert policy._jcs_number(1e-6) == "0.000001"
    assert policy._jcs_number(1e-7) == "1e-7"
    assert policy._jcs_number(1e21) == "1e+21"
    jcs_keys = policy._jcs_serialize({"\ue000": 1, "\U00010000": 2})
    assert jcs_keys.index("\U00010000") < jcs_keys.index("\ue000")

    # Duplicate JSON keys and NaN/Infinity must be rejected.
    with pytest.raises(ValueError, match="duplicate"):
        Policy.from_json('{"version":1,"version":1,"fields":[]}')
    with pytest.raises(ValueError):
        Policy.from_json('{"version":1,"fields":[{"name":"a","page":1,"rect":[0,0,NaN,10]}]}')

    # Strict XMP: reject DTD/entities, >1 MiB XMP, comment-smuggled <rdf:RDF fallback, and duplicate identical entries.
    assert policy.parse_xmp('<!DOCTYPE a [<!ENTITY e "x">]><x/>')["parse_error"] is not None
    oversized = "<x>" + ("a" * (policy.MAX_XMP_BYTES + 16)) + "</x>"
    assert policy.parse_xmp(oversized)["parse_error"] is not None
    # Malformed outer XML with <rdf:RDF inside a comment must NOT fall back to substring slicing.
    smuggled = (
        "<broken><!-- "
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description xmlns:pdfpatch="{policy.NS}"><pdfpatch:Policy>{cjson}</pdfpatch:Policy></rdf:Description>'
        "</rdf:RDF> -->"
    )
    assert policy.parse_xmp(smuggled)["parse_error"] is not None

    dup_pol_xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description xmlns:pdfpatch="{policy.NS}">'
        f"<pdfpatch:Policy>{cjson}</pdfpatch:Policy>"
        f"<pdfpatch:Policy>{cjson}</pdfpatch:Policy>"
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    with pytest.raises(ValueError, match="multiple"):
        policy.read_from_xmp(dup_pol_xmp)

    h = "0" * 64
    dup_base_xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description xmlns:pdfpatch="{policy.NS}">'
        f"<pdfpatch:PolicyBase>{h}</pdfpatch:PolicyBase>"
        f"<pdfpatch:PolicyBase>{h}</pdfpatch:PolicyBase>"
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    with pytest.raises(ValueError, match="multiple"):
        policy.read_policy_base_from_xmp(dup_base_xmp)
