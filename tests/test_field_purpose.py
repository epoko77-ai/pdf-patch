"""Synthetic tests for field purpose classification (`applicant` vs `office` vs `signature` vs `checkbox` vs `not_a_field`).

All PDFs are constructed synthetically in memory or `tmp_path` using bundled fonts;
no files from `corpus/`, `out/`, or any gitignored path are read.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
from PIL import Image
import pymupdf
import pytest

from pdf_patch import fields as fl

BUNDLED_FONT = Path(fl.__file__).resolve().parent / "assets" / "fonts" / "NanumGothic-Regular.ttf"


def _new_kr_page(doc: pymupdf.Document, width: float = 595, height: float = 842) -> pymupdf.Page:
    page = doc.new_page(width=width, height=height)
    page.insert_font(fontname="kr", fontfile=str(BUNDLED_FONT))
    return page


def _draw_cell(
    page: pymupdf.Page,
    rect: tuple[float, float, float, float],
    text: str = "",
    *,
    fontsize: float = 9.5,
    fill: tuple[float, float, float] | None = None,
    align: str = "left",
    top_margin: float | None = None,
    fontname: str = "kr",
) -> pymupdf.Rect:
    r = pymupdf.Rect(rect)
    page.draw_rect(r, color=(0, 0, 0), fill=fill, width=0.8)
    if text:
        lines = text.split("\n")
        line_h = fontsize * 1.25
        total_h = line_h * len(lines)
        if top_margin is not None:
            y0 = r.y0 + top_margin + fontsize
        elif align == "top_left":
            y0 = r.y0 + fontsize + 3
        else:
            y0 = r.y0 + (r.height - total_h) / 2 + fontsize * 0.85
        font_obj = pymupdf.Font("korea") if fontname == "korea" else pymupdf.Font(fontfile=str(BUNDLED_FONT))
        for idx, ln in enumerate(lines):
            if align == "center":
                w = font_obj.text_length(ln, fontsize=fontsize)
                x = max(r.x0 + 3, r.x0 + (r.width - w) / 2)
            else:
                x = r.x0 + 4
            page.insert_text((x, y0 + idx * line_h), ln, fontname=fontname, fontsize=fontsize)
    return r


def _rasterize_doc(src_doc: pymupdf.Document, dpi: int = 216) -> pymupdf.Document:
    """Turn a born-digital synthetic page into an image-only scan PDF (no text layer)."""
    page = src_doc[0]
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    buf = BytesIO()
    Image.frombytes("L", (pix.width, pix.height), pix.samples).save(buf, format="PNG")
    out = pymupdf.open()
    sp = out.new_page(width=page.rect.width, height=page.rect.height)
    sp.insert_image(sp.rect, stream=buf.getvalue())
    return out


def test_field_dataclass_backward_compat_and_to_dict():
    # Positional 8-arg construction (used by ui.py recipe restore) must stay valid.
    f = fl.Field("p1-f01", 1, "cell", [10.0, 20.0, 100.0, 40.0], "성명", "성명", {"size_pt": 10}, 0.9)
    assert f.purpose == "applicant"
    assert f.purpose_confidence == 1.0
    assert f.reason == ""
    d_compat = f.to_dict()
    assert set(d_compat) == {"id", "page", "kind", "rect", "label", "context", "style", "confidence"}
    d_full = f.to_dict(include_purpose=True)
    assert d_full["purpose"] == "applicant"
    assert d_full["purpose_confidence"] == 1.0
    assert d_full["reason"] == ""
    assert fl.VALID_PURPOSES == ("applicant", "office", "signature", "checkbox", "not_a_field")
    assert fl.APPLICANT_PURPOSES == frozenset({"applicant", "signature", "checkbox"})


def test_detect_fields_purpose_filtering_and_api():
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        # Decorative page header rule
        p.draw_line((40, 45), (555, 45), color=(0, 0, 0), width=1.0)
        p.insert_text((230, 72), "지원금 신청서", fontname="kr", fontsize=16)
        p.insert_text((45, 92), "※ 색상이 어두운 칸은 신청인이 작성하지 않습니다.", fontname="kr", fontsize=8.5)

        # Shaded office intake row + unshaded office receipt-number entry
        _draw_cell(p, (50, 100, 180, 122), "접수번호", fill=(0.86, 0.86, 0.86))
        _draw_cell(p, (180, 100, 320, 122), "접수일자", fill=(0.86, 0.86, 0.86))
        _draw_cell(p, (320, 100, 420, 122), "※접수번호", fill=(0.86, 0.86, 0.86), align="center")
        _draw_cell(p, (420, 100, 540, 122), "")  # unshaded empty office cell right of ※접수번호

        # Applicant info table
        _draw_cell(p, (50, 140, 130, 165), "성 명", align="center")
        _draw_cell(p, (130, 140, 295, 165), "")
        _draw_cell(p, (295, 140, 375, 165), "생년월일", align="center")
        _draw_cell(p, (375, 140, 540, 165), "")
        _draw_cell(p, (50, 165, 130, 190), "주 소", align="center")
        _draw_cell(p, (130, 165, 540, 190), "")
        _draw_cell(p, (50, 190, 130, 215), "신청 구분", align="center")
        _draw_cell(p, (130, 190, 540, 215), "[  ] 신규      [  ] 변경")

        # Date + signature
        p.insert_text((200, 270), "2026년       월       일", fontname="kr", fontsize=10)
        p.insert_text((220, 310), "신청인", fontname="kr", fontsize=10)
        p.draw_line((270, 312), (390, 312), color=(0, 0, 0), width=0.8)
        p.insert_text((396, 310), "(서명 또는 인)", fontname="kr", fontsize=10)

        # Decorative bottom divider rule
        p.draw_line((40, 790), (555, 790), color=(0, 0, 0), width=1.0)

        all_fields = fl.detect_fields(doc, 0, signatures=True, purpose=None)
        app_fields = fl.detect_fields(doc, 0, signatures=True, purpose="applicant")
        helper_fields = fl.detect_applicant_fields(doc, 0)
        office_fields = fl.detect_fields(doc, 0, signatures=True, purpose="office")
        not_fields = fl.detect_fields(doc, 0, signatures=True, purpose="not_a_field")
        sig_cb_fields = fl.detect_fields(doc, 0, signatures=True, purpose=("signature", "checkbox"))

        assert [f.id for f in app_fields] == [f.id for f in helper_fields]
        assert len(all_fields) > len(app_fields)
        assert all(f.purpose in fl.APPLICANT_PURPOSES for f in app_fields)
        assert len(office_fields) == 1
        assert office_fields[0].purpose == "office"
        assert len(not_fields) >= 2
        assert all(f.reason == "divider_underline" for f in not_fields)

        app_purposes = {f.purpose for f in app_fields}
        assert app_purposes == {"applicant", "checkbox", "signature"}
        assert {f.purpose for f in sig_cb_fields} == {"signature", "checkbox"}
        assert all(0.0 < f.purpose_confidence <= 1.0 and f.reason for f in all_fields)

        with pytest.raises(ValueError):
            fl.detect_fields(doc, 0, purpose="unknown_role")


def test_shaded_office_vs_shaded_label_visible_boxes():
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        p.insert_text((45, 70), "※ 색상이 어두운 난은 신청인이 작성하지 않습니다.", fontname="kr", fontsize=8.5)
        b_rcpt_lbl = _draw_cell(p, (50, 90, 120, 112), "접수번호", fill=(0.86, 0.86, 0.86), align="center")
        b_rcpt_val = _draw_cell(p, (120, 90, 230, 112), "", fill=(0.86, 0.86, 0.86))
        b_proc_lbl = _draw_cell(p, (430, 90, 530, 108), "처리기간", align="center")
        b_proc_val = _draw_cell(p, (430, 108, 530, 126), "15일", align="center")

        # Colored (orange) applicant table label cells + unshaded static label cell
        b_orange_lbl = _draw_cell(p, (50, 150, 140, 175), "지원 분야", fill=(0.95, 0.78, 0.55), align="center")
        _draw_cell(p, (140, 150, 320, 175), "")
        b_plain_lbl = _draw_cell(p, (50, 175, 140, 200), "성 명", align="center")
        _draw_cell(p, (140, 175, 320, 200), "")
        b_ref_lbl = _draw_cell(p, (50, 260, 140, 285), "신고접수번호", align="center")
        _draw_cell(p, (140, 260, 320, 285), "")

        probes = [
            fl.Field("v1", 1, "cell", list(b_rcpt_lbl)),
            fl.Field("v2", 1, "cell", list(b_rcpt_val)),
            fl.Field("v3", 1, "cell", list(b_proc_lbl)),
            fl.Field("v4", 1, "cell", list(b_proc_val)),
            fl.Field("v5", 1, "cell", list(b_orange_lbl)),
            fl.Field("v6", 1, "cell", list(b_plain_lbl)),
            fl.Field("v7", 1, "cell", list(b_ref_lbl)),
        ]
        fl.classify_field_purpose(doc, 0, probes)
        by_id = {f.id: f for f in probes}
        assert by_id["v1"].purpose == "office" and by_id["v1"].reason == "office_shaded"
        assert by_id["v2"].purpose == "office" and by_id["v2"].reason == "office_shaded"
        assert by_id["v3"].purpose == "office"
        assert by_id["v4"].purpose == "office"
        assert by_id["v5"].purpose == "not_a_field" and by_id["v5"].reason == "shaded_label_cell"
        assert by_id["v6"].purpose == "not_a_field" and by_id["v6"].reason == "filled_label_or_text_cell"
        assert by_id["v7"].purpose == "not_a_field"  # prior filing ref label in body is NOT office intake


def test_company_contact_person_vs_office_approval_block():
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        p.insert_text((200, 60), "참가기업 지원사업 참가신청서", fontname="kr", fontsize=14)
        # Company contact person ("담당자" / "실무담당자") — filled by the APPLICANT company
        _draw_cell(p, (50, 100, 80, 175), "담당자", align="center")
        _draw_cell(p, (80, 100, 150, 125), "성 명", align="center")
        _draw_cell(p, (150, 100, 320, 125), "")
        _draw_cell(p, (80, 125, 150, 150), "부서/직위", align="center")
        _draw_cell(p, (150, 125, 320, 150), "")
        _draw_cell(p, (80, 150, 150, 175), "실무담당자", align="center")
        _draw_cell(p, (150, 150, 320, 175), "")

        # Cell with parenthetical containing "사무국장" must NOT trigger "국장" approval title
        _draw_cell(p, (50, 195, 150, 230), "인력현황", align="center")
        _draw_cell(p, (150, 195, 530, 230), "사무국 직원수 : 명 (사무국장, 행정부장)", align="top_left")

        # Separate office approval block ("결재" / "담당" / "팀장" / "과장")
        _draw_cell(p, (330, 280, 360, 335), "결재", align="center")
        _draw_cell(p, (360, 280, 420, 300), "담당", align="center")
        _draw_cell(p, (420, 280, 480, 300), "팀장", align="center")
        _draw_cell(p, (480, 280, 540, 300), "과장", align="center")
        _draw_cell(p, (360, 300, 420, 335), "")
        _draw_cell(p, (420, 300, 480, 335), "")
        _draw_cell(p, (480, 300, 540, 335), "")

        # Office-only section header below
        p.insert_text((50, 380), "■ 기관 기재란", fontname="kr", fontsize=11)
        _draw_cell(p, (50, 392, 160, 420), "검토의견", align="center")
        _draw_cell(p, (160, 392, 540, 420), "")

        fields = fl.detect_fields(doc, 0, signatures=True, purpose=None)
        top_app = [f for f in fields if f.rect[1] < 240 and f.purpose in fl.APPLICANT_PURPOSES]
        top_stub_art = [f for f in fields if f.rect[1] < 240 and f.purpose == "not_a_field"]
        assert len(top_app) == 4
        assert all(f.purpose == "applicant" for f in top_app)
        assert any(f.reason == "label_cell_artifact" for f in top_stub_art)

        office_only = [f for f in fields if f.rect[1] >= 280 and f.purpose != "not_a_field"]
        assert len(office_only) == 4
        assert all(f.purpose == "office" for f in office_only)
        assert not any(f.purpose in fl.APPLICANT_PURPOSES for f in fields if f.rect[1] >= 280)


def test_receipt_stub_and_office_notice_form():
    # 1) Application form with tear-off receipt stub ("접수증") at bottom
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        p.insert_text((220, 65), "정보공개 청구서", fontname="kr", fontsize=14)
        _draw_cell(p, (50, 100, 140, 126), "청구인 성명", align="center")
        _draw_cell(p, (140, 100, 520, 126), "")
        _draw_cell(p, (50, 126, 140, 152), "주 소", align="center")
        _draw_cell(p, (140, 126, 520, 152), "")
        p.insert_text((200, 210), "2026년       월       일", fontname="kr", fontsize=10)
        p.insert_text((260, 240), "청구인                 (서명 또는 인)", fontname="kr", fontsize=10)

        p.insert_text((230, 450), "-------- 자르는 선 --------", fontname="kr", fontsize=9)
        p.insert_text((230, 475), "청구서 접수증", fontname="kr", fontsize=12)
        _draw_cell(p, (50, 495, 140, 520), "접수번호", align="center")
        _draw_cell(p, (140, 495, 290, 520), "")
        _draw_cell(p, (290, 495, 380, 520), "접수부서", align="center")
        _draw_cell(p, (380, 495, 520, 520), "")
        _draw_cell(p, (50, 520, 140, 545), "청구인 성명", align="center")
        _draw_cell(p, (140, 520, 290, 545), "")
        _draw_cell(p, (290, 520, 380, 545), "접수자 성명", align="center")
        _draw_cell(p, (380, 520, 520, 545), "")
        p.insert_text((200, 590), "2026년       월       일", fontname="kr", fontsize=10)
        p.insert_text((150, 620), "귀하의 청구서는 위와 같이 접수되었습니다. 접수기관장 직인", fontname="kr", fontsize=9.5)

        fields = fl.detect_fields(doc, 0, signatures=True, purpose=None)
        above = [f for f in fields if f.rect[1] < 440]
        below = [f for f in fields if f.rect[1] >= 460]
        assert len(above) == 5  # 2 cells + 월 + 일 + signature
        assert all(f.purpose in fl.APPLICANT_PURPOSES for f in above)
        assert any(f.purpose == "signature" for f in above)
        assert len(below) == 6  # 4 stub cells + 월 + 일
        assert all(f.purpose == "office" and f.reason == "office_receipt_stub" for f in below)

    # 2) Office-issued notice form ("이의신청 결정 통지서")
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        p.insert_text((195, 70), "이의신청 결정 통지서", fontname="kr", fontsize=15)
        _draw_cell(p, (50, 110, 140, 136), "성 명", align="center")
        _draw_cell(p, (140, 110, 520, 136), "")
        _draw_cell(p, (50, 136, 140, 162), "결정구분", align="center")
        _draw_cell(p, (140, 136, 520, 162), "[  ] 처분 취소     [  ] 기각     [  ] 각하")
        # Prose bullet square (not a checkbox!)
        p.draw_rect((55, 200, 62, 207), color=(0, 0, 0), width=0.8)
        p.insert_text((68, 207), "귀하의 이의신청에 대하여 심사한 결과 위와 같이 결정되었음을 통보하여 드리며,", fontname="kr", fontsize=9)
        p.insert_text((200, 270), "2026년       월       일", fontname="kr", fontsize=10)
        p.insert_text((360, 310), "시장·군수·구청장 직인", fontname="kr", fontsize=11)

        fields = fl.detect_fields(doc, 0, signatures=True, purpose=None)
        app_fields = fl.detect_fields(doc, 0, signatures=True, purpose="applicant")
        assert app_fields == []
        prose = [f for f in fields if f.kind == "checkbox" and f.rect[1] > 190]
        assert len(prose) == 1 and prose[0].purpose == "not_a_field" and prose[0].reason == "prose_bullet"
        office = [f for f in fields if f is not prose[0]]
        assert len(office) >= 5  # 성명 + 3 decision checkboxes + 월 + 일
        assert all(f.purpose == "office" and f.reason == "office_notice_form" for f in office)


def test_signature_variants_and_no_date_steal():
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        # Date row directly above signature line (tight 2pt spacing to test overlap guard)
        p.insert_text((220, 150), "2026      년      월      일", fontname="kr", fontsize=10)
        p.insert_text((170, 163), "신청인                  (서명 또는 인)", fontname="kr", fontsize=10)
        p.insert_text((170, 205), "대리인                  (서명 또는 날인)", fontname="kr", fontsize=10)
        p.insert_text((170, 247), "위임인                  (서명, 인)", fontname="kr", fontsize=10)
        p.insert_text((170, 289), "대표자                  (법인인감)", fontname="kr", fontsize=10)

        # With signatures=True -> kind="sign" AND purpose="signature"
        fs_sig = fl.detect_fields(doc, 0, signatures=True, purpose=None)
        sigs = [f for f in fs_sig if f.purpose == "signature"]
        dates = [f for f in fs_sig if f.label in ("년", "월", "일")]
        assert len(dates) == 3
        assert all(f.purpose == "applicant" and f.kind == "gap" for f in dates)
        assert len(sigs) >= 3  # (서명 또는 인), (서명 또는 날인), (서명, 인)
        assert all(f.kind == "sign" for f in sigs)

        # With signatures=False -> kind stays "gap", but purpose is STILL "signature"!
        fs_nosig = fl.detect_fields(doc, 0, signatures=False, purpose=None)
        sigs_nosig = [f for f in fs_nosig if f.purpose == "signature"]
        assert len(sigs_nosig) == len(sigs)
        assert all(f.kind == "gap" for f in sigs_nosig)


def test_checkbox_options_vs_section_and_prose_bullets():
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        # Large flush-left section heading bullets outside tables
        p.draw_rect((55, 80, 68, 93), color=(0, 0, 0), width=0.9)
        p.insert_text((74, 91), "사 업 명 :", fontname="kr", fontsize=13)
        p.draw_rect((55, 130, 68, 143), color=(0, 0, 0), width=0.9)
        p.insert_text((74, 141), "사업개요", fontname="kr", fontsize=13)

        # Real row of selectable square checkboxes inside table cell
        _draw_cell(p, (50, 180, 140, 210), "지원구분", align="center")
        _draw_cell(p, (140, 180, 530, 210), "")
        p.draw_rect((155, 190, 164, 199), color=(0, 0, 0), width=0.8)
        p.insert_text((168, 198), "생계급여", fontname="kr", fontsize=9.5)
        p.draw_rect((255, 190, 264, 199), color=(0, 0, 0), width=0.8)
        p.insert_text((268, 198), "의료급여", fontname="kr", fontsize=9.5)

        # Disclosure cell with sub-heading squares + indented "-" explanations
        _draw_cell(p, (50, 240, 440, 340), "")
        p.draw_rect((60, 252, 67, 259), color=(0, 0, 0), width=0.8)
        p.insert_text((72, 259), "개인정보 활용 목적", fontname="kr", fontsize=9)
        p.insert_text((72, 273), "- 신청 자격 확인 및 지원금 지급 심사", fontname="kr", fontsize=8.5)
        p.draw_rect((60, 290, 67, 297), color=(0, 0, 0), width=0.8)
        p.insert_text((72, 297), "개인정보 보유 및 파기", fontname="kr", fontsize=9)
        p.insert_text((72, 311), "- 목적 달성 후 5년간 보관 후 즉시 파기", fontname="kr", fontsize=8.5)
        _draw_cell(p, (440, 240, 530, 340), "[  ] 동의함", align="center")

        fields = fl.detect_fields(doc, 0, signatures=True, purpose=None)
        cbs = [f for f in fields if f.kind == "checkbox"]
        bullets = [f for f in cbs if f.purpose == "not_a_field"]
        real_cbs = [f for f in cbs if f.purpose == "checkbox"]
        assert len(bullets) == 4  # 2 large section headings + 2 disclosure sub-headings
        assert all(f.reason == "section_bullet" for f in bullets)
        assert len(real_cbs) == 3  # 생계급여, 의료급여, [ ] 동의함


def test_table_structural_non_fields():
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)

        # 1) Title banner with trailing space at top of page
        _draw_cell(p, (50, 35, 540, 72), "참가자 자기소개서", fontsize=16, align="top_left")

        # 2) Narrow merged row-label stub ("신청자") + narrow column header ("성명") + value cells
        _draw_cell(p, (50, 90, 95, 160), "신청자", align="top_left")
        _draw_cell(p, (95, 90, 145, 125), "성명", align="top_left")
        _draw_cell(p, (145, 90, 355, 125), "연락처", align="center")
        _draw_cell(p, (355, 90, 540, 125), "비고", align="center")
        _draw_cell(p, (95, 125, 145, 160), "")
        _draw_cell(p, (145, 125, 355, 160), "")
        _draw_cell(p, (355, 125, 540, 160), "")

        # 3) Full-width thin empty spacer row between multi-column rows
        _draw_cell(p, (50, 160, 540, 177), "")
        _draw_cell(p, (50, 177, 175, 202), "학교", align="center")
        _draw_cell(p, (175, 177, 540, 202), "")

        # 4) Row-label trailing space next to dedicated "원" value column
        _draw_cell(p, (50, 220, 290, 240), "(B) 다른 재산의 구입금액", align="left")
        _draw_cell(p, (290, 220, 540, 240), "                                          원", align="left")
        _draw_cell(p, (50, 240, 290, 260), "(C) 부채 상환액", align="left")
        _draw_cell(p, (290, 240, 540, 260), "                                          원", align="left")

        # 5) Circled multiple-choice row (fixed options -> not_a_field; ④ OO -> applicant!)
        _draw_cell(p, (50, 280, 110, 302), "재직현황", align="center")
        _draw_cell(p, (110, 280, 250, 302), "① 재직", align="left", fontname="korea")
        _draw_cell(p, (250, 280, 395, 302), "② 무직", align="left", fontname="korea")
        _draw_cell(p, (395, 280, 540, 302), "④ OO", align="left", fontname="korea")

        # 6) Split-word tracked Korean header ("구   분") vs real time blank
        _draw_cell(p, (50, 320, 160, 344), "구        분", align="center")
        _draw_cell(p, (160, 320, 540, 344), "주 요 내 용", align="center")

        # 7) Attachment / officer verification instruction row
        _draw_cell(p, (50, 365, 150, 395), "담당공무원 확인사항", align="center")
        _draw_cell(p, (150, 365, 540, 395), "주민등록등·초본", align="left")

        # 8) Informational privacy disclosure table
        _draw_cell(p, (50, 420, 180, 444), "수집·이용항목", align="center")
        _draw_cell(p, (180, 420, 390, 444), "수집·이용 목적", align="center")
        _draw_cell(p, (390, 420, 540, 444), "보유기간", align="center")
        _draw_cell(p, (50, 444, 180, 474), "성명, 연락처", align="left")
        _draw_cell(p, (180, 444, 390, 474), "")  # empty merged cell in disclosure table
        _draw_cell(p, (390, 444, 540, 474), "5년", align="left")

        # 9) Label-in-cell grid with unused empty right-half spacer
        _draw_cell(p, (50, 500, 295, 526), "은행명(*)", align="left")
        _draw_cell(p, (295, 500, 540, 526), "계좌번호(*)", align="left")
        _draw_cell(p, (50, 526, 295, 552), "예금주명(*)", align="left")
        _draw_cell(p, (295, 526, 540, 552), "")

        all_f = fl.detect_fields(doc, 0, signatures=True, purpose=None)
        app_f = fl.detect_fields(doc, 0, signatures=True, purpose="applicant")

        reasons_not = {f.reason for f in all_f if f.purpose == "not_a_field"}
        assert "title_banner" in reasons_not
        assert "label_cell_artifact" in reasons_not
        assert "column_header" in reasons_not
        assert "empty_spacer" in reasons_not
        assert "row_label_trailing_space" in reasons_not
        assert "circled_choice" in reasons_not
        assert "split_word_gap" in reasons_not
        assert "instruction_cell" in reasons_not
        assert "info_table" in reasons_not

        # Applicant fields kept: 3 grid cells + 학교 + 2 "원" gaps + ④OO + 은행명 + 계좌번호 + 예금주명 = 10
        assert len(app_f) == 10
        assert any("④" in f.label for f in app_f)
        assert any("예금주명" in f.label for f in app_f)


def test_scanned_form_with_ocr_and_without_ocr(monkeypatch):
    with pymupdf.open() as native:
        p = _new_kr_page(native)
        p.draw_line((40, 45), (555, 45), color=(0, 0, 0), width=1.0)
        p.insert_text((230, 75), "장학금 신청서", fontname="kr", fontsize=14)
        _draw_cell(p, (50, 95, 175, 118), "접수번호", fill=(0.84, 0.84, 0.84))
        _draw_cell(p, (175, 95, 310, 118), "접수일자", fill=(0.84, 0.84, 0.84))
        _draw_cell(p, (50, 130, 140, 158), "성 명", align="center")
        _draw_cell(p, (140, 130, 530, 158), "")
        _draw_cell(p, (50, 158, 140, 186), "주 소", align="center")
        _draw_cell(p, (140, 158, 530, 186), "")
        p.insert_text((200, 240), "2026년       월       일", fontname="kr", fontsize=10)
        p.insert_text((220, 272), "신청인", fontname="kr", fontsize=10)
        p.draw_line((270, 274), (390, 274), color=(0, 0, 0), width=0.9)
        p.insert_text((396, 272), "(서명 또는 인)", fontname="kr", fontsize=10)
        native_words = native[0].get_text("words")
        scan_doc = _rasterize_doc(native)

    try:
        # 1) Without OCR: applicant cells, date gaps, and signature underline stay applicant/signature;
        #    header/footer divider underlines are rejected as not_a_field.
        no_ocr_app = fl.detect_fields(scan_doc, 0, ocr=False, signatures=True, purpose="applicant")
        assert len(no_ocr_app) == 5  # 성명 + 주소 + 월 + 일 + signature
        assert sum(1 for f in no_ocr_app if f.purpose == "signature") == 1

        # 2) With mocked OCR words: labels populate and purpose classification matches native.
        ocr_mod = ModuleType("pdf_patch.ocr")
        ocr_mod.page_words = lambda page: list(native_words)
        monkeypatch.setitem(sys.modules, ocr_mod.__name__, ocr_mod)

        ocr_all = fl.detect_fields(scan_doc, 0, ocr=True, signatures=True, purpose=None)
        ocr_app = fl.detect_fields(scan_doc, 0, ocr=True, signatures=True, purpose="applicant")
        assert len(ocr_app) == 5
        assert {f.purpose for f in ocr_app} == {"applicant", "signature"}
        assert any(f.purpose == "not_a_field" and f.reason == "divider_underline" for f in ocr_all)
    finally:
        scan_doc.close()


def test_scan_without_ocr_distinguishes_attachment_list_from_entry_rows():
    with pymupdf.open() as native:
        p = _new_kr_page(native)
        for top, heading, content in [
            (140, "신청인\n첨부서류", "1. 신분증 사본\n2. 가족관계 증명서"),
            (200, "신청인", "1. 현재 주소\n2. 이전 주소"),
            (260, "제출서류", "기타 자료명"),
        ]:
            _draw_cell(p, (55, top, 145, top + 36), heading, align="center")
            _draw_cell(p, (145, top, 500, top + 36), content)
        scan = _rasterize_doc(native)
    with scan:
        fields = fl.detect_fields(scan, 0)
        for top, expected in [(140, "not_a_field"), (200, "applicant"), (260, "applicant")]:
            field, = [f for f in fields if f.kind == "cell" and f.rect[0] > 145 and top < f.rect[1] < top + 36]
            assert field.purpose == expected
            if expected == "not_a_field":
                assert field.reason == "instruction_cell"


def test_restore_logged_fields_preserves_applicant_purpose(tmp_path):
    from pdf_patch import fill as fill_mod

    src = tmp_path / "form.pdf"
    dst = tmp_path / "filled.pdf"
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        _draw_cell(p, (50, 100, 140, 128), "성 명", align="center")
        _draw_cell(p, (140, 100, 420, 128), "")
        _draw_cell(p, (50, 128, 140, 156), "주 소", align="center")
        _draw_cell(p, (140, 128, 420, 156), "")
        doc.save(src)

    with pymupdf.open(src) as doc:
        before = fl.detect_fields(doc, 0, signatures=True, purpose="applicant")
        assert len(before) == 2
        first_id = before[0].id

    fill_mod.fill(src, dst, {first_id: "홍길동"})
    with pymupdf.open(dst) as doc:
        after = fl.detect_fields(doc, 0, signatures=True, purpose="applicant")
        assert len(after) == 2
        assert all(f.purpose == "applicant" for f in after)


def test_rotated_page_purpose_classification():
    with pymupdf.open() as src:
        p = _new_kr_page(src)
        p.draw_line((40, 45), (555, 45), color=(0, 0, 0), width=1.0)
        _draw_cell(p, (50, 95, 160, 118), "접수번호", fill=(0.85, 0.85, 0.85), align="center")
        _draw_cell(p, (160, 95, 290, 118), "")
        _draw_cell(p, (50, 140, 140, 168), "성 명", align="center")
        _draw_cell(p, (140, 140, 420, 168), "")

        with pymupdf.open() as rot:
            # Landscape storage with 90° viewer rotation so displayed content is upright portrait.
            rp = rot.new_page(width=842, height=595)
            rp.show_pdf_page(rp.rect, src, 0, rotate=90)
            rp.set_rotation(90)

            all_f = fl.detect_fields(rot, 0, signatures=True, purpose=None)
            app_f = fl.detect_fields(rot, 0, signatures=True, purpose="applicant")
            assert len(app_f) == 1
            assert app_f[0].purpose == "applicant"
            assert any(f.purpose == "office" for f in all_f)
            assert any(f.purpose == "not_a_field" and f.reason == "divider_underline" for f in all_f)

            # classify_field_purpose also handles unrotated page-space rects on rotated pages.
            probes = [fl.Field(f.id, f.page, f.kind, list(f.rect), f.label, f.context) for f in all_f]
            fl.classify_field_purpose(rot, 0, probes)
            assert [f.purpose for f in probes] == [f.purpose for f in all_f]


def test_filled_data_table_header_row_and_cells_not_fields():
    # 1) Small 2-column filled table (Chrome "Save as PDF" layout: white background, left-aligned
    #    header row "항목 | 금액" where "금액" leaves trailing space above filled amount cells).
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        p.insert_text((36, 52), "2026년 하반기 업무 협조 요청", fontname="kr", fontsize=14)
        for i, (item, amount) in enumerate([
            ("항목", "금액"),
            ("인건비", "35,000,000원"),
            ("운영비", "12,500,000원"),
        ]):
            y = 145 + i * 24
            _draw_cell(p, (36, y, 84, y + 24), item, fontsize=11, align="left")
            _draw_cell(p, (84, y, 171, y + 24), amount, fontsize=11, align="left")

        all_f = fl.detect_fields(doc, 0, signatures=True, purpose=None)
        app_f = fl.detect_applicant_fields(doc, 0)
        assert app_f == []
        assert len(all_f) == 1
        assert all_f[0].purpose == "not_a_field" and all_f[0].reason == "column_header"

        # classify_field_purpose on probes for header sub-cell and full filled cells agrees.
        probes = [
            fl.Field("h_sub", 1, "cell", list(all_f[0].rect), label=all_f[0].label),
            fl.Field("h_full", 1, "cell", [84, 145, 171, 169]),
            fl.Field("v_full", 1, "cell", [84, 169, 171, 193]),
        ]
        fl.classify_field_purpose(doc, 0, probes)
        assert all(pr.purpose == "not_a_field" for pr in probes)

        # Rasterized (image-only scan, no OCR) still rejects the header cell.
        with _rasterize_doc(doc) as scan_doc:
            assert fl.detect_applicant_fields(scan_doc, 0, ocr=False) == []

    # 2) Wide filled tables (numeric, non-numeric, form-label headers, English, spanning headers,
    #    and accounting currency gaps) must never offer applicant fields.
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)
        # 2a. Wide 3-column filled table (every cell leaves >40pt trailing space)
        for i, (a, b, c) in enumerate([
            ("항목", "금액", "비고"),
            ("인건비", "5,000원", "상반기"),
            ("운영비", "12,500,000원", "확정"),
        ]):
            y = 50 + i * 24
            _draw_cell(p, (40, y, 170, y + 24), a, align="left")
            _draw_cell(p, (170, y, 350, y + 24), b, align="left")
            _draw_cell(p, (350, y, 520, y + 24), c, align="left")

        # 2b. Wide non-numeric filled table (zero digits anywhere)
        for i, (a, b, c) in enumerate([
            ("부서", "담당자", "상태"),
            ("기획팀", "홍길동", "완료"),
            ("개발팀", "김영희", "진행중"),
        ]):
            y = 145 + i * 24
            _draw_cell(p, (40, y, 170, y + 24), a, align="left")
            _draw_cell(p, (170, y, 350, y + 24), b, align="left")
            _draw_cell(p, (350, y, 520, y + 24), c, align="left")

        # 2c. Filled table whose column headers are common form-field labels
        for i, (a, b, c) in enumerate([
            ("학교명", "성명", "연락처"),
            ("한국대학교", "홍길동", "010-1234-5678"),
            ("서울고등학교", "김영희", "010-9876-5432"),
        ]):
            y = 240 + i * 24
            _draw_cell(p, (40, y, 190, y + 24), a, align="left")
            _draw_cell(p, (190, y, 330, y + 24), b, align="left")
            _draw_cell(p, (330, y, 520, y + 24), c, align="left")

        # 2d. English wide filled table
        for i, (a, b, c) in enumerate([
            ("Item", "Qty", "Amount"),
            ("Labor", "10", "$35,000"),
            ("Ops", "2", "$12,500"),
        ]):
            y = 335 + i * 24
            _draw_cell(p, (40, y, 180, y + 24), a, align="left")
            _draw_cell(p, (180, y, 300, y + 24), b, align="left")
            _draw_cell(p, (300, y, 500, y + 24), c, align="left")

        # 2e. 2-row spanning header over filled budget rows
        _draw_cell(p, (40, 430, 160, 478), "항목", align="left")
        _draw_cell(p, (160, 430, 480, 454), "예산 (원)", align="left")
        _draw_cell(p, (160, 454, 320, 478), "국비", align="left")
        _draw_cell(p, (320, 454, 480, 478), "지방비", align="left")
        for i, (a, b, c) in enumerate([
            ("인건비", "20,000,000", "15,000,000"),
            ("운영비", "8,000,000", "4,500,000"),
        ]):
            y = 478 + i * 24
            _draw_cell(p, (40, y, 160, y + 24), a, align="left")
            _draw_cell(p, (160, y, 320, y + 24), b, align="left")
            _draw_cell(p, (320, y, 480, y + 24), c, align="left")

        # 2f. Filled table with accounting-style internal currency gaps
        _draw_cell(p, (40, 555, 160, 579), "항목", align="left")
        _draw_cell(p, (160, 555, 420, 579), "금액", align="left")
        _draw_cell(p, (40, 579, 160, 603), "인건비", align="left")
        _draw_cell(p, (160, 579, 420, 603), "₩                     35,000,000원", align="left")
        _draw_cell(p, (40, 603, 160, 627), "운영비", align="left")
        _draw_cell(p, (160, 603, 420, 627), "12,500,000                      원", align="left")

        all_f = fl.detect_fields(doc, 0, signatures=True, purpose=None)
        app_f = fl.detect_applicant_fields(doc, 0)
        assert app_f == []
        reasons = {f.reason for f in all_f}
        assert {"column_header", "filled_data_table"} <= reasons


def test_columnar_and_key_value_tables_distinguish_filled_from_blank():
    with pymupdf.open() as doc:
        p = _new_kr_page(doc)

        # 1) Blank columnar table with left-aligned headers -> 4 empty cells, 0 headers.
        for i, (a, b) in enumerate([("항목", "금액"), ("", ""), ("", "")]):
            y = 40 + i * 24
            _draw_cell(p, (40, y, 220, y + 24), a, align="left")
            _draw_cell(p, (220, y, 450, y + 24), b, align="left")

        # 2) Pre-filled item column + empty value column + left-aligned headers -> 2 empty cells.
        for i, (a, b) in enumerate([("항목", "금액"), ("인건비", ""), ("운영비", "")]):
            y = 135 + i * 24
            _draw_cell(p, (40, y, 220, y + 24), a, align="left")
            _draw_cell(p, (220, y, 450, y + 24), b, align="left")

        # 3) Partially-filled columnar table (1 filled row + 2 empty rows) -> 2 empty cells.
        for i, (a, b) in enumerate([
            ("항목", "금액"),
            ("인건비", "35,000,000원"),
            ("운영비", ""),
            ("기타", ""),
        ]):
            y = 230 + i * 24
            _draw_cell(p, (40, y, 220, y + 24), a, align="left")
            _draw_cell(p, (220, y, 450, y + 24), b, align="left")

        # 4) Fully-filled 2-column key-value table (no header row, non-numeric values) -> 0 fields.
        for i, (a, b) in enumerate([
            ("성명", "홍길동"),
            ("부서", "기획팀"),
            ("주소", "서울시 강남구"),
        ]):
            y = 350 + i * 24
            _draw_cell(p, (40, y, 160, y + 24), a, align="left")
            _draw_cell(p, (160, y, 450, y + 24), b, align="left")

        # 5) Partially-filled 2-column key-value table (2 filled + 1 empty) -> 1 empty cell.
        for i, (a, b) in enumerate([
            ("성명", "홍길동"),
            ("연락처", "010-1234-5678"),
            ("주소", ""),
        ]):
            y = 445 + i * 24
            _draw_cell(p, (40, y, 160, y + 24), a, align="left")
            _draw_cell(p, (160, y, 450, y + 24), b, align="left")

        # 6) Genuine 2-column label-in-cell form grid -> ALL 4 remain applicant fields.
        for i, (a, b) in enumerate([
            ("성명", "주민등록번호"),
            ("주소", "전화번호"),
        ]):
            y = 540 + i * 26
            _draw_cell(p, (50, y, 290, y + 26), a, align="left")
            _draw_cell(p, (290, y, 530, y + 26), b, align="left")

        app_f = fl.detect_applicant_fields(doc, 0)
        by_band = lambda lo, hi: [f for f in app_f if lo <= f.rect[1] < hi]
        assert len(by_band(40, 120)) == 4
        assert len(by_band(135, 215)) == 2
        assert len(by_band(230, 335)) == 2
        assert len(by_band(350, 430)) == 0
        assert len(by_band(445, 525)) == 1
        assert len(by_band(540, 610)) == 4
        assert len(app_f) == 13


