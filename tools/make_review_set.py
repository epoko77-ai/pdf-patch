"""Generate a 32-page Korean administrative OCR review evaluation set with ground truth.

Categories (8 pages each, 32 pages total):
  - statute (rev01..rev08): 법령 조문 (제1조, 제3조의2, 제10조, 항·호, 별표·별지, 날짜·금액)
  - memo    (rev09..rev16): 공문 (문서번호, 시행일자, 금액, 사업자/법인/주민등록번호, 전화번호)
  - table   (rev17..rev24): 표 (행·열 그리드, 완전/양옆 열린 한국 행정 표)
  - twocol  (rev25..rev32): 2단 공고 (전폭 제목 배너 + 2단 본문 + 하단 날짜·기관명)

Each page is rendered at 300 dpi using Nanum fonts, degraded with realistic
skew/blur/illumination/noise/JPEG, embedded as a scanned PDF, and given an
invisible OCR text layer by running pdf-patch's own local OCR (`ocr.page_words`)
so errors, boxes, and reading order are realistic.

usage: .venv/bin/python -I tools/make_review_set.py [outdir]
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from pdf_patch import fonts, ocr, overlay

A4 = (595.28, 841.89)
DPI = 300
K = 72.0 / DPI


# ------------------------------------------------------------------ valid Korean IDs
def _make_brn(seed_9: str) -> str:
    """Compute a valid 10-digit Korean business registration number (NNN-NN-NNNNN)."""
    d = [int(c) for c in seed_9]
    w = (1, 3, 7, 1, 3, 7, 1, 3, 5)
    total = sum(d[i] * w[i] for i in range(9)) + (d[8] * 5) // 10
    chk = (10 - (total % 10)) % 10
    s = seed_9 + str(chk)
    return f"{s[:3]}-{s[3:5]}-{s[5:]}"


def _make_crn(seed_12: str) -> str:
    """Compute a valid 13-digit Korean corporate registration number (NNNNNN-NNNNNNN)."""
    d = [int(c) for c in seed_12]
    w = (1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2)
    rem = sum(d[i] * w[i] for i in range(12)) % 10
    chk = 0 if rem == 0 else 10 - rem
    s = seed_12 + str(chk)
    return f"{s[:6]}-{s[6:]}"


# ------------------------------------------------------------------ font loading
def _nanum_fonts(dpi: int = DPI) -> tuple[str, str]:
    sans, _ = fonts.resolve("NanumGothic-Regular", "sans")
    serif, _ = fonts.resolve("NanumMyeongjo-Regular", "serif")
    return sans, serif


def _load_pil_font(path: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, max(8, int(round(px))))


# ------------------------------------------------------------------ canvas & scan degradation
class PageCanvas:
    """300 dpi ink-coverage canvas tracking exact word boxes, reading order, and table cells."""

    def __init__(self, dpi: int = DPI):
        self.dpi = dpi
        self.k = 72.0 / dpi
        self.s = dpi / 300.0
        self.W = round(A4[0] / 72.0 * dpi)
        self.H = round(A4[1] / 72.0 * dpi)
        self.ink = Image.new("L", (self.W, self.H), 0)
        self.draw = ImageDraw.Draw(self.ink)
        self.words: list[dict[str, Any]] = []
        self.tables: list[dict[str, Any]] = []

    def put_line(self, x: float, y: float, text: str, font: ImageFont.FreeTypeFont, *, max_x: float | None = None) -> float:
        """Draw space-separated tokens left-to-right; wrap cleanly if `max_x` is exceeded."""
        start_x = x
        cur_x = x
        cur_y = y
        line_h = int(round(font.size * 1.48))
        space_w = font.getlength(" ")
        for raw_tok in text.split(" "):
            if not raw_tok:
                cur_x += space_w
                continue
            w = font.getlength(raw_tok)
            if max_x is not None and cur_x > start_x and cur_x + w > max_x:
                cur_x = start_x
                cur_y += line_h
            bb = self.draw.textbbox((cur_x, cur_y), raw_tok, font=font)
            self.draw.text((cur_x, cur_y), raw_tok, font=font, fill=255)
            if bb[2] > bb[0] and bb[3] > bb[1]:
                self.words.append({
                    "text": raw_tok,
                    "bbox_px": [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])],
                    "order": len(self.words),
                })
            cur_x += w + space_w
        return cur_y + line_h

    def put_centered(self, y: float, text: str, font: ImageFont.FreeTypeFont, *, x0: float = 0.0, x1: float | None = None) -> float:
        x1 = self.W if x1 is None else x1
        tw = font.getlength(text)
        x = x0 + max(0.0, (x1 - x0 - tw) / 2.0)
        return self.put_line(x, y, text, font)

    def put_right(self, x_right: float, y: float, text: str, font: ImageFont.FreeTypeFont) -> float:
        tw = font.getlength(text)
        return self.put_line(max(0.0, x_right - tw), y, text, font)

    def draw_table(
        self,
        cols: list[int],
        top_y: int,
        row_h: int,
        rows: list[list[str]],
        font_hdr: ImageFont.FreeTypeFont,
        font_cell: ImageFont.FreeTypeFont,
        *,
        open_sides: bool = False,
        right_align_cols: set[int] | None = None,
    ) -> int:
        right_align_cols = right_align_cols or set()
        lw = max(2, int(round(3 * self.s)))
        n_rows = len(rows)
        n_cols = len(cols) - 1
        bot_y = top_y + n_rows * row_h

        for r in range(n_rows + 1):
            yy = top_y + r * row_h
            self.draw.line([(cols[0], yy), (cols[-1], yy)], fill=255, width=lw + (1 if r in (0, 1, n_rows) else 0))
        v_cols = cols[1:-1] if open_sides else cols
        for cx in v_cols:
            self.draw.line([(cx, top_y), (cx, bot_y)], fill=255, width=lw)

        cells_gt: list[dict[str, Any]] = []
        for r, row in enumerate(rows):
            f = font_hdr if r == 0 else font_cell
            ty = top_y + r * row_h + max(8, (row_h - f.size) // 2 - 2)
            for c, val in enumerate(row):
                cl, cr = cols[c], cols[c + 1]
                cells_gt.append({
                    "row": r,
                    "col": c,
                    "text": val.strip(),
                    "bbox_px": [float(cl), float(top_y + r * row_h), float(cr), float(top_y + (r + 1) * row_h)],
                })
                if not val.strip():
                    continue
                pad = int(round(20 * self.s))
                if r == 0:
                    tw = f.getlength(val)
                    tx = cl + max(pad, (cr - cl - tw) / 2.0)
                elif c in right_align_cols:
                    tw = f.getlength(val)
                    tx = max(cl + pad, cr - pad - tw)
                else:
                    tx = cl + pad
                self.put_line(tx, ty, val, f)

        self.tables.append({
            "table_index": len(self.tables),
            "n_rows": n_rows,
            "n_cols": n_cols,
            "bbox_px": [float(cols[0]), float(top_y), float(cols[-1]), float(bot_y)],
            "cells": cells_gt,
        })
        return bot_y


def _rot_box_px(box: list[float], W: int, H: int, deg: float) -> list[float]:
    if not deg:
        return list(box)
    th = np.deg2rad(deg)
    cx, cy = W / 2.0, H / 2.0
    c, s = np.cos(th), np.sin(th)
    pts = []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])):
        dx, dy = x - cx, y - cy
        pts.append((cx + dx * c + dy * s, cy - dx * s + dy * c))
    xs, ys = zip(*pts)
    return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]


def _degrade_scan(ink: Image.Image, *, seed: int, skew: float, blur: float, noise: float) -> Image.Image:
    rng = np.random.default_rng(seed)
    im = ink.rotate(skew, resample=Image.BICUBIC, fillcolor=0) if skew else ink
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im, np.float32) / 255.0
    H, W = a.shape
    low = rng.normal(0, 1, (H // 64 + 2, W // 64 + 2)).astype(np.float32)
    low = np.asarray(Image.fromarray(low).resize((W, H), Image.BICUBIC), np.float32) * 3.5
    paper = 242.0 + low
    img = paper * (1.0 - a) + 26.0 * a + rng.normal(0, noise, a.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "L")


# ------------------------------------------------------------------ 4 Korean admin templates (32 pages)
STATUTE_DOCS = [
    ("서울특별시 지방보조금 관리 조례", "제1장 총칙", [
        "제1조(목적) 이 조례는 지방자치단체 보조금 관리에 관한 법률에서 위임된 사항과 그 시행에 필요한 사항을 규정함을 목적으로 한다.",
        "제2조(정의) 이 조례에서 사용하는 용어의 뜻은 다음 각 호와 같다.",
        "1. 지방보조금이란 시가 법인 또는 단체에 교부하는 금액을 말한다.",
        "2. 지방보조사업자는 제10조에 따라 사업계획을 제출하여야 한다.",
        "제3조의2(적용 범위) 이 조례는 2026. 3. 1. 이후 신청하는 사업부터 적용하며 지원 한도는 50,000,000원 이내로 한다.",
        "제10조(교부 신청) 보조금을 교부받으려는 자는 별지 제1호서식의 신청서에 사업계획서를 첨부하여 제출하여야 한다.",
        "제11조(정산 보고) 사업자는 사업 완료 후 2개월 이내에 별지 제12호서식에 따라 실적보고서를 제출하고 별표 1의 기준을 준수한다.",
    ]),
    ("부산광역시 행정절차 운영 규칙", "제2장 처분 절차", [
        "제1조(목적) 이 규칙은 행정절차법 제12조 및 제15조에 따른 처분 기준과 청문 절차를 정함을 목적으로 한다.",
        "제4조(송달 방법) 문서의 송달은 우편 또는 전자문서로 하며 2026. 5. 10. 부터 전자고지를 병행한다.",
        "제12조(의견 제출) 당사자는 통지를 받은 날부터 14일 이내에 별지 제3호서식으로 의견을 제출할 수 있다.",
        "제13조의1(청문 주재자) 시장은 제12조제1항제2호에 해당하는 경우 청문 주재자를 선정하여야 한다.",
        "제14조(비용 지원) 청문 참석자에게는 예산의 범위에서 100,000원 이내의 수당을 지급할 수 있다.",
        "제15조(서식 관리) 이 규칙에서 정하는 행정 서식은 별표 2와 별지 제5호서식에 따른다.",
    ]),
    ("경기도 공공데이터 이용 활성화 지침", "제1장 일반 원칙", [
        "제1조(목적) 이 지침은 공공데이터의 제공 및 이용 활성화에 관한 법률 제10조의 시행을 위하여 필요한 기준을 정한다.",
        "제2조(제공 대상) 각 부서는 기계 판독이 가능한 형태로 데이터를 개방하여야 하며 2026. 1. 15. 기준으로 갱신한다.",
        "제5조(품질 관리) 기관장은 연 1회 이상 별표 1의 품질 평가 지표에 따라 점검을 실시한다.",
        "제10조(제공 신청) 목록에 없는 데이터를 신청하려는 자는 별지 제1호서식을 작성하여 제출한다.",
        "제11조의2(수수료 산정) 실비 보상을 위한 수수료는 1건당 15,000원을 초과할 수 없다.",
        "제12조(분쟁 조정) 제공 거부에 불복하는 경우 제11조제2항에 따라 조정을 신청할 수 있다.",
    ]),
    ("인천광역시 청년 주거지원 사업 규정", "제3장 지원 기준", [
        "제1조(목적) 이 규정은 무주택 청년의 주거 안정을 위한 임차보증금 및 월세 지원 기준을 정한다.",
        "제6조(지원 대상) 공고일 2026. 4. 1. 현재 시에 주민등록을 둔 만 19세 이상 39세 이하 청년으로 한다.",
        "제7조(지원 금액) 월세 지원금은 월 200,000원 이내로 최대 12개월간 총 2,400,000원까지 지급한다.",
        "제10조(신청 서류) 신청인은 별지 제2호서식의 신청서와 임대차계약서 사본을 제출하여야 한다.",
        "제11조(지급 중단) 제6조제1항의 요건을 상실한 경우에는 별지 제8호서식으로 변경 신고를 하여야 한다.",
        "제12조(환수 절차) 허위 서류 제출 시 별표 3의 환수 기준에 따라 전액 환수한다.",
    ]),
    ("대구광역시 건축 조례 시행규칙", "제4장 건축 위원회", [
        "제1조(목적) 이 규칙은 건축 조례 제18조에 따라 건축위원회 운영 및 심의 절차를 규정한다.",
        "제8조(심의 대상) 연면적 3,000㎡ 이상 또는 11층 이상 건축물은 착공 전 심의를 받아야 한다.",
        "제9조의2(도서 제출) 건축주는 심의 예정일 15일 전까지 별지 제4호서식과 설계도서를 제출한다.",
        "제10조(심의 수수료) 검토 수수료는 1건당 350,000원으로 하며 2026. 6. 1. 부터 시행한다.",
        "제11조(회의록 공개) 간사는 제10조제1항에 따른 회의 결과를 7일 이내에 공개한다.",
        "제12조(수당 지급) 외부 위원에게는 별표 1의 지급 단가에 따라 참석 수당을 지급한다.",
    ]),
    ("대전광역시 사회복지시설 운영 지침", "제2장 회계 및 감사", [
        "제1조(목적) 이 지침은 사회복지사업법 제14조 및 같은 법 시행규칙 제10조에 따른 시설 회계 기준을 정한다.",
        "제3조(예산 편성) 시설장은 매년 2026. 12. 20. 까지 차년도 예산서를 작성하여 시장에게 제출한다.",
        "제10조(보조금 집행) 1건당 1,500,000원 이상의 물품 구매는 전자입찰 또는 비교견적을 거쳐야 한다.",
        "제11조(인건비 기준) 종사자 보수는 별표 2의 호봉표에 따르며 제10조제2항을 준용한다.",
        "제12조의1(지도 점검) 시장은 연 2회 별지 제6호서식의 점검표로 회계 집행 적정성을 확인한다.",
        "제13조(시정 조치) 지적 사항은 통보일로부터 30일 이내에 별지 제7호서식으로 결과를 보고한다.",
    ]),
    ("광주광역시 개인정보 보호 내부 관리계획", "제5장 안전성 확보 조치", [
        "제1조(목적) 이 계획은 개인정보 보호법 제29조에 따라 개인정보의 안전한 처리 기준을 정함을 목적으로 한다.",
        "제10조(접근 권한) 개인정보처리시스템 권한 부여 내역은 3년간 보관하며 별지 제1호서식에 기록한다.",
        "제11조(암호화 대상) 주민등록번호 및 계좌번호는 저장 시 반드시 암호화하여야 한다.",
        "제12조(접속 기록) 관리자는 월 1회 이상 접속 기록을 점검하고 이상 징후를 2026. 7. 1. 부터 자동 알림으로 관리한다.",
        "제13조의2(위탁 관리) 수탁기관의 보안 점검은 별표 1의 항목에 따르며 위탁 금액 30,000,000원 이상은 현장 점검한다.",
        "제14조(침해 대응) 유출 인지 시 제11조제3항에 따라 72시간 이내에 신고한다.",
    ]),
    ("울산광역시 지방계약 업무 처리 규정", "제3장 계약 체결 및 대가 지급", [
        "제1조(목적) 이 규정은 지방자치단체를 당사자로 하는 계약에 관한 법률 제9조의 집행 기준을 정한다.",
        "제10조(수의계약 한도) 추정가격 20,000,000원 이하의 물품 제조 및 용역은 1인 견적으로 체결할 수 있다.",
        "제11조(계약 보증금) 계약상대자는 계약금액의 10% 이상을 별지 제9호서식과 함께 납부하여야 한다.",
        "제12조(검사 및 검수) 담당 공무원은 납품 통보를 받은 날부터 14일 이내에 별지 제10호서식으로 검사를 완료한다.",
        "제13조(대가 지급) 검수 완료 후 5일 이내에 45,600,000원 이하의 소액 계약 대금을 지급하며 2026. 8. 15. 시행한다.",
        "제14조(지연 배상금) 기한 초과 시 별표 4의 요율에 따라 지체상금을 산정한다.",
    ]),
]

MEMO_DOCS = [
    ("행정안전부", "행정안전부-1240", "2026. 3. 15.", "서울특별시장(자치행정과장)",
     "2026년도 공공문서 디지털화 보조금 교부 결정 통지",
     "12,500,000원", _make_brn("101820415"), _make_crn("110111012345"), "850312-1******", "02-2100-3456",
     "별지 제1호서식", "디지털정부혁신과"),
    ("기획재정부", "기획재정부-2081", "2026. 4. 2.", "부산광역시장(예산담당관)",
     "국고보조사업 집행 실적 점검 및 정산 안내",
     "84,300,000원", _make_brn("204819203"), _make_crn("180111045678"), "791105-2******", "044-215-2114",
     "별지 제2호서식", "예산총괄과"),
    ("국토교통부", "국토교통부-3109", "2026. 5. 18.", "경기도지사(도시정책과장)",
     "도시계획시설 실시계획 인가 및 보상비 집행 협조",
     "250,000,000원", _make_brn("135821045"), _make_crn("134111078912"), "820719-1******", "044-201-3711",
     "별표 1", "도시정책과"),
    ("과학기술정보통신부", "과기정통부-1052", "2026. 6. 22.", "대전광역시장(정보화담당관)",
     "공공 AI 학습데이터 구축 사업 용역 계약 체결 통보",
     "148,750,000원", _make_brn("314820911"), _make_crn("160111033219"), "900125-2******", "044-202-6210",
     "별지 제4호서식", "데이터진흥과"),
    ("보건복지부", "보건복지부-4018", "2026. 7. 10.", "인천광역시장(복지정책과장)",
     "사회복지시설 기능보강 사업비 지원 확정 알림",
     "67,200,000원", _make_brn("121820776"), _make_crn("120111064521"), "760830-1******", "044-202-3020",
     "별지 제6호서식", "사회서비스정책과"),
    ("중소벤처기업부", "중기부-1904", "2026. 8. 25.", "대구광역시장(창업진흥과장)",
     "청년 창업기업 사업화 자금 지원 대상자 선정 결과",
     "35,000,000원", _make_brn("502814320"), _make_crn("170111091204"), "930414-2******", "044-204-7650",
     "별지 제3호서식", "창업정책과"),
    ("환경부", "환경부-2745", "2026. 9. 14.", "광주광역시장(기후대기과장)",
     "탄소중립 녹색생활 실천 지원금 교부 계획 통보",
     "92,400,000원", _make_brn("408821190"), _make_crn("200111052318"), "881003-1******", "044-201-6570",
     "별표 2", "기후전략과"),
    ("교육부", "교육부-5120", "2026. 10. 28.", "울산광역시장(인재교육과장)",
     "지역인재 장학사업 정산 검토 결과 및 잔액 반납 요청",
     "18,950,000원", _make_brn("610820341"), _make_crn("230111084129"), "840219-2******", "044-203-6420",
     "별지 제12호서식", "지역인재정책과"),
]

TABLE_DOCS = [
    ("2026년도 제1회 추가경정예산 집행 내역표", False, [180, 560, 1020, 1480, 1940, 2280], {1, 2, 3}, [
        ["항목", "예산액(원)", "집행액(원)", "잔액(원)", "비고"],
        ["인건비", "42,000,000", "38,500,000", "3,500,000", "정상 집행"],
        ["운영비", "18,400,000", "15,200,000", "3,200,000", "분기 정산"],
        ["여비", "6,500,000", "4,120,000", "2,380,000", "국내 출장"],
        ["자산취득비", "25,000,000", "24,800,000", "200,000", "장비 도입"],
        ["합계", "91,900,000", "82,620,000", "9,280,000", "집행률 89.9%"],
    ]),
    ("사업별 국고보조금 지원 기준표", True, [180, 540, 1120, 1620, 2280], {2}, [
        ["구분", "지원 대상", "지원 한도(원)", "사업 기간"],
        ["청년 창업", "예비 창업자", "30,000,000", "2026. 3. 1. ~ 12. 31."],
        ["주거 안정", "무주택 청년", "2,400,000", "2026. 4. 1. ~ 12. 31."],
        ["디지털 전환", "소상공인", "5,000,000", "2026. 5. 1. ~ 11. 30."],
        ["안전 보강", "복지 시설", "45,000,000", "2026. 2. 1. ~ 10. 31."],
    ]),
    ("공공시설물 정기 안전점검 현황표", False, [180, 420, 1040, 1520, 1860, 2280], {0}, [
        ["연번", "시설명", "점검일자", "결과", "담당자"],
        ["1", "중앙도서관 본관", "2026. 3. 12.", "양호", "김민수"],
        ["2", "시민체육관 별관", "2026. 3. 18.", "보통", "이서연"],
        ["3", "청소년수련관", "2026. 3. 25.", "양호", "박지훈"],
        ["4", "노인복지회관", "2026. 4. 2.", "보수필요", "최유진"],
        ["5", "어린이교통공원", "2026. 4. 9.", "양호", "정현우"],
    ]),
    ("행정장비 물품 구매 명세표", False, [180, 720, 1140, 1420, 1820, 2280], {2, 3, 4}, [
        ["품명", "규격", "수량", "단가(원)", "금액(원)"],
        ["고속 스캐너", "A4 양면 60ppm", "12", "850,000", "10,200,000"],
        ["업무용 모니터", "27인치 QHD", "24", "320,000", "7,680,000"],
        ["문서 세단기", "보안 4등급", "8", "410,000", "3,280,000"],
        ["백업 서버", "RAID 16TB", "2", "4,500,000", "9,000,000"],
        ["합계", "-", "46", "-", "30,160,000"],
    ]),
    ("지방보조금 심의위원회 위원 명단", True, [180, 560, 940, 1660, 2280], set(), [
        ["직위", "성명", "소속 기관", "임기"],
        ["위원장", "한정호", "한국행정연구원", "2025. 1. 1. ~ 2026. 12. 31."],
        ["부위원장", "송미경", "서울시립대학교", "2025. 1. 1. ~ 2026. 12. 31."],
        ["위원", "오재현", "대한회계법인", "2025. 7. 1. ~ 2027. 6. 30."],
        ["위원", "윤지혜", "법무법인 정의", "2025. 7. 1. ~ 2027. 6. 30."],
        ["간사", "강동원", "예산담당관실", "당연직"],
    ]),
    ("2026년 분기별 민원 처리 실적표", False, [180, 540, 960, 1380, 1820, 2280], {1, 2, 3, 4}, [
        ["분야", "접수(건)", "완료(건)", "진행(건)", "처리율(%)"],
        ["일반 행정", "1,240", "1,215", "25", "98.0"],
        ["건축 인허가", "385", "362", "23", "94.0"],
        ["세무 재정", "890", "882", "8", "99.1"],
        ["복지 지원", "1,520", "1,490", "30", "98.0"],
        ["합계", "4,035", "3,949", "86", "97.9"],
    ]),
    ("조례 개정 신·구조문 비교 요약표", True, [180, 560, 1220, 1880, 2280], set(), [
        ["조항", "현행 규정", "개정안", "사유"],
        ["제3조", "연 1회 점검", "연 2회 점검", "관리 강화"],
        ["제7조", "한도 10,000,000원", "한도 20,000,000원", "물가 반영"],
        ["제10조", "서면 제출만 허용", "전자문서 병행 허용", "편의 증진"],
        ["제12조", "14일 이내 보고", "30일 이내 보고", "기한 현실화"],
    ]),
    ("공공데이터 개방 목록 관리 대장", False, [180, 540, 1180, 1640, 2280], {2}, [
        ["관리번호", "데이터셋명", "건수", "갱신주기"],
        ["DATA-0101", "시내버스 정류장 위치", "12,450", "월 1회"],
        ["DATA-0102", "공영주차장 현황", "1,830", "분기 1회"],
        ["DATA-0103", "무인민원발급기 위치", "425", "반기 1회"],
        ["DATA-0104", "어린이보호구역 현황", "960", "월 1회"],
        ["DATA-0105", "공공와이파이 설치", "3,210", "분기 1회"],
    ]),
]

TWOCOL_DOCS = [
    ("2026년도 청년 창업지원 사업 참여자 모집 공고", "○○시 공고 제2026-105호",
     [
         "1. 사업 개요",
         "우리 시는 유망한 아이디어를 보유한 청년 예비 창업자의 성공적인 정착을 지원하기 위하여 2026년도 청년 창업지원 사업을 시행합니다.",
         "가. 지원 규모: 총 50개 팀 내외",
         "나. 사업 기간: 2026. 4. 1. ~ 2026. 11. 30.",
         "다. 지원 금액: 팀당 최대 30,000,000원",
         "2. 신청 자격",
         "공고일 현재 시에 주민등록을 두고 있는 만 19세 이상 39세 이하의 예비 창업자 또는 창업 3년 미만 기업 대표자로 합니다.",
         "제1조 및 제10조의 제한 사유에 해당하지 않아야 합니다.",
     ],
     [
         "3. 신청 방법 및 일정",
         "가. 접수 기간: 2026. 3. 10. ~ 2026. 3. 25.",
         "나. 제출 서류: 별지 제1호서식 참가신청서, 사업계획서, 사업자등록증 사본 각 1부",
         "다. 접수처: 시청 창업진흥과 방문 또는 온라인 제출",
         "4. 심사 및 선정",
         "1차 서류심사와 2차 발표평가를 거쳐 별표 1의 배점 기준에 따라 최종 대상자를 선정합니다.",
         "5. 문의 안내",
         "자세한 사항은 창업진흥과 02-2133-5410으로 문의하시기 바랍니다.",
     ], "2026. 3. 10.", "○ ○ 시 장"),
    ("도시계획시설 도로 확장사업 실시계획 인가 고시", "부산광역시 고시 제2026-214호",
     [
         "1. 사업의 명칭",
         "2026년 중앙대로 교통체계 개선 및 도로 확장공사",
         "2. 사업 시행지 위치",
         "부산광역시 중앙구 중앙대로 120번지 일원 연장 1,450m 구간",
         "3. 사업비 및 기간",
         "총사업비는 12,350,000,000원이며 시행 기간은 2026. 5. 1. 부터 2027. 12. 31. 까지로 합니다.",
         "4. 관계 법령",
         "국토의 계획 및 이용에 관한 법률 제88조 및 제91조에 따라 고시합니다.",
     ],
     [
         "5. 열람 장소 및 기간",
         "관계 도서는 고시일로부터 14일간 시청 도시계획과에서 일반인에게 열람합니다.",
         "6. 수용 및 사용 토지",
         "세부 편입 토지 조서는 별표 2에 게재하며 토지 소유자에게 개별 통지합니다.",
         "7. 이의 신청 방법",
         "이해관계인은 열람 기간 내에 별지 제3호서식으로 서면 의견을 제출할 수 있습니다.",
         "8. 문의처",
         "도시계획과 도로계획팀 051-888-3412로 연락 바랍니다.",
     ], "2026. 4. 20.", "부 산 광 역 시 장"),
    ("공공임대주택 예비입주자 모집 공고", "경기도 공고 제2026-318호",
     [
         "1. 모집 개요",
         "무주택 서민의 주거 안정을 위하여 행복주택 예비입주자 120세대를 다음과 같이 모집합니다.",
         "가. 공급 면적: 전용 26㎡ 및 36㎡",
         "나. 임대 보증금: 28,500,000원 기준",
         "다. 월 임대료: 165,000원 수준",
         "2. 입주 자격",
         "공고일 2026. 5. 15. 기준 세대 구성원 전원이 무주택자이며 소득 기준을 충족하여야 합니다.",
     ],
     [
         "3. 청약 접수 일정",
         "가. 인터넷 접수: 2026. 5. 25. ~ 2026. 5. 29.",
         "나. 서류 제출 대상자 발표: 2026. 6. 5.",
         "다. 당첨자 발표: 2026. 7. 10.",
         "4. 제출 서류 안내",
         "별지 제2호서식 공급신청서와 주민등록등본을 기한 내에 제출하여야 합니다.",
         "5. 상담 문의",
         "주거복지센터 031-8008-2210으로 문의하십시오.",
     ], "2026. 5. 15.", "경 기 도 지 사"),
    ("지역사랑상품권 가맹점 신규 등록 안내", "인천광역시 공고 제2026-409호",
     [
         "1. 등록 대상",
         "관내에 사업장을 두고 연 매출액 3,000,000,000원 이하인 소상공인 및 전통시장 점포를 대상으로 합니다.",
         "2. 등록 제외 업종",
         "대규모 점포, 사행성 업종 및 조례 제10조제2항에서 정한 제한 업종은 제외됩니다.",
         "3. 지원 혜택",
         "가맹점 결제 수수료 전액 지원 및 홍보물 무상 배포 혜택을 제공합니다.",
     ],
     [
         "4. 신청 절차",
         "가. 신청 기간: 2026. 6. 1. ~ 상시 접수",
         "나. 구비 서류: 별지 제1호서식 등록신청서 및 사업자등록증 사본 1부",
         "다. 처리 기한: 접수일로부터 7일 이내",
         "5. 유의 사항",
         "부정 유통 적발 시 제12조에 따라 가맹점 등록이 취소되며 과태료가 부과됩니다.",
         "6. 문의처",
         "소상공인정책과 032-440-4150으로 문의 바랍니다.",
     ], "2026. 6. 1.", "인 천 광 역 시 장"),
    ("지방공무원 공개경쟁 임용시험 시행계획 공고", "대구광역시 공고 제2026-512호",
     [
         "1. 선발 예정 인원",
         "2026년도 제1회 9급 공개경쟁 임용시험으로 행정직 85명, 시설직 24명 등 총 130명을 선발합니다.",
         "2. 시험 일정",
         "가. 원서 접수: 2026. 3. 23. ~ 2026. 3. 27.",
         "나. 필기 시험: 2026. 6. 20.",
         "다. 면접 시험: 2026. 8. 10. ~ 2026. 8. 14.",
         "3. 응시 수수료",
         "응시 수수료는 5,000원이며 기초생활수급자는 면제됩니다.",
     ],
     [
         "4. 응시 자격 요건",
         "임용시험령 제10조에 따른 결격사유가 없으며 2026. 1. 1. 이전부터 관내 거주 요건을 충족해야 합니다.",
         "5. 가산점 신청",
         "자격증 가산점은 별표 1의 기준에 따라 필기시험 시행 전일까지 등록하여야 합니다.",
         "6. 합격자 발표",
         "최종 합격자는 2026. 8. 28. 시 홈페이지에 공고하며 별지 제5호서식으로 임용 등록을 합니다.",
         "7. 문의처",
         "인사혁신과 채용팀 053-803-2710으로 문의하세요.",
     ], "2026. 2. 10.", "대 구 광 역 시 장"),
    ("행정예고: 공공도서관 운영 조례 일부개정안", "대전광역시 공고 제2026-604호",
     [
         "1. 개정 이유",
         "전자책 및 디지털 자료 이용 증가에 맞추어 대출 권수를 확대하고 야간 열람실 운영 시간을 합리화하려는 것입니다.",
         "2. 주요 내용",
         "가. 제5조 도서 대출 권수를 5권에서 10권으로 상향 조정",
         "나. 제11조 디지털 복사 수수료를 1매당 50원으로 정비",
         "다. 제14조 분실 도서 변상 기준을 별표 2로 신설",
     ],
     [
         "3. 의견 제출 안내",
         "이 개정안에 의견이 있는 기관이나 개인은 2026. 7. 20. 까지 의견서를 제출하여 주시기 바랍니다.",
         "가. 제출 양식: 별지 제4호서식 검토 의견서",
         "나. 기재 사항: 성명, 주소, 전화번호 및 찬반 의견",
         "다. 제출처: 시청 문화예술과 우편 또는 전자우편",
         "4. 문의처",
         "문화예술과 도서관팀 042-270-4420으로 문의 바랍니다.",
     ], "2026. 6. 30.", "대 전 광 역 시 장"),
    ("탄소중립 실천 포인트제 참여 안내 공고", "광주광역시 공고 제2026-711호",
     [
         "1. 제도 소개",
         "일상생활 속 친환경 활동을 실천하는 시민에게 현금처럼 사용할 수 있는 포인트를 지급하는 제도입니다.",
         "2. 참여 대상",
         "전자영수증 발급, 다회용기 이용, 대중교통 환승 등 10개 실천 항목 참여 시민 누구나 가능합니다.",
         "3. 지급 한도",
         "연간 최대 70,000원까지 반기별로 정산하여 계좌로 입금합니다.",
     ],
     [
         "4. 가입 및 실적 인정",
         "가. 운영 기간: 2026. 1. 1. ~ 2026. 12. 31.",
         "나. 지급 기준: 별표 1의 항목별 단가표 적용",
         "다. 이의 신청: 별지 제2호서식으로 14일 이내 제출",
         "5. 유의 사항",
         "제10조에 따라 허위 실적 등록 시 포인트 전액이 환수됩니다.",
         "6. 문의처",
         "기후대기과 062-613-4180으로 연락 바랍니다.",
     ], "2026. 1. 15.", "광 주 광 역 시 장"),
    ("재난피해 소상공인 긴급 경영안정자금 지원 공고", "울산광역시 공고 제2026-820호",
     [
         "1. 지원 목적",
         "자연재난으로 영업 피해를 입은 관내 소상공인의 신속한 경영 회복을 지원하기 위함입니다.",
         "2. 지원 내용",
         "가. 업체당 최대 10,000,000원 무이자 융자 및 보증료 지원",
         "나. 상환 조건: 2년 거치 3년 균등 분할 상환",
         "다. 총 지원 규모: 5,000,000,000원",
     ],
     [
         "3. 신청 기간 및 방법",
         "가. 접수 기간: 2026. 9. 1. ~ 2026. 9. 30.",
         "나. 제출 서류: 별지 제1호서식 지원신청서, 피해사실확인서, 사업자등록증 각 1부",
         "다. 접수 장소: 구청 경제진흥과 또는 신용보증재단",
         "4. 지급 결정",
         "제11조제1항에 따라 적격 심사 후 10일 이내에 지정 계좌로 지급합니다.",
         "5. 문의처",
         "경제정책과 052-229-2740으로 문의 바랍니다.",
     ], "2026. 9. 1.", "울 산 광 역 시 장"),
]


def _render_statute(idx: int, sans: str, serif: str) -> PageCanvas:
    title, chapter, paras = STATUTE_DOCS[idx]
    cv = PageCanvas(DPI)
    f_title = _load_pil_font(sans, 60)
    f_ch = _load_pil_font(sans, 46)
    f_body = _load_pil_font(serif, 41)
    y = 240.0
    y = cv.put_centered(y, title, f_title) + 40
    y = cv.put_centered(y, chapter, f_ch) + 60
    for p in paras:
        y = cv.put_line(210.0, y, p, f_body, max_x=cv.W - 210.0) + 28
    return cv


def _render_memo(idx: int, sans: str, serif: str) -> PageCanvas:
    org, docno, dt, recv, subj, amt, brn, crn, rrn, tel, annex, dept = MEMO_DOCS[idx]
    cv = PageCanvas(DPI)
    f_org = _load_pil_font(sans, 68)
    f_meta = _load_pil_font(sans, 40)
    f_body = _load_pil_font(serif, 42)
    y = 210.0
    y = cv.put_centered(y, org, f_org) + 55
    y = cv.put_line(210.0, y, f"수신  {recv}", f_meta) + 12
    y = cv.put_line(210.0, y, "(경유)", f_meta) + 12
    y = cv.put_line(210.0, y, f"제목  {subj}", f_meta, max_x=cv.W - 210.0) + 18
    cv.draw.line([(200, int(y)), (cv.W - 200, int(y))], fill=255, width=5)
    y += 45
    lines = [
        f"1. 귀 기관의 무궁한 발전을 기원합니다. 관련 문서({docno})와 관련하여 아래와 같이 통보합니다.",
        f"2. 지원 금액: 금 {amt}",
        f"3. 시행 일자: {dt}",
        f"4. 사업자등록번호: {brn}",
        f"5. 법인등록번호: {crn}",
        f"6. 대표자 주민등록번호: {rrn}",
        f"7. 정산 서류는 {annex}에 따라 기한 내 제출하시기 바랍니다. (문의: {dept} {tel})",
        "붙임  세부 사업계획서 및 교부조건 각 1부.  끝.",
    ]
    for ln in lines:
        y = cv.put_line(210.0, y, ln, f_body, max_x=cv.W - 210.0) + 24
    y += 80
    y = cv.put_centered(y, f"{org} 장 관", _load_pil_font(sans, 56)) + 50
    cv.put_line(210.0, y, f"시행  {docno}  ({dt})  /  공개", _load_pil_font(sans, 36))
    return cv


def _render_table(idx: int, sans: str, serif: str) -> PageCanvas:
    title, open_sides, cols, right_cols, rows = TABLE_DOCS[idx]
    cv = PageCanvas(DPI)
    f_title = _load_pil_font(sans, 56)
    f_sub = _load_pil_font(serif, 40)
    f_hdr = _load_pil_font(sans, 38)
    f_cell = _load_pil_font(serif, 37)
    y = 240.0
    y = cv.put_centered(y, title, f_title) + 45
    y = cv.put_line(190.0, y, f"작성 기준일: 2026. {idx + 3}. 15. (단위: 원, 건)", f_sub) + 35
    bot_y = cv.draw_table(cols, int(y), 110, rows, f_hdr, f_cell, open_sides=open_sides, right_align_cols=right_cols)
    y = float(bot_y) + 75
    y = cv.put_line(190.0, y, f"주: 위 내역은 제{idx + 1}조 및 별표 {idx + 1}의 기준에 따라 작성하였습니다.", f_sub, max_x=cv.W - 190.0) + 40
    cv.put_right(cv.W - 200.0, y, "확인자: 예산담당관 (인)", f_sub)
    return cv


def _render_twocol(idx: int, sans: str, serif: str) -> PageCanvas:
    title, notice_no, left_lines, right_lines, dt, issuer = TWOCOL_DOCS[idx]
    cv = PageCanvas(DPI)
    f_no = _load_pil_font(sans, 38)
    f_title = _load_pil_font(sans, 54)
    f_body = _load_pil_font(serif, 38)
    f_foot = _load_pil_font(sans, 48)
    y = 210.0
    y = cv.put_line(190.0, y, notice_no, f_no) + 25
    y = cv.put_centered(y, title, f_title) + 35
    cv.draw.line([(190, int(y)), (cv.W - 190, int(y))], fill=255, width=4)
    col_top = y + 45

    # Left column: x in [190, 1170] (~235 pt wide), gutter [1170, 1310] (~34 pt wide), right [1310, 2290]
    ly = col_top
    for ln in left_lines:
        ly = cv.put_line(190.0, ly, ln, f_body, max_x=1170.0) + 20
    ry = col_top
    for ln in right_lines:
        ry = cv.put_line(1310.0, ry, ln, f_body, max_x=2290.0) + 20

    foot_y = max(ly, ry) + 75
    cv.draw.line([(190, int(foot_y - 30)), (cv.W - 190, int(foot_y - 30))], fill=255, width=3)
    foot_y = cv.put_centered(foot_y, dt, f_body) + 35
    cv.put_centered(foot_y, issuer, f_foot)
    return cv


def _write_ocr_layer(page: pymupdf.Page, words: list[tuple]) -> None:
    """Write OUR `ocr.page_words` output into `page` as invisible hidden text."""
    if not words:
        return
    non_ascii = "".join(w[4] for w in words if not str(w[4]).isascii())
    cjk_font = fonts.subset_font("korea", non_ascii + " ") if non_ascii else None
    helv_font = pymupdf.Font("helv")
    for i, w in enumerate(words):
        x0, y0, x1, y1, tok = w[:5]
        tok = str(tok).strip()
        if not tok:
            continue
        r = pymupdf.Rect(x0, y0, x1, y1)
        if r.is_empty:
            continue
        font = helv_font if tok.isascii() else cjk_font
        # Preserve inter-word spacing on same line so baseline PDF extraction is fair.
        same_line_next = False
        next_x0 = r.x1
        if i + 1 < len(words):
            nx0, ny0, nx1, ny1 = words[i + 1][:4]
            v_ov = min(r.y1, ny1) - max(r.y0, ny0)
            if v_ov >= 0.30 * max(1.0, min(r.height, ny1 - ny0)) and nx0 > r.x0:
                same_line_next = True
                next_x0 = nx0
        if same_line_next and font is not None:
            fs = max(r.height * 0.85, 1.0)
            nw = font.text_length(tok, fontsize=fs) or 1.0
            ns = font.text_length(tok + " ", fontsize=fs) or nw
            des_x1 = r.x0 + r.width * (ns / nw)
            cap_x1 = max(r.x1, next_x0 - 0.1) if next_x0 > r.x1 else r.x1
            overlay.insert_hidden_text(page, pymupdf.Rect(r.x0, r.y0, min(des_x1, cap_x1), r.y1), tok + " ", font=font)
        else:
            overlay.insert_hidden_text(page, r, tok, font=font)


def build_one(
    doc_id: str,
    category: str,
    cat_idx: int,
    outdir: Path,
    *,
    seed: int,
    sans: str,
    serif: str,
    layer_ocr_dpi: int = 200,
) -> dict[str, Any]:
    builders = {
        "statute": _render_statute,
        "memo": _render_memo,
        "table": _render_table,
        "twocol": _render_twocol,
    }
    cv = builders[category](cat_idx, sans, serif)
    rng = np.random.default_rng(seed)
    skew = float(rng.choice([-0.55, -0.35, -0.2, 0.2, 0.35, 0.55]))
    blur = float(rng.uniform(0.55, 0.90))
    noise = float(rng.uniform(3.0, 5.5))
    jpeg_q = int(rng.integers(58, 76))

    scan_img = _degrade_scan(cv.ink, seed=seed, skew=skew, blur=blur, noise=noise)

    # Transform ground-truth boxes to match skew, convert px -> unrotated page points.
    truth_words = []
    for w in cv.words:
        rb = _rot_box_px(w["bbox_px"], cv.W, cv.H, skew)
        truth_words.append({
            "text": w["text"],
            "bbox": [round(v * K, 2) for v in rb],
            "order": w["order"],
        })
    truth_tables = []
    for t in cv.tables:
        tb = _rot_box_px(t["bbox_px"], cv.W, cv.H, skew)
        cells = []
        for c in t["cells"]:
            cb = _rot_box_px(c["bbox_px"], cv.W, cv.H, skew)
            cells.append({
                "row": c["row"],
                "col": c["col"],
                "text": c["text"],
                "bbox": [round(v * K, 2) for v in cb],
            })
        truth_tables.append({
            "table_index": t["table_index"],
            "n_rows": t["n_rows"],
            "n_cols": t["n_cols"],
            "bbox": [round(v * K, 2) for v in tb],
            "cells": cells,
        })

    pdf_path = outdir / f"{doc_id}.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=A4[0], height=A4[1])
        buf = io.BytesIO()
        scan_img.save(buf, "JPEG", quality=jpeg_q)
        w_img, h_img = scan_img.size
        head = f"<< /Type /XObject /Subtype /Image /Width {w_img} /Height {h_img} /ColorSpace /DeviceGray /BitsPerComponent 8 >>"
        xobj = overlay.new_stream_object(doc, head, buf.getvalue(), filter="/DCTDecode")
        overlay.place_image(doc, page, xobj, pymupdf.Matrix(A4[0], 0, 0, A4[1], 0, 0))

        # Run OUR local OCR on this scanned page and write its output as the invisible layer.
        ocr_words = ocr.page_words(page, dpi=layer_ocr_dpi)
        _write_ocr_layer(page, ocr_words)
        doc.set_metadata({"producer": "pdf-patch review eval set", "creator": doc_id})
        doc.save(pdf_path, garbage=3, deflate=True)

    truth = {
        "id": doc_id,
        "category": category,
        "dpi": DPI,
        "layer_ocr_dpi": layer_ocr_dpi,
        "degradation": {"skew": skew, "blur": round(blur, 3), "noise": round(noise, 3), "jpeg_q": jpeg_q},
        "pages": [{
            "page": 1,
            "words": truth_words,
            "tables": truth_tables,
            "text": " ".join(w["text"] for w in truth_words),
        }],
    }
    truth_path = outdir / f"{doc_id}.truth.json"
    with open(truth_path, "w", encoding="utf-8") as fh:
        json.dump(truth, fh, ensure_ascii=False, indent=1)
        fh.write("\n")

    return {"id": doc_id, "category": category, "truth_words": len(truth_words),
            "ocr_words": len(ocr_words), "tables": len(truth_tables), "layer_ocr_dpi": layer_ocr_dpi}


def main(outdir_arg: str | None = None) -> None:
    if not ocr.available():
        raise RuntimeError("Local OCR models are required to build corpus/review/. Run `pdf-patch ocr-models --fetch`.")
    outdir = Path(outdir_arg or (sys.argv[1] if len(sys.argv) > 1 else "corpus/review"))
    outdir.mkdir(parents=True, exist_ok=True)
    sans, serif = _nanum_fonts(DPI)

    specs: list[tuple[str, str, int]] = []
    n = 1
    for cat in ("statute", "memo", "table", "twocol"):
        for i in range(8):
            specs.append((f"rev{n:02d}-{cat}", cat, i))
            n += 1

    manifest = []
    for k, (doc_id, cat, cat_idx) in enumerate(specs):
        # Half of initial layers created at 150 dpi (typical legacy/fast OCR), half at default 200 dpi.
        layer_dpi = 150 if (cat_idx % 2 == 0) else 200
        info = build_one(doc_id, cat, cat_idx, outdir, seed=2026 + k, sans=sans, serif=serif, layer_ocr_dpi=layer_dpi)
        manifest.append(info)
        print(f"wrote {doc_id:<14} cat={cat:<7} dpi={layer_dpi} truth_words={info['truth_words']:>3} ocr_words={info['ocr_words']:>3} tables={info['tables']}", flush=True)

    with open(outdir / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump({"pages": len(manifest), "documents": manifest}, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"Done: {len(manifest)} pages in {outdir}")


if __name__ == "__main__":
    main()
