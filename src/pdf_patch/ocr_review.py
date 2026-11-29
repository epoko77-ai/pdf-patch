"""Machine-readable OCR review engine ("겉만 OCR된 PDF를, AI가 정확히 읽는 PDF로").

Inspects scanned PDFs with hidden OCR text layers, flags and corrects errors in
the invisible text layer, fits word boxes to printed ink, detects table grids
using `fields.py`'s rule detector, and orders words with banner-aware XY-cut
reading order. Visual page appearance stays bit-identical; outputs are written
via incremental save (`overlay.open_copy` + `overlay.save_incremental`).

Note: Tagged-PDF structure tree (`/StructTreeRoot`) emission is planned as a
follow-up; this module repairs the invisible text layer, word boxes, and
content-stream reading order, and exports structured JSON/TXT/CSV.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
import uuid
from typing import Any

import cv2
import numpy as np
import pymupdf

from . import fields as fields_mod
from . import fonts, i18n, inspector, ocr, overlay, provenance
from .geometry import page_box, placements, rect_from_displayed, rect_to_displayed

# Reason codes emitted by scan()
REASON_DISAGREE = "disagree"
REASON_LOW_CONFIDENCE = "low_confidence"
REASON_PATTERN = "pattern"
REASON_MISSING_TEXT = "missing_text"
REASON_BOX_MISMATCH = "box_mismatch"

REVIEW_MODE = "ocr-review"

_ORIG_PAGE_WORDS = ocr.page_words
_OCR_CONF_CACHE: OrderedDict[tuple, list[dict[str, Any]]] = OrderedDict()
_OCR_CONF_CACHE_MAX = 64

# Built-in fallback copy mirroring out/agy/taskMR.locale.json until merged into locales/*.json.
_FALLBACK_LOCALE: dict[str, dict[str, str]] = {
    "ko": {
        "help.review": "스캔 PDF의 숨은 OCR 텍스트·좌표·읽기 순서·표를 점검하고 바로잡습니다",
        "help.reviewAccept": "자동 반영 수준: none(명시 정정만) 또는 high(신뢰도 높은 항목 자동 반영)",
        "help.reviewApply": "화면은 그대로 두고 숨은 OCR 텍스트·좌표·읽기 순서를 증분 저장으로 반영합니다",
        "help.reviewAudit": "변경 전·후 텍스트와 시각을 기록할 감사 JSON 경로 (주의: 문서 텍스트가 포함됩니다)",
        "help.reviewCorrections": "검토 보고서 또는 정정 목록 JSON 파일",
        "help.reviewDpi": "로컬 OCR 렌더링 해상도 DPI (기본값 200)",
        "help.reviewExport": "읽기 순서로 정렬된 텍스트·좌표(JSON/TXT)와 표(CSV)를 내보냅니다",
        "help.reviewFormat": "내보내기 형식: json 또는 txt (기본값 json)",
        "help.reviewIncludeText": "보고서에 문서 전체 텍스트와 OCR 단어 목록을 포함합니다 (기본값: 미포함)",
        "help.reviewJson": "결과를 JSON으로 출력합니다",
        "help.reviewOut": "결과를 저장할 파일 경로",
        "help.reviewPages": "대상 쪽 범위 (1부터 시작, 예: 1,3-5)",
        "help.reviewPdf": "대상 PDF 파일",
        "help.reviewReorder": "XY-cut 읽기 순서로 숨은 텍스트 레이어를 다시 씁니다 (화면 변화 없음)",
        "help.reviewScan": "OCR 텍스트 레이어를 재인식·규칙·잉크 좌표로 점검해 검토 항목을 찾습니다",
        "help.reviewTables": "감지한 표 셀(page,table,row,col,text)을 저장할 CSV 경로",
        "review.applySummary": "→ {output} (원본 유지 · 정정 {corrected}건, 추가 {added}건, 좌표 보정 {boxes_fitted}건, 순서 재정렬 {reordered_pages}쪽, 레이어 생성 {layers_created}쪽)",
        "review.auditNotice": "감사 파일 저장됨: {path} (주의: 문서 텍스트의 변경 전·후 내용이 포함됩니다)",
        "review.exportWritten": "내보내기 결과를 저장했습니다 → {path}",
        "review.ocrUnavailable": "로컬 OCR을 사용할 수 없어 재인식을 건너뜁니다. pdf-patch ocr-models로 상태를 확인하세요.",
        "review.reason.box_mismatch": "좌표 불일치",
        "review.reason.disagree": "재인식 불일치",
        "review.reason.low_confidence": "낮은 신뢰도",
        "review.reason.missing_text": "누락 텍스트",
        "review.reason.pattern": "행정 규칙",
        "review.scanItem": "    - [{reason}] {page}쪽 영역={bbox} 현재={current!r} → 제안={suggested!r} (신뢰도 {confidence:.2f})",
        "review.scanOfferOcr": "  {page}쪽 ({route}): 텍스트 레이어 없음 → 전체 OCR 레이어 생성 가능 ({ocr_words}개 단어 감지)",
        "review.scanPage": "  {page}쪽 ({route}): 기존 단어 {layer}개 · 검토 {items}건",
        "review.scanSummary": "{file}: {pages}쪽 점검 · 검토 항목 {items}건 (자동 반영 가능 {auto}건)",
        "review.scanWritten": "검토 보고서를 저장했습니다 → {path}",
        "review.tablesWritten": "표 {tables}개 ({cells}셀)를 CSV로 저장했습니다 → {path}",
    },
    "en": {
        "help.review": "Review, fix, reorder and export the hidden OCR text layer of scanned PDFs",
        "help.reviewAccept": "Auto-accept level: none (explicit corrections only) or high (high-confidence fixes)",
        "help.reviewApply": "Apply text-layer corrections and reading order via incremental save without changing page visuals",
        "help.reviewAudit": "Write an audit sidecar JSON (old→new, timestamp; WARNING: contains document text)",
        "help.reviewCorrections": "JSON file with a scan report or correction items",
        "help.reviewDpi": "Local OCR render resolution in DPI (default 200)",
        "help.reviewExport": "Export words, reading order (JSON/TXT) and detected tables (CSV)",
        "help.reviewFormat": "Export format: json or txt (default json)",
        "help.reviewIncludeText": "Include full document text and OCR words in the report (omitted by default)",
        "help.reviewJson": "Print the result as JSON",
        "help.reviewOut": "Destination file path",
        "help.reviewPages": "Pages to process (1-based, e.g. 1,3-5)",
        "help.reviewPdf": "Target PDF file",
        "help.reviewReorder": "Rewrite hidden text in XY-cut reading order (visuals unchanged)",
        "help.reviewScan": "Scan an OCR text layer for disagreements, low confidence, admin patterns, missing text and box mismatches",
        "help.reviewTables": "Write detected table cells (page,table,row,col,text) to a CSV file",
        "review.applySummary": "→ {output} (original preserved · corrected {corrected}, added {added}, boxes fitted {boxes_fitted}, reordered {reordered_pages} page(s), layers created {layers_created})",
        "review.auditNotice": "Audit sidecar written: {path} (WARNING: contains old/new document text)",
        "review.exportWritten": "Saved export → {path}",
        "review.ocrUnavailable": "Local OCR is unavailable; skipping re-OCR. Run pdf-patch ocr-models to check setup.",
        "review.reason.box_mismatch": "box mismatch",
        "review.reason.disagree": "re-OCR disagreement",
        "review.reason.low_confidence": "low confidence",
        "review.reason.missing_text": "missing text",
        "review.reason.pattern": "admin pattern",
        "review.scanItem": "    - [{reason}] p.{page} bbox={bbox} current={current!r} → suggested={suggested!r} (conf {confidence:.2f})",
        "review.scanOfferOcr": "  Page {page} ({route}): no text layer → full OCR layer creation available ({ocr_words} word(s) detected)",
        "review.scanPage": "  Page {page} ({route}): {layer} layer word(s) · {items} review item(s)",
        "review.scanSummary": "{file}: scanned {pages} page(s) · {items} review item(s) ({auto} high-confidence)",
        "review.scanWritten": "Saved review report → {path}",
        "review.tablesWritten": "Exported {tables} table(s) ({cells} cell(s)) to CSV → {path}",
    },
}


def _tr(key: str, **values: Any) -> str:
    """Translate via `i18n.tr`, falling back to bundled strings before locale merge."""
    try:
        return i18n.tr(key, **values)
    except KeyError:
        lang = i18n.current_language()
        template = _FALLBACK_LOCALE.get(lang, _FALLBACK_LOCALE["en"])[key]
        return template.format(**values)


def clear_cache() -> None:
    """Clear local OCR confidence cache."""
    _OCR_CONF_CACHE.clear()


# ------------------------------------------------------------------ geometry & pages
def parse_pages(spec: str | list[int] | tuple[int, ...] | set[int] | None, page_count: int) -> list[int]:
    """Resolve a 1-based page specification into sorted unique 0-based page indices."""
    if spec is None:
        return list(range(page_count))
    chosen: set[int] = set()
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if not parts:
            raise ValueError("page number outside document")
        for part in parts:
            if "-" in part:
                lo_s, sep, hi_s = part.partition("-")
                if not sep or "-" in hi_s or not lo_s.strip().isdigit() or not hi_s.strip().isdigit():
                    raise ValueError("page number outside document")
                lo, hi = int(lo_s), int(hi_s)
                if lo < 1 or hi < lo or hi > page_count:
                    raise ValueError("page number outside document")
                chosen.update(range(lo - 1, hi))
            else:
                if not part.isdigit():
                    raise ValueError("page number outside document")
                p = int(part)
                if p < 1 or p > page_count:
                    raise ValueError("page number outside document")
                chosen.add(p - 1)
    else:
        for p in spec:
            if not isinstance(p, int) or isinstance(p, bool) or p < 1 or p > page_count:
                raise ValueError("page number outside document")
            chosen.add(p - 1)
    return sorted(chosen)


def _rect_list(r: pymupdf.Rect | list[float] | tuple[float, ...]) -> list[float]:
    return [round(float(v), 2) for v in r]


def rect_iou(a: pymupdf.Rect | list[float] | tuple[float, ...],
             b: pymupdf.Rect | list[float] | tuple[float, ...]) -> float:
    """Intersection-over-Union of two axis-aligned rectangles."""
    ra, rb = pymupdf.Rect(a), pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    ia = abs(inter.width * inter.height)
    ua = abs(ra.width * ra.height) + abs(rb.width * rb.height) - ia
    return float(ia / ua) if ua > 1e-9 else 0.0


def _overlap_over_min(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    denom = min(abs(a.width * a.height), abs(b.width * b.height))
    return float(abs(inter.width * inter.height) / denom) if denom > 1e-9 else 0.0


def _overlap_frac(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    denom = abs(a.width * a.height)
    return float(abs(inter.width * inter.height) / denom) if denom > 1e-9 else 0.0


def _norm_text(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip())


def _is_punct_only(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    return all(unicodedata.category(ch)[0] in ("P", "S", "Z") for ch in t)


# ------------------------------------------------------------------ word extraction
@dataclass
class WordBox:
    text: str
    bbox: list[float]  # unrotated page space [x0, y0, x1, y1]
    order: int = 0
    conf: float | None = None
    min_char_conf: float | None = None
    visibility: str = "invisible"
    seqno: int = 0


def extract_layer_words(page: pymupdf.Page, *, visibility: str = "hidden",
                        spans: list[inspector.Span] | None = None) -> list[WordBox]:
    """Extract words from PDF text spans in content-stream order.

    `visibility`: "hidden" (non-visible OCR spans), "visible", or "all".
    Splitting at whitespace and inter-span word gaps preserves individual words
    both for single-word `insert_hidden_text` layers and character-span OCR PDFs.
    """
    spans = inspector.text_spans(page) if spans is None else spans
    rot = page.rotation_matrix
    pbox = page_box(page)
    selected = []
    for sp in spans:
        if visibility == "hidden" and sp.visibility == "visible":
            continue
        if visibility == "visible" and sp.visibility != "visible":
            continue
        selected.append(sp)

    words: list[WordBox] = []
    cur_chars: list[str] = []
    cur_rect: pymupdf.Rect | None = None
    cur_vis = "invisible"
    cur_seq = 0
    prev_disp: pymupdf.Rect | None = None
    prev_span_id: int | None = None

    def flush() -> None:
        nonlocal cur_chars, cur_rect
        if cur_chars and cur_rect is not None:
            txt = _norm_text("".join(cur_chars))
            clamped = cur_rect & pbox
            if txt and not clamped.is_empty:
                words.append(WordBox(
                    text=txt,
                    bbox=_rect_list(clamped),
                    order=len(words),
                    visibility=cur_vis,
                    seqno=cur_seq,
                ))
        cur_chars = []
        cur_rect = None

    for sid, sp in enumerate(selected):
        if sp.chars:
            for ch, _origin, cbox in sp.chars:
                if ch.isspace():
                    flush()
                    prev_disp = None
                    prev_span_id = None
                    continue
                cr = pymupdf.Rect(cbox)
                if cr.is_empty:
                    continue
                disp = cr * rot
                if prev_disp is not None and cur_chars:
                    same_span = sid == prev_span_id
                    v_ov = min(prev_disp.y1, disp.y1) - max(prev_disp.y0, disp.y0)
                    min_h = max(1.0, min(prev_disp.height, disp.height))
                    h_gap = disp.x0 - prev_disp.x1
                    same_line = v_ov >= 0.25 * min_h
                    back_jump = disp.x0 < prev_disp.x0 - 0.35 * min_h
                    gap_limit = (0.24 * min_h) if same_span else max(0.8, 0.13 * min_h)
                    if not same_line or back_jump or h_gap > gap_limit:
                        flush()
                if not cur_chars:
                    cur_rect = pymupdf.Rect(cr)
                    cur_vis = sp.visibility
                    cur_seq = sp.seqno
                else:
                    cur_rect |= cr
                cur_chars.append(ch)
                prev_disp = disp
                prev_span_id = sid
        else:
            flush()
            txt = _norm_text(sp.text)
            r = pymupdf.Rect(sp.bbox) & pbox
            if txt and not r.is_empty:
                for tok in txt.split():
                    words.append(WordBox(
                        text=tok,
                        bbox=_rect_list(r),
                        order=len(words),
                        visibility=sp.visibility,
                        seqno=sp.seqno,
                    ))
            prev_disp = None
            prev_span_id = None
    flush()
    return words


# ------------------------------------------------------------------ OCR with confidences
def _split_line_words_with_conf(
    line_quad: Any,
    text: str,
    line_score: float,
    char_items: Any = None,
) -> list[tuple[float, float, float, float, str, float, float]]:
    """Split one RapidOCR line into `(x0, y0, x1, y1, token, mean_conf, min_conf)`."""
    tokens = ocr._split_line_words(line_quad, text, char_items)
    if not tokens:
        return []
    nonspace = [ch for ch in text.strip() if not ch.isspace()]
    char_scores: list[float] | None = None
    if char_items and len(char_items) == len(nonspace):
        if all(isinstance(it, (tuple, list)) and len(it) >= 3 and it[0] == ch for it, ch in zip(char_items, nonspace)):
            char_scores = [float(it[1]) if it[1] is not None else line_score for it in char_items]

    out: list[tuple[float, float, float, float, str, float, float]] = []
    pos = 0
    for x0, y0, x1, y1, tok in tokens:
        ns_len = sum(1 for c in tok if not c.isspace())
        if char_scores is not None and pos + ns_len <= len(char_scores) and ns_len > 0:
            seg = char_scores[pos:pos + ns_len]
            mean_c = sum(seg) / len(seg)
            min_c = min(seg)
            pos += ns_len
        else:
            mean_c = line_score
            min_c = line_score
        out.append((x0, y0, x1, y1, tok, float(mean_c), float(min_c)))
    return out


def _ocr_words(page: pymupdf.Page, *, dpi: int = 200) -> list[WordBox]:
    """Run local OCR on `page` returning `WordBox` list with confidence scores.

    Honours monkeypatching of `pdf_patch.ocr.page_words`; when unpatched, uses
    RapidOCR's per-character and per-line scores directly without double inference.
    """
    if ocr.page_words is not _ORIG_PAGE_WORDS:
        try:
            raw = ocr.page_words(page, dpi=dpi)
        except TypeError:
            raw = ocr.page_words(page)
        out: list[WordBox] = []
        for idx, item in enumerate(raw):
            x0, y0, x1, y1, tok = item[:5]
            conf = float(item[8]) if len(item) >= 9 and item[8] is not None else 0.95
            min_c = float(item[9]) if len(item) >= 10 and item[9] is not None else conf
            txt = _norm_text(str(tok))
            if txt:
                out.append(WordBox(
                    text=txt,
                    bbox=_rect_list([x0, y0, x1, y1]),
                    order=idx,
                    conf=round(conf, 4),
                    min_char_conf=round(min_c, 4),
                ))
        return out

    key = ocr._cache_key(page, dpi)
    if key is not None and key in _OCR_CONF_CACHE:
        _OCR_CONF_CACHE.move_to_end(key)
        return [WordBox(**d) for d in _OCR_CONF_CACHE[key]]

    if not ocr.available():
        # Delegate to ocr.page_words so its one-time warning behaviour stays consistent.
        ocr.page_words(page, dpi=dpi)
        return []

    scale = min(float(dpi) / 72.0, ocr._MAX_RENDER_SIDE / max(page.rect.width, page.rect.height, 1.0))
    res, left, top = ocr._recognize_page(page, scale)
    if res is None:
        return []
    txts = getattr(res, "txts", None)
    boxes = getattr(res, "boxes", None)
    scores = getattr(res, "scores", None) or ()
    word_results = getattr(res, "word_results", None) or ()
    words: list[WordBox] = []
    if txts and boxes is not None and len(boxes) > 0:
        lines = []
        for idx, (quad, txt) in enumerate(zip(boxes, txts)):
            if not txt or not str(txt).strip():
                continue
            lscore = float(scores[idx]) if idx < len(scores) and scores[idx] is not None else 0.95
            char_items = word_results[idx] if idx < len(word_results) else None
            lx0, ly0, lx1, ly1 = ocr._quad_bbox(quad)
            cy = (ly0 + ly1) / 2.0 + top
            lines.append((cy, lx0, quad, str(txt), lscore, char_items))
        lines.sort(key=lambda item: (round(item[0] / max(6.0, 0.08 * scale * 72.0)), item[1]))
        disp_box = pymupdf.Rect(0, 0, page.rect.width, page.rect.height)
        pbox = page_box(page)
        for _, _, quad, txt, lscore, char_items in lines:
            for px0, py0, px1, py1, tok, mean_c, min_c in _split_line_words_with_conf(quad, txt, lscore, char_items):
                disp = pymupdf.Rect((px0 + left) / scale, (py0 + top) / scale,
                                    (px1 + left) / scale, (py1 + top) / scale) & disp_box
                if disp.is_empty:
                    continue
                unrot = rect_from_displayed(page, disp) & pbox
                if unrot.is_empty:
                    continue
                t_norm = _norm_text(tok)
                if not t_norm:
                    continue
                words.append(WordBox(
                    text=t_norm,
                    bbox=_rect_list(unrot),
                    order=len(words),
                    conf=round(mean_c, 4),
                    min_char_conf=round(min_c, 4),
                ))

    if key is not None:
        _OCR_CONF_CACHE[key] = [
            {"text": w.text, "bbox": list(w.bbox), "order": w.order,
             "conf": w.conf, "min_char_conf": w.min_char_conf,
             "visibility": w.visibility, "seqno": w.seqno}
            for w in words
        ]
        _OCR_CONF_CACHE.move_to_end(key)
        while len(_OCR_CONF_CACHE) > _OCR_CONF_CACHE_MAX:
            _OCR_CONF_CACHE.popitem(last=False)
    return words


# ------------------------------------------------------------------ Korean admin pattern rules
_CONFUSABLE_TO_DIGIT = str.maketrans({
    "O": "0", "o": "0", "ㅇ": "0",
    "l": "1", "I": "1", "|": "1", "ㅣ": "1",
})

# Suffixes that can follow a Korean numeric expression without being an English word/unit.
_NUM_UNIT_RE = re.compile(
    r"^(?:원정|원|천원|만원|억원|건|명|개|호|호의|년|월|일|시|분|초|층|번지|번|회|차|쪽|페이지|"
    r"조|항|목|편|장|절|관|㎡|m²|km|cm|mm|kg|%|％|세|인|배|등|까지|부터|이상|이하|미만|초과|이내)?$"
)

# Article / paragraph / item numbering: 제l조, 제I조, 제1O조, 제3조의l, 재1조
_ARTICLE_RE = re.compile(
    r"^(?P<pre>[\[(「『]?)(?P<je>[제재])\s*(?P<num>[0-9OolI|ㅣ]+)"
    r"(?P<sub_pre>조의\s*)(?P<sub_num>[0-9OolI|ㅣ]+)(?P<tail>.*)$"
    r"|^(?P<pre2>[\[(「『]?)(?P<je2>[제재])\s*(?P<num2>[0-9OolI|ㅣ]+)\s*(?P<unit>조|항|호|편|장|절|관)(?P<tail2>.*)$"
)

# Separate annex / form numbering: 별지 제l호서식, 별표 I, 별표 lO
_ANNEX_TOKEN_RE = re.compile(
    r"^(?P<pre>[\[(「『]?)(?P<kind>별표|별지)\s*(?P<je>제\s*)?(?P<num>[0-9OolI|ㅣ]+)"
    r"(?:(?P<ui>의\s*)(?P<num2>[0-9OolI|ㅣ]+))?(?P<tail>.*)$"
)

# Standalone confusable index right after 별표 / 별지 on the same line (e.g. "별표" + "l")
_ANNEX_NUM_ONLY_RE = re.compile(r"^(?P<pre>제\s*)?(?P<num>[0-9OolI|ㅣ]+)(?P<tail>(?:의[0-9OolI|ㅣ]+)?호?(?:서식)?[\])」』.,]*)$")

# Dates: 2025.3.14. / 2O25.12.3l. / 2025-03-14 / 2025년3월14일 / 2025,3,14.
_DATE_FULL_RE = re.compile(
    r"^(?P<y>[0-9OolI|]{4})\s*(?P<s1>[.,/\-년])\s*(?P<m>[0-9OolI|]{1,2})\s*(?P<s2>[.,/\-월])\s*(?P<d>[0-9OolI|]{1,2})(?P<end>[.일]?)$"
)

# Amounts: 12,345,000원 / 12.345.000원 / 12,345.000원 / 12,34,000원
_AMOUNT_CAND_RE = re.compile(
    r"^(?P<pre>[₩\\금(]?)(?P<num>[0-9OolI|]+(?:[,.][0-9OolI|]+)+)(?P<suf>원정?|원\)|천원|만원|억원|\))?$"
)

# ID shapes: 주민/법인 (6-7), 사업자 (3-2-5)
_RRN_CRN_CAND_RE = re.compile(r"^(?P<a>[0-9OolI|]{5,7})-(?P<b>[0-9OolI|*×xX]{6,8})$")
_BRN_CAND_RE = re.compile(r"^(?P<a>[0-9OolI|]{3})-(?P<b>[0-9OolI|]{2})-(?P<c>[0-9OolI|]{4,6})$")

# Document number: 제2026-l234호, 제2O25-105호
_DOCNO_RE = re.compile(r"^(?P<pre>제)(?P<year>[0-9OolI|]{4})-(?P<seq>[0-9OolI|]+)(?P<suf>호.*)$")

# General numeric core with optional Korean prefix/suffix
_GEN_NUM_RE = re.compile(
    r"^(?P<pre>[\[(「『(₩\\금제+]?)"
    r"(?P<core>[0-9OolI|]+(?:[,.\-/:~][0-9OolI|]+)*)"
    r"(?P<suf>[)\]}」』.,~:%％가-힣㎡²]*)$"
)


def _fix_digits(s: str) -> str:
    return s.translate(_CONFUSABLE_TO_DIGIT)


def _has_confusable(s: str) -> bool:
    return any(ch in "OolI|ㅣㅇ" for ch in s)


def _valid_brn_checksum(digits10: str) -> bool:
    if len(digits10) != 10 or not digits10.isdigit():
        return False
    w = (1, 3, 7, 1, 3, 7, 1, 3, 5)
    d = [int(c) for c in digits10]
    total = sum(d[i] * w[i] for i in range(9)) + (d[8] * 5) // 10
    return (10 - (total % 10)) % 10 == d[9]


def _valid_crn_checksum(digits13: str) -> bool:
    if len(digits13) != 13 or not digits13.isdigit():
        return False
    w = (1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2)
    d = [int(c) for c in digits13]
    total = sum(d[i] * w[i] for i in range(12))
    rem = total % 10
    chk = 0 if rem == 0 else 10 - rem
    return chk == d[12]


def _valid_rrn_prefix(yymmdd: str, gender: str) -> bool:
    if len(yymmdd) != 6 or not yymmdd.isdigit():
        return False
    yy, mm, dd = int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:6])
    if gender.isdigit() and gender not in "12345678":
        return False
    try:
        # 2000 is a leap year, so all valid MM/DD (incl. Feb 29) pass.
        date(2000 + yy if yy < 100 else yy, mm, dd)
    except ValueError:
        return False
    return True


def check_korean_admin_pattern(
    token: str,
    *,
    prev_token: str = "",
    next_token: str = "",
    line_context: str = "",
) -> dict[str, Any] | None:
    """Check one token against Korean administrative document pattern rules.

    Returns `None` if clean, or a dict `{suggested, confidence, auto_acceptable, rule}`.
    """
    t = _norm_text(token)
    if not t:
        return None

    # 1. Legal article / paragraph / item numbering: 제l조 / 제I조 / 재1조 / 제3조의l
    m = _ARTICLE_RE.match(t)
    if m:
        if m.group("num") is not None:
            je = m.group("je")
            num, sub_num = m.group("num"), m.group("sub_num")
            fixed_num, fixed_sub = _fix_digits(num), _fix_digits(sub_num)
            fixed_je = "제"
            if fixed_num.lstrip("0") and fixed_sub.lstrip("0"):
                fixed = f"{m.group('pre')}{fixed_je}{fixed_num}{m.group('sub_pre')}{fixed_sub}{m.group('tail')}"
                if fixed != t:
                    return {"suggested": fixed, "confidence": 0.96, "auto_acceptable": True, "rule": "article_numbering"}
        else:
            je = m.group("je2")
            num, unit = m.group("num2"), m.group("unit")
            fixed_num = _fix_digits(num)
            # Only change 재 -> 제 for legal 조/항/호 when followed by digits (not "재1차").
            fixed_je = "제" if (je == "재" and unit in ("조", "항", "호")) else je
            if fixed_num == "0":
                return {"suggested": "", "confidence": 0.70, "auto_acceptable": False, "rule": "article_numbering"}
            fixed = f"{m.group('pre2')}{fixed_je}{fixed_num}{unit}{m.group('tail2')}"
            if fixed != t:
                return {"suggested": fixed, "confidence": 0.96, "auto_acceptable": True, "rule": "article_numbering"}

    # 2. 별표 / 별지 numbering (single token or token right after 별표/별지)
    m_ann = _ANNEX_TOKEN_RE.match(t)
    if m_ann:
        n1 = _fix_digits(m_ann.group("num"))
        n2 = _fix_digits(m_ann.group("num2")) if m_ann.group("num2") else ""
        if n1 == "0":
            return {"suggested": "", "confidence": 0.70, "auto_acceptable": False, "rule": "annex_numbering"}
        ui = m_ann.group("ui") or ""
        je = m_ann.group("je") or ""
        fixed = f"{m_ann.group('pre')}{m_ann.group('kind')}{je}{n1}{ui}{n2}{m_ann.group('tail')}"
        if fixed != t:
            return {"suggested": fixed, "confidence": 0.95, "auto_acceptable": True, "rule": "annex_numbering"}
    if re.search(r"(?:별표|별지)$", prev_token.strip("[(「『")):
        m_an2 = _ANNEX_NUM_ONLY_RE.match(t)
        if m_an2 and _has_confusable(m_an2.group("num")):
            n1 = _fix_digits(m_an2.group("num"))
            if n1 != "0":
                fixed = f"{m_an2.group('pre') or ''}{n1}{m_an2.group('tail')}"
                if fixed != t:
                    return {"suggested": fixed, "confidence": 0.94, "auto_acceptable": True, "rule": "annex_numbering"}

    # 3. Document numbers: 제2026-l234호
    m_doc = _DOCNO_RE.match(t)
    if m_doc and (_has_confusable(m_doc.group("year")) or _has_confusable(m_doc.group("seq"))):
        fy = _fix_digits(m_doc.group("year"))
        fs = _fix_digits(m_doc.group("seq"))
        fixed = f"{m_doc.group('pre')}{fy}-{fs}{m_doc.group('suf')}"
        if fixed != t:
            return {"suggested": fixed, "confidence": 0.96, "auto_acceptable": True, "rule": "doc_number"}

    # 4. Dates (single token: YYYY.M.D. / YYYY-MM-DD / YYYY년M월D일)
    m_dt = _DATE_FULL_RE.match(t)
    if m_dt:
        ys, ms, ds = _fix_digits(m_dt.group("y")), _fix_digits(m_dt.group("m")), _fix_digits(m_dt.group("d"))
        s1, s2, end = m_dt.group("s1"), m_dt.group("s2"), m_dt.group("end")
        # Normalize comma-as-dot OCR error inside dates: 2026,3,14. -> 2026.3.14.
        if "," in (s1, s2) and s1 in (".", ",") and s2 in (".", ","):
            s1 = s2 = "."
        y_i, m_i, d_i = int(ys), int(ms), int(ds)
        valid_cal = 1900 <= y_i <= 2100
        if valid_cal:
            try:
                date(y_i, m_i, d_i)
            except ValueError:
                valid_cal = False
        fixed = f"{ys}{s1}{ms}{s2}{ds}{end}"
        if not valid_cal:
            return {"suggested": "", "confidence": 0.75, "auto_acceptable": False, "rule": "date_invalid"}
        if fixed != t:
            return {"suggested": fixed, "confidence": 0.95, "auto_acceptable": True, "rule": "date_format"}

    # 5. 사업자등록번호 (3-2-5)
    m_brn = _BRN_CAND_RE.match(t)
    if m_brn:
        a, b, c = _fix_digits(m_brn.group("a")), _fix_digits(m_brn.group("b")), _fix_digits(m_brn.group("c"))
        fixed = f"{a}-{b}-{c}"
        is_brn_ctx = any(k in line_context for k in ("사업자", "등록번호", "고유번호"))
        if len(c) != 5:
            if is_brn_ctx:
                return {"suggested": "", "confidence": 0.72, "auto_acceptable": False, "rule": "business_number_shape"}
        else:
            if fixed != t:
                conf = 0.96 if _valid_brn_checksum(a + b + c) else 0.90
                return {"suggested": fixed, "confidence": conf, "auto_acceptable": True, "rule": "business_number"}
            if is_brn_ctx and not _valid_brn_checksum(a + b + c):
                return {"suggested": "", "confidence": 0.65, "auto_acceptable": False, "rule": "business_number_checksum"}

    # 6. 주민등록번호 / 법인등록번호 (6-7)
    m_rc = _RRN_CRN_CAND_RE.match(t)
    if m_rc:
        raw_a, raw_b = m_rc.group("a"), m_rc.group("b")
        # Masked RRN like 850312-1****** or 850312-*******
        masked = any(ch in "*×xX" for ch in raw_b)
        a = _fix_digits(raw_a)
        b = "".join(_fix_digits(ch) if ch not in "*×xX" else ch for ch in raw_b)
        fixed = f"{a}-{b}"
        is_rrn_ctx = any(k in line_context for k in ("주민", "생년월일"))
        is_crn_ctx = "법인" in line_context
        if len(a) != 6 or len(b) != 7:
            if is_rrn_ctx or is_crn_ctx:
                return {"suggested": "", "confidence": 0.72, "auto_acceptable": False, "rule": "id_number_shape"}
        else:
            if fixed != t:
                return {"suggested": fixed, "confidence": 0.95, "auto_acceptable": True,
                        "rule": "corporate_number" if is_crn_ctx else "resident_number"}
            if not masked:
                if is_crn_ctx and is_rrn_ctx:
                    if not (_valid_crn_checksum(a + b) or _valid_rrn_prefix(a, b[0])):
                        return {"suggested": "", "confidence": 0.68, "auto_acceptable": False, "rule": "id_number_invalid"}
                elif is_crn_ctx and not _valid_crn_checksum(a + b):
                    return {"suggested": "", "confidence": 0.65, "auto_acceptable": False, "rule": "corporate_number_checksum"}
                elif is_rrn_ctx and not _valid_rrn_prefix(a, b[0]):
                    return {"suggested": "", "confidence": 0.72, "auto_acceptable": False, "rule": "resident_number_invalid"}

    # 7. Amounts with commas / 원 (including dot-as-comma and bad comma grouping)
    m_amt = _AMOUNT_CAND_RE.match(t)
    if m_amt:
        pre, num_raw, suf = m_amt.group("pre"), m_amt.group("num"), m_amt.group("suf") or ""
        num_fixed = _fix_digits(num_raw)
        has_won_ctx = bool(suf) or pre == "금" or "원" in next_token or "금액" in line_context or "사업비" in line_context
        # Dot-instead-of-comma in thousands-grouped integers (e.g. 12.345.000원 or 12,345.000원)
        if "." in num_fixed and ("," in num_fixed or num_fixed.count(".") >= 2 or (has_won_ctx and re.fullmatch(r"\d{1,3}\.\d{3}", num_fixed))):
            parts = re.split(r"[,.]", num_fixed)
            if len(parts) >= 2 and all(len(p) == 3 for p in parts[1:]) and 1 <= len(parts[0]) <= 3:
                fixed = f"{pre}{','.join(parts)}{suf}"
                if fixed != t:
                    return {"suggested": fixed, "confidence": 0.94, "auto_acceptable": True, "rule": "amount_separator"}
        if "," in num_fixed:
            # Check comma grouping (allow optional decimal tail after last group, e.g. 45,678.9)
            int_part, dot_sep, dec_part = num_fixed.partition(".")
            groups = int_part.split(",")
            bad_group = (not (1 <= len(groups[0]) <= 3)) or any(len(g) != 3 for g in groups[1:])
            if bad_group:
                # Could be missing/extra digit or misplaced comma — flag for human review
                return {"suggested": "", "confidence": 0.75, "auto_acceptable": False, "rule": "amount_grouping"}
        fixed = f"{pre}{num_fixed}{suf}"
        if fixed != t:
            return {"suggested": fixed, "confidence": 0.95, "auto_acceptable": True, "rule": "amount_digits"}

    # 8. General O/0 and l/1/I inside numeric tokens (with strict non-English guard)
    m_num = _GEN_NUM_RE.match(t)
    if m_num:
        pre, core, suf = m_num.group("pre"), m_num.group("core"), m_num.group("suf")
        if _has_confusable(core) and _NUM_UNIT_RE.match(suf.strip(")]}」』.,~:")):
            # Require at least one actual digit OR unambiguous Korean numeric suffix/prefix
            has_digit = any(ch.isdigit() for ch in core)
            has_kr_num_frame = bool(pre == "제" or (suf and re.search(r"[원년월일시분초호조항건명개층%％㎡]", suf)))
            # Guard against standalone 'I' (Roman numeral) or 'O' (symbol) without numeric context
            if has_digit or (has_kr_num_frame and len(core) >= 1 and not (core in ("O", "o") and suf in ("원", "시"))):
                # Avoid converting trailing 'l' in things like "200l" unless separated by , or - or has Korean unit
                if not (core.endswith("l") and core[:-1].isdigit() and not suf and "," not in core and "-" not in core):
                    fixed_core = _fix_digits(core)
                    # Reject converting all-'O' placeholders ("O시", "OO시", "OO원") into zeros.
                    if fixed_core != core and not (set(core) <= {"O", "o"} and not has_digit):
                        fixed = f"{pre}{fixed_core}{suf}"
                        return {"suggested": fixed, "confidence": 0.93, "auto_acceptable": True, "rule": "number_ocr_confusion"}

    return None


def _check_multiline_date_tokens(words: list[WordBox], page: pymupdf.Page) -> dict[int, dict[str, Any]]:
    """Detect split date sequences (`2026.` `M.` `D.`) on the same displayed line."""
    rot = page.rotation_matrix
    disp = [pymupdf.Rect(w.bbox) * rot for w in words]
    line_groups = _group_word_indices_into_lines(disp)
    hits: dict[int, dict[str, Any]] = {}
    y_re = re.compile(r"^([0-9OolI|]{4})([.,])$")
    md_re = re.compile(r"^([0-9OolI|]{1,2})([.,])$")
    for line in line_groups:
        for pos in range(len(line) - 2):
            i0, i1, i2 = line[pos], line[pos + 1], line[pos + 2]
            my = y_re.match(words[i0].text)
            mm = md_re.match(words[i1].text)
            md = md_re.match(words[i2].text)
            if not (my and mm and md):
                continue
            # Require horizontal proximity (reasonable date spacing)
            h = max(disp[i0].height, 8.0)
            if disp[i1].x0 - disp[i0].x1 > 4.0 * h or disp[i2].x0 - disp[i1].x1 > 4.0 * h:
                continue
            ys, ms, ds = _fix_digits(my.group(1)), _fix_digits(mm.group(1)), _fix_digits(md.group(1))
            y_i, m_i, d_i = int(ys), int(ms), int(ds)
            valid = 1900 <= y_i <= 2100
            if valid:
                try:
                    date(y_i, m_i, d_i)
                except ValueError:
                    valid = False
            if not valid:
                # Flag the offending month or day token
                if not (1 <= m_i <= 12):
                    hits.setdefault(i1, {"suggested": "", "confidence": 0.75, "auto_acceptable": False, "rule": "date_invalid"})
                else:
                    hits.setdefault(i2, {"suggested": "", "confidence": 0.75, "auto_acceptable": False, "rule": "date_invalid"})
                continue
            for idx, orig, fixed_val, sep in ((i0, words[i0].text, ys, my.group(2)),
                                              (i1, words[i1].text, ms, mm.group(2)),
                                              (i2, words[i2].text, ds, md.group(2))):
                wanted = f"{fixed_val}."
                if wanted != orig:
                    hits.setdefault(idx, {"suggested": wanted, "confidence": 0.94, "auto_acceptable": True, "rule": "date_format"})
    return hits


# ------------------------------------------------------------------ ink & table analysis (reusing fields.py)
@dataclass
class PageAnalysis:
    gray: np.ndarray
    ink: np.ndarray
    text_ink: np.ndarray
    hmask: np.ndarray
    vmask: np.ndarray
    lines: np.ndarray
    deskew: pymupdf.Matrix
    to_analysis: pymupdf.Matrix
    to_page: pymupdf.Matrix
    scan_layout: bool
    ink_word_boxes: list[pymupdf.Rect]  # analysis space (points)
    tables: list[dict[str, Any]] = field(default_factory=list)  # analysis space + unrotated bbox


def _analyze_page_raster(page: pymupdf.Page, *, spans: list[inspector.Span] | None = None) -> PageAnalysis:
    """Run `fields.py`'s rule detector and ink extractor on `page`."""
    spans = inspector.text_spans(page) if spans is None else spans
    pr = page_box(page)
    images = page.get_image_info()
    image_rects = [pymupdf.Rect(i["bbox"]) for i in images]
    img_area = sum(abs(r & pr) for r in image_rects)
    scanned = img_area >= 0.85 * abs(pr)
    if scanned and len(images) > 1:
        scanned = inspector._coverage_union(image_rects, pr) >= 0.85
    scan_layout = scanned and not any(sp.visibility == "visible" and sp.text.strip() for sp in spans)
    bilevel = scan_layout and bool(images) and all(i.get("bpc") == 1 for i in images)

    gray = fields_mod.render_gray(page)
    deskew = pymupdf.Identity
    if scan_layout:
        angle = fields_mod._scan_angle(gray) if min(gray.shape) >= 4 else 0.0
        if angle:
            H, W = gray.shape
            affine = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1)
            gray = cv2.warpAffine(gray, affine, (W, H), borderMode=cv2.BORDER_REPLICATE)
            a, b, tx, c, d, ty = affine.ravel()
            deskew = pymupdf.Matrix(a, c, b, d, tx / fields_mod.S, ty / fields_mod.S)
        if bilevel:
            gray = fields_mod._despeckle_fax(gray)
        hmask, vmask = fields_mod._scan_rules(gray, bilevel)
    else:
        paper_level = float(np.median(gray))
        faint = (gray < paper_level - 25).astype(np.uint8)
        hmask, vmask = fields_mod.line_masks(faint)

    ink = fields_mod._ink(gray)
    if scan_layout:
        ink = ink | (gray < cv2.subtract(cv2.blur(gray, (25, 25)), 21)).astype(np.uint8)
    lines = cv2.dilate(hmask | vmask, np.ones((3, 3), np.uint8))
    text_ink = ink & (1 - lines)
    ink_boxes = [pymupdf.Rect(fields_mod._rect_pt(*box)) for box in fields_mod._ink_words(text_ink)]

    to_analysis = page.rotation_matrix * deskew
    to_page = ~to_analysis
    tables = _extract_table_grids(page, hmask, vmask, lines, to_page)
    return PageAnalysis(
        gray=gray, ink=ink, text_ink=text_ink, hmask=hmask, vmask=vmask, lines=lines,
        deskew=deskew, to_analysis=to_analysis, to_page=to_page, scan_layout=scan_layout,
        ink_word_boxes=ink_boxes, tables=tables,
    )


def _cluster_coords(vals: list[float], tol: float = 3.5) -> list[float]:
    if not vals:
        return []
    sv = sorted(vals)
    clusters: list[list[float]] = [[sv[0]]]
    for v in sv[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [float(np.median(c)) for c in clusters]


def _extract_table_grids(
    page: pymupdf.Page,
    hmask: np.ndarray,
    vmask: np.ndarray,
    lines: np.ndarray,
    to_page: pymupdf.Matrix,
) -> list[dict[str, Any]]:
    """Detect ruled table grids via `fields.py`'s rule masks and `close_table_sides`."""
    S = fields_mod.S
    closed = lines | fields_mod.close_table_sides(hmask, vmask)
    stats = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)[2]
    H, W = closed.shape
    raw_cells: list[pymupdf.Rect] = []
    for x, y, w, h, area in stats[1:]:
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1 or area < 0.85 * w * h:
            continue
        if w < 10 * S or h < 7 * S:
            continue
        raw_cells.append(pymupdf.Rect(fields_mod._rect_pt(x - 1, y - 1, w + 2, h + 2)))
    if len(raw_cells) < 2:
        return []

    # Group touching/adjacent cells into connected table components.
    n = len(raw_cells)
    adj: list[list[int]] = [[] for _ in range(n)]
    tol = 4.5
    for i in range(n):
        ri = raw_cells[i]
        for j in range(i + 1, n):
            rj = raw_cells[j]
            h_touch = abs(ri.x1 - rj.x0) <= tol or abs(rj.x1 - ri.x0) <= tol
            v_ov = min(ri.y1, rj.y1) - max(ri.y0, rj.y0) > 2.0
            v_touch = abs(ri.y1 - rj.y0) <= tol or abs(rj.y1 - ri.y0) <= tol
            h_ov = min(ri.x1, rj.x1) - max(ri.x0, rj.x0) > 2.0
            if (h_touch and v_ov) or (v_touch and h_ov):
                adj[i].append(j)
                adj[j].append(i)

    seen = [False] * n
    pbox = page_box(page)
    tables: list[dict[str, Any]] = []
    for i in range(n):
        if seen[i]:
            continue
        comp: list[pymupdf.Rect] = []
        stack = [i]
        seen[i] = True
        while stack:
            u = stack.pop()
            comp.append(raw_cells[u])
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        ys = _cluster_coords([v for r in comp for v in (r.y0, r.y1)], tol=3.5)
        xs = _cluster_coords([v for r in comp for v in (r.x0, r.x1)], tol=3.5)
        n_rows = max(0, len(ys) - 1)
        n_cols = max(0, len(xs) - 1)
        if n_rows < 2 or n_cols < 2 or len(comp) < 4:
            continue
        cells: list[dict[str, Any]] = []
        for r in comp:
            r0 = min(range(len(ys)), key=lambda k: abs(ys[k] - r.y0))
            r1 = min(range(len(ys)), key=lambda k: abs(ys[k] - r.y1))
            c0 = min(range(len(xs)), key=lambda k: abs(xs[k] - r.x0))
            c1 = min(range(len(xs)), key=lambda k: abs(xs[k] - r.x1))
            unrot = (r * to_page) & pbox
            cells.append({
                "row": r0,
                "col": c0,
                "rowspan": max(1, r1 - r0),
                "colspan": max(1, c1 - c0),
                "analysis_rect": r,
                "bbox": _rect_list(unrot),
                "text": "",
            })
        cells.sort(key=lambda c: (c["row"], c["col"]))
        t_an = pymupdf.Rect(min(r.x0 for r in comp), min(r.y0 for r in comp),
                            max(r.x1 for r in comp), max(r.y1 for r in comp))
        t_unrot = (t_an * to_page) & pbox
        tables.append({
            "analysis_rect": t_an,
            "bbox": _rect_list(t_unrot),
            "n_rows": n_rows,
            "n_cols": n_cols,
            "cells": cells,
        })

    tables.sort(key=lambda t: (t["analysis_rect"].y0, t["analysis_rect"].x0))
    for idx, t in enumerate(tables):
        t["table_index"] = idx
    return tables


def _fit_word_to_ink(
    word_rect_unrot: pymupdf.Rect,
    analysis: PageAnalysis,
    page: pymupdf.Page,
    *,
    neighbor_rects_an: list[pymupdf.Rect] | None = None,
) -> pymupdf.Rect | None:
    """Measure the tight printed-ink bounding box for a word, returned in unrotated page space."""
    S = fields_mod.S
    H, W = analysis.text_ink.shape
    w_an = word_rect_unrot * analysis.to_analysis
    if w_an.is_empty:
        return None
    pad_x = max(2.0, min(6.0, 0.30 * w_an.height))
    pad_y = max(2.0, min(5.0, 0.30 * w_an.height))
    sx0, sy0, sx1, sy1 = w_an.x0 - pad_x, w_an.y0 - pad_y, w_an.x1 + pad_x, w_an.y1 + pad_y

    # Clamp search window against immediate horizontal neighbors on the same line
    # (including when a bloated box spills across a neighbor's edge).
    if neighbor_rects_an:
        w_cx = (w_an.x0 + w_an.x1) / 2.0
        for nr in neighbor_rects_an:
            v_ov = min(w_an.y1, nr.y1) - max(w_an.y0, nr.y0)
            if v_ov < 0.3 * min(w_an.height, nr.height):
                continue
            n_cx = (nr.x0 + nr.x1) / 2.0
            if nr.x1 <= w_an.x0 + 1.5 and nr.x1 > sx0:
                sx0 = max(sx0, (nr.x1 + w_an.x0) / 2.0)
            elif n_cx < w_cx and nr.x1 < w_an.x1 - 2.0 and nr.x1 > sx0:
                sx0 = max(sx0, nr.x1 + 0.5)
            elif nr.x0 >= w_an.x1 - 1.5 and nr.x0 < sx1:
                sx1 = min(sx1, (w_an.x1 + nr.x0) / 2.0)
            elif n_cx > w_cx and nr.x0 > w_an.x0 + 2.0 and nr.x0 < sx1:
                sx1 = min(sx1, nr.x0 - 0.5)

    # First try measuring ink inside the word's own clamped window.
    ix0, iy0 = max(0, int(np.floor(sx0 * S))), max(0, int(np.floor(sy0 * S)))
    ix1, iy1 = min(W, int(np.ceil(sx1 * S))), min(H, int(np.ceil(sy1 * S)))
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    sub = analysis.text_ink[iy0:iy1, ix0:ix1]
    ys, xs = np.nonzero(sub)
    if xs.size < 6:
        # Box may be shifted completely off its ink: look for nearest ink-word blob within 1.2 * h.
        best_blob = None
        best_dist = max(12.0, 1.2 * w_an.height)
        wc = (w_an.tl + w_an.br) / 2.0
        for b in analysis.ink_word_boxes:
            if neighbor_rects_an and any(nr.contains((b.tl + b.br) / 2.0) for nr in neighbor_rects_an):
                continue
            bc = (b.tl + b.br) / 2.0
            d = float(np.hypot(wc.x - bc.x, (wc.y - bc.y) * 2.0))
            if d < best_dist:
                best_dist = d
                best_blob = b
        if best_blob is None:
            return None
        tight_an = best_blob
    else:
        # Remove isolated tiny noise pixels along the window perimeter via 1-px projection check.
        rx0 = (ix0 + int(xs.min())) / S
        ry0 = (iy0 + int(ys.min())) / S
        rx1 = (ix0 + int(xs.max()) + 1) / S
        ry1 = (iy0 + int(ys.max()) + 1) / S
        tight_an = pymupdf.Rect(rx0, ry0, rx1, ry1)
        # If tight ink touches an edge of w_an and is part of a single larger ink blob not claimed
        # by any neighbor, include the rest of that blob (clamped to neighbor midpoints).
        if (tight_an.width < 0.75 * w_an.width or tight_an.height < 0.75 * w_an.height):
            for b in analysis.ink_word_boxes:
                if _overlap_over_min(b, tight_an) >= 0.6:
                    if not neighbor_rects_an or not any(
                        _overlap_over_min(b, nr) >= 0.25 or nr.intersects(b) for nr in neighbor_rects_an
                    ):
                        if b.width <= max(w_an.width * 2.2, 80.0) and b.height <= max(w_an.height * 2.0, 28.0):
                            clipped_b = pymupdf.Rect(max(sx0, b.x0), b.y0, min(sx1, b.x1), b.y1)
                            if not clipped_b.is_empty:
                                tight_an = tight_an | clipped_b
                            break

    # Slight 0.4 pt breathing margin so glyph ascenders/edges are enclosed cleanly.
    tight_an = pymupdf.Rect(tight_an.x0 - 0.4, tight_an.y0 - 0.4, tight_an.x1 + 0.4, tight_an.y1 + 0.4)
    pbox = page_box(page)
    fitted = (tight_an * analysis.to_page) & pbox
    if fitted.is_empty or fitted.width < 1.0 or fitted.height < 1.0:
        return None
    return fitted


# ------------------------------------------------------------------ XY-cut reading order
def _group_word_indices_into_lines(rects: list[pymupdf.Rect]) -> list[list[int]]:
    """Group displayed rects into visual horizontal text lines, left-to-right."""
    if not rects:
        return []
    order = sorted(range(len(rects)), key=lambda i: ((rects[i].y0 + rects[i].y1) / 2.0, rects[i].x0))
    lines: list[tuple[float, float, list[int]]] = []
    for idx in order:
        r = rects[idx]
        best_k = -1
        best_ov = 0.0
        for k, (ly0, ly1, _) in enumerate(lines):
            ov = min(ly1, r.y1) - max(ly0, r.y0)
            min_h = max(1.0, min(ly1 - ly0, r.height))
            if ov >= 0.42 * min_h and ov > best_ov:
                best_ov = ov
                best_k = k
        if best_k >= 0:
            ly0, ly1, members = lines[best_k]
            members.append(idx)
            # Keep vertical span anchored to median bounds so a tall stray token doesn't merge rows.
            lines[best_k] = (min(ly0, r.y0), max(ly1, r.y1), members)
        else:
            lines.append((r.y0, r.y1, [idx]))
    lines.sort(key=lambda item: (item[0] + item[1]) / 2.0)
    return [sorted(members, key=lambda i: rects[i].x0) for _, _, members in lines]


def _find_vertical_column_cut(
    boxes: list[pymupdf.Rect],
    *,
    med_h: float,
    page_w: float,
) -> float | None:
    """Find a vertical gutter splitting multi-line columns, or None if single-column."""
    if len(boxes) < 4:
        return None
    rx0 = min(b.x0 for b in boxes)
    rx1 = max(b.x1 for b in boxes)
    rw = rx1 - rx0
    min_col_w = max(90.0, 0.20 * page_w)
    if rw < 2.0 * min_col_w + max(12.0, 1.2 * med_h):
        return None

    # Merge X intervals of all boxes to find zero-occupancy vertical gutters.
    intervals = sorted((b.x0, b.x1) for b in boxes)
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for a, b in intervals[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    min_gutter = max(12.0, 1.25 * med_h)
    best_cut = None
    best_score = -1.0
    for (_, end_l), (start_r, _) in zip(merged, merged[1:]):
        gap = start_r - end_l
        if gap < min_gutter:
            continue
        cut = (end_l + start_r) / 2.0
        left = [b for b in boxes if (b.x0 + b.x1) / 2.0 < cut]
        right = [b for b in boxes if (b.x0 + b.x1) / 2.0 >= cut]
        if len(left) < 2 or len(right) < 2:
            continue
        lw = max(b.x1 for b in left) - min(b.x0 for b in left)
        rw_side = max(b.x1 for b in right) - min(b.x0 for b in right)
        if lw < min_col_w or rw_side < min_col_w:
            continue
        l_lines = _group_word_indices_into_lines(left)
        r_lines = _group_word_indices_into_lines(right)
        if len(l_lines) < 2 or len(r_lines) < 2:
            continue
        # Require substantial vertical overlap between left and right columns.
        ly0, ly1 = min(b.y0 for b in left), max(b.y1 for b in left)
        ry0, ry1 = min(b.y0 for b in right), max(b.y1 for b in right)
        v_ov = min(ly1, ry1) - max(ly0, ry0)
        if v_ov < 1.5 * med_h:
            continue
        # Prefer wide, balanced gutters near the middle of the region.
        balance = min(lw, rw_side) / max(lw, rw_side, 1.0)
        score = gap * (0.5 + balance)
        if score > best_score:
            best_score = score
            best_cut = cut
    return best_cut


def _find_banner_horizontal_cuts(
    boxes: list[pymupdf.Rect],
    *,
    med_h: float,
    page_w: float,
) -> list[float]:
    """If bridging banners/footers hide an internal multi-column zone, return Y cuts separating them."""
    if len(boxes) < 6:
        return []
    # Find all clean horizontal valleys between rows of boxes.
    y_ints = sorted((b.y0, b.y1) for b in boxes)
    y_merged: list[list[float]] = [[y_ints[0][0], y_ints[0][1]]]
    for a, b in y_ints[1:]:
        if a <= y_merged[-1][1] + 0.5:
            y_merged[-1][1] = max(y_merged[-1][1], b)
        else:
            y_merged.append([a, b])
    if len(y_merged) < 3:
        return []

    # Group boxes into horizontal bands corresponding to y_merged.
    bands: list[list[pymupdf.Rect]] = [[] for _ in y_merged]
    for b in boxes:
        cy = (b.y0 + b.y1) / 2.0
        for k, (ya, yb) in enumerate(y_merged):
            if ya - 1.0 <= cy <= yb + 1.0:
                bands[k].append(b)
                break

    # Test whether removing leading/trailing bridging bands exposes a vertical column gutter.
    min_gutter = max(12.0, 1.25 * med_h)
    min_col_w = max(90.0, 0.20 * page_w)
    lo_x = min_col_w
    hi_x = page_w - min_col_w
    if hi_x <= lo_x:
        return []
    candidate_xs: list[float] = [lo_x + 6.0 * k for k in range(int((hi_x - lo_x) // 6.0) + 1)]
    for bnd in bands:
        if len(bnd) < 2:
            continue
        xs = sorted((r.x0, r.x1) for r in bnd)
        mx: list[list[float]] = [[xs[0][0], xs[0][1]]]
        for a, b in xs[1:]:
            if a <= mx[-1][1]:
                mx[-1][1] = max(mx[-1][1], b)
            else:
                mx.append([a, b])
        for (_, e), (s, _) in zip(mx, mx[1:]):
            if s - e >= min_gutter:
                mid = (e + s) / 2.0
                if lo_x <= mid <= hi_x:
                    candidate_xs.append(mid)

    best_cuts: list[float] = []
    best_count = 0
    for cx in candidate_xs:
        bridges = [any(r.x0 < cx < r.x1 for r in bnd) for bnd in bands]
        i = 0
        while i < len(bands):
            if bridges[i]:
                i += 1
                continue
            j = i
            while j < len(bands) and not bridges[j]:
                j += 1
            sub = [r for k in range(i, j) for r in bands[k]]
            if len(sub) > best_count and (i > 0 or j < len(bands)):
                if _find_vertical_column_cut(sub, med_h=med_h, page_w=page_w) is not None:
                    cuts = []
                    if i > 0:
                        cuts.append((y_merged[i - 1][1] + y_merged[i][0]) / 2.0)
                    if j < len(bands):
                        cuts.append((y_merged[j - 1][1] + y_merged[j][0]) / 2.0)
                    best_cuts = cuts
                    best_count = len(sub)
            i = j
    return best_cuts


def _xy_cut_items(
    items: list[tuple[pymupdf.Rect, Any]],
    *,
    med_h: float,
    page_w: float,
    depth: int = 0,
) -> list[Any]:
    """Recursively order `(displayed_rect, payload)` items via banner-aware XY-cut."""
    if len(items) <= 1:
        return [p for _, p in items]
    if depth >= 16:
        lines = _group_word_indices_into_lines([r for r, _ in items])
        return [items[i][1] for line in lines for i in line]

    boxes = [r for r, _ in items]

    # 1. Direct multi-line column cut (preferred over line-by-line Y cuts inside columns).
    v_cut = _find_vertical_column_cut(boxes, med_h=med_h, page_w=page_w)
    if v_cut is not None:
        left = [it for it in items if (it[0].x0 + it[0].x1) / 2.0 < v_cut]
        right = [it for it in items if (it[0].x0 + it[0].x1) / 2.0 >= v_cut]
        if left and right:
            return (_xy_cut_items(left, med_h=med_h, page_w=page_w, depth=depth + 1)
                    + _xy_cut_items(right, med_h=med_h, page_w=page_w, depth=depth + 1))

    # 2. Banner-aware horizontal cuts isolating full-width headers/footers from column zones.
    b_cuts = _find_banner_horizontal_cuts(boxes, med_h=med_h, page_w=page_w)
    if b_cuts:
        bounds = [-1e9, *sorted(b_cuts), 1e9]
        out: list[Any] = []
        for lo, hi in zip(bounds, bounds[1:]):
            part = [it for it in items if lo <= (it[0].y0 + it[0].y1) / 2.0 < hi]
            if part:
                out.extend(_xy_cut_items(part, med_h=med_h, page_w=page_w, depth=depth + 1))
        return out

    # 3. Large section horizontal cut (e.g. separating tables or paragraphs).
    y_ints = sorted((b.y0, b.y1) for b in boxes)
    y_merged: list[list[float]] = [[y_ints[0][0], y_ints[0][1]]]
    for a, b in y_ints[1:]:
        if a <= y_merged[-1][1]:
            y_merged[-1][1] = max(y_merged[-1][1], b)
        else:
            y_merged.append([a, b])
    if len(y_merged) >= 2:
        gaps = [(s - e, (e + s) / 2.0) for (_, e), (s, _) in zip(y_merged, y_merged[1:])]
        max_gap, y_cut = max(gaps, key=lambda g: g[0])
        if max_gap >= max(1.1 * med_h, 10.0):
            top = [it for it in items if (it[0].y0 + it[0].y1) / 2.0 < y_cut]
            bot = [it for it in items if (it[0].y0 + it[0].y1) / 2.0 >= y_cut]
            if top and bot:
                return (_xy_cut_items(top, med_h=med_h, page_w=page_w, depth=depth + 1)
                        + _xy_cut_items(bot, med_h=med_h, page_w=page_w, depth=depth + 1))

    # 4. Base case: single-column block -> group into lines top-to-bottom, left-to-right.
    lines = _group_word_indices_into_lines(boxes)
    return [items[i][1] for line in lines for i in line]


def order_words_xy(
    words: list[WordBox],
    page: pymupdf.Page,
    *,
    analysis: PageAnalysis | None = None,
) -> list[int]:
    """Compute XY-cut reading order (with column detection and row-major tables).

    Returns a permutation of `range(len(words))`.
    """
    if len(words) <= 1:
        return list(range(len(words)))
    rot = page.rotation_matrix
    disp = [pymupdf.Rect(w.bbox) * rot for w in words]
    med_h = float(np.median([max(4.0, r.height) for r in disp]))
    page_w = float(page.rect.width)

    # Keep table blocks atomic so XY-cut never splits a table column-by-column.
    tables = analysis.tables if analysis is not None else []
    table_members: dict[int, list[int]] = {t["table_index"]: [] for t in tables}
    free_items: list[tuple[pymupdf.Rect, tuple[str, int]]] = []
    if tables and analysis is not None:
        for idx, w in enumerate(words):
            w_an = pymupdf.Rect(w.bbox) * analysis.to_analysis
            center = (w_an.tl + w_an.br) / 2.0
            hit_tid = None
            for t in tables:
                if (t["analysis_rect"] + (-2.0, -2.0, 2.0, 2.0)).contains(center):
                    hit_tid = t["table_index"]
                    break
            if hit_tid is not None:
                table_members[hit_tid].append(idx)
            else:
                free_items.append((disp[idx], ("word", idx)))
        for t in tables:
            tid = t["table_index"]
            if table_members[tid]:
                t_disp = pymupdf.Rect(t["bbox"]) * rot
                free_items.append((t_disp, ("table", tid)))
    else:
        free_items = [(disp[idx], ("word", idx)) for idx in range(len(words))]

    ordered_payloads = _xy_cut_items(free_items, med_h=med_h, page_w=page_w)
    result: list[int] = []
    for kind, idx in ordered_payloads:
        if kind == "word":
            result.append(idx)
        else:
            # Order table words cell-by-cell (row major, col left-to-right), then line order inside each cell.
            t = next(tb for tb in tables if tb["table_index"] == idx)
            mems = table_members[idx]
            assigned: dict[int, list[int]] = {ci: [] for ci in range(len(t["cells"]))}
            unassigned: list[int] = []
            for wi in mems:
                w_an = pymupdf.Rect(words[wi].bbox) * analysis.to_analysis
                center = (w_an.tl + w_an.br) / 2.0
                best_ci = None
                for ci, cell in enumerate(t["cells"]):
                    if (cell["analysis_rect"] + (-1.5, -1.5, 1.5, 1.5)).contains(center):
                        best_ci = ci
                        break
                if best_ci is None:
                    # Nearest cell by overlap
                    best_ov, best_ci = 0.0, None
                    for ci, cell in enumerate(t["cells"]):
                        ov = _overlap_frac(w_an, cell["analysis_rect"])
                        if ov > best_ov:
                            best_ov, best_ci = ov, ci
                if best_ci is not None:
                    assigned[best_ci].append(wi)
                else:
                    unassigned.append(wi)
            for ci, cell in enumerate(t["cells"]):
                c_words = assigned[ci]
                if not c_words:
                    continue
                c_lines = _group_word_indices_into_lines([disp[wi] for wi in c_words])
                for ln in c_lines:
                    result.extend(c_words[k] for k in ln)
            if unassigned:
                u_lines = _group_word_indices_into_lines([disp[wi] for wi in unassigned])
                for ln in u_lines:
                    result.extend(unassigned[k] for k in ln)
    return result


def _populate_tables(words: list[WordBox], page: pymupdf.Page, analysis: PageAnalysis) -> list[dict[str, Any]]:
    """Fill detected table cells with text from `words` in reading order."""
    rot = page.rotation_matrix
    out_tables: list[dict[str, Any]] = []
    for t in analysis.tables:
        cell_words: list[list[int]] = [[] for _ in t["cells"]]
        for wi, w in enumerate(words):
            w_an = pymupdf.Rect(w.bbox) * analysis.to_analysis
            center = (w_an.tl + w_an.br) / 2.0
            hit = None
            for ci, c in enumerate(t["cells"]):
                if (c["analysis_rect"] + (-1.5, -1.5, 1.5, 1.5)).contains(center):
                    hit = ci
                    break
            if hit is None:
                best_ov = 0.25
                for ci, c in enumerate(t["cells"]):
                    ov = _overlap_frac(w_an, c["analysis_rect"])
                    if ov > best_ov:
                        best_ov, hit = ov, ci
            if hit is not None:
                cell_words[hit].append(wi)

        export_cells: list[dict[str, Any]] = []
        for ci, c in enumerate(t["cells"]):
            wis = cell_words[ci]
            if wis:
                disp = [pymupdf.Rect(words[i].bbox) * rot for i in wis]
                lines = _group_word_indices_into_lines(disp)
                txt = " ".join(words[wis[k]].text for ln in lines for k in ln)
            else:
                txt = ""
            export_cells.append({
                "row": c["row"],
                "col": c["col"],
                "rowspan": c["rowspan"],
                "colspan": c["colspan"],
                "bbox": list(c["bbox"]),
                "text": txt,
            })
        out_tables.append({
            "table_index": t["table_index"],
            "bbox": list(t["bbox"]),
            "n_rows": t["n_rows"],
            "n_cols": t["n_cols"],
            "cells": export_cells,
        })
    return out_tables


def _render_plain_text(words: list[WordBox], page: pymupdf.Page) -> str:
    """Format ordered words as readable plain text with line breaks."""
    if not words:
        return ""
    rot = page.rotation_matrix
    disp = [pymupdf.Rect(w.bbox) * rot for w in words]
    lines: list[list[str]] = [[words[0].text]]
    prev = disp[0]
    for w, r in zip(words[1:], disp[1:]):
        v_ov = min(prev.y1, r.y1) - max(prev.y0, r.y0)
        min_h = max(1.0, min(prev.height, r.height))
        same_line = v_ov >= 0.35 * min_h and r.x0 >= prev.x0 - 0.3 * min_h
        if same_line:
            lines[-1].append(w.text)
        else:
            lines.append([w.text])
        prev = r
    return "\n".join(" ".join(ln) for ln in lines)


# ------------------------------------------------------------------ word alignment & scan()
def _align_words(
    layer: list[WordBox],
    reocr: list[WordBox],
    page: pymupdf.Page,
) -> tuple[dict[int, list[int]], set[int], set[int]]:
    """Align existing layer words with re-OCR words using same-line connected components.

    Returns `(layer_to_reocr, matched_reocr, split_agreed_layer)` where
    `split_agreed_layer` contains layer indices whose characters agree with
    re-OCR once tokenization splits/merges along the same line are reconciled.
    """
    rot = page.rotation_matrix
    ldisp = [pymupdf.Rect(w.bbox) * rot for w in layer]
    rdisp = [pymupdf.Rect(w.bbox) * rot for w in reocr]

    l_adj: dict[int, list[int]] = {li: [] for li in range(len(layer))}
    r_adj: dict[int, list[int]] = {ri: [] for ri in range(len(reocr))}
    for li, lr in enumerate(ldisp):
        for ri, rr in enumerate(rdisp):
            v_ov = min(lr.y1, rr.y1) - max(lr.y0, rr.y0)
            min_h = max(1.0, min(lr.height, rr.height))
            if v_ov < 0.30 * min_h:
                continue
            h_ov = min(lr.x1, rr.x1) - max(lr.x0, rr.x0)
            iou = rect_iou(lr, rr)
            ovm = _overlap_over_min(lr, rr)
            # Link tokens sharing even a single-character boundary (~2 pt) on the same line
            # so word-split shifts between layer and re-OCR merge into one component.
            if h_ov >= min(2.0, 0.25 * min(lr.width, rr.width)) or iou >= 0.20 or ovm >= 0.45:
                l_adj[li].append(ri)
                r_adj[ri].append(li)

    l2r: dict[int, list[int]] = {}
    matched_r: set[int] = set()
    split_agreed: set[int] = set()
    seen_l: set[int] = set()
    seen_r: set[int] = set()

    for start_l in range(len(layer)):
        if start_l in seen_l or not l_adj[start_l]:
            continue
        comp_l: list[int] = []
        comp_r: list[int] = []
        stack: list[tuple[str, int]] = [("l", start_l)]
        seen_l.add(start_l)
        while stack:
            kind, idx = stack.pop()
            if kind == "l":
                comp_l.append(idx)
                for ri in l_adj[idx]:
                    if ri not in seen_r:
                        seen_r.add(ri)
                        stack.append(("r", ri))
            else:
                comp_r.append(idx)
                for li in r_adj[idx]:
                    if li not in seen_l:
                        seen_l.add(li)
                        stack.append(("l", li))

        comp_l.sort(key=lambda li: ldisp[li].x0)
        comp_r.sort(key=lambda ri: rdisp[ri].x0)
        matched_r.update(comp_r)

        l_joined = _norm_text("".join(layer[li].text for li in comp_l)).replace(" ", "")
        r_joined = _norm_text("".join(reocr[ri].text for ri in comp_r)).replace(" ", "")

        if len(comp_l) == 1:
            li = comp_l[0]
            l2r[li] = comp_r
            if l_joined == r_joined:
                split_agreed.add(li)
            continue

        if l_joined == r_joined:
            for li in comp_l:
                l2r[li] = sorted(l_adj[li], key=lambda ri: rdisp[ri].x0)
                split_agreed.add(li)
            continue

        # Multi-word component with a real textual difference: match clean 1-to-1 spans
        # where geometry aligns, and avoid flagging tokens that are intact substrings.
        for li in comp_l:
            cand = sorted(l_adj[li], key=lambda ri: rdisp[ri].x0)
            l2r[li] = cand
            lr = ldisp[li]
            lt = _norm_text(layer[li].text).replace(" ", "")
            # Check for a clean 1-to-1 geometric match first.
            best_ri = max(cand, key=lambda ri: rect_iou(lr, rdisp[ri]))
            rr = rdisp[best_ri]
            w_ratio = rr.width / max(1.0, lr.width)
            if rect_iou(lr, rr) >= 0.45 and 0.70 <= w_ratio <= 1.45:
                l2r[li] = [best_ri]
                if lt == _norm_text(reocr[best_ri].text).replace(" ", ""):
                    split_agreed.add(li)
            elif lt and lt in r_joined:
                # Token itself is intact inside the re-OCR component (boundary shift only).
                split_agreed.add(li)
            else:
                # Check if all overlapping re-OCR tokens covering this word have the exact same text.
                sub_r = _norm_text("".join(reocr[ri].text for ri in cand)).replace(" ", "")
                if sub_r == lt or (lt and lt in sub_r):
                    split_agreed.add(li)

    return l2r, matched_r, split_agreed


def _pattern_normalized(text: str, *, prev_token: str = "", next_token: str = "", line_context: str = "") -> str:
    hit = check_korean_admin_pattern(text, prev_token=prev_token, next_token=next_token, line_context=line_context)
    if hit and hit["auto_acceptable"] and hit["suggested"]:
        return hit["suggested"]
    return _norm_text(text)


def scan(
    pdf: str | Path,
    pages: str | list[int] | tuple[int, ...] | set[int] | None = None,
    *,
    include_text: bool = False,
    dpi: int = 200,
    conf_threshold: float = 0.72,
    min_char_conf_threshold: float = 0.44,
    box_iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Scan a PDF's OCR text layer for errors, box mismatches, missing text, and pattern issues.

    Never includes the document's full text in the returned report unless `include_text=True`.
    """
    pdf_path = str(pdf)
    ocr_ready = (ocr.page_words is not _ORIG_PAGE_WORDS) or ocr.available()

    with pymupdf.open(pdf_path) as doc:
        pnos = parse_pages(pages, doc.page_count)
        page_reports: list[dict[str, Any]] = []
        all_items: list[dict[str, Any]] = []

        for pno in pnos:
            page = doc[pno]
            pbox = page_box(page)
            bboxlog = page.get_bboxlog()
            spans = inspector.text_spans(page, bboxlog)
            plc = placements(page)
            info = inspector.classify_region(doc, page, pbox, spans=spans, plc=plc, bboxlog=bboxlog)
            route = info.route

            if route == inspector.SCAN_IMAGE_ONLY:
                reocr = _ocr_words(page, dpi=dpi) if ocr_ready else []
                p_entry: dict[str, Any] = {
                    "page": pno + 1,
                    "route": route,
                    "layer_word_count": 0,
                    "ocr_word_count": len(reocr),
                    "needs_ocr_layer": True,
                    "offer_full_ocr": True,
                    "item_count": 0,
                    "auto_acceptable_count": 0,
                    "items": [],
                }
                if include_text:
                    analysis = _analyze_page_raster(page, spans=spans)
                    perm = order_words_xy(reocr, page, analysis=analysis)
                    ordered = [reocr[i] for i in perm]
                    p_entry["text"] = _render_plain_text(ordered, page)
                    p_entry["ocr_words"] = [
                        {"text": w.text, "bbox": w.bbox, "conf": w.conf, "order": idx}
                        for idx, w in enumerate(ordered)
                    ]
                page_reports.append(p_entry)
                continue

            if route != inspector.SCAN_WITH_TEXT_LAYER:
                vis_words = extract_layer_words(page, visibility="visible", spans=spans)
                p_entry = {
                    "page": pno + 1,
                    "route": route,
                    "layer_word_count": len(vis_words),
                    "ocr_word_count": 0,
                    "needs_ocr_layer": False,
                    "offer_full_ocr": False,
                    "item_count": 0,
                    "auto_acceptable_count": 0,
                    "items": [],
                }
                if include_text:
                    p_entry["text"] = _render_plain_text(vis_words, page)
                page_reports.append(p_entry)
                continue

            # SCAN_WITH_TEXT_LAYER: full review pipeline
            layer_words = extract_layer_words(page, visibility="hidden", spans=spans)
            analysis = _analyze_page_raster(page, spans=spans)
            reocr_words = _ocr_words(page, dpi=dpi) if ocr_ready else []
            l2r, matched_r, split_agreed = _align_words(layer_words, reocr_words, page)

            rot = page.rotation_matrix
            ldisp = [pymupdf.Rect(w.bbox) * rot for w in layer_words]
            lan = [pymupdf.Rect(w.bbox) * analysis.to_analysis for w in layer_words]
            lines = _group_word_indices_into_lines(ldisp)

            # Build line-level context (prev, next, full line string) for Korean admin pattern rules.
            ctx_by_idx: dict[int, tuple[str, str, str]] = {}
            for ln in lines:
                line_str = " ".join(layer_words[i].text for i in ln)
                for pos, wi in enumerate(ln):
                    prev_t = layer_words[ln[pos - 1]].text if pos > 0 else ""
                    next_t = layer_words[ln[pos + 1]].text if pos + 1 < len(ln) else ""
                    ctx_by_idx[wi] = (prev_t, next_t, line_str)

            split_date_hits = _check_multiline_date_tokens(layer_words, page)

            page_items: list[dict[str, Any]] = []
            for li, lw in enumerate(layer_words):
                prev_t, next_t, line_str = ctx_by_idx.get(li, ("", "", ""))
                ris = l2r.get(li, [])
                matched_ocr = [reocr_words[ri] for ri in ris]
                ocr_text = "".join(w.text for w in matched_ocr) if matched_ocr else ""
                ocr_conf = (min(w.conf for w in matched_ocr if w.conf is not None)
                            if matched_ocr and any(w.conf is not None for w in matched_ocr) else None)
                ocr_min_char = (min(w.min_char_conf for w in matched_ocr if w.min_char_conf is not None)
                                if matched_ocr and any(w.min_char_conf is not None for w in matched_ocr) else ocr_conf)

                # Measure ink bbox (preferring re-OCR position only for a true 1-to-1 match when
                # the layer box was shifted off its ink; never expand onto a merged multi-word re-OCR token).
                neighbors = [lan[j] for j in range(len(lan)) if j != li]
                ink_box = _fit_word_to_ink(pymupdf.Rect(lw.bbox), analysis, page, neighbor_rects_an=neighbors)
                if matched_ocr and len(matched_ocr) == 1 and li not in split_agreed:
                    r_rect_u = pymupdf.Rect(matched_ocr[0].bbox)
                    r_an_w = (r_rect_u * analysis.to_analysis).width
                    l_an_w = max(1.0, lan[li].width)
                    if 0.50 <= r_an_w / l_an_w <= 2.0:
                        r_ink = _fit_word_to_ink(r_rect_u, analysis, page, neighbor_rects_an=neighbors)
                        if r_ink is not None and not any(_overlap_over_min(r_ink * analysis.to_analysis, nr) >= 0.30 for nr in neighbors):
                            if ink_box is None or rect_iou(lw.bbox, ink_box) < rect_iou(matched_ocr[0].bbox, r_ink) - 0.15:
                                if rect_iou(lw.bbox, r_ink) < box_iou_threshold:
                                    ink_box = r_ink
                box_iou = rect_iou(lw.bbox, ink_box) if ink_box is not None else 1.0

                # Evaluate reasons on this word.
                pat = check_korean_admin_pattern(lw.text, prev_token=prev_t, next_token=next_t, line_context=line_str)
                if pat is None and li in split_date_hits:
                    pat = split_date_hits[li]

                disagree = False
                disagree_suggested = ""
                if matched_ocr and li not in split_agreed:
                    r_norm = _pattern_normalized(ocr_text, prev_token=prev_t, next_token=next_t, line_context=line_str)
                    l_norm = _norm_text(lw.text)
                    if r_norm and r_norm != l_norm:
                        disagree = True
                        disagree_suggested = r_norm

                low_conf = False
                if ocr_conf is not None and not _is_punct_only(lw.text):
                    if ocr_conf < conf_threshold or (ocr_min_char is not None and ocr_min_char < min_char_conf_threshold):
                        low_conf = True

                box_bad = (
                    ink_box is not None
                    and not _is_punct_only(lw.text)
                    and box_iou < box_iou_threshold
                )

                reasons: list[str] = []
                if pat is not None:
                    reasons.append(REASON_PATTERN)
                if disagree:
                    reasons.append(REASON_DISAGREE)
                if low_conf:
                    reasons.append(REASON_LOW_CONFIDENCE)
                if box_bad:
                    reasons.append(REASON_BOX_MISMATCH)

                if not reasons:
                    continue

                primary = reasons[0]
                suggested = ""
                conf = float(ocr_conf) if ocr_conf is not None else 0.85
                auto_ok = False
                rule_name = None

                if primary == REASON_PATTERN and pat is not None:
                    suggested = pat["suggested"]
                    conf = pat["confidence"]
                    auto_ok = bool(pat["auto_acceptable"])
                    rule_name = pat["rule"]
                    # If pattern rule had no deterministic suggestion, fall back to high-conf re-OCR disagreement.
                    if not suggested and disagree and disagree_suggested and (ocr_conf is None or ocr_conf >= 0.88):
                        suggested = disagree_suggested
                        conf = float(ocr_conf) if ocr_conf is not None else 0.90
                        auto_ok = True
                elif primary == REASON_DISAGREE:
                    suggested = disagree_suggested
                    conf = float(ocr_conf) if ocr_conf is not None else 0.85
                    # Auto-accept disagreement only when re-OCR is high-confidence and
                    # span lengths are comparable (guards against partial-box truncation).
                    len_cur = max(1, len(lw.text))
                    len_sug = len(suggested)
                    len_ok = 0.65 * len_cur <= len_sug <= 1.65 * len_cur or abs(len_sug - len_cur) <= 2
                    auto_ok = bool(
                        suggested
                        and len_ok
                        and conf >= 0.88
                        and (ocr_min_char is None or ocr_min_char >= 0.65)
                    )
                elif primary == REASON_LOW_CONFIDENCE:
                    suggested = disagree_suggested if disagree else lw.text
                    conf = float(min(ocr_conf, ocr_min_char)) if (ocr_conf is not None and ocr_min_char is not None) else float(ocr_conf or 0.5)
                    auto_ok = False
                elif primary == REASON_BOX_MISMATCH:
                    suggested = lw.text
                    conf = round(max(0.5, 1.0 - box_iou), 4)
                    # Safe to refit box automatically when ink bbox is clearly measured.
                    auto_ok = ink_box is not None and abs(ink_box.width * ink_box.height) >= 12.0

                item: dict[str, Any] = {
                    "page": pno + 1,
                    "bbox": list(lw.bbox),
                    "current": lw.text,
                    "suggested": suggested,
                    "confidence": round(float(conf), 4),
                    "reason": primary,
                    "auto_acceptable": auto_ok,
                }
                if len(reasons) > 1:
                    item["reasons"] = reasons
                if ink_box is not None:
                    item["ink_bbox"] = _rect_list(ink_box)
                    item["box_iou"] = round(box_iou, 4)
                if rule_name:
                    item["rule"] = rule_name
                page_items.append(item)

            # Detect missing_text: (a) unmatched re-OCR words over real ink, (b) uncovered ink blobs.
            med_h = float(np.median([max(6.0, r.height) for r in lan])) if lan else 10.5
            vis_an = [pymupdf.Rect(s.bbox) * analysis.to_analysis for s in spans if s.visibility == "visible" and s.text.strip()]
            covered_an = lan + vis_an
            added_missing_an: list[pymupdf.Rect] = []

            for ri, rw in enumerate(reocr_words):
                if ri in matched_r:
                    continue
                r_an = pymupdf.Rect(rw.bbox) * analysis.to_analysis
                rc = (r_an.tl + r_an.br) / 2.0
                if any(_overlap_frac(r_an, c) >= 0.25 or (c + (-1.5, -1.5, 1.5, 1.5)).contains(rc) for c in covered_an):
                    continue
                if _is_punct_only(rw.text):
                    continue
                r_ink = _fit_word_to_ink(pymupdf.Rect(rw.bbox), analysis, page)
                sug = _pattern_normalized(rw.text)
                rconf = float(rw.conf) if rw.conf is not None else 0.85
                bbox_out = _rect_list(r_ink) if r_ink is not None else list(rw.bbox)
                page_items.append({
                    "page": pno + 1,
                    "bbox": bbox_out,
                    "current": "",
                    "suggested": sug,
                    "confidence": round(rconf, 4),
                    "reason": REASON_MISSING_TEXT,
                    "auto_acceptable": bool(sug and rconf >= 0.85),
                    "ink_bbox": bbox_out,
                })
                added_missing_an.append(pymupdf.Rect(bbox_out) * analysis.to_analysis)

            # Uncovered printed ink blobs not even picked up by re-OCR (strict text-like filter).
            all_covered_an = covered_an + added_missing_an
            S = fields_mod.S
            for blob in analysis.ink_word_boxes:
                if not (max(5.5, 0.58 * med_h) <= blob.height <= max(24.0, 1.9 * med_h)):
                    continue
                if blob.width < max(7.0, 0.75 * med_h) or blob.width > 260.0:
                    continue
                bc = (blob.tl + blob.br) / 2.0
                if any(_overlap_frac(blob, c) >= 0.20 or _overlap_frac(c, blob) >= 0.35
                       or (c + (-2.0, -2.0, 2.0, 2.0)).contains(bc) for c in all_covered_an):
                    continue
                x0i, y0i = max(0, int(blob.x0 * S)), max(0, int(blob.y0 * S))
                x1i, y1i = min(analysis.text_ink.shape[1], int(np.ceil(blob.x1 * S))), min(analysis.text_ink.shape[0], int(np.ceil(blob.y1 * S)))
                sub = analysis.text_ink[y0i:y1i, x0i:x1i]
                if not sub.size:
                    continue
                density = float(sub.mean())
                if not (0.10 <= density <= 0.65):
                    continue
                # Skip fragments sitting directly on a ruled border.
                if analysis.lines[y0i:y1i, x0i:x1i].mean() > 0.12:
                    continue
                unrot = (blob * analysis.to_page) & pbox
                if unrot.is_empty:
                    continue
                blist = _rect_list(unrot)
                page_items.append({
                    "page": pno + 1,
                    "bbox": blist,
                    "current": "",
                    "suggested": "",
                    "confidence": 0.60,
                    "reason": REASON_MISSING_TEXT,
                    "auto_acceptable": False,
                    "ink_bbox": blist,
                })
                all_covered_an.append(blob)

            # Sort items in reading order (top-to-bottom, left-to-right in displayed coords).
            page_items.sort(key=lambda it: (round((pymupdf.Rect(it["bbox"]) * rot).y0 / 6.0),
                                            (pymupdf.Rect(it["bbox"]) * rot).x0))
            auto_n = sum(1 for it in page_items if it["auto_acceptable"])
            p_entry = {
                "page": pno + 1,
                "route": route,
                "layer_word_count": len(layer_words),
                "ocr_word_count": len(reocr_words),
                "needs_ocr_layer": False,
                "offer_full_ocr": False,
                "item_count": len(page_items),
                "auto_acceptable_count": auto_n,
                "items": page_items,
            }
            if include_text:
                perm = order_words_xy(layer_words, page, analysis=analysis)
                ordered = [layer_words[i] for i in perm]
                p_entry["text"] = _render_plain_text(ordered, page)
            page_reports.append(p_entry)
            all_items.extend(page_items)

        by_reason: dict[str, int] = {}
        for it in all_items:
            by_reason[it["reason"]] = by_reason.get(it["reason"], 0) + 1

        return {
            "file": pdf_path,
            "ocr_available": ocr_ready,
            "include_text": include_text,
            "pages_scanned": len(pnos),
            "item_count": len(all_items),
            "auto_acceptable_count": sum(1 for it in all_items if it["auto_acceptable"]),
            "by_reason": by_reason,
            "pages": page_reports,
            "items": all_items,
        }


# ------------------------------------------------------------------ apply()
def _write_review_xmp_log(doc: pymupdf.Document, page_entries: list[dict[str, Any]]) -> None:
    """Append `pdfpatch:Log` entries with mode `ocr-review` and counts only (never text)."""
    if not page_entries:
        return
    xmp = doc.get_xml_metadata() or ""
    for pe in page_entries:
        entry = provenance.log_entry(page=pe["page"], rect=pe["rect"], mode=REVIEW_MODE)
        merged = provenance.merged_xmp(xmp, [entry])
        ident = "review-" + uuid.uuid4().hex
        pos = merged.rindex('<rdf:li rdf:parseType="Resource">')
        merged = merged[:pos] + merged[pos:].replace("<rdf:li ", f'<rdf:li rdf:ID="{ident}" ', 1)
        pos = merged.rindex("</rdf:RDF>")
        counts_json = json.dumps(pe["counts"], separators=(",", ":"), allow_nan=False)
        qualifier = (
            f'<rdf:Description rdf:about="#{ident}" xmlns:pdfpatch="{provenance.NS}">'
            f"<pdfpatch:reviewCounts>{counts_json}</pdfpatch:reviewCounts>"
            "</rdf:Description>"
        )
        xmp = merged[:pos] + qualifier + merged[pos:]
    doc.set_xml_metadata(xmp)


def _insert_word_sequence(page: pymupdf.Page, words: list[WordBox]) -> None:
    """Write `words` into the page's invisible text layer in exact sequence order.

    Uses a single shared subset CJK font per page (plus Helvetica for ASCII) and
    appends a width-compensated space between same-line words so standard PDF
    text extractors (`get_text("text")`, `get_text("words")`) keep word breaks
    and accurate word boxes without touching visual pixels.
    """
    if not words:
        return
    non_ascii = "".join(w.text for w in words if not w.text.isascii())
    cjk_font = fonts.subset_font("korea", non_ascii + " ") if non_ascii else None
    helv_font = pymupdf.Font("helv")
    rot = page.rotation_matrix
    pbox = page_box(page)
    disp = [pymupdf.Rect(w.bbox) * rot for w in words]

    for i, w in enumerate(words):
        r_disp = disp[i]
        if r_disp.is_empty or not w.text:
            continue
        font = helv_font if w.text.isascii() else cjk_font
        # Compensate `overlay.insert_hidden_text`'s `fs = r.height * 0.85` factor so the
        # emitted hidden text span preserves `r_disp` 1:1 instead of shrinking vertically by 15%.
        y0_comp = max(0.0, r_disp.y1 - r_disp.height / 0.85)
        box_disp = pymupdf.Rect(r_disp.x0, y0_comp, r_disp.x1, r_disp.y1)

        # Add a space after non-final words on the same displayed line so PDF readers preserve spaces.
        add_space = False
        next_x0 = r_disp.x1
        if i + 1 < len(words):
            nr = disp[i + 1]
            v_ov = min(r_disp.y1, nr.y1) - max(r_disp.y0, nr.y0)
            min_h = max(1.0, min(r_disp.height, nr.height))
            if v_ov >= 0.30 * min_h and nr.x0 > r_disp.x0:
                add_space = True
                next_x0 = nr.x0

        if add_space and font is not None:
            fs = max(box_disp.height * 0.85, 1.0)
            nw = font.text_length(w.text, fontsize=fs) or 1.0
            ns = font.text_length(w.text + " ", fontsize=fs) or nw
            desired_x1 = box_disp.x0 + box_disp.width * (ns / nw)
            # Keep the space inside the gap to the next word without overlapping its glyphs.
            cap_x1 = max(box_disp.x1, next_x0 - 0.1) if next_x0 > box_disp.x1 else box_disp.x1
            adj_disp = pymupdf.Rect(box_disp.x0, box_disp.y0, min(desired_x1, cap_x1), box_disp.y1)
            target = rect_from_displayed(page, adj_disp) & pbox
            if not target.is_empty:
                overlay.insert_hidden_text(page, target, w.text + " ", font=font)
                continue
        target = rect_from_displayed(page, box_disp) & pbox
        if not target.is_empty:
            overlay.insert_hidden_text(page, target, w.text, font=font)


def _normalize_corrections_input(
    src: str | Path,
    corrections: list[dict[str, Any]] | dict[str, Any] | str | Path | None,
    *,
    accept: str,
    pages: str | list[int] | tuple[int, ...] | set[int] | None,
    dpi: int,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Resolve corrections input and set of 1-based pages slated for full OCR layer creation."""
    if accept not in ("none", "high"):
        raise ValueError(f"invalid accept mode: {accept!r} (expected 'none' or 'high')")

    raw = corrections
    if isinstance(raw, (str, Path)):
        with open(raw, encoding="utf-8-sig") as fh:
            raw = json.load(fh)

    if raw is None:
        if accept == "high":
            raw = scan(src, pages=pages, dpi=dpi)
        else:
            return [], set()

    create_layer_pages: set[int] = set()
    items: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        # Scan report dict or {"items": [...]} / {"corrections": [...]}
        raw_items = raw.get("items") if "items" in raw else raw.get("corrections", [])
        if not isinstance(raw_items, list):
            raise ValueError("corrections must be a list or scan report dict")
        items = list(raw_items)
        if accept == "high":
            for pe in raw.get("pages", []):
                if pe.get("needs_ocr_layer") or pe.get("offer_full_ocr"):
                    create_layer_pages.add(int(pe["page"]))
        for p in raw.get("create_ocr_layer_pages", []):
            create_layer_pages.add(int(p))
    elif isinstance(raw, list):
        items = list(raw)
    else:
        raise ValueError("corrections must be a list, scan report dict, or JSON path")

    selected: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            raise ValueError("each correction item must be a JSON object")
        if it.get("action") == "create_ocr_layer":
            create_layer_pages.add(int(it["page"]))
            continue
        is_explicit = ("text" in it or "new" in it or it.get("approved") is True or "reason" not in it)
        if is_explicit:
            selected.append(it)
            continue
        if accept == "high":
            auto = it.get("auto_acceptable")
            if auto is None:
                # Infer auto-acceptability if caller passed a minimal scan item dict.
                reason = it.get("reason", "")
                conf = float(it.get("confidence", 0.0))
                sug = str(it.get("suggested", ""))
                auto = (
                    (reason == REASON_PATTERN and bool(sug) and conf >= 0.85)
                    or (reason == REASON_DISAGREE and bool(sug) and conf >= 0.88)
                    or (reason == REASON_MISSING_TEXT and bool(sug) and conf >= 0.85)
                    or (reason == REASON_BOX_MISMATCH and bool(it.get("ink_bbox")))
                )
            if auto:
                selected.append(it)
    return selected, create_layer_pages


def apply(
    src: str | Path,
    dst: str | Path,
    corrections: list[dict[str, Any]] | dict[str, Any] | str | Path | None = None,
    *,
    accept: str = "none",
    reorder: bool = False,
    audit: str | Path | None = None,
    pages: str | list[int] | tuple[int, ...] | set[int] | None = None,
    dpi: int = 200,
) -> dict[str, Any]:
    """Apply OCR text-layer corrections, box fitting, and optional XY-cut reordering.

    Saves incrementally (`overlay.open_copy` + `overlay.save_incremental`) so the
    original PDF stays a byte prefix and page visuals remain bit-identical.
    XMP log (`mode="ocr-review"`) stores counts only. Optional `--audit` JSON
    records old→new text and timestamps ONLY when explicitly requested.
    """
    src_str, dst_str = str(src), str(dst)
    selected_items, create_layer_pages = _normalize_corrections_input(
        src_str, corrections, accept=accept, pages=pages, dpi=dpi,
    )

    doc = overlay.open_copy(src_str, dst_str)
    try:
        target_pnos = set(parse_pages(pages, doc.page_count))
        by_page: dict[int, list[dict[str, Any]]] = {}
        for it in selected_items:
            pno = int(it["page"]) - 1
            if pno < 0 or pno >= doc.page_count:
                raise ValueError("page number outside document")
            if pno in target_pnos:
                by_page.setdefault(pno, []).append(it)
        create_pnos = {p - 1 for p in create_layer_pages if 1 <= p <= doc.page_count and (p - 1) in target_pnos}

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        audit_entries: list[dict[str, Any]] = []
        xmp_entries: list[dict[str, Any]] = []
        page_summaries: list[dict[str, Any]] = []

        totals = {
            "corrected": 0,
            "added": 0,
            "deleted": 0,
            "boxes_fitted": 0,
            "reordered_pages": 0,
            "layers_created": 0,
        }

        touched_pnos = sorted(
            target_pnos if reorder else (set(by_page) | create_pnos)
        )

        for pno in touched_pnos:
            page = doc[pno]
            pbox = page_box(page)
            bboxlog = page.get_bboxlog()
            spans = inspector.text_spans(page, bboxlog)
            plc = placements(page)
            info = inspector.classify_region(doc, page, pbox, spans=spans, plc=plc, bboxlog=bboxlog)
            vis_spans = [s for s in spans if s.visibility == "visible" and s.text.strip()]

            n_corr = n_add = n_del = n_fit = 0
            did_reorder = False
            layer_created = False

            # Case 1: Image-only scan -> create full OCR hidden text layer.
            if info.route == inspector.SCAN_IMAGE_ONLY and (pno in create_pnos or pno in by_page):
                analysis = _analyze_page_raster(page, spans=spans)
                new_words: list[WordBox] = []
                if pno in create_pnos:
                    ocr_wds = _ocr_words(page, dpi=dpi)
                    ocr_an = [pymupdf.Rect(w.bbox) * analysis.to_analysis for w in ocr_wds]
                    for wi, ow in enumerate(ocr_wds):
                        nb = [ocr_an[j] for j in range(len(ocr_an)) if j != wi]
                        fitted = _fit_word_to_ink(pymupdf.Rect(ow.bbox), analysis, page, neighbor_rects_an=nb)
                        box = _rect_list(fitted) if fitted is not None else list(ow.bbox)
                        txt = _pattern_normalized(ow.text)
                        new_words.append(WordBox(text=txt, bbox=box, order=wi, conf=ow.conf))
                for it in by_page.get(pno, []):
                    txt = _norm_text(str(it.get("text", it.get("new", it.get("suggested", "")))))
                    if txt and "bbox" in it:
                        fitted = _fit_word_to_ink(pymupdf.Rect(it["bbox"]), analysis, page)
                        box = _rect_list(fitted) if fitted is not None else _rect_list(it["bbox"])
                        new_words.append(WordBox(text=txt, bbox=box, order=len(new_words)))
                if new_words:
                    perm = order_words_xy(new_words, page, analysis=analysis)
                    ordered = [new_words[i] for i in perm]
                    _insert_word_sequence(page, ordered)
                    n_add = len(ordered)
                    layer_created = True
                    for w in ordered:
                        audit_entries.append({
                            "page": pno + 1,
                            "bbox": w.bbox,
                            "new_bbox": w.bbox,
                            "old": "",
                            "new": w.text,
                            "reason": "create_ocr_layer",
                            "confidence": w.conf,
                            "timestamp": now_iso,
                        })

            # Case 2: Scan with existing hidden text layer.
            elif info.route == inspector.SCAN_WITH_TEXT_LAYER or any(s.visibility != "visible" and s.text.strip() for s in spans):
                existing = extract_layer_words(page, visibility="hidden", spans=spans)
                c_list = by_page.get(pno, [])
                if not c_list and not reorder:
                    continue
                analysis = _analyze_page_raster(page, spans=spans)
                rot = page.rotation_matrix
                ex_disp = [pymupdf.Rect(w.bbox) * rot for w in existing]
                ex_an = [pymupdf.Rect(w.bbox) * analysis.to_analysis for w in existing]

                updated = [WordBox(text=w.text, bbox=list(w.bbox), order=w.order, visibility=w.visibility, seqno=w.seqno)
                           for w in existing]
                deleted_idx: set[int] = set()
                modified_idx: set[int] = set()
                additions: list[WordBox] = []

                for it in c_list:
                    raw_box = it.get("bbox")
                    if not raw_box or len(raw_box) != 4:
                        continue
                    c_rect = pymupdf.Rect(raw_box)
                    c_disp = c_rect * rot
                    has_explicit_new = ("text" in it or "new" in it)
                    new_text = _norm_text(str(it.get("text", it.get("new", it.get("suggested", "")))))
                    reason = str(it.get("reason", "manual"))
                    target_ink = pymupdf.Rect(it["ink_bbox"]) if it.get("ink_bbox") else None

                    # Match correction to existing hidden word by IoU / center containment.
                    best_i = -1
                    best_score = 0.0
                    if reason != REASON_MISSING_TEXT and it.get("current", None) != "":
                        for wi, wd in enumerate(ex_disp):
                            if wi in deleted_idx:
                                continue
                            sc = rect_iou(c_disp, wd) + 0.3 * _overlap_over_min(c_disp, wd)
                            if sc > best_score:
                                best_score = sc
                                best_i = wi

                    if best_i >= 0 and best_score >= 0.25:
                        old_w = updated[best_i]
                        old_text = old_w.text
                        old_bbox = list(old_w.bbox)
                        if has_explicit_new and new_text == "":
                            deleted_idx.add(best_i)
                            modified_idx.add(best_i)
                            n_del += 1
                            audit_entries.append({
                                "page": pno + 1, "bbox": old_bbox, "new_bbox": old_bbox,
                                "old": old_text, "new": "", "reason": reason,
                                "confidence": it.get("confidence"), "timestamp": now_iso,
                            })
                            continue

                        # Fit box to printed ink (preferring explicit ink_bbox if valid, else measure).
                        nb = [ex_an[j] for j in range(len(ex_an)) if j != best_i and j not in deleted_idx]
                        fitted = target_ink if (target_ink is not None and not target_ink.is_empty) else _fit_word_to_ink(
                            pymupdf.Rect(old_bbox), analysis, page, neighbor_rects_an=nb,
                        )
                        new_bbox = _rect_list(fitted & pbox) if fitted is not None and not (fitted & pbox).is_empty else old_bbox
                        box_changed = rect_iou(old_bbox, new_bbox) < 0.98
                        text_changed = bool(new_text) and new_text != old_text

                        if not text_changed and not box_changed:
                            continue

                        if text_changed:
                            old_w.text = new_text
                            n_corr += 1
                        if box_changed:
                            old_w.bbox = new_bbox
                            n_fit += 1
                        modified_idx.add(best_i)
                        audit_entries.append({
                            "page": pno + 1, "bbox": old_bbox, "new_bbox": new_bbox,
                            "old": old_text, "new": old_w.text, "reason": reason,
                            "confidence": it.get("confidence"), "timestamp": now_iso,
                        })
                    else:
                        # Missing text addition
                        if not new_text:
                            continue
                        fitted = target_ink if (target_ink is not None and not target_ink.is_empty) else _fit_word_to_ink(
                            c_rect, analysis, page, neighbor_rects_an=ex_an,
                        )
                        new_bbox = _rect_list(fitted & pbox) if fitted is not None and not (fitted & pbox).is_empty else _rect_list(c_rect & pbox)
                        additions.append(WordBox(text=new_text, bbox=new_bbox, order=len(updated) + len(additions)))
                        n_add += 1
                        audit_entries.append({
                            "page": pno + 1, "bbox": _rect_list(c_rect), "new_bbox": new_bbox,
                            "old": "", "new": new_text, "reason": reason,
                            "confidence": it.get("confidence"), "timestamp": now_iso,
                        })

                final_words = [w for i, w in enumerate(updated) if i not in deleted_idx] + additions
                if reorder and final_words:
                    perm = order_words_xy(final_words, page, analysis=analysis)
                    if perm != list(range(len(final_words))):
                        final_words = [final_words[i] for i in perm]
                        did_reorder = True
                elif additions and final_words:
                    # Insert added words into natural reading order position without disturbing others.
                    perm = order_words_xy(final_words, page, analysis=analysis)
                    final_words = [final_words[i] for i in perm]

                changed_any = bool(modified_idx or additions or did_reorder)
                if changed_any:
                    if not vis_spans:
                        # Pure scan + hidden text layer: clear old hidden text cleanly and rewrite in order.
                        hid_spans = [s for s in spans if s.visibility != "visible"]
                        if hid_spans:
                            ux0 = min(s.bbox[0] for s in hid_spans) - 1.0
                            uy0 = min(s.bbox[1] for s in hid_spans) - 1.0
                            ux1 = max(s.bbox[2] for s in hid_spans) + 1.0
                            uy1 = max(s.bbox[3] for s in hid_spans) + 1.0
                            clear_rect = pymupdf.Rect(ux0, uy0, ux1, uy1) & pbox
                            if not clear_rect.is_empty:
                                overlay.swap_hidden_text(page, clear_rect, "", inset=0.0)
                        _insert_word_sequence(page, final_words)
                    else:
                        # Mixed page (visible text + hidden layer): never redact over any visible span.
                        vis_rects = [pymupdf.Rect(s.bbox) + (-0.5, -0.5, 0.5, 0.5) for s in vis_spans]
                        safe_rewrite = []
                        for i, w in enumerate(existing):
                            wr = pymupdf.Rect(w.bbox)
                            if any(wr.intersects(vr) for vr in vis_rects):
                                continue
                            if i in modified_idx or did_reorder:
                                overlay.swap_hidden_text(page, wr, "", inset=0.2)
                                if i not in deleted_idx:
                                    safe_rewrite.append(updated[i])
                        safe_rewrite.extend(additions)
                        if did_reorder and safe_rewrite:
                            perm = order_words_xy(safe_rewrite, page, analysis=analysis)
                            safe_rewrite = [safe_rewrite[i] for i in perm]
                        _insert_word_sequence(page, safe_rewrite)

            if n_corr or n_add or n_del or n_fit or did_reorder or layer_created:
                totals["corrected"] += n_corr
                totals["added"] += n_add
                totals["deleted"] += n_del
                totals["boxes_fitted"] += n_fit
                totals["reordered_pages"] += int(did_reorder)
                totals["layers_created"] += int(layer_created)
                p_sum = {
                    "page": pno + 1,
                    "corrected": n_corr,
                    "added": n_add,
                    "deleted": n_del,
                    "boxes_fitted": n_fit,
                    "reordered": did_reorder,
                    "layer_created": layer_created,
                }
                page_summaries.append(p_sum)
                xmp_entries.append({
                    "page": pno + 1,
                    "rect": _rect_list(pbox),
                    "counts": {
                        "corrected": n_corr,
                        "added": n_add,
                        "deleted": n_del,
                        "boxes_fitted": n_fit,
                        "reordered": did_reorder,
                        "layer_created": layer_created,
                    },
                })

        _write_review_xmp_log(doc, xmp_entries)
        overlay.save_incremental(doc)
    finally:
        doc.close()

    audit_path_out: str | None = None
    if audit is not None:
        audit_path = Path(audit)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_payload = {
            "contains_document_text": True,
            "notice": "This audit sidecar contains old/new document text. Handle according to privacy policy.",
            "source": src_str,
            "output": dst_str,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "entries": audit_entries,
        }
        with open(audit_path, "w", encoding="utf-8") as fh:
            json.dump(audit_payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        audit_path_out = str(audit_path)

    return {
        "source": src_str,
        "output": dst_str,
        "accept": accept,
        "reorder": reorder,
        "pages": page_summaries,
        "totals": totals,
        "audit": audit_path_out,
    }


# ------------------------------------------------------------------ export()
def export(
    pdf: str | Path,
    *,
    pages: str | list[int] | tuple[int, ...] | set[int] | None = None,
    tables_csv: str | Path | None = None,
    include_conf: bool = False,
    dpi: int = 200,
) -> dict[str, Any]:
    """Export words in XY-cut reading order, plain text, and detected tables.

    Returns `{file, pages: [{page, route, words: [{text, bbox, conf, order}],
    tables: [{table_index, bbox, n_rows, n_cols, cells: [{row, col, rowspan,
    colspan, bbox, text}]}], text}], text, tagged_pdf_note}`.
    """
    pdf_path = str(pdf)
    all_csv_rows: list[tuple[int, int, int, int, str]] = []
    page_exports: list[dict[str, Any]] = []
    page_texts: list[str] = []
    n_tables_total = 0

    with pymupdf.open(pdf_path) as doc:
        pnos = parse_pages(pages, doc.page_count)
        for pno in pnos:
            page = doc[pno]
            pbox = page_box(page)
            bboxlog = page.get_bboxlog()
            spans = inspector.text_spans(page, bboxlog)
            plc = placements(page)
            info = inspector.classify_region(doc, page, pbox, spans=spans, plc=plc, bboxlog=bboxlog)

            if info.route == inspector.SCAN_WITH_TEXT_LAYER:
                raw_words = extract_layer_words(page, visibility="hidden", spans=spans)
            elif info.route == inspector.NATIVE_TEXT:
                raw_words = extract_layer_words(page, visibility="visible", spans=spans)
                for w in raw_words:
                    w.conf = 1.0
            else:
                raw_words = extract_layer_words(page, visibility="all", spans=spans)

            if include_conf and info.route == inspector.SCAN_WITH_TEXT_LAYER and raw_words:
                reocr = _ocr_words(page, dpi=dpi)
                l2r, _, _ = _align_words(raw_words, reocr, page)
                for li, w in enumerate(raw_words):
                    ris = l2r.get(li, [])
                    confs = [reocr[ri].conf for ri in ris if reocr[ri].conf is not None]
                    if confs:
                        w.conf = round(min(confs), 4)

            analysis = _analyze_page_raster(page, spans=spans)
            perm = order_words_xy(raw_words, page, analysis=analysis)
            ordered = [raw_words[i] for i in perm]
            tables = _populate_tables(ordered, page, analysis)
            n_tables_total += len(tables)

            for t in tables:
                for c in t["cells"]:
                    all_csv_rows.append((pno + 1, t["table_index"], c["row"], c["col"], c["text"]))

            plain = _render_plain_text(ordered, page)
            page_texts.append(plain)
            page_exports.append({
                "page": pno + 1,
                "route": info.route,
                "words": [
                    {
                        "text": w.text,
                        "bbox": list(w.bbox),
                        "conf": w.conf,
                        "order": idx,
                    }
                    for idx, w in enumerate(ordered)
                ],
                "tables": tables,
                "text": plain,
            })

    if tables_csv is not None:
        csv_path = Path(tables_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(("page", "table", "row", "col", "text"))
            for row in all_csv_rows:
                writer.writerow(row)

    return {
        "file": pdf_path,
        "pages": page_exports,
        "text": "\n\n".join(t for t in page_texts if t),
        "table_count": n_tables_total,
        "cell_count": len(all_csv_rows),
        "tagged_pdf_note": "Tagged-PDF structure tree (/StructTreeRoot) emission is planned as a follow-up.",
    }


# ------------------------------------------------------------------ CLI subcommand
def _cmd_scan(args: argparse.Namespace) -> int:
    report = scan(
        args.pdf,
        pages=args.pages,
        include_text=args.include_text,
        dpi=args.dpi,
    )
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    if args.json:
        json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return 0
    if not report["ocr_available"]:
        print(_tr("review.ocrUnavailable"), file=sys.stderr)
    print(_tr("review.scanSummary", file=report["file"], pages=report["pages_scanned"],
              items=report["item_count"], auto=report["auto_acceptable_count"]))
    for pe in report["pages"]:
        if pe["offer_full_ocr"]:
            print(_tr("review.scanOfferOcr", page=pe["page"], route=pe["route"], ocr_words=pe["ocr_word_count"]))
        else:
            print(_tr("review.scanPage", page=pe["page"], route=pe["route"],
                      layer=pe["layer_word_count"], items=pe["item_count"]))
            for it in pe["items"]:
                r_label = _tr(f"review.reason.{it['reason']}")
                print(_tr("review.scanItem", reason=r_label, page=it["page"], bbox=it["bbox"],
                          current=it["current"], suggested=it["suggested"], confidence=it["confidence"]))
    if args.output:
        print(_tr("review.scanWritten", path=args.output))
    return 0


def _cmd_apply(args: argparse.Namespace) -> int:
    result = apply(
        args.pdf,
        args.output,
        args.corrections,
        accept=args.accept,
        reorder=args.reorder,
        audit=args.audit,
        pages=args.pages,
        dpi=args.dpi,
    )
    if args.json:
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return 0
    print(_tr("review.applySummary", output=result["output"], **result["totals"]))
    if result["audit"]:
        print(_tr("review.auditNotice", path=result["audit"]))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    fmt = "json" if args.json else args.format
    data = export(
        args.pdf,
        pages=args.pages,
        tables_csv=args.tables,
    )
    rendered = (json.dumps(data, ensure_ascii=False, indent=2) + "\n") if fmt == "json" else (data["text"] + ("\n" if data["text"] else ""))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        print(_tr("review.exportWritten", path=args.output))
    else:
        sys.stdout.write(rendered)
    if args.tables:
        print(_tr("review.tablesWritten", tables=data["table_count"], cells=data["cell_count"], path=args.tables),
              file=sys.stderr if not args.output else sys.stdout)
    return 0


def add_parser(sub: Any) -> None:
    """Register `pdf-patch review {scan|apply|export}` subcommands."""
    rv = sub.add_parser("review", help=_tr("help.review"))
    rsub = rv.add_subparsers(dest="review_cmd", required=True)

    sc = rsub.add_parser("scan", help=_tr("help.reviewScan"))
    sc.add_argument("pdf", help=_tr("help.reviewPdf"))
    sc.add_argument("--pages", default=None, help=_tr("help.reviewPages"))
    sc.add_argument("--json", action="store_true", help=_tr("help.reviewJson"))
    sc.add_argument("-o", "--output", default=None, help=_tr("help.reviewOut"))
    sc.add_argument("--include-text", action="store_true", help=_tr("help.reviewIncludeText"))
    sc.add_argument("--dpi", type=int, default=200, help=_tr("help.reviewDpi"))
    sc.set_defaults(func=_cmd_scan)

    ap = rsub.add_parser("apply", help=_tr("help.reviewApply"))
    ap.add_argument("pdf", help=_tr("help.reviewPdf"))
    ap.add_argument("-o", "--output", required=True, help=_tr("help.reviewOut"))
    ap.add_argument("--corrections", default=None, help=_tr("help.reviewCorrections"))
    ap.add_argument("--accept", choices=("none", "high"), default="none", help=_tr("help.reviewAccept"))
    ap.add_argument("--reorder", action="store_true", help=_tr("help.reviewReorder"))
    ap.add_argument("--pages", default=None, help=_tr("help.reviewPages"))
    ap.add_argument("--audit", default=None, help=_tr("help.reviewAudit"))
    ap.add_argument("--dpi", type=int, default=200, help=_tr("help.reviewDpi"))
    ap.add_argument("--json", action="store_true", help=_tr("help.reviewJson"))
    ap.set_defaults(func=_cmd_apply)

    ex = rsub.add_parser("export", help=_tr("help.reviewExport"))
    ex.add_argument("pdf", help=_tr("help.reviewPdf"))
    ex.add_argument("--format", choices=("json", "txt"), default="json", help=_tr("help.reviewFormat"))
    ex.add_argument("--json", action="store_true", help=_tr("help.reviewJson"))
    ex.add_argument("--pages", default=None, help=_tr("help.reviewPages"))
    ex.add_argument("--tables", default=None, help=_tr("help.reviewTables"))
    ex.add_argument("-o", "--output", default=None, help=_tr("help.reviewOut"))
    ex.set_defaults(func=_cmd_export)
