"""Comprehensive tests for the machine-readable OCR review engine (`pdf_patch.ocr_review`)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from string import Formatter

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont
import pytest

from pdf_patch import cli, fonts, i18n, inspector, ocr, ocr_review, overlay, policy

ROOT = Path(__file__).resolve().parents[1]
def _review_catalog() -> dict:
    """The review strings as shipped in src/pdf_patch/locales (KeyError if one is missing)."""
    return {lang: {k: i18n.catalog(lang)[k] for k in ocr_review._FALLBACK_LOCALE[lang]} for lang in ("ko", "en")}
A4 = (595.28, 841.89)


# ------------------------------------------------------------------ test PDF builders
def _font_path(kind: str = "serif") -> str:
    family = "NanumGothic-Regular" if kind == "sans" else "NanumMyeongjo-Regular"
    path, _ = fonts.resolve(family, kind)
    return path


def _make_scan_pdf(
    path: Path,
    draw_fn,
    *,
    layer_words: list[tuple[list[float], str]] | None = None,
    dpi: int = 200,
    rotation: int = 0,
    under_image: bool = False,
    visible_stamp: tuple[tuple[float, float], str] | None = None,
) -> dict:
    """Render a synthetic scanned PDF at `dpi`, optionally with an invisible OCR text layer.

    `draw_fn(draw, font_serif, font_sans, W, H, dpi)` draws ink (fill=0 on white=255) and returns
    metadata dict with `"words": [{"text": str, "bbox": [x0,y0,x1,y1]}]`, optional `"tables"`.
    """
    W, H = round(A4[0] / 72.0 * dpi), round(A4[1] / 72.0 * dpi)
    k = 72.0 / dpi
    img = Image.new("L", (W, H), 248)
    draw = ImageDraw.Draw(img)
    f_ser = ImageFont.truetype(_font_path("serif"), max(12, round(11 * dpi / 72.0)))
    f_san = ImageFont.truetype(_font_path("sans"), max(14, round(13 * dpi / 72.0)))
    meta = draw_fn(draw, f_ser, f_san, W, H, dpi)

    # Convert pixel boxes to unrotated upright A4 page points.
    words_pt = [
        {"text": w["text"], "bbox": [round(v * k, 2) for v in w["bbox_px"]]}
        for w in meta["words"]
    ]

    with pymupdf.open() as doc:
        page = doc.new_page(width=A4[0], height=A4[1])
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=85)
        head = f"<< /Type /XObject /Subtype /Image /Width {W} /Height {H} /ColorSpace /DeviceGray /BitsPerComponent 8 >>"
        xobj = overlay.new_stream_object(doc, head, buf.getvalue(), filter="/DCTDecode")

        to_write = layer_words if layer_words is not None else [(w["bbox"], w["text"]) for w in words_pt]
        if under_image:
            for box, txt in to_write:
                overlay.insert_hidden_text(page, pymupdf.Rect(box), txt, render_mode=0)
            overlay.place_image(doc, page, xobj, pymupdf.Matrix(A4[0], 0, 0, A4[1], 0, 0))
        else:
            overlay.place_image(doc, page, xobj, pymupdf.Matrix(A4[0], 0, 0, A4[1], 0, 0))
            if to_write:
                wb = [ocr_review.WordBox(text=txt, bbox=list(box), order=i) for i, (box, txt) in enumerate(to_write)]
                ocr_review._insert_word_sequence(page, wb)

        if visible_stamp is not None:
            pt, stxt = visible_stamp
            page.insert_text(pt, stxt, fontname="helv", fontsize=11, color=(0.1, 0.1, 0.6))

        if rotation:
            doc2 = pymupdf.open()
            pw, ph = (A4[1], A4[0]) if rotation in (90, 270) else A4
            p2 = doc2.new_page(width=pw, height=ph)
            p2.show_pdf_page(p2.rect, doc, 0, rotate=rotation)
            p2.set_rotation(rotation)
            derot = p2.derotation_matrix
            words_pt = [
                {"text": w["text"], "bbox": [round(v, 2) for v in pymupdf.Rect(w["bbox"]) * derot]}
                for w in words_pt
            ]
            doc2.save(path, deflate=True)
            doc2.close()
        else:
            doc.save(path, deflate=True)

    return {"words": words_pt, "extra": meta}


def _render_rgb_2x(path: Path, pno: int = 0) -> np.ndarray:
    with pymupdf.open(path) as doc:
        pix = doc[pno].get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), colorspace=pymupdf.csRGB, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def _put_tokens(draw: ImageDraw.ImageDraw, x: float, y: float, tokens: list[str], font: ImageFont.FreeTypeFont, out: list[dict]) -> None:
    cx = x
    sp = font.getlength(" ") * 1.4
    for tok in tokens:
        bb = draw.textbbox((cx, y), tok, font=font)
        draw.text((cx, y), tok, font=font, fill=20)
        out.append({"text": tok, "bbox_px": [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])]})
        cx += font.getlength(tok) + sp


def _make_brn(seed_9: str) -> str:
    d = [int(c) for c in seed_9]
    w = (1, 3, 7, 1, 3, 7, 1, 3, 5)
    chk = (10 - ((sum(d[i] * w[i] for i in range(9)) + (d[8] * 5) // 10) % 10)) % 10
    s = seed_9 + str(chk)
    return f"{s[:3]}-{s[3:5]}-{s[5:]}"


def _make_crn(seed_12: str) -> str:
    d = [int(c) for c in seed_12]
    w = (1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2)
    rem = sum(d[i] * w[i] for i in range(12)) % 10
    chk = 0 if rem == 0 else 10 - rem
    s = seed_12 + str(chk)
    return f"{s[:6]}-{s[6:]}"


# ------------------------------------------------------------------ 1. Korean admin pattern rules
@pytest.mark.parametrize(("token", "ctx", "expected", "auto"), [
    ("제l조(목적)", "", "제1조(목적)", True),
    ("제I조", "", "제1조", True),
    ("제1O조", "", "제10조", True),
    ("제3조의l", "", "제3조의1", True),
    ("재1조(목적)", "", "제1조(목적)", True),
    ("제l항", "", "제1항", True),
    ("제2O호", "", "제20호", True),
    ("별지제l호서식", "", "별지제1호서식", True),
    ("[별표I]", "", "[별표1]", True),
    ("제2026-l234호", "", "제2026-1234호", True),
    ("2O25년", "", "2025년", True),
    ("12,34O,000원", "", "12,340,000원", True),
    ("12.345.000원", "", "12,345,000원", True),
    ("12,345.000원", "", "12,345,000원", True),
    ("2O26.3.14.", "", "2026.3.14.", True),
    ("2026,3,14.", "", "2026.3.14.", True),
    ("0l0-1234-5678", "", "010-1234-5678", True),
    ("850312-l234567", "주민등록번호", "850312-1234567", True),
    (_make_brn("101820415").replace("0", "O", 1), "사업자등록번호", _make_brn("101820415"), True),
    (_make_crn("110111012345").replace("0", "O", 1), "법인등록번호", _make_crn("110111012345"), True),
    # Validation-only warnings (must NOT auto-accept)
    ("2026.02.30.", "", "", False),
    ("12,34,000원", "", "", False),
    ("101-82-04150", "사업자등록번호 101-82-04150", "", False),
    ("851332-1234567", "주민등록번호 851332-1234567", "", False),
    ("110111-0123450", "법인등록번호 110111-0123450", "", False),
])
def test_korean_admin_pattern_rules(token, ctx, expected, auto):
    hit = ocr_review.check_korean_admin_pattern(token, line_context=ctx)
    assert hit is not None, token
    assert hit["suggested"] == expected
    assert hit["auto_acceptable"] is auto


@pytest.mark.parametrize("clean", [
    "제1조(목적)", "제10조", "별지", "별표", "2026.3.14.", "12,345,000원",
    "850312-1******", _make_brn("101820415"), _make_crn("110111012345"),
    "CO2", "ISO9001", "100ml", "PDF", "KTX", "AI", "HWP", "OO시", "○○시",
])
def test_korean_admin_pattern_no_false_positives(clean):
    assert ocr_review.check_korean_admin_pattern(clean, line_context=f"사업자등록번호 법인등록번호 주민등록번호 {clean}") is None


def test_annex_context_and_split_date_rules():
    hit = ocr_review.check_korean_admin_pattern("l", prev_token="별표")
    assert hit is not None and hit["suggested"] == "1" and hit["auto_acceptable"] is True

    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=200)
        words = [
            ocr_review.WordBox("2026.", [50, 50, 82, 62], 0),
            ocr_review.WordBox("l2.", [88, 50, 106, 62], 1),
            ocr_review.WordBox("31.", [112, 50, 130, 62], 2),
        ]
        hits = ocr_review._check_multiline_date_tokens(words, page)
        assert 1 in hits and hits[1]["suggested"] == "12." and hits[1]["auto_acceptable"] is True


# ------------------------------------------------------------------ 2. scan() all 5 reasons & privacy
def test_scan_emits_all_five_reason_codes_and_respects_privacy(tmp_path, monkeypatch):
    pdf = tmp_path / "flawed.pdf"

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 160, 180, ["제1조(목적)", "보조금", "12,340,000원"], f_ser, words)
        _put_tokens(d, 160, 260, ["행정안전부", "시행일자", "2026.3.14."], f_ser, words)
        _put_tokens(d, 160, 340, ["누락단어", "정상단어", "좌표어긋남"], f_ser, words)
        return {"words": words}

    # First render without layer to learn exact word boxes.
    probe = _make_scan_pdf(tmp_path / "probe.pdf", draw, layer_words=[])
    gt = {w["text"]: w["bbox"] for w in probe["words"]}

    # Craft a flawed hidden layer hitting all 5 reason codes:
    # - pattern: 제l조(목적), 12,34O,000원
    # - disagree: 행정안진부 (re-OCR says 행정안전부)
    # - low_confidence: 시행일자 (re-OCR conf=0.55)
    # - missing_text: omit "누락단어" from layer completely
    # - box_mismatch: shift & bloat "좌표어긋남" box so IoU < 0.5
    b_mis = gt["좌표어긋남"]
    bloated_mis = [b_mis[0] - 25.0, b_mis[1] - 12.0, b_mis[2] + 30.0, b_mis[3] + 14.0]
    layer = [
        (gt["제1조(목적)"], "제l조(목적)"),
        (gt["보조금"], "보조금"),
        (gt["12,340,000원"], "12,34O,000원"),
        (gt["행정안전부"], "행정안진부"),
        (gt["시행일자"], "시행일자"),
        (gt["2026.3.14."], "2026.3.14."),
        # "누락단어" intentionally omitted!
        (gt["정상단어"], "정상단어"),
        (bloated_mis, "좌표어긋남"),
    ]
    _make_scan_pdf(pdf, draw, layer_words=layer)

    def fake_ocr(page, dpi=200):
        out = []
        for i, w in enumerate(probe["words"]):
            conf = 0.55 if w["text"] == "시행일자" else 0.96
            out.append((*w["bbox"], w["text"], 0, i, 0, conf, conf))
        return out

    monkeypatch.setattr(ocr, "page_words", fake_ocr)

    # Privacy default: report must NOT include full text
    rep = ocr_review.scan(pdf)
    assert rep["include_text"] is False
    assert "text" not in rep["pages"][0]
    assert "정상단어" not in json.dumps(rep, ensure_ascii=False)

    reasons = {it["reason"] for it in rep["items"]}
    assert reasons == {
        ocr_review.REASON_PATTERN,
        ocr_review.REASON_DISAGREE,
        ocr_review.REASON_LOW_CONFIDENCE,
        ocr_review.REASON_MISSING_TEXT,
        ocr_review.REASON_BOX_MISMATCH,
    }
    by_cur = {(it["reason"], it["current"]): it for it in rep["items"]}
    assert by_cur[(ocr_review.REASON_PATTERN, "제l조(목적)")]["suggested"] == "제1조(목적)"
    assert by_cur[(ocr_review.REASON_PATTERN, "12,34O,000원")]["suggested"] == "12,340,000원"
    assert by_cur[(ocr_review.REASON_DISAGREE, "행정안진부")]["suggested"] == "행정안전부"
    assert by_cur[(ocr_review.REASON_LOW_CONFIDENCE, "시행일자")]["auto_acceptable"] is False
    assert by_cur[(ocr_review.REASON_MISSING_TEXT, "")]["suggested"] == "누락단어"
    assert by_cur[(ocr_review.REASON_BOX_MISMATCH, "좌표어긋남")]["box_iou"] < 0.50

    # With include_text=True, page text is included
    rep_txt = ocr_review.scan(pdf, include_text=True)
    assert "정상단어" in rep_txt["pages"][0]["text"]

    # Apply accept="high" -> fixes pattern, disagree, missing_text, box_mismatch; preserves visuals & prefix
    dst = tmp_path / "fixed.pdf"
    audit_path = tmp_path / "audit.json"
    res = ocr_review.apply(pdf, dst, rep, accept="high", audit=audit_path)

    assert dst.read_bytes().startswith(pdf.read_bytes())
    assert int(np.abs(_render_rgb_2x(pdf).astype(int) - _render_rgb_2x(dst).astype(int)).max()) == 0
    assert res["totals"]["corrected"] >= 3
    assert res["totals"]["added"] == 1
    assert res["totals"]["boxes_fitted"] >= 1

    # Verify repaired words + tight ink box + preserved order
    with pymupdf.open(dst) as doc:
        after = ocr_review.extract_layer_words(doc[0], visibility="hidden")
        after_texts = [w.text for w in after]
        assert "제1조(목적)" in after_texts
        assert "12,340,000원" in after_texts
        assert "행정안전부" in after_texts
        assert "누락단어" in after_texts
        assert "제l조(목적)" not in after_texts
        # Check box_mismatch word is now fitted tightly to printed ink
        fitted_w = next(w for w in after if w.text == "좌표어긋남")
        assert ocr_review.rect_iou(fitted_w.bbox, gt["좌표어긋남"]) > 0.65
        # Verify XMP log has mode="ocr-review", parses cleanly, and leaks NO text
        xmp = doc.get_xml_metadata() or ""
        parsed_xmp = policy.parse_xmp(xmp)
        assert parsed_xmp["parse_error"] is None
        assert any(e["mode"] == "ocr-review" for e in parsed_xmp["logs"])
        assert "pdfpatch:reviewCounts" in xmp
        for secret in ("제1조", "제l조", "행정안전부", "행정안진부", "12,340,000원", "누락단어"):
            assert secret not in xmp

    # Verify opt-in audit sidecar contains old->new + timestamp + privacy notice
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit_data["contains_document_text"] is True
    assert any(e["old"] == "제l조(목적)" and e["new"] == "제1조(목적)" and e["timestamp"] for e in audit_data["entries"])


# ------------------------------------------------------------------ 3. Image-only scan -> full OCR layer creation
def test_image_only_scan_offers_and_creates_full_ocr_layer(tmp_path, monkeypatch):
    pdf = tmp_path / "no_layer.pdf"

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 160, 180, ["공고", "제2026-105호"], f_san, words)
        _put_tokens(d, 160, 260, ["제1조(목적)", "지원금액", "5,000,000원"], f_ser, words)
        return {"words": words}

    meta = _make_scan_pdf(pdf, draw, layer_words=[])
    monkeypatch.setattr(
        ocr,
        "page_words",
        lambda page, dpi=200: [(*w["bbox"], w["text"], 0, i, 0, 0.97, 0.95) for i, w in enumerate(meta["words"])],
    )

    rep = ocr_review.scan(pdf)
    p0 = rep["pages"][0]
    assert p0["route"] == inspector.SCAN_IMAGE_ONLY
    assert p0["needs_ocr_layer"] is True
    assert p0["offer_full_ocr"] is True
    assert p0["ocr_word_count"] == len(meta["words"])
    assert "text" not in p0 and "ocr_words" not in p0

    dst = tmp_path / "with_layer.pdf"
    res = ocr_review.apply(pdf, dst, rep, accept="high")
    assert res["totals"]["layers_created"] == 1
    assert res["totals"]["added"] == len(meta["words"])
    assert dst.read_bytes().startswith(pdf.read_bytes())
    assert int(np.abs(_render_rgb_2x(pdf).astype(int) - _render_rgb_2x(dst).astype(int)).max()) == 0

    with pymupdf.open(dst) as doc:
        assert inspector.classify_region(doc, doc[0], doc[0].rect).route == inspector.SCAN_WITH_TEXT_LAYER
        texts = [w.text for w in ocr_review.extract_layer_words(doc[0], visibility="hidden")]
        assert texts == [w["text"] for w in meta["words"]]


# ------------------------------------------------------------------ 4. Reading order (2-col XY-cut + --reorder)
def test_twocol_xy_cut_reading_order_and_reorder_apply(tmp_path):
    pdf = tmp_path / "twocol.pdf"

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        # Full-width banner
        _put_tokens(d, 260, 150, ["2026년도", "청년", "창업지원", "사업", "모집", "공고"], f_san, words)
        # Left column (x ~ 140..720 px)
        left_rows = [
            ["1.", "사업", "개요"],
            ["가.", "지원", "규모:", "총", "50개팀"],
            ["나.", "지원", "금액:", "30,000,000원"],
            ["2.", "신청", "자격"],
            ["관내", "거주", "만", "19세", "이상"],
        ]
        for r, toks in enumerate(left_rows):
            _put_tokens(d, 140, 280 + r * 58, toks, f_ser, words)
        # Right column (x ~ 880..1460 px)
        right_rows = [
            ["3.", "신청", "방법"],
            ["가.", "접수", "기간:", "2026.3.10."],
            ["나.", "제출", "서류:", "별지", "제1호서식"],
            ["4.", "문의", "안내"],
            ["창업진흥과", "02-2133-5410"],
        ]
        for r, toks in enumerate(right_rows):
            _put_tokens(d, 880, 280 + r * 58, toks, f_ser, words)
        # Full-width footer
        _put_tokens(d, 560, 660, ["2026.", "3.", "10.", "서울특별시장"], f_san, words)
        return {"words": words}

    probe = _make_scan_pdf(tmp_path / "twocol_probe.pdf", draw, layer_words=[])
    gt_words = probe["words"]
    gt_order = [w["text"] for w in gt_words]

    # Intentionally interleave left & right columns line-by-line (naive row-sort OCR order).
    interleaved = sorted(gt_words, key=lambda w: (round(w["bbox"][1] / 12.0), w["bbox"][0]))
    assert [w["text"] for w in interleaved] != gt_order

    _make_scan_pdf(pdf, draw, layer_words=[(w["bbox"], w["text"]) for w in interleaved])

    # export() recovers exact XY-cut reading order even before apply
    exp = ocr_review.export(pdf)
    exp_words = exp["pages"][0]["words"]
    assert [w["text"] for w in exp_words] == gt_order
    assert [w["order"] for w in exp_words] == list(range(len(gt_order)))

    # apply --reorder rewrites the PDF hidden text layer into XY-cut order without touching visuals
    dst = tmp_path / "twocol_reordered.pdf"
    res = ocr_review.apply(pdf, dst, reorder=True)
    assert res["totals"]["reordered_pages"] == 1
    assert dst.read_bytes().startswith(pdf.read_bytes())
    assert int(np.abs(_render_rgb_2x(pdf).astype(int) - _render_rgb_2x(dst).astype(int)).max()) == 0

    with pymupdf.open(dst) as doc:
        stream_words = [w.text for w in ocr_review.extract_layer_words(doc[0], visibility="hidden")]
        assert stream_words == gt_order
        # Also verify standard PDF text extraction reflects left-column-before-right-column order!
        plain = doc[0].get_text("text")
        assert plain.index("관내") < plain.index("신청 방법") < plain.index("서울특별시장")


# ------------------------------------------------------------------ 5. Table grid detection & CSV export
@pytest.mark.parametrize("open_sides", [False, True])
def test_table_detection_and_csv_export(tmp_path, open_sides):
    pdf = tmp_path / f"table_{'open' if open_sides else 'closed'}.pdf"
    table_rows = [
        ["항목", "수량", "단가", "금액"],
        ["스캐너", "12", "850,000", "10,200,000"],
        ["모니터", "24", "320,000", "7,680,000"],
        ["합계", "36", "-", "17,880,000"],
    ]

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 420, 140, ["물품", "구매", "명세표"], f_san, words)
        cols = [140, 480, 740, 1080, 1480]
        top, rh = 260, 76
        for r in range(len(table_rows) + 1):
            d.line([(cols[0], top + r * rh), (cols[-1], top + r * rh)], fill=20, width=3)
        for cx in (cols[1:-1] if open_sides else cols):
            d.line([(cx, top), (cx, top + len(table_rows) * rh)], fill=20, width=3)
        for r, row in enumerate(table_rows):
            for c, val in enumerate(row):
                _put_tokens(d, cols[c] + 22, top + r * rh + 22, [val], f_ser, words)
        return {"words": words}

    _make_scan_pdf(pdf, draw)
    csv_path = tmp_path / "tables.csv"
    exp = ocr_review.export(pdf, tables_csv=csv_path)

    tables = exp["pages"][0]["tables"]
    assert len(tables) == 1
    t0 = tables[0]
    assert (t0["n_rows"], t0["n_cols"]) == (4, 4)
    cell_map = {(c["row"], c["col"]): c["text"] for c in t0["cells"]}
    for r, row in enumerate(table_rows):
        for c, expected in enumerate(row):
            assert cell_map[(r, c)] == expected

    # Table words in export must stay row-major (not split column-by-column)
    texts = [w["text"] for w in exp["pages"][0]["words"]]
    assert texts.index("항목") < texts.index("금액") < texts.index("스캐너") < texts.index("10,200,000") < texts.index("합계")

    # Verify CSV file contents
    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["page", "table", "row", "col", "text"]
    assert len(rows) == 1 + 16
    assert rows[1] == ["1", "0", "0", "0", "항목"]
    assert rows[-1] == ["1", "0", "3", "3", "17,880,000"]


# ------------------------------------------------------------------ 6. Rotated, CCITT, under-image & mixed invariants
@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_apply_pixel_exact_on_rotated_scans(tmp_path, rotation):
    pdf = tmp_path / f"rot{rotation}.pdf"

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 160, 200, ["제l조(목적)", "2O26.3.14.", "보조금"], f_ser, words)
        return {"words": words}

    meta = _make_scan_pdf(pdf, draw, rotation=rotation)
    dst = tmp_path / f"rot{rotation}_out.pdf"
    corrections = [{"page": 1, "bbox": meta["words"][0]["bbox"], "text": "제1조(목적)"}]
    res = ocr_review.apply(pdf, dst, corrections)
    assert res["totals"]["corrected"] == 1
    assert dst.read_bytes().startswith(pdf.read_bytes())
    assert int(np.abs(_render_rgb_2x(pdf).astype(int) - _render_rgb_2x(dst).astype(int)).max()) == 0
    with pymupdf.open(dst) as doc:
        texts = [w.text for w in ocr_review.extract_layer_words(doc[0], visibility="hidden")]
        assert texts[0] == "제1조(목적)" and "보조금" in texts


def test_apply_pixel_exact_on_ccitt_under_image_and_mixed(tmp_path, scans_dir):
    # 1. 1-bit CCITT scan from scans_dir
    ccitt_src = scans_dir / "syn04-ccitt-ocr.pdf"
    ccitt_dst = tmp_path / "ccitt_out.pdf"
    with pymupdf.open(ccitt_src) as doc:
        w0 = ocr_review.extract_layer_words(doc[0], visibility="hidden")[0]
    res = ocr_review.apply(ccitt_src, ccitt_dst, [{"page": 1, "bbox": w0.bbox, "text": "테스트교정"}])
    assert res["totals"]["corrected"] == 1
    assert ccitt_dst.read_bytes().startswith(ccitt_src.read_bytes())
    assert int(np.abs(_render_rgb_2x(ccitt_src).astype(int) - _render_rgb_2x(ccitt_dst).astype(int)).max()) == 0

    # 2. Text-under-image OCR scan + visible stamp protection
    mixed_pdf = tmp_path / "mixed.pdf"

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 160, 220, ["제l조", "시행규칙"], f_ser, words)
        return {"words": words}

    meta = _make_scan_pdf(mixed_pdf, draw, under_image=True, visible_stamp=((420, 100), "RECEIVED"))
    mixed_dst = tmp_path / "mixed_out.pdf"
    ocr_review.apply(mixed_pdf, mixed_dst, [{"page": 1, "bbox": meta["words"][0]["bbox"], "text": "제1조"}])
    assert mixed_dst.read_bytes().startswith(mixed_pdf.read_bytes())
    assert int(np.abs(_render_rgb_2x(mixed_pdf).astype(int) - _render_rgb_2x(mixed_dst).astype(int)).max()) == 0
    with pymupdf.open(mixed_dst) as doc:
        vis = [s.text for s in inspector.text_spans(doc[0]) if s.visibility == "visible"]
        assert any("RECEIVED" in t for t in vis)

    # 3. Refuse editing source in place
    with pytest.raises(ValueError, match="in place"):
        ocr_review.apply(mixed_pdf, mixed_pdf, [])


# ------------------------------------------------------------------ 7. CLI + i18n catalog integration
def test_locale_file_matches_catalog_contract():
    data = _review_catalog()
    assert set(data.keys()) == {"ko", "en"}
    ko, en = data["ko"], data["en"]
    assert ko.keys() == en.keys()
    assert ko.keys() == ocr_review._FALLBACK_LOCALE["ko"].keys()
    assert en.keys() == ocr_review._FALLBACK_LOCALE["en"].keys()

    def params(tpl: str):
        return sorted((name, fmt, conv) for _, name, fmt, conv in Formatter().parse(tpl) if name)

    for key in ko:
        assert key.startswith(("review.", "help.review")), key
        assert ko[key].strip() and en[key].strip()
        assert params(ko[key]) == params(en[key]), key


def test_cli_review_scan_apply_export_both_languages(tmp_path, monkeypatch, capsys):
    # Monkeypatch i18n.catalog with the shipped review strings + verify dynamic lookup.
    extra = _review_catalog()
    orig_catalog = i18n.catalog
    merged = {lang: {**orig_catalog(lang), **extra[lang]} for lang in i18n.LANGUAGES}
    monkeypatch.setattr(i18n, "catalog", lambda lang: merged[lang])

    pdf = tmp_path / "cli_doc.pdf"

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 160, 200, ["제l조(목적)", "2O26.3.14.", "안내문"], f_ser, words)
        return {"words": words}

    meta = _make_scan_pdf(pdf, draw)
    monkeypatch.setattr(
        ocr,
        "page_words",
        lambda page, dpi=200: [(*w["bbox"], w["text"], 0, i, 0, 0.96, 0.95) for i, w in enumerate(meta["words"])],
    )

    # 1. scan plain text in ko and en
    for lang, marker in (("ko", "검토 항목"), ("en", "review item")):
        assert cli.main(["--lang", lang, "review", "scan", str(pdf), "--pages", "1"]) == 0
        out = capsys.readouterr().out
        assert marker in out
        assert "안내문" not in out  # full text omitted by default

    # 2. scan --json
    scan_json = tmp_path / "scan.json"
    assert cli.main(["review", "scan", str(pdf), "--json", "-o", str(scan_json)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["item_count"] >= 2
    assert json.loads(scan_json.read_text(encoding="utf-8"))["item_count"] == rep["item_count"]

    # 3. apply --accept high --reorder --audit (verifies privacy notice in both ko & en)
    for lang, notice in (("ko", "문서 텍스트"), ("en", "document text")):
        out_pdf = tmp_path / f"out_{lang}.pdf"
        audit_p = tmp_path / f"audit_{lang}.json"
        rc = cli.main([
            "--lang", lang, "review", "apply", str(pdf), "-o", str(out_pdf),
            "--corrections", str(scan_json), "--accept", "high", "--reorder", "--audit", str(audit_p),
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert notice in out
        assert out_pdf.read_bytes().startswith(pdf.read_bytes())
        assert audit_p.is_file()

    # 4. export --format json and --format txt and --tables
    out_pdf = tmp_path / "out_en.pdf"
    csv_out = tmp_path / "t.csv"
    assert cli.main(["review", "export", str(out_pdf), "--format", "json", "--tables", str(csv_out)]) == 0
    exp_json = json.loads(capsys.readouterr().out)
    assert exp_json["pages"][0]["words"][0]["text"] == "제1조(목적)"
    assert csv_out.is_file()

    assert cli.main(["review", "export", str(out_pdf), "--format", "txt"]) == 0
    exp_txt = capsys.readouterr().out
    assert "제1조(목적)" in exp_txt and "2026.3.14." in exp_txt

    # 5. Invalid page range fails cleanly
    assert cli.main(["review", "scan", str(pdf), "--pages", "99"]) == 1
    capsys.readouterr()

    # 6. Verify i18n.catalog override directly drives CLI strings (proves i18n.tr path)
    custom = {lang: {**merged[lang], "review.scanSummary": "SENTINEL_SUMMARY:{items}"} for lang in i18n.LANGUAGES}
    monkeypatch.setattr(i18n, "catalog", lambda lang: custom[lang])
    assert cli.main(["review", "scan", str(pdf)]) == 0
    assert f"SENTINEL_SUMMARY:{rep['item_count']}" in capsys.readouterr().out


def test_accept_none_vs_manual_and_multipage_and_ink_only_missing(tmp_path, monkeypatch):
    def draw_p1(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 160, 200, ["제l조(목적)", "미인식단어"], f_ser, words)
        return {"words": words}

    def draw_p2(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 160, 200, ["별지제l호서식", "보조금"], f_ser, words)
        return {"words": words}

    p1 = tmp_path / "p1.pdf"
    p2 = tmp_path / "p2.pdf"
    m1 = _make_scan_pdf(p1, draw_p1, layer_words=None)
    # Rebuild p1 omitting "미인식단어" from BOTH hidden layer and fake re-OCR to test ink-only missing_text
    _make_scan_pdf(p1, draw_p1, layer_words=[(m1["words"][0]["bbox"], "제l조(목적)")])
    m2 = _make_scan_pdf(p2, draw_p2)

    multi = tmp_path / "multi.pdf"
    with pymupdf.open() as dst_doc, pymupdf.open(p1) as d1, pymupdf.open(p2) as d2:
        dst_doc.insert_pdf(d1)
        dst_doc.insert_pdf(d2)
        dst_doc.save(multi, deflate=True)

    # Fake OCR returns ONLY the first word on page 1 (missing "미인식단어") so ink-only detector triggers.
    def fake_ocr(page, dpi=200):
        if page.number == 0:
            return [(*m1["words"][0]["bbox"], "제l조(목적)", 0, 0, 0, 0.96, 0.95)]
        return [(*w["bbox"], w["text"], 0, i, 0, 0.96, 0.95) for i, w in enumerate(m2["words"])]

    monkeypatch.setattr(ocr, "page_words", fake_ocr)

    rep_all = ocr_review.scan(multi, pages="1-2")
    assert rep_all["pages_scanned"] == 2
    p1_items = rep_all["pages"][0]["items"]
    assert any(it["reason"] == ocr_review.REASON_MISSING_TEXT and it["suggested"] == "" and not it["auto_acceptable"] for it in p1_items)

    # accept="none" with scan report makes zero automatic text edits
    out_none = tmp_path / "out_none.pdf"
    r_none = ocr_review.apply(multi, out_none, rep_all, accept="none")
    assert r_none["totals"]["corrected"] == 0 and r_none["totals"]["added"] == 0
    assert out_none.read_bytes().startswith(multi.read_bytes())

    # Apply accept="high" ONLY on page 2 -> page 1 untouched, page 2 corrected
    out_p2 = tmp_path / "out_p2.pdf"
    r_p2 = ocr_review.apply(multi, out_p2, rep_all, accept="high", pages="2")
    assert [p["page"] for p in r_p2["pages"]] == [2]
    assert out_p2.read_bytes().startswith(multi.read_bytes())
    assert int(np.abs(_render_rgb_2x(multi, 0).astype(int) - _render_rgb_2x(out_p2, 0).astype(int)).max()) == 0
    assert int(np.abs(_render_rgb_2x(multi, 1).astype(int) - _render_rgb_2x(out_p2, 1).astype(int)).max()) == 0
    with pymupdf.open(out_p2) as doc:
        assert ocr_review.extract_layer_words(doc[0])[0].text == "제l조(목적)"
        assert ocr_review.extract_layer_words(doc[1])[0].text == "별지제1호서식"


# ------------------------------------------------------------------ 8. Real RapidOCR smoke test
def test_real_ocr_end_to_end_smoke(tmp_path):
    if not ocr.available():
        pytest.skip("local OCR models not available")
    pdf = tmp_path / "real_ocr.pdf"

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 160, 180, ["서울특별시", "보조금", "관리", "조례"], f_san, words)
        _put_tokens(d, 160, 270, ["제1조(목적)", "지원금액은", "10,000,000원", "이내로", "한다."], f_ser, words)
        return {"words": words}

    # Build image-only scan, then create layer with real OCR, corrupt 1 token, scan & repair.
    _make_scan_pdf(pdf, draw, layer_words=[], dpi=300)
    layer_pdf = tmp_path / "layered.pdf"
    res_create = ocr_review.apply(pdf, layer_pdf, accept="high")
    assert res_create["totals"]["layers_created"] == 1
    assert res_create["totals"]["added"] >= 4
    assert layer_pdf.read_bytes().startswith(pdf.read_bytes())
    assert int(np.abs(_render_rgb_2x(pdf).astype(int) - _render_rgb_2x(layer_pdf).astype(int)).max()) == 0

    exp = ocr_review.export(layer_pdf)
    joined = "".join(w["text"] for w in exp["pages"][0]["words"])
    assert "서울특별시" in joined and "10,000,000원" in joined


# ------------------------------------------------------------------ 9. Calibration rules for real third-party OCR layers
def test_token_script_and_plausibility_scoring():
    assert ocr_review.token_script("행정안전부") == "hangul"
    assert ocr_review.token_script("NUMBER)") == "latin"
    assert ocr_review.token_script("12,100") == "digit"
    assert ocr_review.token_script("ITA991(88)-1,") == "alnum_latin"
    assert ocr_review.token_script("제1조") == "alnum_hangul"
    assert ocr_review.token_script("KOREAN자선단체") == "mixed"
    assert ocr_review.token_script("ct^l") == "symbol"
    assert ocr_review.token_script("1ㅇ") == "symbol"
    assert ocr_review.token_script("...") == "empty"

    clean_tokens = ["정보", "행정안전부", "NUMBER)", "(THRU)", "URBANA-CHAMPAIGN", "12,100", "ITA991(88)-1,", "X-991", "U.S.", "1985"]
    for tok in clean_tokens:
        assert ocr_review.token_plausibility(tok) >= 0.85, tok

    corrupt_tokens = [
        "descriptlon", "198S", "ILLiNUiS", "PRODUcTS,", "Researcb", "U.s.",
        "strip...", "BUENA'", "2Inventories", "991[85)-2", "statio??.",
        "rect^ipts.", ":4S163", "KOREAN자선단체", ",026", "위한):",
    ]
    for tok in corrupt_tokens:
        assert ocr_review.token_plausibility(tok) <= 0.65, (tok, ocr_review.token_plausibility(tok))


@pytest.mark.parametrize(("current", "suggested"), [
    # Diacritic regressions
    ("últimos", "ültimos"),
    ("agonía", "agonia"),
    ("Jesús", "Jesüs"),
    ("¡Corazón", "iCorazón"),
    ("Líbrame", "Librame"),
    ("546,", "s4é,"),
    ("10", "1ó"),
    # Trailing dot-leaders & stray punctuation noise
    ("strip", "strip..."),
    ("wire", "wire.."),
    ("quarter.", "quarter.."),
    ("BUENA", "BUENA'"),
    ("products", "products."),
    ("ship-", "ship,"),
    # Lower-plausibility regressions (never "improve" into worse token)
    ("description", "descriptlon"),
    ("1985", "198S"),
    ("PRODUCTS,", "PRODUcTS,"),
    ("Research", "Researcb"),
    ("U.S.", "U.s."),
    ("Inventories", "2Inventories"),
    ("B", "8"),
    ("1.", "l."),
    ("10-foot", "l0-foot"),
])
def test_disagree_drops_clear_regressions(current, suggested):
    action, auto = ocr_review.evaluate_disagree_suggestion(
        current, suggested, conf=0.995, min_char_conf=0.99, one_to_one=True,
    )
    assert (action, auto) == ("drop", False), (current, suggested)


def test_diacritic_regression_helper():
    assert ocr_review.is_diacritic_regression("últimos", "ültimos") is True
    assert ocr_review.is_diacritic_regression("¡Corazón", "iCorazón") is True
    assert ocr_review.is_diacritic_regression("546,", "s4é,") is True
    assert ocr_review.is_diacritic_regression("Ete", "De") is False
    assert ocr_review.is_diacritic_regression("정호", "정보") is False


@pytest.mark.parametrize(("current", "suggested"), [
    ("1O0", "100"),
    ("l985", "1985"),
    ("rnill", "mill"),
    ("clata", "data"),
    ("HolHnger", "Hollinger"),
    ("제ㅣ조", "제1조"),
    ("(THRUI", "(THRU)"),
    ("NUMBCRI", "NUMBER)"),
    ("12.100", "12,100"),
    ("|En", "En"),
    ("위한):", "위한"),
    ("REPORTS>^", "REPORTS"),
    ("정호", "정보"),
    ("다론", "다른"),
    ("ITA991{88)-1,", "ITA991(88)-1,"),
    ("n,330", "13,330"),
])
def test_character_confusion_edit_model(current, suggested):
    assert ocr_review.is_confusion_edit(current, suggested) is True


def test_korean_jamo_distance_and_admin_vocabulary():
    assert ocr_review.hangul_jamo_distance("정호", "정보") == 1
    assert ocr_review.hangul_jamo_distance("다론", "다른") == 1
    assert ocr_review.hangul_jamo_distance("행정안진부", "행정안전부") == 1
    assert ocr_review.hangul_jamo_distance("보조금", "신청서") >= 5

    for good in ("정보", "다른", "행정안전부", "보조금을", "확률이", "종류의", "연장자들은"):
        assert ocr_review.is_korean_admin_word(good) is True, good
    for bad in ("정호", "다론", "행정안진부", "총류의", "학률이", "만몸"):
        assert ocr_review.is_korean_admin_word(bad) is False, bad


def test_evaluate_disagree_auto_accept_vs_human_review():
    # High-confidence, token-aligned, plausible improvements -> auto_acceptable=True
    auto_wins = [
        ("HolHnger", "Hollinger", 0.999, 0.99),
        ("(THRUI", "(THRU)", 0.995, 0.98),
        ("NUMBCRI", "NUMBER)", 0.981, 0.94),
        ("12.100", "12,100", 0.994, 0.96),
        ("statio??.", "Station,", 0.999, 0.98),
        (":4S163", "TIPS", 0.999, 0.99),
        ("위한):", "위한", 0.996, 0.98),
        ("정호", "정보", 0.944, 0.91),
        ("다론", "다른", 0.999, 0.99),
        ("행정안진부", "행정안전부", 0.96, 0.94),
        ("ITA991{88)-1,", "ITA991(88)-1,", 0.998, 0.99),
        ("|En", "En", 0.980, 0.95),
        ("REPORTS>^", "REPORTS", 0.965, 0.92),
        ("compaiiy", "company", 0.993, 0.96),
        ("ClassiflcaJlon", "Classification", 0.957, 0.90),
        ("-H&i?iltnn", "Hampton,", 0.999, 0.99),
    ]
    for cur, sug, conf, mc in auto_wins:
        action, auto = ocr_review.evaluate_disagree_suggestion(cur, sug, conf=conf, min_char_conf=mc, one_to_one=True)
        assert (action, auto) == ("keep", True), (cur, sug)

    # Uncertain / ambiguous edits -> kept for human review (auto_acceptable=False), NOT dropped
    human_review = [
        ("ILLINOiS", "ILLiNUiS", 0.952, 0.92, True),      # both flawed (truth is ILLINOIS) -> human review, never auto
        ("Ete", "De", 0.999, 0.99, True),                 # current is structurally plausible Latin word -> human review
        ("rect^ipts.", "recsipts.", 0.999, 0.99, True),   # suggested itself is implausible
        ("종류의", "총류의", 0.96, 0.92, True),            # current is already known Korean word
        ("Ingot", "ingot", 0.98, 0.96, True),             # pure case flip on clean Latin word
        ("billet^", "billets", 0.991, 0.98, True),        # footnote caret -> letter
        ("r", "C", 0.64, 0.64, True),                     # low confidence
        ("ct^l", "991[85)-2", 0.97, 0.95, False),         # merged neighbors, non-1-to-1
        ("HolHnger", "Hollinger", 0.99, 0.70, True),      # low min_char_conf
        ("HolHnger", "Hollinger", 0.99, 0.99, False),     # not 1-to-1 aligned
    ]
    for cur, sug, conf, mc, oto in human_review:
        action, auto = ocr_review.evaluate_disagree_suggestion(cur, sug, conf=conf, min_char_conf=mc, one_to_one=oto)
        assert (action, auto) == ("keep", False), (cur, sug)

    # Neighbor-merged explosion on punctuation is dropped outright
    assert ocr_review.evaluate_disagree_suggestion(
        ".", "않습니다.있습니다.", conf=0.98, min_char_conf=0.95, one_to_one=False,
    ) == ("drop", False)


def test_token_level_alignment_never_merges_neighbors_or_adjacent_lines():
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=200)
        layer = [
            ocr_review.WordBox("ct^l", [100, 10, 126, 20], 0),
            ocr_review.WordBox("(\"i^syz", [130, 10, 182, 20], 1),
            ocr_review.WordBox(".", [190, 40, 193, 44], 2),
            ocr_review.WordBox("NUMBCRI", [100, 70, 140, 80], 3),
            ocr_review.WordBox("LineOne", [100, 100, 145, 110], 4),
            ocr_review.WordBox("LineTwo", [100, 111, 145, 121], 5),
        ]
        reocr = [
            ocr_review.WordBox("991[85)-2", [100, 10, 182, 20], 0, conf=0.97),
            ocr_review.WordBox("않습니다.있습니다.", [140, 38, 220, 50], 1, conf=0.98),
            ocr_review.WordBox("NUMBER)", [100, 70, 141, 80], 2, conf=0.98),
            ocr_review.WordBox("LineOne", [100, 100, 145, 110], 3, conf=0.99),
            ocr_review.WordBox("LineTwo", [100, 111, 145, 121], 4, conf=0.99),
        ]
        l2r, _, split_agreed, one_to_one = ocr_review._align_words(layer, reocr, page)

        # Merged re-OCR token spanning two layer words must NOT be 1-to-1 for either.
        assert 0 not in one_to_one and 1 not in one_to_one
        # Tiny period overlapping a wide merged re-OCR token is not 1-to-1.
        assert 2 not in one_to_one
        # Clean 1-to-1 token match IS marked 1-to-1.
        assert 3 in one_to_one and l2r[3] == [2]
        # Adjacent tightly-leaded lines stay strictly separate and agree 1-to-1.
        assert 4 in one_to_one and 5 in one_to_one
        assert 4 in split_agreed and 5 in split_agreed
        assert l2r[4] == [3] and l2r[5] == [4]


def test_fit_word_to_ink_clamps_tightly_leaded_lines_and_box_mismatch_gate(tmp_path, monkeypatch):
    pdf = tmp_path / "tight_lines.pdf"

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        # Three tightly-leaded lines (only ~6 px vertical gap at 200 dpi)
        _put_tokens(d, 160, 180, ["gyppy", "baseline", "upper"], f_ser, words)
        _put_tokens(d, 160, 214, ["middle", "shifted", "bloated"], f_ser, words)
        _put_tokens(d, 160, 248, ["lower", "tightly", "spaced"], f_ser, words)
        return {"words": words}

    probe = _make_scan_pdf(tmp_path / "tight_probe.pdf", draw, layer_words=[])
    gt = {w["text"]: w["bbox"] for w in probe["words"]}

    # Craft layer:
    # - "middle": exact box (must NOT bleed into upper/lower lines -> no box_mismatch!)
    # - "shifted": minor 3.5 pt downward baseline shift (typical 3rd-party OCR -> human review, auto=False)
    # - "bloated": hugely bloated box around its ink (clean shrink -> auto_acceptable=True)
    b_sh = gt["shifted"]
    b_bl = gt["bloated"]
    layer = []
    for w in probe["words"]:
        if w["text"] == "shifted":
            layer.append(([b_sh[0], b_sh[1] + 3.5, b_sh[2], b_sh[3] + 3.5], "shifted"))
        elif w["text"] == "bloated":
            layer.append(([b_bl[0] - 8.0, b_bl[1] - 4.0, b_bl[2] + 38.0, b_bl[3] + 5.0], "bloated"))
        else:
            layer.append((w["bbox"], w["text"]))
    _make_scan_pdf(pdf, draw, layer_words=layer)

    monkeypatch.setattr(
        ocr,
        "page_words",
        lambda page, dpi=200: [(*w["bbox"], w["text"], 0, i, 0, 0.98, 0.96) for i, w in enumerate(probe["words"])],
    )

    rep = ocr_review.scan(pdf)
    by_cur = {it["current"]: it for it in rep["items"]}
    # Tightly-leaded clean word must not falsely trigger box_mismatch
    assert "middle" not in by_cur
    # Bloated box cleanly shrinking onto confirmed ink IS auto_acceptable
    assert "bloated" in by_cur
    assert by_cur["bloated"]["reason"] == ocr_review.REASON_BOX_MISMATCH
    assert by_cur["bloated"]["auto_acceptable"] is True
    # Minor baseline shift stays in human review (not auto-accepted)
    if "shifted" in by_cur:
        assert by_cur["shifted"]["auto_acceptable"] is False


def test_missing_text_calibration_vertical_mixed_and_glued_hangul(tmp_path, monkeypatch):
    # Direct rule unit checks
    h_box = pymupdf.Rect(50, 50, 110, 66)
    v_box = pymupdf.Rect(10, 100, 24, 150)  # rotated spine (h/w > 3.5)

    assert ocr_review.evaluate_missing_text_suggestion("연장자들은", h_box, h_box, conf=0.999, min_char_conf=0.99, internal_gap_ratio=0.18) == ("keep", True)
    assert ocr_review.evaluate_missing_text_suggestion("VSVN", v_box, v_box, conf=0.98, min_char_conf=0.95) == ("keep", False)
    assert ocr_review.evaluate_missing_text_suggestion("WI", pymupdf.Rect(18, 212, 31, 231), pymupdf.Rect(18, 212, 31, 231), conf=0.98, min_char_conf=0.97) == ("keep", False)
    assert ocr_review.evaluate_missing_text_suggestion("KOREAN자선단체", h_box, h_box, conf=0.99, min_char_conf=0.98) == ("keep", False)
    assert ocr_review.evaluate_missing_text_suggestion("1364.163", h_box, h_box, conf=0.994, min_char_conf=0.99) == ("keep", False)
    assert ocr_review.evaluate_missing_text_suggestion("^^_3", h_box, h_box, conf=0.52, min_char_conf=0.50) == ("drop", False)
    assert ocr_review.evaluate_missing_text_suggestion("**_3", h_box, h_box, conf=0.52, min_char_conf=0.50) == ("keep", False)
    assert ocr_review.evaluate_missing_text_suggestion(".sçp", h_box, h_box, conf=0.52, min_char_conf=0.50) == ("keep", False)
    # Spaceless Hangul spanning a wide visual word space -> human review; letterspaced Latin header -> still auto
    assert ocr_review.evaluate_missing_text_suggestion("집수리", h_box, h_box, conf=0.999, min_char_conf=0.99, internal_gap_ratio=0.39) == ("keep", False)
    assert ocr_review.evaluate_missing_text_suggestion("NASA", h_box, h_box, conf=0.995, min_char_conf=0.99, internal_gap_ratio=0.42) == ("keep", True)

    # End-to-end synthetic crop check for `_internal_ink_gap_ratio` in `scan()`:
    # Render "집   수리" (wide space) and "보조금" (tight single word), omit both from layer,
    # and have fake OCR return spaceless "집수리" and "보조금" at conf=0.999.
    pdf = tmp_path / "glued_hangul.pdf"

    def draw(d, f_ser, f_san, W, H, dpi):
        words: list[dict] = []
        _put_tokens(d, 160, 180, ["안내문"], f_san, words)
        # Render "집" and "수리" with a clear word space (~0.55 * char height)
        b1 = draw_box_1 = d.textbbox((160, 280), "집", font=f_san)
        d.text((160, 280), "집", font=f_san, fill=20)
        gap_px = round((b1[3] - b1[1]) * 0.55)
        b2 = d.textbbox((b1[2] + gap_px, 280), "수리", font=f_san)
        d.text((b1[2] + gap_px, 280), "수리", font=f_san, fill=20)
        words.append({"text": "집수리", "bbox_px": [float(b1[0]), float(min(b1[1], b2[1])), float(b2[2]), float(max(b1[3], b2[3]))]})
        _put_tokens(d, 160, 380, ["보조금"], f_san, words)
        return {"words": words}

    probe = _make_scan_pdf(tmp_path / "glued_probe.pdf", draw, layer_words=[])
    gt = {w["text"]: w["bbox"] for w in probe["words"]}
    # Layer contains only "안내문"; both "집수리" and "보조금" are missing_text.
    _make_scan_pdf(pdf, draw, layer_words=[(gt["안내문"], "안내문")])

    monkeypatch.setattr(
        ocr,
        "page_words",
        lambda page, dpi=200: [(*w["bbox"], w["text"], 0, i, 0, 0.999, 0.995) for i, w in enumerate(probe["words"])],
    )
    rep = ocr_review.scan(pdf)
    missing = {it["suggested"]: it for it in rep["items"] if it["reason"] == ocr_review.REASON_MISSING_TEXT}
    assert "집수리" in missing and missing["집수리"]["auto_acceptable"] is False
    assert "보조금" in missing and missing["보조금"]["auto_acceptable"] is True


def test_minimal_corrections_dict_fallback_uses_calibration():
    # Minimal scan dicts omitting `auto_acceptable` must still respect calibrated rules under accept="high".
    minimal = [
        {"page": 1, "bbox": [10, 10, 50, 20], "reason": ocr_review.REASON_DISAGREE, "current": "ILLINOiS", "suggested": "ILLiNUiS", "confidence": 0.98},
        {"page": 1, "bbox": [10, 30, 50, 40], "reason": ocr_review.REASON_DISAGREE, "current": "NUMBCRI", "suggested": "NUMBER)", "confidence": 0.98},
        {"page": 1, "bbox": [10, 50, 50, 60], "reason": ocr_review.REASON_MISSING_TEXT, "current": "", "suggested": "KOREAN자선단체", "confidence": 0.99},
        {"page": 1, "bbox": [10, 70, 50, 80], "reason": ocr_review.REASON_MISSING_TEXT, "current": "", "suggested": "연장자들은", "confidence": 0.99},
        {"page": 1, "bbox": [10, 90, 50, 100], "reason": ocr_review.REASON_BOX_MISMATCH, "current": "of", "suggested": "of", "confidence": 0.55, "ink_bbox": [10, 89, 50, 99]},
    ]
    selected, _ = ocr_review._normalize_corrections_input("dummy.pdf", minimal, accept="high", pages=None, dpi=200)
    picked = {(it["reason"], it["suggested"]) for it in selected}
    assert picked == {
        (ocr_review.REASON_DISAGREE, "NUMBER)"),
        (ocr_review.REASON_MISSING_TEXT, "연장자들은"),
    }
