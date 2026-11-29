"""Generate the original 위임장, scan, seal photo and OCR review samples."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import sys

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from pdf_patch.fonts import subset_font

# Isolated Python (-I) omits the script directory from the import path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_review_set import A4, DPI, K, PageCanvas, _degrade_scan, _rot_box_px, _write_ocr_layer

ASSETS = Path(__file__).resolve().parents[1] / "src/pdf_patch/assets"
FONT = ASSETS / "fonts/NanumMyeongjo-Regular.ttf"
GOTHIC = ASSETS / "fonts/NanumGothic-Regular.ttf"


def native_form(path: Path) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page(width=595.2, height=841.92)
        labels = []

        def label(x, y, s, size=12, face="serif"):
            labels.append((x, y, s, size, face))

        label(250, 113, "위 임 장", 26)
        label(64, 172, "위임하는 사람", 13, "sans")
        label(64, 343, "위임받는 사람", 13, "sans")
        for y in (188, 359):
            page.draw_rect((64, y, 531, y + 120), width=1)
            for i, name in enumerate(("성명", "생년월일", "주소")):
                top = y + 40 * i
                if i:
                    page.draw_line((64, top), (531, top), width=0.55)
                label(108.5 - len(name) * 6, top + 25, name)
            page.draw_line((153, y), (153, y + 120), width=0.55)
        label(64, 529, "위임 내용", 13, "sans")
        label(64, 565, "위임인은 위 사람에게 신청 서류의 제출 및 수령을 위임합니다.")
        label(134, 637, "작성일")
        label(240, 637, "년")
        label(295, 637, "월")
        label(349, 637, "일")
        label(216, 702, "위임인")
        page.draw_line((255, 706), (405, 706), width=.55)
        label(412, 702, "(서명 또는 인)")
        label(64, 780, "작성 연습용 견본", 9, "sans")
        for face, file in (("serif", FONT), ("sans", GOTHIC)):
            chars = "".join(s for _, _, s, _, f in labels if f == face)
            page.insert_font(fontname=face, fontbuffer=subset_font(str(file), chars).buffer)
        for x, y, s, size, face in labels:
            page.insert_text((x, y), s, fontname=face, fontsize=size)
        doc.save(path, deflate=True)


def scan_form(src: Path, dst: Path) -> None:
    with pymupdf.open(src) as doc:
        pix = doc[0].get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
        gray = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width)
        h, w = gray.shape
        skew = cv2.getRotationMatrix2D((w / 2, h / 2), 0.22, 1)
        gray = cv2.warpAffine(gray, skew, (w, h), borderValue=255)
        rng = np.random.default_rng(20261129)
        shade = cv2.resize(rng.uniform(-2, 2, (14, 10)).astype("float32"), (w, h),
                           interpolation=cv2.INTER_CUBIC)
        scan = 25 + gray * np.float32(0.86) + shade + rng.normal(0, 1.7, gray.shape)
        # A warm, RGB paper scan also demonstrates coloured ink in the raster path.
        rgb = np.uint8(np.clip(scan[:, :, None] + np.array([2, 0, -3]), 0, 255))
        jpg = io.BytesIO()
        Image.fromarray(rgb).save(jpg, "JPEG", quality=74, dpi=(300, 300))
        with pymupdf.open() as scanned:
            page = scanned.new_page(width=doc[0].rect.width, height=doc[0].rect.height)
            page.insert_image(page.rect, stream=jpg.getvalue(), keep_proportion=False)
            scanned.save(dst)


def stamp_photo(dst: Path) -> None:
    w, h = 480, 340
    mask = Image.new("L", (w, h))
    draw = ImageDraw.Draw(mask)
    draw.ellipse((135, 65, 345, 275), outline=255, width=8)
    draw.text((240, 164), "견본", font=ImageFont.truetype(str(FONT), 83), fill=255, anchor="mm")
    alpha = np.asarray(mask.rotate(-4.5, Image.Resampling.BICUBIC), np.float32)[:, :, None] / 255
    y, x = np.mgrid[:h, :w]
    shadow = 23 * x / w + 21 * (1 - y / h) ** 2
    paper = np.array([251, 247, 238]) - shadow[:, :, None]
    rng = np.random.default_rng(9751)
    alpha *= rng.uniform(.80, 1., (h, w, 1))
    rgb = paper * (1 - alpha) + np.array([161, 31, 44]) * alpha + rng.normal(0, 1.4, (h, w, 1))
    Image.fromarray(rgb.clip(0, 255).astype("uint8")).save(dst, quality=88)


def review_scan(dst: Path) -> None:
    """Print a fictional notice, then distort only its invisible OCR transcription."""
    cv = PageCanvas(DPI)
    title = ImageFont.truetype(str(GOTHIC), 96)
    subhead = ImageFont.truetype(str(GOTHIC), 58)
    body = ImageFont.truetype(str(FONT), 52)
    small = ImageFont.truetype(str(GOTHIC), 42)
    left, right = 215, cv.W - 215
    cv.put_line(left, 175, "가람기록관", subhead)
    cv.put_right(right, 188, "문서번호 열람지원팀-17", small)
    cv.draw.line((left, 275, right, 275), fill=255, width=6)
    cv.put_line(left, 342, "기록 열람 수수료 안내", title)
    cv.put_line(left, 515, "시행일   2026년 4월 1일", body)
    cv.put_line(left, 627, "수신   기록 열람 신청인", body)
    cv.draw.line((left, 754, right, 754), fill=255, width=3)
    cv.put_line(left, 855, "제1조 (목적)", subhead)
    cv.put_line(left, 970, "기록관은 소장 기록의 열람 절차와 수수료를 다음과 같이 정한다.", body)
    cv.put_line(left, 1090, "신청 기간 중에는 방문 또는 우편으로 접수할 수 있다.", body)

    # A producer read the right column first. The ink still reads left to right.
    for x, heading, lines in (
        (1310, "나. 수령 방법", ("접수증을 지참한다.", "열람실에서 사본을 받는다.")),
        (left, "가. 신청 방법", ("열람신청서를 작성한다.", "접수 창구에 제출한다.")),
    ):
        cv.put_line(x, 1340, heading, subhead)
        for y, line in zip((1460, 1570), lines):
            cv.put_line(x, y, line, body)

    cv.put_line(left, 1850, "별표 1. 수수료 기준", subhead)
    cv.draw_table([left, 995, 1540, right], 1990, 165,
                  [["항목", "기준", "금액"], ["원본 열람", "1회", "무료"],
                   ["사본 발급", "1부", "10,000원"]], small, body, right_align_cols={2})
    cv.put_line(left, 2590, "사본 발급 비용은 수령할 때 납부한다.", body)
    cv.draw.line((left, 3080, right, 3080), fill=255, width=3)
    cv.put_line(left, 3120, "OCR 오류 견본 · 검수 연습용 가상 공문", small)
    cv.put_right(right, 3120, "1 / 1", small)

    skew = 0.12
    scan = _degrade_scan(cv.ink, seed=4701, skew=skew, blur=0.6, noise=1.0)
    jpeg = io.BytesIO()
    scan.save(jpeg, "JPEG", quality=70, dpi=(DPI, DPI))
    substitutions = {"제1조": "제l조", "2026년": "2O26년", "10,000원": "1O,000원"}
    offsets = {"시행일": (24, 15), "접수증을": (-24, 19), "납부한다.": (18, -17)}
    words = []
    for item in cv.words:
        token = item["text"]
        rect = pymupdf.Rect(_rot_box_px(item["bbox_px"], cv.W, cv.H, skew))
        if token == "기간" and words[-1][-1] == "신청":
            merged = pymupdf.Rect(words.pop()[:4]) | rect
            words.append((*merged, "신청기간"))
        elif token == "열람신청서를":
            split = rect.x0 + rect.width * 2 / len(token)
            words.extend([(rect.x0, rect.y0, split - 1, rect.y1, "열람"),
                          (split + 1, rect.y0, rect.x1, rect.y1, "신청서를")])
        else:
            dx, dy = offsets.get(token, (0, 0))
            words.append((*(rect + (dx, dy, dx, dy)), substitutions.get(token, token)))
    with pymupdf.open() as doc:
        page = doc.new_page(width=A4[0], height=A4[1])
        page.insert_image(page.rect, stream=jpeg.getvalue(), keep_proportion=False)
        _write_ocr_layer(page, [(x0 * K, y0 * K, x1 * K, y1 * K, s) for x0, y0, x1, y1, s in words])
        doc.set_metadata({"title": "OCR 오류 견본", "creator": "pdf-patch"})
        doc.save(dst, deflate=True, garbage=4, no_new_id=True)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    native_form(out / "mandate.pdf")
    scan_form(out / "mandate.pdf", out / "mandate-scan.pdf")
    stamp_photo(out / "sample-seal.jpg")
    review_scan(out / "ocr-review.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=ASSETS / "samples")
    main(parser.parse_args().out)
