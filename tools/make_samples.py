"""Generate the original 위임장 demo, its 300 dpi scan, and a fictional 견본 seal."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from pdf_patch.fonts import subset_font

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


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    native_form(out / "mandate.pdf")
    scan_form(out / "mandate.pdf", out / "mandate-scan.pdf")
    stamp_photo(out / "sample-seal.jpg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=ASSETS / "samples")
    main(parser.parse_args().out)
