"""Generate synthetic scanned PDFs (with ground truth) covering the structures seen in
real scans: JPEG gray/colour, CCITT, stencil masks, Flate, /Rotate, rotated image
matrix, strips, text-under-image OCR, born-digital, mixed, MRC.

usage: python tools/make_synthetic.py [outdir]
"""

from __future__ import annotations

import io
import json
import os
import struct
import sys

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from pdf_patch.fonts import resolve, subset_font
from pdf_patch.overlay import insert_hidden_text, new_stream_object, place_image

A4 = (595.28, 841.89)

HEADER = "○○시 공고 제2025-1234호"
TITLE = "2025년도 도시계획시설 사업 실시계획 인가 고시"
BODY = [
    "1. 사업명: 2025년 중앙로 도로 확장공사",
    "2. 사업기간: 2025. 3. 14. ~ 2026. 12. 31.",
    "3. 총사업비: 금 12,345,000,000원",
    "4. 사업면적: 45,678.9㎡ (연장 1,250m)",
    "5. 문의: 도시계획과 051-123-4567",
]
TABLE = [
    ["구분", "수량", "단가", "금액"],
    ["토공", "1,200", "35,000", "42,000,000"],
    ["포장", "860", "128,500", "110,510,000"],
    ["배수", "47", "2,310,000", "108,570,000"],
    ["합계", "", "", "261,080,000"],
]
FOOTER = ["2025. 11. 28.", "○ ○ 시 장"]


def layout(dpi: int):
    """Draw the document as ink coverage (0..255) and return word boxes in pixels."""
    W, H = round(A4[0] / 72 * dpi), round(A4[1] / 72 * dpi)
    s = dpi / 300
    ink = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(ink)
    sans, _ = resolve("", "sans")
    serif, _ = resolve("", "serif")
    f_head = ImageFont.truetype(sans, int(40 * s))
    title_face = 1 if sans.lower().endswith(".ttc") else 0
    try:
        f_title = ImageFont.truetype(sans, int(62 * s), index=title_face)
    except OSError:  # Some collections have only face zero.
        f_title = ImageFont.truetype(sans, int(62 * s))
    f_body = ImageFont.truetype(serif, int(46 * s))
    words: list[dict] = []
    lines_px: list[tuple] = []

    def put(x, y, text, font):
        for i, wd in enumerate(text.split(" ")):
            if not wd:
                x += font.getlength(" ")
                continue
            bb = d.textbbox((x, y), wd, font=font)
            d.text((x, y), wd, font=font, fill=255)
            words.append({"text": wd, "bbox_px": [bb[0], bb[1], bb[2], bb[3]]})
            x += font.getlength(wd + " ")

    y = int(260 * s)
    put(int(200 * s), y, HEADER, f_head)
    y += int(150 * s)
    tw = f_title.getlength(TITLE)
    put(int((W - tw) / 2), y, TITLE, f_title)
    y += int(170 * s)
    for line in BODY:
        put(int(220 * s), y, line, f_body)
        y += int(95 * s)
    # table with ruled lines and right-aligned numbers
    y += int(60 * s)
    cols = [int(220 * s), int(620 * s), int(1020 * s), int(1520 * s), int(2260 * s)]
    rh = int(90 * s)
    lw = max(2, int(3 * s))
    for r in range(len(TABLE) + 1):
        yy = y + r * rh
        d.line([(cols[0], yy), (cols[-1], yy)], fill=255, width=lw)
        lines_px.append(("h", cols[0], yy, cols[-1], yy))
    for c in cols:
        d.line([(c, y), (c, y + len(TABLE) * rh)], fill=255, width=lw)
        lines_px.append(("v", c, y, c, y + len(TABLE) * rh))
    for r, row in enumerate(TABLE):
        for c, cell in enumerate(row):
            if not cell:
                continue
            ty = y + r * rh + int(18 * s)
            if c == 0 or r == 0:
                tx = cols[c] + int(30 * s)
            else:  # right aligned numbers
                tx = cols[c + 1] - int(30 * s) - f_body.getlength(cell)
            put(int(tx), ty, cell, f_body)
    y += len(TABLE) * rh + int(260 * s)
    for line in FOOTER:
        tw = f_body.getlength(line)
        put(int((W - tw) / 2), y, line, f_body)
        y += int(110 * s)
    return ink, words, lines_px, (W, H)


def _rotate_boxes(words, W, H, deg):
    if not deg:
        return words
    th = np.deg2rad(deg)
    cx, cy = W / 2, H / 2
    c, s_ = np.cos(th), np.sin(th)
    out = []
    for w in words:
        x0, y0, x1, y1 = w["bbox_px"]
        pts = []
        for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            dx, dy = x - cx, y - cy
            # PIL rotate(deg) turns the image counter-clockwise on screen
            pts.append((cx + dx * c + dy * s_, cy - dx * s_ + dy * c))
        xs, ys = zip(*pts)
        out.append({**w, "bbox_px": [min(xs), min(ys), max(xs), max(ys)]})
    return out


def scan(ink: Image.Image, *, mode: str, seed: int, skew: float = 0.15, blur: float = 0.7, noise: float = 2.5):
    rng = np.random.default_rng(seed)
    if skew:
        ink = ink.rotate(skew, resample=Image.BICUBIC, fillcolor=0)
    if blur:
        ink = ink.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(ink, np.float32) / 255.0
    H, W = a.shape
    low = rng.normal(0, 1, (H // 64 + 2, W // 64 + 2)).astype(np.float32)
    low = np.asarray(Image.fromarray(low).resize((W, H), Image.BICUBIC), np.float32) * 3.0
    if mode == "rgb":
        paper = np.array([247, 243, 230], np.float32)
        inkc = np.array([30, 34, 62], np.float32)
        img = paper[None, None, :] * (1 - a[..., None]) + inkc[None, None, :] * a[..., None] + low[..., None]
        img += rng.normal(0, noise, img.shape)
        return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    img = 243 * (1 - a) + 28 * a + low + rng.normal(0, noise, a.shape)
    g = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "L")
    if mode == "bw":
        return g.point(lambda v: 255 if v > 150 else 0).convert("1")
    return g


def xobject(doc, im: Image.Image, enc: str, q: int = 75) -> int:
    w, h = im.size
    head = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h}"
    cs = "/DeviceRGB" if im.mode == "RGB" else "/DeviceGray"
    if enc == "jpeg":
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q, subsampling=2 if im.mode == "RGB" else 0)
        return new_stream_object(doc, f"{head} /ColorSpace {cs} /BitsPerComponent 8 >>", buf.getvalue(), filter="/DCTDecode")
    if enc == "flate":
        return new_stream_object(doc, f"{head} /ColorSpace {cs} /BitsPerComponent 8 >>", np.asarray(im).tobytes(), compress=True)
    if enc == "ccitt":
        # G4 codes black runs as 1-bits; PIL '1' has ink = 0, so invert before encoding.
        inv = im.point(lambda v: 0 if v else 255).convert("1")
        tb = io.BytesIO()
        inv.save(tb, "TIFF", compression="group4", tiffinfo={278: h})
        t = Image.open(io.BytesIO(tb.getvalue()))
        off, cnt = t.tag_v2[273][0], t.tag_v2[279][0]
        return new_stream_object(doc, f"{head} /ColorSpace /DeviceGray /BitsPerComponent 1 >>", tb.getvalue()[off:off + cnt],
                                 filter="/CCITTFaxDecode", decode_parms=f"<< /K -1 /Columns {w} /Rows {h} >>")
    if enc == "imagemask":  # stencil: 0-bits paint (ink)
        bits = (np.asarray(im.convert("L")) >= 128).astype(np.uint8)
        return new_stream_object(doc, f"{head} /ImageMask true /BitsPerComponent 1 >>", np.packbits(bits, axis=1).tobytes(), compress=True)
    raise ValueError(enc)


def check_decode(doc, xref: int, im: Image.Image) -> int:
    """Max abs difference between what MuPDF decodes and the source image."""
    pm = pymupdf.Pixmap(doc, xref)
    samples = np.frombuffer(pm.samples, np.uint8)
    if pm.alpha and pm.n == 1:  # stencil mask: alpha = paint coverage
        got = 255 - samples.reshape(pm.height, pm.width).astype(int)
    else:
        got = samples.reshape(pm.height, pm.width, pm.n).astype(int).squeeze()
    ref = np.asarray(im.convert("L") if im.mode == "1" else im).astype(int)
    return int(np.abs(got - ref).max())


def checked_xobject(doc, im: Image.Image, enc: str, q: int = 75) -> int:
    x = xobject(doc, im, enc, q)
    err = check_decode(doc, x, im)
    if err > (60 if enc == "jpeg" else 0):  # lossy JPEG vs garbage (~255)
        raise RuntimeError(f"{enc} image decodes wrongly (max diff {err})")
    return x


VARIANTS = {
    "syn01-jpeg-gray-ocr": dict(mode="gray", enc="jpeg", ocr="hidden"),
    "syn02-jpeg-gray-noocr": dict(mode="gray", enc="jpeg"),
    "syn03-jpeg-color-ocr": dict(mode="rgb", enc="jpeg", q=80, ocr="hidden"),
    "syn04-ccitt-ocr": dict(mode="bw", enc="ccitt", ocr="hidden"),
    "syn05-mask-noocr": dict(mode="bw", enc="imagemask"),
    "syn06-flate-gray-noocr": dict(mode="gray", enc="flate"),
    "syn07-rotate90-noocr": dict(mode="gray", enc="jpeg", layout="rotate_flag"),
    "syn08-rotmatrix-ocr": dict(mode="gray", enc="jpeg", ocr="hidden", layout="rot_matrix"),
    "syn09-strips-ocr": dict(mode="gray", enc="jpeg", ocr="hidden", layout="strips"),
    "syn10-under-image-ocr": dict(mode="gray", enc="jpeg", ocr="under"),
    "syn11-native": dict(layout="native"),
    "syn12-jpeg-200dpi-ocr": dict(mode="gray", enc="jpeg", q=70, ocr="hidden", dpi=200),
    "syn13-mixed": dict(mode="gray", enc="jpeg", stamp=True),
    "syn14-mrc": dict(layout="mrc", ocr="hidden"),
}


def build(vid: str, spec: dict, outdir: str, seed: int) -> None:
    dpi = spec.get("dpi", 300)
    ink, words, lines_px, (W, H) = layout(dpi)
    k = 72 / dpi
    lay = spec.get("layout", "plain")
    with pymupdf.open() as doc:
        skew = 0.0 if lay in ("native",) else 0.15
        words = _rotate_boxes(words, W, H, skew)
        truth_words = [{"text": w["text"], "bbox": [round(v * k, 3) for v in w["bbox_px"]]} for w in words]

        if lay == "native":
            page = doc.new_page(width=A4[0], height=A4[1])
            # Keep the regular face when multiple weights match the family name.
            native_font, _ = resolve("Noto Serif KR Reg", "serif")
            text = "".join(w["text"] for w in truth_words)
            try:
                face = subset_font(native_font, text)
            except struct.error:  # An installed font may have unreadable bitmap strikes.
                face = subset_font("korea", text)
            page.insert_font(fontname="nsk", fontbuffer=face.buffer)
            for w in truth_words:
                r = pymupdf.Rect(w["bbox"])
                page.insert_text((r.x0, r.y1 - r.height * 0.16), w["text"], fontname="nsk", fontsize=r.height * 1.05)
            for _, x0, y0, x1, y1 in lines_px:
                page.draw_line((x0 * k, y0 * k), (x1 * k, y1 * k), width=3 * k)
        elif lay == "mrc":
            page = doc.new_page(width=A4[0], height=A4[1])
            rgb = scan(ink, mode="rgb", seed=seed, skew=skew)
            bg = Image.fromarray(np.full((H, W, 3), (247, 243, 230), np.uint8), "RGB").resize((W // 3, H // 3))
            bgx = checked_xobject(doc,bg.filter(ImageFilter.GaussianBlur(2)), "jpeg", q=50)
            fg = rgb.convert("L").point(lambda v: 255 if v > 150 else 0).convert("1")
            fgx = checked_xobject(doc,fg, "imagemask")
            full = pymupdf.Matrix(A4[0], 0, 0, A4[1], 0, 0)
            place_image(doc, page, bgx, full)
            place_image(doc, page, fgx, full)
        else:
            img = scan(ink, mode=spec["mode"], seed=seed, skew=skew)
            if lay == "rotate_flag":
                page = doc.new_page(width=A4[1], height=A4[0])
                rot = img.transpose(Image.ROTATE_90)  # doc top now on the left
                place_image(doc, page, checked_xobject(doc,rot, spec["enc"], spec.get("q", 75)), pymupdf.Matrix(A4[1], 0, 0, A4[0], 0, 0))
                page.set_rotation(90)
                # unrotated page space: doc point (X, Y) -> (Y, A4w - X)
                truth_words = [{"text": w["text"], "bbox": [w["bbox"][1], A4[0] - w["bbox"][2], w["bbox"][3], A4[0] - w["bbox"][0]]} for w in truth_words]
            elif lay == "rot_matrix":
                page = doc.new_page(width=A4[0], height=A4[1])
                rot = img.transpose(Image.ROTATE_90)
                place_image(doc, page, checked_xobject(doc,rot, spec["enc"], spec.get("q", 75)), pymupdf.Matrix(0, A4[1], -A4[0], 0, A4[0], 0))
            elif lay == "strips":
                page = doc.new_page(width=A4[0], height=A4[1])
                n = 4
                edges = [round(H * i / n) for i in range(n + 1)]
                for i in range(n):
                    strip = img.crop((0, edges[i], W, edges[i + 1]))
                    m = pymupdf.Matrix(A4[0], 0, 0, A4[1] * (edges[i + 1] - edges[i]) / H, 0, A4[1] * edges[i] / H)
                    place_image(doc, page, checked_xobject(doc,strip, spec["enc"], spec.get("q", 75)), m)
            else:
                page = doc.new_page(width=A4[0], height=A4[1])
                if spec.get("ocr") == "under":
                    for w in truth_words:
                        insert_hidden_text(page, pymupdf.Rect(w["bbox"]), w["text"], render_mode=0)
                place_image(doc, page, checked_xobject(doc,img, spec["enc"], spec.get("q", 75)), pymupdf.Matrix(A4[0], 0, 0, A4[1], 0, 0))
            if spec.get("stamp"):
                page.insert_text((400, 120), "접수 2025. 11. 28.", fontname="korea", fontsize=11, color=(0.1, 0.1, 0.5))
        if spec.get("ocr") == "hidden" and lay not in ("rotate_flag",):
            for w in truth_words:
                insert_hidden_text(page, pymupdf.Rect(w["bbox"]), w["text"])
        doc.set_metadata({"producer": "pdf-patch synthetic", "creator": vid})
        path = os.path.join(outdir, f"{vid}.pdf")
        doc.save(path, garbage=3, deflate=True)
    with open(os.path.join(outdir, f"{vid}.truth.json"), "w", encoding="utf-8") as f:
        json.dump({"id": vid, "spec": spec, "dpi": dpi, "pages": [{"words": truth_words}]}, f, ensure_ascii=False, indent=1)


def main() -> None:
    outdir = sys.argv[1] if len(sys.argv) > 1 else "corpus/synthetic"
    os.makedirs(outdir, exist_ok=True)
    for i, (vid, spec) in enumerate(VARIANTS.items()):
        build(vid, spec, outdir, seed=1000 + i)
        print("wrote", vid)


if __name__ == "__main__":
    main()
