"""Synthetic blank application form ("장학금 신청서") with ground-truth fields.

Variants: native (vector lines + embedded font, like HWP->PDF), scanned JPEG gray 300 dpi,
scanned CCITT 200 dpi, scanned JPEG gray 300 dpi with an OCR text layer. Each is
also generated with counter-rotated content and /Rotate 90, 180 and 270.

usage: python tools/make_forms.py [outdir]
"""

from __future__ import annotations

import io
import json
import os
import struct
import sys

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

from pdf_patch.fonts import resolve, subset_font
from pdf_patch.overlay import insert_hidden_text, new_stream_object, place_image

A4 = (595.28, 841.89)


def _form_face(font_class: str) -> tuple[str, pymupdf.Font]:
    family = "NanumGothic-Regular" if font_class == "sans" else "NanumMyeongjo-Regular"
    path, _ = resolve(family, font_class)
    # Probe before measuring labels: the PDF and its ground truth must use the same face.
    try:
        subset_font(path, "신청")
    except struct.error:  # Some AppleMyungjo bitmap strikes cannot be read by fontTools.
        return "korea", pymupdf.Font("korea")
    return path, pymupdf.Font(fontfile=path)


def build_native() -> tuple[pymupdf.Document, list[dict]]:
    sans_path, sans = _form_face("sans")
    serif_path, serif = _form_face("serif")
    doc = pymupdf.open()
    page = doc.new_page(width=A4[0], height=A4[1])
    fields: list[dict] = []
    labels = []

    def text(x, y, s, fs=10.5, font="ser"):
        labels.append((x, y, s, fs, font))

    def width(s, fs=10.5, font=serif):
        return font.text_length(s, fontsize=fs)

    title = "2026년도 ○○장학금 신청서"
    text((A4[0] - width(title, 18, sans)) / 2, 90, title, 18, "san")

    x0, x1 = 60.0, 535.0
    cols4 = [x0, 140.0, 300.0, 380.0, x1]
    rh = 30.0
    y = 120.0
    rows = [
        ("4", ["성 명", None, "생년월일", None]),
        ("2", ["주 소", None]),
        ("4", ["연 락 처", None, "이 메 일", None]),
        ("4", ["학교·학과", None, "학 년", None]),
        ("money", ["신청금액", None]),
        ("check", ["구 분", None]),
    ]
    lw = 0.7
    page.draw_rect(pymupdf.Rect(x0, y, x1, y + rh * len(rows)), width=1.2)
    for r, (kind, cells) in enumerate(rows):
        top, bot = y + r * rh, y + (r + 1) * rh
        if r:
            page.draw_line((x0, top), (x1, top), width=lw)
        xs = cols4 if kind == "4" else [x0, cols4[1], x1]
        for cx in xs[1:-1]:
            page.draw_line((cx, top), (cx, bot), width=lw)
        base = top + rh / 2 + 3.8
        for c, label in enumerate(cells):
            cl, cr = xs[c], xs[c + 1]
            if label is not None:
                text(cl + (cr - cl - width(label)) / 2, base, label)
                continue
            if kind == "money":
                text(cl + 8, base, "금")
                text(cr - 8 - width("원"), base, "원")
                fields.append({"kind": "gap", "label": cells[c - 1], "rect": [cl + 8 + width("금") + 2, top + 2, cr - 8 - width("원") - 2, bot - 2]})
            elif kind == "check":
                bx = cl + 12
                for opt in ("신규", "계속"):
                    page.draw_rect(pymupdf.Rect(bx, top + 10, bx + 10, top + 20), width=0.7)
                    fields.append({"kind": "checkbox", "label": opt, "rect": [bx, top + 10, bx + 10, top + 20]})
                    text(bx + 14, base, opt)
                    bx += 14 + width(opt) + 30
            else:
                fields.append({"kind": "cell", "label": cells[c - 1].replace(" ", ""), "rect": [cl, top, cr, bot]})
    y += rh * len(rows) + 50
    s = "위와 같이 장학금을 신청합니다."
    text((A4[0] - width(s)) / 2, y, s)
    y += 40
    # date line with gaps:  2026년    월    일
    parts = [("2026년", 30), ("월", 30), ("일", 0)]
    total = sum(width(p) + g for p, g in parts)
    x = (A4[0] - total) / 2
    for i, (p, g) in enumerate(parts):
        text(x, y, p)
        x += width(p)
        if g:
            fields.append({"kind": "gap", "label": ["월", "일"][i], "rect": [x + 2, y - 11, x + g - 2, y + 3]})
            x += g
    y += 40
    lab = "신청인 :"
    text(330, y, lab)
    ux0 = 330 + width(lab) + 6
    page.draw_line((ux0, y + 3), (ux0 + 120, y + 3), width=0.7)
    fields.append({"kind": "underline", "label": "신청인", "rect": [ux0, y - 13, ux0 + 120, y + 3]})
    text(ux0 + 126, y, "(서명 또는 인)")
    y += 60
    s = "○○장학재단 이사장 귀하"
    text((A4[0] - width(s, 13, sans)) / 2, y, s, 13, "san")
    for name, path in (("ser", serif_path), ("san", sans_path)):
        chars = "".join(s for _, _, s, _, face in labels if face == name)
        page.insert_font(fontname=name, fontbuffer=subset_font(path, chars).buffer)
    for x, y, s, fs, face in labels:
        page.insert_text((x, y), s, fontname=face, fontsize=fs)
    for i, f in enumerate(fields):
        f["id"] = f"p1-f{i + 1:02d}"
        f["page"] = 1
    return doc, fields


def degrade(gray: np.ndarray, *, seed: int, skew: float, blur: float, noise: float) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = 1.0 - gray.astype(np.float32) / 255.0  # ink coverage
    im = Image.fromarray((a * 255).astype(np.uint8))
    if skew:
        im = im.rotate(skew, resample=Image.BICUBIC, fillcolor=0)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im, np.float32) / 255.0
    H, W = a.shape
    low = rng.normal(0, 1, (H // 64 + 2, W // 64 + 2)).astype(np.float32)
    low = np.asarray(Image.fromarray(low).resize((W, H), Image.BICUBIC), np.float32) * 3.0
    img = 242 * (1 - a) + 30 * a + low + rng.normal(0, noise, a.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "L")


def skew_rect(r, deg, W_pt, H_pt):
    th = np.deg2rad(deg)
    cx, cy = W_pt / 2, H_pt / 2
    c, s = np.cos(th), np.sin(th)
    pts = []
    for x, y in ((r[0], r[1]), (r[2], r[1]), (r[0], r[3]), (r[2], r[3])):
        dx, dy = x - cx, y - cy
        pts.append((cx + dx * c + dy * s, cy - dx * s + dy * c))
    xs, ys = zip(*pts)
    return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]


def build_scanned(native: pymupdf.Document, fields: list[dict], *, dpi: int, enc: str, ocr: bool, seed: int, skew: float = 0.2):
    pix = native[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    img = degrade(gray, seed=seed, skew=skew, blur=0.6 * dpi / 300, noise=2.5)
    doc = pymupdf.open()
    page = doc.new_page(width=A4[0], height=A4[1])
    w, h = img.size
    head = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray"
    if enc == "jpeg":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=75)
        x = new_stream_object(doc, head + " /BitsPerComponent 8 >>", buf.getvalue(), filter="/DCTDecode")
    else:
        bw = img.point(lambda v: 255 if v > 150 else 0).convert("1")
        inv = bw.point(lambda v: 0 if v else 255).convert("1")
        tb = io.BytesIO()
        inv.save(tb, "TIFF", compression="group4", tiffinfo={278: h})
        t = Image.open(io.BytesIO(tb.getvalue()))
        off, cnt = t.tag_v2[273][0], t.tag_v2[279][0]
        x = new_stream_object(doc, head + " /BitsPerComponent 1 >>", tb.getvalue()[off:off + cnt],
                              filter="/CCITTFaxDecode", decode_parms=f"<< /K -1 /Columns {w} /Rows {h} >>")
    place_image(doc, page, x, pymupdf.Matrix(A4[0], 0, 0, A4[1], 0, 0))
    if ocr:
        for wd in native[0].get_text("words"):
            insert_hidden_text(page, pymupdf.Rect(skew_rect(wd[:4], skew, *A4)), wd[4])
    truth = [{**f, "rect": skew_rect(f["rect"], skew, *A4)} for f in fields]
    return doc, truth


def rotated_form(src: pymupdf.Document, fields: list[dict], rotation: int) -> tuple[pymupdf.Document, list[dict]]:
    """Keep the displayed form upright and store the truth in unrotated crop coordinates."""
    doc = pymupdf.open()
    w, h = src[0].rect.br
    if rotation in (90, 270):
        w, h = h, w
    page = doc.new_page(width=w, height=h)
    page.show_pdf_page(page.rect, src, 0, rotate=rotation)
    page.set_rotation(rotation)
    truth = [{**f, "rect": [round(v, 2) for v in pymupdf.Rect(f["rect"]) * page.derotation_matrix]} for f in fields]
    return doc, truth


def main(out: str | None = None) -> None:
    if out is None:
        out = sys.argv[1] if len(sys.argv) > 1 else "corpus/forms"
    os.makedirs(out, exist_ok=True)
    native, fields = build_native()
    variants = {"form01-native": (native, fields)}
    variants["form02-scan-jpeg300"] = build_scanned(native, fields, dpi=300, enc="jpeg", ocr=False, seed=7)
    variants["form03-scan-ccitt200"] = build_scanned(native, fields, dpi=200, enc="ccitt", ocr=False, seed=8)
    variants["form04-scan-jpeg300-ocr"] = build_scanned(native, fields, dpi=300, enc="jpeg", ocr=True, seed=9)
    for vid, (src, truth) in list(variants.items()):
        form, kind = vid.split("-", 1)
        for rotation in (90, 180, 270):
            variants[f"{form}-rot{rotation}-{kind}"] = rotated_form(src, truth, rotation)
    for vid, (doc, truth) in variants.items():
        doc.set_metadata({"producer": "pdf-patch synthetic form", "creator": vid})
        doc.save(os.path.join(out, f"{vid}.pdf"), garbage=3, deflate=True)
        with open(os.path.join(out, f"{vid}.fields.json"), "w", encoding="utf-8") as f:
            json.dump(truth, f, ensure_ascii=False, indent=1)
        print("wrote", vid, len(truth), "fields")
        doc.close()


if __name__ == "__main__":
    main()
