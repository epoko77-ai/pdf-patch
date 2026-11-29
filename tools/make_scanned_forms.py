"""Print-and-scan simulations of real born-digital Korean forms (corpus/raw/kr-form-*).

Fields detected on the born-digital page serve as pseudo ground truth for the scanned versions,
so `tools/eval_fields.py corpus/scanned-forms` measures how robust detection is to scanning on
real government layouts.

usage: python -I tools/make_scanned_forms.py [outdir]
"""

from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
import pymupdf
from PIL import Image

from pdf_patch.fields import detect_fields
from pdf_patch.overlay import insert_hidden_text, new_stream_object, place_image

# Isolated Python omits the script's own directory from the module search path.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from make_forms import degrade, skew_rect

FORMS = [f"kr-form-{i:02d}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 16, 20, 21, 22, 23)]


def scan_page(src: pymupdf.Page, *, dpi: int, enc: str, ocr: bool, seed: int, skew: float):
    W, H = src.rect.width, src.rect.height
    pix = src.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    img = degrade(gray, seed=seed, skew=skew, blur=0.6 * dpi / 300, noise=2.5)
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    w, h = img.size
    head = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray"
    if enc == "jpeg":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=75)
        x = new_stream_object(doc, head + " /BitsPerComponent 8 >>", buf.getvalue(), filter="/DCTDecode")
    else:
        inv = img.point(lambda v: 0 if v > 150 else 255).convert("1")
        tb = io.BytesIO()
        inv.save(tb, "TIFF", compression="group4", tiffinfo={278: h})
        t = Image.open(io.BytesIO(tb.getvalue()))
        off, cnt = t.tag_v2[273][0], t.tag_v2[279][0]
        x = new_stream_object(doc, head + " /BitsPerComponent 1 >>", tb.getvalue()[off:off + cnt],
                              filter="/CCITTFaxDecode", decode_parms=f"<< /K -1 /Columns {w} /Rows {h} >>")
    place_image(doc, page, x, pymupdf.Matrix(W, 0, 0, H, 0, 0))
    if ocr:
        for wd in src.get_text("words"):
            insert_hidden_text(page, pymupdf.Rect(skew_rect(wd[:4], skew, W, H)), wd[4])
    return doc


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "corpus/scanned-forms"
    os.makedirs(out, exist_ok=True)
    for i, fid in enumerate(FORMS):
        path = f"corpus/raw/{fid}/{fid}.pdf"
        if not os.path.exists(path):
            continue
        native = pymupdf.open(path)
        truth = [f.to_dict() for f in detect_fields(native, 0)]
        W, H = native[0].rect.width, native[0].rect.height
        for tag, kw in {"jpeg300": dict(dpi=300, enc="jpeg", ocr=False), "ccitt200": dict(dpi=200, enc="ccitt", ocr=False),
                        "jpeg300-ocr": dict(dpi=300, enc="jpeg", ocr=True)}.items():
            skew = 0.3 if tag != "ccitt200" else -0.25
            doc = scan_page(native[0], seed=100 + i, skew=skew, **kw)
            name = f"{fid}-{tag}"
            doc.save(os.path.join(out, f"{name}.pdf"), garbage=3, deflate=True)
            with open(os.path.join(out, f"{name}.fields.json"), "w", encoding="utf-8") as fh:
                json.dump([{**t, "rect": skew_rect(t["rect"], skew, W, H)} for t in truth], fh, ensure_ascii=False, indent=1)
        print(fid, len(truth), "fields")


if __name__ == "__main__":
    main()
