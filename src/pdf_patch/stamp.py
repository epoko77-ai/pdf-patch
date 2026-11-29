"""Extract a seal from paper or smooth pen strokes, and place it in a local PDF."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
import zlib

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps

from . import inspector, overlay, provenance, pdfsec
from .fields import SIGN_TOKENS, Field, detect_fields
from .fill import is_scanned
from .geometry import (Placement, page_box, pdf_to_page_matrix, pixel_center_matrix,
                       placements, rect_to_displayed)
from .i18n import tr


def _deskew(alpha: Image.Image) -> float:
    """Find the tilt that best aligns horizontal/vertical ink runs (including Hangul)."""
    small = alpha.copy()
    small.thumbnail((360, 360))
    a = np.pad(np.asarray(small, np.float32) / 255, 30)
    h, w = a.shape

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        warped = cv2.warpAffine(a, m, (w, h))
        return sum(float(np.square(np.diff(warped.sum(axis=i))).sum()) for i in (0, 1))
    angles = np.arange(-9, 9.1, 0.5)
    best = max(angles, key=score)
    return float(best) if score(best) > score(0) * 1.08 else 0.


def extract_stamp(photo: str | Path | Image.Image, *, deskew: bool = True) -> tuple[Image.Image, Image.Image]:
    """Return a tight straight-alpha RGBA seal and its 8-bit single-ink coverage mask."""
    if not isinstance(photo, Image.Image):
        with Image.open(photo) as image:
            return extract_stamp(image, deskew=deskew)
    image = ImageOps.exif_transpose(photo).convert("RGBA")
    alpha = image.getchannel("A")
    if alpha.getextrema()[0] == 255:
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        # Estimate illumination per channel on a smaller copy. Closing fills
        # dark ink strokes while preserving gradual changes in the paper.
        scale = min(1., 650 / max(w, h))
        small = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        radius = max(3, round(min(small.shape[:2]) * .07))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        paper = cv2.morphologyEx(cv2.medianBlur(small, 3), cv2.MORPH_CLOSE, kernel)
        paper = cv2.GaussianBlur(paper, (0, 0), max(1., radius / 4))
        paper = cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)
        corrected = np.minimum(1., rgb.astype(np.float32) / np.maximum(paper, 1))
        depth = 1 - corrected.min(axis=2)
        fg = depth > .10
        if not fg.any():
            raise ValueError("no ink found")
        # Reject isolated camera noise before taking the bounding box.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
        keep = stats[:, cv2.CC_STAT_AREA] >= max(3, int(fg.size * .000015))
        keep[0] = False
        ink = keep[labels]
        if not ink.any():
            raise ValueError("no ink found")
        strong = ink & (depth >= np.quantile(depth[ink], .80))
        pigment = np.median(corrected[strong], axis=0)
        coverage = np.clip((depth - .035) / max(.07, 1 - pigment.min() - .035), 0, 1)
        coverage *= cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))
        alpha = Image.fromarray(np.rint(255 * coverage).astype(np.uint8))
        image = Image.new("RGBA", image.size, tuple(np.rint(255 * pigment).astype(int)) + (255,))
        image.putalpha(alpha)
    box = alpha.getbbox()
    if box is None:
        raise ValueError("no ink found")
    image = image.crop(box)
    if deskew and (angle := _deskew(image.getchannel("A"))):
        image = image.rotate(angle, Image.Resampling.BICUBIC, expand=True)
        image = image.crop(image.getchannel("A").getbbox())
    return image, image.getchannel("A")


@dataclass
class SignaturePath:
    """Independent cubic Bézier strokes (singleton strokes are pen dots)."""
    strokes: list[list[tuple]]
    width: float
    bounds: pymupdf.Rect


def signature_path(strokes: list, *, width: float = 2.) -> SignaturePath:
    if not math.isfinite(width) or width <= 0:
        raise ValueError("invalid pen width")
    paths, bounds = [], pymupdf.Rect()
    for stroke in strokes:
        points = []
        for x, y in stroke:
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("invalid stroke coordinates")
            p = pymupdf.Point(x, y)
            if not points or p != points[-1]:
                points.append(p)
        if not points:
            continue
        curves = []
        if len(points) == 1:
            curves.append((points[0],))
        for i, (a, b) in enumerate(zip(points, points[1:])):
            c = a + (b - points[max(i - 1, 0)]) / 6
            d = b - (points[min(i + 2, len(points) - 1)] - a) / 6
            curves.append((a, c, d, b))
        for curve in curves:
            for p in curve:
                bounds |= pymupdf.Rect(p.x - width / 2, p.y - width / 2, p.x + width / 2, p.y + width / 2)
        paths.append(curves)
    if not paths:
        raise ValueError("empty signature")
    return SignaturePath(paths, width, bounds)


def _place_stencil(doc: pymupdf.Document, page: pymupdf.Page, seal: Image.Image, unit: pymupdf.Matrix) -> int:
    """Paint a one-ink seal as a stencil mask in its ink colour.

    A soft-masked (/SMask) image makes renderers composite the whole page through a transparency group, which
    shifts anti-aliasing of every glyph on the page; receipt verification then sees changes far outside the field.
    A stencil adds no transparency. Coverage is error-diffused at twice the seal's resolution, which reads as ink
    texture rather than jagged edges.
    """
    rgba = np.asarray(seal.convert("RGBA"))
    alpha = rgba[:, :, 3]
    solid = alpha > 150
    ink = np.median(rgba[:, :, :3][solid if solid.any() else alpha > 0], axis=0) / 255.0
    up = Image.fromarray(alpha).resize((seal.width * 2, seal.height * 2), Image.LANCZOS).convert("1")
    data = zlib.compress(np.packbits(np.asarray(up), axis=1).tobytes(), 9)
    xref = doc.get_new_xref()
    doc.update_object(xref, "<<>>")
    doc.update_stream(xref, data, compress=False)
    for key, value in (("Type", "/XObject"), ("Subtype", "/Image"), ("Width", str(up.width)), ("Height", str(up.height)),
                       ("ImageMask", "true"), ("BitsPerComponent", "1"), ("Decode", "[1 0]"),
                       ("Interpolate", "true"), ("Filter", "/FlateDecode")):
        doc.xref_set_key(xref, key, value)
    overlay.place_image(doc, page, xref, unit)
    content = page.get_contents()[-1]
    stream = doc.xref_stream(content)
    colored, n = stream.replace(b"q\n", b"q\n%.4f %.4f %.4f rg\n" % tuple(ink), 1), stream.count(b"q\n")
    if not n:
        raise RuntimeError("unexpected stamp content stream")
    doc.update_stream(content, colored)
    return xref


def _fit(bounds: pymupdf.Rect, target: pymupdf.Rect) -> pymupdf.Matrix:
    scale = min(target.width / bounds.width, target.height / bounds.height)
    x = target.x0 + (target.width - scale * bounds.width) / 2 - scale * bounds.x0
    y = target.y0 + (target.height - scale * bounds.height) / 2 - scale * bounds.y0
    return pymupdf.Matrix(scale, 0, 0, scale, x, y)


def _draw(page: pymupdf.Page, path: SignaturePath, transform: pymupdf.Matrix) -> None:
    # Shape expects coordinates in its own page CTM, including on rotated CropBoxes.
    m = transform * ~pdf_to_page_matrix(page) * page.transformation_matrix
    width = path.width * math.hypot(m.a, m.b)
    shape = page.new_shape()
    for stroke in path.strokes:
        if len(stroke[0]) == 1:
            shape.draw_circle(stroke[0][0] * m, width / 2)
            shape.finish(color=None, fill=(0, 0, 0))
        else:
            for curve in stroke:
                shape.draw_bezier(*(p * m for p in curve))
            shape.finish(width=width, color=(0, 0, 0), lineCap=1, lineJoin=1, closePath=False)
    shape.commit()


def _scan_signature(path: SignaturePath, box: pymupdf.Rect, dpi: float) -> Image.Image:
    # The same curves are sampled at the scan's resolution.
    w = max(1, math.ceil(box.width * dpi / 72))
    h = max(1, math.ceil(box.height * dpi / 72))
    with pymupdf.open() as temp:
        page = temp.new_page(width=w, height=h)
        _draw(page, path, _fit(path.bounds, page.rect))
        pm = page.get_pixmap(colorspace=pymupdf.csGRAY, alpha=False)
        mask = ImageOps.invert(Image.frombytes("L", (w, h), pm.samples))
        image = Image.new("RGBA", (w, h))
        image.putalpha(mask)
        return image


def _composite(doc: pymupdf.Document, page: pymupdf.Page, image: Image.Image,
               image_to_page: pymupdf.Matrix, p: Placement, field: pymupdf.Rect, entry: dict) -> None:
    pr = overlay.inward_pixels(p, field)
    if pr.is_empty():
        raise ValueError("stamp target too small")
    pixels = overlay.decode_pixels(doc, p.xref)
    roi = pixels[pr.y0:pr.y1, pr.x0:pr.x1]
    channels = roi.shape[2]
    rgba = np.asarray(image, np.float32) / 255.
    rgb = rgba[:, :, :3]
    if channels == 1:
        color = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[:, :, None]
    elif channels == 3:
        color = rgb
    elif channels == 4:
        # Convert RGB transmission to complementary CMYK coverage with black extraction.
        brightest = rgb.max(axis=2, keepdims=True)
        color = np.concatenate((rgb / np.maximum(brightest, 1e-7), brightest), axis=2)
        color[brightest[:, :, 0] == 0, :3] = 1
    else:
        raise ValueError("unsupported scan color space")
    absorption = (1 - color) * rgba[:, :, 3:4]
    m = (pymupdf.Matrix(1 / image.width, 1 / image.height) * image_to_page * ~p.matrix
         * pymupdf.Matrix(p.width, p.height) * pymupdf.Matrix(1, 0, 0, 1, -pr.x0, -pr.y0))
    m = pixel_center_matrix(m)
    coverage = cv2.warpAffine(absorption, np.float64([[m.a, m.c, m.e], [m.b, m.d, m.f]]),
                              (pr.width, pr.height), flags=cv2.INTER_LINEAR).reshape(roi.shape)
    inside = overlay.inward_mask(p, field, pr)
    if inside is not None:
        coverage *= inside[:, :, None]
    # Local high-frequency paper variation modulates ink transfer deterministically.
    paper = roi.astype(np.float32)
    if channels == 4:
        paper = 255 - paper
    gray = paper.mean(axis=2)
    grain = np.clip((gray - cv2.GaussianBlur(gray, (0, 0), 1.1)) / 128, -.08, .08)
    mixed = paper * (1 - coverage * (.92 + grain[:, :, None]))
    roi[:] = np.rint(255 - mixed if channels == 4 else mixed).clip(0, 255).astype(np.uint8)
    dest, _ = overlay.reencode_for_page(doc, page, p.xref, pixels, patches=[pr])
    overlay.log_image_changes(doc, dest, p, [entry])


def _sign_field(page: pymupdf.Page, fields: list[Field], field_id: str | None, *, ocr: bool = False) -> Field:
    if field_id:
        choices = [f for f in fields if f.id == field_id]
    else:
        choices = [f for f in fields if f.kind == "sign"]
        if not choices:
            # Current detectors also return a gap or underline just left of the sign marker.
            words = page.get_text("words")
            if ocr and not words:
                from .ocr import page_words
                words = page_words(page)
            markers = [rect_to_displayed(page, pymupdf.Rect(w[:4])) for w in words
                       if w[4].startswith(SIGN_TOKENS)]
            for f in fields:
                r = rect_to_displayed(page, pymupdf.Rect(f.rect))
                if f.kind in ("gap", "underline", "cell") and any(
                    -2 <= m.x0 - r.x1 <= 18 and m.y0 < r.y1 and m.y1 > r.y0 for m in markers
                ):
                    choices.append(f)
    if len(choices) != 1:
        raise ValueError("select one signature field or supply a rectangle")
    return choices[0]


def _scan_layers(doc: pymupdf.Document, drawings: list[Placement], rect: pymupdf.Rect) -> list[Placement]:
    """Identify one complete image or contiguous, nonoverlapping scan strips."""
    layers = [p for p in drawings if p.bbox.intersects(rect)]
    covered = []
    for p in layers:
        if (not p.xref or sum(q.xref == p.xref for q in drawings) != 1
                or any(doc.xref_get_key(p.xref, k)[0] != "null" for k in ("Mask", "SMask"))):
            raise ValueError("unsupported scan layers")
        part = p.bbox & rect
        if not p.axis_aligned:
            corners = [p.page_to_pixel(pt) for pt in (part.tl, part.tr, part.bl, part.br)]
            if any(x < -.01 or y < -.01 or x > p.width + .01 or y > p.height + .01 for x, y in corners):
                raise ValueError("unsupported scan layers")
        if any(abs(part & other) > .001 for other in covered):
            raise ValueError("unsupported scan layers")
        covered.append(part)
    if not layers or abs(sum(map(abs, covered)) - abs(rect)) > max(.001, abs(rect) * 1e-6):
        raise ValueError("unsupported scan layers")
    return layers


@contextmanager
def _output(src: Path, dst: Path):
    """Publish only a completely saved revision, including when replacing an output."""
    if dst.exists() and src.samefile(dst):
        raise ValueError("refusing to edit the input file in place")
    with tempfile.TemporaryDirectory(dir=dst.parent) as directory:
        staged = Path(directory) / "stamp.pdf"
        with overlay.open_copy(str(src), str(staged), operation=pdfsec.OP_STAMP) as doc:
            yield doc
            overlay.save_incremental(doc)
        staged.replace(dst)


def place_stamp(src: str | Path, dst: str | Path, artwork: Image.Image | SignaturePath, *,
                page: int = 1, rect=None, field_id: str | None = None, ocr: bool = False) -> dict:
    """Fit a prepared RGBA seal or pen path upright in an unrotated field rectangle."""
    with _output(Path(src), Path(dst)) as doc:
        report, entry = stamp_document(doc, artwork, page=page, rect=rect, field_id=field_id, ocr=ocr)
        overlay.write_raster_log(doc, [entry])
    return report


def stamp_document(doc: pymupdf.Document, artwork: Image.Image | SignaturePath, *, page: int = 1,
                   rect=None, field_id: str | None = None, ocr: bool = False,
                   applicant_stencils: set[int] | None = None) -> tuple[dict, dict]:
    """Paint one mark and return its report and pending provenance entry."""
    if rect is not None and field_id is not None:
        raise ValueError("select one signature field or supply a rectangle")
    if not 1 <= page <= len(doc):
        raise ValueError("page number outside document")
    pg = doc[page - 1]
    if rect is None:
        rect = _sign_field(pg, detect_fields(doc, page - 1, ocr=ocr), field_id, ocr=ocr).rect
    field = pymupdf.Rect(rect)
    if not all(math.isfinite(v) for v in field) or field.is_empty or not page_box(pg).contains(field):
        raise ValueError("invalid stamp rectangle")
    display = rect_to_displayed(pg, field)
    if isinstance(artwork, Image.Image):
        if artwork.mode != "RGBA" or artwork.getchannel("A").getbbox() is None:
            raise ValueError("expected transparent seal")
        bounds = pymupdf.Rect(0, 0, *artwork.size)
    else:
        bounds = artwork.bounds
    fitted = _fit(bounds, display)
    target = bounds * fitted
    unit = pymupdf.Matrix(target.width, 0, 0, target.height, target.x0, target.y0) * pg.derotation_matrix
    drawings = placements(pg)
    if applicant_stencils:
        drawings = [p for p in drawings if p.xref not in applicant_stencils]
    info = inspector.classify_region(doc, pg, field, plc=drawings)
    entry = provenance.log_entry(page=page, rect=field, mode="stamp")
    opaque_scan = (info.route in (inspector.SCAN_IMAGE_ONLY, inspector.SCAN_WITH_TEXT_LAYER)
                   and info.top_image is not None and not info.top_image.smask)
    if opaque_scan or is_scanned(pg):
        layers = _scan_layers(doc, drawings, target * pg.derotation_matrix)
        raster = (_scan_signature(artwork, target, max(max(p.dpi) for p in layers))
                  if isinstance(artwork, SignaturePath) else artwork)
        for p in layers:
            _composite(doc, pg, raster, unit, p, field, entry)
        route = "raster"
    elif isinstance(artwork, SignaturePath):
        _draw(pg, artwork, fitted * pg.derotation_matrix)
        route = "vector"
    else:
        xref = _place_stencil(doc, pg, artwork, unit)
        if applicant_stencils is not None:
            applicant_stencils.add(xref)
        route = "image"
    return {"page": page, "rect": list(field), "mode": route}, entry


def add_parser(sub) -> None:
    parser = sub.add_parser("stamp", help=tr("help.stamp"))
    parser.add_argument("pdf", help=tr("help.pdf"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--photo", help=tr("help.stampPhoto"))
    source.add_argument("--strokes", help=tr("help.stampStrokes"))
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--field", help=tr("help.stampField"))
    target.add_argument("--rect", type=float, nargs=4, help=tr("help.rect"))
    parser.add_argument("--page", type=int, default=1, help=tr("help.page"))
    parser.add_argument("--ocr", action="store_true", help=tr("help.ocr"))
    parser.add_argument("-o", "--output", required=True, help=tr("help.output"))

    def run(args):
        if args.photo:
            art = extract_stamp(args.photo)[0]
        else:
            with open(args.strokes, encoding="utf-8-sig") as fh:
                art = signature_path(json.load(fh))
        place_stamp(args.pdf, args.output, art, page=args.page, field_id=args.field, rect=args.rect, ocr=args.ocr)
        print(tr("cli.written", path=args.output))
        return 0

    parser.set_defaults(func=run)
    extract = sub.add_parser("stamp-extract", help=tr("help.stampExtract"))
    extract.add_argument("photo", help=tr("help.stampPhoto"))
    extract.add_argument("-o", "--output", required=True, help=tr("help.stampPng"))
    extract.add_argument("--mask", help=tr("help.stampMask"))

    def run_extract(args):
        rgba, mask = extract_stamp(args.photo)
        rgba.save(args.output, format="PNG")
        if args.mask:
            mask.save(args.mask, format="PNG")
        return 0

    extract.set_defaults(func=run_extract)
