"""Inspect PDF structure and route edit regions.

The user never has to know whether a PDF is a scan, a scan with an OCR layer, or
born-digital: `classify_region` decides per region which edit path applies.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from itertools import groupby

import numpy as np
import pymupdf

from . import pdfsec
from .geometry import Placement, page_box, placements

# Edit routes
SCAN_WITH_TEXT_LAYER = "scan_with_text_layer"  # pixels + hidden text layer -> patch pixels, swap hidden text
SCAN_IMAGE_ONLY = "scan_image_only"  # pixels only -> patch pixels
NATIVE_TEXT = "native_text"  # visible text objects -> text edit path
VECTOR_OUTLINES = "vector_outlines"  # text drawn as paths -> unsupported
EMPTY = "empty"

COVERING_IMAGE_EVENTS = ("fill-image",)
DIGITS = "0123456789"
MIN_SCAN_IMAGE_COVERAGE = 0.30


@dataclass
class Span:
    text: str
    bbox: tuple
    visibility: str  # visible | invisible | transparent | under_image
    font: str
    size: float
    seqno: int
    chars: tuple[tuple[str, tuple, tuple], ...] = ()


@dataclass
class ImageMeta:
    xref: int
    seq: int
    width: int
    height: int
    bpc: int | None
    colorspace: str
    filters: list[str]
    imagemask: bool
    smask: bool
    decode: str | None
    dpi: tuple
    axis_aligned: bool
    bbox: tuple
    page_coverage: float


@dataclass
class RegionInfo:
    route: str
    rect: tuple
    top_image: ImageMeta | None
    n_images: int
    hidden_text: str
    visible_text: str
    n_paths: int
    notes: list[str] = field(default_factory=list)


def _key(doc: pymupdf.Document, xref: int, key: str) -> tuple[str, str]:
    try:
        return doc.xref_get_key(xref, key)
    except Exception:
        return ("null", "null")


def _filters(doc: pymupdf.Document, xref: int) -> list[str]:
    t, v = _key(doc, xref, "Filter")
    if t == "name":
        return [v.lstrip("/")]
    if t == "array":
        return [tok.lstrip("/") for tok in v.strip("[]").replace("/", " /").split() if tok.startswith("/")]
    return []


def image_meta(doc: pymupdf.Document, page: pymupdf.Page, p: Placement) -> ImageMeta:
    box = page_box(page)
    page_area = abs(box.width * box.height) or 1.0
    inter = pymupdf.Rect(p.bbox) & box
    cov = (abs(inter.width * inter.height) / page_area) if not inter.is_empty else 0.0
    if p.xref:
        bpc_t, bpc_v = _key(doc, p.xref, "BitsPerComponent")
        cs_t, cs_v = _key(doc, p.xref, "ColorSpace")
        im_t, im_v = _key(doc, p.xref, "ImageMask")
        sm_t, _ = _key(doc, p.xref, "SMask")
        de_t, de_v = _key(doc, p.xref, "Decode")
        filters = _filters(doc, p.xref)
        bpc = int(bpc_v) if bpc_t == "int" else None
        imagemask = im_v == "true"
        if imagemask:
            bpc = 1
        cs = cs_v if cs_t != "null" else ""
        if cs_t == "xref":  # resolve ICCBased/Indexed arrays one level for readability
            try:
                cs = doc.xref_object(int(cs_v.split()[0]), compressed=True)[:80]
            except Exception:
                pass
        return ImageMeta(
            xref=p.xref, seq=p.seq, width=p.width, height=p.height, bpc=bpc, colorspace=cs,
            filters=filters, imagemask=imagemask, smask=sm_t != "null", decode=de_v if de_t != "null" else None,
            dpi=tuple(round(v, 1) for v in p.dpi), axis_aligned=p.axis_aligned,
            bbox=tuple(round(v, 2) for v in p.bbox), page_coverage=round(cov, 4),
        )
    return ImageMeta(
        xref=0, seq=p.seq, width=p.width, height=p.height, bpc=None, colorspace="inline", filters=["inline"],
        imagemask=False, smask=False, decode=None, dpi=tuple(round(v, 1) for v in p.dpi),
        axis_aligned=p.axis_aligned, bbox=tuple(round(v, 2) for v in p.bbox), page_coverage=round(cov, 4),
    )


def text_spans(page: pymupdf.Page, bboxlog: list | None = None) -> list[Span]:
    bboxlog = page.get_bboxlog() if bboxlog is None else bboxlog
    covers = [(i, pymupdf.Rect(r)) for i, (t, r) in enumerate(bboxlog) if t in COVERING_IMAGE_EVENTS]
    trace = page.get_texttrace()
    masked = {}
    mask_pixels = {}
    if covers and any(s["type"] != 3 and s["seqno"] < covers[-1][0] for s in trace):
        images = placements(page)
        for index, (seqno, bounds) in enumerate(covers):
            candidates = [images[index]] if len(images) == len(covers) else [p for p in images if p.bbox == bounds]
            if len(candidates) != 1:
                masked[seqno] = None
                continue
            p = candidates[0]
            if not p.xref:
                continue
            soft, value = _key(page.parent, p.xref, "SMask")
            if soft == "xref":
                masked[seqno] = (p, int(value.split()[0]))
            elif soft != "null" or _key(page.parent, p.xref, "Mask")[0] != "null":
                masked[seqno] = None

    def opaque(seqno, box):
        # Only a fully opaque footprint hides the underlying glyph. A
        # colour-key mask of unknown coverage cannot establish occlusion.
        if seqno not in masked:
            return True
        if masked[seqno] is None:
            return False
        pl, xref = masked[seqno]
        if xref not in mask_pixels:
            try:
                mask = pymupdf.Pixmap(page.parent, xref)
                mask_pixels[xref] = (np.frombuffer(mask.samples, np.uint8).reshape(mask.height, mask.width)
                                     if mask.n == 1 else None)
            except (RuntimeError, ValueError):
                mask_pixels[xref] = None
        samples = mask_pixels[xref]
        if samples is None:
            return False
        h, w = samples.shape
        r = replace(pl, width=w, height=h).pixel_rect_for(box)
        roi = samples[r.y0:r.y1, r.x0:r.x1]
        return bool(roi.size and np.all(roi == 255))
    # MuPDF reports Type3-font text (Hancom PDFs: fonts "T1".."T4") as type 3 because the glyph
    # procedures paint the shapes as paths; that text is visible, not an OCR layer.
    type3 = {n for f in page.get_fonts(full=True) if f[2] == "Type3" for n in (f[3], f[4]) if n}
    out = []
    for s in trace:
        bbox = pymupdf.Rect(s["bbox"])
        chars = tuple((chr(c[0]), c[2], c[3]) for c in s["chars"] if c[0] > 0)
        later = [(i, r) for i, r in covers if i > s["seqno"] and r.intersects(bbox)]
        def covered(box):
            return any(r.contains(box) and opaque(i, box) for i, r in later)
        if s["type"] == 3 and s.get("font", "") not in type3:
            vis = "invisible"
        elif s.get("opacity", 1.0) == 0:
            vis = "transparent"
        elif covered(bbox):
            vis = "under_image"
        else:
            vis = "visible"
        groups = [(vis, chars)]
        if later and vis == "visible" and chars:
            groups = [(kind, tuple(run)) for kind, run in groupby(
                chars, key=lambda c: "under_image" if covered(pymupdf.Rect(c[2])) else "visible")]
        for kind, run in groups:
            bounds = bbox
            if len(groups) > 1:
                bounds = pymupdf.Rect()
                for _, _, box in run:
                    bounds |= box
            out.append(Span(text="".join(c for c, _, _ in run), bbox=tuple(bounds), visibility=kind,
                            font=s.get("font", ""), size=s.get("size", 0.0), seqno=s["seqno"], chars=run))
    return out


def _overlap_frac(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    area = abs(a.width * a.height) or 1e-9
    return abs(inter.width * inter.height) / area


def outline_boxes(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Find rows of adjacent, similarly sized filled contours on a textless page."""
    page_rect = page_box(page)
    images = [(i, pymupdf.Rect(box)) for i, (op, box) in enumerate(page.get_bboxlog())
              if op in COVERING_IMAGE_EVENTS]
    boxes = sorted((path["rect"] for path in page.get_drawings()
                    if path["type"] in ("f", "fs") and len(path["items"]) >= 4
                    and 0 < path["rect"].width <= 2 * path["rect"].height
                    and not path["rect"].contains(page_rect)
                    and not any(i > path["seqno"] and r.contains(path["rect"]) for i, r in images)), key=lambda r: r.x0)
    letters = set()
    for i, left in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            right = boxes[j]
            if right.x0 - left.x1 > left.height:
                break
            if (right.x0 >= left.x1 - .1 * left.width and .5 * left.height <= right.height <= 2 * left.height
                    and abs(left.y1 - right.y1) < .35 * max(left.height, right.height)):
                letters.update((i, j))
    return [boxes[i] for i in sorted(letters)]


def has_backdrop(page: pymupdf.Page, rect) -> bool:
    """A page-sized painted background lies behind the selected native text."""
    box = page_box(page)
    for op, bounds in page.get_bboxlog():
        r = pymupdf.Rect(bounds)
        if op in ("fill-text", "stroke-text") and r.intersects(rect):
            return False
        if op in ("fill-image", "fill-shade", "fill-path") and r.contains(rect) and abs(r & box) >= .85 * abs(box):
            return True
    return False


def classify_region(doc: pymupdf.Document, page: pymupdf.Page, rect, *, spans=None, plc=None, bboxlog=None) -> RegionInfo:
    rect = pymupdf.Rect(rect)
    bboxlog = page.get_bboxlog() if bboxlog is None else bboxlog
    spans = text_spans(page, bboxlog) if spans is None else spans
    plc = placements(page) if plc is None else plc
    # Rawdict carries the word extractor's glyph geometry. Use trace origins
    # to associate each glyph with the paint operation which controls visibility.
    raw_boxes = None
    crop = page_box(page)
    whole_page = rect.contains(crop)
    inside = []
    for span in spans:
        bounds = pymupdf.Rect(span.bbox)
        if not bounds.intersects(rect):
            continue
        if rect.contains(bounds) or (not span.chars and _overlap_frac(bounds, rect) > .3):
            inside.append(span)
            continue
        if raw_boxes is None:
            flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
            blocks = page.get_text("rawdict", flags=flags)["blocks"]
            raw_boxes = {(ch["c"], ch["origin"]): ch["bbox"] for b in blocks
                         for line in b.get("lines", []) for s in line["spans"] for ch in s["chars"]}
        selected = []
        for c, origin, box in span.chars:
            glyph = pymupdf.Rect(raw_boxes.get((c, origin), box))
            # Cropped printouts may retain an entire URL or footer off the
            # sheet. Its clipped descenders do not make the raster page native.
            if whole_page and (glyph.tl + glyph.br)/2 not in crop:
                continue
            if (_overlap_frac(glyph, rect) > .3 or
                    (span.visibility == "visible" and glyph.intersects(rect) and pymupdf.Rect(box).intersects(rect))):
                selected.append(c)
        if "".join(selected).strip():
            inside.append(replace(span, text="".join(selected)))
    visible = [s for s in inside if s.visibility == "visible" and s.text.strip()]
    hidden = [s for s in inside if s.visibility != "visible" and s.text.strip()]
    imgs = [p for p in plc if pymupdf.Rect(p.bbox).intersects(rect)]
    img_metas = [(p, image_meta(doc, page, p)) for p in imgs]
    page_vis_chars = sum(len(s.text.strip()) for s in spans if s.visibility == "visible")
    scan_metas = [
        (p, m) for p, m in img_metas
        if m.page_coverage >= MIN_SCAN_IMAGE_COVERAGE
        and not (m.imagemask and m.page_coverage < 0.85 and page_vis_chars > 20)
    ]
    if not scan_metas and any(not m.imagemask for _, m in img_metas):
        # Preserve routing for full-page strip scans whose individual non-mask strips cover < 30%
        # each but whose union covers >= 85% of a non-native page.
        if page_vis_chars <= 20:
            non_mask_rects = [
                pymupdf.Rect(p.bbox)
                for p in plc
                if not image_meta(doc, page, p).imagemask
            ]
            if len(non_mask_rects) >= 2 and _coverage_union(non_mask_rects, page_box(page)) >= 0.85:
                scan_metas = [(p, m) for p, m in img_metas if not m.imagemask]

    n_paths = sum(1 for t, r in bboxlog if t in ("fill-path", "stroke-path") and pymupdf.Rect(r).intersects(rect))
    notes: list[str] = []
    top = scan_metas[-1][1] if scan_metas else (img_metas[-1][1] if img_metas else None)
    if visible:
        route = NATIVE_TEXT
        if imgs:
            notes.append("visible text drawn over an image")
    elif scan_metas and n_paths and not whole_page and not hidden and any(
            b.contains((rect.tl + rect.br) / 2) and abs(rect) <= 2 * abs(b) for b in outline_boxes(page)):
        route = VECTOR_OUTLINES
        notes.append("visible vector lettering over an image")
    elif scan_metas:
        route = SCAN_WITH_TEXT_LAYER if hidden else SCAN_IMAGE_ONLY
        if len(scan_metas) > 1:
            notes.append(f"{len(scan_metas)} images overlap region (MRC/strips?)")
        if top and top.imagemask:
            notes.append("top image is a stencil mask")
        if top and top.xref == 0:
            notes.append("inline image (unsupported)")
    elif n_paths:
        route = VECTOR_OUTLINES
        if imgs:
            notes.append("small/stencil image(s) ignored for scan routing")
            if top and top.imagemask:
                notes.append("top image is a stencil mask")
    else:
        route = EMPTY
        if imgs:
            notes.append("small/stencil image(s) ignored for scan routing")
            if top and top.imagemask:
                notes.append("top image is a stencil mask")
    return RegionInfo(
        route=route, rect=tuple(round(v, 2) for v in rect), top_image=top, n_images=len(imgs),
        hidden_text=" ".join(s.text for s in hidden), visible_text=" ".join(s.text for s in visible),
        n_paths=n_paths, notes=notes,
    )


def _coverage_union(rects: list[pymupdf.Rect], page_rect: pymupdf.Rect, n: int = 100) -> float:
    if not rects:
        return 0.0
    grid = np.zeros((n, n), bool)
    w, h = page_rect.width or 1, page_rect.height or 1
    for r in rects:
        r = r & page_rect
        if r.is_empty:
            continue
        x0, x1 = int(r.x0 / w * n), int(math.ceil(r.x1 / w * n))
        y0, y1 = int(r.y0 / h * n), int(math.ceil(r.y1 / h * n))
        grid[y0:y1, x0:x1] = True
    return float(grid.mean())


def page_kind(n_visible_chars: int, n_hidden_chars: int, coverage: float, n_big_images: int, has_mask: bool) -> str:
    scanned = coverage >= 0.85
    if scanned and n_visible_chars and not n_hidden_chars:
        return "mixed"
    if scanned and (n_big_images >= 2 and has_mask):
        base = "mrc"
    elif scanned:
        base = "scan"
    else:
        base = None
    if base:
        if n_visible_chars > 20:
            return base + "+visible_text"
        return base + ("+ocr" if n_hidden_chars else "")
    if n_visible_chars:
        return "native" if coverage < 0.5 else "mixed"
    return "vector_or_empty" if coverage < 0.5 else "partial_image"


def digit_coverage(doc: pymupdf.Document, font_xref: int) -> dict:
    try:
        name, ext, ftype, buf = doc.extract_font(font_xref)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    if not buf:
        return {"name": name, "embedded": False}
    try:
        f = pymupdf.Font(fontbuffer=buf)
    except Exception as e:  # noqa: BLE001
        return {"name": name, "ext": ext, "embedded": True, "error": f"load: {e}"}
    have = "".join(ch for ch in DIGITS if f.has_glyph(ord(ch)))
    return {"name": name, "ext": ext, "embedded": True, "digits": have}


def survey(path: str, max_pages: int = 300) -> dict:
    with pymupdf.open(path) as doc:
        sec = pdfsec.inspect(doc)
        out: dict = {
            "file": path,
            "pages": doc.page_count,
            "format": doc.metadata.get("format") if doc.metadata else None,
            "encrypted": sec["encrypted"],
            "needs_pass": sec["needs_pass"],
            "repaired": bool(getattr(doc, "is_repaired", False)),
            "producer": (doc.metadata or {}).get("producer", ""),
            "creator": (doc.metadata or {}).get("creator", ""),
            "sigflags": doc.get_sigflags() if hasattr(doc, "get_sigflags") else None,
            "security": sec,
            "page_list": [],
        }
        if doc.needs_pass:
            return out
        fonts_seen: dict[int, dict] = {}
        for pno in range(min(doc.page_count, max_pages)):
            page = doc[pno]
            bboxlog = page.get_bboxlog()
            plc = placements(page)
            metas = [image_meta(doc, page, p) for p in plc]
            spans = text_spans(page, bboxlog)
            vis_chars = sum(len(s.text.strip()) for s in spans if s.visibility == "visible")
            hid_chars = sum(len(s.text.strip()) for s in spans if s.visibility != "visible")
            hid_kinds = sorted({s.visibility for s in spans if s.visibility != "visible"})
            prect = page_box(page)
            big = [m for m in metas if m.page_coverage >= 0.5]
            coverage = _coverage_union([pymupdf.Rect(m.bbox) for m in metas], prect)
            kind = page_kind(vis_chars, hid_chars, coverage, len(big), any(m.imagemask or m.smask for m in big) or len(big) >= 2)
            if vis_chars:
                for f in page.get_fonts(full=True):
                    if f[0] not in fonts_seen and len(fonts_seen) < 30:
                        fonts_seen[f[0]] = {"basefont": f[3], "type": f[2], "encoding": f[5], **digit_coverage(doc, f[0])}
            out["page_list"].append({
                "page": pno,
                "rotation": page.rotation,
                "size_pt": (round(page_box(page).width, 1), round(page_box(page).height, 1)),
                "kind": kind,
                "image_coverage": round(coverage, 3),
                "n_images": len(metas),
                "images": [asdict(m) for m in metas[:12]],
                "visible_chars": vis_chars,
                "hidden_chars": hid_chars,
                "hidden_kinds": hid_kinds,
                "n_paths": sum(1 for t, _ in bboxlog if t in ("fill-path", "stroke-path")),
            })
        out["fonts"] = list(fonts_seen.values())
        return out


def summarize(s: dict) -> dict:
    """Compact per-file summary for corpus tables."""
    pages = s.get("page_list", [])
    kinds: dict[str, int] = {}
    filt: dict[str, int] = {}
    bpcs: dict[str, int] = {}
    dpis = []
    rot = 0
    multi = 0
    for p in pages:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
        rot += 1 if p["rotation"] else 0
        bigs = [im for im in p["images"] if im["page_coverage"] >= 0.5]
        if len(bigs) >= 2 or (p["n_images"] >= 3 and p["image_coverage"] >= 0.85 and not bigs):
            multi += 1
        for im in bigs or p["images"][:1]:
            key = "+".join(im["filters"]) or "none"
            filt[key] = filt.get(key, 0) + 1
            b = f"{im['bpc']}bit{'-mask' if im['imagemask'] else ''}"
            bpcs[b] = bpcs.get(b, 0) + 1
            dpis.append(min(im["dpi"]))
    return {
        "file": s["file"],
        "pages": s["pages"],
        "encrypted": s["encrypted"],
        "signed": bool((s.get("security") or {}).get("signed")) or (s.get("sigflags") or 0) > 0,
        "producer": (s.get("producer") or "")[:40],
        "kinds": kinds,
        "filters": filt,
        "bpc": bpcs,
        "dpi_median": round(float(np.median(dpis)), 0) if dpis else None,
        "rotated_pages": rot,
        "multi_image_pages": multi,
        "native_digit_fonts": sum(1 for f in s.get("fonts", []) if len(f.get("digits", "")) == 10),
        "native_fonts": len(s.get("fonts", [])),
    }
