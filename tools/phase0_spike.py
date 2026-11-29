"""Phase 0 write-path validation ("kill test" for the overlay design).

For each PDF:
  1. survey structure and route candidate regions (word-sized),
  2. identity-patch those regions (copy the ORIGINAL pixels into an overlay patch) in
     several encodings, save incrementally, check the original bytes are a prefix of
     the output and that an XMP log can be added,
  3. render original vs patched with MuPDF, PDFium (Chrome/Edge) and CoreGraphics
     (macOS Preview) at several zooms. An identity patch should be invisible: any
     difference is a seam/resampling artefact of the overlay approach,
  4. swap the hidden OCR text of one word and check search/neighbours/visual.

usage:
  python -I tools/phase0_spike.py all --out out/phase0 [--synthetic DIR] [--manifest FILE] [--jobs 4]
  python -I tools/phase0_spike.py one <pdf> <outdir> <id>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import cv2
import numpy as np
import pymupdf

from pdf_patch import inspector, overlay, provenance
from pdf_patch.geometry import Placement, placements

ZOOMS = [0.5, 1.0, 1.37, 2.5]
HERE = os.path.dirname(os.path.abspath(__file__))
CG_BIN = os.path.join(HERE, "bin", "render_cg")
MAX_PAGES = 2
MAX_REGIONS = 3


# ---------------------------------------------------------------- region choice
def pick_regions(page: pymupdf.Page) -> list[pymupdf.Rect]:
    words = [w for w in page.get_text("words") if 5 <= (w[3] - w[1]) <= 40 and len(w[4]) >= 2]
    if words:
        with_digits = [w for w in words if any(c.isdigit() for c in w[4])]
        pool = with_digits if len(with_digits) >= MAX_REGIONS else words
        step = max(1, len(pool) // MAX_REGIONS)
        return [pymupdf.Rect(w[:4]) for w in pool[::step][:MAX_REGIONS]]
    return blob_regions(page)


def blob_regions(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Word-like ink blobs from a 72-dpi render (no OCR needed)."""
    pix = page.get_pixmap(matrix=page.derotation_matrix, colorspace=pymupdf.csGRAY)  # unrotated, 1 px = 1 pt
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    ink = (a < 140).astype(np.uint8)
    blobs = cv2.dilate(ink, np.ones((2, 7), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(blobs)
    H, W = a.shape
    cands = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if 15 <= w <= 200 and 6 <= h <= 40 and w >= 1.2 * h and x > 5 and y > 5 and x + w < W - 5 and y + h < H - 5:
            cands.append((abs(x + w / 2 - W / 2) + abs(y + h / 2 - H / 2), x, y, w, h))
    cands.sort()
    out: list[pymupdf.Rect] = []
    for _, x, y, w, h in cands:
        r = pymupdf.Rect(x, y, x + w, y + h)
        if all(not (r + (-20, -20, 20, 20)).intersects(o) for o in out):
            out.append(r)
        if len(out) == MAX_REGIONS:
            break
    return out


# ---------------------------------------------------------------- patches
def composite_pixels(rdoc: pymupdf.Document, pno: int, p: Placement, pr) -> np.ndarray | None:
    """Render what the page shows at the top image's pixel grid (for masks/MRC/strips)."""
    m = p.matrix
    if not (abs(m.b) < 1e-9 and abs(m.c) < 1e-9 and m.a > 0 and m.d > 0):
        return None
    zx, zy = p.width / m.a, p.height / m.d
    mat = pymupdf.Matrix(zx, 0, 0, zy, -m.e * zx, -m.f * zy)
    clip = p.page_rect_of(pr)
    pix = rdoc[pno].get_pixmap(matrix=mat, clip=clip, colorspace=pymupdf.csGRAY, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 1)
    if a.shape[0] != pr.height or a.shape[1] != pr.width:
        return None
    return a.copy()


def make_flatten(src: str, dst: str, plan: list[dict]) -> dict:
    """Identity re-encode of each touched page image in place (matched parameters)."""
    doc = overlay.open_copy(src, dst)
    encs, skipped, log = [], [], []
    done: set[tuple[int, int]] = set()
    for item in plan:
        page = doc[item["page"]]
        rect = pymupdf.Rect(item["rect"])
        imgs = [p for p in placements(page) if p.bbox.intersects(rect)]
        if not imgs or imgs[-1].xref == 0:
            skipped.append("no xref image")
            continue
        x = imgs[-1].xref
        key = (item["page"], x)
        if key in done:
            continue
        done.add(key)
        try:
            orig_bytes = len(doc.xref_stream_raw(x))
            px = overlay.decode_pixels(doc, x)
            users = overlay.image_users(doc, x)
            new_x, enc = overlay.reencode_for_page(doc, page, x, px)
            new_bytes = len(doc.xref_stream_raw(new_x))
            encs.append({
                "xref": x,
                "new_xref": new_x,
                "encoding": enc,
                "shared_by_pages": len(users),
                "orig_stream_bytes": orig_bytes,
                "new_stream_bytes": new_bytes,
            })
            log.append(provenance.log_entry(page=item["page"] + 1, rect=rect, mode="phase0-identity-flatten", when="2026-11-28T00:00:00Z"))
        except Exception as ex:  # noqa: BLE001
            skipped.append(f"reencode error: {ex}"[:160])
    provenance.write_log(doc, log)
    overlay.save_incremental(doc)
    doc.close()
    a, b = open(src, "rb").read(), open(dst, "rb").read()
    return {"variant": "flatten", "applied": len(encs), "encodings": encs, "skipped": skipped, "incremental_ok": True,
            "prefix_identical": b[: len(a)] == a, "bytes_added": len(b) - len(a), "xmp_ok": True, "error": None}


def make_variant(src: str, dst: str, plan: list[dict], variant: str, rot0: pymupdf.Document) -> dict:
    if variant == "flatten":
        try:
            return make_flatten(src, dst, plan)
        except Exception as ex:  # noqa: BLE001
            return {"variant": variant, "applied": 0, "skipped": [], "incremental_ok": False, "error": str(ex)[:200],
                    "prefix_identical": False, "bytes_added": 0, "xmp_ok": False}
    enc, grid = variant.split("_g")
    grid = int(grid)
    doc = overlay.open_copy(src, dst)
    log, applied, skipped = [], 0, []
    cache: dict[int, np.ndarray] = {}
    for item in plan:
        page = doc[item["page"]]
        plc = placements(page)
        rect = pymupdf.Rect(item["rect"]) + (-2, -2, 2, 2)
        imgs = [p for p in plc if p.bbox.intersects(rect)]
        if not imgs:
            skipped.append("no image")
            continue
        p = imgs[-1]
        meta = inspector.image_meta(doc, page, p)
        pr = p.pixel_rect_for(rect, grid=grid)
        if pr.is_empty():
            skipped.append("empty pixel rect")
            continue
        composite = p.xref == 0 or meta.imagemask or meta.smask or len(imgs) > 1
        jp = None
        if composite:
            if enc == "jpeg":
                skipped.append("jpeg n/a for composite")
                continue
            patch = composite_pixels(rot0, item["page"], p, pr)
            if patch is None:
                skipped.append("composite unsupported geometry")
                continue
            cs, e = "/DeviceGray", "flate"
        else:
            if p.xref not in cache:
                cache[p.xref] = overlay.decode_pixels(doc, p.xref)
            full = cache[p.xref]
            patch = full[pr.y0:pr.y1, pr.x0:pr.x1]
            n = patch.shape[2]
            if n == 4 and enc == "jpeg":
                skipped.append("cmyk jpeg n/a")
                continue
            cs = overlay.colorspace_entry(doc, p.xref, n)
            jp = None
            if enc == "jpeg":
                if "DCTDecode" not in meta.filters:
                    skipped.append("jpeg variant needs DCT source")
                    continue
                jp = overlay.jpeg_params(doc, p.xref)
            e = "flate1" if (meta.bpc == 1 and enc == "flate") else enc
            if e == "flate1":
                cs = "/DeviceGray"
        try:
            overlay.overlay_patch(doc, page, p, pr, patch, encoding=e, colorspace=cs, jpeg=jp)
        except Exception as ex:  # noqa: BLE001
            skipped.append(f"overlay error: {ex}"[:120])
            continue
        applied += 1
        log.append(provenance.log_entry(page=item["page"] + 1, rect=rect, mode=f"phase0-identity-{variant}", when="2026-11-28T00:00:00Z"))
    xmp_ok = True
    try:
        provenance.write_log(doc, log)
    except Exception:  # noqa: BLE001
        xmp_ok = False
    try:
        overlay.save_incremental(doc)
        inc_ok = True
        err = None
    except Exception as ex:  # noqa: BLE001
        inc_ok, err = False, str(ex)[:200]
    doc.close()
    with open(src, "rb") as f:
        a = f.read()
    with open(dst, "rb") as f:
        b = f.read()
    return {"variant": variant, "applied": applied, "skipped": skipped, "incremental_ok": inc_ok, "error": err,
            "prefix_identical": inc_ok and b[: len(a)] == a, "bytes_added": len(b) - len(a), "xmp_ok": xmp_ok}


# ---------------------------------------------------------------- rendering
def rot0_copy(src: str, dst: str) -> str:
    d = pymupdf.open(src)
    for p in d:
        if p.rotation:
            p.set_rotation(0)
    d.save(dst)
    d.close()
    return dst


def render_mupdf(path: str, pno: int, z: float) -> np.ndarray:
    d = pymupdf.open(path)
    pix = d[pno].get_pixmap(matrix=pymupdf.Matrix(z, z), colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def render_pdfium(path: str, pno: int, z: float) -> np.ndarray:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    a = pdf[pno].render(scale=z, grayscale=True).to_numpy()
    return a.reshape(a.shape[0], a.shape[1]).copy()


def render_cg_all(path: str, pno: int, prefix: str) -> dict[float, np.ndarray]:
    subprocess.run([CG_BIN, path, str(pno), prefix, *[str(z) for z in ZOOMS]], check=True, timeout=120)
    out = {}
    for z in ZOOMS:
        out[z] = cv2.imread(f"{prefix}_{z}.png", cv2.IMREAD_GRAYSCALE)
        os.remove(f"{prefix}_{z}.png")
    return out


def diff_stats(a: np.ndarray, b: np.ndarray, rect: pymupdf.Rect, z: float) -> dict:
    r = rect + (-6, -6, 6, 6)
    x0, y0 = max(0, int(r.x0 * z)), max(0, int(r.y0 * z))
    x1, y1 = int(np.ceil(r.x1 * z)), int(np.ceil(r.y1 * z))
    if a.shape != b.shape:
        return {"shape_mismatch": [a.shape, b.shape]}
    ca, cb = a[y0:y1, x0:x1].astype(int), b[y0:y1, x0:x1].astype(int)
    if ca.size == 0:
        return {"empty": True}
    d = np.abs(ca - cb)
    return {"max": int(d.max()), "mean": round(float(d.mean()), 3), "p99": int(np.percentile(d, 99)), "n_gt16": int((d > 16).sum())}


# ---------------------------------------------------------------- text layer
def text_swap_test(src: str, dst: str, plan: list[dict]) -> dict | None:
    cand = [it for it in plan if it["route"] == inspector.SCAN_WITH_TEXT_LAYER and it.get("word")]
    if not cand:
        return None
    it = cand[0]
    doc = overlay.open_copy(src, dst)
    page = doc[it["page"]]
    if page.rotation:
        doc.close()
        return {"skipped": "rotated page (text direction handling is Phase 1)"}
    rect = pymupdf.Rect(it["rect"])
    before = page.get_text("words")
    before_pix = page.get_pixmap(matrix=page.derotation_matrix, colorspace=pymupdf.csGRAY)
    new = "PATCH7Q"
    try:
        overlay.swap_hidden_text(page, rect, new)
    except Exception as ex:  # noqa: BLE001
        doc.close()
        return {"error": str(ex)[:200]}
    after = page.get_text("words")
    after_pix = page.get_pixmap(matrix=page.derotation_matrix, colorspace=pymupdf.csGRAY)
    found = [r for r in page.search_for(new) if r.intersects(rect)]
    old_left = [w for w in after if w[4] == it["word"] and pymupdf.Rect(w[:4]).intersects(rect + (1, 1, -1, -1))]
    va = np.frombuffer(before_pix.samples, np.uint8).astype(int)
    vb = np.frombuffer(after_pix.samples, np.uint8).astype(int)
    overlay.save_incremental(doc)
    doc.close()
    return {"word": it["word"], "new_found": bool(found), "old_gone": not old_left,
            "words_lost": len(before) - len(after), "visual_max_diff": int(np.abs(va - vb).max()) if va.shape == vb.shape else "shape"}


# ---------------------------------------------------------------- one file
def run_one(src: str, outdir: str, fid: str, only_variants: list[str] | None = None) -> dict:
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    res: dict = {"id": fid, "src": src}
    try:
        s = inspector.survey(src, max_pages=50)
    except Exception as ex:  # noqa: BLE001
        return {**res, "error": f"open/survey: {ex}"[:300]}
    res["summary"] = inspector.summarize(s)
    if s["needs_pass"] or s["encrypted"]:
        res["skip"] = "encrypted"
        return res
    doc = pymupdf.open(src)
    pages = sorted({0, doc.page_count // 2})[:MAX_PAGES]
    plan = []
    for pno in pages:
        page = doc[pno]
        for r in pick_regions(page):
            info = inspector.classify_region(doc, page, r)
            word = None
            for w in page.get_text("words"):
                if pymupdf.Rect(w[:4]) == r:
                    word = w[4]
            plan.append({"page": pno, "rect": tuple(r), "route": info.route, "word": word, "notes": info.notes,
                         "top_image": asdict(info.top_image) if info.top_image else None})
    doc.close()
    res["regions"] = plan
    if not any(it["route"] in (inspector.SCAN_IMAGE_ONLY, inspector.SCAN_WITH_TEXT_LAYER) for it in plan):
        res["note"] = "no scan regions"
        res["text_swap"] = None
        res["seconds"] = round(time.time() - t0, 1)
        return res
    scan_plan = [it for it in plan if it["route"] in (inspector.SCAN_IMAGE_ONLY, inspector.SCAN_WITH_TEXT_LAYER)]
    rot0_src = rot0_copy(src, os.path.join(outdir, "orig.rot0.pdf"))
    rot0 = pymupdf.open(rot0_src)
    has_dct = any(it["top_image"] and "DCTDecode" in it["top_image"]["filters"] for it in scan_plan)
    variants = ["flatten", "flate_g1", "flate_g16"] + (["jpeg_g16"] if has_dct else [])
    if only_variants:
        variants = [v for v in variants if v in only_variants]
    res["variants"] = []
    renders_orig: dict[tuple, np.ndarray] = {}
    for v in variants:
        dst = os.path.join(outdir, f"{v}.pdf")
        info = make_variant(src, dst, scan_plan, v, rot0)
        if info["applied"]:
            vr = rot0_copy(dst, os.path.join(outdir, f"{v}.rot0.pdf"))
            stats: dict = {"mupdf": [], "pdfium": [], "cg": []}
            for pno in sorted({it["page"] for it in scan_plan}):
                items = [it for it in scan_plan if it["page"] == pno]
                for z in ZOOMS:
                    for name, fn in (("mupdf", render_mupdf), ("pdfium", render_pdfium)):
                        key = (name, pno, z)
                        if key not in renders_orig:
                            renders_orig[key] = fn(rot0_src, pno, z)
                        b = fn(vr, pno, z)
                        for it in items:
                            stats[name].append({"z": z, **diff_stats(renders_orig[key], b, pymupdf.Rect(it["rect"]), z)})
                if os.path.exists(CG_BIN):
                    if ("cg", pno) not in renders_orig:
                        renders_orig[("cg", pno)] = render_cg_all(rot0_src, pno, os.path.join(outdir, "cg_o"))
                    cb = render_cg_all(vr, pno, os.path.join(outdir, "cg_v"))
                    for z in ZOOMS:
                        for it in items:
                            stats["cg"].append({"z": z, **diff_stats(renders_orig[("cg", pno)][z], cb[z], pymupdf.Rect(it["rect"]), z)})
            info["diff"] = stats
            os.remove(vr)
        res["variants"].append(info)
    rot0.close()
    os.remove(rot0_src)
    res["text_swap"] = text_swap_test(src, os.path.join(outdir, "text.pdf"), plan)
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ---------------------------------------------------------------- orchestration
def collect_inputs(synthetic: str | None, manifest: str | None) -> list[tuple[str, str]]:
    items = []
    if synthetic and os.path.isdir(synthetic):
        for f in sorted(os.listdir(synthetic)):
            if f.endswith(".pdf"):
                items.append((f[:-4], os.path.join(synthetic, f)))
    if manifest and os.path.exists(manifest):
        root = os.path.dirname(os.path.dirname(os.path.abspath(manifest)))
        for m in json.load(open(manifest)):
            p = os.path.join(root, m["path"])
            if os.path.exists(p):
                items.append((m["id"], p))
    return items


def collect_raw(raw: str) -> list[tuple[str, str]]:
    """corpus/raw/<id>/<id>.pdf, keeping only files that start with a PDF header."""
    items = []
    for d in sorted(os.listdir(raw)) if os.path.isdir(raw) else []:
        p = os.path.join(raw, d, f"{d}.pdf")
        if os.path.isfile(p):
            with open(p, "rb") as f:
                if f.read(5) == b"%PDF-":
                    items.append((d, p))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("pdf")
    o.add_argument("outdir")
    o.add_argument("id")
    o.add_argument("--variants", default="", help="comma-separated variant filter, e.g. flatten")
    a = sub.add_parser("all")
    a.add_argument("--out", default="out/phase0")
    a.add_argument("--synthetic", default="corpus/synthetic")
    a.add_argument("--manifest", default="corpus/manifest.json")
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--only", default="")
    a.add_argument("--raw", default="", help="scan corpus/raw/<id>/<id>.pdf instead of the manifest")
    a.add_argument("--variants", default="", help="comma-separated variant filter, e.g. flatten")
    args = ap.parse_args()
    only_v = [v.strip() for v in args.variants.split(",") if v.strip()] if args.variants else None
    if args.cmd == "one":
        r = run_one(args.pdf, args.outdir, args.id, only_variants=only_v)
        with open(os.path.join(args.outdir, "result.json"), "w") as f:
            json.dump(r, f, ensure_ascii=False, indent=1, default=str)
        return
    inputs = collect_raw(args.raw) if args.raw else collect_inputs(args.synthetic, args.manifest)
    inputs = [x for x in inputs if args.only in x[0]]
    os.makedirs(args.out, exist_ok=True)

    def work(item):
        fid, path = item
        od = os.path.join(args.out, fid)
        os.makedirs(od, exist_ok=True)
        try:
            cmd = [sys.executable, "-I", os.path.abspath(__file__), "one", path, od, fid]
            if args.variants:
                cmd += ["--variants", args.variants]
            subprocess.run(cmd, timeout=600, capture_output=True, check=False)
            with open(os.path.join(od, "result.json")) as f:
                return json.load(f)
        except Exception as ex:  # noqa: BLE001
            return {"id": fid, "src": path, "error": f"runner: {ex}"[:300]}

    with ThreadPoolExecutor(args.jobs) as ex:
        results = list(ex.map(work, inputs))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=str)
    print(f"{len(results)} files -> {args.out}/results.json")


if __name__ == "__main__":
    main()
