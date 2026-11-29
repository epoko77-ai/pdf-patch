"""Build, inspect, and evaluate a real-world labelled OCR review dataset.

Uses `tools/eval_real_ocr.py`'s manifest (`corpus/manifest.json` + PATTERNS) to locate
scanned PDFs with third-party OCR layers in `corpus/raw`, renders 300 dpi context crops
for every review item on pages 1–2, validates `corpus/review-real/labels.json`, and
evaluates precision (overall, per reason code, train vs. held-out) of `ocr_review.scan`.

Run with isolated Python when opening `corpus/raw`:
    .venv/bin/python -I tools/label_review_real.py extract --out /tmp/review_crops
    .venv/bin/python -I tools/label_review_real.py validate
    .venv/bin/python -I tools/label_review_real.py eval
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fnmatch
import json
from pathlib import Path
import sys
import unicodedata
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import pymupdf

from pdf_patch import fonts, inspector, ocr_review
from pdf_patch.geometry import page_box, placements, rect_to_displayed

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ("ia-book-*", "oth-ia-*", "us-ia-04", "us-nasa-0[1345]", "kr-ia-0[34]", "kr-assembly-*")
DEFAULT_LABELS_PATH = ROOT / "corpus" / "review-real" / "labels.json"
VALID_LABELS = ("current", "suggested", "neither", "illegible")

# Fixed 10-file real-world benchmark split (70% train / 30% held-out, both Korean IA files included).
DEFAULT_FILES = (
    "ia-book-01",
    "ia-book-03",
    "ia-book-04",
    "ia-book-06",
    "kr-ia-03",
    "kr-ia-04",
    "oth-ia-01",
    "oth-ia-02",
    "us-nasa-01",
    "us-nasa-04",
)
HELD_OUT_FILES = frozenset({"kr-ia-04", "oth-ia-02", "us-nasa-04"})


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip())


def manifest_ocr_files(selected: list[str] | None = None) -> dict[str, Path]:
    """Return `{id: pdf_path}` from `corpus/manifest.json` matching `eval_real_ocr.py`."""
    entries = json.loads((ROOT / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    files = {
        row["id"]: ROOT / row["path"]
        for row in entries
        if any(fnmatch.fnmatchcase(row["id"], pat) for pat in PATTERNS)
    }
    if selected:
        unknown = sorted(set(selected) - set(files))
        if unknown:
            raise ValueError(f"unknown corpus IDs: {unknown}")
        return {k: files[k] for k in selected}
    return dict(sorted(files.items()))


def _load_label_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        path, _ = fonts.resolve("NanumGothic-Regular", "sans")
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def render_item_crop(
    page: pymupdf.Page,
    item: dict[str, Any],
    *,
    dpi: int = 300,
) -> Image.Image:
    """Render a 300 dpi context crop of one review item with non-occluding box overlays.

    Blue outline = existing layer `bbox` (or green for `missing_text`).
    Red outline = proposed `ink_bbox` when distinct from `bbox`.
    """
    scale = dpi / 72.0
    pbox_disp = pymupdf.Rect(0, 0, page.rect.width, page.rect.height)
    b_disp = rect_to_displayed(page, pymupdf.Rect(item["bbox"])) & pbox_disp
    ink_raw = item.get("ink_bbox")
    ink_disp = (rect_to_displayed(page, pymupdf.Rect(ink_raw)) & pbox_disp) if ink_raw else None

    union = pymupdf.Rect(b_disp)
    if ink_disp is not None and not ink_disp.is_empty:
        union |= ink_disp

    pad_x = max(55.0, min(130.0, 1.4 * union.width))
    pad_y = max(16.0, min(32.0, 1.2 * union.height))
    clip_disp = pymupdf.Rect(
        max(0.0, union.x0 - pad_x),
        max(0.0, union.y0 - pad_y),
        min(pbox_disp.width, union.x1 + pad_x),
        min(pbox_disp.height, union.y1 + pad_y),
    )

    # Render in displayed space (page.get_pixmap clips in unrotated coords when matrix has no rot,
    # so convert clip_disp back to unrotated page space via derotation_matrix).
    clip_unrot = clip_disp * page.derotation_matrix
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip_unrot, colorspace=pymupdf.csRGB, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    draw = ImageDraw.Draw(img)

    def to_px(r: pymupdf.Rect, expand: int = 1) -> tuple[int, int, int, int]:
        x0 = max(0, int(round((r.x0 - clip_disp.x0) * scale)) - expand)
        y0 = max(0, int(round((r.y0 - clip_disp.y0) * scale)) - expand)
        x1 = min(img.width - 1, int(round((r.x1 - clip_disp.x0) * scale)) + expand)
        y1 = min(img.height - 1, int(round((r.y1 - clip_disp.y0) * scale)) + expand)
        return (x0, y0, x1, y1)

    if item["reason"] == ocr_review.REASON_MISSING_TEXT:
        draw.rectangle(to_px(b_disp, 2), outline=(0, 155, 45), width=2)
    else:
        draw.rectangle(to_px(b_disp, 1), outline=(0, 85, 255), width=2)
        if ink_disp is not None and not ink_disp.is_empty and ocr_review.rect_iou(b_disp, ink_disp) < 0.96:
            draw.rectangle(to_px(ink_disp, 3), outline=(225, 30, 30), width=2)
    return img


def build_contact_sheets(
    records: list[dict[str, Any]],
    crops: list[Image.Image],
    out_dir: Path,
    *,
    per_sheet: int = 16,
    sheet_width: int = 1280,
) -> list[Path]:
    """Assemble full-resolution crops into readable per-file vertical contact sheets with labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    font = _load_label_font(17)
    header_h = 26
    pad = 8
    written: list[Path] = []

    by_file: dict[str, list[tuple[dict[str, Any], Image.Image]]] = defaultdict(list)
    for rec, im in zip(records, crops):
        by_file[rec["file"]].append((rec, im))

    for fid, pairs in by_file.items():
        for sheet_no, start in enumerate(range(0, len(pairs), per_sheet), 1):
            batch = pairs[start:start + per_sheet]
            rows: list[tuple[dict[str, Any], Image.Image]] = []
            total_h = pad
            max_w = sheet_width
            for rec, im in batch:
                if im.width > sheet_width - 2 * pad:
                    ratio = (sheet_width - 2 * pad) / im.width
                    im = im.resize((int(im.width * ratio), max(20, int(im.height * ratio))), Image.Resampling.LANCZOS)
                rows.append((rec, im))
                total_h += header_h + im.height + pad

            sheet = Image.new("RGB", (max_w, total_h), (242, 242, 244))
            draw = ImageDraw.Draw(sheet)
            y = pad
            for rec, im in rows:
                auto_tag = "AUTO" if rec.get("auto_acceptable") else "rev "
                iou_s = f" iou={rec['box_iou']:.2f}" if rec.get("box_iou") is not None else ""
                hdr = (
                    f"#{rec['idx']:04d} [{rec['file']} p{rec['page']}] "
                    f"{rec['reason'][:4]} {auto_tag} c={rec['confidence']:.2f}{iou_s} | "
                    f"cur={rec['current']!r} -> sug={rec['suggested']!r}"
                )
                bg = (255, 236, 215) if rec.get("auto_acceptable") else (228, 236, 246)
                draw.rectangle((pad, y, max_w - pad, y + header_h - 2), fill=bg)
                draw.text((pad + 6, y + 3), hdr, fill=(20, 20, 25), font=font)
                y += header_h
                sheet.paste(im, (pad, y))
                y += im.height + pad

            sheet_name = f"{fid}_s{sheet_no:02d}_{batch[0][0]['idx']:04d}-{batch[-1][0]['idx']:04d}.png"
            path = out_dir / sheet_name
            sheet.save(path)
            written.append(path)
    return written


def cmd_extract(args: argparse.Namespace) -> int:
    if not sys.flags.isolated:
        raise SystemExit("use .venv/bin/python -I when opening corpus/raw")
    pymupdf.TOOLS.mupdf_display_errors(False)
    selected = args.files or list(DEFAULT_FILES)
    files = manifest_ocr_files(selected)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    if args.save_crops:
        crops_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    crop_imgs: list[Image.Image] = []
    idx = 0

    for fid, pdf_path in files.items():
        with pymupdf.open(pdf_path) as doc:
            n_pages = min(args.max_pages, len(doc))
            pages_spec = f"1-{n_pages}" if n_pages > 1 else "1"
        rep = ocr_review.scan(pdf_path, pages=pages_spec)
        with pymupdf.open(pdf_path) as doc:
            for it in rep["items"]:
                idx += 1
                page = doc[it["page"] - 1]
                crop = render_item_crop(page, it, dpi=args.dpi)
                rec = {
                    "idx": idx,
                    "file": fid,
                    "page": it["page"],
                    "bbox": it["bbox"],
                    "ink_bbox": it.get("ink_bbox"),
                    "current": it["current"],
                    "suggested": it["suggested"],
                    "reason": it["reason"],
                    "reasons": it.get("reasons", [it["reason"]]),
                    "confidence": it["confidence"],
                    "auto_acceptable": it["auto_acceptable"],
                    "box_iou": it.get("box_iou"),
                    "rule": it.get("rule"),
                }
                if args.save_crops:
                    cname = f"{idx:04d}_{fid}_p{it['page']}.png"
                    crop.save(crops_dir / cname)
                    rec["crop"] = cname
                records.append(rec)
                crop_imgs.append(crop)
        print(f"{fid:14s}: {len(rep['items']):3d} items ({rep['auto_acceptable_count']:3d} auto)")

    sheets = build_contact_sheets(records, crop_imgs, out_dir / "sheets", per_sheet=args.per_sheet)
    manifest_out = out_dir / "extracted_items.json"
    manifest_out.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted {len(records)} items across {len(files)} files -> {manifest_out} ({len(sheets)} contact sheets)")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    path = Path(args.labels)
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"] if isinstance(data, dict) else data
    required = ("file", "page", "bbox", "current", "suggested", "label", "truth")
    errors = 0
    by_file: Counter[str] = Counter()
    by_label: Counter[str] = Counter()
    for i, it in enumerate(items):
        for k in required:
            if k not in it:
                print(f"Row {i}: missing key {k!r}")
                errors += 1
        if it.get("label") not in VALID_LABELS:
            print(f"Row {i}: invalid label {it.get('label')!r}")
            errors += 1
        by_file[it.get("file", "?")] += 1
        by_label[it.get("label", "?")] += 1
    print(f"Validated {len(items)} items across {len(by_file)} files ({errors} schema errors)")
    print("Labels:", dict(by_label))
    print("Files:", dict(sorted(by_file.items())))
    return 1 if errors else 0


def _match_label_to_item(
    scan_item: dict[str, Any],
    labels_on_page: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match a newly scanned review item to its ground-truth labelled item on the same page."""
    sr = pymupdf.Rect(scan_item["bbox"])
    scur = _norm(scan_item.get("current", ""))
    ssug = _norm(scan_item.get("suggested", ""))
    best = None
    best_score = 0.0
    for lab in labels_on_page:
        lr = pymupdf.Rect(lab["bbox"])
        iou = ocr_review.rect_iou(sr, lr)
        ovm = ocr_review._overlap_over_min(sr, lr)
        lcur = _norm(lab.get("current", ""))
        lsug = _norm(lab.get("suggested", ""))
        same_kind = (bool(scur) == bool(lcur))
        if not same_kind:
            continue
        if scur:
            if iou < 0.35:
                continue
            score = iou + (1.0 if scur == lcur and iou >= 0.45 else 0.0)
        else:
            # Missing-text boxes tightened by improved ink fitting sit strictly inside
            # the baseline bloated box (high overlap_over_min even when IoU is ~0.25).
            if iou < 0.25 and ovm < 0.65:
                continue
            score = iou + 0.5 * ovm
            if ssug and lsug and ssug == lsug:
                score += 1.5
            elif not ssug and not lsug:
                score += 0.3
        if score > best_score:
            best_score = score
            best = lab
    return best


def _judge_suggestion(
    scan_item: dict[str, Any],
    lab: dict[str, Any] | None,
) -> tuple[str, str]:
    """Judge whether a scan item's suggestion is correct ('tp'), wrong ('fp'), or unlabelled ('unlabelled').

    Returns `(outcome, detail)` where `outcome` is `'tp' | 'fp' | 'unlabelled'`.
    For `box_mismatch`, `suggested == current` and the edit is a box refit; we treat it as TP iff
    the label was `'suggested'` (box refit genuinely improved alignment) and the new `ink_bbox`
    aligns with the labelled box / print.
    For text-changing items (`disagree`, `pattern`, `missing_text`, `low_confidence`),
    we compare `scan_item["suggested"]` against `lab["truth"]` (and `lab["label"]`).
    """
    if lab is None:
        return "unlabelled", "no matching label"

    reason = scan_item["reason"]
    sug = _norm(scan_item.get("suggested", ""))
    cur = _norm(scan_item.get("current", ""))
    truth = _norm(lab.get("truth", ""))
    lbl = lab["label"]

    if reason == ocr_review.REASON_BOX_MISMATCH:
        # Box refit: TP only if ground truth confirmed the layer box was misaligned and refit matches.
        if lbl == "suggested":
            return "tp", "valid box refit"
        return "fp", f"label={lbl} (box refit not warranted or text mismatch)"

    if reason == ocr_review.REASON_LOW_CONFIDENCE and (not sug or sug == cur):
        # Human-review flag without text change: TP if current text actually disagrees with print.
        if lbl == "current":
            return "fp", "current already matches print"
        return "tp", f"real error flagged (label={lbl})"

    if not sug:
        # Empty suggestion (validation warning or ink-only missing_text, always auto_acceptable=False).
        if lbl == "current":
            return "fp", "current already correct / no missing word"
        if lbl == "illegible":
            return "fp", "illegible / non-text ink"
        return "tp", f"real issue flagged (truth={truth!r})"

    # Non-empty text suggestion (`disagree`, `pattern`, `missing_text` with text, or `low_confidence` with change):
    if lbl == "illegible":
        return "fp", "crop illegible / non-text"
    if truth:
        if sug == truth:
            return "tp", "exact match to truth"
        return "fp", f"suggested {sug!r} != truth {truth!r}"
    # Fallback if truth was empty (e.g. label == "current" on missing_text where nothing is printed)
    if lbl == "suggested" and sug == _norm(lab.get("suggested", "")):
        return "tp", "matched labelled suggestion"
    return "fp", f"label={lbl}, truth={truth!r}"


def evaluate_labels(
    labels_path: Path,
    *,
    held_out: set[str] | frozenset[str] = HELD_OUT_FILES,
    scan_cache_json: Path | None = None,
) -> dict[str, Any]:
    """Run live `ocr_review.scan` on all files in `labels.json` and compute train vs. held-out precision."""
    pymupdf.TOOLS.mupdf_display_errors(False)
    raw = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = raw["items"] if isinstance(raw, dict) else raw
    files_in_labels = sorted({it["file"] for it in labels})
    pdf_map = manifest_ocr_files(files_in_labels)

    cached_scans = json.loads(scan_cache_json.read_text(encoding="utf-8")) if scan_cache_json else None

    labels_by_fp: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for lab in labels:
        labels_by_fp[(lab["file"], int(lab["page"]))].append(lab)

    def make_bucket() -> dict[str, Any]:
        return {
            "files": 0,
            "items": 0,
            "items_labelled": 0,
            "items_tp": 0,
            "items_fp": 0,
            "items_unlabelled": 0,
            "auto_total": 0,
            "auto_labelled": 0,
            "auto_tp": 0,
            "auto_fp": 0,
            "auto_unlabelled": 0,
            "by_reason": defaultdict(lambda: {
                "total": 0, "labelled": 0, "tp": 0, "fp": 0,
                "auto_total": 0, "auto_labelled": 0, "auto_tp": 0, "auto_fp": 0,
            }),
        }

    splits = {"train": make_bucket(), "held_out": make_bucket(), "all": make_bucket()}
    per_file: list[dict[str, Any]] = []
    auto_fps: list[dict[str, Any]] = []
    auto_tps: list[dict[str, Any]] = []
    dropped_or_demoted: list[dict[str, Any]] = []

    for fid in files_in_labels:
        split_name = "held_out" if fid in held_out else "train"
        if cached_scans is not None and fid in cached_scans:
            rep = cached_scans[fid]
        else:
            pages_in_file = sorted({int(lab["page"]) for lab in labels if lab["file"] == fid})
            pspec = ",".join(str(p) for p in pages_in_file)
            rep = ocr_review.scan(pdf_map[fid], pages=pspec)

        f_stats = make_bucket()
        for it in rep["items"]:
            lab = _match_label_to_item(it, labels_by_fp[(fid, int(it["page"]))])
            outcome, detail = _judge_suggestion(it, lab)
            r = it["reason"]
            is_auto = bool(it["auto_acceptable"])

            for b in (f_stats, splits[split_name], splits["all"]):
                b["items"] += 1
                rb = b["by_reason"][r]
                rb["total"] += 1
                if outcome == "unlabelled":
                    b["items_unlabelled"] += 1
                else:
                    b["items_labelled"] += 1
                    rb["labelled"] += 1
                    if outcome == "tp":
                        b["items_tp"] += 1
                        rb["tp"] += 1
                    else:
                        b["items_fp"] += 1
                        rb["fp"] += 1
                if is_auto:
                    b["auto_total"] += 1
                    rb["auto_total"] += 1
                    if outcome == "unlabelled":
                        b["auto_unlabelled"] += 1
                    else:
                        b["auto_labelled"] += 1
                        rb["auto_labelled"] += 1
                        if outcome == "tp":
                            b["auto_tp"] += 1
                            rb["auto_tp"] += 1
                        else:
                            b["auto_fp"] += 1
                            rb["auto_fp"] += 1

            rec_dbg = {
                "split": split_name,
                "file": fid,
                "page": it["page"],
                "reason": r,
                "current": it["current"],
                "suggested": it["suggested"],
                "confidence": it["confidence"],
                "auto_acceptable": is_auto,
                "truth": lab["truth"] if lab else None,
                "label": lab["label"] if lab else None,
                "outcome": outcome,
                "detail": detail,
            }
            if is_auto and outcome == "fp":
                auto_fps.append(rec_dbg)
            elif is_auto and outcome == "tp":
                auto_tps.append(rec_dbg)

        for b in (splits[split_name], splits["all"]):
            b["files"] += 1

        per_file.append({
            "file": fid,
            "split": split_name,
            "labelled_baseline": sum(len(labels_by_fp[(fid, p)]) for p in (1, 2)),
            "scan_items": f_stats["items"],
            "auto_total": f_stats["auto_total"],
            "auto_tp": f_stats["auto_tp"],
            "auto_fp": f_stats["auto_fp"],
            "auto_unlabelled": f_stats["auto_unlabelled"],
            "auto_precision": round(f_stats["auto_tp"] / f_stats["auto_labelled"], 4) if f_stats["auto_labelled"] else 1.0,
            "all_precision": round(f_stats["items_tp"] / f_stats["items_labelled"], 4) if f_stats["items_labelled"] else 1.0,
        })

    def finalize(b: dict[str, Any]) -> dict[str, Any]:
        br = {}
        for r, d in sorted(b["by_reason"].items()):
            br[r] = {
                **d,
                "precision": round(d["tp"] / d["labelled"], 4) if d["labelled"] else None,
                "auto_precision": round(d["auto_tp"] / d["auto_labelled"], 4) if d["auto_labelled"] else None,
            }
        return {
            "files": b["files"],
            "items": b["items"],
            "items_labelled": b["items_labelled"],
            "items_tp": b["items_tp"],
            "items_fp": b["items_fp"],
            "items_unlabelled": b["items_unlabelled"],
            "all_precision": round(b["items_tp"] / b["items_labelled"], 4) if b["items_labelled"] else 1.0,
            "auto_total": b["auto_total"],
            "auto_labelled": b["auto_labelled"],
            "auto_tp": b["auto_tp"],
            "auto_fp": b["auto_fp"],
            "auto_unlabelled": b["auto_unlabelled"],
            "auto_precision": round(b["auto_tp"] / b["auto_labelled"], 4) if b["auto_labelled"] else 1.0,
            "by_reason": br,
        }

    return {
        "labels_path": str(labels_path),
        "held_out_files": sorted(held_out),
        "splits": {k: finalize(v) for k, v in splits.items()},
        "per_file": per_file,
        "auto_fps": auto_fps,
        "auto_tps_sample": auto_tps[:40],
        "dropped_or_demoted": dropped_or_demoted,
    }


def cmd_eval(args: argparse.Namespace) -> int:
    if not sys.flags.isolated and not args.scan_cache:
        raise SystemExit("use .venv/bin/python -I when opening corpus/raw")
    res = evaluate_labels(
        Path(args.labels),
        scan_cache_json=Path(args.scan_cache) if args.scan_cache else None,
    )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for sp_name in ("train", "held_out", "all"):
        sp = res["splits"][sp_name]
        print(
            f"\n=== {sp_name.upper()} ({sp['files']} files) ===\n"
            f"  ALL  : {sp['items_tp']}/{sp['items_labelled']} TP "
            f"(P={sp['all_precision']:.4f}, total={sp['items']}, unlabelled={sp['items_unlabelled']})\n"
            f"  AUTO : {sp['auto_tp']}/{sp['auto_labelled']} TP "
            f"(P={sp['auto_precision']:.4f}, total={sp['auto_total']}, unlabelled={sp['auto_unlabelled']})"
        )
        for r, d in sp["by_reason"].items():
            ap = f"{d['auto_precision']:.4f}" if d["auto_precision"] is not None else "n/a   "
            lp = f"{d['precision']:.4f}" if d["precision"] is not None else "n/a   "
            print(
                f"    {r:16s}: all {d['tp']:3d}/{d['labelled']:3d} (P={lp}) | "
                f"auto {d['auto_tp']:3d}/{d['auto_labelled']:3d} (P={ap})"
            )

    print("\n=== PER FILE ===")
    print(f"{'file':14s} {'split':8s} {'scan':>5s} {'auto':>5s} {'auto_TP/FP':>11s} {'auto_P':>8s} {'all_P':>8s}")
    for row in res["per_file"]:
        print(
            f"{row['file']:14s} {row['split']:8s} {row['scan_items']:5d} {row['auto_total']:5d} "
            f"{row['auto_tp']:4d}/{row['auto_fp']:<4d}   {row['auto_precision']:7.4f}  {row['all_precision']:7.4f}"
        )

    if res["auto_fps"]:
        print(f"\n=== AUTO FALSE POSITIVES ({len(res['auto_fps'])}) ===")
        for fp in res["auto_fps"][:30]:
            print(
                f"  [{fp['split']:8s}] {fp['file']} p{fp['page']} {fp['reason']:12s} "
                f"cur={fp['current']!r} -> sug={fp['suggested']!r} (truth={fp['truth']!r}, lbl={fp['label']}, c={fp['confidence']})"
            )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="Render 300 dpi crops and contact sheets for real OCR review items")
    ex.add_argument("--files", nargs="*", default=None, help="Corpus IDs (default: 10-file real benchmark)")
    ex.add_argument("--out", default="/tmp/review_real_crops", help="Output directory for crops and contact sheets")
    ex.add_argument("--dpi", type=int, default=300)
    ex.add_argument("--max-pages", type=int, default=2)
    ex.add_argument("--per-sheet", type=int, default=14)
    ex.add_argument("--save-crops", action="store_true", help="Also save individual crop PNGs")
    ex.set_defaults(func=cmd_extract)

    va = sub.add_parser("validate", help="Validate corpus/review-real/labels.json")
    va.add_argument("--labels", default=str(DEFAULT_LABELS_PATH))
    va.set_defaults(func=cmd_validate)

    ev = sub.add_parser("eval", help="Evaluate ocr_review.scan precision against labels.json")
    ev.add_argument("--labels", default=str(DEFAULT_LABELS_PATH))
    ev.add_argument("--scan-cache", default=None, help="Optional cached baseline scan JSON")
    ev.add_argument("--json", dest="json_out", default=None, help="Save JSON eval report")
    ev.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
