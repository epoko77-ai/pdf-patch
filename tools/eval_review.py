"""Quantitative evaluation harness for `pdf_patch.ocr_review`.

Measures on a generated review corpus (`tools/make_review_set.py`):
  - CER before / after `apply(..., accept="high", reorder=True)` (both non-space and spaced)
  - Review item count & precision (overall and per reason code)
  - Reading-order accuracy (Kendall's tau) before / after `--reorder`
  - Table-cell accuracy (grid match + exact cell text + cell CER)
  - Word-box IoU before / after box fitting
  - Hard invariants: 2x render pixel-exactness (max diff == 0) and byte-prefix incremental save

usage: .venv/bin/python -I tools/eval_review.py [corpus_dir] [--json out.json]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unicodedata
from typing import Any

import numpy as np
import pymupdf

from pdf_patch import ocr_review


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip())


def _levenshtein(a: str, b: str) -> int:
    """Space-efficient Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _cer(hyp: str, ref: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(hyp, ref) / len(ref)


def _kendall_tau(seq: list[int]) -> float:
    n = len(seq)
    if n < 2:
        return 1.0
    conc = disc = 0
    for i in range(n):
        si = seq[i]
        for j in range(i + 1, n):
            if seq[j] > si:
                conc += 1
            elif seq[j] < si:
                disc += 1
    denom = conc + disc
    return (conc - disc) / denom if denom else 1.0


def _overlap_over_min(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    denom = min(abs(a.width * a.height), abs(b.width * b.height))
    return float(abs(inter.width * inter.height) / denom) if denom > 1e-9 else 0.0


def _match_words_to_gt(
    words: list[ocr_review.WordBox],
    gt_words: list[dict[str, Any]],
) -> tuple[list[int], list[float], dict[int, list[int]]]:
    """Align extracted words (in stream order) to ground-truth words.

    Returns `(gt_orders_in_stream, word_ious, word_to_gt_indices)`.
    """
    gt_rects = [pymupdf.Rect(g["bbox"]) for g in gt_words]
    word_to_gt: dict[int, list[int]] = {}
    ious: list[float] = []
    used_gt_primary: set[int] = set()
    gt_orders: list[int] = []

    for wi, w in enumerate(words):
        wr = pymupdf.Rect(w.bbox)
        overlapping: list[tuple[float, int]] = []
        for gi, gr in enumerate(gt_rects):
            iou = ocr_review.rect_iou(wr, gr)
            ovm = _overlap_over_min(wr, gr)
            if iou >= 0.15 or ovm >= 0.45:
                overlapping.append((iou + 0.3 * ovm, gi))
        if not overlapping:
            word_to_gt[wi] = []
            continue
        overlapping.sort(key=lambda t: t[0], reverse=True)
        # Collect all GT words on the same line substantially covered by this OCR token.
        primary_gi = overlapping[0][1]
        best_line_y = (gt_rects[primary_gi].y0 + gt_rects[primary_gi].y1) / 2.0
        best_line_h = max(6.0, gt_rects[primary_gi].height)
        spanned = [
            gi for _, gi in overlapping
            if abs((gt_rects[gi].y0 + gt_rects[gi].y1) / 2.0 - best_line_y) <= 0.65 * best_line_h
            and _overlap_over_min(wr, gt_rects[gi]) >= 0.40
        ]
        spanned = sorted(set(spanned), key=lambda gi: gt_rects[gi].x0)
        word_to_gt[wi] = spanned

        # Union of spanned GT boxes represents the exact ground-truth box of this token.
        u = pymupdf.Rect(gt_rects[spanned[0]])
        for gi in spanned[1:]:
            u |= gt_rects[gi]
        ious.append(ocr_review.rect_iou(wr, u))

        # For Kendall tau, map each extracted word to its first unused GT word in reading order.
        for gi in spanned:
            if gi not in used_gt_primary:
                used_gt_primary.add(gi)
                gt_orders.append(int(gt_words[gi]["order"]))
                break

    return gt_orders, ious, word_to_gt


def _is_item_real_error(
    item: dict[str, Any],
    gt_words: list[dict[str, Any]],
    layer_words: list[ocr_review.WordBox],
) -> bool:
    """Determine objectively whether a scan review item corresponds to a real ground-truth error."""
    reason = item["reason"]
    ir = pymupdf.Rect(item["bbox"])
    gt_rects = [pymupdf.Rect(g["bbox"]) for g in gt_words]

    # Find GT words overlapping item["bbox"] on the same line.
    hits = [
        gi for gi, gr in enumerate(gt_rects)
        if ocr_review.rect_iou(ir, gr) >= 0.12 or _overlap_over_min(ir, gr) >= 0.35
    ]
    if reason == ocr_review.REASON_MISSING_TEXT:
        if not hits:
            return False
        # True positive if at least one overlapping GT word is genuinely uncovered by existing layer words.
        l_rects = [pymupdf.Rect(w.bbox) for w in layer_words]
        for gi in hits:
            gr = gt_rects[gi]
            covered = any(_overlap_over_min(gr, lr) >= 0.35 for lr in l_rects)
            if not covered:
                return True
        return False

    if not hits:
        # Hallucinated/spurious OCR token where no GT text exists -> real error!
        return True

    # Sort overlapping GT words along the dominant line.
    best_gi = max(hits, key=lambda gi: ocr_review.rect_iou(ir, gt_rects[gi]) + 0.3 * _overlap_over_min(ir, gt_rects[gi]))
    by = (gt_rects[best_gi].y0 + gt_rects[best_gi].y1) / 2.0
    bh = max(6.0, gt_rects[best_gi].height)
    same_line = sorted(
        [gi for gi in hits if abs((gt_rects[gi].y0 + gt_rects[gi].y1) / 2.0 - by) <= 0.7 * bh],
        key=lambda gi: gt_rects[gi].x0,
    )
    gt_union = pymupdf.Rect(gt_rects[same_line[0]])
    for gi in same_line[1:]:
        gt_union |= gt_rects[gi]

    if reason == ocr_review.REASON_BOX_MISMATCH:
        return ocr_review.rect_iou(ir, gt_union) < 0.55

    # Text error check (pattern / disagree / low_confidence)
    cur = _norm(item.get("current", "")).replace(" ", "")
    gt_joined = "".join(_norm(gt_words[gi]["text"]).replace(" ", "") for gi in same_line)
    if cur != gt_joined:
        # Check if `cur` is a clean sub-token of a single GT word (pure tokenization split, no char error).
        if len(same_line) == 1 and cur and cur in gt_joined:
            # Only NOT an error if other layer words supply the missing part of that GT word.
            other_on_gt = [
                w for w in layer_words
                if _overlap_over_min(pymupdf.Rect(w.bbox), gt_rects[same_line[0]]) >= 0.35
            ]
            other_on_gt.sort(key=lambda w: w.bbox[0])
            reconstructed = "".join(_norm(w.text).replace(" ", "") for w in other_on_gt)
            if reconstructed == gt_joined:
                return ocr_review.rect_iou(ir, gt_union) < 0.50
        return True
    # Text matches GT: still real error only if box was badly misaligned.
    return ocr_review.rect_iou(ir, gt_union) < 0.50


def _render_2x(path: Path) -> np.ndarray:
    with pymupdf.open(path) as doc:
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(2.0, 2.0), colorspace=pymupdf.csRGB, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def _eval_tables(export_tables: list[dict[str, Any]], gt_tables: list[dict[str, Any]]) -> dict[str, Any]:
    if not gt_tables:
        return {"gt_tables": 0, "det_tables": len(export_tables), "grid_exact": 0,
                "gt_cells": 0, "exact_cells": 0, "nospace_exact_cells": 0, "cell_edits": 0, "cell_chars": 0}
    grid_exact = 0
    gt_cells_n = 0
    exact_cells = 0
    nospace_exact_cells = 0
    cell_edits = 0
    cell_chars = 0

    for ti, gt in enumerate(gt_tables):
        gt_cells_n += len(gt["cells"])
        det = export_tables[ti] if ti < len(export_tables) else None
        if det and det["n_rows"] == gt["n_rows"] and det["n_cols"] == gt["n_cols"]:
            grid_exact += 1
        det_map = {(c["row"], c["col"]): _norm(c["text"]) for c in det["cells"]} if det else {}
        for gc in gt["cells"]:
            ref = _norm(gc["text"])
            hyp = det_map.get((gc["row"], gc["col"]), "")
            if hyp == ref:
                exact_cells += 1
            ref_ns, hyp_ns = ref.replace(" ", ""), hyp.replace(" ", "")
            if hyp_ns == ref_ns:
                nospace_exact_cells += 1
            cell_edits += _levenshtein(hyp_ns, ref_ns)
            cell_chars += len(ref_ns)

    return {
        "gt_tables": len(gt_tables),
        "det_tables": len(export_tables),
        "grid_exact": grid_exact,
        "gt_cells": gt_cells_n,
        "exact_cells": exact_cells,
        "nospace_exact_cells": nospace_exact_cells,
        "cell_edits": cell_edits,
        "cell_chars": cell_chars,
    }


def evaluate(corpus_dir: Path) -> dict[str, Any]:
    pdfs = sorted(corpus_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"no PDFs found in {corpus_dir}")

    t0 = time.perf_counter()
    per_doc: list[dict[str, Any]] = []
    cat_agg: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "pages": 0,
        "edits_before_ns": 0, "edits_after_ns": 0, "chars_ns": 0,
        "edits_before_sp": 0, "edits_after_sp": 0, "chars_sp": 0,
        "items": 0, "tp": 0, "auto": 0,
        "taus_before": [], "taus_after": [],
        "ious_before": [], "ious_after": [],
        "by_reason_total": defaultdict(int), "by_reason_tp": defaultdict(int),
        "gt_tables": 0, "det_tables": 0, "grid_exact": 0,
        "gt_cells": 0, "exact_cells": 0, "nospace_exact_cells": 0, "cell_edits": 0, "cell_chars": 0,
        "pixel_exact": 0, "prefix_ok": 0,
    })

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for pdf in pdfs:
            truth_path = pdf.with_suffix(".truth.json")
            if not truth_path.is_file():
                continue
            truth = json.loads(truth_path.read_text(encoding="utf-8"))
            cat = truth.get("category", "unknown")
            page_gt = truth["pages"][0]
            gt_words = page_gt["words"]
            gt_tables = page_gt.get("tables", [])

            # Before state
            with pymupdf.open(pdf) as doc:
                before_words = ocr_review.extract_layer_words(doc[0], visibility="hidden")
            before_img = _render_2x(pdf)
            before_bytes = pdf.read_bytes()

            # Scan & apply(accept="high", reorder=True)
            report = ocr_review.scan(pdf)
            out_pdf = tmp / f"{pdf.stem}.reviewed.pdf"
            apply_res = ocr_review.apply(pdf, out_pdf, report, accept="high", reorder=True)

            # After state + invariants
            after_img = _render_2x(out_pdf)
            max_px_diff = int(np.abs(before_img.astype(np.int16) - after_img.astype(np.int16)).max())
            prefix_ok = out_pdf.read_bytes().startswith(before_bytes)
            with pymupdf.open(out_pdf) as doc:
                after_words = ocr_review.extract_layer_words(doc[0], visibility="hidden")
            exp_after = ocr_review.export(out_pdf)

            # CER before / after
            ref_sp = " ".join(_norm(w["text"]) for w in gt_words)
            ref_ns = "".join(_norm(w["text"]).replace(" ", "") for w in gt_words)
            hyp_b_sp = " ".join(_norm(w.text) for w in before_words)
            hyp_b_ns = "".join(_norm(w.text).replace(" ", "") for w in before_words)
            hyp_a_sp = " ".join(_norm(w.text) for w in after_words)
            hyp_a_ns = "".join(_norm(w.text).replace(" ", "") for w in after_words)

            eb_ns, ea_ns = _levenshtein(hyp_b_ns, ref_ns), _levenshtein(hyp_a_ns, ref_ns)
            eb_sp, ea_sp = _levenshtein(hyp_b_sp, ref_sp), _levenshtein(hyp_a_sp, ref_sp)

            # Reading order (Kendall tau) & word-box IoU
            ord_b, ious_b, _ = _match_words_to_gt(before_words, gt_words)
            ord_a, ious_a, _ = _match_words_to_gt(after_words, gt_words)
            tau_b = _kendall_tau(ord_b)
            tau_a = _kendall_tau(ord_a)

            # Item precision
            items = report["items"]
            tp = 0
            r_tot: dict[str, int] = defaultdict(int)
            r_tp: dict[str, int] = defaultdict(int)
            for it in items:
                is_tp = _is_item_real_error(it, gt_words, before_words)
                r_tot[it["reason"]] += 1
                if is_tp:
                    tp += 1
                    r_tp[it["reason"]] += 1

            # Tables
            tab = _eval_tables(exp_after["pages"][0]["tables"], gt_tables)

            rec = {
                "id": pdf.stem,
                "category": cat,
                "layer_ocr_dpi": truth.get("layer_ocr_dpi"),
                "cer_before_ns": round(eb_ns / max(1, len(ref_ns)), 4),
                "cer_after_ns": round(ea_ns / max(1, len(ref_ns)), 4),
                "cer_before_sp": round(eb_sp / max(1, len(ref_sp)), 4),
                "cer_after_sp": round(ea_sp / max(1, len(ref_sp)), 4),
                "items": len(items),
                "tp": tp,
                "precision": round(tp / len(items), 4) if items else 1.0,
                "auto_accepted": report["auto_acceptable_count"],
                "applied_totals": apply_res["totals"],
                "tau_before": round(tau_b, 4),
                "tau_after": round(tau_a, 4),
                "iou_before": round(float(np.mean(ious_b)), 4) if ious_b else 0.0,
                "iou_after": round(float(np.mean(ious_a)), 4) if ious_a else 0.0,
                "tables": tab,
                "max_pixel_diff_2x": max_px_diff,
                "prefix_ok": prefix_ok,
            }
            per_doc.append(rec)

            for bucket in (cat, "_ALL"):
                a = cat_agg[bucket]
                a["pages"] += 1
                a["edits_before_ns"] += eb_ns
                a["edits_after_ns"] += ea_ns
                a["chars_ns"] += len(ref_ns)
                a["edits_before_sp"] += eb_sp
                a["edits_after_sp"] += ea_sp
                a["chars_sp"] += len(ref_sp)
                a["items"] += len(items)
                a["tp"] += tp
                a["auto"] += report["auto_acceptable_count"]
                a["taus_before"].append(tau_b)
                a["taus_after"].append(tau_a)
                a["ious_before"].extend(ious_b)
                a["ious_after"].extend(ious_a)
                for rk, rv in r_tot.items():
                    a["by_reason_total"][rk] += rv
                for rk, rv in r_tp.items():
                    a["by_reason_tp"][rk] += rv
                for tk in ("gt_tables", "det_tables", "grid_exact", "gt_cells", "exact_cells", "nospace_exact_cells", "cell_edits", "cell_chars"):
                    a[tk] += tab[tk]
                a["pixel_exact"] += int(max_px_diff == 0)
                a["prefix_ok"] += int(prefix_ok)

    def summarize(a: dict[str, Any]) -> dict[str, Any]:
        by_reason = {
            rk: {
                "count": a["by_reason_total"][rk],
                "tp": a["by_reason_tp"][rk],
                "precision": round(a["by_reason_tp"][rk] / max(1, a["by_reason_total"][rk]), 4),
            }
            for rk in sorted(a["by_reason_total"])
        }
        return {
            "pages": a["pages"],
            "cer_before_nospace": round(a["edits_before_ns"] / max(1, a["chars_ns"]), 4),
            "cer_after_nospace": round(a["edits_after_ns"] / max(1, a["chars_ns"]), 4),
            "cer_before_spaced": round(a["edits_before_sp"] / max(1, a["chars_sp"]), 4),
            "cer_after_spaced": round(a["edits_after_sp"] / max(1, a["chars_sp"]), 4),
            "items_total": a["items"],
            "items_per_page": round(a["items"] / max(1, a["pages"]), 2),
            "items_auto": a["auto"],
            "item_tp": a["tp"],
            "item_precision": round(a["tp"] / max(1, a["items"]), 4) if a["items"] else 1.0,
            "by_reason": by_reason,
            "kendall_tau_before": round(float(np.mean(a["taus_before"])), 4) if a["taus_before"] else 0.0,
            "kendall_tau_after": round(float(np.mean(a["taus_after"])), 4) if a["taus_after"] else 0.0,
            "word_iou_before": round(float(np.mean(a["ious_before"])), 4) if a["ious_before"] else 0.0,
            "word_iou_after": round(float(np.mean(a["ious_after"])), 4) if a["ious_after"] else 0.0,
            "table_grid_exact": f"{a['grid_exact']}/{a['gt_tables']}" if a["gt_tables"] else "n/a",
            "table_cell_exact": round(a["exact_cells"] / max(1, a["gt_cells"]), 4) if a["gt_cells"] else None,
            "table_cell_nospace": round(a["nospace_exact_cells"] / max(1, a["gt_cells"]), 4) if a["gt_cells"] else None,
            "table_cell_cer": round(a["cell_edits"] / max(1, a["cell_chars"]), 4) if a["cell_chars"] else None,
            "pixel_exact_pages": f"{a['pixel_exact']}/{a['pages']}",
            "prefix_ok_pages": f"{a['prefix_ok']}/{a['pages']}",
        }

    overall = summarize(cat_agg["_ALL"])
    by_category = {k: summarize(v) for k, v in sorted(cat_agg.items()) if k != "_ALL"}
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "corpus": str(corpus_dir),
        "elapsed_s": elapsed,
        "overall": overall,
        "by_category": by_category,
        "documents": per_doc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default="corpus/review")
    parser.add_argument("--json", dest="json_out", default=None, help="Write detailed JSON report to this path")
    args = parser.parse_args()

    res = evaluate(Path(args.directory))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ov = res["overall"]
    print(f"Evaluated {ov['pages']} pages in {res['elapsed_s']}s ({res['corpus']})\n")
    print(f"{'Category':<10} {'Pages':>5} {'CER_ns B->A':>16} {'CER_sp B->A':>16} {'Items(P)':>13} {'Tau B->A':>15} {'IoU B->A':>15} {'Tables':>10}")
    print("-" * 106)
    for cat, s in res["by_category"].items():
        tab_s = f"{s['table_cell_nospace']:.3f}" if s["table_cell_nospace"] is not None else "-"
        print(
            f"{cat:<10} {s['pages']:>5} "
            f"{s['cer_before_nospace']:.4f}->{s['cer_after_nospace']:.4f}  "
            f"{s['cer_before_spaced']:.4f}->{s['cer_after_spaced']:.4f}  "
            f"{s['items_total']:>4} ({s['item_precision']:.3f}) "
            f"{s['kendall_tau_before']:.3f}->{s['kendall_tau_after']:.3f}   "
            f"{s['word_iou_before']:.3f}->{s['word_iou_after']:.3f}   "
            f"{tab_s:>8}"
        )
    print("-" * 106)
    tab_ov = f"{ov['table_cell_nospace']:.3f}" if ov["table_cell_nospace"] is not None else "-"
    print(
        f"{'OVERALL':<10} {ov['pages']:>5} "
        f"{ov['cer_before_nospace']:.4f}->{ov['cer_after_nospace']:.4f}  "
        f"{ov['cer_before_spaced']:.4f}->{ov['cer_after_spaced']:.4f}  "
        f"{ov['items_total']:>4} ({ov['item_precision']:.3f}) "
        f"{ov['kendall_tau_before']:.3f}->{ov['kendall_tau_after']:.3f}   "
        f"{ov['word_iou_before']:.3f}->{ov['word_iou_after']:.3f}   "
        f"{tab_ov:>8}"
    )
    print(f"\nInvariants: pixel_exact@2x={ov['pixel_exact_pages']}, incremental_prefix={ov['prefix_ok_pages']}")
    print("Review items by reason:", json.dumps(ov["by_reason"], ensure_ascii=False))
    if ov["table_cell_exact"] is not None:
        print(f"Tables: grid_exact={ov['table_grid_exact']}, cell_exact={ov['table_cell_exact']:.4f}, "
              f"cell_nospace={ov['table_cell_nospace']:.4f}, cell_cer={ov['table_cell_cer']:.4f}")


if __name__ == "__main__":
    main()
