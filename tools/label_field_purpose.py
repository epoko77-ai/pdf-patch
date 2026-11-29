"""Render, validate, and evaluate the Korean form field-purpose dataset.

Companion tool for `corpus/field-purpose/labels.json`.

Subcommands:
    render   -- Render annotated pages (detected fields, visible boxes, missed blanks)
                for visual inspection. Requires `python -I`.
    validate -- Verify `corpus/field-purpose/labels.json` schema, split integrity
                (zero template-family leakage across train/held_out), and counts.
    eval     -- Evaluate `pdf_patch.fields` purpose classification and
                `detect_fields(..., purpose="applicant")` on train and held-out forms
                (native forms and optional `--scanned` variants in `corpus/scanned-forms/`).

Usage (use isolated Python `-I` when opening `corpus/raw`):
    .venv/bin/python -I tools/label_field_purpose.py validate
    .venv/bin/python -I tools/label_field_purpose.py render --out /tmp/field_purpose_renders
    .venv/bin/python -I tools/label_field_purpose.py eval --scanned --ocr
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import pymupdf

from pdf_patch import fields as fl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS_PATH = ROOT / "corpus" / "field-purpose" / "labels.json"
VALID_PURPOSES = ("applicant", "office", "signature", "checkbox", "not_a_field")
APPLICANT_PURPOSES = frozenset({"applicant", "signature", "checkbox"})
VALID_SOURCES = ("detected", "visible_box", "missed_applicant")


def _rect_overlap_min(a: list[float], b: list[float]) -> float:
    ra, rb = pymupdf.Rect(a), pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    return abs(inter) / max(1e-6, min(abs(ra), abs(rb)))


def _rect_iou(a: list[float], b: list[float]) -> float:
    ra, rb = pymupdf.Rect(a), pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    ia = abs(inter)
    ua = abs(ra) + abs(rb) - ia
    return ia / max(1e-6, ua)


def _skew_rect(r: list[float], deg: float, width: float, height: float) -> list[float]:
    """Mirror `tools/make_forms.py:skew_rect` without importing tools/ under `python -I`."""
    cx, cy = width / 2.0, height / 2.0
    rad = math.radians(-deg)
    ca, sa = math.cos(rad), math.sin(rad)
    pts = [(r[0], r[1]), (r[2], r[1]), (r[0], r[3]), (r[2], r[3])]
    out = [
        (cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca)
        for x, y in pts
    ]
    return [
        round(min(p[0] for p in out), 2),
        round(min(p[1] for p in out), 2),
        round(max(p[0] for p in out), 2),
        round(max(p[1] for p in out), 2),
    ]


def load_dataset(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "items" in raw:
        return raw
    # Expand compact per-form/per-page `boxes` schema into flat `items` + normalized `forms`.
    forms: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    for fm in raw.get("forms", []):
        fid = fm["form_id"]
        page_nums: list[int] = []
        for pg in fm.get("pages", []):
            p1 = int(pg["page"])
            page_nums.append(p1)
            for row in pg.get("boxes", []):
                src = row[0]
                kind = row[1]
                rect = row[2]
                purpose = row[3]
                label = row[4] if len(row) > 4 else ""
                note = row[5] if len(row) > 5 else ""
                items.append({
                    "form_id": fid,
                    "pdf": fm["pdf"],
                    "page": p1,
                    "source": src,
                    "det_id": None,
                    "kind": kind,
                    "rect": rect,
                    "label": label,
                    "purpose": purpose,
                    "note": note,
                })
        forms.append({**{k: v for k, v in fm.items() if k != "pages"}, "pages": page_nums})
    return {**raw, "forms": forms, "items": items}


def cmd_validate(args: argparse.Namespace) -> int:
    data = load_dataset(Path(args.labels))
    forms = data.get("forms", [])
    items = data.get("items", [])
    held_out = set(data.get("held_out_forms", []))

    errors = 0
    form_ids: set[str] = set()
    families_by_split: dict[str, set[str]] = {"train": set(), "held_out": set()}
    split_of: dict[str, str] = {}

    for fm in forms:
        fid = fm.get("form_id")
        if not fid or fid in form_ids:
            print(f"ERROR: duplicate or missing form_id {fid!r}")
            errors += 1
            continue
        form_ids.add(fid)
        sp = fm.get("split")
        if sp not in ("train", "held_out"):
            print(f"ERROR: form {fid} has invalid split {sp!r}")
            errors += 1
            continue
        if (sp == "held_out") != (fid in held_out):
            print(f"ERROR: form {fid} split={sp!r} disagrees with held_out_forms")
            errors += 1
        split_of[fid] = sp
        fam = fm.get("family")
        if not fam:
            print(f"ERROR: form {fid} missing family")
            errors += 1
        else:
            families_by_split[sp].add(fam)

    leaked = families_by_split["train"] & families_by_split["held_out"]
    if leaked:
        print(f"ERROR: template-family leakage across train/held_out: {sorted(leaked)}")
        errors += 1

    if len(forms) < 20:
        print(f"ERROR: expected >= 20 forms, found {len(forms)}")
        errors += 1

    required_item_keys = ("form_id", "page", "source", "kind", "rect", "purpose")
    counts_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    source_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    for idx, it in enumerate(items):
        for k in required_item_keys:
            if k not in it:
                print(f"ERROR: item #{idx} missing key {k!r}")
                errors += 1
        fid = it.get("form_id")
        if fid not in form_ids:
            print(f"ERROR: item #{idx} unknown form_id {fid!r}")
            errors += 1
            continue
        if it.get("purpose") not in VALID_PURPOSES:
            print(f"ERROR: item #{idx} invalid purpose {it.get('purpose')!r}")
            errors += 1
        if it.get("source") not in VALID_SOURCES:
            print(f"ERROR: item #{idx} invalid source {it.get('source')!r}")
            errors += 1
        rect = it.get("rect")
        if not (isinstance(rect, list) and len(rect) == 4 and rect[2] > rect[0] and rect[3] > rect[1]):
            print(f"ERROR: item #{idx} invalid rect {rect!r}")
            errors += 1
        sp = split_of[fid]
        counts_by_split[sp][it.get("purpose", "?")] += 1
        source_by_split[sp][it.get("source", "?")] += 1

    n_train = sum(1 for fm in forms if fm.get("split") == "train")
    n_held = sum(1 for fm in forms if fm.get("split") == "held_out")
    n_scans = sum(len(fm.get("scanned_variants", [])) for fm in forms)
    print(f"Forms: {len(forms)} total ({n_train} train / {n_held} held_out, {n_scans} scanned variants)")
    print(f"Items: {len(items)} total ({errors} schema/split errors)")
    for sp in ("train", "held_out"):
        print(f"  {sp:8s} sources : {dict(source_by_split[sp])}")
        print(f"  {sp:8s} purposes: {dict(counts_by_split[sp])}")
    return 1 if errors else 0


def cmd_render(args: argparse.Namespace) -> int:
    if not sys.flags.isolated:
        raise SystemExit("use .venv/bin/python -I when opening corpus/raw")
    pymupdf.TOOLS.mupdf_display_errors(False)
    data = load_dataset(Path(args.labels))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = set(args.forms or [])
    items_by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for it in data["items"]:
        items_by_page[(it["form_id"], it["page"])].append(it)

    purpose_colors = {
        "applicant": (0, 155, 0),
        "signature": (0, 0, 225),
        "checkbox": (0, 130, 245),
        "office": (210, 80, 0),
        "not_a_field": (150, 100, 175),
    }

    written = 0
    for fm in data["forms"]:
        fid = fm["form_id"]
        if selected and fid not in selected:
            continue
        pdf_path = ROOT / fm["pdf"]
        with pymupdf.open(pdf_path) as doc:
            for p1 in fm["pages"]:
                page = doc[p1 - 1]
                scale = float(args.scale)
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
                img = cv2.cvtColor(
                    np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy(),
                    cv2.COLOR_RGB2BGR,
                )
                for idx, it in enumerate(items_by_page[(fid, p1)], 1):
                    x0, y0, x1, y1 = [int(round(v * scale)) for v in it["rect"]]
                    c = purpose_colors.get(it["purpose"], (0, 0, 0))
                    thick = 2 if it["source"] == "detected" else 1
                    cv2.rectangle(img, (x0, y0), (x1, y1), c, thick)
                    prefix = {"detected": "D", "visible_box": "V", "missed_applicant": "M"}[it["source"]]
                    tag = f"{prefix}{idx:02d}:{it['purpose'][:3]}"
                    cv2.putText(img, tag, (x0 + 2, max(10, y0 + 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, c, 1)
                out_path = out_dir / f"{fid}_p{p1:03d}.png"
                cv2.imwrite(str(out_path), img)
                written += 1
    print(f"Rendered {written} annotated pages -> {out_dir}")
    return 0


def _match_detected_to_truth(det: list[fl.Field], truth_items: list[dict[str, Any]]) -> list[tuple[fl.Field, dict[str, Any] | None]]:
    """Match detected fields to labelled items on the same page by geometry."""
    used: set[int] = set()
    pairs: list[tuple[fl.Field, dict[str, Any] | None]] = []
    # Match exact detected-source items first, then fallback to any item (for scans).
    for f in det:
        best_idx, best_score = -1, 0.0
        for idx, t in enumerate(truth_items):
            if idx in used:
                continue
            iou = _rect_iou(f.rect, t["rect"])
            ovm = _rect_overlap_min(f.rect, t["rect"])
            if iou < 0.35 and ovm < 0.60:
                continue
            score = iou + 0.3 * ovm
            if t.get("source") == "detected":
                score += 0.25
            if (f.kind == "checkbox") == (t.get("kind") == "checkbox"):
                score += 0.15
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            used.add(best_idx)
            pairs.append((f, truth_items[best_idx]))
        else:
            pairs.append((f, None))
    return pairs


def _binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    cm: dict[str, Counter[str]] = defaultdict(Counter)
    exact = 0
    errors: list[dict[str, Any]] = []
    for r in records:
        t = r["true_purpose"]
        p = r["pred_purpose"]
        cm[t][p] += 1
        if t == p:
            exact += 1
        t_app = t in APPLICANT_PURPOSES
        p_app = p in APPLICANT_PURPOSES
        if t_app and p_app:
            tp += 1
        elif not t_app and p_app:
            fp += 1
            errors.append({**r, "error_type": f"FP:{t}->{p}"})
        elif t_app and not p_app:
            fn += 1
            errors.append({**r, "error_type": f"FN:{t}->{p}"})
        else:
            tn += 1
            if t != p:
                errors.append({**r, "error_type": f"CLASS:{t}->{p}"})
        if t_app and p_app and t != p:
            errors.append({**r, "error_type": f"SUBCLASS:{t}->{p}"})

    per_class = {}
    for cls in VALID_PURPOSES:
        ctp = cm[cls][cls]
        cfp = sum(cm[other][cls] for other in VALID_PURPOSES if other != cls)
        cfn = sum(cm[cls][other] for other in VALID_PURPOSES if other != cls)
        per_class[cls] = {
            "support": ctp + cfn,
            "tp": ctp,
            "fp": cfp,
            "fn": cfn,
            "precision": round(ctp / (ctp + cfp), 4) if (ctp + cfp) else 1.0,
            "recall": round(ctp / (ctp + cfn), 4) if (ctp + cfn) else 1.0,
        }

    return {
        "count": len(records),
        "applicant_binary": _binary_metrics(tp, fp, fn, tn),
        "exact_5class_acc": round(exact / max(1, len(records)), 4),
        "per_class": per_class,
        "confusion": {k: dict(v) for k, v in cm.items()},
        "errors": errors,
    }


def cmd_eval(args: argparse.Namespace) -> int:
    if not sys.flags.isolated:
        raise SystemExit("use .venv/bin/python -I when opening corpus/raw")
    pymupdf.TOOLS.mupdf_display_errors(False)
    data = load_dataset(Path(args.labels))

    items_by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for it in data["items"]:
        items_by_page[(it["form_id"], it["page"])].append(it)

    has_box_classifier = hasattr(fl, "classify_field_purpose")
    native_det_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    native_vis_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_form_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missed_counts: dict[str, int] = Counter()
    scan_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    scan_by_variant: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for fm in data["forms"]:
        fid = fm["form_id"]
        split = fm["split"]
        if args.split != "all" and split != args.split:
            continue
        pdf_path = ROOT / fm["pdf"]
        with pymupdf.open(pdf_path) as doc:
            for p1 in fm["pages"]:
                pno = p1 - 1
                page_truth = items_by_page[(fid, p1)]
                missed_counts[split] += sum(1 for t in page_truth if t["source"] == "missed_applicant")
                det = fl.detect_fields(doc, pno, signatures=True, purpose=None)
                det_app = fl.detect_fields(doc, pno, signatures=True, purpose="applicant")
                app_ids = {f.id for f in det_app}

                det_truth = [t for t in page_truth if t["source"] == "detected"]
                for f, truth in _match_detected_to_truth(det, det_truth):
                    if truth is None:
                        continue
                    pred = getattr(f, "purpose", "checkbox" if f.kind == "checkbox" else ("signature" if f.kind == "sign" else "applicant"))
                    # Consistency check: purpose="applicant" filter must agree with Field.purpose
                    assert (f.id in app_ids) == (pred in APPLICANT_PURPOSES), (fid, f.id, pred)
                    rec = {
                        "form_id": fid,
                        "split": split,
                        "page": p1,
                        "source": "detected",
                        "det_id": f.id,
                        "kind": f.kind,
                        "rect": f.rect,
                        "label": f.label,
                        "true_purpose": truth["purpose"],
                        "pred_purpose": pred,
                        "confidence": getattr(f, "purpose_confidence", 0.0),
                        "reason": getattr(f, "reason", ""),
                        "note": truth.get("note", ""),
                    }
                    native_det_records[split].append(rec)
                    native_vis_records[split].append(rec)
                    per_form_records[fid].append(rec)

                if has_box_classifier:
                    vis_truth = [t for t in page_truth if t["source"] == "visible_box"]
                    if vis_truth:
                        probes = [
                            fl.Field(f"v{i}", p1, "cell", list(t["rect"]), label=t.get("label", ""))
                            for i, t in enumerate(vis_truth, 1)
                        ]
                        fl.classify_field_purpose(doc, pno, probes)
                        for probe, t in zip(probes, vis_truth):
                            native_vis_records[split].append({
                                "form_id": fid,
                                "split": split,
                                "page": p1,
                                "source": "visible_box",
                                "det_id": None,
                                "kind": t["kind"],
                                "rect": t["rect"],
                                "label": t.get("label", ""),
                                "true_purpose": t["purpose"],
                                "pred_purpose": probe.purpose,
                                "confidence": probe.purpose_confidence,
                                "reason": probe.reason,
                                "note": t.get("note", ""),
                            })

        if args.scanned:
            for sv in fm.get("scanned_variants", []):
                sp = ROOT / sv["pdf"]
                if not sp.is_file():
                    continue
                src_truth = items_by_page[(fid, sv["source_page"])]
                with pymupdf.open(sp) as sdoc:
                    W, H = sdoc[0].rect.width, sdoc[0].rect.height
                    mapped_truth = [
                        {**t, "rect": _skew_rect(t["rect"], sv["skew"], W, H)}
                        for t in src_truth
                    ]
                    sdet = fl.detect_fields(sdoc, 0, ocr=args.ocr, signatures=True, purpose=None)
                for f, truth in _match_detected_to_truth(sdet, mapped_truth):
                    if truth is None:
                        continue
                    pred = getattr(f, "purpose", "checkbox" if f.kind == "checkbox" else ("signature" if f.kind == "sign" else "applicant"))
                    rec = {
                        "form_id": f"{fid}:{sv['variant']}",
                        "base_form": fid,
                        "variant": sv["variant"],
                        "split": split,
                        "page": 1,
                        "source": "scanned_detected",
                        "det_id": f.id,
                        "kind": f.kind,
                        "rect": f.rect,
                        "label": f.label,
                        "true_purpose": truth["purpose"],
                        "pred_purpose": pred,
                        "confidence": getattr(f, "purpose_confidence", 0.0),
                        "reason": getattr(f, "reason", ""),
                        "note": truth.get("note", ""),
                    }
                    scan_records[split].append(rec)
                    scan_by_variant[(split, sv["variant"])].append(rec)

    report: dict[str, Any] = {"native_detected": {}, "native_all_visible": {}, "per_form": {}, "scanned": {}}

    print("=== NATIVE FORMS — DETECTED FIELDS ===")
    for sp in ("train", "held_out"):
        if not native_det_records[sp]:
            continue
        s = _summarize_records(native_det_records[sp])
        b = s["applicant_binary"]
        e2e_rec = b["tp"] / max(1, b["tp"] + b["fn"] + missed_counts[sp])
        s["end_to_end_applicant_recall"] = round(e2e_rec, 4)
        s["missed_applicant_fields"] = missed_counts[sp]
        report["native_detected"][sp] = s
        print(
            f"  {sp:8s}: N={s['count']:3d} | applicant P={b['precision']:.4f} R={b['recall']:.4f} F1={b['f1']:.4f} "
            f"(TP={b['tp']} FP={b['fp']} FN={b['fn']} TN={b['tn']}) | "
            f"5-class acc={s['exact_5class_acc']:.4f} | e2e R={e2e_rec:.4f} (missed={missed_counts[sp]})"
        )
        for cls in VALID_PURPOSES:
            pc = s["per_class"][cls]
            print(f"    {cls:11s}: sup={pc['support']:3d} P={pc['precision']:.3f} R={pc['recall']:.3f}")

    if has_box_classifier:
        print("\n=== NATIVE FORMS — ALL VISIBLE BOXES (detected + shaded/label/frame boxes) ===")
        for sp in ("train", "held_out"):
            if not native_vis_records[sp]:
                continue
            s = _summarize_records(native_vis_records[sp])
            b = s["applicant_binary"]
            report["native_all_visible"][sp] = s
            print(
                f"  {sp:8s}: N={s['count']:4d} | applicant P={b['precision']:.4f} R={b['recall']:.4f} F1={b['f1']:.4f} "
                f"(TP={b['tp']} FP={b['fp']} FN={b['fn']} TN={b['tn']}) | 5-class acc={s['exact_5class_acc']:.4f}"
            )

    print("\n=== PER FORM (NATIVE DETECTED) ===")
    for fm in data["forms"]:
        fid = fm["form_id"]
        recs = per_form_records.get(fid)
        if not recs:
            continue
        s = _summarize_records(recs)
        b = s["applicant_binary"]
        report["per_form"][fid] = {"split": fm["split"], **b, "exact_5class_acc": s["exact_5class_acc"]}
        print(
            f"  [{fm['split']:8s}] {fid:15s}: N={s['count']:3d} TP={b['tp']:3d} FP={b['fp']:2d} FN={b['fn']:2d} TN={b['tn']:2d} "
            f"P={b['precision']:.3f} R={b['recall']:.3f} 5cls={s['exact_5class_acc']:.3f}"
        )

    if args.scanned:
        print(f"\n=== SCANNED FORMS (corpus/scanned-forms, ocr={args.ocr}) ===")
        for sp in ("train", "held_out"):
            if not scan_records[sp]:
                continue
            s = _summarize_records(scan_records[sp])
            b = s["applicant_binary"]
            report["scanned"][sp] = s
            print(
                f"  {sp:8s}: N={s['count']:4d} | applicant P={b['precision']:.4f} R={b['recall']:.4f} F1={b['f1']:.4f} "
                f"(TP={b['tp']} FP={b['fp']} FN={b['fn']} TN={b['tn']}) | 5-class acc={s['exact_5class_acc']:.4f}"
            )
            for variant in ("jpeg300", "jpeg300-ocr", "ccitt200"):
                vrecs = scan_by_variant.get((sp, variant))
                if not vrecs:
                    continue
                vs = _summarize_records(vrecs)
                vb = vs["applicant_binary"]
                report["scanned"][f"{sp}:{variant}"] = vs
                print(
                    f"    {variant:12s}: N={vs['count']:3d} P={vb['precision']:.4f} R={vb['recall']:.4f} "
                    f"(TP={vb['tp']} FP={vb['fp']} FN={vb['fn']} TN={vb['tn']}) 5cls={vs['exact_5class_acc']:.4f}"
                )

    print("\n=== TOP ERRORS (HELD-OUT NATIVE DETECTED) ===")
    ho_errs = report["native_detected"].get("held_out", {}).get("errors", [])
    by_kind = Counter((e["error_type"], e["note"]) for e in ho_errs)
    for (etype, note), cnt in by_kind.most_common(15):
        ex = next(e for e in ho_errs if e["error_type"] == etype and e["note"] == note)
        print(
            f"  {cnt:2d}x {etype:26s} ({note}) e.g. {ex['form_id']} p{ex['page']} {ex['det_id']} "
            f"lbl={ex['label']!r} reason={ex['reason']!r}"
        )

    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report -> {args.json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="validate labels.json schema and splits")
    p_val.add_argument("--labels", default=str(DEFAULT_LABELS_PATH))

    p_ren = sub.add_parser("render", help="render annotated form pages for visual inspection")
    p_ren.add_argument("--labels", default=str(DEFAULT_LABELS_PATH))
    p_ren.add_argument("--out", required=True)
    p_ren.add_argument("--scale", type=float, default=1.6)
    p_ren.add_argument("--forms", nargs="*")

    p_ev = sub.add_parser("eval", help="evaluate field purpose classification")
    p_ev.add_argument("--labels", default=str(DEFAULT_LABELS_PATH))
    p_ev.add_argument("--split", choices=("all", "train", "held_out"), default="all")
    p_ev.add_argument("--scanned", action="store_true", help="also evaluate corpus/scanned-forms variants")
    p_ev.add_argument("--ocr", action="store_true", help="enable local OCR on scanned variants")
    p_ev.add_argument("--json", help="optional path to write JSON evaluation summary")

    args = parser.parse_args()
    if args.cmd == "validate":
        return cmd_validate(args)
    if args.cmd == "render":
        return cmd_render(args)
    return cmd_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
