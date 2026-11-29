"""pdf-patch command line."""

from __future__ import annotations

import argparse
import json
import os
import sys

import pymupdf

from . import inspector


def _configure_stdio() -> None:
    """Use UTF-8 on Windows stdio so Korean text/JSON does not fail under cp949/cp1252."""
    if not sys.platform.startswith("win"):
        return
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError, OSError):
                pass


def _cmd_inspect(args: argparse.Namespace) -> int:
    s = inspector.survey(args.pdf, max_pages=args.max_pages)
    if args.json:
        json.dump(s, sys.stdout, ensure_ascii=False, indent=1, default=str)
        print()
        return 0
    summ = inspector.summarize(s)
    print(f"{s['file']}: {s['pages']} page(s), producer={summ['producer']!r}")
    flags = [k for k in ("encrypted", "signed") if summ[k]]
    if s.get("repaired"):
        flags.append("repaired")
    if flags:
        print("  flags:", ", ".join(flags))
    for p in s["page_list"][: args.show_pages]:
        imgs = ", ".join(
            f"{'+'.join(im['filters']) or 'raw'} {im['bpc']}bpc{' mask' if im['imagemask'] else ''} {im['width']}x{im['height']} @{min(im['dpi']):.0f}dpi"
            for im in p["images"][:3]
        )
        extra = f" (+{p['n_images'] - 3} more)" if p["n_images"] > 3 else ""
        print(f"  p{p['page'] + 1}: {p['kind']:<22} rot={p['rotation']:<3} vis={p['visible_chars']:<5} hidden={p['hidden_chars']:<5}{'/'.join(p['hidden_kinds'])} imgs: {imgs}{extra}")
    if s.get("fonts"):
        for f in s["fonts"][:8]:
            print(f"  font {f.get('basefont')}: embedded={f.get('embedded')} digits={f.get('digits', '-')!r}")
    return 0


def _cmd_region(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    with pymupdf.open(args.pdf) as doc:
        page = doc[args.page - 1]
        info = inspector.classify_region(doc, page, pymupdf.Rect(*args.rect))
    json.dump(asdict(info), sys.stdout, ensure_ascii=False, indent=1, default=str)
    print()
    return 0


def _cmd_fields(args: argparse.Namespace) -> int:
    from . import fields as fl

    with pymupdf.open(args.pdf) as doc:
        pages = range(doc.page_count) if not args.page else [args.page - 1]
        allf = []
        for pno in pages:
            try:
                fs = fl.detect_fields(doc, pno, ocr=args.ocr)
            except TypeError as exc:
                if "ocr" not in str(exc):
                    raise
                fs = fl.detect_fields(doc, pno)
            allf.extend(fs)
            if args.preview:
                stem, ext = os.path.splitext(args.preview)
                out = args.preview if len(pages) == 1 else f"{stem}-p{pno + 1}{ext or '.png'}"
                fl.preview(doc, pno, fs, out)
    data = [f.to_dict() for f in allf]
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
    else:
        for f in allf:
            st = f.style
            print(f"{f.id:<9} {f.kind:<9} {f.label[:10]:<10} rect={[round(v) for v in f.rect]} "
                  f"font={st.get('font_name', '')[:14]!r} size={st.get('size_pt')} class={st.get('font_class')}")
    return 0


def _cmd_fill(args: argparse.Namespace) -> int:
    from . import fill as fl

    values: dict[str, str] = {}
    if args.values:
        with open(args.values, encoding="utf-8-sig") as fh:
            values.update(json.load(fh))
    for kv in args.set or []:
        k, _, v = kv.partition("=")
        values[k] = v
    erase = set(args.erase or [])
    for k in erase:
        values.setdefault(k, "")
    if not values:
        print("nothing to fill: use --set LABEL_OR_ID=VALUE or --values file.json", file=sys.stderr)
        return 2
    try:
        report = fl.fill(args.pdf, args.output, values, erase=erase, ocr=args.ocr)
    except TypeError as exc:
        if "ocr" not in str(exc):
            raise
        report = fl.fill(args.pdf, args.output, values, erase=erase)
    for r in report:
        print(f"{r['field']:<9} {r['label'][:10]:<10} {r.get('mode', r.get('skipped', '')):<12} "
              f"font={r['font']}{'' if r['font_exact'] else ' (fallback)'} size={r.get('size')}")
    print(f"-> {args.output} (original kept as previous revision)")
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    from . import ui

    if args.pdf:
        out = args.output or ui.default_output_path(args.pdf)
        ui.serve(args.pdf, out, open_browser=not args.no_browser, ocr=args.ocr)
        return 0
    if args.output:
        print("ui: -o/--output requires a PDF path (without a file, use the browser Download button)", file=sys.stderr)
        return 2
    ui.serve(None, None, open_browser=not args.no_browser, ocr=args.ocr)
    return 0


def _cmd_ocr_models(args: argparse.Namespace) -> int:
    from . import ocr

    if args.fetch:
        try:
            results = ocr.fetch_models()
        except (RuntimeError, OSError) as exc:
            print(f"ocr-models --fetch failed: {exc}", file=sys.stderr)
            return 1
        if args.json:
            json.dump(results, sys.stdout, ensure_ascii=False, indent=1)
            print()
        else:
            print(f"OCR models ready ({len(results)}/{len(results)} verified).")
        return 0

    status = ocr.model_status()
    if args.json:
        json.dump(status, sys.stdout, ensure_ascii=False, indent=1)
        print()
        return 0
    if not status["installed"]:
        missing = ", ".join(status["missing_packages"])
        print(f"OCR extra is not installed (missing: {missing}).")
        print('Install with: pip install "pdf-patch[ocr]"')
        return 0
    print(f"OCR model directory: {status['model_dir']}")
    n_ok = sum(1 for m in status["models"] if m["present"] and m["sha256_ok"] is not False)
    n_tot = len(status["models"])
    if status["ready"]:
        print(f"Status: ready ({n_ok}/{n_tot} models present)")
    else:
        print(f"Status: incomplete ({n_ok}/{n_tot} models ready) — run `pdf-patch ocr-models --fetch`")
    for m in status["models"]:
        if m["present"]:
            chk = "sha256 ok" if m["sha256_ok"] else ("sha256 MISMATCH" if m["sha256_ok"] is False else "no checksum")
            state = f"present ({m['size']:,} bytes, {chk})"
        else:
            state = "MISSING"
        print(f"  [{m['role']}] {m['name']}: {state}")
        print(f"        path: {m['path']}")
        print(f"        url : {m['url']}")
    return 0


def _cmd_edit(args: argparse.Namespace) -> int:
    from .native_edit import edit_text

    try:
        report = edit_text(args.pdf, args.output, args.page, args.rect, args.text, align=args.align)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"edit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    ap = argparse.ArgumentParser(prog="pdf-patch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect", help="survey PDF structure (scan / OCR layer / native text)")
    a.add_argument("pdf")
    a.add_argument("--json", action="store_true")
    a.add_argument("--max-pages", type=int, default=300)
    a.add_argument("--show-pages", type=int, default=5)
    a.set_defaults(func=_cmd_inspect)
    r = sub.add_parser("region", help="classify which edit route applies to a region")
    r.add_argument("pdf")
    r.add_argument("--page", type=int, default=1)
    r.add_argument("--rect", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    r.set_defaults(func=_cmd_region)
    fd = sub.add_parser("fields", help="detect fillable fields (cells, gaps, underlines, checkboxes)")
    fd.add_argument("pdf")
    fd.add_argument("--page", type=int, default=0)
    fd.add_argument("-o", "--output", help="write fields JSON")
    fd.add_argument("--preview", help="write a PNG with detected fields drawn")
    fd.add_argument("--ocr", action="store_true", help="run local OCR on scanned pages without a text layer")
    fd.set_defaults(func=_cmd_fields)
    fi = sub.add_parser("fill", help="type values into fields (by label or field id)")
    fi.add_argument("pdf")
    fi.add_argument("-o", "--output", required=True)
    fi.add_argument("--set", action="append", metavar="LABEL_OR_ID=VALUE")
    fi.add_argument("--values", help="JSON object {label_or_id: value}")
    fi.add_argument("--erase", action="append", metavar="LABEL_OR_ID",
                    help="scanned pages: clear existing ink in this field first (own entry / guide text); "
                         "without a value it only erases")
    fi.add_argument("--ocr", action="store_true", help="run local OCR on scanned pages without a text layer")
    fi.set_defaults(func=_cmd_fill)
    ed = sub.add_parser("edit", help="replace existing visible text on one baseline")
    ed.add_argument("pdf")
    ed.add_argument("--page", type=int, required=True)
    ed.add_argument("--rect", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ed.add_argument("--text", required=True)
    ed.add_argument("-o", "--output", required=True)
    ed.add_argument("--align", choices=("auto", "left", "right", "center"), default="auto")
    ed.set_defaults(func=_cmd_edit)
    u = sub.add_parser("ui", help="open the local fill/edit UI in a browser")
    u.add_argument("pdf", nargs="?", help="PDF file to open (omit to pick or drop a PDF in the browser)")
    u.add_argument("-o", "--output", help="output path when started with a PDF file")
    u.add_argument("--no-browser", action="store_true")
    u.add_argument("--ocr", action="store_true", help="run local OCR on scanned pages without a text layer")
    u.set_defaults(func=_cmd_ui)
    om = sub.add_parser("ocr-models", help="check local OCR model files (or download with --fetch)")
    om.add_argument("--fetch", action="store_true", help="download missing OCR models and verify size/SHA-256")
    om.add_argument("--json", action="store_true", help="output status as JSON")
    om.set_defaults(func=_cmd_ocr_models)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
