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


def _cmd_edit_printed(args: argparse.Namespace) -> int:
    from .clone_edit import edit_printed

    try:
        report = edit_printed(
            args.pdf,
            args.output,
            args.page,
            args.rect,
            args.text,
            align=args.align,
            ocr=not args.no_ocr,
            font_class=args.font_class,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"edit-printed failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False))
    return 0


def _cmd_policy_create(args: argparse.Namespace) -> int:
    from . import policy as pol_mod

    try:
        if args.fields:
            with open(args.fields, encoding="utf-8-sig") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict) and "fields" in raw:
                issuer = args.issuer if args.issuer else str(raw.get("issuer", ""))
                created = str(raw.get("created", ""))
                pol = pol_mod.create_from_fields(args.pdf, raw["fields"], issuer=issuer, created=created)
            elif isinstance(raw, list):
                pol = pol_mod.create_from_fields(args.pdf, raw, issuer=args.issuer)
            else:
                raise ValueError("fields JSON must be a list of fields or a policy object with 'fields'")
        else:
            pol = pol_mod.create_from_fields(args.pdf, None, issuer=args.issuer, ocr=args.ocr)
        info = pol_mod.embed(args.pdf, args.output, pol)
        if args.policy_out:
            pol.save_json(args.policy_out)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"policy create failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"embedded policy ({info['fields']} field(s), issuer={info['issuer']!r}) -> {info['output']}\n"
        f"  policy_base: {info['policy_base']}"
    )
    if args.policy_out:
        print(f"  policy_json: {args.policy_out}")
    return 0


def _cmd_policy_show(args: argparse.Namespace) -> int:
    from . import policy as pol_mod

    try:
        pol = pol_mod.read(args.pdf)
        base = pol_mod.read_policy_base(args.pdf)
    except (ValueError, OSError) as exc:
        print(f"policy show failed: {exc}", file=sys.stderr)
        return 1

    if pol is None:
        print(f"no embedded policy found in {args.pdf}", file=sys.stderr)
        return 1

    if args.json:
        print(pol.to_json(indent=2))
        return 0

    print(f"Policy v{pol.version}: issuer={pol.issuer!r} created={pol.created} fields={len(pol.fields)}")
    if base:
        print(f"  policy_base: {base}")
    for pf in pol.fields:
        flags = []
        if pf.required:
            flags.append("required")
        if pf.max_len is not None:
            flags.append(f"max_len={pf.max_len}")
        if pf.pattern is not None:
            flags.append(f"pattern={pf.pattern!r}")
        extra = f" ({', '.join(flags)})" if flags else ""
        print(f"  p{pf.page} {pf.kind:<8} {pf.name:<16} rect={[round(v, 1) for v in pf.rect]}{extra}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from . import verify as ver_mod

    try:
        report = ver_mod.verify(
            args.pdf,
            policy=args.policy,
            zoom=args.zoom,
            dilate_pt=args.dilate,
            diff_png=args.png,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"verify failed: {exc}", file=sys.stderr)
        return 1

    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
            fh.write("\n")

    if args.json:
        json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        tag = "PASS" if report["ok"] else report["status"].upper()
        print(f"{tag}: {report['summary']} ({report['file']})")
        pol = report.get("policy")
        if pol:
            print(f"  policy: issuer={pol['issuer']!r} fields={pol['field_count']} base={pol.get('policy_base') or '-'}")
        revs = report["revisions"]
        print(f"  revisions: {revs['count']} (history_present={revs['history_present']}, policy_intact={revs['policy_intact']})")
        for v in report["violations"]:
            print(f"  - [{v['code']}] {v['message']}")
            for reg in v.get("regions", []):
                print(f"      region p{reg['page']} rect={reg['rect']} pixels={reg['pixels']} max_diff={reg['max_diff']}")
        for png in report["diff_pngs"]:
            print(f"  diff_png: {png}")

    return 0 if report["ok"] else 1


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
    ep = sub.add_parser(
        "edit-printed",
        help="replace printed text on a scanned page by cloning same-page glyphs (always logged)",
    )
    ep.add_argument("pdf")
    ep.add_argument("--page", type=int, required=True)
    ep.add_argument("--rect", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ep.add_argument("--text", required=True)
    ep.add_argument("-o", "--output", required=True)
    ep.add_argument("--align", choices=("auto", "left", "right", "center"), default="auto")
    ep.add_argument("--no-ocr", action="store_true", help="do not run local OCR when the page has no text layer")
    ep.add_argument("--font-class", choices=("serif", "sans"), default=None,
                    help="fallback font class for characters missing on the page")
    ep.set_defaults(func=_cmd_edit_printed)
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
    pol = sub.add_parser("policy", help="create or inspect an agency editable-region policy embedded in a PDF")
    pol_sub = pol.add_subparsers(dest="policy_cmd", required=True)
    pc = pol_sub.add_parser("create", help="embed an editable-region policy into a PDF (incremental save)")
    pc.add_argument("pdf", help="source PDF file")
    pc.add_argument("-o", "--output", required=True, help="output PDF path with embedded policy")
    pc.add_argument("--issuer", default="", help="issuing agency label")
    pc_src = pc.add_mutually_exclusive_group()
    pc_src.add_argument("--fields", help="JSON file with fields list or policy definition")
    pc_src.add_argument("--detect", action="store_true", help="auto-detect fillable fields from the PDF")
    pc.add_argument("--ocr", action="store_true", help="run local OCR when auto-detecting fields on image-only scans")
    pc.add_argument("--policy-out", help="optional path to also save the policy JSON")
    pc.set_defaults(func=_cmd_policy_create)
    ps = pol_sub.add_parser("show", help="display the embedded policy of a PDF")
    ps.add_argument("pdf", help="PDF file to inspect")
    ps.add_argument("--json", action="store_true", help="output policy as JSON")
    ps.set_defaults(func=_cmd_policy_show)
    vf = sub.add_parser("verify", help="verify a submitted PDF against its agency editable-region policy")
    vf.add_argument("pdf", help="submitted PDF file to verify")
    vf.add_argument("--policy", help="optional reference policy JSON file")
    vf.add_argument("--report", help="write JSON verification report to this file")
    vf.add_argument("--png", help="write PNG(s) highlighting unauthorized changes outside allowed regions")
    vf.add_argument("--zoom", type=float, default=2.0, help="render zoom factor for pixel comparison (default: 2.0)")
    vf.add_argument("--dilate", type=float, default=1.0, help="allowed-rect border dilation in pt (default: 1.0)")
    vf.add_argument("--json", action="store_true", help="print JSON report to stdout")
    vf.set_defaults(func=_cmd_verify)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
