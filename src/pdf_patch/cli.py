"""pdf-patch command line."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

import pymupdf

from . import inspector
from .i18n import LANGUAGES, catalog, cli_language, current_language, diagnostic, language, tr
from .scan_types import ScanRefusal


def _yes_no(value: bool | None) -> str:
    if value is None:
        return tr("cli.unknown")
    return tr("cli.yes" if value else "cli.no")


def _kind(kind: str) -> str:
    group = "ui" if kind in ("cell", "free", "gap", "underline", "checkbox", "sans", "serif") else "term"
    return tr(f"{group}.{kind}")


def _failed(command: str, exc: Exception) -> int:
    reason = tr(".".join(("ui", exc.code))) if isinstance(exc, ScanRefusal) else diagnostic(exc)
    print(tr("cli.failed", command=command, reason=reason), file=sys.stderr)
    return 1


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
    print(tr("cli.survey", file=s["file"], pages=s["pages"], producer=summ["producer"]))
    flags = [tr("term." + k) for k in ("encrypted", "signed") if summ[k]]
    if s.get("repaired"):
        flags.append(tr("term.repaired"))
    if flags:
        print(tr("cli.flags", flags=", ".join(flags)))
    for p in s["page_list"][:args.show_pages]:
        imgs = [tr("cli.image", filters="+".join(im["filters"]) or tr("cli.raw"),
                   mask=tr("cli.mask") if im["imagemask"] else "", dpi=min(im["dpi"]),
                   width=im["width"], height=im["height"], bpc=im["bpc"]) for im in p["images"][:3]]
        extra = tr("cli.more", count=p["n_images"] - 3) if p["n_images"] > 3 else ""
        print(tr("cli.page", page=p["page"] + 1, kind=_kind(p["kind"]), rotation=p["rotation"],
                 visible=p["visible_chars"], hidden=p["hidden_chars"],
                 types="/".join(map(_kind, p["hidden_kinds"])), images=", ".join(imgs), extra=extra))
    for f in s.get("fonts", [])[:8]:
        print(tr("cli.font", name=f.get("basefont"), embedded=_yes_no(f.get("embedded")), digits=f.get("digits", "-")))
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
            print(tr("cli.field", id=f.id, kind=_kind(f.kind), label=f.label[:10],
                     rect=[round(v) for v in f.rect], font=st.get("font_name", "")[:14],
                     size=st.get("size_pt", "-"), family=_kind(st["font_class"]) if st.get("font_class") else "-"))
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
    fields = None
    if args.profile:
        from .profile import fill_inputs

        fields, values, erase = fill_inputs(args.pdf, values, erase, ocr=args.ocr)
        if not values:
            print(tr("cli.profileUnmatched"), file=sys.stderr)
            return 2
    if not values:
        print(tr("cli.emptyFill"), file=sys.stderr)
        return 2
    try:
        report = fl.fill(args.pdf, args.output, values, fields=fields, erase=erase, ocr=args.ocr)
    except TypeError as exc:
        if "ocr" not in str(exc):
            raise
        report = fl.fill(args.pdf, args.output, values, fields=fields, erase=erase)
    for r in report:
        mode = _kind(r["mode"]) if "mode" in r else diagnostic(r["skipped"])
        print(tr("cli.fill", field=r["field"], label=r["label"][:10], mode=mode, font=r["font"],
                 fallback="" if r["font_exact"] else tr("ui.fallback"), size=r.get("size", "-")))
    print(tr("cli.written", path=args.output))
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    from . import ui

    if args.output and not args.pdf:
        print(tr("cli.uiOutput"), file=sys.stderr)
        return 2
    out = args.output or (ui.default_output_path(args.pdf) if args.pdf else None)
    options = {"allow_ocr": False} if args.no_ocr else {}
    try:
        ui.serve(args.pdf, out, open_browser=not args.no_browser, ocr=args.ocr, **options)
    except ui.UIError as exc:
        print(tr("cli.failed", command=args.cmd, reason=str(exc)), file=sys.stderr)
        return 1
    return 0


def _cmd_ocr_models(args: argparse.Namespace) -> int:
    from . import ocr

    if args.fetch:
        status = ocr.model_status(verify_sha256=False)
        if not status["installed"]:
            print(tr("err.packages"), file=sys.stderr)
            return 1
        if not args.json:
            print(tr("cli.fetchProgress"), flush=True)
            for model in status["models"]:
                print(tr("cli.path", path=model["path"]))
                print(tr("cli.url", url=model["url"]), flush=True)
        results = ocr.fetch_models(stream=io.StringIO())
        if args.json:
            print(json.dumps(results, ensure_ascii=False, indent=1))
        else:
            for model in results:
                print(tr("cli.model", role=_kind(model["role"]), name=model["name"], state=model["sha256"]))
                print(tr("cli.path", path=model["path"]))
            print(tr("cli.modelsReady", n=len(results)))
        return 0

    status = ocr.model_status()
    if args.json:
        print(json.dumps(status, ensure_ascii=False, indent=1))
        return 0
    if not status["installed"]:
        print(tr("cli.modelsMissing", missing=", ".join(status["missing_packages"])))
        print(tr("cli.install"))
        return 0
    print(tr("cli.modelDir", path=status["model_dir"]))
    models = status["models"]
    n_ok = sum(m["present"] and m["sha256_ok"] is not False for m in models)
    print(tr("cli.ready" if status["ready"] else "cli.incomplete", ok=n_ok, total=len(models)))
    for m in models:
        state = tr("cli.missing")
        if m["present"]:
            checks = {True: "cli.shaOk", False: "cli.shaMismatch", None: "cli.noSha"}
            state = tr("cli.present", size=m["size"], check=tr(checks[m["sha256_ok"]]))
        print(tr("cli.model", role=_kind(m["role"]), name=m["name"], state=state))
        print(tr("cli.path", path=m["path"]))
        print(tr("cli.url", url=m["url"]))
    return 0


def _cmd_edit(args: argparse.Namespace) -> int:
    from .native_edit import edit_text

    try:
        report = edit_text(args.pdf, args.output, args.page, args.rect, args.text, align=args.align)
    except (ValueError, OSError, RuntimeError) as exc:
        return _failed("edit", exc)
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
        return _failed("edit-printed", exc)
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
                print(tr("cli.policyInput"), file=sys.stderr)
                return 1
        else:
            pol = pol_mod.create_from_fields(args.pdf, None, issuer=args.issuer, ocr=args.ocr)
        info = pol_mod.embed(args.pdf, args.output, pol)
        if args.policy_out:
            pol.save_json(args.policy_out)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        return _failed("policy create", exc)

    print(tr("cli.embedded", **info))
    print(tr("cli.base", base=info["policy_base"]))
    if args.policy_out:
        print(tr("cli.policyPath", path=args.policy_out))
    return 0


def _cmd_policy_show(args: argparse.Namespace) -> int:
    from . import policy as pol_mod

    try:
        pol = pol_mod.read(args.pdf)
        base = pol_mod.read_policy_base(args.pdf)
    except (ValueError, OSError) as exc:
        return _failed("policy show", exc)

    if pol is None:
        print(tr("cli.noPolicy", path=args.pdf), file=sys.stderr)
        return 1

    if args.json:
        print(pol.to_json(indent=2))
        return 0

    print(tr("cli.policy", version=pol.version, issuer=pol.issuer, created=pol.created, count=len(pol.fields)))
    if base:
        print(tr("cli.base", base=base))
    for pf in pol.fields:
        flags = []
        if pf.required:
            flags.append(tr("cli.required"))
        if pf.max_len is not None:
            flags.append(tr("cli.maxLen", n=pf.max_len))
        if pf.pattern is not None:
            flags.append(tr("cli.pattern", pattern=pf.pattern))
        extra = f" ({', '.join(flags)})" if flags else ""
        print(tr("cli.policyField", page=pf.page, kind=_kind(pf.kind), name=pf.name,
                 rect=[round(v, 1) for v in pf.rect], extra=extra))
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
        return _failed("verify", exc)

    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
            fh.write("\n")

    if args.json:
        json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        status = "failedStatus" if report["status"] == "failed" else report["status"]
        if "cli." + status not in catalog(current_language()):
            status = "unverifiable"
        summary = tr("cli.verified") if report["ok"] else tr("cli.violations", count=len(report["violations"]))
        print(tr("cli.result", status=tr("cli." + status), summary=summary, file=report["file"]))
        pol = report.get("policy")
        if pol:
            print(tr("cli.verifyPolicy", issuer=pol["issuer"], field_count=pol["field_count"], base=pol.get("policy_base") or "-"))
        revs = report["revisions"]
        print(tr("cli.revisions", count=revs["count"], history=_yes_no(revs["history_present"]),
                 intact=_yes_no(revs["policy_intact"])))
        for v in report["violations"]:
            key = "vcode." + v["code"]
            reason = tr(key) if key in catalog(current_language()) else diagnostic(v["message"])
            where = " · ".join(str(x) for x in (v.get("field"), v.get("page") and tr("cli.pageShort", page=v["page"])) if x)
            print(tr("cli.violation", code=v["code"], reason=reason + (f" ({where})" if where else "")))
            for reg in v.get("regions", []):
                print(tr("cli.region", **reg))
        for png in report["diff_pngs"]:
            print(tr("cli.diff", path=png))

    return 0 if report["ok"] else 1


class _Formatter(argparse.HelpFormatter):
    def add_usage(self, usage, actions, groups, prefix=None):
        super().add_usage(usage, actions, groups, prefix=tr("help.usage") if prefix is None else prefix)


class _Parser(argparse.ArgumentParser):
    def __init__(self, **kwargs):
        super().__init__(**kwargs, add_help=False, formatter_class=_Formatter, allow_abbrev=False)
        self._positionals.title = tr("help.positionals")
        self._optionals.title = tr("help.options")
        self.add_argument("-h", "--help", action="help", help=tr("help.help"))
        self.add_argument("--lang", choices=LANGUAGES, help=tr("help.lang"))

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, tr("help.error", prog=self.prog, message=diagnostic(message)) + "\n")


def _run(argv: list[str]) -> int:
    from . import batch, kformat, ocr_review, profile, stamp
    from .assets import samples

    ap = _Parser(prog="pdf-patch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for feature in (stamp, kformat, profile, batch, samples, ocr_review):
        feature.add_parser(sub)
    a = sub.add_parser("inspect", help=tr("help.inspect"))
    a.add_argument("pdf", help=tr("help.pdf"))
    a.add_argument("--json", action="store_true", help=tr("help.jsonReport"))
    a.add_argument("--max-pages", type=int, default=300, help=tr("help.maxPages"))
    a.add_argument("--show-pages", type=int, default=5, help=tr("help.showPages"))
    a.set_defaults(func=_cmd_inspect)
    r = sub.add_parser("region", help=tr("help.region"))
    r.add_argument("pdf", help=tr("help.pdf"))
    r.add_argument("--page", type=int, default=1, help=tr("help.page"))
    r.add_argument("--rect", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"), help=tr("help.rect"))
    r.set_defaults(func=_cmd_region)
    fd = sub.add_parser("fields", help=tr("help.fields"))
    fd.add_argument("pdf", help=tr("help.pdf"))
    fd.add_argument("--page", type=int, default=0, help=tr("help.page"))
    fd.add_argument("-o", "--output", help=tr("help.fieldsOut"))
    fd.add_argument("--preview", help=tr("help.preview"))
    fd.add_argument("--ocr", action="store_true", help=tr("help.ocr"))
    fd.set_defaults(func=_cmd_fields)
    fi = sub.add_parser("fill", help=tr("help.fill"))
    fi.add_argument("pdf", help=tr("help.pdf"))
    fi.add_argument("-o", "--output", required=True, help=tr("help.output"))
    fi.add_argument("--set", action="append", metavar="LABEL_OR_ID=VALUE", help=tr("help.set"))
    fi.add_argument("--values", help=tr("help.values"))
    fi.add_argument("--erase", action="append", metavar="LABEL_OR_ID",
                    help=tr("help.erase"))
    fi.add_argument("--ocr", action="store_true", help=tr("help.ocr"))
    fi.add_argument("--profile", action="store_true", help=tr("help.fillProfile"))
    fi.set_defaults(func=_cmd_fill)
    ed = sub.add_parser("edit", help=tr("help.edit"))
    ed.add_argument("pdf", help=tr("help.pdf"))
    ed.add_argument("--page", type=int, required=True, help=tr("help.page"))
    ed.add_argument("--rect", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"), help=tr("help.rect"))
    ed.add_argument("--text", required=True, help=tr("help.text"))
    ed.add_argument("-o", "--output", required=True, help=tr("help.output"))
    ed.add_argument("--align", choices=("auto", "left", "right", "center"), default="auto", help=tr("help.align"))
    ed.set_defaults(func=_cmd_edit)
    ep = sub.add_parser(
        "edit-printed",
        help=tr("help.editPrinted"),
    )
    ep.add_argument("pdf", help=tr("help.pdf"))
    ep.add_argument("--page", type=int, required=True, help=tr("help.page"))
    ep.add_argument("--rect", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"), help=tr("help.rect"))
    ep.add_argument("--text", required=True, help=tr("help.text"))
    ep.add_argument("-o", "--output", required=True, help=tr("help.output"))
    ep.add_argument("--align", choices=("auto", "left", "right", "center"), default="auto", help=tr("help.align"))
    ep.add_argument("--no-ocr", action="store_true", help=tr("help.noOcr"))
    ep.add_argument("--font-class", choices=("serif", "sans"), default=None,
                    help=tr("help.fontClass"))
    ep.set_defaults(func=_cmd_edit_printed)
    u = sub.add_parser("ui", help=tr("help.ui"))
    u.add_argument("pdf", nargs="?", help=tr("help.uiPdf"))
    u.add_argument("-o", "--output", help=tr("help.uiOut"))
    u.add_argument("--no-browser", action="store_true", help=tr("help.noBrowser"))
    recognition = u.add_mutually_exclusive_group()
    recognition.add_argument("--no-ocr", action="store_true", help=tr("help.noOcr"))
    recognition.add_argument("--ocr", action="store_true", help=tr("help.ocr"))
    u.set_defaults(func=_cmd_ui)
    om = sub.add_parser("ocr-models", help=tr("help.models"))
    om.add_argument("--fetch", action="store_true", help=tr("help.fetch"))
    om.add_argument("--json", action="store_true", help=tr("help.jsonStatus"))
    om.set_defaults(func=_cmd_ocr_models)
    pol = sub.add_parser("policy", help=tr("help.policy"))
    pol_sub = pol.add_subparsers(dest="policy_cmd", required=True)
    pc = pol_sub.add_parser("create", help=tr("help.create"))
    pc.add_argument("pdf", help=tr("help.pdf"))
    pc.add_argument("-o", "--output", required=True, help=tr("help.policyPdf"))
    pc.add_argument("--issuer", default="", help=tr("help.issuer"))
    pc_src = pc.add_mutually_exclusive_group()
    pc_src.add_argument("--fields", help=tr("help.fieldsJson"))
    pc_src.add_argument("--detect", action="store_true", help=tr("help.detect"))
    pc.add_argument("--ocr", action="store_true", help=tr("help.ocr"))
    pc.add_argument("--policy-out", help=tr("help.policyOut"))
    pc.set_defaults(func=_cmd_policy_create)
    ps = pol_sub.add_parser("show", help=tr("help.show"))
    ps.add_argument("pdf", help=tr("help.inspectPdf"))
    ps.add_argument("--json", action="store_true", help=tr("help.jsonPolicy"))
    ps.set_defaults(func=_cmd_policy_show)
    vf = sub.add_parser("verify", help=tr("help.verify"))
    vf.add_argument("pdf", help=tr("help.submitted"))
    vf.add_argument("--policy", help=tr("help.reference"))
    vf.add_argument("--report", help=tr("help.report"))
    vf.add_argument("--png", help=tr("help.png"))
    vf.add_argument("--zoom", type=float, default=2.0, help=tr("help.zoom"))
    vf.add_argument("--dilate", type=float, default=1.0, help=tr("help.dilate"))
    vf.add_argument("--json", action="store_true", help=tr("help.jsonReport"))
    vf.set_defaults(func=_cmd_verify)
    args = ap.parse_args(argv)
    try:
        if args.cmd != "ui" and getattr(args, "ocr", False):
            from .ocr import available

            if not available():
                print(tr("cli.ocrUnavailable"), file=sys.stderr)
                args.ocr = False
        return args.func(args)
    except (ValueError, OSError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        return _failed(args.cmd, exc)


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    argv = list(sys.argv[1:] if argv is None else argv)
    explicit = None
    for i, arg in enumerate(argv):
        if arg == "--":
            break
        if arg == "--lang" and i + 1 < len(argv):
            explicit = argv[i + 1]
        elif arg.startswith("--lang="):
            explicit = arg.partition("=")[2]
    with language(cli_language(explicit)):
        return _run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
