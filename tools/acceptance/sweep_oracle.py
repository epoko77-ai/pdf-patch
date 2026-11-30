"""Sweep both real handlers on identical clicks. Run with .venv/bin/python -I.

Example: tools/acceptance/sweep_oracle.py --site /tmp/site --output /tmp/sweep --plan /tmp/clicks.json --jobs 4
Create a release with tools/wasm_build.py first. Keep --plan unchanged across builds. Each JSONL row is independently resumable.
Use separate output directories for different builds. Pass --baseline DIR to compare complete runs.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from email.message import Message
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pymupdf as pdf

# A baseline checkout can be used alongside an updated editable install.
if os.environ.get("SWEEP_SOURCE"):
    sys.path.insert(0, os.environ["SWEEP_SOURCE"])
from pdf_patch import inspector, ocr, ui


def samples(file, *, describe=False):
    with pdf.open(file) as doc:
        pages = []
        for page in range(min(len(doc), 2)):
            pg = doc[page]
            native = [w for w in ui._native_words(pg) if any(c.isalnum() for c in w[4])]
            candidates = [(pdf.Rect(w[:4]) * pg.rotation_matrix, "text_layer", w[4]) for w in native]
            candidates = [(r, kind, token) for r, kind, token in candidates
                          if r.width > 1 and r.height > 1 and r in pg.rect]
            # Preserve the existing layer samples, then fill sparse or off-page
            # layers from visual observations. This also covers mixed pages.
            if len(candidates) < 5 and pg.get_image_info():
                observed = ocr.page_words(pg) if ocr.available() else []
                for w in observed:
                    r = pdf.Rect(w[:4]) * pg.rotation_matrix
                    center = (r.tl + r.br) / 2
                    if not r.is_empty and r in pg.rect and not any(center in b for b, _, _ in candidates):
                        candidates.append((r, "offline_ocr", w[4]))
                if len(candidates) < 5:
                    for w in ui._ink_words(pg):
                        r = pdf.Rect(w[:4])
                        if not any((r.tl + r.br) / 2 in b for b, _, _ in candidates):
                            candidates.append((r, "ink_only", None))
            count = min(5, len(candidates))
            points = []
            for i in range(count):
                r, kind, token = candidates[round(i * (len(candidates) - 1) / max(1, count - 1))]
                click = list((r.tl + r.br) / 2)
                points.append({"click": click, "source": kind, "text": token} if describe else click)
            pages.append(points)
        return pages


class Desktop:
    def __init__(self):
        self.session = ui.Session(defer_ocr=True)
        class Handler(ui.make_handler(self.session, "sweep", 1)):
            def send_response(self, code, message=None):
                self.status = code

            def send_header(self, key, value):
                pass

            def end_headers(self):
                pass

            def _error(self, exc):
                self.exception = f"{type(exc).__name__}: {exc}"
                return super()._error(exc)
        self.handler = Handler

    def call(self, route, body=None, file=None):
        req = self.handler.__new__(self.handler)
        raw = file.read_bytes() if file else json.dumps(body).encode()
        req.headers = Message()
        for k, v in {"Host": "127.0.0.1:1", "Content-Length": str(len(raw)), "X-Token": "sweep",
                     "Content-Type": "application/pdf" if file else "application/json",
                     "Accept-Language": "en"}.items():
            req.headers[k] = v
        req.path = "/api/" + route
        req.rfile, req.wfile = io.BytesIO(raw), io.BytesIO()
        (req.do_GET if body is None and file is None else req.do_POST)()
        if req.status >= 400:
            reason = getattr(req, "exception", req.wfile.getvalue().decode())
            if reason.startswith("TimeoutError:"):
                raise TimeoutError(reason)
            raise ValueError(reason)
        return req.wfile.getvalue() if route == "download" else json.loads(req.wfile.getvalue())

    def close(self):
        self.session.close()


class Browser:
    def __init__(self, site):
        self.proc = subprocess.Popen(["node", "--experimental-vm-modules", str(Path(__file__).with_name("sweep.mjs")),
                                      str(site)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def call(self, route, body=None, file=None):
        msg = {"route": route}
        if body is not None:
            msg["body"] = body
        if file:
            msg["file"] = str(file.resolve())
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"worker exited ({self.proc.poll()})")
        reply = json.loads(line)
        self.release = reply.get("release")
        data = reply["response"]
        if reply.get("status") != 200:
            detail = reply.get("exception") or data.get("error", str(data))
            error = ValueError(detail)
            error.code = data.get("code")
            error.response = data
            raise error
        return base64.b64decode(data["pdf"]) if route == "download" else data

    def close(self):
        self.proc.kill()
        self.proc.communicate()


def select(api, page, at, words, size, scanned):
    point = pdf.Point(at)
    word = next((w for w in words if point in pdf.Rect(w["rect"])), None)
    if word and word["text"] is not None:
        return word
    if not word and not scanned:
        raise ValueError("no click target")
    region = pdf.Rect(word["rect"]) if word else pdf.Rect(at[0]-42, at[1]-12, at[0]+42, at[1]+12) & pdf.Rect(0, 0, *size)
    context = [pdf.Rect(w["rect"]) for w in words if word and w["line"] == word["line"] and w["text"] is None
               and max(region.x0 - w["rect"][2], w["rect"][0] - region.x1) < region.height]
    clip = pdf.Rect(region)
    for r in context:
        clip |= r
    found = api.call("read-region", {"page": page, "rect": list(clip)})["words"]
    if not found:
        return {"rect": list(region), "text": "", "layer_rect": None}
    nearest = min(found, key=lambda w: point.distance_to(pdf.Rect(w["rect"])))
    if not word or len(context) > 1 or len(found) > 1:
        if not word or any(abs(nearest["rect"][i] - region[i]) > region.height * .35 for i in (0, 2)):
            region = pdf.Rect(nearest["rect"])
        found = [nearest]
    return {"rect": list(region), "text": " ".join(w["text"] for w in found), "layer_rect": None}


def verify(source, data, page, rect, value):
    if not data.startswith(source):
        raise ValueError("missing original byte prefix")
    with pdf.open(stream=source) as a, pdf.open(stream=data) as b:
        if b.version_count != a.version_count + 1:
            raise ValueError("unexpected revision count")
        old, new = a[page-1], b[page-1]
        box = pdf.Rect(rect) * new.derotation_matrix
        # Dehyphenation can join a different printed line to the appended run.
        # Locate the full word when a font change splits a search hit into boxes.
        flags = pdf.TEXTFLAGS_SEARCH & ~pdf.TEXT_DEHYPHENATE
        hits = [h for h in new.search_for(value, flags=flags) if h.intersects(box)]
        hit = max(hits, key=lambda h: abs(h & box), default=None)
        read = hit is not None and value in new.get_textbox(hit + (-1, -1, 1, 1))
        # A mixed-font search hit can cover only the first part of a word.
        word_boxes = [pdf.Rect(w[:4]) for w in new.get_text("words") if value in w[4] and box.intersects(w[:4])]
        if word_boxes and hit is not None:
            read = True
            hit |= max(word_boxes, key=lambda w: abs(w & box))
        paint_box = (box | hit) * new.rotation_matrix if read else rect
        params = {"clip": paint_box, "matrix": pdf.Matrix(2, 2), "alpha": False}
        changed = old.get_pixmap(**params).samples != new.get_pixmap(**params).samples
        return changed, read


@contextmanager
def deadline(seconds):
    def alarm(*_):
        raise TimeoutError(f"exceeded {seconds}s")

    def restart(limit):
        nonlocal seconds
        seconds = limit
        signal.alarm(seconds)

    old = signal.signal(signal.SIGALRM, alarm)
    restart(seconds)
    try:
        yield restart
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def run_file(job):
    file, clicks, edition, site, dest, seconds, upload_seconds, retry = job
    source = file.read_bytes()
    path = dest / (file.stem + "." + edition + ".jsonl")
    seen = set()
    if path.exists():
        records = list(map(json.loads, path.read_text().splitlines()))
        locations = [[item["click"] if isinstance(item, dict) else item for item in points] for points in clicks]
        valid = [r for r in records if (
            (r["variant"] == "none" and not clicks[r["page"]-1]) or
            (r["index"] < len(locations[r["page"]-1]) and r["click"] == locations[r["page"]-1][r["index"]]))
            and not (retry and r["outcome"] != "changed")]
        if len(valid) != len(records):
            temp = path.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in valid))
            temp.replace(path)
        seen = {(r["page"], r["index"], r["variant"]) for r in valid}
    api = None
    with path.open("a", buffering=1) as log, pdf.open(stream=source) as doc:
        try:
            for page, points in enumerate(clicks, 1):
                words = None
                setup_error = None
                for idx, sample in enumerate(points or [None]):
                    at = sample["click"] if isinstance(sample, dict) else sample
                    target = None
                    for variant in (("single", "long") if at is not None else ("none",)):
                        key = (page, idx, variant)
                        if key in seen:
                            continue
                        start = time.monotonic()
                        row = dict(file=str(file), edition=edition, page=page, index=idx, click=at, variant=variant,
                                   route="unknown", stage="upload")
                        if isinstance(sample, dict):
                            row.update(sample_source=sample.get("source"), sample_text=sample.get("text"))
                        try:
                            with deadline(upload_seconds if api is None else seconds) as restart:
                                if setup_error:
                                    row["stage"], exc = setup_error
                                    raise exc
                                if api is None:
                                    api = Browser(site) if edition == "browser" else Desktop()
                                    state = api.call("upload", file=file)
                                    row["open_ms"] = round(1000 * (time.monotonic() - start))
                                    restart(seconds)
                                    words = None
                                if edition == "browser":
                                    row["release"] = api.release
                                row["stage"] = "words"
                                if at is None:
                                    row["route"], row["stage"] = "no_words", "sampling"
                                    raise ValueError("no words on page")
                                if edition == "desktop" and words is None:
                                    words = api.call("words", {"page": page})["words"]
                                row["stage"] = "prefill"
                                if edition == "browser":
                                    target = api.call("$click", {"page": page, "at": at})
                                elif target is None:
                                    target = select(api, page, at, words, state["sizes"][page-1], page in state["scanned_pages"])
                                old = target["text"]
                                letter = ("나" if old[:1] == "가" else "가") if any("가" <= c <= "힣" for c in old) else (
                                    "Y" if old.startswith("X") else "X")
                                value = letter + old[1:] if variant == "single" else old + letter * 2
                                row.update(rect=target["rect"], prefill=old, value=value)
                                if row.get("sample_text") is not None:
                                    row["prefill_matches_sample"] = row["sample_text"] == old
                                if target.get("read_error"):
                                    row["read_error"] = target["read_error"]
                                pg = doc[page-1]
                                row["route"] = inspector.classify_region(doc, pg, pdf.Rect(target["rect"]) * pg.derotation_matrix).route
                                row["stage"] = "apply"
                                if edition == "browser":
                                    result = api.call("$enter", {"value": value})
                                    row["rect"] = result["submitted_rect"]
                                else:
                                    api.call("edit-text", {"page": page, "rect": target["rect"],
                                             "layer_rect": target.get("layer_rect"), "value": value,
                                             "version": state["version"], "doc_id": state["doc_id"]})
                                row["stage"] = "download"
                                pixels, read = verify(source, api.call("download"), page, row["rect"], value)
                                row.update(pixels_changed=pixels, readback=read, outcome="changed" if pixels and read else "unchanged")
                                state = api.call("undo", {})
                        except Exception as e:
                            row.update(exception=str(e), code=getattr(e, "code", None), outcome="timeout" if isinstance(e, TimeoutError) else "exception")
                            if getattr(e, "response", None):
                                row["response"] = e.response
                            if row["stage"] in ("upload", "words"):
                                setup_error = (row["stage"], e)
                            if isinstance(e, TimeoutError) or row["stage"] in ("upload", "download"):
                                if api:
                                    api.close()
                                api = None
                        row["ms"] = round(1000 * (time.monotonic()-start))
                        print(json.dumps(row, ensure_ascii=False), file=log)
        finally:
            if api:
                api.close()
    return path.name


def plan_file(file):
    return str(file), samples(file, describe=True)


def write_report(directory):
    """Keep the per-file evidence and the coverage denominator together."""
    records = []
    for path in sorted(directory.glob("*.jsonl")):
        rows = list(map(json.loads, path.read_text().splitlines()))
        if any(r["route"] == "unknown" and r.get("click") for r in rows):
            with pdf.open(rows[0]["file"]) as doc:
                for row in rows:
                    if row["route"] != "unknown" or not row.get("click"):
                        continue
                    x, y = row["click"]
                    pg = doc[row["page"]-1]
                    region = pdf.Rect(x-2, y-2, x+2, y+2) * pg.derotation_matrix
                    row["route"] = inspector.classify_region(doc, pg, region).route
                    row["route_source"] = "click vicinity (no submitted rectangle)"
        records.extend(rows)
    counts = Counter((r["edition"], r["route"], r["outcome"]) for r in records if r["variant"] != "none")
    summary = [{"edition": edition, "route": route, "outcome": outcome, "count": n}
               for (edition, route, outcome), n in sorted(counts.items())]
    report = {"files": len({r["file"] for r in records}),
              "pages": len({(r["file"], r["page"]) for r in records}),
              "pages_without_targets": sorted({(r["file"], r["page"]) for r in records if r["variant"] == "none"}),
              "empty_prefill": dict(Counter(r["edition"] for r in records if r.get("prefill") == "")),
              "counts": summary, "attempts": records}
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for row in summary:
        print(row["edition"], row["route"], row["outcome"], row["count"])
    return report


def comparison(before, after):
    """Compare the same click and variant even when the selected route changed."""
    def keys(report):
        return Counter((r["file"], r["edition"], r["page"], r["index"], tuple(r["click"] or ()), r["variant"])
                       for r in report["attempts"])

    if keys(before) != keys(after):
        raise ValueError("before and after reports cover different clicks, variants or editions")
    counts = [{(r["edition"], r["route"], r["outcome"]): r["count"] for r in report["counts"]}
              for report in (before, after)]
    header = " | ".join(f"{stage} {outcome}" for stage in ("before", "after")
                        for outcome in ("changed", "unchanged", "exception", "timeout"))
    table = [f"| edition | route | {header} |", "|" + "---|" * 10]
    routes = sorted({(edition, route) for count in counts for edition, route, _ in count})
    for edition, route in routes:
        values = [str(count.get((edition, route, outcome), 0)) for count in counts
                  for outcome in ("changed", "unchanged", "exception", "timeout")]
        table.append("| " + " | ".join([edition, route, *values]) + " |")
    return "\n".join(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="compare with this earlier output directory")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--retry", action="store_true", help="rerun prior unverified rows")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--upload-timeout", type=int, default=300,
                        help="independent cold worker startup and entire document field-detection budget")
    parser.add_argument("--edition", choices=["browser", "desktop", "both"], default="both")
    parser.add_argument("corpus", type=Path, nargs="?", default=Path("corpus"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    files = sorted(args.corpus.rglob("*.pdf")) if args.corpus.is_dir() else [args.corpus]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        if args.plan.exists():
            plan = json.loads(args.plan.read_text())
        else:
            plan = dict(pool.map(plan_file, files))
            args.plan.write_text(json.dumps(plan))
        editions = ["browser", "desktop"] if args.edition == "both" else [args.edition]
        jobs = [(p, plan[str(p)], e, args.site, args.output, args.timeout, args.upload_timeout, args.retry)
                for p in files for e in editions]
        for name in pool.map(run_file, jobs):
            print(name, flush=True)
    report = write_report(args.output)
    if args.baseline:
        print(comparison(json.loads((args.baseline / "report.json").read_text()), report))


if __name__ == "__main__":
    main()
