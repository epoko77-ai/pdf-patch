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
import inspect
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import hashlib
import math

import numpy as np
import pymupdf as pdf

# A baseline checkout can be used alongside an updated editable install.
if os.environ.get("SWEEP_SOURCE"):
    sys.path.insert(0, os.environ["SWEEP_SOURCE"])
from pdf_patch import inspector, reflow, ui
from pdf_patch.geometry import page_box, placements

sys.path.append(str(Path(__file__).resolve().parent))
from pdf_oracle import allowed_box


def blank_sample(pg, candidates):
    """Select a bright, locally uniform patch on an actual scanned image."""
    pix = pg.get_pixmap(colorspace=pdf.csGRAY)
    raster = np.frombuffer(pix.samples_mv, dtype=np.uint8).reshape(pix.height, pix.width)
    patches = []
    for y in np.linspace(12, pg.rect.height - 12, 17):
        for x in np.linspace(8, max(8, pg.rect.width - 80), 13):
            r = pdf.Rect(x - 3, y - 8, x + 60, y + 8)
            if any(r.intersects(b) for b, _, _ in candidates):
                continue
            box = r.irect & pix.irect
            crop = raster[box.y0:box.y1, box.x0:box.x1]
            if crop.size:
                patches.append((int(crop.min()), x, y))
    for _, x, y in sorted(patches, reverse=True):
        r = pdf.Rect(x-2, y-2, x+2, y+2)
        route = inspector.classify_region(pg.parent, pg, r * pg.derotation_matrix).route
        if route.startswith("scan_"):
            return dict(click=[x, y], rect=list(r), source="blank", route=route, variants=["blank"])
    return None


def samples(file):
    with pdf.open(file) as doc:
        pages = []
        for number in range(min(len(doc), 2)):
            if doc.needs_pass:
                pages.append([dict(click=None, source="password", route="encrypted", variants=["single"])])
                continue
            pg = doc[number]
            candidates = [(pdf.Rect(w[:4]) * pg.rotation_matrix, "text_layer", w[4])
                          for w in ui._native_words(pg) if any(c.isalnum() for c in w[4])]
            candidates = [(r, k, w) for r, k, w in candidates if r in pg.rect and min(r.width, r.height) > 1]
            page_info = inspector.classify_region(doc, pg, page_box(pg))
            scan = page_info.route.startswith("scan_") or (
                page_info.top_image and not page_info.top_image.imagemask
                and page_info.top_image.page_coverage >= inspector.MIN_SCAN_IMAGE_COVERAGE)
            if scan and len(candidates) < 5:
                for word in ui._ink_words(pg):
                    r = pdf.Rect(word[:4]) & pg.rect
                    if not r.is_empty and not any((r.tl + r.br) / 2 in b for b, _, _ in candidates):
                        candidates.append((r, "ink_only", None))
            special = []
            if scan:
                point = blank_sample(pg, candidates)
                if point:
                    special.append(point)
            if page_info.route == inspector.NATIVE_TEXT:
                blocks = reflow.paragraph_targets(pg)
                # Prefer a multi-word prose block. Click a glyph inside it, so
                # a table gap cannot accidentally become the paragraph target.
                for block in sorted(blocks, key=lambda b: len(b["text"].split()), reverse=True):
                    match = next((r for r, _, _ in candidates if (r.tl + r.br)/2 in pdf.Rect(block["rect"])), None)
                    if match:
                        click = list((match.tl + match.br)/2)
                        special.append(dict(click=click, rect=block["rect"], source="paragraph",
                                            text=block["text"], route="native_text", variants=["paragraph"]))
                        break
            points = []
            count = min(5-len(special), len(candidates))
            for index in range(count):
                r, kind, token = candidates[round(index * (len(candidates)-1) / max(1, count-1))]
                route = inspector.classify_region(doc, pg, r * pg.derotation_matrix).route
                points.append(dict(click=list((r.tl+r.br)/2), rect=list(r), text=token,
                                   source=kind, route=route, variants=["single", "long"]))
            if not points and not special and page_info.route == inspector.VECTOR_OUTLINES:
                drawing = next((pdf.Rect(r) * pg.rotation_matrix for t, r in pg.get_bboxlog()
                                if t in ("fill-path", "stroke-path") and not pdf.Rect(r).is_empty), None)
                if drawing:
                    points.append(dict(click=list((drawing.tl+drawing.br)/2), rect=list(drawing),
                                       source="outline", route=page_info.route, variants=["single", "long"]))
            pages.append(points + special)
        return pages


def observe_layout():
    """Capture the planned extents before a writer can mutate its input PDF."""
    import pymupdf
    from pdf_patch import reflow
    from unittest.mock import patch

    regions = []
    apply_native, apply_scan = reflow.apply_plan, reflow.apply_scan_line_shift

    def native(doc, plan, **kwargs):
        # Texttrace uses a normalized em box. Recover the producer's ascent,
        # descent and side bearings for each source word in the actual plan.
        page = doc[plan.page_number-1]
        raw = page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
        boxes = {(c["origin"], c["c"]): pymupdf.Rect(c["bbox"])
                 for b in raw["blocks"] for line in b.get("lines", []) for span in line["spans"] for c in span["chars"]}
        metrics = {}
        for word in plan.removed_words:
            extent = pymupdf.Rect(word.unrot_rect)
            for c in word.chars:
                match = boxes.get((c["origin_unrot"], c["ch"]))
                if match is not None:
                    extent |= match
            regions.append(list(extent))
            metrics[id(word)] = extent * plan.to_reading
        for placed in plan.placements:
            word = placed.source_word
            extent = pymupdf.Rect(placed.unrot_rect) * plan.to_reading
            if word is not None and id(word) in metrics:
                old = metrics[id(word)]
                extent += (min(0, old.x0-word.x0), min(0, old.y0-word.y0),
                           max(0, old.x1-word.x1), max(0, old.y1-word.y1))
            regions.append(list(extent * plan.from_reading))
        return apply_native(doc, plan, **kwargs)

    def scan(doc, plan, **kwargs):
        regions.append(list(plan.affected_rect_unrot))
        return apply_scan(doc, plan, **kwargs)

    hooks = [patch.object(reflow, "apply_plan", native), patch.object(reflow, "apply_scan_line_shift", scan)]
    for hook in hooks:
        hook.start()
    return regions, hooks


class Desktop:
    def __init__(self):
        self.regions, self.hooks = observe_layout()
        self.session = ui.Session(defer_ocr=True)
        class Handler(ui.make_handler(self.session, "sweep", 1)):
            def send_response(self, code, message=None):
                self.status = code

            def send_header(self, key, value):
                pass

            def end_headers(self):
                pass

            def _json(self, obj, code=200):
                exc = sys.exc_info()[1]
                if code >= 400 and exc:
                    self.exception = f"{type(exc).__name__}: {exc}"
                super()._json(obj, code)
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
            error = ValueError(reason)
            error.response = json.loads(req.wfile.getvalue())
            error.code = error.response.get("code")
            raise error
        return req.wfile.getvalue() if route == "download" else json.loads(req.wfile.getvalue())

    def close(self):
        for hook in self.hooks:
            hook.stop()
        self.session.close()


class Browser:
    def __init__(self, site):
        self.proc = subprocess.Popen(["node", "--experimental-vm-modules", str(Path(__file__).with_name("sweep.mjs")),
                                      str(site)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     env=os.environ | {"SWEEP_OBSERVER": inspect.getsource(observe_layout)})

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
            error.silent = reply.get("silent", False)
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


def replacement(old, variant):
    if variant == "blank":
        return "Test 42"
    korean = any("가" <= c <= "힣" for c in old)
    letter = ("나" if old.startswith("가") else "가") if korean else ("Y" if old.startswith("X") else "X")
    if variant == "single":
        return letter + old[1:]
    if variant == "long":
        return (letter + old[1:] + old) if old else "XY"
    phrase = "신청 내용을 확인했습니다. " if korean else "Please review the updated application. "
    length = math.ceil(1.5 * len(old))
    return (phrase * (1 + length // len(phrase)))[:length].rstrip().ljust(length, letter)


def rendered(page):
    return page.get_pixmap(matrix=pdf.Matrix(2, 2), colorspace=pdf.csRGB, alpha=False)


def digest(page):
    pix = rendered(page)
    return hashlib.sha256(pix.samples_mv).digest()


def verify(source, data, doc, page, target, value, variant, original_hashes, planned):
    """Compare saved bytes, scoped extraction and 144 dpi RGB pixels on every page."""
    prefix = data.startswith(source)
    with pdf.open(stream=data) as saved:
        result = dict(prefix=prefix, one_revision=saved.version_count == doc.version_count + 1,
                      same_pages=len(doc) == len(saved))
        if not result["same_pages"]:
            return result | {"outcome": "invalid"}
        pg = saved[page-1]
        original = doc[page-1]
        box = pdf.Rect(target) * pg.derotation_matrix
        regions = [box] if variant == "blank" else [box, *map(pdf.Rect, planned)]
        images = placements(original)
        regions = [allowed_box(original, area, images) for area in regions]
        regions = [area for area in regions if not area.is_empty]
        # Whitespace can change at a wrap or font boundary. Preserve character
        # order and require the run to be in the authorized reflow geometry.
        words = [w for w in pg.get_text("words") if any(pdf.Rect(w[:4]).intersects(r) for r in regions)]
        expected = "".join(value.split())
        readback = expected in "".join("".join(w[4].split()) for w in words)
        a, b = rendered(original), rendered(pg)
        if a.irect != b.irect:
            return result | {"outcome": "invalid", "reason": "page size changed"}
        def rgb(pix):
            return np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
        difference = np.any(rgb(a) != rgb(b), axis=2)
        def pixels(area):
            r = (area * pg.rotation_matrix * pdf.Matrix(2, 2)).irect & b.irect
            return difference[r.y0:r.y1, r.x0:r.x1]
        inside = int(pixels(box).sum())
        total = int(difference.sum())
        for area in regions:
            pixels(area)[:] = False
        outside = int(difference.sum())
        siblings = []
        for index in range(len(doc)):
            if index == page-1:
                continue
            if index not in original_hashes:
                original_hashes[index] = digest(doc[index])
            if digest(saved[index]) != original_hashes[index]:
                siblings.append(index+1)
        outcome = "changed" if (all(result.values()) and readback and inside and not outside and not siblings
                                ) else ("silent" if total == 0 and not siblings else "invalid")
        return result | dict(readback=readback, inside_px=inside, outside_px=outside, changed_pages=siblings,
                             allowed_regions=[list(r) for r in regions], outcome=outcome)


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
    planned = {(page, idx, variant) for page, points in enumerate(clicks, 1)
               for idx, sample in enumerate(points or [{}]) for variant in sample.get("variants", ["none"])}
    seen = set()
    if path.exists():
        records = list(map(json.loads, path.read_text().splitlines()))
        valid = []
        for r in records:
            key = r["page"], r["index"], r["variant"]
            if key not in planned or r["file"] != str(file):
                raise ValueError(f"Stale sampling plan for {path}")
            if not retry or r["outcome"] == "changed":
                seen.add(key)
                valid.append(r)
        if len(valid) < len(records):
            temp = path.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in valid))
            temp.replace(path)
    api = None
    original_hashes = {}
    with path.open("a", buffering=1) as log, pdf.open(stream=source) as doc:
        try:
            for page, points in enumerate(clicks, 1):
                words = None
                setup_error = None
                for idx, sample in enumerate(points or [dict(click=None, route="empty", variants=["none"])]):
                    at = sample["click"]
                    target = None
                    for variant in sample["variants"]:
                        if (page, idx, variant) in seen:
                            continue
                        start = time.monotonic()
                        row = dict(file=str(file), edition=edition, page=page, index=idx, click=at, variant=variant,
                                   route=sample["route"], sample_source=sample.get("source"), stage="upload")
                        try:
                            with deadline(upload_seconds if api is None else seconds) as restart:
                                if setup_error:
                                    raise setup_error
                                if api is None:
                                    api = Browser(site) if edition == "browser" else Desktop()
                                    state = api.call("upload", file=file)
                                    row["open_ms"] = round(1000 * (time.monotonic() - start))
                                    restart(seconds)
                                    words = None
                                if edition == "browser":
                                    row["release"] = api.release
                                row["stage"] = "prefill"
                                if variant == "none":
                                    raise ValueError("page has no target")
                                if edition == "browser":
                                    target = api.call("$click", {"page": page, "at": at, "variant": variant})
                                    if variant == "paragraph" and not target["multiline"]:
                                        raise ValueError("paragraph gesture opened a single-line input")
                                elif variant == "paragraph":
                                    blocks = api.call("blocks", {"page": page})["blocks"]
                                    target = next(b for b in blocks if pdf.Point(at) in pdf.Rect(b["rect"]))
                                else:
                                    if words is None:
                                        words = api.call("words", {"page": page})["words"]
                                    if variant == "blank":
                                        near = min(words, key=lambda w: pdf.Point(at).distance_to(pdf.Rect(w["rect"])),
                                                   default=None)
                                        h = min(36, max(8, pdf.Rect(near["rect"]).height if near else 13))
                                        w, height = state["sizes"][page-1]
                                        target = dict(text="", rect=[at[0], max(0, at[1]-.65*h),
                                                          min(w, at[0]+220), min(height, at[1]+.65*h)])
                                    elif target is None:
                                        target = select(api, page, at, words, state["sizes"][page-1],
                                                        page in state["scanned_pages"])
                                old = target["text"]
                                value = replacement(old, variant)
                                row.update(rect=target["rect"], prefill=old, value=value)
                                if target.get("read_error"):
                                    row["read_error"] = target["read_error"]
                                row["stage"] = "apply"
                                stamp = {"page": page, "version": state["version"], "doc_id": state["doc_id"]}
                                if edition == "desktop":
                                    api.regions.clear()
                                if edition == "browser":
                                    result = api.call("$enter", {"value": value})
                                    if result.get("submitted_rect"):
                                        row["rect"] = result["submitted_rect"]
                                    row["submitted_route"] = result["submitted_route"]
                                elif variant == "blank":
                                    api.call("blank", stamp | {"x": at[0], "y": at[1], "rect": target["rect"], "value": value})
                                else:
                                    api.call("edit-text", stamp | {"rect": target["rect"], "value": value,
                                             "scope": "paragraph" if variant == "paragraph" else "word",
                                             "layer_rect": target.get("layer_rect")})
                                row["stage"] = "download"
                                row.update(verify(source, api.call("download"), doc, page, row["rect"],
                                                  value, variant, original_hashes,
                                                  result["planned"] if edition == "browser" else api.regions))
                                if "submitted_route" in row and (row["submitted_route"] == "blank") != (variant == "blank"):
                                    row.update(outcome="invalid", reason="wrong type of edit")
                                state = api.call("undo", {})
                        except Exception as e:
                            code = getattr(e, "code", None)
                            outcome = ("timeout" if isinstance(e, TimeoutError) else
                                       "silent" if getattr(e, "silent", False) else
                                       "rejected" if code and getattr(e, "response", {}).get("error") else "exception")
                            row.update(exception=str(e), code=code, outcome=outcome)
                            if getattr(e, "response", None):
                                row["response"] = e.response
                            if row["stage"] == "upload":
                                setup_error = e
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
    return str(file), samples(file)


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
    counts = Counter((r["edition"], r["route"], r["variant"], r["outcome"]) for r in records if r["variant"] != "none")
    summary = [dict(edition=e, route=r, operation=v, outcome=o, count=n) for (e,r,v,o), n in sorted(counts.items())]
    report = {"files": len({r["file"] for r in records}),
              "pages": len({(r["file"], r["page"]) for r in records}),
              "pages_without_targets": sorted({(r["file"], r["page"]) for r in records if r["variant"] == "none"}),
              "empty_prefill": dict(Counter(r["edition"] for r in records if r.get("prefill") == "")),
              "counts": summary, "attempts": records}
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    for row in summary:
        print(*row.values())
    return report


def comparison(before, after):
    """Compare the same click and variant even when the selected route changed."""
    def keys(report):
        return Counter((r["file"], r["edition"], r["page"], r["index"], tuple(r["click"] or ()), r["variant"])
                       for r in report["attempts"])

    if keys(before) != keys(after):
        raise ValueError("before and after reports cover different clicks, variants or editions")
    counts = [Counter((r["edition"], r["route"], r["variant"], r["outcome"]) for r in report["attempts"]
                      if r["variant"] != "none") for report in (before, after)]
    outcomes = ("changed", "silent", "invalid", "rejected", "exception", "timeout")
    header = " | ".join(f"{stage} {outcome}" for stage in ("before", "after") for outcome in outcomes)
    table = [f"| edition | route | operation | {header} |", "|" + "---|" * (3 + 2*len(outcomes))]
    for key in sorted({k[:3] for count in counts for k in count}):
        values = [str(count[(*key, o)]) for count in counts for o in outcomes]
        table.append("| " + " | ".join([*key, *values]) + " |")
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
    parser.add_argument("corpus", type=Path, nargs="*", default=[Path("corpus"), Path("out/acceptance")])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    files = sorted({p for root in args.corpus for p in (root.rglob("*.pdf") if root.is_dir() else [root])})
    if len({p.stem for p in files}) != len(files):
        raise ValueError("Duplicate filenames would share result rows")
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
