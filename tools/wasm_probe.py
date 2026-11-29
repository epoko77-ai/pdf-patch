"""Run identical incremental PDF probes in CPython and Pyodide, and compare renders."""
from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import pymupdf

from pdf_patch import fields, fill, inspector, policy, stamp, verify

ASSETS = Path(fields.__file__).parent / "assets"
os.environ["PDF_PATCH_FONT_DIRS"] = str(ASSETS / "fonts")
VALUE = "김하늘"


@contextmanager
def measure(times, key):
    start = perf_counter()
    try:
        yield
    finally:
        times[key] = round(1000 * (perf_counter() - start), 1)


def prefix(src, dst):
    before, after = src.read_bytes(), dst.read_bytes()
    assert len(after) > len(before) and after.startswith(before)
    return len(after) - len(before)


def probe(output):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    result = {"pymupdf": pymupdf.version, "pages": {}}
    for stem in ("mandate", "mandate-scan"):
        src = ASSETS / "samples" / (stem + ".pdf")
        times = {}
        entry = result["pages"][stem] = {"ms": times}
        issued, filled, sealed = [output / f"{stem}.{stage}.pdf" for stage in ("issued", "filled", "sealed")]
        with pymupdf.open(src) as doc:
            with measure(times, "first_render_144dpi"):
                doc[0].get_pixmap(dpi=144)
            with measure(times, "survey"):
                entry["kind"] = inspector.survey(str(src))["page_list"][0]["kind"]
            with measure(times, "detect"):
                found = fields.detect_fields(doc, 0)
        entry["fields"] = [{"id": f.id, "rect": f.rect, "label": f.label} for f in found]
        target = next(f for f in found if f.kind == "cell" and f.rect[0] > 145)
        with measure(times, "policy_create_embed"):
            agency = policy.create_from_fields(src, [target], issuer="견본")
            policy.embed(src, issued, agency)
        with measure(times, "fill"):
            entry["fill"] = fill.fill(str(issued), str(filled), {target.id: VALUE}, found)
        with measure(times, "verify"):
            verification = verify.verify(filled, policy=agency)
        entry["verified"] = verification["ok"]
        entry["violations"] = verification["violations"]
        with pymupdf.open(filled) as doc:
            assert VALUE in doc[0].get_text()
            doc[0].get_pixmap(dpi=144).save(str(output / f"{stem}.png"))
        with measure(times, "extract_place_stamp"):
            artwork, _ = stamp.extract_stamp(ASSETS / "samples/sample-seal.jpg")
            entry["stamp"] = stamp.place_stamp(filled, sealed, artwork, rect=(412, 680, 450, 718))
        entry["incremental_append_bytes"] = [prefix(a, b) for a, b in ((src, issued), (issued, filled), (filled, sealed))]
    return result


def native_ocr():
    from pdf_patch import ocr
    with pymupdf.open(ASSETS / "samples/mandate-scan.pdf") as doc:
        times = {}
        with measure(times, "page_with_session_init"):
            words = ocr.page_words(doc[0])
        assert words
        return {"ms": times, "words": [w[4] for w in words]}


def compare(native, wasm):
    from PIL import Image
    native, wasm = Path(native), Path(wasm)
    left, right = (json.loads((d / "metrics.json").read_text()) for d in (native, wasm))
    results = {}
    for name, page in left["pages"].items():
        other = right["pages"][name]
        a, b = page["fields"], other["fields"]
        same_ids = [f["id"] for f in a] == [f["id"] for f in b]
        error = max(abs(x-y) for f, g in zip(a, b) for x, y in zip(f["rect"], g["rect"])) if same_ids else None
        diff = np.abs(np.array(Image.open(native / f"{name}.png"), dtype=np.int16)
                      - np.array(Image.open(wasm / f"{name}.png"), dtype=np.int16))
        # Also isolate writer differences from rendering-engine differences.
        with pymupdf.open(wasm / f"{name}.filled.pdf") as doc:
            pix = doc[0].get_pixmap(dpi=144)
            common = np.abs(np.array(Image.open(native / f"{name}.png"), dtype=np.int16)
                            - np.frombuffer(pix.samples, np.uint8).reshape(diff.shape))
        def stats(d):
            return {"pixels": int(np.any(d, axis=2).sum()), "max": int(d.max()), "mean_abs": float(d.mean())}
        results[name] = {"ids_equal": same_ids, "rect_max_pt": error, "render_each_runtime": stats(diff),
                         "both_rendered_native": stats(common), "total_pixels": int(diff.shape[0]*diff.shape[1])}
    return results


def check_download(path):
    """Validate a browser or VM download with the independent native parser."""
    submitted = sys.stdin.buffer.read()
    original = Path(path).read_bytes()
    assert len(submitted) > len(original) and submitted.startswith(original)
    with pymupdf.open(stream=original, filetype="pdf") as before, pymupdf.open(stream=submitted, filetype="pdf") as after:
        assert VALUE in after[0].get_text() and VALUE not in before[0].get_text()
        assert after[0].get_pixmap(dpi=144).samples != before[0].get_pixmap(dpi=144).samples


if __name__ == "__main__":
    import resource
    if sys.argv[1] == "download":
        check_download(sys.argv[2])
        sys.exit(0)
    elif sys.argv[1] == "compare":
        result = compare(*sys.argv[2:])
        left, right = (json.loads((Path(d) / "metrics.json").read_text()) for d in sys.argv[2:])
        assert all(r["ids_equal"] and r["rect_max_pt"] <= .01 for r in result.values()), result
        assert left["ocr"]["words"] == right["ocr"]["words"]
    else:
        os.environ["PDF_PATCH_OCR_MODELS"] = str(ASSETS.parents[2] / "out/wasm-dl/models")
        result = probe(sys.argv[1])
        result["native_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["ocr"] = native_ocr()
        # Darwin reports bytes; Linux reports KiB.
        if sys.platform != "darwin":
            result["native_peak_rss_bytes"] *= 1024
        (Path(sys.argv[1]) / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        assert all(r["verified"] for r in result["pages"].values()), result
    print(json.dumps(result, ensure_ascii=False, indent=2))
