"""Stage the static browser spike from checked-in sources and pre-fetched artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "out/wasm-dl"
WEB = ROOT / "web"
PACKAGE = ROOT / "src/pdf_patch"


def build(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    preloads = {}
    def stage(src, relative, preload=True):
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        if preload:
            preloads[relative] = hashlib.sha256(target.read_bytes()).hexdigest()

    for name in ("index.html", "app.mjs", "style.css", "worker.js", "ocr.mjs"):
        stage(WEB / name, name, preload=(name == "worker.js"))
    for name in ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"):
        stage(DL / "pyodide" / name, "runtime/" + name, preload=not name.endswith(".js"))
    wheels = sorted((DL / "pyodide").glob("*.whl")) + list(DL.glob("pymupdf-*.whl"))
    assert len(wheels) == 6
    for src in wheels:
        stage(src, "runtime/" + src.name)
    for name in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        stage(DL / name, "runtime/" + name, preload=name.endswith(".wasm"))
    for src in sorted((DL / "models").glob("*.onnx")):
        stage(src, "models/" + src.name)
    modules = ("__init__", "fields", "fill", "fonts", "geometry", "inspector", "ocr",
               "overlay", "provenance", "erase")
    sources = [*(PACKAGE / (name + ".py") for name in modules),
               *sorted((PACKAGE / "assets/fonts").glob("*"))]
    archive = dest / "python.zip"
    with ZipFile(archive, "w") as z:
        def add(src, name):
            z.writestr(ZipInfo(str(name)), src.read_bytes(), compress_type=ZIP_DEFLATED)
        for src in sources:
            add(src, src.relative_to(PACKAGE.parent))
        for src in ("editor.py", "ocr_bridge.py", "observations.py"):
            add(WEB / src, src)
        add(ROOT / "LICENSE", "LICENSE")
    preloads[archive.name] = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest = {"preloads": preloads, "pymupdf": wheels[-1].name}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="static site output directory")
    build(parser.parse_args().directory)
