"""Build a self-contained GitHub Pages edition from pinned WASM artifacts."""
from __future__ import annotations

import argparse
import base64
import hashlib
import html as markup
import json
import lzma
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "out/wasm-dl"
WEB = ROOT / "web"
PACKAGE = ROOT / "src/pdf_patch"
CORE = "pyodide-core-0.29.3.tar.bz2"
CORE_FILES = ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")
CSP = ("default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; "
       "connect-src 'self'; style-src 'self'; img-src blob: data:; form-action 'none'; base-uri 'none'")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pinned_url(name: str) -> str:
    if name == CORE:
        return "https://github.com/pyodide/pyodide/releases/download/0.29.3/" + name
    if name.startswith("pyodide/"):
        return "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/" + Path(name).name
    if name.startswith("pymupdf-"):
        return "https://ghostscript.com/~julian/pyodide/" + name
    if name.startswith("ort"):
        return "https://unpkg.com/onnxruntime-web@1.22.0/dist/" + name
    models = {"models/PP-OCRv6_det_small.onnx": "PP-OCRv6/det",
              "models/korean_PP-OCRv5_rec_mobile.onnx": "PP-OCRv5/rec"}
    return ("https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/"
            + models[name] + "/" + Path(name).name)


def artifacts(download: bool) -> dict[str, Path]:
    pins = re.findall(r"^([0-9a-f]{64})  (\S+)$", (WEB / "MANIFEST.txt").read_text(encoding="utf-8"), re.M)
    paths = {}
    for sha, name in pins:
        path = DL / name
        if not path.exists() and download:
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(pinned_url(name), timeout=180) as source:
                data = source.read()
            if digest(data) != sha:
                raise ValueError(f"Download hash mismatch: {name}")
            path.write_bytes(data)
        if digest(path.read_bytes()) != sha:
            raise ValueError(f"Artifact hash mismatch: {name}")
        paths[name] = path
    return paths


def pack_python(path: Path) -> None:
    samples = PACKAGE / "assets/samples"
    sources = [*sorted(PACKAGE.glob("*.py")), *sorted((PACKAGE / "locales").glob("*.json")),
               *(samples / name for name in ("__init__.py", "mandate.pdf", "mandate-scan.pdf", "ocr-review.pdf", "sample-seal.jpg")),
               *sorted(p for p in (PACKAGE / "assets/fonts").iterdir()
                       if p.suffix in (".ttf", ".otf", ".xz", ".md", ".txt"))]
    with ZipFile(path, "w") as archive:
        def add(name: str, data: bytes) -> None:
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
        for src in sources:
            name = src.relative_to(PACKAGE.parent).as_posix()
            if src.name.endswith((".ttf.xz", ".json.xz")):
                add(name.removesuffix(".xz"), lzma.decompress(src.read_bytes()))
            else:
                add(name, src.read_bytes())
        for name in ("editor.py", "observations.py", "ocr_bridge.py"):
            add(name, (WEB / name).read_bytes())
        add("LICENSE", (ROOT / "LICENSE").read_bytes())


def first_paint(template: str, catalogs: dict) -> str:
    """Typeset both start screens before the browser runs any editor code."""
    start, rest = template.split('<div id="workspace"', 1)

    def label(match: re.Match) -> str:
        tag, key, end = match.groups()
        ko, en = (markup.escape(catalogs[lang][key]) for lang in ("ko", "en"))
        value = ko if ko == en else f'<span lang="ko">{ko}</span><span lang="en">{en}</span>'
        return tag + value + end

    start = re.sub(r'(<[^<>]+?\bdata-i18n="([^"]+)"[^<>]*>)[^<>]*(</[\w-]+\s*>)', label, start)
    start = start.replace('id="start-view" class="wrap" hidden', 'id="start-view" class="wrap"')
    cover = base64.b64encode((WEB / "sample-cover.webp").read_bytes()).decode()
    start = start.replace('id="sample-cover" alt=""', f'id="sample-cover" alt="" src="data:image/webp;base64,{cover}"')
    return start + '<div id="workspace"' + rest


def publish_fonts(dest: Path) -> dict[str, dict]:
    """Static copies of every free catalog face, served from one release-independent folder."""
    sys.path.insert(0, str(ROOT / "src"))
    from pdf_patch import font_catalog

    out = dest / "fonts"
    out.mkdir(exist_ok=True)
    # Only ever replace or remove files a build of this folder made (its manifest), or a
    # catalog file already holding exactly the catalog's bytes.
    manifest = out / ".published.json"
    made = set(json.loads(manifest.read_text())) if manifest.is_file() else set()
    published, sources = {}, {}
    for face in font_catalog.catalog():
        path = font_catalog.acquire(face)
        if path.name in published:
            raise ValueError(f"Two catalog faces share a file name: {path.name}")
        data = path.read_bytes()
        sources[path.name] = path
        published[path.name] = {"size": len(data), "sha256": digest(data)}
    # Links are never ours: writing through one would change a file outside the site.
    linked = [p.name for p in out.iterdir() if p.is_symlink() or not (p.is_file() or p.name == manifest.name)]
    if linked or manifest.is_symlink() or (manifest.exists() and not manifest.is_file()):
        raise ValueError(f"fonts/ holds links or folders this build did not make: {', '.join(sorted(linked)[:5])}")
    foreign = [p.name for p in out.iterdir() if p.name != manifest.name and p.name not in made
               and not (p.name in published and digest(p.read_bytes()) == published[p.name]["sha256"])]
    if foreign:
        raise ValueError(f"fonts/ holds files this build did not make: {', '.join(sorted(foreign)[:5])}")
    for name, path in sources.items():
        target = out / name
        if not target.is_file() or digest(target.read_bytes()) != published[name]["sha256"]:
            staged = target.with_name(target.name + ".part")
            staged.write_bytes(path.read_bytes())
            os.replace(staged, target)
    for stale in out.iterdir():
        if stale.name in made and stale.name not in published:
            stale.unlink()
    # A new file in its place: never write through a link to somewhere else.
    staged = manifest.with_name(manifest.name + ".part")
    staged.write_text(json.dumps(sorted(published)))
    os.replace(staged, manifest)
    return published


def group(name: str) -> str:
    if name.startswith(("models/", "runtime/ort")) or name == "ocr.mjs":
        return "ocr"
    if name.startswith("runtime/") or name in ("worker.js", "python.zip"):
        return "core"
    return "shell"


def build(dest: Path, download: bool = False, fonts: bool = False) -> None:
    # A Pages upload includes the whole directory, so only reuse our own site root.
    if dest.exists() and any(p.name not in {"v", "index.html", "sw.js", "fonts"} for p in dest.iterdir()):
        raise ValueError("Choose a directory dedicated to the generated Pages site")
    # Without --fonts, fonts/ may only hold what an earlier font build published.
    folder = dest / "fonts"
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise ValueError("fonts in the site folder is not a folder this build made")
    if not fonts and folder.is_dir():
        manifest = folder / ".published.json"
        made = set(json.loads(manifest.read_text())) if manifest.is_file() else set()
        foreign = sorted(p.name for p in folder.iterdir()
                         if p.is_symlink() or not p.is_file() or (p.name != manifest.name and p.name not in made))
        if foreign:
            raise ValueError(f"fonts/ holds files this build did not make: {', '.join(foreign[:5])}")
    paths = artifacts(download)
    dest.mkdir(parents=True, exist_ok=True)
    published = publish_fonts(dest) if fonts else {}
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        stage = Path(temp) / "assets"
        runtime = stage / "runtime"
        runtime.mkdir(parents=True)
        with tarfile.open(paths.pop(CORE), "r:bz2") as archive:
            for name in CORE_FILES:
                (runtime / name).write_bytes(archive.extractfile("pyodide/" + name).read())
        wheel = next(name for name in paths if name.startswith("pymupdf-"))
        for name, src in paths.items():
            if src.name.startswith("micropip-"):
                continue
            target = stage / name if name.startswith("models/") else runtime / src.name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, target)
        for name in ("app.mjs", "assets.js", "worker.js", "ocr.mjs", "shell.js", "style.css"):
            shutil.copyfile(WEB / name, stage / name)
        shutil.copytree(PACKAGE / "ui_static", stage / "ui")
        pack_python(stage / "python.zip")

        assets = {p.relative_to(stage).as_posix(): {"size": p.stat().st_size, "sha256": digest(p.read_bytes()),
                                                   "group": group(p.relative_to(stage).as_posix())}
                  for p in sorted(stage.rglob("*")) if p.is_file()}
        manifest = {"assets": assets, "pymupdf": wheel, "fonts": published}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        catalogs = {}
        for lang, extra in json.loads((WEB / "messages.json").read_text(encoding="utf-8")).items():
            catalog = json.loads((PACKAGE / f"locales/{lang}.json").read_text(encoding="utf-8"))
            catalogs[lang] = {k: v for k, v in catalog.items() if k.startswith(("ui.", "err.", "vcode."))} | extra
        payload = json.dumps(catalogs, ensure_ascii=False).replace("<", "\\u003c")
        html = (PACKAGE / "ui.html").read_text(encoding="utf-8")
        replacements = {
            "/* CATALOGS */ {}": payload,
            '<meta charset="utf-8" />': '<meta charset="utf-8" />\n'
                f'    <meta http-equiv="Content-Security-Policy" content="{CSP}" />',
            'href="/ui/app.css"': 'href="./v/RELEASE/ui/app.css"',
            '</head>': '<script src="./v/RELEASE/shell.js"></script>\n    <link rel="icon" href="data:," />\n'
                '    <link rel="stylesheet" href="./v/RELEASE/style.css" />\n  </head>',
            'src="/ui/app.js"': 'src="./v/RELEASE/app.mjs"',
            '<div id="feedback">': '<div id="feedback">\n' + (WEB / "status.html").read_text(encoding="utf-8"),
        }
        for anchor, replacement in replacements.items():
            if html.count(anchor) != 1:
                raise ValueError(f"Cannot locate browser integration point in ui.html: {anchor}")
            html = html.replace(anchor, replacement)
        html = first_paint(html, catalogs)
        worker = (WEB / "sw.js").read_text(encoding="utf-8")
        version = digest((json.dumps(manifest) + html + worker).encode())[:24]
        prefix = "v/" + version + "/"
        (dest / "v").mkdir(exist_ok=True)
        target = dest / prefix
        if target.exists():
            shutil.copytree(stage, target, dirs_exist_ok=True)
        else:
            stage.rename(target)
    shell = html.replace("v/RELEASE/", prefix)
    (dest / "index.html").write_text(shell, encoding="utf-8", newline="\n")
    files = {prefix + name: data for name, data in assets.items()}
    for name in ("index.html", prefix + "manifest.json"):
        data = (dest / name).read_bytes()
        files[name] = {"size": len(data), "sha256": digest(data)}
    # Native Fetch integrity checks the decoded response, including on Pages with gzip.
    inventory = {name: [data.get("group", "shell"), "sha256-" + base64.b64encode(bytes.fromhex(data["sha256"])).decode()]
                 for name, data in files.items()}
    (dest / "sw.js").write_text(worker.replace('"BUILD_VERSION"', json.dumps(version))
                                 .replace("/* BUILD_FILES */ {}", json.dumps(inventory)), encoding="utf-8", newline="\n")
    sizes = {phase: sum(data["size"] for data in files.values() if data.get("group", "shell") == phase)
             for phase in ("shell", "core", "ocr")}
    sizes["shell"] += (dest / "sw.js").stat().st_size
    print(f"{version}: shell={sizes['shell']:,} editor={sizes['core']:,} OCR={sizes['ocr']:,} "
          f"full={sum(sizes.values()):,} bytes fonts={len(published)} "
          f"({sum(item['size'] for item in published.values()):,} bytes, fetched one at a time)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="dedicated static site output directory")
    parser.add_argument("--download", action="store_true", help="fetch missing pinned inputs (CI only)")
    parser.add_argument("--fonts", action="store_true",
                        help="publish the free catalog faces under fonts/ (needs fontTools and network on first run)")
    args = parser.parse_args()
    build(args.directory, args.download, args.fonts)
