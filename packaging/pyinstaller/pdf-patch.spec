# -*- mode: python ; coding: utf-8 -*-
"""Build the macOS app or paired Windows GUI/CLI with offline Korean OCR.

Build from the repository root:
    python -m pip install ".[ocr,profile,xlsx]" pyinstaller
    pdf-patch ocr-models --fetch
    pyinstaller --noconfirm --clean packaging/pyinstaller/pdf-patch.spec
"""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

from pdf_patch.ocr import model_status

SPEC_DIR = Path(SPECPATH).resolve()  # noqa: F821
ROOT = SPEC_DIR.parents[1]
PKG_DIR = ROOT / "src" / "pdf_patch"
ICON = PKG_DIR / "assets" / "icon" / "pdf-patch"
with (ROOT / "pyproject.toml").open("rb") as project:
    VERSION = tomllib.load(project)["project"]["version"]
IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"

# Resolve exactly the pair used by the installed RapidOCR release, including a build-time
# PDF_PATCH_OCR_MODELS override. Frozen OCR resolves both beside rapidocr.__file__.
ocr = model_status()
if not (ocr["ready"] and sorted(m["role"] for m in ocr["models"]) == ["det", "rec"]
        and all(m["sha256_ok"] is True for m in ocr["models"])):
    raise SystemExit('Two SHA-256-verified OCR models are required. Install ".[ocr]" and run pdf-patch ocr-models --fetch.')
model_files = [(model["path"], "rapidocr/models") for model in ocr["models"]]
model_destinations = {"rapidocr/models/" + model["name"].lower() for model in ocr["models"]}
# On RapidOCR 3.10.0 these two models total 22.33 MiB uncompressed. ONNX Runtime,
# GEOS and other native dependencies add platform-specific size. Exclude unused models.


_PYMUPDF_SKIP_PREFIXES = (
    "pymupdf.layout",
    "pymupdf.tgif",
    "pymupdf._tgif",
    "pymupdf.features",
    "pymupdf._features",
    "pymupdf.show_features",
    "pymupdf.__main__",
)


def _norm_path(path: str) -> str:
    return str(path).replace("\\", "/").lower()


def _has_subpath(norm: str, sub: str) -> bool:
    return norm.startswith(sub) or f"/{sub}" in norm


def _keep_pymupdf_submodule(name: str) -> bool:
    return not any(name == p or name.startswith(p + ".") for p in _PYMUPDF_SKIP_PREFIXES)


_EXCLUDED_BINARY_SUBPATHS = (
    "pymupdf/layout/",
    "pymupdf_layout/",
    "pymupdf4llm/",
    "networkx/",
    "pypdfium2",
    "numpy/testing/",
    "numpy/tests/",
    "numpy/f2py/",
    "numpy/fft/",
    "numpy/polynomial/",
    "fonttools/qu2cu/",
    "fonttools/varlib/avar/",
    "fonttools/fealib/lexer.",
    "fonttools/pens/momentspen.",
)

# NOTE on cv2 videoio libraries:
# - On Windows, opencv_videoio_ffmpeg*.dll (~25-30 MB) is dynamically LoadLibrary'd only when
#   VideoCapture/VideoWriter is called, so dropping it is safe for image-only cv2 usage.
# - On macOS, cv2.abi3.so has hard LC_LOAD_DYLIB links to @loader_path/.dylibs/libav*.dylib,
#   so libav* CANNOT be dropped on macOS without breaking `import cv2`.
_EXCLUDED_BINARY_PREFIXES = (
    # Windows OpenCV dynamically-loaded video plugins
    "opencv_videoio_ffmpeg",
    "opencv_videoio_msmf",
    "opencv_videoio_openh264",
    # Unused Pillow optional codec/GUI C extensions and their exclusive shared libraries
    # (verified via Mach-O LC_LOAD_DYLIB: _imaging and _imagingft do not link any of these)
    "_avif.",
    "_webp.",
    "_imagingcms.",
    "_imagingtk.",
    "_imagingmath.",
    "_imagingmorph.",
    "libavif",
    "libwebp",
    "libwebpmux",
    "libwebpdemux",
    "libsharpyuv",
    "liblcms2",
    # Unused NumPy test/FFT extensions
    "_multiarray_tests.",
    "_pocketfft_umath.",
    # Unused GUI / Tcl / Tk / Qt / SQLite / Curses libraries
    "_tkinter.",
    "libtcl",
    "libtk",
    "tcl8",
    "tk8",
    "qt5",
    "qt6",
    "libqt5",
    "libqt6",
    "_sqlite3.",
    "sqlite3.",
    "libsqlite3",
    "_curses",
)

_EXCLUDED_DATA_SUBPATHS = (
    "pymupdf/layout/",
    "pymupdf/mupdf-devel/",
    "pymupdf_layout/",
    "pymupdf4llm/",
    "networkx/",
    "pypdfium2",
    "_tcl_data/",
    "_tk_data/",
    "tcl/",
    "tk/",
    "tcl8/",
    "tk8/",
    "qt5/",
    "qt6/",
    "pyqt5/",
    "pyqt6/",
    "pyside2/",
    "pyside6/",
    "numpy/testing/",
    "numpy/tests/",
    "numpy/f2py/",
    "numpy/fft/",
    "numpy/polynomial/",
    "numpy/doc/",
    "numpy/_core/tests/",
    "numpy/_core/include/",
    "numpy/lib/tests/",
    "numpy/ma/tests/",
    "numpy/linalg/tests/",
    "numpy/random/tests/",
    "numpy/typing/tests/",
    "fonttools/qu2cu/",
    "fonttools/ufolib/",
    "fonttools/svglib/",
    "fonttools/voltlib/",
    "fonttools/mtilib/",
    "fonttools/t1lib/",
    "fonttools/afmlib/",
    "fonttools/varlib/avar/",
)

_EXCLUDED_DATA_SUFFIXES = (
    ".onnx",
    ".pyi",
    ".c",
    ".h",
    ".hpp",
    ".cpp",
    ".pxd",
    ".pyx",
    ".f",
    ".f90",
    ".f95",
    ".a",
    ".pdb",
)


def _should_drop_binary(dest: str, src: str) -> bool:
    d = _norm_path(dest)
    s = _norm_path(src)
    name = Path(d).name
    if any(_has_subpath(d, sub) or _has_subpath(s, sub) for sub in _EXCLUDED_BINARY_SUBPATHS):
        return True
    if ("pymupdf" in d or "pymupdf" in s) and name.startswith(("_tgif.", "_features.")):
        return True
    # OpenCV's bundled libavcodec/libavformat/libjxl link libwebp, libwebpmux, libsharpyuv and
    # liblcms2 from cv2/.dylibs, so `import cv2` needs them even though Pillow does not.
    if _has_subpath(d, "cv2/") or _has_subpath(s, "cv2/"):
        return name.startswith(_EXCLUDED_BINARY_PREFIXES[:3])
    if name.startswith(_EXCLUDED_BINARY_PREFIXES):
        return True
    return False


def _should_drop_data(dest: str, src: str) -> bool:
    d = _norm_path(dest)
    if d.startswith("pdf_patch/") or d in model_destinations or d in ("license", "./license"):
        return False
    s = _norm_path(src)
    name = Path(d).name
    if any(_has_subpath(d, sub) or _has_subpath(s, sub) for sub in _EXCLUDED_DATA_SUBPATHS):
        return True
    if name.endswith(_EXCLUDED_DATA_SUFFIXES):
        return True
    return False


datas = [
    *model_files,
    *collect_data_files("rapidocr", excludes=["models/**"]),
    *copy_metadata("rapidocr"),
    *copy_metadata("onnxruntime"),
    (str(PKG_DIR / "locales"), "pdf_patch/locales"),
    (str(PKG_DIR / "ui.html"), "pdf_patch"),
    (str(PKG_DIR / "ui_static"), "pdf_patch/ui_static"),
    (str(PKG_DIR / "assets" / "fonts"), "pdf_patch/assets/fonts"),
    (str(PKG_DIR / "assets" / "samples"), "pdf_patch/assets/samples"),
    (str(ROOT / "LICENSE"), "."),
]

binaries = collect_dynamic_libs("onnxruntime") + [
    item
    for item in collect_dynamic_libs("pymupdf")
    if not Path(item[0]).name.lower().startswith(("_tgif.", "_features."))
]

hiddenimports = [
    *collect_submodules("pdf_patch"),
    # RapidOCR loads its public API and inference engine by module name.
    "rapidocr",
    "rapidocr.main",
    "rapidocr.inference_engine.onnxruntime",
    "onnxruntime",
    *collect_submodules("onnxruntime.capi"),
    *collect_submodules("pymupdf", filter=_keep_pymupdf_submodule),
    *collect_submodules("fontTools.ttLib.tables"),
    *collect_submodules("fontTools.subset"),
    # 내 정보 (OS keychain) and 여러 명 한 번에 (XLSX) ship in the desktop build.
    *collect_submodules("keyring.backends"),
    "openpyxl",
    "PIL._imagingft",
    "PIL.JpegImagePlugin",
    "PIL.Jpeg2KImagePlugin",
    "PIL.TiffImagePlugin",
    "PIL.PngImagePlugin",
    "PIL.BmpImagePlugin",
]

# PyMuPDF 2.x layout/LLM stack, dev/GUI tools, unused Pillow codecs,
# NumPy test/FFT/polynomial packages, unused fontTools compilers/pens, and unused stdlib modules.
excludes = [
    # PyMuPDF 2.x ML/layout stack
    "pymupdf.layout",
    "pymupdf_layout",
    "pymupdf4llm",
    "pymupdf.tgif",
    "pymupdf._tgif",
    "pymupdf.features",
    "pymupdf._features",
    "pymupdf.show_features",
    "pymupdf.__main__",
    # Dev, test, scientific, and GUI toolkits
    "pypdfium2",
    "pypdfium2_raw",
    "pytest",
    "_pytest",
    "pluggy",
    "iniconfig",
    "pygments",
    "matplotlib",
    "scipy",
    "pandas",
    "torch",
    "tensorflow",
    "IPython",
    "jupyter",
    "notebook",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "gi",
    "tkinter",
    "_tkinter",
    "turtle",
    "turtledemo",
    "idlelib",
    # Unused Pillow optional codecs and GUI bridges
    "PIL.AvifImagePlugin",
    "PIL._avif",
    "PIL.WebPImagePlugin",
    "PIL._webp",
    "PIL.ImageCms",
    "PIL._imagingcms",
    "PIL.ImageTk",
    "PIL._imagingtk",
    "PIL.ImageMath",
    "PIL._imagingmath",
    "PIL.ImageMorph",
    "PIL._imagingmorph",
    "PIL.ImageQt",
    "PIL.ImageShow",
    "PIL.ImageGrab",
    # Unused NumPy test/build/optional modules
    "numpy.f2py",
    "numpy.testing",
    "numpy.tests",
    "numpy.distutils",
    "numpy.doc",
    "numpy.conftest",
    "numpy._core.tests",
    "numpy._core._multiarray_tests",
    "numpy.lib.tests",
    "numpy.ma.tests",
    "numpy.linalg.tests",
    "numpy.fft",
    "numpy.fft.tests",
    "numpy.random.tests",
    "numpy.polynomial",
    "numpy.polynomial.tests",
    "numpy.typing.tests",
    # Unused fontTools converters, compilers, and GUI pens. Keep cu2qu (CFF -> glyf for
    # downloaded faces) and varLib.instancer (static instances of variable catalog faces).
    "fontTools.qu2cu",
    "fontTools.feaLib.lexer",
    "fontTools.feaLib.parser",
    "fontTools.feaLib.builder",
    "fontTools.pens.momentsPen",
    "fontTools.pens.statisticsPen",
    "fontTools.pens.reportLabPen",
    "fontTools.pens.qtPen",
    "fontTools.pens.quartzPen",
    "fontTools.pens.wxPen",
    "fontTools.pens.freetypePen",
    "fontTools.pens.cairoPen",
    "fontTools.varLib.avar",
    "fontTools.varLib.interpolatable",
    "fontTools.varLib.plot",
    "fontTools.ufoLib",
    "fontTools.svgLib",
    "fontTools.voltLib",
    "fontTools.mtiLib",
    "fontTools.t1Lib",
    "fontTools.afmLib",
    "fontTools.ttx",
    "fontTools.fontBuilder",
    # Unused Python stdlib / packaging modules
    "unittest",
    "doctest",
    "pydoc",
    "pydoc_data",
    "test",
    "lib2to3",
    "ensurepip",
    "venv",
    "pip",
    "setuptools",
    "pkg_resources",
    "distutils",
    "wheel",
    "sqlite3",
    "_sqlite3",
    "dbm",
    "_dbm",
    "_gdbm",
    "xmlrpc",
    "ftplib",
    "imaplib",
    "poplib",
    "smtplib",
    "telnetlib",
    "nntplib",
    "curses",
    "_curses",
    "_curses_panel",
    "readline",
    "asyncio",
]

a = Analysis(  # noqa: F821
    [str(SPEC_DIR / "entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Post-filter binaries and datas injected by PyInstaller/third-party hooks (e.g. pymupdf layout ONNX
# models, mupdf-devel headers, Windows OpenCV ffmpeg plugin, unused Pillow codec libraries).
before_bin = len(a.binaries)
before_dat = len(a.datas)
a.binaries[:] = [item for item in a.binaries if not _should_drop_binary(item[0], item[1])]
a.datas[:] = [item for item in a.datas if not _should_drop_data(item[0], item[1])]
print(
    f"[pdf-patch.spec] filtered binaries: {before_bin} -> {len(a.binaries)} "
    f"(-{before_bin - len(a.binaries)}); datas: {before_dat} -> {len(a.datas)} "
    f"(-{before_dat - len(a.datas)})"
)

pyz = PYZ(a.pure)  # noqa: F821


def executable(name: str, console: bool):
    options = {}
    if IS_WINDOWS:
        from PyInstaller.utils.win32 import versioninfo as vi

        parts = tuple(int(part) for part in VERSION.split("."))
        numeric = parts + (0,) * (4 - len(parts))
        strings = {
            "ProductName": "pdf-patch", "FileDescription": "pdf-patch CLI" if console else "pdf-patch",
            "FileVersion": VERSION, "ProductVersion": VERSION, "InternalName": name,
            "OriginalFilename": name + ".exe",
        }
        options["version"] = vi.VSVersionInfo(
            ffi=vi.FixedFileInfo(filevers=numeric, prodvers=numeric, fileType=1),
            kids=[
                vi.StringFileInfo([vi.StringTable("040904B0", [vi.StringStruct(k, v) for k, v in strings.items()])]),
                vi.VarFileInfo([vi.VarStruct("Translation", [0x0409, 1200])]),
            ],
        )
        options["icon"] = str(ICON.with_suffix(".ico"))
    return EXE(
        pyz, a.scripts, [], exclude_binaries=True, name=name, console=console,
        strip=IS_MACOS, upx=False, codesign_identity=os.getenv("MACOS_SIGN_IDENTITY"),
        **options,
    )


gui = executable("pdf-patch", console=False)
launchers = [gui, executable("pdf-patch-cli", console=True)] if IS_WINDOWS else [gui]
coll = COLLECT(*launchers, a.binaries, a.datas, strip=IS_MACOS, upx=False, name="pdf-patch")

if IS_MACOS:
    app = BUNDLE(
        coll, name="pdf-patch.app", icon=str(ICON.with_suffix(".icns")),
        version=VERSION, bundle_identifier="io.github.epoko77-ai.pdf-patch",
        info_plist={
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "LSMinimumSystemVersion": "12.0",
            "NSHighResolutionCapable": True,
            "LSUIElement": True,
        },
    )
