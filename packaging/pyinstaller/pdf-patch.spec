# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-folder spec for pdf-patch (without optional OCR extra).

Build from the repository root:
    pyinstaller --noconfirm --clean packaging/pyinstaller/pdf-patch.spec
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

SPEC_DIR = Path(SPECPATH).resolve()  # noqa: F821
ROOT = SPEC_DIR.parents[1]
PKG_DIR = ROOT / "src" / "pdf_patch"

datas = [
    (str(PKG_DIR / "ui.html"), "pdf_patch"),
    (str(PKG_DIR / "assets" / "fonts"), "pdf_patch/assets/fonts"),
    (str(ROOT / "LICENSE"), "."),
]

binaries = [
    *collect_dynamic_libs("pymupdf"),
]

hiddenimports = [
    *collect_submodules("pdf_patch"),
    *collect_submodules("pymupdf", filter=lambda name: not name.startswith("pymupdf.layout")),
    *collect_submodules("fontTools.ttLib.tables"),
    *collect_submodules("fontTools.subset"),
    "PIL._imagingft",
]

# Optional OCR extra (rapidocr + onnxruntime), PyMuPDF optional layout/ONNX, and dev packages are excluded by default.
excludes = [
    "rapidocr",
    "onnxruntime",
    "pymupdf.layout",
    "pypdfium2",
    "pytest",
    "tkinter",
    "_tkinter",
    "matplotlib",
    "scipy",
    "pandas",
    "torch",
    "tensorflow",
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

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="pdf-patch",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="pdf-patch",
)
