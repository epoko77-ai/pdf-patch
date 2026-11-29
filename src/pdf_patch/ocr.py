"""Optional offline OCR (RapidOCR + ONNX Runtime) for scanned pages without a text layer.

`page_words(page, dpi=200)` returns words in PyMuPDF `get_text("words")` format
`(x0, y0, x1, y1, text, block_no, line_no, word_no)` in UNROTATED page space.
Never triggers a network download: if the optional extra or model files are absent,
it emits a one-time warning and returns `[]`. Models are fetched only when the user
explicitly runs `pdf-patch ocr-models --fetch`.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
import threading
import urllib.request
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pymupdf

from .geometry import page_box, rect_from_displayed

CACHE_MAX_ENTRIES = 64
_MAX_RENDER_SIDE = 2400
OPEN_BRACKETS = "[［"
CLOSE_BRACKETS = "]］"


@dataclass(frozen=True)
class ModelSpec:
    role: str  # "det" | "rec"
    name: str
    path: Path
    url: str
    sha256: str | None


_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_ENGINE: Any = None
_ENGINE_KEY: tuple[str, ...] | None = None
_CACHE: OrderedDict[tuple, list[tuple]] = OrderedDict()
_WARNED: set[str] = set()


def clear_cache(*, reset_warnings: bool = False) -> None:
    """Clear cached OCR word results (and optionally one-time warnings)."""
    with _LOCK:
        _CACHE.clear()
        if reset_warnings:
            _WARNED.clear()


def close_engine() -> None:
    """Release the cached ONNX sessions. In-flight calls retain their own reference."""
    global _ENGINE, _ENGINE_KEY
    with _LOCK:
        _ENGINE = None
        _ENGINE_KEY = None


def _warn_once(key: str, message: str) -> None:
    with _LOCK:
        if key in _WARNED:
            return
        _WARNED.add(key)
    warnings.warn(message, UserWarning, stacklevel=3)


def _import_backends() -> tuple[Any | None, list[str]]:
    """Import optional OCR dependencies (`rapidocr`, `onnxruntime`)."""
    missing: list[str] = []
    rapidocr_mod = None
    for pkg in ("rapidocr", "onnxruntime"):
        try:
            mod = importlib.import_module(pkg)
            if mod is None:
                missing.append(pkg)
            elif pkg == "rapidocr":
                rapidocr_mod = mod
        except ImportError:
            missing.append(pkg)
    return (rapidocr_mod if not missing else None), missing


def _default_model_dir(rapidocr_mod: Any) -> Path:
    override = os.environ.get("PDF_PATCH_OCR_MODELS")
    if override:
        return Path(override).expanduser().resolve()
    return Path(rapidocr_mod.__file__).resolve().parent / "models"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def model_specs(model_dir: Path | str | None = None) -> list[ModelSpec]:
    """Return expected RapidOCR model files (detection + Korean PP-OCRv5 mobile recognition)."""
    rapidocr_mod, missing = _import_backends()
    if rapidocr_mod is None:
        raise RuntimeError(
            f"OCR extra is not installed (missing: {', '.join(missing)}). "
            'Install with: pip install "pdf-patch[ocr]"'
        )
    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.main import DEFAULT_CFG_PATH
    from rapidocr.utils.parse_parameters import ParseParams
    from rapidocr.utils.typings import EngineType, LangRec, ModelType, OCRVersion, TaskType

    cfg = ParseParams.load(DEFAULT_CFG_PATH)
    target_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else _default_model_dir(rapidocr_mod)

    det_info = InferSession.get_model_url(
        FileInfo(
            engine_type=EngineType.ONNXRUNTIME,
            ocr_version=cfg.Det.ocr_version,
            task_type=TaskType.DET,
            lang_type=cfg.Det.lang_type,
            model_type=cfg.Det.model_type,
        )
    )
    rec_info = InferSession.get_model_url(
        FileInfo(
            engine_type=EngineType.ONNXRUNTIME,
            ocr_version=OCRVersion.PPOCRV5,
            task_type=TaskType.REC,
            lang_type=LangRec.KOREAN,
            model_type=ModelType.MOBILE,
        )
    )
    specs: list[ModelSpec] = []
    for role, info in (("det", det_info), ("rec", rec_info)):
        url = str(info["model_dir"])
        name = Path(url).name
        sha = info.get("SHA256")
        specs.append(
            ModelSpec(
                role=role,
                name=name,
                path=target_dir / name,
                url=url,
                sha256=str(sha) if sha else None,
            )
        )
    return specs


def _models_present(specs: list[ModelSpec]) -> tuple[bool, list[ModelSpec]]:
    missing = [s for s in specs if not (s.path.is_file() and s.path.stat().st_size > 0)]
    return (not missing), missing


def available(model_dir: Path | str | None = None) -> bool:
    """True when rapidocr, onnxruntime, and all required local ONNX model files are present."""
    rapidocr_mod, missing = _import_backends()
    if rapidocr_mod is None or missing:
        return False
    try:
        specs = model_specs(model_dir)
    except Exception:  # noqa: BLE001
        return False
    ok, _ = _models_present(specs)
    return ok


def model_status(model_dir: Path | str | None = None, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Inspect whether OCR packages and local ONNX models are present."""
    rapidocr_mod, missing = _import_backends()
    if rapidocr_mod is None:
        return {
            "installed": False,
            "missing_packages": missing,
            "model_dir": str(Path(model_dir).expanduser().resolve()) if model_dir is not None else None,
            "ready": False,
            "models": [],
        }
    specs = model_specs(model_dir)
    target_dir = specs[0].path.parent if specs else _default_model_dir(rapidocr_mod)
    models = []
    all_ok = True
    for s in specs:
        present = s.path.is_file() and s.path.stat().st_size > 0
        size = s.path.stat().st_size if present else 0
        sha_ok: bool | None = None
        if present and verify_sha256:
            # A model without a published checksum cannot be verified, so it is never reported ready.
            sha_ok = bool(s.sha256) and _sha256_file(s.path).lower() == s.sha256.lower()
        if not present or sha_ok is False:
            all_ok = False
        models.append(
            {
                "role": s.role,
                "name": s.name,
                "path": str(s.path),
                "url": s.url,
                "sha256": s.sha256,
                "present": present,
                "size": size,
                "sha256_ok": sha_ok,
            }
        )
    return {
        "installed": True,
        "missing_packages": [],
        "model_dir": str(target_dir),
        "ready": all_ok,
        "models": models,
    }


def fetch_models(model_dir: Path | str | None = None, *, stream: TextIO | None = None) -> list[dict[str, Any]]:
    """Explicitly download missing/corrupted RapidOCR ONNX models and verify size + SHA-256."""
    out = stream or sys.stdout
    specs = model_specs(model_dir)
    results: list[dict[str, Any]] = []
    for s in specs:
        s.path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{s.role}] {s.name}", file=out)
        print(f"  url : {s.url}", file=out)
        print(f"  dest: {s.path}", file=out)
        if s.path.is_file() and s.path.stat().st_size > 0:
            size = s.path.stat().st_size
            actual = _sha256_file(s.path)
            if not s.sha256 or actual.lower() == s.sha256.lower():
                print(f"  status: already present ({size:,} bytes, sha256 verified)", file=out)
                results.append({"role": s.role, "name": s.name, "path": str(s.path), "size": size, "downloaded": False, "sha256": actual})
                continue
            print("  status: checksum mismatch on existing file; re-downloading", file=out)

        tmp = s.path.with_suffix(s.path.suffix + ".part")
        try:
            req = urllib.request.Request(s.url, headers={"User-Agent": "pdf-patch/0.0.1"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                cl_hdr = resp.headers.get("Content-Length") if hasattr(resp, "headers") and resp.headers else None
                expected_size = int(cl_hdr) if cl_hdr and cl_hdr.isdigit() else None
                h = hashlib.sha256()
                size = 0
                with open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        fh.write(chunk)
                        h.update(chunk)
                        size += len(chunk)
            if size <= 0:
                raise RuntimeError(f"downloaded empty file for {s.name}")
            if expected_size is not None and size != expected_size:
                raise RuntimeError(f"size mismatch for {s.name}: got {size} bytes, expected {expected_size}")
            actual = h.hexdigest()
            if s.sha256 and actual.lower() != s.sha256.lower():
                raise RuntimeError(f"SHA-256 mismatch for {s.name}: got {actual}, expected {s.sha256}")
            os.replace(tmp, s.path)
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise
        print(f"  status: downloaded ({size:,} bytes, sha256={actual[:16]}... ok)", file=out)
        results.append({"role": s.role, "name": s.name, "path": str(s.path), "size": size, "downloaded": True, "sha256": actual})

    close_engine()
    clear_cache()
    return results


def _get_engine(model_dir: Path | str | None = None) -> Any | None:
    """Return a cached offline RapidOCR instance, or None (with a one-time warning) if unavailable."""
    global _ENGINE, _ENGINE_KEY
    rapidocr_mod, missing = _import_backends()
    if rapidocr_mod is None:
        _warn_once(
            "missing_packages",
            f"pdf-patch OCR extra is not installed (missing: {', '.join(missing)}). "
            'Install with: pip install "pdf-patch[ocr]"',
        )
        return None
    try:
        specs = model_specs(model_dir)
    except Exception as exc:  # noqa: BLE001
        _warn_once("spec_error", f"pdf-patch OCR configuration unavailable: {exc}")
        return None
    ok, missing_models = _models_present(specs)
    if not ok:
        target = missing_models[0].path.parent
        names = ", ".join(m.name for m in missing_models)
        _warn_once(
            f"missing_models:{target}",
            f"pdf-patch OCR model(s) not found in {target} (missing: {names}). "
            "Run `pdf-patch ocr-models --fetch` to download them.",
        )
        return None

    by_role = {s.role: s for s in specs}
    key = (str(by_role["det"].path), str(by_role["rec"].path))
    with _LOCK:
        if _ENGINE is not None and _ENGINE_KEY == key:
            return _ENGINE
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

        # Pass explicit local model paths and disable the Chinese orientation classifier
        # (pages are rendered upright in displayed orientation, and the Chinese cls model
        # misclassifies upright Hangul lines as 180-degree rotated).
        engine = RapidOCR(
            params={
                "Global.log_level": "error",
                "Global.use_cls": False,
                "Global.max_side_len": _MAX_RENDER_SIDE,
                "Global.return_word_box": True,
                "Global.return_single_char_box": True,
                "Det.model_path": str(by_role["det"].path),
                # Detect at a bounded resolution. RapidOCR crops each recognized
                # line from the higher-resolution input for the Korean recognizer.
                "Det.limit_type": "max",
                "Det.limit_side_len": 1408,
                "Rec.model_path": str(by_role["rec"].path),
                "Rec.lang_type": LangRec.KOREAN,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
            }
        )
        _ENGINE = engine
        _ENGINE_KEY = key
        return engine


# ------------------------------------------------------------------ word splitting
def _quad_bbox(quad: Any) -> tuple[float, float, float, float]:
    xs = [float(pt[0]) for pt in quad]
    ys = [float(pt[1]) for pt in quad]
    return min(xs), min(ys), max(xs), max(ys)


def _split_line_proportional(bbox: tuple[float, float, float, float], text: str) -> list[tuple[float, float, float, float, str]]:
    """Fallback word splitter when per-character boxes are unavailable."""
    x0, y0, x1, y1 = bbox
    n = len(text)
    if n == 0 or x1 <= x0:
        return []
    weights = [0.5 if c.isascii() else 1.0 for c in text]
    total = sum(weights) or 1.0
    pos = [x0]
    acc = 0.0
    for w in weights:
        acc += w
        pos.append(x0 + (x1 - x0) * (acc / total))

    out: list[tuple[float, float, float, float, str]] = []
    i = 0
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        # Split empty bracket pairs ("[]" / "[ ]") into "[" and "]..." (matching PyMuPDF's
        # get_text("words") convention so checkbox detection and right-side labeling both work).
        if text[i] in OPEN_BRACKETS:
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] in CLOSE_BRACKETS:
                out.append((pos[i], y0, pos[i + 1], y1, text[i]))
                i = j
                continue
        start = i
        while i < n and not text[i].isspace():
            if text[i] in OPEN_BRACKETS:
                j = i + 1
                while j < n and text[j].isspace():
                    j += 1
                if j < n and text[j] in CLOSE_BRACKETS:
                    break
            i += 1
        tok = text[start:i]
        if tok:
            out.append((pos[start], y0, pos[i], y1, tok))
    return out


def _split_line_words(
    line_quad: Any,
    text: str,
    char_items: Any = None,
) -> list[tuple[float, float, float, float, str]]:
    """Split one OCR line into `(x0, y0, x1, y1, word)` in displayed pixel coordinates.

    Uses RapidOCR's per-character boxes when aligned with `text` (splitting on spaces,
    large horizontal gaps, and empty bracket checkbox pairs `[]`), falling back to
    proportional box splitting otherwise.
    """
    text = text.strip()
    if not text:
        return []
    lx0, ly0, lx1, ly1 = _quad_bbox(line_quad)
    lh = max(1.0, ly1 - ly0)

    nonspace = [ch for ch in text if not ch.isspace()]
    aligned_boxes: list[tuple[float, float, float, float]] | None = None
    if char_items and len(char_items) == len(nonspace):
        if all(
            isinstance(item, (tuple, list)) and len(item) >= 3 and item[0] == ch and item[2] is not None
            for item, ch in zip(char_items, nonspace)
        ):
            aligned_boxes = [_quad_bbox(item[2]) for item in char_items]

    if aligned_boxes is None:
        return _split_line_proportional((lx0, ly0, lx1, ly1), text)

    # Walk text indices alongside aligned non-space character boxes.
    tokens: list[tuple[float, float, float, float, str]] = []
    cur_chars: list[str] = []
    cur_box: list[float] | None = None
    prev_box: tuple[float, float, float, float] | None = None
    gap_thresh = 0.75 * lh
    horizontal = (lx1 - lx0) >= 0.67 * lh or len(nonspace) <= 1

    def flush() -> None:
        nonlocal cur_chars, cur_box
        if cur_chars and cur_box is not None:
            tokens.append((cur_box[0], cur_box[1], cur_box[2], cur_box[3], "".join(cur_chars)))
        cur_chars = []
        cur_box = None

    # Map each non-whitespace index in `text` to its char box index.
    ns_idx = 0
    i = 0
    n = len(text)
    had_space = False
    while i < n:
        ch = text[i]
        if ch.isspace():
            had_space = True
            i += 1
            continue

        cbox = aligned_boxes[ns_idx]
        # Split empty bracket pairs ("[]" / "[ ]") into "[" and "]..." (matching PyMuPDF's
        # get_text("words") convention so checkbox detection and right-side labeling both work).
        if ch in OPEN_BRACKETS:
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] in CLOSE_BRACKETS and ns_idx + 1 < len(aligned_boxes):
                flush()
                tokens.append((*cbox, ch))
                prev_box = cbox
                had_space = True
                ns_idx += 1
                i = j
                continue

        wide_gap = horizontal and prev_box is not None and (cbox[0] - prev_box[2]) >= gap_thresh
        if had_space or wide_gap:
            flush()
        cur_chars.append(ch)
        if cur_box is None:
            cur_box = [cbox[0], cbox[1], cbox[2], cbox[3]]
        else:
            cur_box[0] = min(cur_box[0], cbox[0])
            cur_box[1] = min(cur_box[1], cbox[1])
            cur_box[2] = max(cur_box[2], cbox[2])
            cur_box[3] = max(cur_box[3], cbox[3])
        prev_box = cbox
        had_space = False
        ns_idx += 1
        i += 1

    flush()
    return tokens


# ------------------------------------------------------------------ public API
def _cache_key(page: pymupdf.Page, dpi: int) -> tuple | None:
    doc = getattr(page, "parent", None)
    name = getattr(doc, "name", "") if doc is not None else ""
    if not name or doc.is_dirty:
        return None
    path = os.path.abspath(name)
    try:
        st = os.stat(path)
    except OSError:
        return None
    cb = tuple(round(v, 3) for v in page.cropbox)
    return (path, st.st_mtime_ns, st.st_size, int(page.number), int(page.rotation), cb, int(dpi),
            os.environ.get("PDF_PATCH_OCR_MODELS"))


def _page_image(page: pymupdf.Page, scale: float) -> tuple[np.ndarray, int, int]:
    """Render in displayed space and trim paper margins, retaining detector context."""
    import cv2

    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
    if not rgb.size:
        return rgb.copy(), 0, 0
    ink = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 225
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    left = top = 0
    if rows.size:
        left, top = max(0, int(cols[0]) - 32), max(0, int(rows[0]) - 32)
        rgb = rgb[top:rows[-1] + 33, left:cols[-1] + 33]
    # A contiguous, owned BGR array lets MuPDF release its pixmap before inference.
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), left, top


def _recognize_page(page: pymupdf.Page, scale: float) -> tuple[Any, int, int]:
    # RapidOCR mutates its detector/recognizer during inference. Queue concurrent
    # UI requests so only one set of page-sized tensors is live at a time.
    with _INFERENCE_LOCK:
        engine = _get_engine()
        if engine is None:
            return None, 0, 0
        try:
            img, left, top = _page_image(page, scale)
            return (engine(img) if img.size else None), left, top
        finally:
            # Some ONNX allocations depend on the shape of each Korean text line.
            # Keep the small word cache between requests and release the sessions.
            close_engine()


def page_words(page: pymupdf.Page, *, dpi: int = 200) -> list[tuple]:
    """Run local offline OCR on `page` and return words in PyMuPDF `get_text("words")` format.

    Returns `[(x0, y0, x1, y1, text, block_no, line_no, word_no), ...]` in UNROTATED page space.
    Returns `[]` (with a one-time warning) when RapidOCR, ONNX Runtime, or the local model
    files are unavailable. Never triggers a network download.
    """
    key = _cache_key(page, dpi)
    if key is not None:
        with _LOCK:
            cached = _CACHE.get(key)
            if cached is not None:
                _CACHE.move_to_end(key)
                return list(cached)

    scale = min(float(dpi) / 72, _MAX_RENDER_SIDE / max(page.rect.width, page.rect.height, 1))
    res, left, top = _recognize_page(page, scale)
    if res is None:
        return []
    txts = getattr(res, "txts", None)
    boxes = getattr(res, "boxes", None)
    word_results = getattr(res, "word_results", None) or ()
    if not txts or boxes is None or len(boxes) == 0:
        words: list[tuple] = []
    else:
        lines = []
        for idx, (quad, txt) in enumerate(zip(boxes, txts)):
            if not txt or not str(txt).strip():
                continue
            char_items = word_results[idx] if idx < len(word_results) else None
            lx0, ly0, lx1, ly1 = _quad_bbox(quad)
            cy = (ly0 + ly1) / 2.0 + top
            lines.append((cy, lx0, quad, str(txt), char_items))

        # Deterministic displayed reading order (top-to-bottom rows, left-to-right).
        lines.sort(key=lambda item: (round(item[0] / max(6.0, 0.08 * scale * 72)), item[1]))

        disp_box = pymupdf.Rect(0, 0, page.rect.width, page.rect.height)
        pbox = page_box(page)
        words = []
        for line_no, (_, _, quad, txt, char_items) in enumerate(lines):
            split = _split_line_words(quad, txt, char_items)
            word_no = 0
            for px0, py0, px1, py1, tok in split:
                disp = pymupdf.Rect((px0 + left) / scale, (py0 + top) / scale,
                                    (px1 + left) / scale, (py1 + top) / scale) & disp_box
                if disp.is_empty:
                    continue
                unrot = rect_from_displayed(page, disp) & pbox
                if unrot.is_empty:
                    continue
                words.append((float(unrot.x0), float(unrot.y0), float(unrot.x1), float(unrot.y1), tok, line_no, 0, word_no))
                word_no += 1

    if key is not None:
        with _LOCK:
            _CACHE[key] = list(words)
            _CACHE.move_to_end(key)
            while len(_CACHE) > CACHE_MAX_ENTRIES:
                _CACHE.popitem(last=False)

    return words
