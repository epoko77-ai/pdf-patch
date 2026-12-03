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

from .geometry import page_box, rect_from_displayed, rect_to_displayed

CACHE_MAX_ENTRIES = 64
_MAX_RENDER_SIDE = 2400
REGION_MAX_SIDE_PX = 768
REGION_MAX_SIDE_PT = 220.0
ENGINE_IDLE_SECONDS = 180.0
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
_IDLE_TIMER: threading.Timer | None = None
_PRELOAD_CANCEL: threading.Event | None = None
_CACHE: OrderedDict[tuple, list[tuple]] = OrderedDict()
_WARNED: set[str] = set()


def clear_cache(*, reset_warnings: bool = False) -> None:
    """Clear cached OCR word results (and optionally one-time warnings)."""
    with _LOCK:
        _CACHE.clear()
        if reset_warnings:
            _WARNED.clear()


def _cancel_idle_timer_unlocked() -> None:
    global _IDLE_TIMER
    if _IDLE_TIMER is not None:
        _IDLE_TIMER.cancel()
        _IDLE_TIMER = None


def _schedule_idle_release() -> None:
    """Release idle ONNX sessions after a quiet period while keeping active sessions warm."""
    global _IDLE_TIMER
    timeout = ENGINE_IDLE_SECONDS
    with _LOCK:
        _cancel_idle_timer_unlocked()
        if timeout <= 0 or _ENGINE is None:
            return
        timer = threading.Timer(timeout, _idle_close)
        timer.daemon = True
        _IDLE_TIMER = timer
        timer.start()


def _idle_close() -> None:
    if _INFERENCE_LOCK.acquire(blocking=False):
        try:
            close_engine()
        finally:
            _INFERENCE_LOCK.release()
    else:
        _schedule_idle_release()


def cancel_preload() -> None:
    """Cancel any in-flight background OCR model warmup."""
    global _PRELOAD_CANCEL
    with _LOCK:
        if _PRELOAD_CANCEL is not None:
            _PRELOAD_CANCEL.set()
            _PRELOAD_CANCEL = None


def close_engine() -> None:
    """Release the cached ONNX sessions. In-flight calls retain their own reference."""
    global _ENGINE, _ENGINE_KEY
    cancel_preload()
    with _LOCK:
        _cancel_idle_timer_unlocked()
        _ENGINE = None
        _ENGINE_KEY = None


def warm_engine(model_dir: Path | str | None = None, *, cancel: threading.Event | None = None) -> bool:
    """Eagerly load and cache the local ONNX detection + recognition sessions."""
    if cancel is not None and cancel.is_set():
        return False
    with _INFERENCE_LOCK:
        if cancel is not None and cancel.is_set():
            return False
        engine = _get_engine(model_dir)
        if engine is None:
            return False
        for loader_name in ("_load_det_model", "_load_rec_model"):
            if cancel is not None and cancel.is_set():
                return False
            loader = getattr(engine, loader_name, None)
            if callable(loader):
                loader()
        if cancel is not None and cancel.is_set():
            return False
        _schedule_idle_release()
        return True


def preload_async(model_dir: Path | str | None = None) -> threading.Event:
    """Start loading OCR ONNX sessions on a daemon thread; return a cancel Event."""
    global _PRELOAD_CANCEL
    cancel = threading.Event()
    if not available(model_dir):
        return cancel
    with _LOCK:
        if _PRELOAD_CANCEL is not None:
            _PRELOAD_CANCEL.set()
        if _ENGINE is not None and getattr(_ENGINE, "text_det", None) is not None and getattr(_ENGINE, "text_rec", None) is not None:
            _PRELOAD_CANCEL = None
            return cancel
        _PRELOAD_CANCEL = cancel

    def _run() -> None:
        try:
            warm_engine(model_dir, cancel=cancel)
        except Exception:  # noqa: BLE001
            pass

    thread = threading.Thread(target=_run, name="pdf-patch-ocr-preload", daemon=True)
    thread.start()
    return cancel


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


def _strip_ink_mask(
    strip: np.ndarray,
    *,
    inset_strip: bool = False,
    bg_collar: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return a boolean ink mask for a text strip on light, dark, or colored backgrounds."""
    import cv2

    if strip is None or not strip.size or strip.shape[0] < 2 or strip.shape[1] < 2:
        return None
    ref = bg_collar if (bg_collar is not None and bg_collar.size and bg_collar.shape[0] >= 2 and bg_collar.shape[1] >= 2) else None
    if strip.ndim == 3:
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        if ref is not None:
            ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY) if ref.ndim == 3 else ref
            rim = np.concatenate([ref[0], ref[-1], ref[:, 0], ref[:, -1]], axis=0).astype(np.float32)
            bg_col = np.median(rim, axis=0)
            bg_luma = float(np.median(np.concatenate([ref_g[0], ref_g[-1], ref_g[:, 0], ref_g[:, -1]])))
            bg_spread = 0.0
        elif inset_strip:
            bg_col = np.median(strip.reshape(-1, strip.shape[2]).astype(np.float32), axis=0)
            bg_luma = float(np.median(gray))
            bg_spread = 0.0
        else:
            rim = np.concatenate([strip[0], strip[-1], strip[:, 0], strip[:, -1]], axis=0).astype(np.float32)
            bg_col = np.median(rim, axis=0)
            bg_luma = float(np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])))
            top_iqr = float(np.max(np.percentile(strip[0].astype(np.float32), 75, axis=0) - np.percentile(strip[0].astype(np.float32), 25, axis=0)))
            bot_iqr = float(np.max(np.percentile(strip[-1].astype(np.float32), 75, axis=0) - np.percentile(strip[-1].astype(np.float32), 25, axis=0)))
            bg_spread = min(40.0, min(top_iqr, bot_iqr))
    else:
        gray = strip
        if ref is not None:
            ref_g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY) if ref.ndim == 3 else ref
            rim_g = np.concatenate([ref_g[0], ref_g[-1], ref_g[:, 0], ref_g[:, -1]]).astype(np.float32)
            bg_luma = float(np.median(rim_g))
            bg_spread = 0.0
        elif inset_strip:
            bg_luma = float(np.median(gray))
            bg_spread = 0.0
        else:
            rim_g = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]]).astype(np.float32)
            bg_luma = float(np.median(rim_g))
            top_iqr = float(np.percentile(gray[0].astype(np.float32), 75) - np.percentile(gray[0].astype(np.float32), 25))
            bot_iqr = float(np.percentile(gray[-1].astype(np.float32), 75) - np.percentile(gray[-1].astype(np.float32), 25))
            bg_spread = min(40.0, min(top_iqr, bot_iqr))
        bg_col = np.array([bg_luma], dtype=np.float32)

    paper_hi = float(np.percentile(gray, 90))
    dark_lo = float(np.percentile(gray, 5))
    # Classic light paper: keep standard threshold semantics while also detecting chromatic ink.
    if bg_luma >= 140.0 and paper_hi >= 100.0:
        ink: np.ndarray | None = None
        if paper_hi - dark_lo >= 24.0:
            thr = min(215.0, paper_hi - max(24.0, 0.30 * (paper_hi - dark_lo)))
            ink = gray < thr
        if strip.ndim == 3:
            diff_rgb = np.max(np.abs(strip.astype(np.float32) - bg_col), axis=2)
            p95_c = float(np.percentile(diff_rgb, 95))
            if p95_c >= max(36.0, bg_spread + 22.0):
                c_ink = diff_rgb > max(32.0, bg_spread + 18.0, 0.38 * p95_c)
                ink = c_ink if ink is None else (ink | c_ink)
        if ink is None or not ink.any():
            return None
        return ink

    # Dark or mid-tone colored background (slides, navy/burgundy panels, dark stripes/gradients):
    if strip.ndim == 3:
        diff = np.max(np.abs(strip.astype(np.float32) - bg_col), axis=2)
    else:
        diff = np.abs(gray.astype(np.float32) - bg_luma)
    peak = float(np.percentile(diff, 97))
    if peak < max(28.0, bg_spread + 20.0):
        return None
    thr = max(24.0, bg_spread + 14.0, 0.32 * peak)
    ink = diff > thr
    if not ink.any() or float(ink.mean()) > 0.80:
        return None
    return ink


def _fallback_ink_mask(interior: np.ndarray) -> np.ndarray | None:
    """Return an ink mask for small single-line crops on light paper OR crisp bright-on-dark slides.

    Returns ``None`` on solid/textured dark book covers lacking crisp bright strokes.
    """
    import cv2

    if interior is None or not interior.size or interior.shape[0] < 3 or interior.shape[1] < 3:
        return None
    gray = cv2.cvtColor(interior, cv2.COLOR_BGR2GRAY) if interior.ndim == 3 else interior
    # Use overall median (not 1-px outer border, which can be a dark page/frame stroke).
    bg_luma = float(np.median(gray))
    if bg_luma >= 110.0:
        paper = float(np.percentile(gray, 90))
        if paper < 110.0:
            return None
        ink = gray < min(210.0, paper - 28.0)
        if not ink.any() or float(ink.mean()) > 0.75:
            return None
        return ink
    # Dark background: require crisp high-contrast bright/colored strokes (>= 65 channel diff)
    # so dark cloth covers and blank black pages never hallucinate text.
    if interior.ndim == 3:
        bg_col = np.median(interior.reshape(-1, interior.shape[2]).astype(np.float32), axis=0)
        diff = np.max(np.abs(interior.astype(np.float32) - bg_col), axis=2)
    else:
        diff = np.abs(gray.astype(np.float32) - bg_luma)
    p98 = float(np.percentile(diff, 98))
    if p98 < 65.0:
        return None
    thr = max(45.0, 0.35 * p98)
    ink = diff > thr
    frac = float(ink.mean())
    if frac < 0.003 or frac > 0.65:
        return None
    return ink


def _split_line_words(
    line_quad: Any,
    text: str,
    char_items: Any = None,
    *,
    img_bgr: np.ndarray | None = None,
) -> list[tuple[float, float, float, float, str]]:
    """Split one OCR line into `(x0, y0, x1, y1, word)` in displayed pixel coordinates.

    Uses RapidOCR's per-character boxes when aligned with `text` (splitting on spaces,
    large horizontal/vertical gaps, and empty bracket checkbox pairs `[]`), falling back
    to proportional box splitting otherwise.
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
    lw = max(1.0, lx1 - lx0)
    gap_thresh = 0.75 * lh
    v_gap_thresh = 0.30 * lw
    horizontal = lw >= 0.67 * lh or len(nonspace) <= 1

    # On vertical lines, precompute the central column's vertical ink profile so a
    # CTC-skipped syllable (where ink physically fills the gap) never creates a false split.
    v_row_has_ink: np.ndarray | None = None
    v_strip_y0 = 0
    if not horizontal and img_bgr is not None and img_bgr.size:
        import cv2
        ih_i, iw_i = img_bgr.shape[:2]
        vx0 = max(0, int(np.floor(lx0 + 0.15 * lw)))
        vx1 = min(iw_i, int(np.ceil(lx1 - 0.15 * lw)))
        vy0 = max(0, int(np.floor(ly0)))
        vy1 = min(ih_i, int(np.ceil(ly1)))
        if vx1 - vx0 >= 3 and vy1 - vy0 >= 8:
            strip_v = img_bgr[vy0:vy1, vx0:vx1]
            pad_c = max(4, int(round(0.25 * lw)))
            collar_v = img_bgr[
                max(0, int(np.floor(ly0)) - pad_c):min(ih_i, int(np.ceil(ly1)) + pad_c),
                max(0, int(np.floor(lx0)) - pad_c):min(iw_i, int(np.ceil(lx1)) + pad_c),
            ]
            ink_v = _strip_ink_mask(strip_v, inset_strip=True, bg_collar=collar_v)
            if ink_v is not None:
                min_px = max(1, int(0.06 * (vx1 - vx0)))
                v_row_has_ink = ink_v.sum(axis=1) > min_px
                v_strip_y0 = vy0

    def _vertical_gap_is_blank(y_top: float, y_bot: float) -> bool:
        if v_row_has_ink is None:
            return True
        r0 = max(0, int(np.floor(y_top)) - v_strip_y0)
        r1 = min(len(v_row_has_ink), int(np.ceil(y_bot)) - v_strip_y0)
        if r1 <= r0:
            return False
        best = cur = 0
        for has in v_row_has_ink[r0:r1]:
            if not has:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best >= max(6, int(round(0.28 * lw)))

    # Detect unspaced inter-word gaps in horizontal runs (e.g. "BASIS&",
    # "Woolf,Virginia(Stephen)", "것입니다.그러나") when the recognizer omits a space,
    # verifying against actual blank columns in `img_bgr` so CTC spike jitter never
    # falsely splits an intact word like "ACTTV".
    h_col_has_ink: np.ndarray | None = None
    h_strip_x0 = 0
    h_glyph_h = lh
    if horizontal and len(nonspace) >= 2 and img_bgr is not None and img_bgr.size:
        import cv2
        ih_i, iw_i = img_bgr.shape[:2]
        hx0 = max(0, int(np.floor(lx0)))
        hx1 = min(iw_i, int(np.ceil(lx1)))
        hy0 = max(0, int(np.floor(ly0 + 0.10 * lh)))
        hy1 = min(ih_i, int(np.ceil(ly1 - 0.10 * lh)))
        if hx1 - hx0 >= 8 and hy1 - hy0 >= 4:
            strip_h = img_bgr[hy0:hy1, hx0:hx1]
            pad_c = max(4, int(round(0.25 * lh)))
            collar_h = img_bgr[
                max(0, int(np.floor(ly0)) - pad_c):min(ih_i, int(np.ceil(ly1)) + pad_c),
                max(0, int(np.floor(lx0)) - pad_c):min(iw_i, int(np.ceil(lx1)) + pad_c),
            ]
            ink_h = _strip_ink_mask(strip_h, inset_strip=True, bg_collar=collar_h)
            if ink_h is not None:
                if hx1 - hx0 >= 20:
                    r_rows = ink_h.mean(axis=1) >= 0.78
                    if r_rows.any():
                        ink_h = ink_h.copy()
                        ink_h[r_rows, :] = False
                ys_h = np.flatnonzero(ink_h.sum(axis=1) >= 2)
                if ys_h.size:
                    h_glyph_h = float(max(6.0, min(lh, float(ys_h[-1] - ys_h[0] + 1))))
                h_col_has_ink = ink_h.any(axis=0)
                h_strip_x0 = hx0

    def _horizontal_gap_is_blank(
        prev_b: tuple[float, float, float, float],
        cur_b: tuple[float, float, float, float],
        min_frac: float = 0.30,
    ) -> bool:
        if h_col_has_ink is None:
            return True
        c0 = max(0, int(np.floor(0.5 * (prev_b[0] + prev_b[2]))) - h_strip_x0)
        c1 = min(len(h_col_has_ink), int(np.ceil(0.5 * (cur_b[0] + cur_b[2]))) - h_strip_x0)
        if c1 <= c0:
            return False
        best = cur = 0
        for has in h_col_has_ink[c0:c1]:
            if not has:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best >= max(5 if min_frac < 0.25 else 6, int(round(min_frac * h_glyph_h)))

    ascii_split_at: set[int] = set()
    if horizontal and len(nonspace) >= 2:
        for k in range(1, len(nonspace)):
            box_gap = aligned_boxes[k][0] - aligned_boxes[k - 1][2]
            is_ascii_gap = (
                ord(nonspace[k - 1]) < 128
                and ord(nonspace[k]) < 128
                and box_gap >= 0.34 * lh
            )
            is_bullet_sep = (
                h_col_has_ink is not None
                and (nonspace[k - 1] in "•·・" or nonspace[k] in "•·・")
            )
            bullet_ascii = is_bullet_sep and (
                (nonspace[k] in "•·・" and ord(nonspace[k - 1]) < 128)
                or (nonspace[k - 1] in "•·・" and ord(nonspace[k]) < 128)
            )
            is_punct_gap = (
                h_col_has_ink is not None
                and nonspace[k - 1] in ".,;:"
                and not (nonspace[k - 1] in ".," and k >= 2 and nonspace[k - 2].isdigit() and nonspace[k].isdigit())
                and box_gap >= 0.28 * lh
            )
            if (is_ascii_gap or is_punct_gap) and _horizontal_gap_is_blank(aligned_boxes[k - 1], aligned_boxes[k]):
                ascii_split_at.add(k)
            elif is_bullet_sep and _horizontal_gap_is_blank(
                aligned_boxes[k - 1], aligned_boxes[k], min_frac=0.16 if bullet_ascii else 0.26
            ):
                ascii_split_at.add(k)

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

        wide_gap = (
            (
                horizontal
                and prev_box is not None
                and ((cbox[0] - prev_box[2]) >= gap_thresh or ns_idx in ascii_split_at)
            )
            or (
                not horizontal
                and prev_box is not None
                and (cbox[1] - prev_box[3]) >= v_gap_thresh
                and _vertical_gap_is_blank(prev_box[3], cbox[1])
            )
        )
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


# ------------------------------------------------------------------ ink refinement & public API
def _refine_word_boxes_to_ink(
    img_bgr: np.ndarray,
    line_quad: Any,
    tokens: list[tuple[float, float, float, float, str]],
    char_items: Any = None,
) -> list[tuple[float, float, float, float, str]]:
    """Snap CTC/proportional word boxes to actual glyph ink components inside the line."""
    if not tokens or img_bgr is None or not img_bgr.size:
        return tokens
    import cv2

    img_h, img_w = img_bgr.shape[:2]
    lx0, ly0, lx1, ly1 = _quad_bbox(line_quad)
    lw, lh = max(1.0, lx1 - lx0), max(1.0, ly1 - ly0)
    horizontal = lw >= 0.85 * lh
    vertical = not horizontal and lh >= 1.5 * lw
    if not horizontal and not vertical:
        return tokens

    if horizontal:
        pad_x = max(4, int(round(0.45 * lh)))
        pad_y = max(2, int(round(0.15 * lh)))
        sx0 = max(0, int(np.floor(min(t[0] for t in tokens))) - pad_x)
        sx1 = min(img_w, int(np.ceil(max(t[2] for t in tokens))) + pad_x)
        sy0 = max(0, int(np.floor(min(ly0, min(t[1] for t in tokens)))) - pad_y)
        sy1 = min(img_h, int(np.ceil(max(ly1, max(t[3] for t in tokens)))) + pad_y)
    else:
        pad_x = max(2, int(round(0.15 * lw)))
        pad_y = max(4, int(round(0.45 * lw)))
        sx0 = max(0, int(np.floor(min(lx0, min(t[0] for t in tokens)))) - pad_x)
        sx1 = min(img_w, int(np.ceil(max(lx1, max(t[2] for t in tokens)))) + pad_x)
        sy0 = max(0, int(np.floor(min(ly0, min(t[1] for t in tokens)))) - pad_y)
        sy1 = min(img_h, int(np.ceil(max(ly1, max(t[3] for t in tokens)))) + pad_y)

    if sx1 - sx0 < 3 or sy1 - sy0 < 3:
        return tokens

    strip = img_bgr[sy0:sy1, sx0:sx1]
    ink = _strip_ink_mask(strip, inset_strip=False)
    if ink is None:
        return tokens

    sh, sw = ink.shape
    # Suppress full-span horizontal/vertical rules (measured over the actual text span,
    # not including white strip padding) so underlines never glue adjacent words together.
    if horizontal and sw >= 24:
        tx0 = max(0, int(np.floor(lx0)) - sx0)
        tx1 = min(sw, int(np.ceil(lx1)) - sx0)
        span_w = tx1 - tx0
        rule_rows = (
            (ink[:, tx0:tx1].mean(axis=1) >= 0.78)
            if span_w >= 20
            else (ink.mean(axis=1) >= 0.85)
        )
        if rule_rows.any():
            ink = ink.copy()
            ink[rule_rows, :] = False
    elif vertical and sh >= 24:
        ty0 = max(0, int(np.floor(ly0)) - sy0)
        ty1 = min(sh, int(np.ceil(ly1)) - sy0)
        span_h = ty1 - ty0
        rule_cols = (
            (ink[ty0:ty1, :].mean(axis=0) >= 0.78)
            if span_h >= 20
            else (ink.mean(axis=0) >= 0.85)
        )
        if rule_cols.any():
            ink = ink.copy()
            ink[:, rule_cols] = False

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return tokens

    thick_ref = lh if horizontal else lw
    comps: list[tuple[float, float, float, float, int]] = []
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        ch = int(stats[k, cv2.CC_STAT_HEIGHT])
        if area < 2 and max(cw, ch) < 2:
            continue
        if horizontal and ch >= sh - 1 and cw <= max(3, int(round(0.14 * thick_ref))):
            continue
        if vertical and cw >= sw - 1 and ch <= max(3, int(round(0.14 * thick_ref))):
            continue
        # Reject partial underlines / box rules and hollow multi-character frames
        # (e.g. decorative bookplate borders whose thin rims enclose the whole word).
        if horizontal and cw >= 2.2 * thick_ref and ch <= max(3, int(round(0.18 * thick_ref))):
            continue
        if vertical and ch >= 2.2 * thick_ref and cw <= max(3, int(round(0.18 * thick_ref))):
            continue
        if horizontal and cw >= max(1.1 * ch, 1.0 * thick_ref) and ch >= 0.65 * thick_ref and area < 0.14 * cw * ch:
            continue
        if vertical and ch >= max(1.1 * cw, 1.0 * thick_ref) and cw >= 0.65 * thick_ref and area < 0.14 * cw * ch:
            continue
        cl = float(sx0 + stats[k, cv2.CC_STAT_LEFT])
        ct = float(sy0 + stats[k, cv2.CC_STAT_TOP])
        # Reject adjacent-line/barcode bleed touching the outer cross-axis edge of the strip.
        if horizontal and (ct <= sy0 + 0.5 or ct + ch >= sy1 - 0.5) and ch < 0.75 * lh:
            continue
        if vertical and (cl <= sx0 + 0.5 or cl + cw >= sx1 - 0.5) and cw < 0.75 * lw:
            continue
        comps.append((cl, ct, cl + cw, ct + ch, area))
    if not comps:
        return tokens

    assigned: list[list[tuple[float, float, float, float, int]]] = [[] for _ in tokens]
    max_reach = 0.35 * thick_ref
    max_extend = 0.45 * thick_ref
    n_tok = len(tokens)
    for comp in comps:
        cx0, cy0, cx1, cy1, _carea = comp
        a0, a1 = (cx0, cx1) if horizontal else (cy0, cy1)
        b0, b1 = (cy0, cy1) if horizontal else (cx0, cx1)
        alen = max(1.0, a1 - a0)
        ac = 0.5 * (a0 + a1)
        bc = 0.5 * (b0 + b1)
        best_i = -1
        best_key: tuple[float, float] = (-1.0, float("inf"))
        for i, (wx0, wy0, wx1, wy1, _) in enumerate(tokens):
            t0, t1 = (wx0, wx1) if horizontal else (wy0, wy1)
            u0, u1 = (wy0, wy1) if horizontal else (wx0, wx1)
            # Keep cross-axis center inside the word band so adjacent-line ink never attaches.
            if not (u0 - 0.15 * thick_ref <= bc <= u1 + 0.15 * thick_ref):
                continue
            # Keep components inside midpoint guards against neighboring words.
            if i > 0:
                p1 = tokens[i - 1][2] if horizontal else tokens[i - 1][3]
                lo_guard = 0.5 * (p1 + t0) if p1 <= t0 else t0 - 0.15 * thick_ref
            else:
                lo_guard = t0 - max_reach
            if i + 1 < n_tok:
                n0 = tokens[i + 1][0] if horizontal else tokens[i + 1][1]
                hi_guard = 0.5 * (t1 + n0) if n0 >= t1 else t1 + 0.15 * thick_ref
            else:
                hi_guard = t1 + max_reach
            ov = max(0.0, min(a1, t1) - max(a0, t0))
            frac = ov / alen
            dist = max(t0 - ac, ac - t1, 0.0)
            edge_gap = max(t0 - a1, a0 - t1, 0.0)
            # Attach close broken edge strokes (e.g. a split trailing letter leg) or a
            # dropped contiguous vertical CJK/Hangul syllable inside the midpoint guard.
            # On horizontal lines, scale edge reach by actual glyph height (not bloated
            # detector height) so full neighboring glyphs outside the CTC box never attach.
            edge_ref = min(thick_ref, b1 - b0) if horizontal else thick_ref
            near_edge = (
                edge_gap <= 0.25 * edge_ref
                and dist <= 0.40 * edge_ref
                and alen <= 0.45 * edge_ref
                and (b1 - b0) >= 0.25 * thick_ref
            )
            near_vert_syllable = (
                vertical
                and edge_gap <= 0.16 * thick_ref
                and alen <= 0.65 * thick_ref
                and (b1 - b0) >= 0.30 * thick_ref
                and a0 >= t0 - 0.70 * thick_ref
                and a1 <= t1 + 0.70 * thick_ref
                and a0 >= lo_guard - 1.0
                and a1 <= hi_guard + 1.0
            )
            # Never let a merged multi-glyph / rule component pull the box far past its OCR edge.
            if not near_vert_syllable and (a0 < t0 - max_extend or a1 > t1 + max_extend):
                continue
            if (frac >= 0.25 or near_edge or near_vert_syllable) and lo_guard <= ac <= hi_guard:
                key = (frac if frac >= 0.25 else (0.12 if near_edge else 0.08), -dist)
                if key > best_key:
                    best_key = key
                    best_i = i
        if best_i >= 0:
            assigned[best_i].append(comp)

    def _weighted_median(vals: list[float], weights: list[float]) -> float:
        pairs = sorted(zip(vals, weights), key=lambda p: p[0])
        half = 0.5 * sum(weights)
        acc = 0.0
        for v, w in pairs:
            acc += w
            if acc >= half:
                return v
        return pairs[-1][0]

    parsed_chars: list[tuple[str, float, float]] = []
    if char_items:
        for item in char_items:
            if isinstance(item, (tuple, list)) and len(item) >= 3 and item[2] is not None:
                cb = _quad_bbox(item[2])
                parsed_chars.append((str(item[0]), cb[0], cb[2]))

    refined: list[tuple[float, float, float, float, str]] = []
    for i, (wx0, wy0, wx1, wy1, tok) in enumerate(tokens):
        grp = assigned[i]
        if not grp:
            # When an underline or stamp frame merges the whole word into one oversized CC,
            # trim pure-paper top/bottom margins inside the token's column slice so the box
            # stays tight to actual glyph ink instead of keeping bloated detector padding.
            if horizontal:
                lx_c0 = max(0, int(np.floor(wx0)) - sx0)
                lx_c1 = min(sw, int(np.ceil(wx1)) - sx0)
                ly_c0 = max(0, int(np.floor(wy0)) - sy0)
                ly_c1 = min(sh, int(np.ceil(wy1)) - sy0)
                if lx_c1 - lx_c0 >= 4 and ly_c1 - ly_c0 >= 6:
                    sub = ink[ly_c0:ly_c1, lx_c0:lx_c1]
                    if sub.size and sub.any():
                        sub_clean = sub.copy()
                        r_rule = sub_clean.mean(axis=1) >= 0.78
                        if r_rule.any() and not r_rule.all():
                            sub_clean[r_rule, :] = False
                        c_rule = sub_clean.mean(axis=0) >= 0.78
                        if c_rule.any() and not c_rule.all():
                            sub_clean[:, c_rule] = False
                        ys_sub = np.flatnonzero(sub_clean.sum(axis=1) >= 2)
                        if ys_sub.size:
                            ty_lo = float(sy0 + ly_c0 + int(ys_sub[0]))
                            ty_hi = float(sy0 + ly_c0 + int(ys_sub[-1]) + 1)
                            if (ty_hi - ty_lo) >= max(4.0, 0.25 * (wy1 - wy0)):
                                refined.append((wx0, max(wy0, ty_lo), wx1, min(wy1, ty_hi), tok))
                                continue
            refined.append((wx0, wy0, wx1, wy1, tok))
            continue
        # Drop isolated dust specks, broken dotted borders, and adjacent-line/column bleed
        # using substantial components so tiny fragments can never outvote real glyphs.
        max_area = max(c[4] for c in grp)
        max_span = max((c[3] - c[1]) if horizontal else (c[2] - c[0]) for c in grp)

        def _is_flat_rule_crumb(c: tuple[float, float, float, float, int]) -> bool:
            cw_c, ch_c = max(1.0, c[2] - c[0]), max(1.0, c[3] - c[1])
            if horizontal:
                return ch_c < 0.28 * max_span and cw_c >= 3.5 * ch_c
            return cw_c < 0.28 * max_span and ch_c >= 3.5 * cw_c

        has_cjk_tok = any(
            (0xAC00 <= ord(ch) <= 0xD7A3) or (0x4E00 <= ord(ch) <= 0x9FFF)
            for ch in tok
        )
        major = [
            c for c in grp
            if not _is_flat_rule_crumb(c)
            and (c[4] >= 0.15 * max_area or ((c[3] - c[1]) if horizontal else (c[2] - c[0])) >= 0.45 * max_span)
        ]
        if major:
            if len(major) >= 3:
                centers_u = [0.5 * ((c[1] + c[3]) if horizontal else (c[0] + c[2])) for c in major]
                spans_u = [(c[3] - c[1]) if horizontal else (c[2] - c[0]) for c in major]
                weights = [float(c[4]) for c in major]
                med_u = _weighted_median(centers_u, weights)
                med_t = _weighted_median(spans_u, weights)
                tol_u = max(0.60 * med_t, 0.34 * thick_ref)
                band_lo = med_u - 0.55 * med_t
                band_hi = med_u + 0.55 * med_t
                tok_u0, tok_u1 = (wy0, wy1) if horizontal else (wx0, wx1)
                tok_span = max(1.0, tok_u1 - tok_u0)
                # Stacked Hangul syllables (e.g. '유출', '홍길동') split into upper and lower jamo
                # tiers (~45% of line height each); never drop the opposite tier inside [tok_u0, tok_u1].
                keep_stacked_tier = has_cjk_tok and med_t < 0.72 * tok_span
                core_major = [
                    c for c, cu in zip(major, centers_u)
                    if (
                        abs(cu - med_u) <= tol_u
                        and (min(c[3] if horizontal else c[2], band_hi) - max(c[1] if horizontal else c[0], band_lo)) > 0.0
                    )
                    or (
                        keep_stacked_tier
                        and (c[1] if horizontal else c[0]) >= tok_u0 - max(2.0, 0.12 * tok_span)
                        and (c[3] if horizontal else c[2]) <= tok_u1 + max(2.0, 0.12 * tok_span)
                    )
                ]
                if core_major:
                    major = core_major
            core_u0 = min((c[1] if horizontal else c[0]) for c in major)
            core_u1 = max((c[3] if horizontal else c[2]) for c in major)
            major_set = set(id(c) for c in major)
            filtered: list[tuple[float, float, float, float, int]] = []
            for c in grp:
                if id(c) in major_set:
                    filtered.append(c)
                    continue
                cu0, cu1 = (c[1], c[3]) if horizontal else (c[0], c[2])
                # Keep non-dust inner strokes lying inside the core glyph band.
                if cu0 >= core_u0 - 1.0 and cu1 <= core_u1 + 1.0 and c[4] >= 3:
                    filtered.append(c)
                    continue
                # Preserve compact horizontal diacritics/dots ('i', 'j') and detached Hangul top ticks
                # (e.g. top bar of 'ㅊ'/'ㅎ' in '출', '홍') directly above a syllable body.
                if horizontal and c[4] >= 4:
                    cw_c, ch_c = c[2] - c[0], c[3] - c[1]
                    max_tick_w = 0.65 * thick_ref if has_cjk_tok else 0.35 * thick_ref
                    max_tick_ar = 4.2 if has_cjk_tok else 2.5
                    if (
                        cw_c <= max_tick_w
                        and ch_c <= 0.35 * thick_ref
                        and cw_c < max_tick_ar * max(1.0, ch_c)
                        and core_u0 - 0.38 * max_span <= c[1] <= core_u0 + 1.0
                        and any(min(c[2], m[2]) - max(c[0], m[0]) > 0.0 for m in major)
                    ):
                        filtered.append(c)
                        continue
                    # Also preserve bottom Hangul jamo bars (e.g. 'ㅗ'/'ㅡ') sitting directly under a body.
                    if (
                        has_cjk_tok
                        and cw_c <= 0.95 * thick_ref
                        and ch_c <= 0.35 * thick_ref
                        and core_u1 - 1.0 <= c[3] <= core_u1 + 0.38 * max_span
                        and any(min(c[2], m[2]) - max(c[0], m[0]) > 0.0 for m in major)
                    ):
                        filtered.append(c)
            if filtered:
                grp = filtered
        # On vertical lines, absorb any unbroken chain of same-column syllables inside the
        # detector quad [ly0, ly1] that CTC dropped at the token's leading/trailing edge,
        # without ever crossing a real vertical word space (> 0.28 * lw_ink) or neighbor guard.
        if vertical and grp:
            ux0_v = min(c[0] for c in grp)
            uy0_v = min(c[1] for c in grp)
            ux1_v = max(c[2] for c in grp)
            uy1_v = max(c[3] for c in grp)
            lw_ink_v = max(6.0, ux1_v - ux0_v)
            max_syl_gap = max(4.0, 0.28 * lw_ink_v)
            lo_lim = max(ly0 - 2.0, tokens[i - 1][3] + 1.0) if i > 0 else (ly0 - 2.0)
            hi_lim = min(ly1 + 2.0, tokens[i + 1][1] - 1.0) if i + 1 < n_tok else (ly1 + 2.0)
            in_grp = {id(c) for c in grp}
            cands = [
                c for c in comps
                if id(c) not in in_grp
                and not _is_flat_rule_crumb(c)
                and c[1] >= lo_lim and c[3] <= hi_lim
                and (c[1] < uy0_v or c[3] > uy1_v)
                and (c[3] - c[1]) <= 1.35 * lw_ink_v
                and (c[2] - c[0]) <= 1.35 * lw_ink_v
                and (ux0_v - 0.15 * lw_ink_v <= 0.5 * (c[0] + c[2]) <= ux1_v + 0.15 * lw_ink_v)
            ]
            grew = True
            while grew and cands:
                grew = False
                rem = []
                for c in cands:
                    if max(uy0_v - c[3], c[1] - uy1_v, 0.0) <= max_syl_gap:
                        grp.append(c)
                        uy0_v = min(uy0_v, c[1])
                        uy1_v = max(uy1_v, c[3])
                        grew = True
                    else:
                        rem.append(c)
                cands = rem
        ux0 = min(c[0] for c in grp)
        uy0 = min(c[1] for c in grp)
        ux1 = max(c[2] for c in grp)
        uy1 = max(c[3] for c in grp)
        if horizontal:
            orig_w = max(1.0, wx1 - wx0)
            orig_h = max(1.0, wy1 - wy0)
            new_w = ux1 - ux0
            new_h = uy1 - uy0
            # Guard against degenerate merges or collapsed punctuation.
            if (min(ux1, wx1) <= max(ux0, wx0)) or not (0.45 * orig_w <= new_w <= max(orig_w * 1.65, orig_w + 1.1 * lh)):
                refined.append((wx0, wy0, wx1, wy1, tok))
                continue
            rx0 = max(0.0, ux0)
            rx1 = min(float(img_w), ux1)
            # Snap vertically to actual glyph ink instead of keeping bloated detector padding.
            if new_h >= max(4.0, 0.28 * orig_h):
                ry0 = max(0.0, uy0)
                ry1 = min(float(img_h), uy1)
            else:
                ry0 = min(wy0, max(ly0 - 2.0, uy0 - 1.0))
                ry1 = max(wy1, min(ly1 + 2.0, uy1 + 1.0))
            # Ink-confirmed inter-word split for unspaced horizontal ASCII tokens
            # (e.g. "EXLIBRIS" when detector height padding hid the space from CTC boxes).
            # Measure gaps directly on the full `ink` mask so hyphens/punctuation (e.g.
            # "104-10059-10218") are never mistaken for blank spaces, and tolerate single-px
            # touching pairs where len(ink_runs) < len(tok).
            split_done = False
            if len(tok) >= 4 and tok.isascii() and major:
                ix0 = max(0, int(np.floor(rx0)) - sx0)
                ix1 = min(sw, int(np.ceil(rx1)) - sx0)
                iy0 = max(0, int(np.floor(ry0)) - sy0)
                iy1 = min(sh, int(np.ceil(ry1)) - sy0)
                if ix1 - ix0 >= 8 and iy1 - iy0 >= 6:
                    word_ink = ink[iy0:iy1, ix0:ix1].copy()
                    # Strip local horizontal box borders/underlines (e.g. framed bookplates)
                    # without touching narrow punctuation like hyphens (which fill < 20% of a row).
                    w_rule_rows = word_ink.mean(axis=1) >= 0.72
                    if w_rule_rows.any() and not w_rule_rows.all():
                        word_ink[w_rule_rows, :] = False
                    # Inspect the vertical band of normal-height `major` glyphs (excluding tall
                    # frame pillars > 1.55 * med_h, while preserving tall capital crossbars like
                    # 'T' above lowercase 'erms' and midline punctuation like hyphens).
                    maj_hs = [c[3] - c[1] for c in major]
                    med_maj_h = float(np.median(maj_hs))
                    glyph_major = [c for c, h_c in zip(major, maj_hs) if h_c <= 1.55 * max(med_maj_h, 6.0)] or major
                    maj_y0 = max(iy0, int(np.floor(min(c[1] for c in glyph_major))) - sy0)
                    maj_y1 = min(iy1, int(np.ceil(max(c[3] for c in glyph_major))) - sy0)
                    if maj_y1 - maj_y0 >= 6:
                        band_ink = word_ink[maj_y0 - iy0:maj_y1 - iy0, :]
                        band_y_off = maj_y0
                    else:
                        band_ink = word_ink
                        band_y_off = iy0
                    col_any = band_ink.any(axis=0)
                    ink_runs: list[tuple[int, int]] = []
                    run_start = -1
                    for cx_i, has in enumerate(col_any):
                        if has and run_start < 0:
                            run_start = cx_i
                        elif not has and run_start >= 0:
                            ink_runs.append((run_start, cx_i))
                            run_start = -1
                    if run_start >= 0:
                        ink_runs.append((run_start, len(col_any)))
                    med_gh = float(np.median([c[3] - c[1] for c in major]))
                    if med_gh >= 6.0 and len(ink_runs) >= 3:
                        ink_gaps = [ink_runs[idx_r][0] - ink_runs[idx_r - 1][1] for idx_r in range(1, len(ink_runs))]
                        # Map token chars to aligned char boxes if available.
                        tok_cxs: list[float] | None = None
                        if parsed_chars:
                            in_tok = [
                                (ch, 0.5 * (cx0 + cx1))
                                for ch, cx0, cx1 in parsed_chars
                                if rx0 - 8.0 <= 0.5 * (cx0 + cx1) <= rx1 + 8.0
                            ]
                            if len(in_tok) == len(tok) and "".join(ch for ch, _ in in_tok) == tok:
                                tok_cxs = [cx for _, cx in in_tok]
                        # If aligned char boxes are available, drop outer frame-border ink runs
                        # sitting beyond the outer letters (separated by a gap from all chars).
                        if tok_cxs is not None:
                            c_min_x, c_max_x = min(tok_cxs), max(tok_cxs)
                            while len(ink_runs) >= 3 and (sx0 + ix0 + ink_runs[-1][0]) > c_max_x + 0.35 * med_gh:
                                ink_runs.pop()
                            while len(ink_runs) >= 3 and (sx0 + ix0 + ink_runs[0][1]) < c_min_x - 0.35 * med_gh:
                                ink_runs.pop(0)
                            ink_gaps = [ink_runs[idx_r][0] - ink_runs[idx_r - 1][1] for idx_r in range(1, len(ink_runs))]
                        gap_cuts: list[tuple[int, int]] = []  # (run_split_idx, char_split_idx)
                        tot_ink_w = float(sum(r1 - r0 for r0, r1 in ink_runs))
                        is_numeric_id = all(ch.isdigit() or ch in "-./:" for ch in tok)
                        for idx_g, gap_v in enumerate(ink_gaps):
                            others = [og for j_o, og in enumerate(ink_gaps) if j_o != idx_g and og < 0.40 * med_gh]
                            if len(others) < 2:
                                continue
                            med_other = float(np.median(others))
                            if gap_v < max(6.0, 0.42 * med_gh) or gap_v < 2.4 * max(med_other, 1.5):
                                continue
                            gap_mid_x = sx0 + ix0 + 0.5 * (ink_runs[idx_g][1] + ink_runs[idx_g + 1][0])
                            if len(ink_runs) == len(tok):
                                char_k = idx_g + 1
                            elif tok_cxs is not None:
                                char_k = sum(1 for cx in tok_cxs if cx < gap_mid_x)
                            else:
                                left_w = float(sum(r1 - r0 for r0, r1 in ink_runs[:idx_g + 1]))
                                char_k = int(round(len(tok) * (left_w / max(tot_ink_w, 1.0))))
                            if not (1 <= char_k < len(tok)):
                                continue
                            left_ch, right_ch = tok[char_k - 1], tok[char_k]
                            # Narrow stems ('1', 'I', 'l') and tabular digits carry wide side bearings;
                            # require a clearly larger word-space gap before splitting beside them.
                            if (is_numeric_id or left_ch in "1Ilij|" or right_ch in "1Ilij|") and gap_v < 0.58 * med_gh:
                                continue
                            if left_ch.isalnum() and right_ch.isalnum():
                                if not gap_cuts or char_k > gap_cuts[-1][1]:
                                    gap_cuts.append((idx_g + 1, char_k))
                        if gap_cuts:
                            r_starts = [0] + [rc for rc, _ in gap_cuts]
                            r_ends = [rc for rc, _ in gap_cuts] + [len(ink_runs)]
                            c_starts = [0] + [cc for _, cc in gap_cuts]
                            c_ends = [cc for _, cc in gap_cuts] + [len(tok)]
                            sub_items: list[tuple[float, float, float, float, str]] = []
                            for rs, re_i, cs, ce in zip(r_starts, r_ends, c_starts, c_ends):
                                sub_tok = tok[cs:ce]
                                if not sub_tok or re_i <= rs:
                                    continue
                                col_l = ink_runs[rs][0]
                                col_r = ink_runs[re_i - 1][1]
                                sub_slice = band_ink[:, col_l:col_r]
                                ys_s = np.flatnonzero(sub_slice.any(axis=1))
                                if not ys_s.size:
                                    continue
                                sx_l = max(0.0, float(sx0 + ix0 + col_l))
                                sx_r = min(float(img_w), float(sx0 + ix0 + col_r))
                                sy_t = max(0.0, float(sy0 + band_y_off + int(ys_s[0])))
                                sy_b = min(float(img_h), float(sy0 + band_y_off + int(ys_s[-1]) + 1))
                                sub_items.append((sx_l, sy_t, sx_r, sy_b, sub_tok))
                            if len(sub_items) >= 2:
                                refined.extend(sub_items)
                                split_done = True
            if not split_done:
                refined.append((rx0, ry0, rx1, ry1, tok))
        else:
            orig_h = max(1.0, wy1 - wy0)
            orig_w = max(1.0, wx1 - wx0)
            new_h = uy1 - uy0
            new_w = ux1 - ux0
            if (min(uy1, wy1) <= max(uy0, wy0)) or not (0.45 * orig_h <= new_h <= max(orig_h * 1.65, orig_h + 1.1 * lw)):
                refined.append((wx0, wy0, wx1, wy1, tok))
                continue
            if new_w >= max(4.0, 0.28 * orig_w):
                rx0 = max(0.0, ux0)
                rx1 = min(float(img_w), ux1)
            else:
                rx0 = min(wx0, max(lx0 - 2.0, ux0 - 1.0))
                rx1 = max(wx1, min(lx1 + 2.0, ux1 + 1.0))
            ry0 = max(0.0, uy0)
            ry1 = min(float(img_h), uy1)
            # Ink-confirmed vertical split: if a vertical token spans a genuine blank-paper
            # word gap (e.g. recognizer hallucinated a separator dot across empty paper),
            # split it into separate vertical words along the actual ink runs.
            v_split_done = False
            if len(tok) >= 3 and len(grp) >= 3:
                y_runs: list[list[float]] = []
                for c in sorted(grp, key=lambda item: item[1]):
                    if y_runs and c[1] <= y_runs[-1][3] + 2.0:
                        y_runs[-1][0] = min(y_runs[-1][0], c[0])
                        y_runs[-1][2] = max(y_runs[-1][2], c[2])
                        y_runs[-1][3] = max(y_runs[-1][3], c[3])
                    else:
                        y_runs.append([c[0], c[1], c[2], c[3]])
                lw_ink = max(6.0, ux1 - ux0)
                if len(y_runs) >= 2:
                    y_gaps = [y_runs[idx_r][1] - y_runs[idx_r - 1][3] for idx_r in range(1, len(y_runs))]
                    v_cuts: list[int] = []
                    for idx_g, gap_v in enumerate(y_gaps):
                        others = [og for j_o, og in enumerate(y_gaps) if j_o != idx_g and og < 0.48 * lw_ink]
                        med_other = float(np.median(others)) if others else 2.0
                        if gap_v >= max(10.0, 0.48 * lw_ink) and gap_v >= 2.2 * max(med_other, 2.0):
                            v_cuts.append(idx_g + 1)
                    if v_cuts:
                        starts = [0] + v_cuts
                        ends = v_cuts + [len(y_runs)]
                        chunks = [y_runs[s_i:e_i] for s_i, e_i in zip(starts, ends)]
                        heights_c = [max(1.0, max(r[3] for r in ch) - min(r[1] for r in ch)) for ch in chunks]
                        tot_h = sum(heights_c)
                        clean_tok = tok.strip("·•・. ")
                        n_ch = len(clean_tok)
                        if n_ch >= len(chunks):
                            # Allocate characters proportionally to each vertical chunk's ink height.
                            raw_counts = [max(1, int(round(n_ch * (h_c / tot_h)))) for h_c in heights_c]
                            while sum(raw_counts) > n_ch:
                                idx_max = max(range(len(raw_counts)), key=lambda k: raw_counts[k])
                                if raw_counts[idx_max] <= 1:
                                    break
                                raw_counts[idx_max] -= 1
                            while sum(raw_counts) < n_ch:
                                idx_max = max(range(len(heights_c)), key=lambda k: heights_c[k] / raw_counts[k])
                                raw_counts[idx_max] += 1
                            pos_c = 0
                            for ch_runs, cnt in zip(chunks, raw_counts):
                                sub_tok = clean_tok[pos_c:pos_c + cnt].strip("·•・")
                                pos_c += cnt
                                if not sub_tok:
                                    continue
                                sx_l = max(0.0, min(r[0] for r in ch_runs))
                                sx_r = min(float(img_w), max(r[2] for r in ch_runs))
                                sy_t = max(0.0, min(r[1] for r in ch_runs))
                                sy_b = min(float(img_h), max(r[3] for r in ch_runs))
                                refined.append((sx_l, sy_t, sx_r, sy_b, sub_tok))
                            v_split_done = True
            if not v_split_done:
                refined.append((rx0, ry0, rx1, ry1, tok))

    # Prevent adjacent refined boxes from overlapping.
    for i in range(len(refined) - 1):
        a, b = refined[i], refined[i + 1]
        if horizontal and a[2] > b[0]:
            mid = 0.5 * (a[2] + b[0])
            refined[i] = (a[0], a[1], max(a[0] + 1.0, mid), a[3], a[4])
            refined[i + 1] = (min(b[2] - 1.0, mid), b[1], b[2], b[3], b[4])
        elif vertical and a[3] > b[1]:
            mid = 0.5 * (a[3] + b[1])
            refined[i] = (a[0], a[1], a[2], max(a[1] + 1.0, mid), a[4])
            refined[i + 1] = (b[0], min(b[3] - 1.0, mid), b[2], b[3], b[4])

    return refined


_REFINE_WORD_BOXES_IMPL = _refine_word_boxes_to_ink


def _cache_key(page: pymupdf.Page, dpi: int) -> tuple | None:
    doc = getattr(page, "parent", None)
    if doc is None or doc.is_dirty:
        return None
    cb = tuple(round(v, 3) for v in page.cropbox)
    env_models = os.environ.get("PDF_PATCH_OCR_MODELS")
    name = getattr(doc, "name", "") or ""
    if name:
        path = os.path.abspath(name)
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (path, st.st_mtime_ns, st.st_size, int(page.number), int(page.rotation), cb, int(dpi), env_models)
    stream = getattr(doc, "stream", None)
    if isinstance(stream, (bytes, bytearray, memoryview)) and 0 < len(stream) <= 16_000_000:
        digest = hashlib.blake2b(stream, digest_size=16).digest()
        return ("stream", digest, len(stream), int(page.number), int(page.rotation), cb, int(dpi), env_models)
    return None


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


def _central_ink_bbox(ink: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return a tight `(x0, y0, x1, y1)` around the ink word cluster nearest the crop center."""
    import cv2

    h, w = ink.shape[:2]
    if h < 3 or w < 3 or not ink.any():
        return None
    n_cc, _, stats, centroids = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return None
    cx_mid, cy_mid = 0.5 * w, 0.5 * h
    comps: list[tuple[int, int, int, int, float, float]] = []
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        cl = int(stats[k, cv2.CC_STAT_LEFT])
        ct = int(stats[k, cv2.CC_STAT_TOP])
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        ch = int(stats[k, cv2.CC_STAT_HEIGHT])
        if area < 4 or max(cw, ch) < 2:
            continue
        # Reject full-crop dark frame borders and boundary-spanning border strips.
        if cw >= int(0.95 * w) and ch >= int(0.95 * h):
            continue
        if (cw >= int(0.90 * w) and (ct <= 1 or ct + ch >= h - 1)) or (
            ch >= int(0.90 * h) and (cl <= 1 or cl + cw >= w - 1)
        ):
            continue
        comps.append((cl, ct, cl + cw, ct + ch, float(centroids[k][0]), float(centroids[k][1])))
    if not comps:
        return None

    def _dist_to_center(c: tuple[int, int, int, int, float, float]) -> float:
        dx = max(c[0] - cx_mid, cx_mid - c[2], 0.0)
        dy = max(c[1] - cy_mid, cy_mid - c[3], 0.0)
        return float(np.hypot(dx, dy))

    seed = min(comps, key=_dist_to_center)
    if _dist_to_center(seed) > max(14.0, 0.32 * max(w, h)):
        return None
    sx0, sy0, sx1, sy1 = seed[0], seed[1], seed[2], seed[3]
    # Expand horizontally along the same text band to include sibling glyphs of the same word.
    changed = True
    while changed:
        changed = False
        sh = max(6, sy1 - sy0)
        max_gap = max(8, int(round(0.65 * sh)))
        for c in comps:
            cx0, cy0, cx1, cy1, _, _ = c
            if sx0 <= cx0 and cy0 >= sy0 and cx1 <= sx1 and cy1 <= sy1:
                continue
            ov_y = min(sy1, cy1) - max(sy0, cy0)
            if ov_y < max(1, int(round(0.25 * min(sh, cy1 - cy0)))):
                continue
            gap_x = max(cx0 - sx1, sx0 - cx1, 0)
            if gap_x <= max_gap:
                nx0, ny0, nx1, ny1 = min(sx0, cx0), min(sy0, cy0), max(sx1, cx1), max(sy1, cy1)
                if (nx1 - nx0) > int(0.92 * w) and (ny1 - ny0) > int(0.85 * h):
                    continue
                sx0, sy0, sx1, sy1 = nx0, ny0, nx1, ny1
                changed = True
    if sx1 - sx0 < 2 or sy1 - sy0 < 3:
        return None
    return max(0, sx0 - 2), max(0, sy0 - 2), min(w, sx1 + 2), min(h, sy1 + 2)


def _strip_white_pad_bounds(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Return interior content bounds `(x0, y0, x1, y1)`, stripping synthetic white padding around toned crops."""
    h, w = gray.shape[:2]
    if h < 20 or w < 20:
        return 0, 0, w, h
    non_pad = gray < 248
    ys = np.flatnonzero(non_pad.any(axis=1))
    xs = np.flatnonzero(non_pad.any(axis=0))
    if not ys.size or not xs.size:
        return 0, 0, w, h
    rx0, ry0, rx1, ry1 = int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1
    padded_sides = int(rx0 >= 4) + int(w - rx1 >= 4) + int(ry0 >= 4) + int(h - ry1 >= 4)
    if padded_sides < 2 or (rx1 - rx0) < 16 or (ry1 - ry0) < 16:
        return 0, 0, w, h
    sub = gray[ry0:ry1, rx0:rx1]
    perim = np.concatenate([sub[0, :], sub[-1, :], sub[:, 0], sub[:, -1]])
    # Only strip when a filled non-white crop border sits inside uniform white padding
    # (never strip ordinary white paper around isolated dark letters).
    if float(np.mean(perim < 245)) < 0.60:
        return 0, 0, w, h
    inset = 2 if min(rx1 - rx0, ry1 - ry0) >= 24 else 0
    return rx0 + inset, ry0 + inset, rx1 - inset, ry1 - inset


def _single_line_fallback(engine: Any, img_bgr: np.ndarray) -> tuple[list[Any], list[str], list[Any]] | None:
    """Recover an isolated word missed by DBNet in a small crop with clear ink-on-paper contrast."""
    import cv2

    if img_bgr is None or not img_bgr.size:
        return None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    ix0, iy0, ix1, iy1 = _strip_white_pad_bounds(gray)
    interior = img_bgr[iy0:iy1, ix0:ix1] if img_bgr.ndim == 3 else gray[iy0:iy1, ix0:ix1]
    ink = _fallback_ink_mask(interior)
    if ink is None:
        return None
    bbox = _central_ink_bbox(ink)
    if bbox is None:
        return None
    bx0, by0, bx1, by1 = bbox
    ih, iw = interior.shape[:2]
    if (bx1 - bx0) >= int(0.85 * iw) and (by1 - by0) >= int(0.85 * ih):
        return None
    x0, y0, x1, y1 = bx0 + ix0, by0 + iy0, bx1 + ix0, by1 + iy0
    sub = img_bgr[y0:y1, x0:x1]
    if sub.shape[0] >= int(1.5 * sub.shape[1]):
        sub_rec = np.ascontiguousarray(np.rot90(sub))
    else:
        sub_rec = np.ascontiguousarray(sub)
    prev_det = getattr(engine, "use_det", None)
    prev_cls = getattr(engine, "use_cls", None)
    prev_rec = getattr(engine, "use_rec", None)
    try:
        rec = engine(sub_rec, use_det=False, use_cls=False, use_rec=True)
    except Exception:  # noqa: BLE001
        return None
    finally:
        # RapidOCR mutates engine.use_det/use_cls/use_rec in place on per-call overrides!
        if prev_det is not None:
            engine.use_det = prev_det
        if prev_cls is not None:
            engine.use_cls = prev_cls
        if prev_rec is not None:
            engine.use_rec = prev_rec
    txts = getattr(rec, "txts", None)
    scores = getattr(rec, "scores", None)
    if not txts or not str(txts[0] or "").strip():
        return None
    if scores and float(scores[0]) < 0.55:
        return None
    quad = [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]
    return [quad], [str(txts[0])], [None]


def _ensure_det_enabled(engine: Any) -> None:
    """Guard against RapidOCR leaving ``use_det=False`` after a recognizer-only call."""
    if hasattr(engine, "use_det"):
        engine.use_det = True
    if hasattr(engine, "use_cls"):
        engine.use_cls = False
    if hasattr(engine, "use_rec"):
        engine.use_rec = True


def _recognize_array(
    img: np.ndarray,
    *,
    allow_single_line: bool = False,
    single_line_only: bool = False,
) -> tuple[Any, list[Any] | None, list[str] | None, list[Any] | None]:
    """Run the cached ONNX engine under `_INFERENCE_LOCK` while keeping sessions warm."""
    with _INFERENCE_LOCK:
        engine = _get_engine()
        if engine is None or not img.size:
            return None, None, None, None
        try:
            if single_line_only:
                fb = _single_line_fallback(engine, img)
                if fb is not None:
                    return None, fb[0], fb[1], fb[2]
                return None, None, None, None
            _ensure_det_enabled(engine)
            res = engine(img)
            txts = getattr(res, "txts", None) if res is not None else None
            boxes = getattr(res, "boxes", None) if res is not None else None
            word_results = getattr(res, "word_results", None) or ()
            if (not txts or boxes is None or len(boxes) == 0) and allow_single_line:
                fb = _single_line_fallback(engine, img)
                if fb is not None:
                    return res, fb[0], fb[1], fb[2]
            return res, boxes, txts, word_results
        finally:
            _schedule_idle_release()


def _recognize_page(page: pymupdf.Page, scale: float) -> tuple[Any, int, int]:
    # Kept for internal/test callers; keeps ONNX sessions cached between calls.
    with _INFERENCE_LOCK:
        engine = _get_engine()
        if engine is None:
            return None, 0, 0
        try:
            _ensure_det_enabled(engine)
            img, left, top = _page_image(page, scale)
            return (engine(img) if img.size else None), left, top
        finally:
            _schedule_idle_release()


def _extract_words_from_detections(
    page: pymupdf.Page,
    img_bgr: np.ndarray,
    boxes: Any,
    txts: Any,
    word_results: Any,
    *,
    scale: float,
    offset_x_px: float,
    offset_y_px: float,
    clip_disp: pymupdf.Rect | None = None,
) -> list[tuple]:
    if not txts or boxes is None or len(boxes) == 0:
        return []
    lines = []
    for idx, (quad, txt) in enumerate(zip(boxes, txts)):
        if not txt or not str(txt).strip():
            continue
        char_items = word_results[idx] if idx < len(word_results) else None
        lx0, ly0, lx1, ly1 = _quad_bbox(quad)
        cy = (ly0 + ly1) / 2.0 + offset_y_px
        lines.append((cy, lx0, quad, str(txt), char_items))

    # Deterministic displayed reading order (top-to-bottom rows, left-to-right).
    lines.sort(key=lambda item: (round(item[0] / max(6.0, 0.08 * scale * 72)), item[1]))

    disp_box = clip_disp if clip_disp is not None else pymupdf.Rect(0, 0, page.rect.width, page.rect.height)
    pbox = page_box(page)
    words: list[tuple] = []
    for line_no, (_, _, quad, txt, char_items) in enumerate(lines):
        split = _split_line_words(quad, txt, char_items, img_bgr=img_bgr)
        if _refine_word_boxes_to_ink is _REFINE_WORD_BOXES_IMPL:
            split = _refine_word_boxes_to_ink(img_bgr, quad, split, char_items=char_items)
        else:
            split = _refine_word_boxes_to_ink(img_bgr, quad, split)
        word_no = 0
        for px0, py0, px1, py1, tok in split:
            disp = pymupdf.Rect(
                (px0 + offset_x_px) / scale,
                (py0 + offset_y_px) / scale,
                (px1 + offset_x_px) / scale,
                (py1 + offset_y_px) / scale,
            ) & disp_box
            if disp.is_empty:
                continue
            unrot = rect_from_displayed(page, disp) & pbox
            if unrot.is_empty:
                continue
            words.append((float(unrot.x0), float(unrot.y0), float(unrot.x1), float(unrot.y1), tok, line_no, 0, word_no))
            word_no += 1
    return words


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

    max_dim_pt = max(page.rect.width, page.rect.height, 1.0)
    is_small_crop = page.rect.width <= 460.0 and page.rect.height <= 220.0
    max_side = REGION_MAX_SIDE_PX if is_small_crop else _MAX_RENDER_SIDE
    scale = min(float(dpi) / 72.0, max_side / max_dim_pt)
    img, left, top = _page_image(page, scale)
    _, boxes, txts, word_results = _recognize_array(img, allow_single_line=False)
    if boxes is None or txts is None:
        words: list[tuple] = []
    else:
        words = _extract_words_from_detections(
            page, img, boxes, txts, word_results,
            scale=scale, offset_x_px=float(left), offset_y_px=float(top),
        )

    # Large handwritten covers and spaced vertical CJK columns can miss DBNet at high crop
    # zoom (3x) yet detect cleanly at lower scale (~1.6x). Try the fast lower-scale DBNet pass
    # BEFORE falling back to single-line recognition (matching web/ocr_bridge.py).
    if is_small_crop and max_dim_pt >= 60.0 and img.size:
        import cv2

        cx_pt, cy_pt = 0.5 * page.rect.width, 0.5 * page.rect.height
        has_center = any(
            (dl.x0 - 2.0 <= cx_pt <= dl.x1 + 2.0 and dl.y0 - 2.0 <= cy_pt <= dl.y1 + 2.0)
            for dl in (rect_to_displayed(page, pymupdf.Rect(w[:4])) for w in words)
        )
        if not has_center:
            gray_chk = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            ix0, iy0, ix1, iy1 = _strip_white_pad_bounds(gray_chk)
            interior_chk = img[iy0:iy1, ix0:ix1] if img.ndim == 3 else gray_chk[iy0:iy1, ix0:ix1]
            if _fallback_ink_mask(interior_chk) is not None:
                low_scale = min(scale * 0.60, 370.0 / max_dim_pt)
                if low_scale < scale - 0.15 and low_scale >= 1.0:
                    img_lo, left_lo, top_lo = _page_image(page, low_scale)
                    _, boxes_lo, txts_lo, wr_lo = _recognize_array(img_lo, allow_single_line=False)
                    if boxes_lo is not None and txts_lo is not None:
                        words_lo = _extract_words_from_detections(
                            page, img_lo, boxes_lo, txts_lo, wr_lo,
                            scale=low_scale, offset_x_px=float(left_lo), offset_y_px=float(top_lo),
                        )
                        existing = [pymupdf.Rect(w[:4]) for w in words]
                        next_line = max((w[5] for w in words), default=-1) + 1
                        for wl in words_lo:
                            rl = pymupdf.Rect(wl[:4])
                            if any(abs(rl & er) > 0.35 * max(abs(rl), 1e-6) for er in existing):
                                continue
                            words.append((*wl[:5], next_line, 0, 0))
                            existing.append(rl)
                            next_line += 1

    if is_small_crop and not words and img.size:
        _, fb_boxes, fb_txts, fb_wr = _recognize_array(img, single_line_only=True)
        if fb_boxes is not None and fb_txts is not None:
            words = _extract_words_from_detections(
                page, img, fb_boxes, fb_txts, fb_wr,
                scale=scale, offset_x_px=float(left), offset_y_px=float(top),
            )

    # Sparse cover pages (e.g. a single giant >36 pt title at 200 dpi) can miss medium
    # 12-34 pt body/cover numbers in DBNet at 200 dpi yet detect them cleanly at 144 dpi.
    # Merging a fast lower-scale pass keeps desktop and web worker (dpi=200) aligned.
    if not is_small_crop and dpi >= 180 and 0 < len(words) <= 2 and img.size:
        has_body = any(
            4.0 <= (dl.height) <= 36.0 and dl.width >= 0.25 * dl.height
            for dl in (rect_to_displayed(page, pymupdf.Rect(w[:4])) for w in words)
        )
        low_scale = min(scale * 0.72, 144.0 / 72.0)
        if not has_body and low_scale < scale - 0.15 and low_scale >= 1.0:
            img_lo, left_lo, top_lo = _page_image(page, low_scale)
            _, boxes_lo, txts_lo, wr_lo = _recognize_array(img_lo, allow_single_line=False)
            if boxes_lo is not None and txts_lo is not None:
                words_lo = _extract_words_from_detections(
                    page, img_lo, boxes_lo, txts_lo, wr_lo,
                    scale=low_scale, offset_x_px=float(left_lo), offset_y_px=float(top_lo),
                )
                existing = [pymupdf.Rect(w[:4]) for w in words]
                next_line = max((w[5] for w in words), default=-1) + 1
                for wl in words_lo:
                    rl = pymupdf.Rect(wl[:4])
                    if any(abs(rl & er) > 0.35 * max(abs(rl), 1e-6) for er in existing):
                        continue
                    words.append((*wl[:5], next_line, 0, 0))
                    existing.append(rl)
                    next_line += 1

    if key is not None:
        with _LOCK:
            _CACHE[key] = list(words)
            _CACHE.move_to_end(key)
            while len(_CACHE) > CACHE_MAX_ENTRIES:
                _CACHE.popitem(last=False)

    return words


def region_words(
    page: pymupdf.Page,
    rect: Any,
    *,
    dpi: int = 200,
    displayed: bool = False,
    max_px: int = REGION_MAX_SIDE_PX,
) -> list[tuple]:
    """Run local offline OCR on only the requested region at a capped pixel size.

    Accepts ``rect`` in UNROTATED page space (or displayed space when ``displayed=True``)
    and returns words in PyMuPDF ``get_text("words")`` format in UNROTATED page space.
    """
    import cv2

    r = pymupdf.Rect(rect)
    disp = (r if displayed else rect_to_displayed(page, r)) & page.rect
    if disp.is_empty:
        return []

    # Cap pixel dimensions so warm regional prefill stays fast even on large selections.
    scale = min(float(dpi) / 72.0, float(max_px) / max(disp.width, disp.height, 1.0))
    scale = max(scale, 1.0)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=disp, colorspace=pymupdf.csRGB, alpha=False)
    if pix.width <= 0 or pix.height <= 0:
        return []
    rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Pad with the local background tone (median, polarity-agnostic) so DBNet sees clean margins.
    border_samples = np.concatenate([bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]], axis=0)
    bg = tuple(int(v) for v in np.median(border_samples, axis=0))
    pad = max(16, int(round(12.0 * scale)))
    padded = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg)

    _, boxes, txts, word_results = _recognize_array(padded, allow_single_line=True)
    if boxes is None or txts is None:
        return []
    return _extract_words_from_detections(
        page, padded, boxes, txts, word_results,
        scale=scale,
        offset_x_px=float(pix.x) - pad,
        offset_y_px=float(pix.y) - pad,
        clip_disp=disp,
    )
