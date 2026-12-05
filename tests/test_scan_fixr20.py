"""Synthetic regression and fidelity-oracle tests for FIXR20:

1. Web-only blank typing on dark-panel OCR scans (`web/editor.py`, `web/worker.js`, `web/app.mjs`):
   clicking an empty dark panel area before `/api/words` caches the page (or after a prior edit
   changes `self.preview`), typing "Test 42", and posting `/api/blank` must succeed with HTTP 200,
   matching desktop fidelity, instead of failing with `edit_selection` from `observed_pages(None, {})`.
2. Mid-line push separate-element boundary guard (`src/pdf_patch/clone_edit.py`):
   pushing a line right on a scan must only use free background up to a safe gap (>= 0.6 em)
   before the next ink element that is not part of the same run (different size, different colour,
   large gap, or margin-straddling element), then cascade condense (>= 70 %) -> shrink (>= 85 %)
   with zero modified pixels on the separate element.

All fixtures are generated synthetically in `tmp_path` (never reading `corpus/` or `out/`).
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from test_scan_fixr19 import _compare_retained_fixture, _fixture_ink, _include_verified_ink
from acceptance.fidelity import compare_fidelity
from pdf_patch import clone_edit, fonts, overlay, reflow, ui


ROOT = Path(__file__).resolve().parents[1]


def _pil_font(size_px: int, font_class: str = "sans") -> ImageFont.FreeTypeFont:
    chain = fonts.resolve("", font_class)
    return ImageFont.truetype(fonts._source(chain.primary), max(10, size_px))


def _make_footer_slide(
    path: Path,
    *,
    bg_kind: str = "dark_flat",
    small_rgb: tuple[int, int, int] = (145, 148, 154),
    big_rgb: tuple[int, int, int] = (255, 255, 255),
    small_stroke_pt: float = 0.0,
    big_pt: float = 28.0,
    big_text: str = "02",
    gap_pt: float = 25.0,
    x02_pt: float = 905.0,
    y_base_pt: float = 512.0,
    left_aligned: bool = False,
    center_big: bool = False,
    with_ocr: bool = True,
    drift_pt: tuple[float, float] = (0.0, 0.0),
    scale: float = 4.0,
    page_w: float = 960.0,
    page_h: float = 540.0,
) -> dict:
    """Synthesize a slide image PDF with a 12 pt footer run and a separate element on the right."""
    im_w, im_h = int(round(page_w * scale)), int(round(page_h * scale))
    yy, xx = np.mgrid[0:im_h, 0:im_w].astype(np.float32)
    if bg_kind == "dark_flat":
        bg = np.full((im_h, im_w, 3), (12, 13, 16), dtype=np.uint8)
    elif bg_kind == "light_flat":
        bg = np.full((im_h, im_w, 3), (248, 248, 248), dtype=np.uint8)
    elif bg_kind == "dark_diag":
        phase = ((xx + yy) % 28.0) < 12.0
        bg = np.stack(
            [np.where(phase, 34, 14), np.where(phase, 40, 18), np.where(phase, 52, 24)],
            axis=-1,
        ).astype(np.uint8)
    elif bg_kind == "dark_hgrad":
        t = xx / max(1.0, float(im_w - 1))
        bg = np.stack([10.0 + 18.0 * t, 14.0 + 22.0 * t, 24.0 + 26.0 * t], axis=-1).astype(np.uint8)
    else:
        raise ValueError(f"unknown bg_kind: {bg_kind}")

    img = Image.fromarray(bg.copy(), mode="RGB")
    draw = ImageDraw.Draw(img)
    f_small = _pil_font(int(round(12.0 * scale)), "sans")
    small_style = {"font": f_small, "anchor": "ls", "stroke_width": round(small_stroke_pt * scale)}
    f_big = _pil_font(int(round(big_pt * scale)), "sans")
    y_base = int(round(y_base_pt * scale))
    y_big = y_base + int(round(0.32 * max(0.0, big_pt - 12.0) * scale)) if center_big else y_base
    sw_big = max(1, int(round(0.75 * scale))) if big_pt >= 18.0 else 0

    footer_words = ["CPO포럼", "146", "·", "2026.", "11.", "26."]
    sp_px = int(round(12.0 * scale * 0.40))
    word_widths: list[tuple[int, int]] = []
    for word in footer_words:
        mm = Image.new("L", (800, 200), 0)
        ImageDraw.Draw(mm).text((50, 150), word, fill=255, **small_style)
        _, xs = np.where(np.asarray(mm) > 16)
        word_widths.append((int(xs.min()) - 50, int(xs.max()) - int(xs.min()) + 1))
    tot_w = sum(ww for _, ww in word_widths) + sp_px * (len(footer_words) - 1)

    if left_aligned:
        start_x = int(round(48.0 * scale))
        big_draw_x = start_x + tot_w + int(round(gap_pt * scale))
    else:
        big_draw_x = int(round(x02_pt * scale))
        start_x = big_draw_x - int(round(gap_pt * scale)) - tot_w

    m_big = Image.new("L", (im_w, im_h), 0)
    kw_big: dict = {"anchor": "ls", "font": f_big, "fill": 255}
    if sw_big > 0:
        kw_big["stroke_width"] = sw_big
        kw_big["stroke_fill"] = 255
    ImageDraw.Draw(m_big).text((big_draw_x, y_big), big_text, **kw_big)
    ys_b, xs_b = np.where(np.asarray(m_big) > 16)
    assert ys_b.size > 0 and xs_b.size > 0
    kw_big_rgb = dict(kw_big, fill=big_rgb)
    if sw_big > 0:
        kw_big_rgb["stroke_fill"] = big_rgb
    draw.text((big_draw_x, y_big), big_text, **kw_big_rgb)
    big_px_box = (int(xs_b.min()), int(ys_b.min()), int(xs_b.max()) + 1, int(ys_b.max()) + 1)
    big_rect = pymupdf.Rect(
        big_px_box[0] / scale,
        big_px_box[1] / scale,
        big_px_box[2] / scale,
        big_px_box[3] / scale,
    )

    if not left_aligned:
        start_x = big_px_box[0] - int(round(gap_pt * scale)) - tot_w
    cur_x = start_x
    word_rects: list[tuple[pymupdf.Rect, str]] = []
    first_ink = None
    for word, (l_off, _ww) in zip(footer_words, word_widths):
        mm = Image.new("L", (im_w, im_h), 0)
        ImageDraw.Draw(mm).text((cur_x - l_off, y_base), word, fill=255, **small_style)
        ys, xs = np.where(np.asarray(mm) > 16)
        draw.text((cur_x - l_off, y_base), word, fill=small_rgb, **small_style)
        r = pymupdf.Rect(
            (float(xs.min()) - 1.5) / scale,
            (float(ys.min()) - 1.5) / scale,
            (float(xs.max()) + 2.5) / scale,
            (float(ys.max()) + 2.5) / scale,
        )
        if not word_rects:
            first_ink = _fixture_ink(bg, (cur_x-l_off, y_base), word, dict(small_style, fill=small_rgb))
        word_rects.append((r, word))
        cur_x = int(xs.max()) + 1 + sp_px

    doc = pymupdf.open()
    pg = doc.new_page(width=page_w, height=page_h)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    pg.insert_image(pymupdf.Rect(0, 0, page_w, page_h), stream=buf.getvalue())
    if with_ocr:
        dx, dy = drift_pt
        for r, tok in word_rects + [(big_rect, big_text)]:
            hr = pymupdf.Rect(r.x0 + dx, r.y0 + dy, r.x1 + dx, r.y1 + dy)
            f = pymupdf.Font("helv") if tok.isascii() else fonts.subset_font("korea", tok + " ")
            tok_len = f.text_length(tok)
            if tok_len > 0:
                sp = hr.width * f.text_length(" ") / tok_len
                overlay.insert_hidden_text(pg, hr + (-sp, 0, sp, 0), " " + tok + " ", font=f)
            else:
                overlay.insert_hidden_text(pg, hr, tok)
    doc.save(str(path), deflate=True)
    doc.close()
    return {
        "path": path,
        "scale": scale,
        "im_w": im_w,
        "im_h": im_h,
        "word_rects": word_rects,
        "first_ink": first_ink,
        "big_rect": big_rect,
        "big_px_box": big_px_box,
        "big_text": big_text,
        "drift_pt": drift_pt,
    }


def _make_dark_ocr_slide_for_web_blank(path: Path, *, drift_pt: tuple[float, float] = (0.0, 0.0)) -> dict:
    """Synthesize a dark slide image PDF with a coarse hidden OCR text layer & blank dark panel."""
    scale = 3.0
    page_w, page_h = 960.0, 540.0
    im_w, im_h = int(page_w * scale), int(page_h * scale)
    bg = np.full((im_h, im_w, 3), (10, 11, 14), dtype=np.uint8)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    f_disp = _pil_font(int(round(96 * scale)), "sans")
    f_head = _pil_font(int(round(26 * scale)), "sans")
    f_body = _pil_font(int(round(15 * scale)), "sans")

    # Giant display title + headline + joined-separator body line (triggers coarse=True in _word_targets).
    entries: list[tuple[pymupdf.Rect, str]] = []
    specs = [
        (54, 130, ["BREACH"], f_disp, (255, 255, 255), 4),
        (54, 260, ["개인정보", "유출", "대응체계", "전환"], f_head, (255, 255, 255), 2),
        (54, 370, ["홍길동", "·", "정책연구소", "선임연구위원"], f_body, (238, 238, 240), 0),
    ]
    for x_pt, y_pt, toks, fnt, rgb, sw in specs:
        cur_x = int(round(x_pt * scale))
        y_px = int(round(y_pt * scale))
        sp = int(round(fnt.size * 0.35))
        for tok in toks:
            mm = Image.new("L", (im_w, im_h), 0)
            kw: dict = {"anchor": "ls", "font": fnt, "fill": 255}
            if sw > 0:
                kw["stroke_width"] = sw
                kw["stroke_fill"] = 255
            ImageDraw.Draw(mm).text((cur_x, y_px), tok, **kw)
            ys, xs = np.where(np.asarray(mm) > 16)
            kw_rgb = dict(kw, fill=rgb)
            if sw > 0:
                kw_rgb["stroke_fill"] = rgb
            draw.text((cur_x, y_px), tok, **kw_rgb)
            r = pymupdf.Rect(
                (float(xs.min()) - 1.5) / scale,
                (float(ys.min()) - 1.5) / scale,
                (float(xs.max()) + 2.5) / scale,
                (float(ys.max()) + 2.5) / scale,
            )
            entries.append((r, tok))
            cur_x = int(xs.max()) + 1 + sp

    doc = pymupdf.open()
    pg = doc.new_page(width=page_w, height=page_h)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    pg.insert_image(pg.rect, stream=buf.getvalue())
    dx, dy = drift_pt
    for r, tok in entries:
        hr = pymupdf.Rect(r.x0 + dx, r.y0 + dy, r.x1 + dx, r.y1 + dy)
        f = pymupdf.Font("helv") if tok.isascii() else fonts.subset_font("korea", tok + " ")
        overlay.insert_hidden_text(pg, hr, tok, font=f)
    # Include one long unspaced hidden run (len >= 8) so `_word_targets` reliably sets `coarse = True`.
    doc.save(str(path), deflate=True)
    doc.close()
    return {
        "path": path,
        "entries": entries,
        "blank_pt": (460.0, 365.0),
        "blank_pt_2": (460.0, 440.0),
    }


def _raster_rgb(pdf_path: Path, scale: float) -> np.ndarray:
    with pymupdf.open(str(pdf_path)) as doc:
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def _direct_clone_stencil(src_path: Path, page_num: int, rect: pymupdf.Rect, value: str, *, reflow_flag: bool = True, align: str = "auto"):
    """Capture source-only replacement glyph coverage for `acceptance.fidelity.compare_fidelity`."""
    with tempfile.TemporaryDirectory() as td:
        def trial(level: int):
            painted = False
            orig_enc = overlay.reencode_in_place

            def paint(canvas, glyph, x, y, *args, bilevel, **kwargs):
                nonlocal painted
                alpha = getattr(glyph, "alpha", glyph)
                if alpha is None:
                    return
                gh, gw = alpha.shape
                ch, cw = canvas.shape[:2]
                l, t, r, b = max(0, x), max(0, y), min(cw, x + gw), min(ch, y + gh)
                if l < r and t < b:
                    a = alpha[t - y : b - y, l - x : r - x, None]
                    if bilevel:
                        a = a >= 0.5
                    canvas[t:b, l:r] += a * (level - canvas[t:b, l:r])
                    painted = True

            captured = []

            def cap(doc, xref, pixels, **kwargs):
                if painted:
                    pg = doc[page_num - 1]
                    pl = reflow._resolve_scan_target(doc, pg, rect)[1]
                    if xref == pl.xref:
                        captured.append(
                            (
                                pixels.copy(),
                                pl,
                                doc.xref_get_key(xref, "Filter")[1],
                                doc.xref_get_key(xref, "Interpolate")[1] == "true",
                            )
                        )
                return orig_enc(doc, xref, pixels, **kwargs)

            dst = Path(td) / f"trial_{level}.pdf"
            with patch.object(clone_edit, "_composite_glyph", paint), patch.object(
                overlay, "reencode_in_place", cap
            ):
                clone_edit.edit_printed(
                    str(src_path), str(dst), page_num, rect, value, ocr=False, reflow=reflow_flag, align=align
                )
            assert captured
            return captured[0]

        low, pl, _, interp = trial(0)
        high, pl2, _, _ = trial(255)
        assert pl.matrix == pl2.matrix and low.shape == high.shape
        cov = (
            np.any(low != high, axis=-1).astype(np.uint8)
            if low.ndim == 3
            else (low != high).astype(np.uint8)
        )
        assert cov.any()
        return (cov, pl, None, interp)


@pytest.fixture
def web_editor(monkeypatch):
    """Instantiate the real `web/editor.py` module with stubbed Pyodide JS bridge."""
    web_dir = ROOT / "web"
    monkeypatch.syspath_prepend(str(web_dir))
    monkeypatch.setitem(sys.modules, "js", types.SimpleNamespace(Object=types.SimpleNamespace(fromEntries=dict)))
    monkeypatch.setitem(sys.modules, "pyodide.ffi", types.SimpleNamespace(to_js=lambda v, **kw: v))
    monkeypatch.setitem(sys.modules, "ocr_bridge", types.SimpleNamespace(recognize=None))
    spec = importlib.util.spec_from_file_location("fixr20_web_editor", web_dir / "editor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def call(route: str, body=None, lang: str = "ko"):
        binary = isinstance(body, bytes)
        data = body if binary else json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/pdf" if binary else "application/json",
            "Accept-Language": lang,
        }
        res = asyncio.run(
            module.request(
                "GET" if body is None else "POST",
                "/api/" + route,
                json.dumps(headers),
                types.SimpleNamespace(to_py=lambda: data),
            )
        )
        val = res["body"]
        return res["status"], (
            json.loads(val) if res["headers"]["Content-Type"].startswith("application/json") else val
        )

    yield module, call
    module.session.close()


# ---------------------------------------------------------------------------
# 1. Web-only blank typing on dark-panel OCR scans
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("drift_pt", [(0.0, 0.0), (-4.5, -2.0)])
def test_web_blank_typing_on_dark_ocr_panel_succeeds_without_prior_words(
    tmp_path: Path, web_editor, monkeypatch, drift_pt: tuple[float, float]
):
    """Cold Apply uses the registered hidden layer and never starts a full-page OCR pass."""
    _, call = web_editor
    info_fx = _make_dark_ocr_slide_for_web_blank(tmp_path / "dark_ocr.pdf", drift_pt=drift_pt)
    raw = info_fx["path"].read_bytes()

    ocr_calls: list[int] = []

    async def fake_recognize(page, dpi=200, *, confidence=False, region=False):
        ocr_calls.append(page.number)
        # Return true optical word boxes (undrifted) just as ORT Web does.
        return [(*r, tok, i, 0, 0) for i, (r, tok) in enumerate(info_fx["entries"])]

    monkeypatch.setattr(sys.modules["ocr_bridge"], "recognize", fake_recognize)

    st, doc_info = call("upload", raw)
    assert st == 200 and doc_info["loaded"]

    # 1) Cold blank click BEFORE any `/api/words` call (matches browser `paperAt` fast-path).
    bx, by = info_fx["blank_pt"]
    blank_rect = [bx, by - 9.0, bx + 220.0, by + 9.0]
    st, res = call(
        "blank",
        {
            "page": 1,
            "x": bx,
            "y": by,
            "rect": blank_rect,
            "value": "Test 42",
            "doc_id": doc_info["doc_id"],
            "version": doc_info["version"],
        },
        lang="ko",
    )
    assert st == 200, f"Web blank typing failed on dark panel: status={st} body={res}"
    assert not ocr_calls

    st_dl, pdf_bytes = call("download")
    assert st_dl == 200 and pdf_bytes.startswith(raw)

    # Confirm desktop parity on the exact same click and optical boxes.
    desk = ui.Session()
    try:
        desk.load_upload(raw)
        with patch.object(ui.local_ocr, "available", return_value=True), patch.object(
            ui.local_ocr,
            "page_words",
            return_value=[(*r, tok, i, 0, 0) for i, (r, tok) in enumerate(info_fx["entries"])],
        ):
            desk.type_blank({"page": 1, "x": bx, "y": by, "rect": blank_rect, "value": "Test 42"})
        desk_bytes = Path(desk.preview).read_bytes()
    finally:
        desk.close()

    with pymupdf.open(stream=raw) as d_before, pymupdf.open(stream=pdf_bytes) as d_after, pymupdf.open(
        stream=desk_bytes
    ) as d_desk:
        assert d_after[0].get_pixmap().samples == d_desk[0].get_pixmap().samples
        saved_words = [w for w in d_after[0].get_text("words") if pymupdf.Rect(w[:4]).intersects(pymupdf.Rect(blank_rect))]
        assert [w[4] for w in saved_words] == ["Test", "42"]
        optical = [(*r, tok) for r, tok in info_fx["entries"]]
        pt = pymupdf.Point(bx, by)
        closest = min(optical, key=lambda w: 4 * (pt.y - (w[1] + w[3]) / 2) ** 2 + max(0, w[0] - pt.x, pt.x - w[2]) ** 2)
        stats, errs = compare_fidelity(
            d_before[0],
            d_after[0],
            pymupdf.Rect(closest[:4]),
            saved_words,
            scan=True,
            original_text=closest[4],
            blank_at=[bx, by],
            reference_words=optical,
        )
        assert errs == [], f"Web blank typing fidelity errors: {errs} stats={stats}"

    # 2) Second blank click after `self.preview` changed -> still succeeds cleanly.
    bx2, by2 = info_fx["blank_pt_2"]
    blank_rect_2 = [bx2, by2 - 9.0, bx2 + 220.0, by2 + 9.0]
    st2, res2 = call(
        "blank",
        {
            "page": 1,
            "x": bx2,
            "y": by2,
            "rect": blank_rect_2,
            "value": "Test 42",
            "doc_id": res["doc_id"],
            "version": res["version"],
        },
        lang="ko",
    )
    assert st2 == 200, f"Second web blank typing failed: status={st2} body={res2}"

    # 3) Graceful fallback when browser OCR fails: still succeeds instead of raising `edit_selection`.
    async def fail_recognize(*args, **kwargs):
        raise RuntimeError("simulated ORT failure")

    monkeypatch.setattr(sys.modules["ocr_bridge"], "recognize", fail_recognize)
    st3, res3 = call(
        "blank",
        {
            "page": 1,
            "x": 620.0,
            "y": 440.0,
            "rect": [620.0, 432.3, 839.25, 447.7],
            "value": "Test 42",
            "doc_id": res2["doc_id"],
            "version": res2["version"],
        },
        lang="ko",
    )
    assert st3 == 200, f"Fallback blank typing failed when OCR unavailable: {st3} {res3}"


def test_web_blank_typing_reuses_word_cache_and_skips_ocr_on_light_paper(
    tmp_path: Path, web_editor, monkeypatch
):
    """Warm `/api/words` cache avoids duplicate OCR on `/api/blank`, and light scans skip OCR."""
    _, call = web_editor
    info_fx = _make_dark_ocr_slide_for_web_blank(tmp_path / "dark_warm.pdf")
    raw = info_fx["path"].read_bytes()
    ocr_calls = 0

    async def fake_recognize(page, dpi=200, *, confidence=False, region=False):
        nonlocal ocr_calls
        ocr_calls += 1
        return [(*r, tok, i, 0, 0) for i, (r, tok) in enumerate(info_fx["entries"])]

    monkeypatch.setattr(sys.modules["ocr_bridge"], "recognize", fake_recognize)
    st, doc_info = call("upload", raw)
    assert st == 200
    assert call("words", {"page": 1, "doc_id": doc_info["doc_id"], "version": doc_info["version"]})[0] == 200
    assert ocr_calls == 1
    bx, by = info_fx["blank_pt"]
    st, res = call(
        "blank",
        {
            "page": 1,
            "x": bx,
            "y": by,
            "rect": [bx, by - 7.7, bx + 219.25, by + 7.7],
            "value": "Test 42",
            "doc_id": doc_info["doc_id"],
            "version": doc_info["version"],
        },
    )
    assert st == 200 and ocr_calls == 1

    # Light white scan with text layer: `type_blank` never calls `word_targets` -> 0 OCR calls.
    light_pdf = tmp_path / "light.pdf"
    _make_footer_slide(light_pdf, bg_kind="light_flat", small_rgb=(20, 22, 26), big_rgb=(20, 22, 26))
    ocr_calls = 0
    st_l, l_info = call("upload", light_pdf.read_bytes())
    assert st_l == 200
    st_b, _ = call(
        "blank",
        {
            "page": 1,
            "x": 100.0,
            "y": 150.0,
            "rect": [100.0, 142.0, 320.0, 158.0],
            "value": "Test 42",
            "doc_id": l_info["doc_id"],
            "version": l_info["version"],
        },
    )
    assert st_b == 200 and ocr_calls == 0


# ---------------------------------------------------------------------------
# 2. Mid-line push separate-element boundary & safe-gap cascade
# ---------------------------------------------------------------------------

def _assert_zero_element_diff_and_safe_gap(
    src_path: Path,
    dst_path: Path,
    fx: dict,
    *,
    em_pt: float = 12.0,
    min_gap_em: float = 0.60,
) -> float:
    scale = fx["scale"]
    before = _raster_rgb(src_path, scale)
    after = _raster_rgb(dst_path, scale)
    x0, y0, x1, y1 = fx["big_px_box"]
    pad = 2
    sub_b = before[max(0, y0 - pad) : min(fx["im_h"], y1 + pad), max(0, x0 - pad) : min(fx["im_w"], x1 + pad)]
    sub_a = after[max(0, y0 - pad) : min(fx["im_h"], y1 + pad), max(0, x0 - pad) : min(fx["im_w"], x1 + pad)]
    diff_px = int(np.any(sub_b != sub_a, axis=2).sum())
    assert diff_px == 0, f"Separate element {fx['big_text']!r} was modified ({diff_px} changed px)!"

    all_diff = np.any(before != after, axis=2)
    xs_chg = np.where(all_diff)[1]
    assert xs_chg.size > 0, "Edit produced no visible pixel changes"
    rightmost_chg_pt = (int(xs_chg.max()) + 1) / scale
    rem_gap_pt = fx["big_rect"].x0 - rightmost_chg_pt
    assert rem_gap_pt >= min_gap_em * em_pt - 0.1, (
        f"Remaining gap {rem_gap_pt:.2f} pt < {min_gap_em:.2f} em ({min_gap_em * em_pt:.2f} pt)"
    )
    return rem_gap_pt


@pytest.mark.parametrize(
    "case_id,kw,new_text,expect_push,expect_full_size",
    [
        # Owner's page 2 footer: right-aligned grey 12 pt "CPO포럼 146 · 2026. 11. 26." + 25 pt gap + big white bold "02"
        ("owner_footer_fit", dict(x02_pt=905.0, big_pt=28.0, gap_pt=25.0), "CPO포럼회", True, True),
        ("owner_footer_long_condense", dict(x02_pt=905.0, big_pt=28.0, gap_pt=25.0), "CPO포럼 특별세션", True, False),
        ("owner_footer_edge_margin", dict(x02_pt=918.0, big_pt=28.0, gap_pt=25.0), "CPO포럼 특별세션", True, False),
        ("owner_footer_22pt_inner", dict(x02_pt=860.0, big_pt=22.0, gap_pt=25.0), "CPO포럼 특별세션", True, False),
        ("owner_footer_centered_02", dict(x02_pt=905.0, big_pt=28.0, gap_pt=25.0, center_big=True), "CPO포럼 특별세션", True, False),
        ("owner_footer_near_bottom", dict(x02_pt=905.0, big_pt=28.0, gap_pt=25.0, y_base_pt=532.0), "CPO포럼 특별세션", True, False),
        ("owner_footer_overhang_72", dict(x02_pt=905.0, big_pt=28.0, big_text="72", gap_pt=25.0), "CPO포럼 특별세션", True, False),
        ("owner_footer_diag_stripes", dict(bg_kind="dark_diag", x02_pt=905.0, big_pt=28.0, gap_pt=25.0), "CPO포럼 특별세션", True, False),
        ("owner_footer_horiz_grad", dict(bg_kind="dark_hgrad", x02_pt=905.0, big_pt=28.0, gap_pt=25.0), "CPO포럼 특별세션", True, False),
        ("owner_footer_drifted_ocr", dict(x02_pt=905.0, big_pt=28.0, gap_pt=25.0, drift_pt=(-4.0, -2.0)), "CPO포럼 특별세션", True, False),
        ("owner_footer_image_only", dict(x02_pt=905.0, big_pt=28.0, gap_pt=25.0, with_ocr=False), "CPO포럼 특별세션", True, False),
        # Mirror layout: left-aligned text with separate element on the right (dark & light)
        ("mirror_left_dark_fit", dict(left_aligned=True, big_pt=28.0, gap_pt=25.0), "CPO포럼회", True, True),
        ("mirror_left_dark_long", dict(left_aligned=True, big_pt=28.0, gap_pt=25.0), "CPO포럼 특별세션", True, False),
        ("mirror_left_light_long", dict(bg_kind="light_flat", small_rgb=(120, 122, 128), big_rgb=(18, 20, 24), left_aligned=True, big_pt=28.0, gap_pt=25.0), "CPO포럼 특별세션", True, False),
    ],
)
def test_mid_line_push_respects_separate_element_and_safe_gap(
    tmp_path: Path,
    case_id: str,
    kw: dict,
    new_text: str,
    expect_push: bool,
    expect_full_size: bool,
):
    """Mid-line push uses only free background up to >= 0.6 em before a separate element,
    condenses (>= 70%) then shrinks (>= 85%), and never alters a single pixel of '02'."""
    fx = _make_footer_slide(tmp_path / f"{case_id}.pdf", **kw)
    src = fx["path"]
    dst = tmp_path / f"{case_id}_out.pdf"
    dx, dy = fx["drift_pt"]
    orig_r = fx["word_rects"][0][0]
    sel_r = pymupdf.Rect(orig_r.x0 + dx, orig_r.y0 + dy, orig_r.x1 + dx, orig_r.y1 + dy)

    rep = clone_edit.edit_printed(str(src), str(dst), 1, sel_r, new_text, ocr=False, reflow=True, align="left")
    assert rep.get("status") != "no_room", f"{case_id}: unexpected refusal {rep}"
    assert dst.read_bytes().startswith(src.read_bytes()), "incremental save byte prefix broken"
    if expect_push:
        assert rep.get("clusters_shifted", 0) >= 5, f"{case_id}: expected footer words shifted, got {rep}"
        assert rep.get("shift_pt", 0.0) > 5.0
    if expect_full_size:
        assert rep["scale_x"] == 1.0 and rep["size_scale"] == 1.0
    else:
        assert rep["scale_x"] >= clone_edit.MIN_CONDENSE_X
        assert rep["size_scale"] >= clone_edit.MIN_SIZE_SCALE

    _assert_zero_element_diff_and_safe_gap(src, dst, fx, em_pt=12.0, min_gap_em=0.60)

    with pymupdf.open(str(src)) as da, pymupdf.open(str(dst)) as db:
        words_after = [w[4] for w in db[0].get_text("words")]
        if kw.get("with_ocr", True):
            assert words_after[-1] == fx["big_text"], f"{case_id}: separate element text altered: {words_after}"
            assert new_text.split()[0] in words_after
            # Separate element hidden box must remain completely unchanged.
            old_big_w = [w for w in da[0].get_text("words") if w[4] == fx["big_text"]][-1]
            new_big_w = [w for w in db[0].get_text("words") if w[4] == fx["big_text"]][-1]
            assert old_big_w[:4] == pytest.approx(new_big_w[:4], abs=0.05)

        if expect_full_size:
            stencil = _direct_clone_stencil(src, 1, sel_r, new_text, reflow_flag=True, align="left")
            out_words = [w for w in db[0].get_text("words") if w[4] == new_text]
            stencil = _include_verified_ink(stencil, da[0], db[0], fx["first_ink"], out_words[0][:4])
            stats, errs = compare_fidelity(
                da[0],
                db[0],
                orig_r,
                out_words,
                scan=True,
                original_text="CPO포럼",
                stencil=stencil,
                reference_words=[],
            )
            assert errs == [], f"{case_id} fidelity errors: {errs} stats={stats}"
            assert stats["residual_old_px"] == 0


def _assert_full_size_footer_expansion(fx, dest, value):
    """Prove exact retained print and measure each new Korean body on the saved native grid."""
    from pdf_patch.geometry import placements

    with pymupdf.open(fx["path"]) as before, pymupdf.open(dest) as after:
        original, = placements(before[0])
        saved, = placements(after[0])
        assert original.matrix == saved.matrix
        words = after[0].get_text("words")
        tokens = value.split()
        assert [w[4] for w in words[:len(tokens)]] == tokens
        coverage = np.zeros((original.height, original.width), bool), original, None, False
        retained = _include_verified_ink(coverage, before[0], after[0], fx["first_ink"], words[0][:4])[0]
        yy, xx = np.where(retained)
        assert xx.min() < fx["first_ink"][0]
        rect = saved.pixel_rect_for(pymupdf.Rect(words[len(tokens)-1][:4]))
        pixels = overlay.decode_pixels(after, saved.xref)
        left = max(rect.x0, int(xx.max())+1)
        native = pixels[rect.y0:rect.y1, left:rect.x1].astype(np.int16)
        paper = pixels[0, 0]
        reference = fx["first_ink"][2].astype(np.int16)
        peak = np.abs(reference-paper).max()
        ink = np.abs(native-paper).max(axis=2) >= .5*peak
        cols = np.flatnonzero(ink.any(axis=0))
        assert cols.size
        ink = ink[:, cols[0]:cols[-1]+1]
        font = _pil_font(round(12*fx["scale"]))
        shapes = []
        for char in value[-2:]:
            matte = font.getmask(char, mode="L")
            gy, gx = np.where(np.asarray(matte).reshape(matte.size[::-1]) >= 128)
            shapes.append((np.ptp(gy)+1, np.ptp(gx)+1))
        # Each half contains one full printing cell. A single oversized letter
        # or two miniature additions cannot satisfy both independent body checks.
        cut = round(ink.shape[1]*shapes[0][1]/sum(w for _, w in shapes))
        for cell, (height, width) in zip((ink[:, :cut], ink[:, cut:]), shapes):
            cy, cx = np.where(cell)
            assert cy.size
            assert abs((np.ptp(cy)+1)-height) <= .08*height
            assert abs((np.ptp(cx)+1)-width) <= .08*width


def test_separate_element_criteria_isolated_size_color_gap_and_tight_cascade(tmp_path: Path):
    """Verify each non-run boundary criterion independently (size-only, colour-only,
    large-gap-only), tight gap (< 0.6 em -> no push, grow into verified leading paper),
    and patent guardrails."""
    # 1) Size-only (same grey colour, modest 15 pt gap < col_gutter, larger 22 pt "02").
    fx_size = _make_footer_slide(
        tmp_path / "size_only.pdf",
        x02_pt=860.0,
        big_pt=22.0,
        big_rgb=(145, 148, 154),
        gap_pt=15.0,
    )
    dst_size = tmp_path / "size_only_out.pdf"
    rep_size = clone_edit.edit_printed(str(fx_size["path"]), str(dst_size), 1, fx_size["word_rects"][0][0], "CPO포럼 특별회", ocr=False, reflow=True, align="left")
    assert rep_size.get("status") != "no_room"
    assert rep_size["scale_x"] >= clone_edit.MIN_CONDENSE_X
    assert rep_size["size_scale"] >= clone_edit.MIN_SIZE_SCALE
    _assert_zero_element_diff_and_safe_gap(fx_size["path"], dst_size, fx_size)

    # 2) Colour-only (same 12 pt size, modest 14 pt gap < col_gutter, bright white "02" vs grey).
    fx_color = _make_footer_slide(
        tmp_path / "color_only.pdf",
        x02_pt=860.0,
        big_pt=12.0,
        big_rgb=(255, 255, 255),
        gap_pt=14.0,
    )
    dst_color = tmp_path / "color_only_out.pdf"
    rep_color = clone_edit.edit_printed(str(fx_color["path"]), str(dst_color), 1, fx_color["word_rects"][0][0], "CPO포럼 특별회", ocr=False, reflow=True, align="left")
    assert rep_color.get("status") != "no_room"
    assert rep_color["scale_x"] >= clone_edit.MIN_CONDENSE_X
    assert rep_color["size_scale"] >= clone_edit.MIN_SIZE_SCALE
    _assert_zero_element_diff_and_safe_gap(fx_color["path"], dst_color, fx_color)

    # 3) Large-gap-only (same 12 pt size, same grey colour, 25 pt gap >= 1.8 em).
    fx_gap = _make_footer_slide(
        tmp_path / "gap_only.pdf",
        x02_pt=860.0,
        big_pt=12.0,
        big_rgb=(145, 148, 154),
        gap_pt=25.0,
    )
    dst_gap = tmp_path / "gap_only_out.pdf"
    rep_gap = clone_edit.edit_printed(str(fx_gap["path"]), str(dst_gap), 1, fx_gap["word_rects"][0][0], "CPO포럼 특별세션", ocr=False, reflow=True, align="left")
    assert rep_gap.get("status") != "no_room"
    assert rep_gap.get("clusters_shifted", 0) >= 5
    assert rep_gap["scale_x"] >= clone_edit.MIN_CONDENSE_X
    assert rep_gap["size_scale"] >= clone_edit.MIN_SIZE_SCALE
    _assert_zero_element_diff_and_safe_gap(fx_gap["path"], dst_gap, fx_gap)

    # 4) Leading blank paper accommodates the complete word without moving the close trailing run.
    fx_tight = _make_footer_slide(
        tmp_path / "tight_gap.pdf",
        x02_pt=905.0,
        big_pt=28.0,
        gap_pt=6.0,
    )
    dst_tight_c = tmp_path / "tight_condense.pdf"
    rep_tc = clone_edit.edit_printed(str(fx_tight["path"]), str(dst_tight_c), 1, fx_tight["word_rects"][0][0], "CPO포럼포럼", ocr=False, reflow=True, align="left")
    assert rep_tc.get("status") != "no_room"
    assert not rep_tc.get("clusters_shifted"), f"Should not push when gap < 0.6 em: {rep_tc}"
    assert rep_tc["scale_x"] == rep_tc["size_scale"] == 1.0
    _assert_full_size_footer_expansion(fx_tight, dst_tight_c, "CPO포럼포럼")
    _assert_zero_element_diff_and_safe_gap(fx_tight["path"], dst_tight_c, fx_tight, min_gap_em=0.50)

    dst_tight_s = tmp_path / "tight_shrink.pdf"
    rep_ts = clone_edit.edit_printed(str(fx_tight["path"]), str(dst_tight_s), 1, fx_tight["word_rects"][0][0], "CPO포럼 총회", ocr=False, reflow=True, align="left")
    assert rep_ts.get("status") != "no_room"
    assert not rep_ts.get("clusters_shifted")
    assert rep_ts["scale_x"] == rep_ts["size_scale"] == 1.0
    _assert_full_size_footer_expansion(fx_tight, dst_tight_s, "CPO포럼 총회")
    _assert_zero_element_diff_and_safe_gap(fx_tight["path"], dst_tight_s, fx_tight, min_gap_em=0.50)

    # 5) Patent guardrails: no fontTools in clone_edit, XMP edit-printed log, no Type3 fonts.
    assert "fontTools" not in clone_edit.__dict__
    with pymupdf.open(str(dst_gap)) as d_out:
        assert "edit-printed" in (d_out.get_xml_metadata() or "")
        assert all(f[1] != "Type3" for f in d_out[0].get_fonts(full=True))


@pytest.mark.parametrize("drift", [(0., 0.), (-4., -2.)])
def test_right_footer_keeps_suffix_stationary(tmp_path, drift):
    fx = _make_footer_slide(tmp_path / "right.pdf", drift_pt=drift, small_stroke_pt=.5)
    box, _ = fx["word_rects"][0]
    source = fx["path"]
    dest = tmp_path / "edit.pdf"
    value = "가PO포럼CPO포럼"
    report = clone_edit.edit_printed(str(source), str(dest), 1, box + drift*2, value, ocr=False, reflow=True)
    assert report["align"] == "right" and "clusters_shifted" not in report
    assert report["scale_x"] == report["size_scale"] == 1
    with pymupdf.open(source) as before, pymupdf.open(dest) as after:
        original = before[0].get_text("words")
        saved = after[0].get_text("words")
        assert [w[:5] for w in original[1:]] == [w[:5] for w in saved[1:]]
        assert saved[0][4] == value and abs(saved[0][2]-box.x1) < 1.
        assert saved[0][0] < box.x0 - .75*box.width
    x = round(fx["scale"] * (box.x1+1))
    assert np.array_equal(_raster_rgb(source, fx["scale"])[:, x:], _raster_rgb(dest, fx["scale"])[:, x:])


@pytest.mark.parametrize("alignment", ["right", "center"])
def test_mid_run_growth_moves_prefix_on_same_baseline(tmp_path, alignment):
    kw = {}
    if alignment == "center":
        # First measure the run width for this font, then center it on the sheet.
        sample = _make_footer_slide(tmp_path / "sample.pdf", scale=2.)
        midpoint = (sample["word_rects"][0][0].x0 + sample["word_rects"][-1][0].x1)/2
        kw["x02_pt"] = 905. + 480. - midpoint
    fx = _make_footer_slide(tmp_path / "source.pdf", scale=2., **kw)
    src, dst = fx["path"], tmp_path / "saved.pdf"
    selected, _ = fx["word_rects"][1]
    report = clone_edit.edit_printed(str(src), str(dst), 1, selected, "146146", reflow=True, ocr=False)
    assert report["align"] == alignment
    assert report["scale_x"] == report["size_scale"] == 1.
    with pymupdf.open(src) as before, pymupdf.open(dst) as after:
        old, new = before[0].get_text("words"), after[0].get_text("words")
        assert [w[4] for w in new] == [w[4] if w[4] != "146" else "146146" for w in old]
        def ink_bounds(page, word):
            pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=pymupdf.Rect(word[:4])+(-2,-2,2,2))
            rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
            y, x = np.where(rgb.max(axis=2) > 70)
            return x.min()+pix.x, y.min()+pix.y, x.max()+pix.x, y.max()+pix.y

        offsets = []
        for index in (0, -2):
            a = np.array(ink_bounds(before[0], old[index]))
            b = np.array(ink_bounds(after[0], new[index]))
            delta = b-a
            assert tuple(delta) == (delta[0], 0, delta[0], 0)
            offsets.append(delta[0])
        assert offsets[0] < -4
        assert offsets[1] == pytest.approx(-offsets[0] if alignment == "center" else 0, abs=1)
        assert old[-1][:5] == new[-1][:5]
    _assert_zero_element_diff_and_safe_gap(src, dst, fx)


def test_scan_shift_plan_keeps_right_footer_anchor(tmp_path):
    fx = _make_footer_slide(tmp_path / "source.pdf", scale=2.)
    src, dst = fx["path"], tmp_path / "saved.pdf"
    with pymupdf.open(src) as doc:
        page = doc[0]
        original = page.get_text("words")
        box = original[1][:4]
        plan = reflow.plan_scan_line_shift(page, box, "146146", use_ocr=False)
        assert not doc.is_dirty
        assert plan.ok and plan.alignment == "right"
        assert plan.scale_x == plan.font_scale == 1.
        assert [w[0] for w in plan.shifted_hidden_words] == ["CPO포럼"]
        assert all(c.dst_bbox_px[0] < c.bbox_px[0] for c in plan.clusters)
    reflow.reflow_scan_line(str(src), str(dst), 1, box, "146146", use_ocr=False)
    with pymupdf.open(dst) as doc:
        saved = doc[0].get_text("words")
        assert [w[4] for w in saved[:2]] == ["CPO포럼", "146146"]
        assert saved[0][0] < original[0][0] and saved[1][0] < original[1][0]
        assert [w[:5] for w in saved[2:]] == [w[:5] for w in original[2:]]
    _assert_zero_element_diff_and_safe_gap(src, dst, fx)


@pytest.mark.parametrize("action", ["long", "blank"])
@pytest.mark.parametrize("drift", [(0., 0.), (-4., -2.)])
def test_ui_bold_footer_preserves_weight_and_separate_number(tmp_path, web_editor, action, drift):
    src = tmp_path / "footer.pdf"
    fx = _make_footer_slide(src, small_stroke_pt=.5, drift_pt=drift)
    _, call = web_editor
    status, info = call("upload", src.read_bytes())
    assert status == 200
    request = dict(page=1, doc_id=info["doc_id"], version=info["version"])
    status, result = call("words", request)
    assert status == 200
    words = result["words"]
    target = next(w for w in words if w["text"] == "CPO포럼")
    box, _ = fx["word_rects"][0]
    point = [(box.x0+box.x1)/2, 530.]
    if action == "long":
        value = "가PO포럼CPO포럼"
        edit = dict(**request, rect=target["rect"], layer_rect=target["layer_rect"], value=value, scope="word")
        status, result = call("edit-text", edit)
    else:
        value = "Test 42"
        edit = None
        status, result = call("blank", dict(**request, x=point[0], y=point[1], value=value,
                                            rect=[point[0], 521., 950., 539.]))
    assert status == 200, result
    status, data = call("download")
    assert status == 200 and data.startswith(src.read_bytes())
    dst = tmp_path / "edited.pdf"
    dst.write_bytes(data)
    _assert_zero_element_diff_and_safe_gap(src, dst, fx)
    with pymupdf.open(src) as before, pymupdf.open(dst) as after:
        old = before[0].get_text("words")
        new = after[0].get_text("words")
        assert [w[:4] for w in old if w[4] == "02"] == [w[:4] for w in new if w[4] == "02"]
        saved = [w for w in new if w[4] in value.split()]
        assert [w[4] for w in saved] == value.split()
        if action == "long":
            assert [w[4] for w in new] == [value if w[4] == "CPO포럼" else w[4] for w in old]
        metrics, errors = _compare_retained_fixture(before[0], after[0], box, saved, scan=True,
                                           fixture=fx["first_ink"] if action == "long" else None, edge="right",
                                           original_text=target["text"], scan_edit=edit,
                                           blank_at=point if action == "blank" else None,
                                           reference_words=[(*r, text) for r, text in fx["word_rects"]])
        assert not errors, metrics
        assert metrics["residual_old_px"] == 0


def test_dark_blank_reference_prefers_the_printed_column():
    # A small label in the adjacent column is closer to the click in absolute distance.
    left = pymupdf.Rect(30, 60, 55, 75)
    right = pymupdf.Rect(74, 89, 90, 95)
    assert ui._blank_sample([left, right], pymupdf.Point(50, 100)) == left


def test_speculative_scan_read_releases_edit_lock_and_drops_stale_results(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started, finish = Event(), Event()
    fixture = _make_dark_ocr_slide_for_web_blank(tmp_path / "overlap.pdf")
    session = ui.Session(str(fixture["path"]), allow_ocr=False, ocr_executor=ThreadPoolExecutor(1))
    def observe(*args):
        started.set()
        assert finish.wait(5)
        return []
    monkeypatch.setattr(ui, "_observe_scan_targets", observe)
    try:
        with ThreadPoolExecutor(1) as requests:
            pending = requests.submit(session.prefetch_scan_targets,
                                      dict(page=1, doc_id=session.doc_id, version=session.version))
            try:
                assert started.wait(2)
                assert session.lock.acquire(timeout=1), "a speculative read blocked Apply"
                try:
                    x, y = fixture["blank_pt"]
                    assert session.type_blank(dict(page=1, x=x, y=y, rect=[x,y-12,x+180,y+12],
                                                   value="Test 42"))["can_undo"]
                finally:
                    session.lock.release()
            finally:
                finish.set()
            assert pending.result() == {"words": [], "stale": True}
    finally:
        session.close()


def test_blank_observations_are_reused_only_for_the_observed_revision(tmp_path, web_editor, monkeypatch):
    """A prepared reference survives the edit replay without another detector call."""
    module, call = web_editor
    fixture = _make_dark_ocr_slide_for_web_blank(tmp_path / "observed.pdf")
    raw = fixture["path"].read_bytes()
    _, info = call("upload", raw)
    page = {"page": 1, "version": info["version"], "doc_id": info["doc_id"]}
    reads = []

    async def observe(pg, *, region):
        reads.append((pg.number, region))
        return [(*r, text, n, 0, 0) for n, (r, text) in enumerate(fixture["entries"])]

    monkeypatch.setattr(sys.modules["ocr_bridge"], "recognize", observe)
    status, observations = call("blank-words?prefetch=1", page)
    assert status == 200 and observations["words"]
    assert call("blank-words?prefetch=1", page) == (200, observations)
    source = observations["words"][0]
    x, y = fixture["blank_pt"]
    status, after = call("blank", {**page, "x": x, "y": y, "value": "Test 42",
                                   "rect": [x, y-12, x+180, y+12], "reference": source["rect"]})
    assert status == 200 and after["can_undo"]
    edit, = module.session.edits.values()
    assert edit.sample_text == source["text"] and edit.sample_rect == source["rect"]
    assert call("blank-words?prefetch=1", page)[1]["stale"]
    assert reads == [(0, False)]
    pdf = call("download")[1]
    assert pdf.startswith(raw)
    with pymupdf.open(stream=pdf) as saved:
        metadata = saved.get_xml_metadata()
        assert "<pdfpatch:mode>fill</pdfpatch:mode>" in metadata
        assert "Test 42" not in metadata
