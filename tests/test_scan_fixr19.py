"""Synthetic regression and fidelity-oracle tests for FIXR19 (local-background free space
and mid-line pushing for longer scan edits).

Covers:
1. Local-background free space on flat dark panels, diagonal striped margins (synthetic
   twin of breach-image-ocr-drift), horizontal stripes, vertical stripes, horizontal and
   vertical gradients, and light paper (with and without an OCR text layer).
2. Full-size extension (scale_x=1.0, size_scale=1.0, no condensing) while room exists,
   passing the strict `acceptance.fidelity.compare_fidelity` oracle (height +/-8%,
   stroke +/-20%, CIEDE2000 dE < 12, baseline +/-8%, zero residual old ink with source
   glyph stencil) on both last-word and mid-line long edits.
3. Mid-line long edits pushing same-line right-hand words into free space before any
   condensing, re-compositing moved glyphs over the exact local background (stripes,
   gradients, flat dark/light) without background seams or adjacent-line ghosting, and
   updating hidden OCR words in reading order.
4. Free-space boundaries: panel edges (strong background change), column gutters, right
   page margin, contrast-loss gradient boundaries, and fallback cascade
   (free space -> spacing -> condense >= 70% -> size >= 85%).
5. End-to-end `session.apply` + `scan_stencil.paint_stencil` fidelity and patent
   guardrails (no fontTools import in clone_edit, incremental byte-prefix preserved,
   XMP `edit-printed` log, no Type3 fonts).

All fixtures are generated synthetically in `tmp_path` (never reading `corpus/` or `out/`).
"""

from __future__ import annotations

import io
import sys
import tempfile
from os.path import commonprefix
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from acceptance import fidelity
from acceptance.fidelity import compare_fidelity
from pdf_patch import clone_edit, fonts, overlay, reflow, session


def _pil_font(size_px: int, font_class: str = "sans", *, bold_stroke: int = 0) -> ImageFont.FreeTypeFont:
    chain = fonts.resolve("", font_class)
    return ImageFont.truetype(fonts._source(chain.primary), max(10, size_px))


def _make_bg(kind: str, w: int, h: int) -> np.ndarray:
    """Synthesize diverse local backgrounds matching real dark/striped/gradient/light documents."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "dark_flat":
        bg = np.zeros((h, w, 3), dtype=np.float32)
        bg[..., 0], bg[..., 1], bg[..., 2] = 10.0, 12.0, 16.0
        return bg.astype(np.uint8)
    if kind == "dark_diag_stripe_margin":
        # Flat dark left panel transitioning smoothly into crisp diagonal stripes on the right
        # (synthetic twin of a dark slide deck with a diagonal striped right margin).
        bg = np.zeros((h, w, 3), dtype=np.float32)
        bg[..., 0], bg[..., 1], bg[..., 2] = 10.0, 12.0, 16.0
        stripe_start = int(w * 0.42)
        phase = ((xx[:, stripe_start:] + yy[:, stripe_start:]) % 24.0) < 10.0
        bg[:, stripe_start:, 0] = np.where(phase, 36.0, 14.0)
        bg[:, stripe_start:, 1] = np.where(phase, 42.0, 18.0)
        bg[:, stripe_start:, 2] = np.where(phase, 54.0, 24.0)
        return bg.astype(np.uint8)
    if kind == "dark_diag_stripes_full":
        bg = np.zeros((h, w, 3), dtype=np.float32)
        phase = ((xx + yy) % 26.0) < 12.0
        bg[..., 0] = np.where(phase, 34.0, 14.0)
        bg[..., 1] = np.where(phase, 40.0, 18.0)
        bg[..., 2] = np.where(phase, 52.0, 24.0)
        return bg.astype(np.uint8)
    if kind == "dark_horiz_stripes":
        bg = np.zeros((h, w, 3), dtype=np.float32)
        phase = (yy % 16.0) < 8.0
        bg[..., 0] = np.where(phase, 28.0, 14.0)
        bg[..., 1] = np.where(phase, 38.0, 20.0)
        bg[..., 2] = np.where(phase, 56.0, 32.0)
        return bg.astype(np.uint8)
    if kind == "light_vert_stripes":
        bg = np.zeros((h, w, 3), dtype=np.float32)
        phase = (xx % 20.0) < 10.0
        bg[..., 0] = np.where(phase, 246.0, 234.0)
        bg[..., 1] = np.where(phase, 248.0, 238.0)
        bg[..., 2] = np.where(phase, 252.0, 244.0)
        return bg.astype(np.uint8)
    if kind == "dark_horiz_gradient":
        t = xx / max(1.0, float(w - 1))
        bg = np.stack([12.0 + 14.0 * t, 18.0 + 18.0 * t, 30.0 + 22.0 * t], axis=-1)
        return np.clip(bg, 0, 255).astype(np.uint8)
    if kind == "light_vert_gradient":
        t = yy / max(1.0, float(h - 1))
        bg = np.stack([250.0 - 20.0 * t, 248.0 - 14.0 * t, 240.0 + 10.0 * t], axis=-1)
        return np.clip(bg, 0, 255).astype(np.uint8)
    if kind == "light_flat":
        return np.full((h, w, 3), (248, 248, 248), dtype=np.uint8)
    raise ValueError(f"unknown bg kind: {kind}")


def _fixture_ink(paper: np.ndarray, origin: tuple[int, int], text: str, style: dict) -> tuple:
    """Draw the fixture's retained run independently, including subpixel edge samples."""
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    x, y, r, b = probe.textbbox(origin, text, font=style["font"], anchor=style["anchor"],
                                stroke_width=style.get("stroke_width", 0))
    run = Image.fromarray(paper[y:b, x:r].copy())
    ImageDraw.Draw(run).text((origin[0]-x, origin[1]-y), text, **style)
    a = np.asarray(run)
    mask = np.any(a != paper[y:b, x:r], axis=2)
    yy, xx = np.nonzero(mask)
    l, t, rr, bb = xx.min(), yy.min(), xx.max()+1, yy.max()+1
    return (x+l, y+t, a[t:bb, l:rr].copy(), paper[y+t:y+bb].copy())


def _include_verified_ink(
    stencil: tuple, before: pymupdf.Page, after: pymupdf.Page, fixture: tuple, output_box: tuple,
    *, edge: str = "left",
) -> tuple:
    """Admit exactly the source samples proved present at the specified edge of the replacement."""
    sx, sy, reference, paper = fixture
    h, w = reference.shape[:2]
    background = paper[:, sx:sx+w]
    ink = (reference != background).any(axis=2)
    placement = stencil[1]
    a = overlay.decode_pixels(before.parent, placement.xref)
    b = overlay.decode_pixels(after.parent, placement.xref)
    np.testing.assert_array_equal(a[sy:sy+h, sx:sx+w], reference)
    assert a.shape == b.shape and a.shape[:2] == stencil[0].shape
    output = placement.pixel_rect_for(pymupdf.Rect(output_box))
    residual = reference.astype(np.int16)-background
    depth = np.abs(residual).max(axis=2)
    core = depth >= .5*depth.max()
    matches = []
    assert edge in ("left", "right")
    start = output.x0 if edge == "left" else output.x1-w
    for x in range(max(0, start-h//2), min(b.shape[1]-w, start+h//2)+1):
        target = b[sy:sy+h, x:x+w]
        stock = paper[:, x:x+w]
        # M3 copies native core and translates fringe contrast over the new stock.
        # Both equalities are exact; interior paper and counters must also survive.
        same = np.all(target == reference, axis=2)
        relative = np.all(target == np.clip(stock.astype(np.int16)+residual, 0, 255), axis=2)
        if (same[core].all() and relative[~ink].all() and (same | relative)[ink].all()):
            matches.append(x)
    assert len(matches) == 1, f"expected one intact source run, found {len(matches)}"
    x, = matches
    full = stencil[0].copy()
    full[sy:sy+h, x:x+w] |= ink
    return full, *stencil[1:]


def _compare_retained_fixture(before, after, box, outputs, *, fixture, edge="left", **kwargs):
    """Run the complete session oracle with independent coverage for a known retained run."""
    if fixture is None:
        return compare_fidelity(before, after, box, outputs, **kwargs)
    replay = fidelity.paint_stencil
    def verified(*args, **options):
        # The existing paint replay yields coverage for the synthesized letters.
        # Source-to-destination native sample proof supplies the transplanted ones.
        return _include_verified_ink(replay(*args, **options), before, after,
                                     fixture, outputs[0][:4], edge=edge)
    with patch.object(fidelity, "paint_stencil", verified):
        return compare_fidelity(before, after, box, outputs, **kwargs)


def _draw_words_on_bg(
    bg_arr: np.ndarray,
    lines: list[tuple[int, int, list[str], int, tuple[int, int, int], int]],
    *,
    scale: float,
    font_class: str = "sans",
    record_prefix: dict[str, tuple[str, list]] | None = None,
) -> tuple[Image.Image, list[list[tuple[pymupdf.Rect, str]]]]:
    """Render lines of words onto ``bg_arr`` and return ``(PIL image, per-line [(opt_rect_pt, word)])``."""
    img = Image.fromarray(bg_arr.copy(), mode="RGB")
    draw = ImageDraw.Draw(img)
    h, w = bg_arr.shape[:2]
    all_lines: list[list[tuple[pymupdf.Rect, str]]] = []
    for x_start, y_base, words, font_px, ink_rgb, stroke_w in lines:
        f = _pil_font(font_px, font_class)
        # Measure word space width cleanly (wide enough for crisp Korean word separation).
        sp_w = max(int(round(font_px * 0.52)), 16)
        cur_x = x_start
        line_boxes: list[tuple[pymupdf.Rect, str]] = []
        for word in words:
            kw: dict = {"anchor": "ls", "font": f, "fill": ink_rgb}
            if stroke_w > 0:
                kw["stroke_width"] = stroke_w
                kw["stroke_fill"] = ink_rgb
            # Render onto a scratch mask to get exact pixel ink bounds (immune to bg stripes/gradients).
            mask = Image.new("L", (w, h), 0)
            md = ImageDraw.Draw(mask)
            mkw = dict(kw)
            mkw["fill"] = 255
            if stroke_w > 0:
                mkw["stroke_fill"] = 255
            md.text((cur_x, y_base), word, **mkw)
            m_arr = np.asarray(mask) > 16
            ys, xs = np.where(m_arr)
            assert ys.size > 0 and xs.size > 0, f"failed to render {word!r}"
            draw.text((cur_x, y_base), word, **kw)
            if record_prefix and word in record_prefix:
                prefix, samples = record_prefix[word]
                if prefix:
                    samples.append(_fixture_ink(bg_arr, (cur_x, y_base), prefix, kw))
            opt_rect = pymupdf.Rect(
                (float(xs.min()) - 1.5) / scale,
                (float(ys.min()) - 1.5) / scale,
                (float(xs.max()) + 2.5) / scale,
                (float(ys.max()) + 2.5) / scale,
            )
            line_boxes.append((opt_rect, word))
            cur_x = int(xs.max()) + 1 + sp_w
        all_lines.append(line_boxes)
    return img, all_lines


def _make_scan_pdf(
    path: Path,
    img: Image.Image,
    *,
    page_w: float,
    page_h: float,
    hidden_words: list[tuple[pymupdf.Rect, str]] | None = None,
    drift_pt: tuple[float, float] = (0.0, 0.0),
) -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=page_w, height=page_h)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    pg.insert_image(pymupdf.Rect(0, 0, page_w, page_h), stream=buf.getvalue())
    if hidden_words:
        dx, dy = drift_pt
        for r, text in hidden_words:
            hr = pymupdf.Rect(r.x0 + dx, r.y0 + dy, r.x1 + dx, r.y1 + dy)
            font = pymupdf.Font("helv") if text.isascii() else fonts.subset_font("korea", text + " ")
            tok_len = font.text_length(text)
            if tok_len > 0:
                sp = hr.width * font.text_length(" ") / tok_len
                overlay.insert_hidden_text(pg, hr + (-sp, 0, sp, 0), " " + text + " ", font=font)
            else:
                overlay.insert_hidden_text(pg, hr, text)
    doc.save(str(path), deflate=True)
    doc.close()
    return path


def _direct_clone_stencil(
    src_path: Path,
    page_num: int,
    rect: pymupdf.Rect,
    value: str,
    *,
    reflow_flag: bool = False,
) -> tuple:
    """Capture source-only replacement glyph coverage by replaying `clone_edit._composite_glyph`
    at ink levels 0 and 255 (identical mechanism to `acceptance.scan_stencil.paint_stencil`)."""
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
                    str(src_path), str(dst), page_num, rect, value, ocr=False, reflow=reflow_flag
                )
            assert captured, "direct stencil trial did not capture re-encoded scan image"
            return captured[0]

        low, pl, _codec, interp = trial(0)
        high, pl2, _, _ = trial(255)
        assert pl.matrix == pl2.matrix and low.shape == high.shape
        cov = (
            np.any(low != high, axis=-1).astype(np.uint8)
            if low.ndim == 3
            else (low != high).astype(np.uint8)
        )
        assert cov.any(), "empty direct glyph stencil"
        return (cov, pl, None, interp)


@pytest.mark.parametrize("damage", ["erase", "darken", "fringe"])
def test_retained_fixture_witness_rejects_one_corrupted_ink_sample(tmp_path, damage):
    from pdf_patch.geometry import placements

    paper = np.full((65, 165, 3), 245, np.uint8)
    style = dict(font=_pil_font(32), anchor="ls", fill=(34, 34, 34))
    fixture = _fixture_ink(paper, (16, 45), "pq", style)
    sx, sy, reference, _ = fixture
    h, w = reference.shape[:2]
    original = paper.copy()
    original[sy:sy+h, sx:sx+w] = reference
    x = sx+24
    shifted = paper.copy()
    shifted[sy:sy+h, x:x+w] = reference
    box = (x, sy, x+w, sy+h)

    def save(name, pixels):
        return _make_scan_pdf(tmp_path/name, Image.fromarray(pixels), page_w=165, page_h=65)

    with pymupdf.open(save("source.pdf", original)) as before:
        placement, = placements(before[0])
        stencil = np.zeros(paper.shape[:2], np.uint8), placement, None, False
        with pymupdf.open(save("intact.pdf", shifted)) as after:
            full = _include_verified_ink(stencil, before[0], after[0], fixture, box)
        expected = np.any(shifted != paper, axis=2)
        np.testing.assert_array_equal(full[0], expected)
        if damage == "fringe":
            y, xx = np.argwhere((shifted[..., 0] > 34) & (shifted[..., 0] < 245))[0]
            shifted[y, xx] -= 1
        else:
            y, xx = np.argwhere(np.all(shifted == style["fill"], axis=2))[0]
            shifted[y, xx] = 245 if damage == "erase" else 33
        with pymupdf.open(save("damaged.pdf", shifted)) as after:
            with pytest.raises(AssertionError, match="expected one intact source run"):
                _include_verified_ink(stencil, before[0], after[0], fixture, box)


def _find_output_word_boxes(page: pymupdf.Page, new_text: str) -> list[tuple]:
    toks = new_text.split()
    words = page.get_text("words")
    for i in range(len(words) - len(toks) + 1):
        if [w[4] for w in words[i : i + len(toks)]] == toks:
            return words[i : i + len(toks)]
    raise AssertionError(f"Expected contiguous tokens {toks!r} in {[w[4] for w in words]!r}")


def _raster_rgb(pdf_path: Path, scale: float = 3.0) -> np.ndarray:
    with pymupdf.open(str(pdf_path)) as doc:
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


# ---------------------------------------------------------------------------
# 1. Last-word long edits on dark panels, stripes, gradients, and light paper
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bg_kind,ink_rgb,line_words,new_text,with_ocr,reflow_flag",
    [
        ("dark_flat", (248, 248, 248), ["개인정보", "유출", "대응체계", "전환"], "전환으로 바뀌는 흐름", True, False),
        ("dark_flat", (248, 248, 248), ["보안", "대책"], "대책과 과제", False, False),
        ("dark_diag_stripe_margin", (248, 248, 248), ["대응체계", "전환"], "전환으로 바뀌는 흐름", True, False),
        ("dark_horiz_stripes", (245, 248, 255), ["핵심", "대책"], "대책과 추진 과제", True, True),
        ("light_vert_stripes", (22, 24, 28), ["ANNUAL", "REPORT"], "REPORT SUMMARY", True, False),
        ("dark_horiz_gradient", (246, 248, 252), ["체계", "전환"], "전환으로 바뀌는 흐름", True, False),
        ("light_vert_gradient", (24, 26, 32), ["세부", "항목"], "항목별 추진 계획", True, True),
        ("light_flat", (20, 22, 26), ["정책", "요약"], "요약 및 핵심 과제", True, False),
    ],
)
def test_last_word_long_edit_full_size_and_fidelity(
    tmp_path: Path,
    bg_kind: str,
    ink_rgb: tuple[int, int, int],
    line_words: list[str],
    new_text: str,
    with_ocr: bool,
    reflow_flag: bool,
):
    """Long last-word edits extend rightward into local-background free space at FULL size
    (scale_x=1.0, size_scale=1.0) and pass strict fidelity oracle checks."""
    scale = 3.0
    page_w, page_h = 620.0, 140.0
    bg_arr = _make_bg(bg_kind, int(page_w * scale), int(page_h * scale))
    font_px = 54 if any("가" <= c <= "힣" for c in new_text) else 48
    stroke_w = 1 if bg_kind.startswith("dark") else 0
    prefix = []
    img, lines = _draw_words_on_bg(
        bg_arr,
        [(100, 240, line_words, font_px, ink_rgb, stroke_w)],
        scale=scale, record_prefix={line_words[-1]: (commonprefix((line_words[-1], new_text)), prefix)},
    )
    hidden = lines[0] if with_ocr else None
    src = _make_scan_pdf(
        tmp_path / f"last_{bg_kind}.pdf",
        img,
        page_w=page_w,
        page_h=page_h,
        hidden_words=hidden,
    )
    target_rect, orig_word = lines[0][-1]
    dst = tmp_path / f"last_{bg_kind}_out.pdf"
    rep = clone_edit.edit_printed(
        str(src), str(dst), 1, target_rect, new_text, ocr=False, reflow=reflow_flag
    )
    assert rep.get("status") != "no_room", f"unexpected refusal: {rep}"
    assert rep["scale_x"] == 1.0, f"{bg_kind}: squeezed scale_x={rep['scale_x']}"
    assert rep["size_scale"] == 1.0, f"{bg_kind}: shrunk size_scale={rep['size_scale']}"
    assert rep.get("overflow") is False, f"{bg_kind}: unexpected overflow: {rep}"
    assert dst.read_bytes().startswith(src.read_bytes()), "incremental byte prefix broken"

    stencil = _direct_clone_stencil(src, 1, target_rect, new_text, reflow_flag=reflow_flag)
    with pymupdf.open(str(src)) as d_before, pymupdf.open(str(dst)) as d_after:
        out_words = _find_output_word_boxes(d_after[0], new_text)
        if with_ocr:
            stencil = _include_verified_ink(stencil, d_before[0], d_after[0], prefix[-1], out_words[0][:4])
            got_order = [w[4] for w in d_after[0].get_text("words")]
            assert got_order == line_words[:-1] + new_text.split()
        stats, errs = compare_fidelity(
            d_before[0],
            d_after[0],
            target_rect,
            out_words,
            scan=True,
            original_text=orig_word,
            stencil=stencil,
            reference_words=[],
        )
        assert errs == [], f"{bg_kind} fidelity errors: {errs} stats={stats}"
        assert stats["residual_old_px"] == 0

    # Verify non-ink pixels inside the erased original word box AND past the replacement
    # match the true underlying pattern (no flat patch over stripes or gradients!).
    after_arr = _raster_rgb(dst, scale=scale)
    rx0, ry0, rx1, ry1 = [int(round(v * scale)) for v in target_rect]
    cov_orig = stencil[0][ry0:ry1, rx0:rx1] == 0
    if cov_orig.any():
        bg_err = np.abs(
            after_arr[ry0:ry1, rx0:rx1].astype(np.int16)
            - bg_arr[ry0:ry1, rx0:rx1].astype(np.int16)
        )
        assert float(bg_err[cov_orig].mean()) <= 0.5, f"{bg_kind}: erased bg mean={bg_err[cov_orig].mean():.3f}"
    x_right_check = int(round(out_words[-1][2] * scale)) + 16
    if x_right_check + 30 < bg_arr.shape[1]:
        strip_err = np.abs(
            after_arr[180:250, x_right_check : x_right_check + 30].astype(np.int16)
            - bg_arr[180:250, x_right_check : x_right_check + 30].astype(np.int16)
        ).max()
        assert int(strip_err) == 0


# ---------------------------------------------------------------------------
# 2. Mid-line long edits pushing the rest of the line right into free space
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bg_kind,ink_rgb,line_words,edit_idx,new_text",
    [
        ("dark_flat", (248, 248, 248), ["사고", "이후에서", "사전", "예방으로"], 0, "사고와 예방으로"),
        ("dark_diag_stripes_full", (248, 248, 248), ["넘어서", "사전", "대응"], 0, "넘어 예방으로"),
        ("dark_horiz_gradient", (246, 248, 252), ["단계", "계획", "수립"], 0, "단계별 추진"),
        ("light_flat", (20, 22, 26), ["기본", "정책", "방향"], 0, "기본 체계와 정책"),
    ],
)
def test_mid_line_long_edit_pushes_rest_of_line_and_fidelity(
    tmp_path: Path,
    bg_kind: str,
    ink_rgb: tuple[int, int, int],
    line_words: list[str],
    edit_idx: int,
    new_text: str,
):
    """Mid-line long edits push right-hand words into local-background free space at FULL size,
    re-composite moved glyphs cleanly over stripes/gradients without seams or ghosting,
    update hidden words in reading order, and pass strict fidelity oracle checks."""
    scale = 3.0
    page_w, page_h = 640.0, 200.0
    bg_arr = _make_bg(bg_kind, int(page_w * scale), int(page_h * scale))
    stroke_w = 1 if bg_kind.startswith("dark") else 0
    # Include a close adjacent headline above (32 pt gap) to verify zero cross-line ghosting!
    top_line_words = ["개인정보", "유출", "대응체계", "전환"]
    prefix = []
    target = line_words[edit_idx]
    img, lines = _draw_words_on_bg(
        bg_arr,
        [
            (90, 200, top_line_words, 54, ink_rgb, stroke_w),
            (90, 315, line_words, 54, ink_rgb, stroke_w),
        ],
        scale=scale, record_prefix={target: (commonprefix((target, new_text)), prefix)},
    )
    all_hidden = lines[0] + lines[1]
    src = _make_scan_pdf(
        tmp_path / f"mid_{bg_kind}.pdf",
        img,
        page_w=page_w,
        page_h=page_h,
        hidden_words=all_hidden,
    )
    target_rect, orig_word = lines[1][edit_idx]
    dst = tmp_path / f"mid_{bg_kind}_out.pdf"
    rep = clone_edit.edit_printed(str(src), str(dst), 1, target_rect, new_text, ocr=False, reflow=False)
    assert rep.get("status") != "no_room", f"{bg_kind}: unexpected refusal: {rep}"
    assert rep["scale_x"] == 1.0, f"{bg_kind}: squeezed scale_x={rep['scale_x']}"
    assert rep["size_scale"] == 1.0, f"{bg_kind}: shrunk size_scale={rep['size_scale']}"
    assert rep.get("overflow") is False
    expected_moved = len(line_words) - edit_idx - 1
    assert rep.get("clusters_shifted", 0) >= expected_moved
    assert rep.get("shift_pt", 0.0) > 25.0
    assert rep.get("hidden_words_shifted", 0) >= expected_moved

    stencil = _direct_clone_stencil(src, 1, target_rect, new_text, reflow_flag=False)
    with pymupdf.open(str(src)) as d_before, pymupdf.open(str(dst)) as d_after:
        got_words = [w[4] for w in d_after[0].get_text("words")]
        expected_order = (
            top_line_words
            + line_words[:edit_idx]
            + new_text.split()
            + line_words[edit_idx + 1 :]
        )
        assert got_words == expected_order, f"{bg_kind}: reading order {got_words} != {expected_order}"

        # Output boxes for the replacement words appear immediately after top_line_words.
        all_after_words = d_after[0].get_text("words")
        start_i = len(top_line_words) + edit_idx
        out_words = all_after_words[start_i : start_i + len(new_text.split())]
        stencil = _include_verified_ink(stencil, d_before[0], d_after[0], prefix[-1], out_words[0][:4])
        moved_words = all_after_words[start_i + len(new_text.split()) :]
        assert [w[4] for w in out_words] == new_text.split()
        assert [w[4] for w in moved_words] == line_words[edit_idx + 1 :]
        # Every moved neighbor must have shifted cleanly to the right of the replacement.
        assert moved_words[0][0] > out_words[-1][2] - 1.0
        for orig_pair, moved_w in zip(lines[1][edit_idx + 1 :], moved_words):
            assert moved_w[0] > orig_pair[0].x0 + 20.0

        stats, errs = compare_fidelity(
            d_before[0],
            d_after[0],
            target_rect,
            out_words,
            scan=True,
            original_text=orig_word,
            stencil=stencil,
            reference_words=[],
        )
        assert errs == [], f"{bg_kind} mid-line fidelity errors: {errs} stats={stats}"
        assert stats["residual_old_px"] == 0

    # Top headline line must be 100% untouched (zero bleed / ghosting across lines).
    before_arr = _raster_rgb(src, scale=scale)
    after_arr = _raster_rgb(dst, scale=scale)
    top_y1 = int(round(max(r.y1 for r, _ in lines[0]) * scale)) + 2
    assert int(np.abs(after_arr[:top_y1].astype(np.int16) - before_arr[:top_y1].astype(np.int16)).max()) == 0

    # In the empty gap between the replacement and the first pushed word, the erased old
    # neighbor pixels must match the true underlying background (stripes/gradient/flat) cleanly!
    gap_x0 = int(round(out_words[-1][2] * scale)) + 4
    gap_x1 = int(round(moved_words[0][0] * scale)) - 4
    band_y0 = int(round(target_rect.y0 * scale)) + 4
    band_y1 = int(round(target_rect.y1 * scale)) - 4
    if gap_x1 - gap_x0 >= 6 and band_y1 > band_y0:
        gap_err = np.abs(
            after_arr[band_y0:band_y1, gap_x0:gap_x1].astype(np.int16)
            - bg_arr[band_y0:band_y1, gap_x0:gap_x1].astype(np.int16)
        )
        assert float(gap_err.mean()) <= 2.5, f"{bg_kind}: background seam/ghost in gap mean={gap_err.mean():.2f}"


# ---------------------------------------------------------------------------
# 3. Boundaries: panel edges, column gutters, page margin, contrast-loss gradient
# ---------------------------------------------------------------------------

def test_free_space_stops_at_panel_edge_and_cascades_cleanly(tmp_path: Path):
    """Free space stops at a strong background change (dark panel -> bright sidebar),
    extending to the panel edge first and then cascading spacing -> condense >= 70% -> size >= 85%
    without modifying a single pixel past the panel edge."""
    scale = 3.0
    page_w, page_h = 460.0, 140.0
    im_w, im_h = int(page_w * scale), int(page_h * scale)
    panel_edge_pt = 260.0
    panel_edge_px = int(panel_edge_pt * scale)

    bg = np.zeros((im_h, im_w, 3), dtype=np.uint8)
    bg[:, :panel_edge_px] = (12, 14, 18)
    bg[:, panel_edge_px:] = (236, 238, 242)

    # Case A: last-word edit inside dark panel [0..260 pt] that needs partial free space + condense.
    img_a, lines_a = _draw_words_on_bg(
        bg,
        [(90, 240, ["정책", "전환"], 54, (248, 248, 248), 1)],
        scale=scale,
    )
    src_a = _make_scan_pdf(tmp_path / "panel_last.pdf", img_a, page_w=page_w, page_h=page_h, hidden_words=lines_a[0])
    dst_a = tmp_path / "panel_last_out.pdf"
    rep_a = clone_edit.edit_printed(
        str(src_a), str(dst_a), 1, lines_a[0][-1][0], "전환으로 바뀌는 정책 흐름", ocr=False, reflow=True
    )
    assert rep_a.get("status") != "no_room"
    aff_a = pymupdf.Rect(rep_a.get("affected_rect", rep_a["rect"]))
    # Used free space inside dark panel (past original word right edge) yet stopped before panel edge!
    assert aff_a.x1 > lines_a[0][-1][0].x1 + 30.0
    assert aff_a.x1 < panel_edge_pt
    assert rep_a["scale_x"] >= clone_edit.MIN_CONDENSE_X
    assert rep_a["size_scale"] >= clone_edit.MIN_SIZE_SCALE
    # Bright sidebar past panel edge must be 100% pixel-identical!
    b_a = _raster_rgb(src_a, scale=scale)
    a_a = _raster_rgb(dst_a, scale=scale)
    assert int(np.abs(a_a[:, panel_edge_px:].astype(np.int16) - b_a[:, panel_edge_px:].astype(np.int16)).max()) == 0

    # Case B: mid-line push inside dark panel [0..300 pt] stops cleanly before sidebar at 300 pt.
    panel_b_pt = 300.0
    panel_b_px = int(panel_b_pt * scale)
    bg_b = np.zeros((im_h, im_w, 3), dtype=np.uint8)
    bg_b[:, :panel_b_px] = (14, 16, 22)
    bg_b[:, panel_b_px:] = (232, 236, 240)
    img_b, lines_b = _draw_words_on_bg(
        bg_b,
        [(90, 240, ["유출", "대응", "전환"], 54, (248, 248, 248), 1)],
        scale=scale,
    )
    src_b = _make_scan_pdf(tmp_path / "panel_mid.pdf", img_b, page_w=page_w, page_h=page_h, hidden_words=lines_b[0])
    dst_b = tmp_path / "panel_mid_out.pdf"
    rep_b = clone_edit.edit_printed(
        str(src_b), str(dst_b), 1, lines_b[0][0][0], "유출과 보안", ocr=False, reflow=False
    )
    assert rep_b.get("status") != "no_room"
    assert rep_b.get("clusters_shifted", 0) >= 2
    aff_b = pymupdf.Rect(rep_b.get("affected_rect", rep_b["rect"]))
    assert aff_b.x1 < panel_b_pt
    b_b = _raster_rgb(src_b, scale=scale)
    a_b = _raster_rgb(dst_b, scale=scale)
    assert int(np.abs(a_b[:, panel_b_px:].astype(np.int16) - b_b[:, panel_b_px:].astype(np.int16)).max()) == 0


def test_free_space_stops_at_column_gutter_and_page_margin_and_contrast_loss(tmp_path: Path):
    """Multi-column footer pushes only column 1 into the gutter without disturbing column 2;
    near-edge edit stops at PAGE_MARGIN_PT; dark-to-white gradient stops before contrast collapses."""
    scale = 3.0
    page_w, page_h = 540.0, 140.0
    im_w, im_h = int(page_w * scale), int(page_h * scale)

    # 1) Multi-column dark footer: column 1 pushed right, column 2 ("2026. 11. 26.") untouched!
    bg = _make_bg("dark_flat", im_w, im_h)
    img, lines = _draw_words_on_bg(
        bg,
        [
            (90, 220, ["홍길동", "정책연구소", "선임연구위원"], 34, (245, 245, 245), 0),
            (960, 220, ["2026.", "11.", "26."], 34, (245, 245, 245), 0),
        ],
        scale=scale,
    )
    src_col = _make_scan_pdf(
        tmp_path / "cols.pdf", img, page_w=page_w, page_h=page_h, hidden_words=lines[0] + lines[1]
    )
    dst_col = tmp_path / "cols_out.pdf"
    rep_col = clone_edit.edit_printed(
        str(src_col), str(dst_col), 1, lines[0][0][0], "홍길동 박사", ocr=False, reflow=False
    )
    assert rep_col.get("status") != "no_room"
    assert rep_col["scale_x"] == 1.0 and rep_col["size_scale"] == 1.0
    assert rep_col.get("clusters_shifted", 0) >= 2
    col2_x0_px = int(round(lines[1][0][0].x0 * scale)) - 4
    b_c = _raster_rgb(src_col, scale=scale)
    a_c = _raster_rgb(dst_col, scale=scale)
    assert int(np.abs(a_c[:, col2_x0_px:].astype(np.int16) - b_c[:, col2_x0_px:].astype(np.int16)).max()) == 0

    # 2) Dark panel near right margin: stops before page_w - PAGE_MARGIN_PT!
    img_m, lines_m = _draw_words_on_bg(
        bg,
        [(int((page_w - 115.0) * scale), 220, ["전환"], 48, (248, 248, 248), 1)],
        scale=scale,
    )
    src_m = _make_scan_pdf(tmp_path / "margin.pdf", img_m, page_w=page_w, page_h=page_h, hidden_words=lines_m[0])
    dst_m = tmp_path / "margin_out.pdf"
    rep_m = clone_edit.edit_printed(
        str(src_m), str(dst_m), 1, lines_m[0][0][0], "전환으로 바뀌는 흐름", ocr=False, reflow=True
    )
    assert rep_m.get("status") != "no_room"
    aff_m = pymupdf.Rect(rep_m.get("affected_rect", rep_m["rect"]))
    assert aff_m.x1 <= page_w - clone_edit.PAGE_MARGIN_PT + 1.5
    margin_px = int(round((page_w - clone_edit.PAGE_MARGIN_PT + 2.0) * scale))
    b_m = _raster_rgb(src_m, scale=scale)
    a_m = _raster_rgb(dst_m, scale=scale)
    assert int(np.abs(a_m[:, margin_px:].astype(np.int16) - b_m[:, margin_px:].astype(np.int16)).max()) == 0

    # 3) Dark-to-white horizontal gradient: white ink must stop before bright white region!
    xx = np.linspace(0.0, 1.0, im_w, dtype=np.float32)
    grad = np.broadcast_to((10.0 + 242.0 * xx)[None, :, None], (im_h, im_w, 3)).astype(np.uint8)
    img_g, lines_g = _draw_words_on_bg(
        grad,
        [(90, 220, ["전환"], 48, (250, 250, 250), 1)],
        scale=scale,
    )
    src_g = _make_scan_pdf(tmp_path / "contrast.pdf", img_g, page_w=page_w, page_h=page_h, hidden_words=lines_g[0])
    dst_g = tmp_path / "contrast_out.pdf"
    rep_g = clone_edit.edit_printed(
        str(src_g), str(dst_g), 1, lines_g[0][0][0], "전환으로 바뀌는 아주 긴 흐름 문장", ocr=False, reflow=False
    )
    assert rep_g.get("status") != "no_room"
    aff_g = pymupdf.Rect(rep_g.get("affected_rect", rep_g["rect"]))
    # Background hits luminance ~200 around x = 0.78 * page_w (~420 pt): text must stop well before white!
    assert aff_g.x1 < page_w * 0.78


# ---------------------------------------------------------------------------
# 4. End-to-end session.apply + scan_stencil.paint_stencil + patent guardrails
# ---------------------------------------------------------------------------

def test_session_apply_scan_stencil_fidelity_and_patent_guardrails(tmp_path: Path):
    """`session.apply` + `acceptance.scan_stencil.paint_stencil` pass strict fidelity on both
    last-word and mid-line dark-panel long edits while honoring all patent guardrails."""
    scale = 3.0
    page_w, page_h = 600.0, 180.0
    bg = _make_bg("dark_flat", int(page_w * scale), int(page_h * scale))
    retained = {word: (word, []) for word in ("전환", "사고")}
    img, lines = _draw_words_on_bg(
        bg,
        [
            (90, 190, ["개인정보", "대응체계", "전환"], 54, (248, 248, 248), 1),
            (90, 305, ["사고", "이후에서", "예방으로"], 54, (248, 248, 248), 1),
        ],
        scale=scale, record_prefix=retained,
    )
    src = _make_scan_pdf(
        tmp_path / "session_dark.pdf",
        img,
        page_w=page_w,
        page_h=page_h,
        hidden_words=lines[0] + lines[1],
    )

    # Test BOTH last-word expansion and mid-line push through `session.apply` + `scan_stencil.paint_stencil`.
    scenarios = [
        (lines[0][-1][0], lines[0][-1][1], "전환으로 바뀌는 흐름", 0),
        (lines[1][0][0], lines[1][0][1], "사고와 예방으로", 2),
    ]
    for idx, (rect, orig_w, new_w, min_shifted) in enumerate(scenarios):
        dst = tmp_path / f"session_out_{idx}.pdf"
        op = session.TextEdit(1, list(rect), new_w, "edit_printed", None, "word")
        events = session.apply(str(src), str(dst), [op])
        ev = events[0]
        assert ev.get("status") != "no_room"
        assert ev.get("scale_x") == 1.0 and ev.get("size_scale") == 1.0
        if min_shifted > 0:
            assert ev.get("clusters_shifted", 0) >= min_shifted

        # Patent guardrails: incremental byte-prefix, XMP provenance log, no Type3, no fontTools in clone_edit.
        assert dst.read_bytes().startswith(src.read_bytes())
        assert "fontTools" not in sys.modules or "fontTools" not in clone_edit.__dict__
        with pymupdf.open(str(src)) as d_b, pymupdf.open(str(dst)) as d_a:
            assert "edit-printed" in (d_a.get_xml_metadata() or "")
            assert all(f[1] != "Type3" for f in d_a[0].get_fonts(full=True))
            out_words = _find_output_word_boxes(d_a[0], new_w)
            stats, errs = _compare_retained_fixture(
                d_b[0],
                d_a[0],
                rect,
                out_words,
                fixture=retained[orig_w][1][0], scan=True,
                original_text=orig_w,
                scan_edit={"rect": list(rect), "value": new_w, "layer_rect": None},
                reference_words=[],
            )
            assert errs == [], f"session scenario {idx} failed fidelity: {errs} stats={stats}"
            assert stats["residual_old_px"] == 0
            assert stats.get("mask_source") == "source glyph stencil"
