"""Synthetic scan fixture generator with pre-encoding ground truth (R40, owned by B).

Builds self-contained scanned PDFs in memory (or ``tmp_path``) using only bundled OFL fonts
(``src/pdf_patch/assets/fonts``) and PyMuPDF's built-in Base-14 CFF faces. Never reads
``out/``, ``corpus/`` or any gitignored path.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from pdf_patch import fonts, inspector, overlay

DEFAULT_PAGE_PT: tuple[float, float] = (360.0, 240.0)
DEFAULT_DPI: int = 216  # 3.0 px/pt exact integer scale


@dataclass(frozen=True)
class WordTruth:
    """Ground-truth geometry and pre-encode pixel mask for one printed word."""

    text: str
    line: int
    word_index: int
    bbox_px: tuple[int, int, int, int]              # half-open (x0, y0, x1, y1) in native ink grid
    rect_pt: tuple[float, float, float, float]      # unrotated page space (points)
    mask: np.ndarray                                # bool (y1 - y0, x1 - x0) before encoding
    hidden_origin_pt: tuple[float, float] | None    # baseline origin in page pt when with_ocr=True
    vertical: bool = False


@dataclass(frozen=True)
class ScanFixture:
    """In-memory synthetic scanned PDF plus pre-encoding ground truth."""

    name: str
    encoding: str                                   # "ccitt" | "ccitt_skew2" | "flate_gray" | "jpeg" | "mrc"
    scenario: str                                   # "horizontal" | "vertical_kr" | "struck_word" | "beside_rule"
    with_ocr: bool
    dpi: int
    page_size_pt: tuple[float, float]
    image_shape: tuple[int, int]                    # (H, W) of native ink grid
    lossless: bool
    skew_deg: float
    pdf_bytes: bytes
    words: tuple[WordTruth, ...]
    ink_mask: np.ndarray                            # bool (H, W) union of printed glyph ink before encoding
    foreign_mask: np.ndarray                        # bool (H, W) foreign marks (strike, rules) before encoding
    hidden_origins: tuple[tuple[str, tuple[float, float], tuple[float, float, float, float]], ...]

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.pdf_bytes)
        return path

    def word(self, text: str, *, line: int | None = None) -> WordTruth:
        for w in self.words:
            if w.text == text and (line is None or w.line == line):
                return w
        raise KeyError(f"word {text!r} (line={line}) not found in fixture {self.name!r}")


@lru_cache(maxsize=32)
def _bundled_font_bytes(face: str) -> bytes:
    assets = Path(fonts.__file__).parent / "assets" / "fonts"
    if face in ("helv", "hebo", "tiro", "tibo", "cour", "cobo"):
        return bytes(pymupdf.Font(face).buffer)
    mapping = {
        "nanum_serif": assets / "NanumMyeongjo-Regular.ttf",
        "nanum_sans": assets / "NanumGothic-Regular.ttf",
        "form_latin": assets / "FormLatin.ttf.xz",
        "form_serif_kr": assets / "FormSerifKR.ttf.xz",
        "form_sans_kr": assets / "FormSansKR.ttf.xz",
    }
    path = mapping[face]
    src = fonts._source(str(path))
    if isinstance(src, io.BytesIO):
        return src.getvalue()
    return Path(src).read_bytes()


def load_stock_pil_font(face: str, size_px: int) -> ImageFont.FreeTypeFont:
    """Load a bundled or Base-14 face deterministically without touching host OS fonts."""
    return ImageFont.truetype(io.BytesIO(_bundled_font_bytes(face)), max(8, int(size_px)))


def _draw_horizontal_words(
    w_px: int,
    h_px: int,
    lines_spec: list[tuple[int, int, int, list[str], ImageFont.FreeTypeFont]],
) -> list[tuple[str, int, int, np.ndarray]]:
    """Return ``(text, line_idx, word_idx, full_word_alpha_u8)`` for horizontal lines."""
    items: list[tuple[str, int, int, np.ndarray]] = []
    for line_idx, x_start, y_base, tokens, fnt in lines_spec:
        cur_x = float(x_start)
        sp_w = max(21.0, float(getattr(fnt, "size", 24)) * 0.56, float(fnt.getlength(" ")) * 1.8)
        for word_idx, tok in enumerate(tokens):
            canvas = Image.new("L", (w_px, h_px), 0)
            ImageDraw.Draw(canvas).text((int(round(cur_x)), y_base), tok, font=fnt, fill=255, anchor="ls")
            arr = np.asarray(canvas, dtype=np.uint8)
            xs = np.flatnonzero((arr > 24).any(axis=0))
            adv = float(xs[-1] - int(round(cur_x)) + 1) if xs.size else float(fnt.getlength(tok))
            cur_x += adv + sp_w
            items.append((tok, line_idx, word_idx, arr))
    return items


def _draw_vertical_kr_words(
    w_px: int,
    h_px: int,
    cols_spec: list[tuple[int, int, list[tuple[int, str]], ImageFont.FreeTypeFont, int]],
) -> list[tuple[str, int, int, np.ndarray]]:
    """Return ``(text, col_idx, word_idx, full_word_alpha_u8)`` for upright vertical Hangul columns."""
    items: list[tuple[str, int, int, np.ndarray]] = []
    for col_idx, x_center, words_in_col, fnt, cell_pitch_px in cols_spec:
        for word_idx, (y_top, tok) in enumerate(words_in_col):
            canvas = Image.new("L", (w_px, h_px), 0)
            draw = ImageDraw.Draw(canvas)
            for char_i, ch in enumerate(tok):
                cy = y_top + char_i * cell_pitch_px + cell_pitch_px // 2
                draw.text((x_center, cy), ch, font=fnt, fill=255, anchor="mm")
            items.append((tok, col_idx, word_idx, np.asarray(canvas, dtype=np.uint8)))
    return items


def _encode_single_xobject(doc: pymupdf.Document, im: Image.Image, encoding: str, *, jpeg_quality: int = 88) -> int:
    w, h = im.size
    head = f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h}"
    if encoding in ("ccitt", "ccitt_skew2"):
        # PIL mode '1' TIFF G4 writes white runs for 255 and black runs for 0; invert so PDF BlackIs1=false decodes ink=0, paper=255.
        inv = im.convert("L").point(lambda v: 255 if v < 128 else 0).convert("1")
        tb = io.BytesIO()
        inv.save(tb, "TIFF", compression="group4", tiffinfo={278: h})
        tiff_im = Image.open(io.BytesIO(tb.getvalue()))
        off, cnt = tiff_im.tag_v2[273][0], tiff_im.tag_v2[279][0]
        return overlay.new_stream_object(
            doc,
            f"{head} /ColorSpace /DeviceGray /BitsPerComponent 1 >>",
            tb.getvalue()[off : off + cnt],
            filter="/CCITTFaxDecode",
            decode_parms=f"<< /K -1 /Columns {w} /Rows {h} >>",
        )
    if encoding == "flate_gray":
        gray = np.ascontiguousarray(np.asarray(im.convert("L"), dtype=np.uint8))
        return overlay.new_stream_object(
            doc,
            f"{head} /ColorSpace /DeviceGray /BitsPerComponent 8 >>",
            gray.tobytes(),
            compress=True,
        )
    if encoding == "jpeg":
        rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=jpeg_quality, subsampling=0)
        return overlay.new_stream_object(
            doc,
            f"{head} /ColorSpace /DeviceRGB /BitsPerComponent 8 >>",
            buf.getvalue(),
            filter="/DCTDecode",
        )
    raise ValueError(f"unsupported single-image encoding: {encoding!r}")


def _place_mrc_three_layer(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    mask_ink: np.ndarray,
    *,
    page_w: float,
    page_h: float,
    seed: int,
) -> None:
    """Place a 3-layer MRC scan (half-res RGB bg + half-res RGB fg masked by full-res 1-bit ImageMask)."""
    mh, mw = mask_ink.shape
    bh, bw = max(1, mh // 2), max(1, mw // 2)
    fh, fw = bh, bw

    rng = np.random.default_rng(seed)
    bg = np.clip(
        np.array([244.0, 239.0, 226.0], dtype=np.float32) + rng.normal(0.0, 1.0, (bh, bw, 3)),
        0,
        255,
    ).astype(np.uint8)

    # Foreground carries dark navy-charcoal ink under the original strokes (dilated by 2 coarse px)
    # and a contrasting pale rose-grey outside, so an un-synced foreground move is visibly exposed.
    fg = np.full((fh, fw, 3), (196, 174, 180), dtype=np.uint8)
    iy, ix = np.nonzero(mask_ink)
    if iy.size > 0:
        cy = np.clip(iy // 2, 0, fh - 1)
        cx = np.clip(ix // 2, 0, fw - 1)
        fg_cov = np.zeros((fh, fw), dtype=bool)
        fg_cov[cy, cx] = True
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                sy = np.clip(cy + dy, 0, fh - 1)
                sx = np.clip(cx + dx, 0, fw - 1)
                fg_cov[sy, sx] = True
        fg[fg_cov] = (34, 38, 78)

    # /ImageMask with /Decode [0 1]: 0 bit paints ink, 1 bit is transparent.
    packed_mask = np.packbits((~mask_ink).astype(np.uint8), axis=1).tobytes()
    bg_xref = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width {bw} /Height {bh} "
        "/ColorSpace /DeviceRGB /BitsPerComponent 8 >>",
        np.ascontiguousarray(bg).tobytes(),
        compress=True,
    )
    mask_xref = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width {mw} /Height {mh} "
        "/ImageMask true /BitsPerComponent 1 /Decode [0 1] >>",
        packed_mask,
        compress=True,
    )
    fg_xref = overlay.new_stream_object(
        doc,
        f"<< /Type /XObject /Subtype /Image /Width {fw} /Height {fh} "
        f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Mask {mask_xref} 0 R >>",
        np.ascontiguousarray(fg).tobytes(),
        compress=True,
    )
    mat = pymupdf.Matrix(page_w, 0, 0, page_h, 0, 0)
    overlay.place_image(doc, page, bg_xref, mat)
    overlay.place_image(doc, page, fg_xref, mat)


def _insert_vertical_hidden_word(page: pymupdf.Page, rect: pymupdf.Rect, text: str) -> tuple[float, float]:
    """Insert upright stacked hidden Hangul characters for a vertical column word."""
    face = fonts.subset_font("korea", text)
    n = max(1, len(text))
    cell_h = rect.height / n
    fs = max(4.0, min(rect.width, cell_h) * 0.88)
    tw = pymupdf.TextWriter(page.rect)
    first_origin: tuple[float, float] | None = None
    for idx, ch in enumerate(text):
        ch_w = face.text_length(ch, fontsize=fs) or fs
        ox = rect.x0 + 0.5 * (rect.width - ch_w)
        oy = rect.y0 + (idx + 0.82) * cell_h
        if first_origin is None:
            first_origin = (float(ox), float(oy))
        tw.append((ox, oy), ch, font=face, fontsize=fs)
    overlay._materialize_page_resources(page)
    page.wrap_contents()
    tw.write_text(page, render_mode=3)
    return first_origin or (float(rect.x0), float(rect.y1))


def build_scan_fixture(
    encoding: str = "ccitt",
    *,
    scenario: str = "horizontal",
    with_ocr: bool = False,
    face: str | None = None,
    dpi: int = DEFAULT_DPI,
    page_size_pt: tuple[float, float] = DEFAULT_PAGE_PT,
    seed: int = 401,
) -> ScanFixture:
    """Generate one synthetic scan PDF and its pre-encoding ground-truth masks in memory."""
    if encoding not in ("ccitt", "ccitt_skew2", "flate_gray", "jpeg", "mrc"):
        raise ValueError(f"unknown encoding: {encoding!r}")
    if scenario not in ("horizontal", "vertical_kr", "struck_word", "beside_rule"):
        raise ValueError(f"unknown scenario: {scenario!r}")

    page_w, page_h = float(page_size_pt[0]), float(page_size_pt[1])
    scale = dpi / 72.0
    w_px = int(round(page_w * scale))
    h_px = int(round(page_h * scale))
    skew_deg = 2.0 if encoding == "ccitt_skew2" else 0.0
    lossless = encoding != "jpeg"

    foreign_im = Image.new("L", (w_px, h_px), 0)
    fdraw = ImageDraw.Draw(foreign_im)
    is_vertical = scenario == "vertical_kr"

    if scenario == "horizontal":
        chosen_face = face or ("tiro" if encoding in ("ccitt", "mrc") else "helv")
        fnt = load_stock_pil_font(chosen_face, int(round(13.0 * scale)))
        raw_words = _draw_horizontal_words(
            w_px,
            h_px,
            [
                (0, int(round(34 * scale)), int(round(82 * scale)), ["Group,", "formed", "2024", "in", "Seoul"], fnt),
                (1, int(round(34 * scale)), int(round(154 * scale)), ["Report", "number", "1420", "approved"], fnt),
            ],
        )
    elif scenario == "vertical_kr":
        chosen_face = face or "nanum_serif"
        fnt = load_stock_pil_font(chosen_face, int(round(13.0 * scale)))
        pitch = int(round(15.5 * scale))
        raw_words = _draw_vertical_kr_words(
            w_px,
            h_px,
            [
                (
                    0,
                    int(round(268 * scale)),
                    [(int(round(28 * scale)), "대한민"), (int(round(118 * scale)), "국헌법")],
                    fnt,
                    pitch,
                ),
                (
                    1,
                    int(round(176 * scale)),
                    [(int(round(28 * scale)), "국민의"), (int(round(118 * scale)), "권리장")],
                    fnt,
                    pitch,
                ),
            ],
        )
    elif scenario == "struck_word":
        chosen_face = face or "helv"
        fnt = load_stock_pil_font(chosen_face, int(round(13.5 * scale)))
        raw_words = _draw_horizontal_words(
            w_px,
            h_px,
            [
                (0, int(round(36 * scale)), int(round(84 * scale)), ["Order", "2024", "cancelled"], fnt),
                (1, int(round(36 * scale)), int(round(156 * scale)), ["Batch", "4202", "confirmed"], fnt),
            ],
        )
        # Continuous straight diagonal strike crossing the target word "2024".
        target_alpha = raw_words[1][3]
        ys, xs = np.nonzero(target_alpha > 96)
        sx0 = max(4, int(xs.min()) - int(round(3.2 * scale)))
        sx1 = min(w_px - 5, int(xs.max()) + int(round(3.2 * scale)))
        sy0 = int(ys.max()) - int(round(1.5 * scale))
        sy1 = int(ys.min()) + int(round(1.5 * scale))
        fdraw.line([(sx0, sy0), (sx1, sy1)], fill=255, width=max(2, int(round(0.85 * scale))))
    else:  # scenario == "beside_rule"
        chosen_face = face or "nanum_sans"
        fnt = load_stock_pil_font(chosen_face, int(round(12.5 * scale)))
        raw_words = _draw_horizontal_words(
            w_px,
            h_px,
            [
                (0, int(round(132 * scale)), int(round(84 * scale)), ["2024", "건수"], fnt),
                (1, int(round(132 * scale)), int(round(150 * scale)), ["4202", "합계"], fnt),
            ],
        )
        # Table cell rules immediately beside and above/below the printed entries.
        rx_left = int(round(42 * scale))
        rx_mid = int(round(124 * scale))
        rx_right = int(round(318 * scale))
        ry_top = int(round(48 * scale))
        ry_mid = int(round(112 * scale))
        ry_bot = int(round(176 * scale))
        rw = max(2, int(round(1.0 * scale)))
        for ry in (ry_top, ry_mid, ry_bot):
            fdraw.line([(rx_left, ry), (rx_right, ry)], fill=255, width=rw)
        for rx in (rx_left, rx_mid, rx_right):
            fdraw.line([(rx, ry_top), (rx, ry_bot)], fill=255, width=rw)

    if skew_deg:
        foreign_im = foreign_im.rotate(skew_deg, resample=Image.Resampling.BILINEAR, fillcolor=0)
        rotated_words = []
        for tok, line_i, word_i, arr in raw_words:
            rot_im = Image.fromarray(arr, mode="L").rotate(
                skew_deg, resample=Image.Resampling.BILINEAR, fillcolor=0
            )
            rotated_words.append((tok, line_i, word_i, np.asarray(rot_im, dtype=np.uint8)))
        raw_words = rotated_words

    ink_alpha = np.zeros((h_px, w_px), dtype=np.uint8)
    words_truth: list[WordTruth] = []
    hidden_origins: list[tuple[str, tuple[float, float], tuple[float, float, float, float]]] = []
    inv_scale = 1.0 / scale

    for tok, line_i, word_i, arr in raw_words:
        ink_alpha = np.maximum(ink_alpha, arr)
        wmask_full = arr >= 112
        ys, xs = np.nonzero(wmask_full)
        assert ys.size > 0, f"empty rendered glyph mask for {tok!r}"
        bx0, by0 = int(xs.min()), int(ys.min())
        bx1, by1 = int(xs.max()) + 1, int(ys.max()) + 1
        rect_pt = (
            round(bx0 * inv_scale, 4),
            round(by0 * inv_scale, 4),
            round(bx1 * inv_scale, 4),
            round(by1 * inv_scale, 4),
        )
        origin_pt: tuple[float, float] | None = None
        if with_ocr:
            if is_vertical:
                origin_pt = (rect_pt[0], round(rect_pt[1] + 0.82 * (rect_pt[3] - rect_pt[1]) / max(1, len(tok)), 4))
            else:
                origin_pt = (rect_pt[0], round(rect_pt[3] - (rect_pt[3] - rect_pt[1]) * 0.18, 4))
            hidden_origins.append((tok, origin_pt, rect_pt))
        words_truth.append(
            WordTruth(
                text=tok,
                line=line_i,
                word_index=word_i,
                bbox_px=(bx0, by0, bx1, by1),
                rect_pt=rect_pt,
                mask=wmask_full[by0:by1, bx0:bx1].copy(),
                hidden_origin_pt=origin_pt,
                vertical=is_vertical,
            )
        )

    foreign_alpha = np.asarray(foreign_im, dtype=np.uint8)
    ink_mask = ink_alpha >= 112
    foreign_mask = foreign_alpha >= 112

    rng = np.random.default_rng(seed)
    with pymupdf.open() as doc:
        page = doc.new_page(width=page_w, height=page_h)
        if encoding == "mrc":
            _place_mrc_three_layer(doc, page, ink_mask | foreign_mask, page_w=page_w, page_h=page_h, seed=seed)
        elif encoding in ("ccitt", "ccitt_skew2"):
            bw = np.where(ink_mask | foreign_mask, 0, 255).astype(np.uint8)
            xref = _encode_single_xobject(doc, Image.fromarray(bw, mode="L"), encoding)
            overlay.place_image(doc, page, xref, pymupdf.Matrix(page_w, 0, 0, page_h, 0, 0))
        elif encoding == "flate_gray":
            comb = np.maximum(ink_alpha, (foreign_alpha.astype(np.float32) * 0.78).astype(np.uint8))
            blurred = np.asarray(
                Image.fromarray(comb, mode="L").filter(ImageFilter.GaussianBlur(0.45)),
                dtype=np.float32,
            ) / 255.0
            paper = 244.0 + rng.normal(0.0, 0.8, (h_px, w_px)).astype(np.float32)
            gray = np.clip(paper * (1.0 - blurred) + 24.0 * blurred, 0, 255).astype(np.uint8)
            xref = _encode_single_xobject(doc, Image.fromarray(gray, mode="L"), encoding)
            overlay.place_image(doc, page, xref, pymupdf.Matrix(page_w, 0, 0, page_h, 0, 0))
        else:  # encoding == "jpeg"
            comb_ink = ink_alpha.astype(np.float32) / 255.0
            comb_for = foreign_alpha.astype(np.float32) / 255.0
            paper_rgb = np.array([246.0, 244.0, 238.0], dtype=np.float32)[None, None, :]
            ink_rgb = np.array([28.0, 30.0, 38.0], dtype=np.float32)[None, None, :]
            for_rgb = np.array([72.0, 36.0, 36.0], dtype=np.float32)[None, None, :]
            a_tot = np.clip(comb_ink + comb_for, 0.0, 1.0)[..., None]
            fg_mix = np.where(comb_for[..., None] > comb_ink[..., None], for_rgb, ink_rgb)
            rgb = paper_rgb * (1.0 - a_tot) + fg_mix * a_tot + rng.normal(0.0, 0.8, (h_px, w_px, 3))
            rgb_u8 = np.clip(rgb, 0, 255).astype(np.uint8)
            xref = _encode_single_xobject(doc, Image.fromarray(rgb_u8, mode="RGB"), encoding)
            overlay.place_image(doc, page, xref, pymupdf.Matrix(page_w, 0, 0, page_h, 0, 0))

        if with_ocr:
            actual_origins: list[tuple[str, tuple[float, float], tuple[float, float, float, float]]] = []
            updated_words: list[WordTruth] = []
            for wt in words_truth:
                r_pt = pymupdf.Rect(wt.rect_pt)
                if wt.vertical:
                    org = _insert_vertical_hidden_word(page, r_pt, wt.text)
                else:
                    overlay.insert_hidden_text(page, r_pt, wt.text)
                    org = wt.hidden_origin_pt or (wt.rect_pt[0], wt.rect_pt[3])
                actual_origins.append((wt.text, org, wt.rect_pt))
                updated_words.append(
                    WordTruth(
                        text=wt.text,
                        line=wt.line,
                        word_index=wt.word_index,
                        bbox_px=wt.bbox_px,
                        rect_pt=wt.rect_pt,
                        mask=wt.mask,
                        hidden_origin_pt=org,
                        vertical=wt.vertical,
                    )
                )
            words_truth = updated_words
            hidden_origins = actual_origins

        # Verify routing agrees with with_ocr before emitting bytes.
        route = inspector.classify_region(doc, page, page.rect).route
        expected_route = inspector.SCAN_WITH_TEXT_LAYER if with_ocr else inspector.SCAN_IMAGE_ONLY
        assert route == expected_route, f"fixture route {route!r} != {expected_route!r}"
        pdf_bytes = doc.tobytes(garbage=3, deflate=True)

    name = f"{scenario}_{encoding}_{'ocr' if with_ocr else 'img'}"
    return ScanFixture(
        name=name,
        encoding=encoding,
        scenario=scenario,
        with_ocr=with_ocr,
        dpi=dpi,
        page_size_pt=(page_w, page_h),
        image_shape=(h_px, w_px),
        lossless=lossless,
        skew_deg=skew_deg,
        pdf_bytes=pdf_bytes,
        words=tuple(words_truth),
        ink_mask=ink_mask,
        foreign_mask=foreign_mask,
        hidden_origins=tuple(hidden_origins),
    )


FIXTURE_MATRIX_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ccitt_horizontal", "ccitt", "horizontal"),
    ("ccitt_skew2_horizontal", "ccitt_skew2", "horizontal"),
    ("flate_gray_horizontal", "flate_gray", "horizontal"),
    ("jpeg_horizontal", "jpeg", "horizontal"),
    ("mrc_horizontal", "mrc", "horizontal"),
    ("ccitt_vertical_kr", "ccitt", "vertical_kr"),
    ("flate_struck_word", "flate_gray", "struck_word"),
    ("ccitt_beside_rule", "ccitt", "beside_rule"),
)
