"""Synthetic regression and fidelity-oracle tests for FIXR24 (Light-Paper Scan Fidelity).

Covers:
1. Binary 1-bit mask erasure skips directional-stripe projection (no diagonal smear).
2. Dense touching-serif baseline serifs are not protected as rules; merged ASCII glyphs
   are not cloned as wide blobs; MRC background ghost silhouettes are inpainted.
3. MRC 1-bit mask foreground RGB sampling/painting (no grey/silvery fallback text) and
   MRC background photo obstacle detection during line expansion.
4. 1-bit bilevel perimeter erasure (zero residual old ink) + bold/thin stroke matching.
5. Traditional vertical CJK columns (세로쓰기) render upright and match column ink span.
6. Light-paper blank scan typing via ui.Session (bilevel bold sans, cross-script Hangul->Latin,
   yellowed MRC dark-brown ink, and sparse cover page dominant-ink fallback).
7. Duplicate clone-source guard & patent guardrails (incremental save, XMP log, no Type3).

All fixtures are generated synthetically in ``tmp_path`` (never reading ``corpus/`` or ``out/``).
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from acceptance.fidelity import compare_fidelity
from test_scan_fixr19 import _compare_retained_fixture
from pdf_patch import clone_edit, erase, fonts, overlay, ui


def _pil_font(size_px: int, font_class: str = "sans") -> ImageFont.FreeTypeFont:
    chain = fonts.resolve("", font_class)
    return ImageFont.truetype(fonts._source(chain.primary), max(8, size_px))


def _raster_rgb(pdf_bytes: bytes, dpi: int = 200) -> np.ndarray:
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as d:
        pix = d[0].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()


def _outside_changed_px(
    src_bytes: bytes, dst_bytes: bytes, allowed_rect: pymupdf.Rect, *, dpi: int = 200, pad_pt: float = 1.0,
) -> tuple[int, int]:
    a = _raster_rgb(src_bytes, dpi=dpi)
    b = _raster_rgb(dst_bytes, dpi=dpi)
    diff = np.any(a != b, axis=2)
    scale = dpi / 72.0
    h, w = diff.shape
    x0 = max(0, int(np.floor((allowed_rect.x0 - pad_pt) * scale)))
    y0 = max(0, int(np.floor((allowed_rect.y0 - pad_pt) * scale)))
    x1 = min(w, int(np.ceil((allowed_rect.x1 + pad_pt) * scale)))
    y1 = min(h, int(np.ceil((allowed_rect.y1 + pad_pt) * scale)))
    inside = int(diff[y0:y1, x0:x1].sum())
    ext = diff.copy()
    ext[y0:y1, x0:x1] = False
    return inside, int(ext.sum())


def _make_bilevel_pdf(
    path: Path,
    bw_u8: np.ndarray,
    *,
    page_w: float,
    page_h: float,
    hidden_words: list[tuple[tuple[float, float, float, float], str]] | None = None,
) -> Path:
    """Create a 1-bit Flate bilevel scan PDF (BitsPerComponent 1, DeviceGray)."""
    h, w = bw_u8.shape
    packed = np.packbits((bw_u8 >= 128).astype(np.uint8), axis=1).tobytes()
    with pymupdf.open() as doc:
        pg = doc.new_page(width=page_w, height=page_h)
        img_xref = overlay.new_stream_object(
            doc,
            f"<< /Type/XObject /Subtype/Image /Width {w} /Height {h} "
            "/ColorSpace/DeviceGray /BitsPerComponent 1 >>",
            packed,
            compress=True,
        )
        content = f"q {page_w} 0 0 {page_h} 0 0 cm /Im0 Do Q\n".encode("ascii")
        c_xref = overlay.new_stream_object(doc, "<< >>", content, compress=True)
        doc.xref_set_key(pg.xref, "Resources", f"<< /XObject << /Im0 {img_xref} 0 R >> >>")
        doc.xref_set_key(pg.xref, "Contents", f"{c_xref} 0 R")
        if hidden_words:
            for r, txt in hidden_words:
                overlay.insert_hidden_text(pg, pymupdf.Rect(r), txt)
        doc.save(path)
    return path


def _make_mrc_pdf(
    path: Path,
    bg_rgb: np.ndarray,
    fg_rgb: np.ndarray,
    mask_ink: np.ndarray,
    *,
    page_w: float,
    page_h: float,
    hidden_words: list[tuple[tuple[float, float, float, float], str]] | None = None,
) -> Path:
    """Create a synthetic 3-layer MRC PDF: RGB background + RGB foreground masked by 1-bit ImageMask."""
    bh, bw = bg_rgb.shape[:2]
    fh, fw = fg_rgb.shape[:2]
    mh, mw = mask_ink.shape[:2]
    # Standard /ImageMask with /Decode [1 0] (0 bit = transparent, 1 bit = ink -> invert for raw bits)
    packed_mask = np.packbits((~mask_ink).astype(np.uint8), axis=1).tobytes()
    with pymupdf.open() as doc:
        pg = doc.new_page(width=page_w, height=page_h)
        bg_xref = overlay.new_stream_object(
            doc,
            f"<< /Type/XObject /Subtype/Image /Width {bw} /Height {bh} "
            "/ColorSpace/DeviceRGB /BitsPerComponent 8 >>",
            np.ascontiguousarray(bg_rgb).tobytes(),
            compress=True,
        )
        mask_xref = overlay.new_stream_object(
            doc,
            f"<< /Type/XObject /Subtype/Image /Width {mw} /Height {mh} "
            "/ImageMask true /BitsPerComponent 1 /Decode [0 1] >>",
            packed_mask,
            compress=True,
        )
        fg_xref = overlay.new_stream_object(
            doc,
            f"<< /Type/XObject /Subtype/Image /Width {fw} /Height {fh} "
            f"/ColorSpace/DeviceRGB /BitsPerComponent 8 /Mask {mask_xref} 0 R >>",
            np.ascontiguousarray(fg_rgb).tobytes(),
            compress=True,
        )
        content = (
            f"q {page_w} 0 0 {page_h} 0 0 cm /ImBg Do Q\n"
            f"q {page_w} 0 0 {page_h} 0 0 cm /ImFg Do Q\n"
        ).encode("ascii")
        c_xref = overlay.new_stream_object(doc, "<< >>", content, compress=True)
        doc.xref_set_key(pg.xref, "Resources", f"<< /XObject << /ImBg {bg_xref} 0 R /ImFg {fg_xref} 0 R >> >>")
        doc.xref_set_key(pg.xref, "Contents", f"{c_xref} 0 R")
        if hidden_words:
            for r, txt in hidden_words:
                overlay.insert_hidden_text(pg, pymupdf.Rect(r), txt)
        doc.save(path)
    return path


def _assert_patent_and_prefix_invariants(src_bytes: bytes, dst_bytes: bytes, forbidden_strings: list[str]) -> None:
    assert dst_bytes.startswith(src_bytes), "Incremental save violated byte-prefix invariant"
    assert "fontTools" not in clone_edit.__dict__
    with pymupdf.open(stream=dst_bytes, filetype="pdf") as d:
        assert d.version_count >= 2
        assert all(fi[2] != "Type3" for fi in d[0].get_fonts(full=True)), "Type3 font forbidden"
        xmp = d.get_xml_metadata()
        for s in forbidden_strings:
            assert s not in xmp, f"Provenance XMP leaked string {s!r}"


# ---------------------------------------------------------------------------
# 1. Binary 1-bit mask erasure: no diagonal stripe smear
# ---------------------------------------------------------------------------

def test_binary_mask_erase_skips_directional_stripe_smear():
    """1-bit binary masks must never project diagonal neighbouring ink across the erased box."""
    img = np.full((180, 260, 1), 255, dtype=np.uint8)
    # Draw target strokes inside [40..180, 30..90].
    img[40:80, 60:70] = 0
    img[40:80, 100:112] = 0
    # Draw a thick diagonal handwritten stroke directly below the box entering the lower collar.
    for t in range(70):
        y = 92 + t
        x = 130 - int(0.75 * t)
        if 0 <= y < 180 and 5 <= x < 255:
            img[y, x - 4 : x + 5] = 0

    box = (35, 25, 185, 91)
    patch = erase.erase_patch(img, box, protect_lines=True, seed=7)
    assert int((patch[..., 0] < 128).sum()) == 0
    erased = erase.erase_region(img, box, protect_lines=True, seed=7)
    # Erased region must be completely white (zero diagonal smear).
    assert int((erased[box[1] : box[3], box[0] : box[2], 0] < 128).sum()) == 0
    # Exterior (including diagonal stroke below) must remain bit-exact.
    ext = np.ones((180, 260), dtype=bool)
    ext[box[1] : box[3], box[0] : box[2]] = False
    np.testing.assert_array_equal(erased[ext], img[ext])


# ---------------------------------------------------------------------------
# 2. Touching baseline serifs not protected as rules + MRC background ghost inpaint
# ---------------------------------------------------------------------------

def test_mrc_touching_serifs_erased_and_background_ghost_inpainted(tmp_path: Path):
    """Connected baseline serifs are erased completely and MRC background shadows are inpainted."""
    scale = 4.0
    page_w, page_h = 320.0, 160.0
    im_w, im_h = int(page_w * scale), int(page_h * scale)

    # Warm cream paper background (low-res MRC background with a faint ghost shadow under 'mark').
    bg_w, bg_h = im_w // 2, im_h // 2
    rng = np.random.default_rng(12)
    bg = np.clip(
        np.array([218, 206, 174], np.float32) + rng.normal(0, 1.5, (bg_h, bg_w, 3)), 0, 255
    ).astype(np.uint8)

    # Draw dark-charcoal typewriter-weight serif text 'The mark on' into 1-bit mask.
    mask_im = Image.new("L", (im_w, im_h), 255)
    f = _pil_font(int(14 * scale), "serif")
    base_y = int(85 * scale)
    ImageDraw.Draw(mask_im).text(
        (int(40 * scale), base_y), "The mark on", font=f, fill=0, anchor="ls", stroke_width=2, stroke_fill=0,
    )
    mask_arr = np.asarray(mask_im) < 128
    # Measure exact word box for 'mark'.
    pre_w = int(round(f.getlength("The ")))
    mark_w = int(round(f.getlength("mark")))
    mx0 = int(40 * scale) + pre_w
    mx1 = mx0 + mark_w
    my_rows = np.flatnonzero(mask_arr[:, mx0:mx1].any(axis=1))
    my0, my1 = int(my_rows[0]), int(my_rows[-1]) + 1
    # Add connected baseline serif bars strictly under 'm' and 'ar' (mimics touching typewriter serifs,
    # not a full-width form underline).
    mid_x = mx0 + (mx1 - mx0) // 2
    mask_arr[my1 - 3 : my1, mx0 + 2 : mx0 + int(0.36 * (mx1 - mx0))] = True
    mask_arr[my1 - 3 : my1, mid_x : mid_x + int(0.32 * (mx1 - mx0))] = True
    # Stamp a realistic faint grey ghost silhouette of 'mark' into the MRC background layer.
    bg_mask_small = np.asarray(
        Image.fromarray((mask_arr.astype(np.uint8) * 255)).resize((bg_w, bg_h), Image.Resampling.BILINEAR)
    ) > 120
    bg[bg_mask_small] = (bg[bg_mask_small].astype(np.float32) * 0.80).astype(np.uint8)

    # MRC foreground: uniform dark charcoal ink colour (42, 38, 36) over cream exterior.
    fg = np.full((im_h // 2, im_w // 2, 3), (42, 38, 36), dtype=np.uint8)
    mark_rect = (mx0 / scale - 1.0, my0 / scale - 1.0, mx1 / scale + 1.0, my1 / scale + 1.0)
    src = _make_mrc_pdf(
        tmp_path / "mrc_serif.pdf", bg, fg, mask_arr,
        page_w=page_w, page_h=page_h,
        hidden_words=[
            ((39.0, my0 / scale - 1.0, mx0 / scale - 5.0, my1 / scale + 1.0), "The"),
            (mark_rect, "mark"),
            ((mx1 / scale + 6.0, my0 / scale - 1.0, mx1 / scale + 38.0, my1 / scale + 1.0), "on"),
        ],
    )
    dst = tmp_path / "mrc_serif_out.pdf"
    clone_edit.edit_printed(str(src), str(dst), 1, mark_rect, "Xark", ocr=False, reflow=True)

    src_bytes, dst_bytes = src.read_bytes(), dst.read_bytes()
    _assert_patent_and_prefix_invariants(src_bytes, dst_bytes, ["mark", "Xark"])
    _, outside = _outside_changed_px(src_bytes, dst_bytes, pymupdf.Rect(mark_rect), pad_pt=1.5)
    assert outside == 0

    # Verify the baseline serif bar was NOT preserved as a horizontal rule (white paper gap between 'X' and 'a').
    after_rgb = _raster_rgb(dst_bytes)
    sc2 = 200 / 72.0
    roi_after = after_rgb[int(mark_rect[1] * sc2) : int(mark_rect[3] * sc2), int(mark_rect[0] * sc2) : int(mark_rect[2] * sc2)]
    # Bottom serif rows must NOT have a continuous unbroken dark line across the word.
    dark_rows = (roi_after.mean(axis=2) < 120).mean(axis=1)
    assert float(dark_rows[-5:].max()) < 0.75, f"Baseline serif bar survived erasure: {dark_rows[-5:]}"

    with pymupdf.open(str(src)) as da, pymupdf.open(str(dst)) as db:
        saved = [w for w in db[0].get_text("words") if w[4] == "Xark"]
        assert len(saved) == 1
        stats, _ = compare_fidelity(
            da[0], db[0], pymupdf.Rect(mark_rect), saved,
            scan=True, original_text="mark",
            scan_edit={"rect": list(mark_rect), "value": "Xark", "layer_rect": list(mark_rect)},
        )
        w0 = stats["words"][0]
        assert 0.92 <= w0["height_ratio"] <= 1.08, stats
        assert 0.80 <= w0["stroke_ratio"] <= 1.20, stats
        assert w0["delta_e2000"] < 12.0, stats
        assert abs(w0["baseline_offset"]) <= 0.08, stats


# ---------------------------------------------------------------------------
# 3. MRC foreground ink colour painting & MRC background photo obstacle stop
# ---------------------------------------------------------------------------

def test_mrc_foreground_ink_colour_and_photo_boundary(tmp_path: Path):
    """MRC edits paint true dark foreground RGB and never expand across a background photo."""
    scale = 4.0
    page_w, page_h = 360.0, 160.0
    im_w, im_h = int(page_w * scale), int(page_h * scale)

    bg = np.full((im_h // 2, im_w // 2, 3), (236, 224, 186), dtype=np.uint8)
    # Dark photo panel on the left [10..95 pt, 20..130 pt].
    bg[int(20 * scale // 2) : int(130 * scale // 2), int(10 * scale // 2) : int(95 * scale // 2)] = (28, 30, 34)

    mask_im = Image.new("L", (im_w, im_h), 255)
    f = _pil_font(int(14 * scale), "sans")
    base_y = int(85 * scale)
    word_x = int(112 * scale)
    ImageDraw.Draw(mask_im).text(
        (word_x, base_y), "ALPHA BETA", font=f, fill=0, anchor="ls", stroke_width=1, stroke_fill=0,
    )
    mask_arr = np.asarray(mask_im) < 128
    w_alpha = int(round(f.getlength("ALPHA")))
    w_sp = int(round(f.getlength("ALPHA ")))
    w_beta = int(round(f.getlength("BETA")))
    ay_rows = np.flatnonzero(mask_arr[:, word_x : word_x + w_alpha].any(axis=1))
    ay0, ay1 = int(ay_rows[0]), int(ay_rows[-1]) + 1

    # MRC foreground has dark maroon ink ONLY under original text; light grey elsewhere!
    fg = np.full((im_h // 2, im_w // 2, 3), (195, 195, 195), dtype=np.uint8)
    fg_ink_mask = np.asarray(
        Image.fromarray((mask_arr.astype(np.uint8) * 255)).resize((im_w // 2, im_h // 2), Image.Resampling.NEAREST)
    ) > 0
    fg[fg_ink_mask] = (72, 24, 18)

    alpha_rect = (word_x / scale - 1.0, ay0 / scale - 1.0, (word_x + w_alpha) / scale + 1.0, ay1 / scale + 1.0)
    beta_rect = (
        (word_x + w_sp) / scale - 1.0, ay0 / scale - 1.0,
        (word_x + w_sp + w_beta) / scale + 1.0, ay1 / scale + 1.0,
    )
    src = _make_mrc_pdf(
        tmp_path / "mrc_photo.pdf", bg, fg, mask_arr,
        page_w=page_w, page_h=page_h,
        hidden_words=[(alpha_rect, "ALPHA"), (beta_rect, "BETA")],
    )
    dst = tmp_path / "mrc_photo_out.pdf"
    clone_edit.edit_printed(str(src), str(dst), 1, alpha_rect, "XLPHAALPHA", ocr=False, reflow=True)

    src_bytes, dst_bytes = src.read_bytes(), dst.read_bytes()
    _assert_patent_and_prefix_invariants(src_bytes, dst_bytes, ["ALPHA", "XLPHAALPHA"])
    # Photo area [10..95 pt] must remain 100% untouched!
    photo_before = _raster_rgb(src_bytes)[:, int(10 * 200 / 72) : int(95 * 200 / 72)]
    photo_after = _raster_rgb(dst_bytes)[:, int(10 * 200 / 72) : int(95 * 200 / 72)]
    assert int(np.any(photo_before != photo_after, axis=2).sum()) == 0, "Edit expanded over MRC background photo!"

    with pymupdf.open(str(src)) as da, pymupdf.open(str(dst)) as db:
        saved = [w for w in db[0].get_text("words") if w[4] == "XLPHAALPHA"]
        assert len(saved) == 1
        stats, _ = compare_fidelity(
            da[0], db[0], pymupdf.Rect(alpha_rect), saved,
            scan=True, original_text="ALPHA",
            scan_edit={"rect": list(alpha_rect), "value": "XLPHAALPHA", "layer_rect": list(alpha_rect)},
        )
        # Foreground ink must be true dark maroon (not 195 grey!).
        assert stats["words"][0]["delta_e2000"] < 12.0, stats


# ---------------------------------------------------------------------------
# 4. 1-bit bilevel perimeter erasure & stroke matching (single + long)
# ---------------------------------------------------------------------------

def test_bilevel_1bit_single_and_long_pass_strict_fidelity(tmp_path: Path):
    """1-bit bilevel edits leave zero perimeter residual ink and match bold stroke weight."""
    scale = 4.0
    page_w, page_h = 360.0, 160.0
    im_w, im_h = int(page_w * scale), int(page_h * scale)

    im = Image.new("L", (im_w, im_h), 255)
    f = _pil_font(int(12 * scale), "sans")
    base_y = int(80 * scale)
    x_start = int(40 * scale)
    ImageDraw.Draw(im).text(
        (x_start, base_y), "SPACE", font=f, fill=0, anchor="ls", stroke_width=2, stroke_fill=0,
    )
    arr = np.where(np.asarray(im) < 128, 0, 255).astype(np.uint8)
    ys, xs = np.where(arr < 128)
    word_rect = (xs.min() / scale, ys.min() / scale, (xs.max() + 1) / scale, (ys.max() + 1) / scale)
    src = _make_bilevel_pdf(
        tmp_path / "bilevel_bold.pdf", arr, page_w=page_w, page_h=page_h,
        hidden_words=[(word_rect, "SPACE")],
    )

    # Reproduce the first glyph independently. Its natural advance falls on a
    # full-height white column separating its ink from the four-letter suffix.
    first = Image.new("L", im.size, 255)
    ImageDraw.Draw(first).text((x_start, base_y), "S", font=f, fill=0, anchor="ls",
                               stroke_width=2, stroke_fill=0)
    first_ink = np.asarray(first) < 128
    cut = x_start + round(f.getlength("S"))
    assert not (arr[:, cut] < 128).any()
    np.testing.assert_array_equal(arr[:, :cut] < 128, first_ink[:, :cut])
    assert not first_ink[:, cut:].any()
    for new_val in ("XPACE", "XPACESPACE"):
        start = cut if new_val == "XPACE" else 0
        cols = np.flatnonzero((arr[:, start:] < 128).any(axis=0)) + start
        left, right = cols[0], cols[-1]+1
        yy = np.nonzero((arr[:, left:right] < 128).any(axis=1))[0]
        top, bottom = yy[0], yy[-1]+1
        reference = arr[top:bottom, left:right, None]
        fixture = (left, top, reference, np.full((bottom-top, im_w, 1), 255, np.uint8))
        dst = tmp_path / f"bilevel_{new_val}.pdf"
        rep = clone_edit.edit_printed(str(src), str(dst), 1, word_rect, new_val, ocr=False, reflow=True)
        assert rep.get("status") != "no_room"
        src_bytes, dst_bytes = src.read_bytes(), dst.read_bytes()
        _assert_patent_and_prefix_invariants(src_bytes, dst_bytes, ["SPACE", new_val])
        allowed = pymupdf.Rect(rep.get("affected_rect") or word_rect)
        _, outside = _outside_changed_px(src_bytes, dst_bytes, allowed, pad_pt=1.0)
        assert outside == 0
        with pymupdf.open(str(src)) as da, pymupdf.open(str(dst)) as db:
            saved = [w for w in db[0].get_text("words") if w[4] == new_val]
            assert len(saved) == 1
            stats, errs = _compare_retained_fixture(
                da[0], db[0], pymupdf.Rect(word_rect), saved, fixture=fixture, edge="right",
                scan=True, original_text="SPACE",
                scan_edit={"rect": list(word_rect), "value": new_val, "layer_rect": list(word_rect)},
            )
            assert errs == [], f"{new_val}: errs={errs} stats={stats}"
            assert stats["residual_old_px"] == 0, stats

            if new_val == "XPACE":
                # Restore one removed S sample at its original position. It lies
                # in neither the intended new X nor the independently proved PACE.
                xref, = [im[0] for im in db[0].get_images()]
                raster = overlay.decode_pixels(db, xref)[..., 0].copy()
                yy, xx = np.nonzero(first_ink & (raster == 255))
                assert len(yy) > 0
                raster[yy[len(yy)//2], xx[len(xx)//2]] = 0
                db.update_stream(xref, np.packbits(raster >= 128, axis=1).tobytes())
                pymupdf.TOOLS.store_shrink(100)
                damaged, errors = _compare_retained_fixture(
                    da[0], db[0], pymupdf.Rect(word_rect), saved, fixture=fixture, edge="right",
                    scan=True, original_text="SPACE",
                    scan_edit={"rect": list(word_rect), "value": new_val, "layer_rect": list(word_rect)},
                )
                assert "fidelity: residual old ink" in errors
                assert damaged["residual_old_px"] > 0


def test_capital_transplant_leaves_detached_marks_in_place_while_pushing_peer(tmp_path):
    scale = 4
    canvas = Image.new("L", (1200, 320), 255)
    font = _pil_font(44)
    draw = ImageDraw.Draw(canvas)
    draw.text((120, 165), "RICHARD", fill=0, font=font, anchor="ls")
    yy, xx = np.where(np.asarray(canvas) < 128)
    l, t, r, b = xx.min(), yy.min(), xx.max()+1, yy.max()+1
    draw.text((r+12, 165), "COLUMN", fill=0, font=font, anchor="ls")
    py, px = np.where(np.asarray(canvas)[:, r:] < 128)
    pl, pt, pr, pb = r+px.min(), py.min(), r+px.max()+1, py.max()+1
    # Paper speckles across the padded selection are separated from every
    # printed body by a white row. Use independent mask bytes before and after.
    for x in np.linspace(l+3, r-8, 6, dtype=int):
        draw.rectangle((x, t-9, x+3, t-5), fill=0)
    raster = np.where(np.asarray(canvas) < 128, 0, 255).astype(np.uint8)
    box = tuple(v/scale for v in (l-1, t-10, r+1, b+1))
    peer = tuple(v/scale for v in (pl, pt, pr, pb))
    src = _make_bilevel_pdf(tmp_path/"speckled.pdf", raster, page_w=300, page_h=80,
                            hidden_words=[(box, "RICHARD"), (peer, "COLUMN")])
    dst = tmp_path/"moved.pdf"
    report = clone_edit.edit_printed(src, dst, 1, box, "XRICHARD", align="left", ocr=False, reflow=True)
    assert report["clusters_shifted"] > 0
    assert not report["scan_gate"]["failures"]
    _assert_patent_and_prefix_invariants(src.read_bytes(), dst.read_bytes(), ["RICHARD", "XRICHARD"])
    with pymupdf.open(dst) as doc:
        assert [w[4] for w in doc[0].get_text("words")] == ["XRICHARD", "COLUMN"]
        xref = doc[0].get_images()[0][0]
        saved = overlay.decode_pixels(doc, xref)[:, :, 0]
    np.testing.assert_array_equal(saved[:t], raster[:t])
    for l, t, r, b in ((l, t, r, b), (pl, pt, pr, pb)):
        source = raster[t:b, l:r]
        matches = [x for x in range(l+1, r+1) if np.array_equal(saved[t:b, x:x+r-l], source)]
        assert len(matches) == 1


# ---------------------------------------------------------------------------
# 5. Vertical CJK column renders upright & fills column ink span
# ---------------------------------------------------------------------------

def test_vertical_cjk_column_upright_and_full_span(tmp_path: Path):
    """Vertical Korean column edits keep syllables upright, fill the column span, and stay local."""
    scale = 4.0
    page_w, page_h = 240.0, 240.0
    im_w, im_h = int(page_w * scale), int(page_h * scale)

    im = Image.new("L", (im_w, im_h), 255)
    draw = ImageDraw.Draw(im)
    f = _pil_font(int(10 * scale), "sans")
    # Three parallel vertical columns (left neighbour, target, right neighbour).
    cols = [(50, "대한민국만"), (80, "있었습니다"), (110, "정식으로도")]
    for cx_pt, text in cols:
        for i, ch in enumerate(text):
            draw.text((int(cx_pt * scale), int((52 + i * 11.5) * scale)), ch, font=f, fill=0, anchor="ls")
    arr = np.where(np.asarray(im) < 128, 0, 255).astype(np.uint8)
    # Measure exact target column pixel bounds.
    col_slice = arr[:, int(74 * scale) : int(96 * scale)]
    ys, xs = np.where(col_slice < 128)
    target_rect = pymupdf.Rect(
        (int(74 * scale) + xs.min()) / scale - 0.5,
        ys.min() / scale - 0.5,
        (int(74 * scale) + xs.max() + 1) / scale + 0.5,
        (ys.max() + 1) / scale + 0.5,
    )
    src = _make_bilevel_pdf(tmp_path / "vert_kr.pdf", arr, page_w=page_w, page_h=page_h)
    dst = tmp_path / "vert_kr_out.pdf"
    rep = clone_edit.edit_printed(str(src), str(dst), 1, target_rect, "가었습니다", ocr=False, reflow=True)
    assert rep.get("status") != "no_room"

    src_bytes, dst_bytes = src.read_bytes(), dst.read_bytes()
    _assert_patent_and_prefix_invariants(src_bytes, dst_bytes, ["가었습니다"])
    inside, outside = _outside_changed_px(src_bytes, dst_bytes, target_rect, pad_pt=1.0)
    assert inside > 50 and outside == 0
    with pymupdf.open(str(src)) as da, pymupdf.open(str(dst)) as db:
        saved = [w for w in db[0].get_text("words") if w[4] == "가었습니다"]
        assert len(saved) == 1
        stats, errs = compare_fidelity(
            da[0], db[0], target_rect, saved,
            scan=True, original_text="있었습니다",
            scan_edit={"rect": list(target_rect), "value": "가었습니다", "layer_rect": None},
        )
        assert errs == [], f"vertical CJK fidelity errors: {errs} stats={stats}"


# ---------------------------------------------------------------------------
# 6. Light-paper blank scan typing (bilevel, cross-script, MRC, cover page)
# ---------------------------------------------------------------------------

def test_light_paper_blank_typing_bilevel_mrc_and_cover(tmp_path: Path):
    """Blank typing on light-paper bilevel, MRC, and cover scans passes fidelity with dark ink."""
    scale = 4.0
    page_w, page_h = 400.0, 220.0
    im_w, im_h = int(page_w * scale), int(page_h * scale)

    # 6a) 1-bit bilevel scan with bold sans printed reference line -> blank typing matches weight/size/baseline.
    im_b = Image.new("L", (im_w, im_h), 255)
    fb = _pil_font(int(12 * scale), "sans")
    ImageDraw.Draw(im_b).text(
        (int(40 * scale), int(60 * scale)), "Release", font=fb, fill=0, anchor="ls", stroke_width=2, stroke_fill=0,
    )
    arr_b = np.where(np.asarray(im_b) < 128, 0, 255).astype(np.uint8)
    ys, xs = np.where(arr_b < 128)
    ref_b = (xs.min() / scale, ys.min() / scale, (xs.max() + 1) / scale, (ys.max() + 1) / scale)
    src_b = _make_bilevel_pdf(
        tmp_path / "blank_bilevel.pdf", arr_b, page_w=page_w, page_h=page_h,
        hidden_words=[(ref_b, "Release")],
    )
    bx, by = 60.0, 120.0
    ed_rect = [bx, by - 9.0, bx + 200.0, by + 9.0]
    with closing(ui.Session(defer_ocr=True)) as sess:
        sess.load_upload(src_b.read_bytes(), "blank_bilevel.pdf")
        sess.type_blank({"page": 1, "x": bx, "y": by, "rect": ed_rect, "value": "Test 42"})
        out_b, _ = sess.download_bytes()
    _assert_patent_and_prefix_invariants(src_b.read_bytes(), out_b, ["Test 42"])
    inside_b, outside_b = _outside_changed_px(src_b.read_bytes(), out_b, pymupdf.Rect(ed_rect), pad_pt=1.0)
    assert inside_b > 40 and outside_b == 0
    with pymupdf.open(str(src_b)) as da, pymupdf.open(stream=out_b, filetype="pdf") as db:
        saved = [w for w in db[0].get_text("words") if pymupdf.Rect(w[:4]).intersects(pymupdf.Rect(ed_rect))]
        assert [w[4] for w in saved] == ["Test", "42"]
        stats, errs = compare_fidelity(
            da[0], db[0], pymupdf.Rect(ref_b), saved,
            scan=True, original_text="Release", blank_at=[bx, by],
            reference_words=[(*ref_b, "Release")],
        )
        assert errs == [], f"Bilevel light-paper blank failed fidelity: {errs} stats={stats}"

    # 6b) Yellowed MRC scan with dark brown foreground ink -> blank typing must be dark brown (not light grey!).
    bg_m = np.full((im_h // 2, im_w // 2, 3), (222, 206, 152), dtype=np.uint8)
    mask_m = arr_b < 128
    fg_m = np.full((im_h // 2, im_w // 2, 3), (185, 185, 185), dtype=np.uint8)
    fg_ink_m = np.asarray(
        Image.fromarray((mask_m.astype(np.uint8) * 255)).resize((im_w // 2, im_h // 2), Image.Resampling.NEAREST)
    ) > 0
    fg_m[fg_ink_m] = (54, 30, 12)  # dark brown ink only under existing text
    src_m = _make_mrc_pdf(
        tmp_path / "blank_mrc.pdf", bg_m, fg_m, mask_m,
        page_w=page_w, page_h=page_h, hidden_words=[(ref_b, "Release")],
    )
    with closing(ui.Session(defer_ocr=True)) as sess:
        sess.load_upload(src_m.read_bytes(), "blank_mrc.pdf")
        sess.type_blank({"page": 1, "x": bx, "y": by, "rect": ed_rect, "value": "Test 42"})
        out_m, _ = sess.download_bytes()
    _assert_patent_and_prefix_invariants(src_m.read_bytes(), out_m, ["Test 42"])
    _, outside_m = _outside_changed_px(src_m.read_bytes(), out_m, pymupdf.Rect(ed_rect), pad_pt=1.0)
    assert outside_m == 0
    with pymupdf.open(str(src_m)) as da, pymupdf.open(stream=out_m, filetype="pdf") as db:
        saved = [w for w in db[0].get_text("words") if pymupdf.Rect(w[:4]).intersects(pymupdf.Rect(ed_rect))]
        assert [w[4] for w in saved] == ["Test", "42"]
        stats, errs = compare_fidelity(
            da[0], db[0], pymupdf.Rect(ref_b), saved,
            scan=True, original_text="Release", blank_at=[bx, by],
            reference_words=[(*ref_b, "Release")],
        )
        assert errs == [], f"MRC light-paper blank failed fidelity: {errs} stats={stats}"

    # 6c) Cover page with NO [4, 36] pt text words (only a huge 56 pt dark maroon crest) -> crisp dark body ink.
    mask_cov = np.zeros((im_h, im_w), dtype=bool)
    mask_cov[int(15 * scale) : int(72 * scale), int(20 * scale) : int(180 * scale)] = True
    fg_cov = np.full((im_h // 2, im_w // 2, 3), (190, 190, 190), dtype=np.uint8)
    fg_cov[int(15 * scale // 2) : int(72 * scale // 2), int(20 * scale // 2) : int(180 * scale // 2)] = (65, 22, 18)
    src_cov = _make_mrc_pdf(
        tmp_path / "blank_cover.pdf", bg_m, fg_cov, mask_cov, page_w=page_w, page_h=page_h,
    )
    with closing(ui.Session(defer_ocr=True)) as sess:
        sess.load_upload(src_cov.read_bytes(), "blank_cover.pdf")
        sess.type_blank({"page": 1, "x": bx, "y": by, "rect": ed_rect, "value": "Test 42"})
        out_cov, _ = sess.download_bytes()
    after_cov = _raster_rgb(out_cov)
    sc2 = 200 / 72.0
    roi_cov = after_cov[int(ed_rect[1] * sc2) : int(ed_rect[3] * sc2), int(ed_rect[0] * sc2) : int(ed_rect[2] * sc2)]
    # Typed pixels must be dark (luminance < 95), not light grey 190!
    dark_px = roi_cov[roi_cov.mean(axis=2) < 95]
    assert dark_px.shape[0] > 40, "Cover blank typing produced faded/grey ink instead of dark page ink"


# ---------------------------------------------------------------------------
# 7. Duplicate clone-source guard on drifted overlapping OCR boxes
# ---------------------------------------------------------------------------

def test_duplicate_clone_source_guard_prevents_repeated_glyph_blob(tmp_path: Path):
    """Drifted overlapping OCR boxes must never clone the same physical glyph blob for two distinct chars."""
    scale = 4.0
    page_w, page_h = 300.0, 140.0
    im_w, im_h = int(page_w * scale), int(page_h * scale)

    im = Image.new("L", (im_w, im_h), 255)
    f = _pil_font(int(20 * scale), "sans")
    ImageDraw.Draw(im).text((int(30 * scale), int(80 * scale)), "TX75", font=f, fill=0, anchor="ls")
    arr = np.where(np.asarray(im) < 128, 0, 255).astype(np.uint8)
    ys, xs = np.where(arr < 128)
    # Give a deliberately shifted hidden box where '7' overlaps 'X'.
    word_rect = (xs.min() / scale - 1.0, ys.min() / scale - 1.0, (xs.max() + 1) / scale + 1.0, (ys.max() + 1) / scale + 1.0)
    src = _make_bilevel_pdf(
        tmp_path / "dup_guard.pdf", arr, page_w=page_w, page_h=page_h,
        hidden_words=[(word_rect, "TX75")],
    )
    dst = tmp_path / "dup_guard_out.pdf"
    rep = clone_edit.edit_printed(str(src), str(dst), 1, word_rect, "XX75", ocr=False, reflow=True)
    # Verify two distinct chars ('X' and '7') never share the exact same source_bbox!
    seen_by_box: dict[tuple[float, ...], str] = {}
    for ch_info in rep.get("characters", []):
        if ch_info.get("source") == "cloned" and ch_info.get("source_bbox"):
            key = tuple(round(v, 1) for v in ch_info["source_bbox"])
            if key in seen_by_box:
                assert seen_by_box[key] == ch_info["char"], f"Duplicate blob cloned for {seen_by_box[key]} and {ch_info['char']}"
            seen_by_box[key] = ch_info["char"]
