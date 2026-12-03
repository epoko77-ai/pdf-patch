"""Recover scan glyph coverage from two source-only paint replays, before encoding."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pymupdf as pdf

from pdf_patch import clone_edit, inspector, overlay, reflow, scanstyle, session


class _Captured(Exception):
    pass


def source_word_edit(page, rect, value, layer_rect, spelling=None, fit="auto"):
    """Reconstruct the editor's source measurement on the pristine page."""
    style = (scanstyle.measure_line_style(page, rect, scanstyle.revision_id(page.parent), spelling)
             if spelling else None)
    return session.TextEdit(page.number+1, list(rect), value, "edit_printed", layer_rect, "word", fit, line_style=style)


def paint_stencil(page: pdf.Page, rect: pdf.Rect, value: str, layer_rect, *, original_text="", spelling=None, rgb=None) -> tuple:
    """Only glyph paint changes between the two trials. Old ink and erasure cancel."""
    # MuPDF 1.27 and 1.28 give slightly different bounds to the same tilted
    # OCR show. Resolve that show in this renderer using its pristine text
    # and optical selection. The submitted paint rectangle stays exact.
    if layer_rect is not None and original_text:
        band = pdf.Rect(layer_rect)
        if min(band.height, band.width) > 1:
            words = [word for word in session.slanted_hidden_words(inspector.text_spans(page), page.rotation_matrix)
                     if word.text == original_text and word.matches_print(rect, page.rotation_matrix)
                     and abs(word.layer & band) > .7 * abs(word.layer | band)]
            if len(words) == 1:
                layer_rect = list(words[0].layer)
    op = source_word_edit(page, rect, value, layer_rect, spelling)
    original_encode = overlay.reencode_in_place
    composite = reflow._composite_matte

    def sample(level, output):
        painted = False

        def paint(canvas, glyph, x, y, *args, bilevel, **kwargs):
            nonlocal painted
            alpha = getattr(glyph, 'alpha', glyph)
            if alpha is None:
                return
            height, width = canvas.shape[:2]
            h, w = alpha.shape
            l, t, r, b = max(0, x), max(0, y), min(width, x+w), min(height, y+h)
            if l < r and t < b:
                a = alpha[t-y:b-y, l-x:r-x, None]
                if bilevel:
                    a = a >= .5
                canvas[t:b,l:r] += a * (level-canvas[t:b,l:r])
                painted = True

        def paint_replacement(canvas, glyph, x, y, *args, **kwargs):
            # Subsequent mattes are the moved neighbours. Give those identical
            # paint in both trials so they cannot contribute to the target mask.
            painter = composite if painted else paint
            return painter(canvas, glyph, x, y, *args, **kwargs)

        def capture(doc, xref, pixels, **kwargs):
            if painted:
                pg = doc[page.number]
                placement = reflow._resolve_scan_target(doc, pg, rect)[1]
                if xref == placement.xref:
                    if level is None:
                        # The DCT encoder adds ringing even to perfectly erased
                        # paper. Measure its signed contribution in the same
                        # renderer by swapping only the codec on this scratch page.
                        original_encode(doc, xref, pixels, **kwargs)
                        if kwargs.get("target_xref", xref) != xref:
                            raise ValueError("cannot isolate shared JPEG codec noise")
                        encoded = rgb(pg).astype(np.int16)
                        doc.update_stream(xref, np.ascontiguousarray(pixels).tobytes(), compress=False)
                        doc.xref_set_key(xref, "DecodeParms", "null")
                        pdf.TOOLS.store_shrink(100)
                        raise _Captured(encoded-rgb(pg), placement)
                    raise _Captured(pixels.copy(), placement, doc.xref_get_key(xref, "Filter")[1],
                                    doc.xref_get_key(xref, "Interpolate")[1] == "true")
            return original_encode(doc, xref, pixels, **kwargs)

        with ExitStack() as stack:
            if level is not None:
                stack.enter_context(patch.object(clone_edit, '_composite_glyph', paint))
                stack.enter_context(patch.object(reflow, '_composite_matte', paint_replacement))
            else:
                painted = True
            stack.enter_context(patch.object(overlay, 'reencode_in_place', capture))
            try:
                session.apply(page.parent.name, output, [op])
            except _Captured as result:
                return result.args
        raise ValueError("scan writer produced no glyph stencil")

    with TemporaryDirectory() as tmp:
        low, placement, codec, interpolate = sample(0, Path(tmp)/'low.pdf')
        high, other, _, _ = sample(255, Path(tmp)/'high.pdf')
        noise = None
        if rgb and "DCTDecode" in codec:
            noise, _ = sample(None, Path(tmp)/'codec.pdf')
    if placement.matrix != other.matrix or low.shape != high.shape:
        raise ValueError("scan paint replay disagrees on geometry")
    coverage = np.any(low != high, axis=-1).astype(np.uint8) if low.ndim == 3 else (low != high).astype(np.uint8)
    if not coverage.any():
        raise ValueError("empty scan glyph stencil")
    return coverage, placement, noise, interpolate


def rasterize_stencil(stencil, page, clip, zoom):
    """Render with the source image matrix, sample grid and PDF interpolation flag."""
    mask, placement = stencil[:2]
    interpolate = len(stencil) > 3 and stencil[3]
    with pdf.open() as doc:
        pg = doc.new_page(width=page.rect.width, height=page.rect.height)
        descriptor = (f"<< /Type/XObject /Subtype/Image /Width {placement.width} /Height {placement.height} "
                      f"/ColorSpace/DeviceGray /BitsPerComponent 8 /Interpolate {str(interpolate).lower()} >>")
        data = np.where(mask, 0, 255).astype(np.uint8).tobytes()
        image = overlay.new_stream_object(doc, descriptor, data)
        overlay.place_image(doc, pg, image, placement.matrix * page.rotation_matrix)
        pix = pg.get_pixmap(matrix=pdf.Matrix(zoom, zoom), clip=clip, colorspace=pdf.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) != 255
