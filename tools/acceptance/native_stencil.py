"""Render native text objects in isolation to distinguish new paint from old ink."""
from contextlib import closing
import ctypes
import math

import numpy as np
import pymupdf as pdf
import pypdfium2 as pdfium


def _plane(page, clip, zoom, words=None):
    """Render the saved composition and a source-background or replacement-alpha plate."""
    raw = pdfium.raw
    with pdf.open() as single:
        single.insert_pdf(page.parent, from_page=page.number, to_page=page.number, links=False)
        data = single.tobytes()
    with closing(pdfium.PdfDocument(data)) as doc, closing(doc[0]) as pg, closing(pg.get_textpage()) as tp:
        scale = zoom * page.rect.width / pg.get_width()
        width, height = math.ceil(pg.get_width()*scale), math.ceil(pg.get_height()*scale)
        area = (clip*zoom).irect & pdf.IRect(0, 0, width, height)
        crop = tuple(max(0., v-.25)/scale for v in (area.x0, height-area.y1, width-area.x1, area.y0))

        def render(alpha=False):
            with closing(pg.render(scale=scale, crop=crop, draw_annots=not alpha,
                                   fill_color=(255, 255, 255, 0 if alpha else 255),
                                   force_bitmap_format=raw.FPDFBitmap_BGRA)) as bm:
                samples = bm.to_numpy()
                return samples[:, :, 3].copy() if alpha else samples[:, :, :3].astype(np.int16)

        painted = render()
        if words is None:
            for obj in pg.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT]):
                if not raw.FPDFPageObj_SetIsActive(obj, False):
                    raise ValueError("could not isolate original native ink")
            return painted, render()
        selected = set()
        bounds = np.zeros(painted.shape[:2], bool)
        l, _, r, t = pg.get_bbox()
        unit = (page.rect*page.derotation_matrix).width/(r-l)
        matrix = pdf.Matrix(unit, 0, 0, -unit, -l*unit, t*unit)
        characters = []
        for i in range(tp.count_chars()):
            c = chr(raw.FPDFText_GetUnicode(tp, i))
            if c.isspace():
                continue
            obj = raw.FPDFText_GetTextObject(tp, i)
            if not obj or raw.FPDFTextObj_GetTextRenderMode(obj) not in (0, 1, 2, 4, 5, 6):
                continue
            box = pdf.Rect(tp.get_charbox(i))*matrix
            if not box.is_empty and (box*page.rotation_matrix).intersects(clip):
                characters.append((c, box, obj))
        for word, value in words:
            inside = [(c, b, obj) for c, b, obj in characters if (b.tl+b.br)/2 in word]
            letters = ''.join(entry[0] for entry in inside)
            token = ''.join(value.split())
            start = letters.find(token)
            if not token or start < 0:
                raise ValueError("could not isolate replacement glyphs")
            for _, box, obj in inside[start:start+len(token)]:
                selected.add(ctypes.cast(obj, ctypes.c_void_p).value)
                stroke = ctypes.c_float()
                if raw.FPDFTextObj_GetTextRenderMode(obj) in (1, 2, 5, 6):
                    raw.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(stroke))
                pad = 1/zoom + unit*stroke.value/2
                rect = (((box+(-pad,-pad,pad,pad))*page.rotation_matrix)*zoom).irect & area
                if not rect.is_empty:
                    bounds[rect.y0-area.y0:rect.y1-area.y0, rect.x0-area.x0:rect.x1-area.x0] = True
        for obj in pg.get_objects():
            if obj.type != raw.FPDF_PAGEOBJ_FORM and ctypes.cast(obj.raw, ctypes.c_void_p).value not in selected:
                if not raw.FPDFPageObj_SetIsActive(obj, False):
                    raise ValueError("could not isolate replacement paint")
        return painted, (render(alpha=True) != 0) & bounds


def residual_pixels(before, after, source_words, outputs, clip, zoom):
    """Count original-colour ink in the old word outside the isolated new glyphs."""
    original, paper = _plane(before, clip, zoom)
    saved, support = _plane(after, clip, zoom, outputs)
    if original.shape != saved.shape:
        raise ValueError("native render geometry differs")
    area = (clip*zoom).irect
    source = np.zeros(support.shape, bool)
    for w in source_words:
        r = ((pdf.Rect(w[:4])*before.rotation_matrix)*zoom).irect & area
        source[r.y0-area.y0:r.y1-area.y0, r.x0-area.x0:r.x1-area.x0] = True
    delta = original.astype(np.float32) - paper
    strength = np.linalg.norm(delta, axis=2)
    same_ink = np.sum((saved-paper)*delta, axis=2) / np.maximum(1., strength)
    return int((source & (strength > 0) & ~support & (same_ink > 0)).sum())
