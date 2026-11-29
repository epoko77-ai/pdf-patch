"""Coordinate conversions. This module is the single owner of the transform chain.

Spaces
------
- image pixel space: (x, y) in pixels of an embedded image, origin top-left, y down.
- image unit space (MuPDF convention): (u, v) = (x / W, y / H), v down.
- page space: PyMuPDF's *unrotated* page coordinates in points, origin top-left of
  the page box, y down. All PyMuPDF extraction APIs (get_image_info, get_texttrace,
  get_bboxlog, search_for) report in this space regardless of /Rotate.
- PDF user space: what content-stream `cm` operators use; y up.

`Placement.matrix` maps image unit space -> page space (as reported by
`Page.get_image_info()['transform']`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pymupdf

_FLIP_V = pymupdf.Matrix(1, 0, 0, -1, 0, 1)  # (u, v) <-> (u, 1 - v)


@dataclass(frozen=True)
class PixelRect:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def is_empty(self) -> bool:
        return self.width <= 0 or self.height <= 0


@dataclass(frozen=True)
class Placement:
    """One drawing of an image XObject on a page."""

    xref: int  # 0 for inline images
    width: int
    height: int
    matrix: pymupdf.Matrix  # image unit space -> page space
    bbox: pymupdf.Rect
    seq: int  # drawing order among images on the page

    @property
    def dpi(self) -> tuple[float, float]:
        m = self.matrix
        sx = math.hypot(m.a, m.b) / 72.0
        sy = math.hypot(m.c, m.d) / 72.0
        return (self.width / sx if sx else 0.0, self.height / sy if sy else 0.0)

    @property
    def axis_aligned(self) -> bool:
        m = self.matrix
        return (abs(m.b) < 1e-6 and abs(m.c) < 1e-6) or (abs(m.a) < 1e-6 and abs(m.d) < 1e-6)

    def pixel_to_page(self, x: float, y: float) -> pymupdf.Point:
        return pymupdf.Point(x / self.width, y / self.height) * self.matrix

    def page_to_pixel(self, p: pymupdf.Point) -> tuple[float, float]:
        q = pymupdf.Point(p) * ~self.matrix
        return q.x * self.width, q.y * self.height

    def pixel_rect_for(self, rect: pymupdf.Rect, pad_px: int = 0, grid: int = 1) -> PixelRect:
        """Smallest pixel rect covering `rect` (page space), padded and snapped to `grid`.

        Snapping is relative to the image origin, so grid=8/16 aligns with JPEG blocks/MCUs.
        """
        r = pymupdf.Rect(rect)
        pts = [self.page_to_pixel(p) for p in (r.tl, r.tr, r.bl, r.br)]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = math.floor(min(xs) + 1e-6) - pad_px
        y0 = math.floor(min(ys) + 1e-6) - pad_px
        x1 = math.ceil(max(xs) - 1e-6) + pad_px
        y1 = math.ceil(max(ys) - 1e-6) + pad_px
        if grid > 1:
            x0 = (x0 // grid) * grid
            y0 = (y0 // grid) * grid
            x1 = -((-x1) // grid) * grid
            y1 = -((-y1) // grid) * grid
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(self.width, x1), min(self.height, y1)
        return PixelRect(x0, y0, x1, y1)

    def sub_matrix(self, pr: PixelRect) -> pymupdf.Matrix:
        """Matrix placing a sub-image (the pixels of `pr`) exactly over the same pixels."""
        u0 = pr.x0 / self.width
        v0 = pr.y0 / self.height
        du = pr.width / self.width
        dv = pr.height / self.height
        return pymupdf.Matrix(du, 0, 0, dv, u0, v0) * self.matrix

    def page_rect_of(self, pr: PixelRect) -> pymupdf.Rect:
        pts = [self.pixel_to_page(x, y) for x, y in ((pr.x0, pr.y0), (pr.x1, pr.y0), (pr.x0, pr.y1), (pr.x1, pr.y1))]
        return pymupdf.Rect(min(p.x for p in pts), min(p.y for p in pts), max(p.x for p in pts), max(p.y for p in pts))


def pdf_to_page_matrix(page: pymupdf.Page) -> pymupdf.Matrix:
    """PDF user space -> unrotated page space (origin at the crop box's top-left, y down).

    Same as ``page.transformation_matrix`` on unrotated pages; that property drops the crop-box
    offset when ``/Rotate`` is set, which misplaced content on rotated, cropped pages.
    """
    cb, mb = page.cropbox, page.mediabox
    return pymupdf.Matrix(1, 0, 0, -1, -cb.x0, mb.y1 - cb.y0)


def page_matrix_to_cm(page: pymupdf.Page, m_page: pymupdf.Matrix) -> pymupdf.Matrix:
    """Convert an image matrix in page space (MuPDF, v down) to a PDF `cm` in user space.

    Valid for content appended at the top level of the page content (identity CTM).
    """
    return _FLIP_V * m_page * ~pdf_to_page_matrix(page)


def placements(page: pymupdf.Page) -> list[Placement]:
    out = []
    for i, info in enumerate(page.get_image_info(xrefs=True)):
        m = pymupdf.Matrix(info["transform"])
        out.append(
            Placement(
                xref=int(info.get("xref", 0) or 0),
                width=int(info["width"]),
                height=int(info["height"]),
                matrix=m,
                bbox=pymupdf.Rect(info["bbox"]),
                seq=i,
            )
        )
    return out


def fmt_matrix(m: pymupdf.Matrix) -> str:
    return " ".join(f"{v:.9g}" for v in (m.a, m.b, m.c, m.d, m.e, m.f))


def page_box(page: pymupdf.Page) -> pymupdf.Rect:
    """Extent of page space (unrotated, origin at the crop box's top-left). Use this, not the
    media box, for coverage tests: a scan cropped to its image covers 100% of this box."""
    cb = page.cropbox
    return pymupdf.Rect(0, 0, cb.width, cb.height)


def rect_to_displayed(page: pymupdf.Page, rect: pymupdf.Rect) -> pymupdf.Rect:
    """Map an unrotated page-space rect to displayed (reading-order) page coordinates."""
    return pymupdf.Rect(rect) * page.rotation_matrix


def rect_from_displayed(page: pymupdf.Page, rect: pymupdf.Rect) -> pymupdf.Rect:
    """Map a displayed (reading-order) page rect back to unrotated page space."""
    return pymupdf.Rect(rect) * page.derotation_matrix


def displayed_to_pixel_matrix(page: pymupdf.Page, p: Placement) -> pymupdf.Matrix:
    """Affine matrix mapping displayed page coordinates (pts, reading order) to `p`'s pixel space."""
    return page.derotation_matrix * (~p.matrix) * pymupdf.Matrix(p.width, 0, 0, p.height, 0, 0)


def pixel_to_pixel_matrix(src: Placement, dst: Placement) -> pymupdf.Matrix:
    """Affine matrix mapping pixel coordinates of `src` to pixel coordinates of `dst` on one page."""
    return (
        pymupdf.Matrix(1.0 / src.width, 0, 0, 1.0 / src.height, 0, 0)
        * src.matrix
        * (~dst.matrix)
        * pymupdf.Matrix(dst.width, 0, 0, dst.height, 0, 0)
    )


def pixel_center_matrix(m: pymupdf.Matrix) -> pymupdf.Matrix:
    """Adjust a continuous edge-origin pixel transform `m` to OpenCV's pixel-center convention."""
    return pymupdf.Matrix(1, 0, 0, 1, 0.5, 0.5) * m * pymupdf.Matrix(1, 0, 0, 1, -0.5, -0.5)
