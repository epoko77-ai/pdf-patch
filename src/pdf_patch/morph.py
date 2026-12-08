"""Exact flat-kernel erosion and dilation of 8-bit images.

OpenCV's generic (non-rectangular) morphology visits every kernel sample for every pixel. Natively
that is vectorised; in the browser's WebAssembly build an elliptical pen kernel on a supersampled
glyph took over a second per call. Here each kernel row is split into runs of set samples, and
every run reads one window extremum from a power-of-two table, so a kernel costs a few array
passes. The value at every pixel is the same extremum over the same samples as cv2.erode and
cv2.dilate with the default anchor, one iteration and the default border (samples outside the
image are ignored). Rectangular kernels keep OpenCV's separable path.
"""
from __future__ import annotations

import cv2
import numpy as np


def _decomposed(src, kernel) -> bool:
    return (isinstance(src, np.ndarray) and src.ndim == 2 and src.dtype == np.uint8
            and isinstance(kernel, np.ndarray) and kernel.ndim == 2 and kernel.any() and not kernel.all())


def _morph(src: np.ndarray, kernel: np.ndarray, take, ignored: int) -> np.ndarray:
    kh, kw = kernel.shape
    ay, ax = kh // 2, kw // 2  # OpenCV's default anchor
    h, w = src.shape
    # A sample outside the image never wins: pad with the identity of the extremum.
    pad = np.full((h + kh - 1, w + kw - 1), ignored, np.uint8)
    pad[ay:ay + h, ax:ax + w] = src
    runs: dict[int, list[tuple[int, int]]] = {}
    for row in range(kh):
        cols = np.flatnonzero(kernel[row])
        for run in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1) if len(cols) else ():
            runs.setdefault(int(run[-1] - run[0] + 1), []).append((row, int(run[0])))
    # tables[p][:, c] is the extremum of pad[:, c:c+p].
    tables = {1: pad}
    p = 1
    while 2 * p <= max(runs):
        tables[2 * p] = take(tables[p][:, :-p], tables[p][:, p:])
        p *= 2
    out = None
    for length in sorted(runs):
        p = 1 << (length.bit_length() - 1)
        table = tables[p]
        # Two overlapping power-of-two windows cover a window of any length exactly.
        window = table if length == p else take(table[:, :table.shape[1] - (length - p)], table[:, length - p:])
        for row, col in runs[length]:
            part = window[row:row + h, col:col + w]
            out = part.copy() if out is None else take(out, part, out=out)
    return out


def erode(src: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """cv2.erode(src, kernel) for a uint8 image."""
    if not _decomposed(src, kernel):
        return cv2.erode(src, kernel)
    return _morph(src, kernel, np.minimum, 255)


def dilate(src: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """cv2.dilate(src, kernel) for a uint8 image."""
    if not _decomposed(src, kernel):
        return cv2.dilate(src, kernel)
    return _morph(src, kernel, np.maximum, 0)
