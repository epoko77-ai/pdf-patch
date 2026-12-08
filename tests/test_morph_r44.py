"""U41: same-work-once helpers give exactly the values of the work they replace."""
import cv2
import numpy as np
import pytest

from pdf_patch import memo, morph, scan_move


def _kernels(rng):
    for kw, kh in ((1, 1), (1, 7), (7, 1), (2, 2), (3, 3), (4, 6), (9, 5), (13, 13), (22, 9), (40, 3)):
        yield np.ones((kh, kw), np.uint8)
        yield cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))
        yield cv2.getStructuringElement(cv2.MORPH_CROSS, (kw, kh))
        k = (rng.random((kh, kw)) > .5).astype(np.uint8)
        if k.any():
            yield k


@pytest.mark.parametrize("seed", range(4))
def test_erode_dilate_match_opencv(seed):
    rng = np.random.default_rng(seed)
    shapes = [(1, 1), (3, 50), (50, 3), (17, 23), (64, 41)]
    for h, w in shapes:
        gray = (rng.random((h, w)) * 256).astype(np.uint8)
        binary = np.where(rng.random((h, w)) > .6, 255, 0).astype(np.uint8)
        for img in (gray, binary):
            for kernel in _kernels(rng):
                assert np.array_equal(morph.erode(img, kernel), cv2.erode(img, kernel))
                assert np.array_equal(morph.dilate(img, kernel), cv2.dilate(img, kernel))


def _edge_images(h, w):
    yield np.zeros((h, w), np.uint8)  # all paper: a border read as ink would show in a dilation
    yield np.full((h, w), 255, np.uint8)  # all ink: a border read as paper would show in an erosion
    for ink, paper in ((255, 0), (0, 255)):
        for rows, cols in ((0, slice(None)), (-1, slice(None)), (slice(None), 0), (slice(None), -1),
                           (0, 0), (0, -1), (-1, 0), (-1, -1)):
            img = np.full((h, w), paper, np.uint8)
            img[rows, cols] = ink  # one side or one corner differs: every edge of the border
            yield img


def test_edges_tiny_images_and_kernels_larger_than_the_image_match_opencv():
    rng = np.random.default_rng(5)
    sizes = (1, 2, 3, 4, 6, 9, 12, 17)  # even sizes put the anchor off centre
    for h, w in ((1, 1), (1, 9), (9, 1), (1, 40), (40, 1), (2, 3), (5, 5), (7, 12)):
        for img in _edge_images(h, w):
            for kh in sizes:
                for kw in sizes:
                    dot = np.zeros((kh, kw), np.uint8)
                    dot[rng.integers(kh), rng.integers(kw)] = 1  # a pure shift
                    for kernel in (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh)),
                                   cv2.getStructuringElement(cv2.MORPH_CROSS, (kw, kh)), dot,
                                   (rng.random((kh, kw)) > .5).astype(np.uint8) * 255):
                        if kernel.any():
                            assert np.array_equal(morph.erode(img, kernel), cv2.erode(img, kernel))
                            assert np.array_equal(morph.dilate(img, kernel), cv2.dilate(img, kernel))


def test_large_elliptical_pen_matches_opencv():
    # The shape that cost over a second per call in WebAssembly (a 4x-supersampled stock E).
    img = np.zeros((700, 640), np.uint8)
    cv2.putText(img, "E", (40, 640), cv2.FONT_HERSHEY_SIMPLEX, 20, 255, 60, cv2.LINE_AA)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (47, 27))
    assert np.array_equal(morph.erode(img, kernel), cv2.erode(img, kernel))
    assert np.array_equal(morph.dilate(img, kernel), cv2.dilate(img, kernel))


def test_memo_returns_private_copies_and_keys_all_arguments():
    calls = []

    @memo.arrays(maxsize=2)
    def f(a, k, *, flag=False):
        calls.append(1)
        return (a.astype(np.int16) * k + flag).astype(np.uint8)

    a = np.arange(12, dtype=np.uint8).reshape(3, 4)
    first = f(a, 2)
    first[:] = 0  # the caller owns its result
    again = f(a, 2)
    assert len(calls) == 1 and np.array_equal(again, (a * 2).astype(np.uint8))
    assert f(a, 2, flag=True)[0, 0] == 1 and len(calls) == 2
    assert f(a.copy(), np.int64(2)) is not None and len(calls) == 3  # a numpy scalar is a different key
    b = a.copy()
    b[2, 3] = 0
    assert np.array_equal(f(b, 2), (b * 2).astype(np.uint8)) and len(calls) == 4  # contents are keyed
    assert np.array_equal(f(a.T, 2), (a.T * 2).astype(np.uint8))  # so are shape and layout


def test_memo_keeps_none_and_read_only_results_and_calls_through_unkeyed():
    seen = []

    @memo.arrays(maxsize=4)
    def g(a, x):
        seen.append(x)
        return None if x is None else np.broadcast_to(a[:1], a.shape)

    a = np.ones((2, 3), np.uint8)
    assert g(a, None) is None and g(a, None) is None and seen == [None]
    view = g(a, 1)
    assert not view.flags.writeable and g(a, 1) is view and seen == [None, 1]
    g(a, object())
    g(a, object())
    assert len(seen) == 4  # an argument that cannot be digested is never memoised


def test_paper_model_and_segments_are_unchanged_by_memo():
    rng = np.random.default_rng(7)
    tile = np.clip(rng.normal(225, 6, (40, 120, 3)), 0, 255).astype(np.uint8)
    tile[15:25, 20:100] = 40
    hint = (20, 15, 100, 25)
    fresh = scan_move._paper_model.__wrapped__(tile, hint)
    assert np.array_equal(scan_move._paper_model(tile, hint), fresh)
    assert np.array_equal(scan_move._paper_model(tile, hint), fresh)
    assert np.array_equal(scan_move._paper_model(tile, hint, exact_columns=True),
                          scan_move._paper_model.__wrapped__(tile, hint, exact_columns=True))
    roi = np.zeros((60, 300), np.uint8)
    cv2.line(roi, (5, 50), (290, 8), 255, 2)
    expected = cv2.HoughLinesP(roi, 1, np.pi/360, 30, minLineLength=60, maxLineGap=1)
    assert np.array_equal(scan_move._segments(roi, 60), expected)
    assert np.array_equal(scan_move._segments(roi, 60), expected)
