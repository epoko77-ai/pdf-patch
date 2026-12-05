"""Native-sample witnesses for scan writing. All pages are made in the test directory."""
import math
from pathlib import Path

import cv2
import pypdfium2 as pdfium
import numpy as np
import pymupdf as pdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_patch import clone_edit, overlay, reflow, scancheck
from make_synthetic import xobject


def _fixture(path, encoding, ocr=False, *, textured=False, colour=False, a4=False, stroke=False, jpeg_fg=False):
    w, h = (1654, 2339) if a4 else (640, 144)
    page_pixels = Image.new("L", (w, h), 246)
    pen = ImageDraw.Draw(page_pixels)
    face = ImageFont.truetype(str(Path(__file__).resolve().parents[1] /
                                  "src/pdf_patch/assets/fonts/NanumGothic-Regular.ttf"), 22)
    pen.text((8, 72), "s", font=face, anchor="ls", fill=54)
    prior = pdf.Rect(pen.textbbox((8, 72), "s", font=face, anchor="ls"))
    words = []
    start = 34
    for word in ("old", "group,", "formed,", "ij"):
        pen.text((start, 72), word, font=face, anchor="ls", fill=54)
        box = pen.textbbox((start, 72), word, font=face, anchor="ls")
        words.append((word, pdf.Rect(box)))
        start = box[2] + 12
    # A long descender and a detached crossbar outside the target's shorter band.
    x = int(words[1][1].x0 + 5)
    pen.line((x, 70, x, 85), fill=54, width=2)
    x = int(words[2][1].x0 + 3)
    pen.line((x-2, 50, x+5, 50), fill=54, width=2)
    if stroke:
        pen.line((29, 39, 71, 85), fill=51, width=2)
    src = np.array(page_pixels)
    if textured:
        rng = np.random.default_rng(137)
        grain = rng.normal(0, 4, (h, w)).astype(np.int16)
        fibre = (4*np.sin(np.arange(h)[:, None]*.42) + 2*np.cos(np.arange(w)*.13)).astype(np.int16)
        stock = (232 + grain + fibre).clip(0, 255)
        alpha = (246-src.astype(np.float32))/(246-54)
        channels = [np.rint((stock+value)*(1-alpha) + 54*alpha).clip(0, 255).astype(np.uint8)
                    for value in ((8, 0, -12) if colour else (0,))]
        page_pixels = Image.fromarray(np.stack(channels, axis=2) if colour else channels[0])
    unit = 72/200 if a4 else 1.
    matrix = pdf.Matrix(w*unit, 0, 0, h*unit, 0, 0)
    if encoding == "skew":
        matrix *= pdf.Matrix(2.0)  # rotation in page space
        matrix *= pdf.Matrix(1, 0, 0, 1, 10, 0)
    coords = pdf.Matrix(1/w, 0, 0, 1/h, 0, 0) * matrix
    with pdf.open() as doc:
        page = doc.new_page(width=w*unit+(0 if a4 else 24), height=h*unit+(0 if a4 else 34))
        if encoding == "mrc":
            bg = Image.new("RGB", (w//4, h//4), (246, 240, 231))
            overlay.place_image(doc, page, xobject(doc, bg, "flate"), matrix)
            mask = xobject(doc, page_pixels.point(lambda v: 255 if v < 160 else 0), "flate")
            fg = np.full((h//2, w//2, 3), [184, 164, 149], np.uint8)
            for _, box in words:
                left, right = int(box.x0)//2-1, math.ceil(box.x1/2)+1
                # Distinct grey-brown samples across each word expose both a
                # constant-pigment repaint and an incorrectly rounded colour shift.
                shade = (np.arange(left, right) % 9)[:, None]
                fg[:, left:right] = np.array([98, 84, 75])+shade
            image = xobject(doc, Image.fromarray(fg), "jpeg" if jpeg_fg else "flate", q=90)
            doc.xref_set_key(image, "SMask", f"{mask} 0 R")
        elif encoding in ("skew", "ccitt"):
            image = xobject(doc, page_pixels.point(lambda v: 255 if v > 160 else 0).convert("1"), "ccitt")
        else:
            image = xobject(doc, page_pixels, encoding, q=75 if a4 else 94)
        overlay.place_image(doc, page, image, matrix)
        if ocr:
            for word, box in [("s", prior), *words]:
                overlay.insert_hidden_text(page, box * coords, word)
        doc.save(path)
    return src, [(word, box * coords) for word, box in words], prior * coords


def _samples(doc, encoding):
    """Read the actual image streams; the expected positions come from the drawn fixture."""
    page = doc[0]
    infos = page.get_images()
    if encoding == "mrc":
        foreground = next(info for info in infos if info[1])
        background = next(info for info in infos if not info[1])
        return (overlay.decode_pixels(doc, foreground[1])[..., 0],
                overlay.decode_pixels(doc, foreground[0]), overlay.decode_pixels(doc, background[0]))
    if encoding == "jpeg":
        from pdf_patch.geometry import placements

        stock, *crops = placements(page)
        samples = overlay.decode_pixels(doc, stock.xref)
        for crop in crops:
            left, top = map(round, stock.page_to_pixel(crop.bbox.tl))
            right, bottom = map(round, stock.page_to_pixel(crop.bbox.br))
            tile = overlay.decode_pixels(doc, crop.xref)
            samples[top:bottom, left:right] = tile[::tile.shape[0]//(bottom-top), ::tile.shape[1]//(right-left)]
        return (samples[..., 0],)
    return (overlay.decode_pixels(doc, infos[-1][0])[..., 0],)


def _check_translated(before, after, y, x, dx, dy, tolerance):
    error = np.abs(after[y+dy, x+dx].astype(float)-before[y, x])
    assert float(error.mean()) <= tolerance


@pytest.mark.parametrize("encoding", ["ccitt", "skew", "flate", "mrc", "jpeg"])
@pytest.mark.parametrize("ocr,second", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("writer", ["clone", "reflow"])
def test_saved_transplants(tmp_path, monkeypatch, encoding, ocr, second, writer):
    path = tmp_path/"source.pdf"
    clean, words, first_box = _fixture(path, encoding, ocr)
    if second:
        predecessor = tmp_path/"first.pdf"
        clone_edit.edit_printed(str(path), str(predecessor), 1, first_box, "z", ocr=False)
        assert predecessor.read_bytes().startswith(path.read_bytes())
        path = predecessor
    destination = tmp_path/"result.pdf"
    inputs = []
    check = scancheck.check

    def observe(before, after, plan):
        inputs.append((before, after, plan))
        return check(before, after, plan)

    monkeypatch.setattr(scancheck, "check", observe)
    if writer == "clone":
        if encoding == "skew":
            def wrong_writer(*args, **kwargs):
                pytest.fail("oblique clone edit invoked the reflow compositor")
            monkeypatch.setattr(reflow, "edit_scan_document", wrong_writer)
        report = clone_edit.edit_printed(str(path), str(destination), 1, words[0][1], "older print",
                                         align="left", ocr=False, reflow=True)
    else:
        report = reflow.reflow_scan_line(str(path), str(destination), 1, words[0][1], "older print",
                                         align="left", use_ocr=False)
    assert report.get("clusters_shifted", 0) >= 1
    prefix = path.read_bytes()
    assert destination.read_bytes().startswith(prefix)
    with pdf.open(path) as old, pdf.open(destination) as saved:
        assert saved.version_count == old.version_count+1
        original = _samples(old, encoding)
        result = _samples(saved, encoding)
        if encoding == "jpeg":
            # Independently render the entire saved JPEG composition at native
            # resolution, including the stock behind its lossless editing surface.
            pix = saved[0].get_pixmap(colorspace=pdf.csGRAY, alpha=False)
            rendered = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
            np.testing.assert_array_equal(rendered[:clean.shape[0], :clean.shape[1]], result[0])
        assert "older" in saved[0].get_text()
    (window, reopened, plan), = inputs
    assert plan.moves and plan.placements
    assert window.origin == reopened.origin
    assert window.shape == reopened.shape
    assert window.revision != reopened.revision
    with pdf.open(destination) as saved:
        disk = clone_edit.reopen_window(saved, window)
    for key in reopened.layers:
        np.testing.assert_array_equal(reopened.layers[key], disk.layers[key])
    # Independent masks from the fixture's unencoded drawing, inclusive of every
    # dotted letter, descender, comma and crossbar. No planner/CC masks select ink.
    before, after = original[0], result[0]
    drawn = clean < (160 if encoding in ("ccitt", "mrc", "skew") else 246)
    yy, xx = np.indices(clean.shape)
    peers = drawn & (xx >= 76)
    src_y, src_x = np.nonzero(peers)
    dx, dy = plan.moves[0].shift
    assert dx > 0 and dy == 0
    assert all(m.shift == (dx, dy) for m in plan.moves)
    # Measure the codec's error on an untouched control from this very generation.
    control = np.abs(after[:30].astype(int)-before[:30])
    tol = float(control.mean()) if encoding == "jpeg" else (2. if encoding == "flate" else 0.)
    n, components = cv2.connectedComponents(peers.astype(np.uint8), connectivity=8)
    assert n > 4
    for label in range(1, n):
        y, x = np.nonzero(components == label)
        _check_translated(before, after, y, x, dx, dy, tol)
    dest = np.zeros_like(peers)
    dest[src_y+dy, src_x+dx] = True
    paint = np.zeros_like(peers)
    ox, oy = window.origin
    for _, (l, t, r, b) in plan.placements:
        paint[oy+t:oy+b, ox+l:ox+r] = True
    paper = 0 if encoding == "mrc" else (255 if encoding in ("skew", "ccitt") else 246)
    vacated = peers & ~dest & ~paint
    assert vacated.any()
    if encoding == "jpeg":
        # The source decode carries ringing on paper adjacent to glyphs. A vacated
        # stroke may overlap that translated fringe. Only its exact source value
        # or reconstructed paper is legitimate at that position.
        y, x = np.nonzero(vacated)
        ring = before[y-dy, (x-dx).clip(0)]
        assert np.all((after[y, x] == paper) | ((x >= dx) & (after[y, x] == ring)))
    else:
        assert np.abs(after[vacated].astype(int)-paper).max() <= control.max()
    if encoding in ("ccitt", "skew", "mrc"):
        expected = before.copy()
        expected[peers] = paper
        expected[src_y+dy, src_x+dx] = before[src_y, src_x]
        # Only the old target and the new text can differ from this image.
        # The rest includes all inter-word stock and holes in moved letters.
        outside_target = ~paint & ~((xx >= 34) & (xx <= 65) & drawn)
        np.testing.assert_array_equal(after[outside_target], expected[outside_target])
    # Check the entire page, including the other stock between letters and words.
    allowed = np.zeros_like(peers)
    h, w = window.shape
    allowed[oy:oy+h, ox:ox+w] = plan.permitted
    np.testing.assert_array_equal(after[~allowed], before[~allowed])
    if encoding == "mrc":
        old_fg, new_fg = original[1], result[1]
        np.testing.assert_array_equal(new_fg[(src_y+dy)//2, (src_x+dx)//2],
                                      old_fg[src_y//2, src_x//2])
        permitted_fg = allowed.reshape(allowed.shape[0]//2, 2, allowed.shape[1]//2, 2).any(axis=(1, 3))
        np.testing.assert_array_equal(new_fg[~permitted_fg], old_fg[~permitted_fg])
        np.testing.assert_array_equal(original[2], result[2])


@pytest.mark.parametrize("fault", ["clip", "darken"])
def test_source_witness_catches_damage(tmp_path, fault):
    src = tmp_path/"fixture.pdf"
    _, words, _ = _fixture(src, "flate")
    with pdf.open(src) as doc:
        before, = _samples(doc, "flate")
        plan = reflow.plan_scan_line_shift(doc[0], words[0][1], "older print", align="left")
        report = reflow.apply_scan_line_shift(doc, plan)
        after, = _samples(doc, "flate")
    y, x = np.nonzero((before < 190) & (np.indices(before.shape)[1] >= 76))
    dx = int(report["shift_px"])
    _check_translated(before, after, y, x, dx, 0, 0)
    if fault == "clip":
        after[y[y >= 80], x[y >= 80]+dx] = 246
    else:
        after[y, x+dx] //= 2
    with pytest.raises(AssertionError):
        _check_translated(before, after, y, x, dx, 0, 0)


@pytest.mark.parametrize("encoding", ["ccitt", "jpeg"])
def test_reopen_tracks_one_repeated_paint(tmp_path, encoding):
    base, path, dst = (tmp_path/name for name in ("base.pdf", "twice.pdf", "edited.pdf"))
    _, words, _ = _fixture(base, encoding)
    with pdf.open(base) as doc:
        page = doc[0]
        image = page.get_images()[0][0]
        page.set_mediabox(pdf.Rect(0, 0, 680, 340))
        overlay.place_image(doc, page, image, pdf.Matrix(640, 0, 0, 144, 0, 2))
        doc.save(path)
    with overlay.open_copy(str(path), str(dst)) as doc:
        page = doc[0]
        first, second = clone_edit.placements(page)
        dx, dy = second.matrix.e-first.matrix.e, second.matrix.f-first.matrix.f
        rect = words[0][1] + (second.matrix.e, second.matrix.f, second.matrix.e, second.matrix.f)
        before = clone_edit.upright_window(doc, 1, rect, 5)
        rect_first = rect + (-dx, -dy, -dx, -dy)
        untouched = clone_edit.upright_window(doc, 1, rect_first, 5)
        res = reflow.edit_scan_document(doc, 1, rect, "older print", use_ocr=False, align="left")
        assert res["clusters_shifted"] >= 1
        overlay.save_incremental(doc)
    with pdf.open(dst) as doc:
        after = clone_edit.reopen_window(doc, before)
        other = clone_edit.reopen_window(doc, untouched)
        assert before.sources[0][1] == after.sources[0][1] == 1
        assert before.sources[0][0] != after.sources[0][0]
        assert before.revision != after.revision
        assert not np.array_equal(before.layers["image"], after.layers["image"])
        np.testing.assert_array_equal(untouched.layers["image"], other.layers["image"])


def test_planner_skew_alignment_and_collision(tmp_path):
    from dataclasses import replace
    from pdf_patch import scan_move
    from pdf_patch.scan_types import ScanRefusal

    path = tmp_path/"source.pdf"
    _, words, _ = _fixture(path, "ccitt")
    with pdf.open(path) as doc:
        window = clone_edit.upright_window(doc, doc[0], pdf.Rect(0, 0, 640, 144), 0)
    own = tuple(words[1][1].irect)
    reg = scan_move.register_clusters(window, own, [tuple(words[i][1].irect) for i in (0, 2, 3)], "left")
    reg = replace(reg, frame=replace(reg.frame, skew=math.radians(2)))
    moves = scan_move.plan_shifts(reg, None, 40)
    assert [m.shift for m in moves] == [(40, 1), (40, 1)]
    assert reg.clusters[moves[0].cluster].bbox[0] >= own[2]
    centered = scan_move.plan_shifts(replace(reg, alignment="centre"), None, 40)
    assert [m.shift for m in centered] == [(-20, -1), (20, 1), (20, 1)]
    _, dest = scan_move.footprints(reg, moves)
    y, x = np.argwhere(dest)[0]
    foreign = reg.foreign.copy()
    foreign[y, x] = True
    protected = replace(reg, foreign=foreign)
    with pytest.raises(ScanRefusal, match="neighbour_risk"):
        scan_move.transplant(window, moves, protected)
    fitted = scan_move.fit_word_gaps(protected, moves)
    assert fitted != moves
    kept = scan_move.transplant(window, fitted, protected).layers["image"]
    np.testing.assert_array_equal(kept[foreign], window.layers["image"][foreign])
    for move in fitted:
        sy, sx, dy, dx = scan_move._indices(protected, move)
        np.testing.assert_array_equal(kept[dy, dx], window.layers["image"][sy, sx])
    with pytest.raises(ScanRefusal, match="no_room"):
        scan_move.transplant(window, scan_move.plan_shifts(reg, None, 900), reg)


def test_foreground_opacity_is_transplanted_without_thresholding(tmp_path):
    source = tmp_path/"soft.pdf"
    _, words, _ = _fixture(source, "mrc")
    with pdf.open(source) as doc:
        page = doc[0]
        fg = next(info for info in page.get_images() if info[1])
        original = overlay.decode_pixels(doc, fg[1])
        y, x = np.indices(original.shape[:2])
        peer = (original[..., 0] == 255) & (x >= 76)
        original[..., 0][peer] = (65+(x[peer] % 4)*42).astype(np.uint8)
        before = clone_edit.upright_window(doc, page, words[1][1], 3)
        overlay.reencode_in_place(doc, fg[1], original)
        reread = clone_edit.reopen_window(doc, before)
        np.testing.assert_array_equal(before.layers["mask"], reread.layers["mask"])
        assert before.revision != reread.revision
        result = reflow.edit_scan_document(doc, 1, words[0][1], "older print", use_ocr=False, align="left")
        after = overlay.decode_pixels(doc, fg[1])[..., 0]
        sy, sx = np.nonzero(peer)
        dx = result["shift_px"]
        assert dx > 0
        np.testing.assert_array_equal(after[sy, sx+dx], original[..., 0][peer])


def test_peer_fused_to_rule_is_never_partly_shifted(tmp_path):
    from dataclasses import replace
    from pdf_patch import scan_move
    from pdf_patch.scan_types import ScanRefusal

    source = tmp_path/"ruled.pdf"
    _, words, _ = _fixture(source, "ccitt")
    with pdf.open(source) as doc:
        window = clone_edit.upright_window(doc, doc[0], pdf.Rect(0, 0, 640, 144), 0)
    samples = window.layers["image"].copy()
    x = np.nonzero(samples[65, 78:140, 0] == 0)[0][0]+78
    samples[3:140, x] = 0
    with pytest.raises(ScanRefusal, match="neighbour_risk"):
        scan_move.register_clusters(replace(window, layers={"image": samples}), tuple(words[0][1].irect),
                                    [tuple(words[1][1].irect)], "left")


def test_gate_inputs_track_successive_edits_on_open_document(tmp_path):
    source, destination = tmp_path/"original.pdf", tmp_path/"published.pdf"
    _, words, _ = _fixture(source, "ccitt", ocr=True)
    rect = words[0][1]
    with overlay.open_copy(str(source), str(destination)) as doc:
        first = reflow.edit_scan_document(doc, 1, rect, "odd", use_ocr=False)
        first_input, = first["scan_gate"]
        middle = clone_edit.reopen_window(doc, first_input.before)
        second = reflow.edit_scan_document(doc, 1, rect, "older print", use_ocr=False)
        second_input, = second["scan_gate"]
        assert any(word == "odd" for word, _ in second_input.before.words)
        x, y = middle.origin
        xx, yy = second_input.before.origin
        h, w = middle.shape
        overlap = pdf.IRect(x, y, x+w, y+h) & pdf.IRect(xx, yy, xx+second_input.before.shape[1],
                                                         yy+second_input.before.shape[0])
        assert overlap.contains(rect.irect)
        for window in (middle, first_input.before):
            l, t = window.origin
            samples = window.layers["image"][overlap.y0-t:overlap.y1-t, overlap.x0-l:overlap.x1-l]
            witness = second_input.before.layers["image"][overlap.y0-yy:overlap.y1-yy, overlap.x0-xx:overlap.x1-xx]
            assert np.array_equal(samples, witness) == (window is middle)
        overlay.save_incremental(doc)
    assert destination.read_bytes().startswith(source.read_bytes())
    with pdf.open(destination) as doc:
        assert doc.version_count == 2


@pytest.mark.parametrize("publisher", ["clone", "reflow"])
def test_direct_publishers_record_report_only_failure(tmp_path, monkeypatch, publisher):
    from pdf_patch.scan_types import Failure, Verdict

    source, dst = tmp_path/"source.pdf", tmp_path/"saved.pdf"
    _, words, _ = _fixture(source, "ccitt")
    failure = Failure("moved_cluster", "missing_bits", 1, 0, 0)
    monkeypatch.setattr(scancheck, "check", lambda *args: Verdict(False, (failure,), None))
    if publisher == "clone":
        report = clone_edit.edit_printed(str(source), str(dst), 1, words[0][1], "older print", ocr=False, reflow=True)
    else:
        report = reflow.reflow_scan_line(str(source), str(dst), 1, words[0][1], "older print", use_ocr=False)
    assert report["scan_gate"]["status"] == "failed"
    assert report["scan_gate"]["failures"][0]["metric"] == failure.metric
    assert dst.read_bytes().startswith(source.read_bytes())


def test_window_reads_each_native_mrc_plane_once(tmp_path, monkeypatch):
    from collections import Counter

    source = tmp_path/"source.pdf"
    _, words, _ = _fixture(source, "mrc", ocr=True)
    reads = Counter()
    decode = overlay.decode_pixels

    def count(doc, xref):
        reads[xref] += 1
        return decode(doc, xref)

    monkeypatch.setattr(overlay, "decode_pixels", count)
    with pdf.open(source) as doc:
        window = clone_edit.upright_window(doc, 1, words[0][1], 8)
        assert reads == {xref: 1 for xref, _, _ in window.sources}
        assert set(window.layers) == {"mask", "fg", "bg"}
        reads.clear()
        reopened = clone_edit.reopen_window(doc, window)
        assert reads == {xref: 1 for xref, _, _ in reopened.sources}
        assert window.revision == reopened.revision


@pytest.mark.parametrize("writer", ["clone", "reflow"])
def test_oblique_native_baseline_moves_trailing_comma(tmp_path, writer):
    source, tilted, dest = (tmp_path/name for name in ("original.pdf", "tilted.pdf", "result.pdf"))
    clean, words, _ = _fixture(source, "ccitt")
    y, x = np.indices(clean.shape)
    slope = math.tan(math.radians(2))
    offset = np.rint(x*slope).astype(int)
    with overlay.open_copy(str(source), str(tilted)) as doc:
        xref = doc[0].get_images()[0][0]
        native = overlay.decode_pixels(doc, xref)
        overlay.reencode_in_place(doc, xref, native[(y-offset) % clean.shape[0], x])
        overlay.save_incremental(doc)
    hint = words[0][1] + (0, round(words[0][1].x0*slope), 0, round(words[0][1].x1*slope))
    with overlay.open_copy(str(tilted), str(dest)) as doc:
        if writer == "clone":
            report = clone_edit.edit_printed_document(doc, 1, hint, "older print", align="left", reflow=True, ocr=False)
        else:
            report = reflow.edit_scan_document(doc, 1, hint, "older print", align="left", use_ocr=False)
        gate, = report["scan_gate"]
        moves = {m.shift for m in gate.plan.moves}
        assert len(moves) == 1
        dx, dy = moves.pop()
        assert dy == round(dx*slope) > 0
        overlay.save_incremental(doc)
    sy, sx = np.nonzero((clean < 160) & (x >= 76))
    with pdf.open(dest) as saved:
        bits = _samples(saved, "ccitt")[0]
        assert np.all(bits[sy+offset[sy, sx]+dy, sx+dx] == 0)
    assert dest.read_bytes().startswith(tilted.read_bytes())

def _page_mask(window, plan, shape):
    allowed = np.zeros(shape, bool)
    x, y = window.origin
    h, w = window.shape
    allowed[y:y+h, x:x+w] = plan.permitted
    return allowed


def test_stationary_clone_preserves_textured_paper(tmp_path):
    src, dst = tmp_path/"stock.pdf", tmp_path/"edited.pdf"
    _, words, _ = _fixture(src, "flate", textured=True)
    with overlay.open_copy(src, dst) as doc:
        raw, = _samples(doc, "flate")
        result = clone_edit.edit_printed_document(doc, 1, words[0][1], "odd", ocr=False)
        gate, = result["scan_gate"]
        assert not gate.plan.moves
        allowed = _page_mask(gate.before, gate.plan, raw.shape)
        overlay.save_incremental(doc)
    with pdf.open(dst) as doc:
        after, = _samples(doc, "flate")
        assert np.any(after != raw)
        np.testing.assert_array_equal(after[~allowed], raw[~allowed])


@pytest.mark.parametrize("writer", ["clone", "reflow"])
def test_stroke_through_target_keeps_peers_on_baseline(tmp_path, writer):
    src = tmp_path/"stroke.pdf"
    _, words, _ = _fixture(src, "flate", textured=True, stroke=True)
    with pdf.open(src) as doc:
        if writer == "clone":
            report = clone_edit.edit_printed_document(doc, 1, words[0][1], "older print",
                                                      ocr=False, reflow=True, align="left")
        else:
            report = reflow.edit_scan_document(doc, 1, words[0][1], "older print", use_ocr=False, align="left")
        gate, = report["scan_gate"]
        assert gate.plan.moves
        assert all(dx > 0 and dy == 0 for dx, dy in (m.shift for m in gate.plan.moves))
        after = clone_edit.reopen_window(doc, gate.before)
        pen = Image.new("1", (640, 144))
        ImageDraw.Draw(pen).line((29, 39, 71, 85), fill=1, width=2)
        sy, sx = np.nonzero(np.asarray(pen))
        x, y = gate.before.origin
        assert gate.plan.registration.foreign[sy-y, sx-x].all()
        np.testing.assert_array_equal(after.layers["image"][sy-y, sx-x], gate.before.layers["image"][sy-y, sx-x])
        outside = ~gate.plan.permitted
        np.testing.assert_array_equal(after.layers["image"][outside], gate.before.layers["image"][outside])


def _render_strip(path, zoom, engine, native_h, y0, y1):
    """Read a strip at native scan resolution or a multiple of it."""
    unit = 72/200
    if engine == "PDFium":
        with pdfium.PdfDocument(path) as doc:
            page = doc[0]
            # Give PDFium the exact native device grid. Its scale convenience
            # API ceils the PDF MediaBox floats independently in x and y.
            width = round(page.get_width()/unit)*zoom
            bitmap = pdfium.PdfBitmap.new_native(width, (y1-y0)*zoom, pdfium.raw.FPDFBitmap_BGR)
            bitmap.fill_rect((255, 255, 255, 255), 0, 0, bitmap.width, bitmap.height)
            pdfium.raw.FPDF_RenderPageBitmap(bitmap, page, 0, -y0*zoom, width, native_h*zoom, 0, 0)
            return bitmap.to_numpy().copy()
    with pdf.open(path) as doc:
        page = doc[0]
        pix = page.get_pixmap(matrix=pdf.Matrix(zoom/unit, zoom/unit),
                              clip=pdf.Rect(0, y0*unit, page.rect.width, y1*unit), alpha=False)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)


@pytest.mark.parametrize("colour", [False, True])
def test_jpeg_move_after_move_on_textured_paper(tmp_path, colour):
    src = tmp_path/"source.pdf"
    clean, words, _ = _fixture(src, "jpeg", textured=True, colour=colour, a4=True)
    hint = words[0][1]
    old_crop = None
    for i, text in enumerate(("older print", "older printed record")):
        dst = tmp_path/f"edited-{i}.pdf"
        with overlay.open_copy(src, dst) as doc:
            page = doc[0]
            before_versions = doc.version_count
            result = clone_edit.edit_printed_document(doc, 1, hint, text, align="left", reflow=True, ocr=False)
            gate, = result["scan_gate"]
            assert gate.plan.moves and all(m.shift[0] > 0 for m in gate.plan.moves)
            allowed = _page_mask(gate.before, gate.plan, clean.shape)
            hint = next(pdf.Rect(w[:4]) for w in page.get_text("words") if w[4] == "older")
            overlay.save_incremental(doc)
        assert dst.read_bytes().startswith(src.read_bytes())
        with pdf.open(dst) as doc:
            assert doc.version_count == before_versions+1
            stock, *surfaces = doc[0].get_image_info(xrefs=True)
            placement, = clone_edit.placements(doc[0])
            _, (current,) = clone_edit._jpeg_parts(doc, placement.xref)
            surface, = [info for info in surfaces if info["xref"] == current]
            grid = 16 if colour else 8
            ys, xs = np.nonzero(allowed)
            expected = pdf.IRect(xs.min()//grid*grid, ys.min()//grid*grid,
                                 (xs.max()//grid+1)*grid, (ys.max()//grid+1)*grid)
            if old_crop is not None:
                expected |= old_crop
            assert tuple(clone_edit._crop_box(doc, surface["xref"])) == tuple(expected)
            assert (surface["width"], surface["height"]) == (expected.width, expected.height)
            assert stock["width"] == clean.shape[1] and stock["height"] == clean.shape[0]
            old_crop = expected
            assert dst.stat().st_size-src.stat().st_size < 2*expected.width*expected.height*(3 if colour else 1)+10000
            after = clone_edit.reopen_window(doc, gate.before)
            orig = gate.before.layers["image"]
            edited = after.layers["image"]
            np.testing.assert_array_equal(edited[~gate.plan.permitted], orig[~gate.plan.permitted])
            for move in gate.plan.moves:
                c = gate.plan.registration.clusters[move.cluster]
                sy, sx = np.nonzero(c.mask)
                sy += c.bbox[1]
                sx += c.bbox[0]
                core = orig[sy, sx].max(axis=1) < 110
                assert core.any()
                dx, dy = move.shift
                np.testing.assert_array_equal(edited[sy[core]+dy, sx[core]+dx], orig[sy[core], sx[core]])
        for engine in ("PDFium", "MuPDF"):
            for zoom in (1, 2):
                # Compare the full sheet. The print and both old/new footprints
                # fit within the first 144 scan rows on the fixture.
                for top, bottom in ((0, 144), (144, clean.shape[0])):
                    before = _render_strip(src, zoom, engine, clean.shape[0], top, bottom)
                    saved = _render_strip(dst, zoom, engine, clean.shape[0], top, bottom)
                    if top:
                        np.testing.assert_array_equal(saved, before)
                    else:
                        same = np.all(saved == before, axis=2)
                        mask = np.repeat(np.repeat(allowed[:bottom], zoom, axis=0), zoom, axis=1)
                        outside = np.ones_like(same)
                        outside[:mask.shape[0], :mask.shape[1]] &= ~mask[:same.shape[0], :same.shape[1]]
                        assert same[outside].all(), (engine, zoom, i, (~same & outside).sum())
        src = dst

@pytest.mark.parametrize("hidden_mismatch", [False, True])
def test_failed_ruled_cell_preflight_is_total(tmp_path, monkeypatch, hidden_mismatch):
    from types import SimpleNamespace
    from pdf_patch import scan_writer
    from pdf_patch.scan_types import ScanRefusal

    path = tmp_path/"source.pdf"
    _, words, _ = _fixture(path, "ccitt", ocr=hidden_mismatch)
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(kwargs["layer_rect"])
        raise ValueError("unmatched selection")

    monkeypatch.setattr(reflow, "plan_scan_line_shift", unavailable)
    op = SimpleNamespace(page=1, rect=words[0][1], value="odd", scope="word")
    layer = tuple(words[-1][1]) if hidden_mismatch else None
    with pdf.open(path) as doc:
        if hidden_mismatch:
            with pytest.raises(ScanRefusal) as error:
                scan_writer.edit_scan(doc, op, layer, "old")
            assert error.value.code == "ambiguous_target" and not doc.is_dirty
        else:
            assert scan_writer.edit_scan(doc, op, None, "old")["scan_gate"]
    assert calls == [layer]


@pytest.mark.parametrize("quiet", [True, False])
def test_bar_train_requires_quiet_stock_on_both_sides(quiet):
    pixels = np.full((76, 180, 3), 230, np.uint8)
    for x in range(12 if quiet else 0, 168, 4):
        pixels[6:39, x:x+2] = 24
    assert clone_edit._barcode_band(pixels, 53, 106, 10, 46, 19) == (39 if quiet else None)


def test_lossy_mrc_colour_and_unaligned_conflict(tmp_path):
    from pdf_patch import scan_move
    from pdf_patch.scan_types import Move, ScanRefusal

    path, output = tmp_path/"source.pdf", tmp_path/"edited.pdf"
    _, words, _ = _fixture(path, "mrc", jpeg_fg=True)
    with overlay.open_copy(path, output) as doc:
        report = reflow.edit_scan_document(doc, 1, words[0][1], "older print", use_ocr=False, align="left")
        gate, = report["scan_gate"]
        reg = gate.plan.registration
        misaligned = tuple(Move(m.cluster, (m.shift[0]+1, m.shift[1])) for m in gate.plan.moves)
        with pytest.raises(ScanRefusal) as error:
            scan_move.transplant(gate.before, misaligned, reg)
        assert error.value.code == "neighbour_risk" and error.value.detail["reason"] == "foreground_cell_conflict"
        overlay.save_incremental(doc)
    with pdf.open(output) as doc:
        saved = clone_edit.reopen_window(doc, gate.before)
        for move in gate.plan.moves:
            sy, sx, dy, dx = scan_move._indices(reg, move)
            orig = gate.before.layers["fg"][scan_move.layer_indices(gate.before, "fg", sy, sx)]
            result = saved.layers["fg"][scan_move.layer_indices(saved, "fg", dy, dx)]
            np.testing.assert_array_equal(result, orig)
