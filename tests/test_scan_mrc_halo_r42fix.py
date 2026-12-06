"""Clearing and moving print acts on its backing-layer impression on the native grid."""
import cv2
import numpy as np
import pytest

from pdf_patch import scan_move
from pdf_patch.scan_types import Cluster, Frame, Move, Registration, Window


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_mrc_moves_impression_and_preserves_stationery(scale):
    mask = np.zeros((72, 252), bool)
    clusters = []
    for x, kind in [(18, "own"), (78, "peer"), (192, "peer")]:
        patch = mask[24:45, x:x+15]
        patch[:, :5] = True
        patch[:, -5:] = True
        patch[8:13, :] = True
        clusters.append(Cluster((x, 24, x+15, 45), patch.copy(), kind, len(clusters)))
    identity = (1., 0., 0., 1., 0., 0.)
    backing_grid = (float(scale), 0., 0., float(scale), 0., 0.)
    h, w = np.array(mask.shape)//scale
    opacity = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    impression = np.rint(70*cv2.GaussianBlur(opacity, (3, 3), .8)).astype(np.uint8)
    paper = np.full((h, w), 235, np.uint8)
    paper[:, 230//scale:237//scale] = 165
    original = paper-impression
    window = Window(1, mask.shape, (), {"mask": mask, "bg": original}, "mask",
                    {"mask": identity, "bg": backing_grid}, "mrc", False, identity,
                    (0, 0), "test", ())
    own = np.zeros_like(mask)
    own[:, :50] = mask[:, :50]
    reg = Registration(Frame("x", 1, 0, 0.), (24, 45), mask.astype(np.int32), own,
                       np.zeros_like(mask), tuple(clusters), clusters[0].bbox, False, (),
                       "left", {})
    moved = scan_move.transplant(window, (Move(1, (48, 0)),), reg)
    expected = paper.copy()
    expected[:, 180//scale:225//scale] = original[:, 180//scale:225//scale]
    expected[:, 114//scale:156//scale] -= impression[:, 66//scale:108//scale]
    np.testing.assert_array_equal(moved.layers["bg"], expected)
    np.testing.assert_array_equal(window.layers["bg"], original)


def test_saved_mrc_backing_tracks_rigid_suffix(tmp_path):
    import io
    import pymupdf
    from PIL import Image, ImageDraw, ImageFont
    from pdf_patch import clone_edit, overlay

    width, height = 500, 96
    words = ("MINT", "RIVER", "PLAIN")
    font = ImageFont.truetype(io.BytesIO(pymupdf.Font("helv").buffer), 28)
    front = Image.new("L", (width, height))
    x, boxes = 24, []
    for word in words:
        body = Image.new("L", front.size)
        ImageDraw.Draw(body).text((x, 60), word, font=font, anchor="ls", fill=255)
        front.paste(255, mask=body)
        boxes.append(pymupdf.Rect(body.getbbox()))
        x = round(boxes[-1].x1)+12
    mask = np.asarray(front) >= 127
    paper = 235-cv2.GaussianBlur(70*mask.astype(np.float32), (3, 3), .75).round().astype(np.uint8)
    src, dst = tmp_path/"mrc.pdf", tmp_path/"saved.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=width, height=height)
        def image(data, options):
            return overlay.new_stream_object(doc, f"<< /Type /XObject /Subtype /Image /Width {width} "
                                             f"/Height {height} {options} >>", data.tobytes(), compress=True)
        bg = image(paper, "/ColorSpace /DeviceGray /BitsPerComponent 8")
        mx = image(np.packbits(~mask, axis=1), "/ImageMask true /BitsPerComponent 1 /Decode [0 1]")
        fg = image(np.full(mask.shape, 32, np.uint8), f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Mask {mx} 0 R")
        doc.xref_set_key(page.xref, "Resources", f"<< /XObject << /Bg {bg} 0 R /Fg {fg} 0 R >> >>")
        content = overlay.new_stream_object(doc, "<< >>", f"q {width} 0 0 {height} 0 0 cm /Bg Do /Fg Do Q".encode())
        doc.xref_set_key(page.xref, "Contents", f"{content} 0 R")
        for word, box in zip(words, boxes):
            overlay.insert_hidden_text(page, box, word)
        doc.save(src)
    with overlay.open_copy(src, dst) as doc:
        report = clone_edit.edit_printed_document(doc, 1, boxes[0], "MINTMINT", ocr=False,
                                                  reflow=True, source_word="MINT")
        gate, = report["scan_gate"]
        overlay.save_incremental(doc)
    with pymupdf.open(dst) as doc:
        after = clone_edit.reopen_window(doc, gate.before)
    expected = gate.before.layers["bg"].copy()
    assert len(gate.plan.moves) == 2
    patches = []
    for move in gate.plan.moves:
        l, t, r, b = gate.plan.registration.clusters[move.cluster].bbox
        # Each optical halo is exactly one native sample wider than the mask.
        src_box = (l-1, t-1, r+1, b+1)
        patch = expected[scan_move._slice(src_box)].copy()
        expected[scan_move._slice(src_box)] = 235
        dx, dy = move.shift
        patches.append(((l-1+dx, t-1+dy, r+1+dx, b+1+dy), patch))
    for box, patch in patches:
        expected[scan_move._slice(box)] = patch
    np.testing.assert_array_equal(after.layers["bg"], expected)


def test_backing_paper_rule_under_type_has_no_glyph_impression():
    rows, cols = np.indices((80, 144))
    mask = (rows >= 27) & (rows < 47) & (cols > 24) & (cols < 89) & (cols % 8 < 3)
    # A horizontal shadow is exactly aligned to this line but has no optical
    # association with the alternating stems. Its own ink must remain fixed.
    stock = np.where((rows >= 26) & (rows < 50), 190, 225).astype(np.uint8)
    identity = (1., 0., 0., 1., 0., 0.)
    box = scan_move._bounds(mask)
    window = Window(1, mask.shape, (), {"mask": mask, "bg": stock}, "mask",
                    {"mask": identity, "bg": identity}, "mrc", False, identity, (0, 0), "test", ())
    reg = Registration(Frame("x", 1, 0, 0.), (27, 47), mask.astype(np.int32), mask,
                       np.zeros_like(mask), (), box, False, (), "left", {})
    output = scan_move.transplant(window, (), reg)
    assert not output.layers["mask"].any()
    np.testing.assert_array_equal(stock, output.layers["bg"])


def test_raster_backing_sample_excludes_the_overprinted_foreground(tmp_path):
    import pymupdf
    from pdf_patch import clone_edit
    from test_scan_writer_r40 import _fixture

    path = tmp_path / "backing.pdf"
    _, words, _ = _fixture(path, "mrc")
    with pymupdf.open(path) as doc:
        page = doc[0]
        foreground = clone_edit.placements(page)[-1]
        clip = words[0][1]
        shown = page.get_pixmap(clip=clip, colorspace=pymupdf.csRGB)
        assert np.frombuffer(shown.samples, np.uint8).min() < 200
        sampled = clone_edit._mrc_paper_rgb(page, foreground, clip)
    np.testing.assert_array_equal(sampled, np.broadcast_to([246, 240, 231], sampled.shape))
