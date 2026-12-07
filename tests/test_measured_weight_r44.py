"""A weight correction must be triggered and accepted by independent saved ink."""
from types import SimpleNamespace

import numpy as np

from pdf_patch import scan_face, scan_synth, scancheck


def test_width_uses_same_letter_before_proportional_class_transfer():
    line = SimpleNamespace(advances=(("H", 31), ("I", 13), ("X", 24), ("X", 26)))
    assert scan_face._peer_advance(line, "X", "hebo") == 25
    assert scan_face._peer_advance(line, "x", "hebo") is None
    assert scan_synth.advance_tolerance(25) == 2.25


def test_missing_peers_leave_the_rendered_parent_object_untouched():
    glyph = scan_synth.Glyph(np.ones((10, 5)), 0, -10, 6., "helv")
    frame = SimpleNamespace(glyph_rot=0, advance="x")
    writer = SimpleNamespace(source_registration=SimpleNamespace(frame=frame),
                             source_window=None, stroke_line=None)

    @scan_face.verified_writes
    def publish():
        with scan_face.checked_edit():
            return scan_face.measured_draw(writer, "X", glyph)
    assert publish() is glyph


def test_rotated_column_measures_upright_stems_and_excludes_requested_letter():
    # Each upright H has 2-pixel vertical stems. On the source grid the
    # registered glyphs have been turned clockwise by the column compositor.
    upright = np.zeros((14, 10), bool)
    upright[:, 1:3] = upright[:, 7:9] = True
    upright[6:8, 1:9] = True
    source = np.rot90(upright, k=1)
    depth = np.zeros((10, 48), np.float32)
    parts = {}
    for i, x in enumerate((0, 16, 32)):
        depth[:, x:x+14] = source*255
        parts[i,] = SimpleNamespace(bbox=(x, 0, x+14, 10), mask=source)
    frame = SimpleNamespace(glyph_rot=90, advance="x")
    reg = SimpleNamespace(snapped=(0, 0, 46, 10), own=depth > 0, frame=frame)
    window = SimpleNamespace(page=1, origin=(0,0), revision="column")
    writer = SimpleNamespace(source_window=window, metrics=SimpleNamespace(samples_per_xheight=14.))

    @scan_face.verified_writes
    def publish():
        with scan_face.checked_edit():
            scan_face.observe_column(window, reg, list("HHX"), parts, depth)
            return scan_face._column_line(writer, "X", scan_face._line_key(window, reg))
    result = publish()
    assert result.evidence.peers == (("H",2.), ("H",2.))
    assert result.advances == (("H",16),)


def test_failed_saved_width_discards_the_trial_and_publishes_the_parent():
    ref = scancheck.RegisteredStroke(4., 1., (("H", 4.),))
    reg = SimpleNamespace(snapped=(0, 0, 13, 18), clusters=())
    before = SimpleNamespace(page=1, origin=(0, 0))
    plan = SimpleNamespace(registration=reg, placements=(("X", reg.snapped),),
                           moves=(), switched_face=False)
    source = scan_face._StrokeLine(scan_face._line_key(before, reg), ref, (("X", 10),), {})
    sequence = []

    @scan_face.verified_writes
    def publish():
        with scan_face.checked_edit():
            edit = scan_face._edit.get()
            key = (source.key, "X")
            changed = bool(edit.requests)
            edit.draws[key] = (source, {"face": "hebo"} if changed else None)
            sequence.append(changed)
            # Both glyphs pass the existing overall writer verdict, and the
            # revised stroke is correct. Its saved ink is nevertheless wider.
            reading = dict(char="X", placement=0, status="measured", components=1,
                           within_tolerance=changed, ink_width=10+int(changed), ink_height=12)
            verdict = dict(ok=True, failures=[], stroke_readback=[reading])
            scan_face.readback([SimpleNamespace(before=before, plan=plan)], verdict)
            return verdict
    assert not publish()["stroke_readback"][0]["within_tolerance"]
    assert sequence == [False, True, False]
