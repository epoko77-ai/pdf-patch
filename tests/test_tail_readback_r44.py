from types import SimpleNamespace

import pytest

from pdf_patch import scan_face, scan_tail, scancheck, session
from scan_fixtures import build_scan_fixture


@pytest.mark.parametrize("parent_passes", [False, True])
def test_failed_tail_restarts_only_its_layout_with_parent_face_readback(parent_passes):
    passing = dict(ok=True, failures=[])
    failing = dict(ok=False, failures=[dict(code="style_mismatch", metric="baseline")])
    attempts = []

    @scan_face.verified_writes
    def publish():
        with scan_face.checked_edit():
            assert not scan_face.tail_disabled()
        with scan_face.checked_edit():
            tail = None if scan_face.tail_disabled() else object()
            incumbent = scan_face.use_incumbent()
            attempts.append((tail is not None, incumbent))
            plan = SimpleNamespace(tail=tail, switched_face=not incumbent)
            verdict = passing if tail is None and incumbent and parent_passes else failing
            scan_face.readback([SimpleNamespace(plan=plan)], verdict)
            return verdict

    assert scan_face.tail_disabled()  # No unpublished stage for direct in-memory edits.
    assert publish() == (passing if parent_passes else failing)
    expected = [(True, False), (False, False), (False, True)]
    if not parent_passes:
        expected.append((False, False))
    assert attempts == expected


def test_reopened_word_uses_its_placement_frame_while_tail_follows_baseline(tmp_path, monkeypatch):
    fixture = build_scan_fixture("ccitt_skew2", scenario="horizontal", with_ocr=True,
                                 page_size_pt=(460., 240.))
    source = fixture.write(tmp_path / "source.pdf")
    mid = tmp_path / "mid.pdf"
    formed = fixture.word("formed", line=0)
    first = session.apply(source, mid, [
        session.TextEdit(1, list(formed.rect_pt), "formulated", "edit_printed", scope="word")
    ])[0]
    dx = first["shift_pt"]
    rect = [p + (dx if i % 2 == 0 else -.0349 * dx)
            for i, p in enumerate(fixture.word("in", line=0).rect_pt)]

    # Exercise the placement path with an independently supplied reservation.
    # Two source letters by themselves cannot certify a fixed cell pitch.
    monkeypatch.setattr(scan_tail, "source_growth", lambda source, old, new, required: required)
    check = scancheck.check
    checked = []

    def observe(before, after, plan):
        verdict = check(before, after, plan)
        if plan.tail is not None:
            checked.append((plan, verdict))
        return verdict

    monkeypatch.setattr(scancheck, "check", observe)
    session.apply(mid, tmp_path / "output.pdf", [
        session.TextEdit(1, rect, "inside", "edit_printed", scope="word")
    ])
    assert len(checked) == 1
    plan, verdict = checked[0]
    assert plan.registration.frame.skew == 0.  # One outgoing peer cannot fit a local baseline.
    assert plan.moves[0].shift[1] == round(plan.moves[0].shift[0] * plan.tail.slope) < 0
    assert verdict.ok, verdict.failures
