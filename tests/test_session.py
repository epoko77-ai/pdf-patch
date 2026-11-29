"""Applicant saves, recovery from issued bytes and provenance order."""

from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest

from pdf_patch import overlay, policy, session, stamp, ui, verify
from pdf_patch.assets import samples
from pdf_patch.fields import Field, detect_fields


ASSETS = Path(samples.__file__).parent


def test_entries_and_marks_write_once_and_resume(tmp_path):
    src = ASSETS / samples.SAMPLES["native"]
    with pymupdf.open(src) as doc:
        name, check, *rest = detect_fields(doc, 0, signatures=True)
    sign = rest[-1]
    rules = [policy.PolicyField(label, 1, field.rect, kind, required) for field, label, kind, required in
             [(name, "Name", "text", True), (check, "Accepted", "checkbox", False), (sign, "Signature", "text", False)]]
    issued = tmp_path / "issued.pdf"
    policy.embed(src, issued, policy.create_from_fields(src, rules))
    submitted = tmp_path / "submitted.pdf"
    seal, _ = stamp.extract_stamp(ASSETS / samples.SEAL)
    strokes = stamp.signature_path([[(3, 12), (15, 3), (24, 8)]])
    box = pymupdf.Rect(sign.rect)
    seal_box = list(pymupdf.Rect(box.x1 - 15, box.y0, box.x1, box.y1))
    signature_box = list(pymupdf.Rect(box.x0, box.y0, box.x0 + 40, box.y1))
    ops = [session.Mark(1, seal_box, seal), session.Entry(name, "Earlier Name"),
           session.Mark(1, signature_box, strokes),
           session.Entry(Field(check.id, 1, "checkbox", check.rect), "v")]
    with patch.object(overlay, "open_copy", wraps=overlay.open_copy) as opened, \
         patch.object(overlay, "write_raster_log", wraps=overlay.write_raster_log) as logged, \
         patch.object(overlay, "save_incremental", wraps=overlay.save_incremental) as saved:
        session.apply(issued, submitted, ops)
        assert opened.call_count == logged.call_count == saved.call_count == 1
        assert [e["mode"] for e in logged.call_args.args[1]] == ["stamp", "fill", "stamp", "fill"]
    base = issued.read_bytes()
    original_submission = submitted.read_bytes()
    assert original_submission.startswith(base)
    with pymupdf.open(submitted) as doc:
        assert "Earlier Name" not in doc.get_xml_metadata()
    audit = verify.verify(submitted, max_revisions=1)
    assert audit["status"] == "pass", audit["violations"]
    assert audit["revisions"]["post_policy_count"] == 1
    assert audit["logs"]["post_policy_count"] == 4

    edited = tmp_path / "edited.pdf"
    s = ui.Session(str(submitted), str(edited), allow_ocr=False)
    try:
        assert s.info()["can_resume"]
        with pytest.raises(ui.UIError):
            s.set_value(name.id, "Changed")
        restored = s.resume()
        assert Path(s.src).read_bytes() == base
        assert restored["values"] == {name.id: "Earlier Name", check.id: "v"}
        assert not restored["marked"] and not restored["can_resume"]
        s.set_value(name.id, "Current Name")
        s.save()
        assert edited.read_bytes() == s.download_bytes()[0]
        assert edited.read_bytes().startswith(base)
        assert submitted.read_bytes() == original_submission
        with pymupdf.open(edited) as doc:
            assert doc[0].search_for("Current Name") and not doc[0].search_for("Earlier Name")
            assert not doc[0].get_images()
        audit = verify.verify(edited, max_revisions=1)
        assert audit["status"] == "pass", audit["violations"]
        assert audit["revisions"]["post_policy_count"] == 1
        assert all(f["filled"] for f in audit["fields"][:2])
        s.set_value(name.id, "")
        s.set_value(check.id, "")
        empty, _ = s.download_bytes()
        with pymupdf.open(stream=empty) as doc, pymupdf.open(issued) as dist:
            assert doc.version_count == dist.version_count + 1
            assert doc[0].get_pixmap().samples == dist[0].get_pixmap().samples
    finally:
        s.close()


def test_failed_composition_keeps_previous_output(tmp_path):
    src = ASSETS / samples.SAMPLES["native"]
    out = tmp_path / "existing.pdf"
    out.write_bytes(b"previous")
    seal, _ = stamp.extract_stamp(ASSETS / samples.SEAL)
    with pymupdf.open(src) as doc:
        field = detect_fields(doc, 0)[0]
    with pytest.raises(ValueError):
        session.apply(src, out, [session.Entry(field, "draft"), session.Mark(1, [-1, 1, 2, 3], seal)])
    assert out.read_bytes() == b"previous"


@pytest.mark.parametrize("name", ["mandate.pdf", "mandate-scan.pdf", "form01-native.pdf", "form02-scan-jpeg300.pdf",
                                  "form03-scan-ccitt200.pdf", "form04-scan-jpeg300-ocr.pdf"])
def test_signature_blank_on_sample_and_forms(name, forms_dir):
    path = (ASSETS if name.startswith("mandate") else forms_dir) / name
    with pymupdf.open(path) as doc:
        fields = detect_fields(doc, 0, signatures=True)
        sign, = [f for f in fields if f.kind == "sign"]
        assert sign.id == fields[-1].id
        assert sign.rect[2] <= sign.style["sign_marker"][0] + 2


@pytest.mark.parametrize("marker", ["(인)", "(서명 또는 인)", "서명"])
def test_signature_markers_on_ruled_lines(marker):
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=140)
        page.insert_text((15, 65), "이름", fontname="korea", fontsize=12)
        page.draw_line((55, 68), (178, 68))
        page.insert_text((182, 65), marker, fontname="korea", fontsize=12)
        sign, = [f for f in detect_fields(doc, 0, signatures=True) if f.kind == "sign"]
        assert pymupdf.Rect(sign.rect).contains((100, 60))


def test_scan_erase_text_and_check_share_revision(forms_dir, tmp_path):
    src = forms_dir / "form04-scan-jpeg300-ocr.pdf"
    with pymupdf.open(src) as doc:
        fields = detect_fields(doc, 0)
    name, check = fields[0], next(f for f in fields if f.kind == "checkbox")
    out = tmp_path / "scan.pdf"
    ops = [session.Entry(name, "Kim", erase=True), session.Entry(check, "v")]
    session.apply(src, out, ops)
    with pymupdf.open(out) as submitted, pymupdf.open(src) as original:
        assert submitted.version_count == original.version_count + 1
        assert submitted[0].search_for("Kim")
        xmp = submitted.get_xml_metadata()
        assert "Kim" not in xmp and "erase+fill" in xmp and "changedRegion" in xmp
