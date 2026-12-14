"""End-to-end scan editing matrix across encodings, four session states, longer moves, and HTTP UI (R40, owned by B).

Every fixture is generated synthetically in memory by ``tests/scan_fixtures.py`` (never reading
``out/``, ``corpus/`` or gitignored paths) and driven through both ``session.apply`` and the
desktop HTTP UI handler in four states:
1. ``image_only``
2. ``ocr_layer``
3. ``second_edit_other_line``
4. ``second_edit_same_line_reopen``
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
import pytest

from pdf_patch import clone_edit, fonts, overlay, scan_writer, scancheck, session, ui, verify
from pdf_patch.scan_types import GateInput, REFUSAL_CODES, ScanRefusal, Window
from scan_fixtures import FIXTURE_MATRIX_SPECS, ScanFixture, build_scan_fixture
from test_scan_gate_r40 import _synthetic_gray_scene
from test_ui_upload import PORT, TOKEN, _dispatch

ALLOWED_HIDDEN_FONT_NAMES = frozenset({
    "/Helvetica",
    "/Droid Sans Fallback Regular",
    "/Droid#20Sans#20Fallback#20Regular",
})

SCENARIO_EDITS: dict[str, tuple[tuple[str, int, str], tuple[str, int, str], tuple[str, int, str]]] = {
    # (primary_edit, other_line_edit, same_line_second_edit) -> (old_word, line_idx, new_word)
    "horizontal": (("2024", 0, "2042"), ("1420", 1, "1424"), ("Seoul", 0, "Busan")),
    "vertical_kr": (("대한민", 0, "대한법"), ("국민의", 1, "국가의"), ("국헌법", 0, "국민법")),
    "struck_word": (("2024", 0, "2042"), ("4202", 1, "4240"), ("cancelled", 0, "confirmed")),
    "beside_rule": (("2024", 0, "2042"), ("4202", 1, "4240"), ("건수", 0, "합계")),
}


def _font_file_streams(doc: pymupdf.Document) -> dict[int, tuple[str, str]]:
    out: dict[int, tuple[str, str]] = {}
    for x in range(1, doc.xref_length()):
        for key in ("FontFile", "FontFile2", "FontFile3"):
            t, _ = doc.xref_get_key(x, key)
            if t != "null":
                _, fn = doc.xref_get_key(x, "FontName")
                out[x] = (key, fn)
    return out


def _all_font_snapshots(doc: pymupdf.Document) -> dict[int, tuple[str, bytes]]:
    snaps: dict[int, tuple[str, bytes]] = {}
    for pno in range(doc.page_count):
        for f in doc[pno].get_fonts(full=True):
            fxref = f[0]
            if fxref and fxref not in snaps:
                snaps[fxref] = (doc.xref_object(fxref), doc.extract_font(fxref)[3])
    return snaps


def _assert_pdf_and_patent_invariants(
    src_bytes: bytes,
    dst_bytes: bytes,
    *,
    expected_new_texts: list[str],
    forbidden_xmp_texts: list[str],
    gate_reports: list[dict],
    expected_writers: tuple[str, ...] = ("clone", "reflow"),
) -> None:
    # 1. Original byte prefix preserved.
    assert dst_bytes.startswith(src_bytes), "output PDF must preserve input bytes as exact prefix"

    # 2. Exactly one appended revision per apply.
    revs_before, _ = verify._parse_revision_chain(src_bytes)
    revs_after, _ = verify._parse_revision_chain(dst_bytes)
    assert len(revs_after) == len(revs_before) + 1

    with pymupdf.open(stream=src_bytes, filetype="pdf") as orig, pymupdf.open(stream=dst_bytes, filetype="pdf") as edited:
        assert edited.version_count == orig.version_count + 1
        assert edited.embfile_count() == orig.embfile_count()

        orig_ff = _font_file_streams(orig)
        orig_fonts = _all_font_snapshots(orig)

        # 3. XMP edit-printed entry with only allowed tags and zero text/value leakage.
        xmp = edited.get_xml_metadata() or ""
        assert "<pdfpatch:mode>edit-printed</pdfpatch:mode>" in xmp
        xml_start = xmp.find("<x:xmpmeta")
        xml_end = xmp.rfind("</x:xmpmeta>")
        assert xml_start >= 0 and xml_end > xml_start
        root = ET.fromstring(xmp[xml_start : xml_end + len("</x:xmpmeta>")])
        ns = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "p": "urn:pdf-patch:ns:1.0"}
        items = root.findall(".//p:Log/rdf:Seq/rdf:li", ns)
        assert items and any(li.findtext("p:mode", "", ns) == "edit-printed" for li in items)
        allowed_tags = {f"{{urn:pdf-patch:ns:1.0}}{t}" for t in ("when", "page", "rect", "mode", "tool")}
        for li in items:
            assert {child.tag for child in li} <= allowed_tags
            assert li.findtext("p:mode", "", ns) == "edit-printed"
            assert int(li.findtext("p:page", "0", ns)) >= 1
            coords = [float(v) for v in li.findtext("p:rect", "", ns).split()]
            assert len(coords) == 4
            assert li.findtext("p:tool", "", ns).startswith("pdf-patch")
        for ch_reg in root.findall(".//p:changedRegion", ns):
            parsed_reg = json.loads(ch_reg.text or "[]")
            assert isinstance(parsed_reg, list)
            for reg_entry in parsed_reg:
                assert set(reg_entry.keys()) <= {"xref", "pixels", "page_rect"}

        # Check all parsed XMP element texts (excluding standard protocol constants) never contain old/new strings.
        xmp_values = [
            (elem.text or "").strip()
            for elem in root.iter()
            if (elem.text or "").strip()
            and (elem.text or "").strip() not in ("edit-printed", "fill")
            and not (elem.text or "").strip().startswith("pdf-patch")
        ]
        for secret in forbidden_xmp_texts:
            if not secret:
                continue
            if any(c not in "0123456789abcdefABCDEF.- " for c in secret):
                assert all(secret not in val for val in xmp_values), f"XMP value leaked text {secret!r}"
                if len(secret) >= 4 and secret not in ("begin", "meta"):
                    assert secret not in xmp, f"XMP raw packet leaked text {secret!r}"

        # 4. Zero Type3 fonts anywhere in the document.
        for pno in range(edited.page_count):
            for f in edited[pno].get_fonts(full=True):
                assert f[2] != "Type3", f"unexpected Type3 font created: {f}"

        # 5. Newly added FontFile* streams belong strictly to stock hidden faces.
        after_ff = _font_file_streams(edited)
        for desc_xref, (key, fname) in after_ff.items():
            if desc_xref not in orig_ff:
                assert fname in ALLOWED_HIDDEN_FONT_NAMES, (
                    f"unexpected new {key} stream for {fname!r} (xref {desc_xref})"
                )

        # 6. Original font objects and font streams remain byte-identical.
        for fxref, (obj_str, fbuf) in orig_fonts.items():
            assert edited.xref_object(fxref) == obj_str
            assert edited.extract_font(fxref)[3] == fbuf

        # Searchable text updated for every expected replacement.
        page_text_compact = "".join(edited[0].get_text().split())
        for txt in expected_new_texts:
            compact_txt = "".join(txt.split())
            assert edited[0].search_for(txt) or compact_txt in page_text_compact, (
                f"expected {txt!r} searchable on edited page"
            )

    # 7. Gate verdict & writer identity recorded and serializable for every scan operation (live plans, never no_plan).
    assert gate_reports, "missing scan operation reports"
    for rep in gate_reports:
        assert "writer" in rep, f"missing writer key in report: {rep.keys()}"
        assert rep["writer"] in expected_writers, f"unexpected writer {rep['writer']!r} not in {expected_writers}"
        assert "scan_gate" in rep, f"missing scan_gate key in report: {rep.keys()}"
        gate = rep["scan_gate"]
        assert gate["status"] in ("ok", "unchecked"), f"unexpected gate failure or missing plan: {gate}"
        assert gate["ok"] is True
        json.dumps(gate)


def _assert_fixture_ground_truth(
    fx: ScanFixture,
    dst_bytes: bytes,
    edited_rects_pt: list[tuple[float, float, float, float]],
    *,
    extra_right_pt: float = 8.0,
) -> None:
    scale = fx.dpi / 72.0
    with pymupdf.open(stream=fx.pdf_bytes, filetype="pdf") as orig, pymupdf.open(
        stream=dst_bytes, filetype="pdf"
    ) as edited:
        mat = pymupdf.Matrix(scale, scale)
        pa = orig[0].get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
        pb = edited[0].get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
        rgb_a = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3).astype(np.int16)
        rgb_b = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3).astype(np.int16)
        diff = np.max(np.abs(rgb_b - rgb_a), axis=2)

        h, w = diff.shape
        any_inside = False
        allowed = np.zeros((h, w), dtype=bool)
        pad_px = 4 if fx.lossless else 18
        extra_px = int(np.ceil(extra_right_pt * scale))
        for rx0, ry0, rx1, ry1 in edited_rects_pt:
            x0 = max(0, int(np.floor(rx0 * scale)) - pad_px)
            y0 = max(0, int(np.floor(ry0 * scale)) - pad_px)
            x1 = min(w, int(np.ceil(rx1 * scale)) + pad_px + extra_px)
            y1 = min(h, int(np.ceil(ry1 * scale)) + pad_px)
            if diff[y0:y1, x0:x1].max(initial=0) > 40:
                any_inside = True
            allowed[y0:y1, x0:x1] = True
        assert any_inside, "expected visible pixel change inside edited target region"

        outside_max = int(diff[~allowed].max(initial=0))
        tol_ext = 0 if fx.lossless else 6
        assert outside_max <= tol_ext, f"exterior pixel diff {outside_max} > {tol_ext}"

        if fx.foreign_mask.any():
            fmask = fx.foreign_mask[:h, :w]
            gray_b = rgb_b.mean(axis=2)
            wiped = int((fmask & (gray_b > 195)).sum())
            assert wiped == 0, f"foreign mark lost {wiped} pixels (erased to paper)"


def _http_call(handler, route: str, payload=None, *, status: int = 200, lang: str = "ko"):
    is_pdf = isinstance(payload, bytes)
    headers = {
        "X-Token": TOKEN,
        "Accept-Language": lang,
        "Content-Type": "application/pdf" if is_pdf else "application/json",
    }
    body = payload if is_pdf else (json.dumps(payload).encode("utf-8") if payload is not None else b"")
    code, resp_headers, raw = _dispatch(
        handler,
        "GET" if payload is None else "POST",
        "/api/" + route,
        headers=headers,
        body=body,
    )
    assert code == status, f"HTTP {code} != {status} on /api/{route}: {raw[:400]!r}"
    if resp_headers.get("content-type", "").startswith("application/json"):
        return json.loads(raw)
    return raw


def _http_edit_word(handler, word_rect_pt: tuple[float, float, float, float], new_value: str) -> dict:
    words = _http_call(handler, "words", {"page": 1})["words"]
    target = pymupdf.Rect(word_rect_pt)
    center = pymupdf.Point(0.5 * (target.x0 + target.x1), 0.5 * (target.y0 + target.y1))
    hit = next(
        (
            w
            for w in words
            if center in pymupdf.Rect(w["rect"])
            and 0.55 <= pymupdf.Rect(w["rect"]).width / max(1.0, target.width) <= 1.55
            and 0.55 <= pymupdf.Rect(w["rect"]).height / max(1.0, target.height) <= 1.55
        ),
        None,
    )
    if hit is not None:
        sel_rect = hit["rect"]
    else:
        padded = target + (-1.5, -1.5, 1.5, 1.5)
        cells = [
            pymupdf.Rect(w["rect"])
            for w in words
            if pymupdf.Point(0.5 * (w["rect"][0] + w["rect"][2]), 0.5 * (w["rect"][1] + w["rect"][3])) in padded
        ]
        if cells:
            union = pymupdf.Rect(cells[0])
            for c in cells[1:]:
                union |= c
            sel_rect = list(union)
        else:
            sel_rect = list(word_rect_pt)
    req: dict = {
        "page": 1,
        "rect": sel_rect,
        "value": new_value,
        "scope": "word",
    }
    if hit is not None and hit.get("layer_rect"):
        req["layer_rect"] = hit["layer_rect"]
    return _http_call(handler, "edit-text", req)


def _expected_matrix_writers(encoding: str, state: str, driver: str) -> tuple[str, ...]:
    # Stationary JPEG with an aligned hidden OCR word can enter _calibrated_scan_word ('reflow');
    # all other matrix edits enter 'clone'.
    if encoding == "jpeg" and state != "image_only":
        return ("reflow", "clone")
    return ("clone",)


def _matrix_params():
    cases = []
    for label, encoding, scenario in FIXTURE_MATRIX_SPECS:
        for state in ("image_only", "ocr_layer", "second_edit_other_line", "second_edit_same_line_reopen"):
            for driver in ("session_apply", "http_ui"):
                marks = ()
                if scenario == "struck_word":
                    marks = (
                        pytest.mark.xfail(
                            strict=True,
                            reason="Needs T2 M1 ownership + foreign-preserving erase for crossing diagonal strikes",
                        ),
                    )
                cases.append(
                    pytest.param(
                        label,
                        encoding,
                        scenario,
                        state,
                        driver,
                        marks=marks,
                        id=f"{label}-{state}-{driver}",
                    )
                )
    return cases


@pytest.mark.parametrize(("label", "encoding", "scenario", "state", "driver"), _matrix_params())
def test_scan_fixture_matrix_e2e(tmp_path: Path, label: str, encoding: str, scenario: str, state: str, driver: str):
    assert "fontTools" not in clone_edit.__dict__

    with_ocr = state != "image_only"
    fx = build_scan_fixture(encoding, scenario=scenario, with_ocr=with_ocr)
    e1, e_other, e_same = SCENARIO_EDITS[scenario]
    w1 = fx.word(e1[0], line=e1[1])
    exp_writers = _expected_matrix_writers(encoding, state, driver)

    if driver == "session_apply":
        src = fx.write(tmp_path / f"{label}_{state}_src.pdf")
        dst = tmp_path / f"{label}_{state}_dst.pdf"
        if state in ("image_only", "ocr_layer"):
            reports = session.apply(
                src, dst, [session.TextEdit(1, list(w1.rect_pt), e1[2], "edit_printed", scope="word")]
            )
            dst_bytes = dst.read_bytes()
            _assert_pdf_and_patent_invariants(
                fx.pdf_bytes,
                dst_bytes,
                expected_new_texts=[e1[2]],
                forbidden_xmp_texts=[e1[0], e1[2]],
                gate_reports=reports,
                expected_writers=exp_writers,
            )
            _assert_fixture_ground_truth(fx, dst_bytes, [w1.rect_pt])

        elif state == "second_edit_other_line":
            w2 = fx.word(e_other[0], line=e_other[1])
            reports = session.apply(
                src,
                dst,
                [
                    session.TextEdit(1, list(w1.rect_pt), e1[2], "edit_printed", scope="word"),
                    session.TextEdit(1, list(w2.rect_pt), e_other[2], "edit_printed", scope="word"),
                ],
            )
            dst_bytes = dst.read_bytes()
            _assert_pdf_and_patent_invariants(
                fx.pdf_bytes,
                dst_bytes,
                expected_new_texts=[e1[2], e_other[2]],
                forbidden_xmp_texts=[e1[0], e1[2], e_other[0], e_other[2]],
                gate_reports=reports,
                expected_writers=exp_writers,
            )
            _assert_fixture_ground_truth(fx, dst_bytes, [w1.rect_pt, w2.rect_pt])

        else:  # second_edit_same_line_reopen
            mid = tmp_path / f"{label}_{state}_mid.pdf"
            rep1 = session.apply(
                src, mid, [session.TextEdit(1, list(w1.rect_pt), e1[2], "edit_printed", scope="word")]
            )
            mid_bytes = mid.read_bytes()
            _assert_pdf_and_patent_invariants(
                fx.pdf_bytes,
                mid_bytes,
                expected_new_texts=[e1[2]],
                forbidden_xmp_texts=[e1[0], e1[2]],
                gate_reports=rep1,
                expected_writers=exp_writers,
            )
            ws = fx.word(e_same[0], line=e_same[1])
            rep2 = session.apply(
                mid, dst, [session.TextEdit(1, list(ws.rect_pt), e_same[2], "edit_printed", scope="word")]
            )
            dst_bytes = dst.read_bytes()
            _assert_pdf_and_patent_invariants(
                mid_bytes,
                dst_bytes,
                expected_new_texts=[e1[2], e_same[2]],
                forbidden_xmp_texts=[e1[0], e1[2], e_same[0], e_same[2]],
                gate_reports=rep2,
                expected_writers=exp_writers,
            )
            _assert_fixture_ground_truth(fx, dst_bytes, [w1.rect_pt, ws.rect_pt])

    else:  # driver == "http_ui"
        ui_session = ui.Session(allow_ocr=False)
        handler = ui.make_handler(ui_session, TOKEN, PORT)
        try:
            _http_call(handler, "upload", fx.pdf_bytes)
            r1 = _http_edit_word(handler, w1.rect_pt, e1[2])
            if state in ("image_only", "ocr_layer"):
                out_bytes = _http_call(handler, "download")
                _assert_pdf_and_patent_invariants(
                    fx.pdf_bytes,
                    out_bytes,
                    expected_new_texts=[e1[2]],
                    forbidden_xmp_texts=[e1[0], e1[2]],
                    gate_reports=[{"scan_gate": r1["scan_gate"], "writer": r1["writer"]}],
                    expected_writers=exp_writers,
                )
                _assert_fixture_ground_truth(fx, out_bytes, [w1.rect_pt])

            elif state == "second_edit_other_line":
                w2 = fx.word(e_other[0], line=e_other[1])
                r2 = _http_edit_word(handler, w2.rect_pt, e_other[2])
                out_bytes = _http_call(handler, "download")
                _assert_pdf_and_patent_invariants(
                    fx.pdf_bytes,
                    out_bytes,
                    expected_new_texts=[e1[2], e_other[2]],
                    forbidden_xmp_texts=[e1[0], e1[2], e_other[0], e_other[2]],
                    gate_reports=[
                        {"scan_gate": r1["scan_gate"], "writer": r1["writer"]},
                        {"scan_gate": r2["scan_gate"], "writer": r2["writer"]},
                    ],
                    expected_writers=exp_writers,
                )
                _assert_fixture_ground_truth(fx, out_bytes, [w1.rect_pt, w2.rect_pt])

            else:  # second_edit_same_line_reopen
                mid_bytes = _http_call(handler, "download")
                _assert_pdf_and_patent_invariants(
                    fx.pdf_bytes,
                    mid_bytes,
                    expected_new_texts=[e1[2]],
                    forbidden_xmp_texts=[e1[0], e1[2]],
                    gate_reports=[{"scan_gate": r1["scan_gate"], "writer": r1["writer"]}],
                    expected_writers=exp_writers,
                )
                _http_call(handler, "upload", mid_bytes)
                ws = fx.word(e_same[0], line=e_same[1])
                rs = _http_edit_word(handler, ws.rect_pt, e_same[2])
                out_bytes = _http_call(handler, "download")
                _assert_pdf_and_patent_invariants(
                    mid_bytes,
                    out_bytes,
                    expected_new_texts=[e1[2], e_same[2]],
                    forbidden_xmp_texts=[e1[0], e1[2], e_same[0], e_same[2]],
                    gate_reports=[{"scan_gate": rs["scan_gate"], "writer": rs["writer"]}],
                    expected_writers=exp_writers,
                )
                _assert_fixture_ground_truth(fx, out_bytes, [w1.rect_pt, ws.rect_pt])
        finally:
            ui_session.close()


@pytest.mark.parametrize("encoding", ["ccitt", "ccitt_skew2", "flate_gray", "jpeg", "mrc"])
@pytest.mark.parametrize("state", ["image_only", "ocr_layer", "second_edit_same_line_reopen"])
def test_e2e_longer_replacement_moves_neighbours(tmp_path: Path, encoding: str, state: str):
    """Item 6b/6c: longer replacements push same-line neighbours cleanly across codecs, OCR modes, and reopen."""
    with_ocr = state != "image_only"
    fx = build_scan_fixture(encoding, scenario="horizontal", with_ocr=with_ocr, page_size_pt=(460.0, 240.0))
    w_formed = fx.word("formed", line=0)
    w_in = fx.word("in", line=0)
    w_seoul = fx.word("Seoul", line=0)

    src = fx.write(tmp_path / f"long_{encoding}_{state}_src.pdf")
    dst = tmp_path / f"long_{encoding}_{state}_dst.pdf"

    if state in ("image_only", "ocr_layer"):
        reports = session.apply(
            src,
            dst,
            [session.TextEdit(1, list(w_formed.rect_pt), "formulated", "edit_printed", scope="word")],
        )
        assert reports[0]["writer"] == "clone"
        assert float(reports[0].get("shift_px", 0.0)) > 20.0
        assert int(reports[0].get("clusters_shifted", 0)) >= 1
        dst_bytes = dst.read_bytes()
        expected_texts = ["formulated", "Seoul"] if with_ocr else ["formulated"]
        _assert_pdf_and_patent_invariants(
            fx.pdf_bytes,
            dst_bytes,
            expected_new_texts=expected_texts,
            forbidden_xmp_texts=["formed", "formulated"],
            gate_reports=reports,
            expected_writers=("clone",),
        )
        line0_band = (w_formed.rect_pt[0], w_formed.rect_pt[1] - 6.0, w_seoul.rect_pt[2] + 60.0, w_seoul.rect_pt[3] + 8.0)
        _assert_fixture_ground_truth(fx, dst_bytes, [line0_band], extra_right_pt=24.0)
    else:  # second_edit_same_line_reopen: move-after-move on the same line!
        mid = tmp_path / f"long_{encoding}_{state}_mid.pdf"
        rep1 = session.apply(
            src,
            mid,
            [session.TextEdit(1, list(w_formed.rect_pt), "formulated", "edit_printed", scope="word")],
        )
        assert rep1[0]["writer"] == "clone"
        dx_pt = float(rep1[0].get("shift_pt", 0.0))
        assert dx_pt > 6.0
        mid_bytes = mid.read_bytes()
        _assert_pdf_and_patent_invariants(
            fx.pdf_bytes,
            mid_bytes,
            expected_new_texts=["formulated", "Seoul"],
            forbidden_xmp_texts=["formed", "formulated"],
            gate_reports=rep1,
            expected_writers=("clone",),
        )

        dy_pt = -dx_pt * 0.0349 if encoding == "ccitt_skew2" else 0.0
        shifted_in_rect = [
            w_in.rect_pt[0] + dx_pt,
            w_in.rect_pt[1] + dy_pt,
            w_in.rect_pt[2] + dx_pt,
            w_in.rect_pt[3] + dy_pt,
        ]
        rep2 = session.apply(
            mid,
            dst,
            [session.TextEdit(1, shifted_in_rect, "inside", "edit_printed", scope="word")],
        )
        assert rep2[0]["writer"] == "clone"
        assert float(rep2[0].get("shift_px", 0.0)) > 20.0
        dst_bytes = dst.read_bytes()
        _assert_pdf_and_patent_invariants(
            mid_bytes,
            dst_bytes,
            expected_new_texts=["formulated", "inside", "Seoul"],
            forbidden_xmp_texts=["formed", "formulated", "in", "inside"],
            gate_reports=rep2,
            expected_writers=("clone",),
        )
        line0_band = (
            w_formed.rect_pt[0],
            w_formed.rect_pt[1] - 8.0,
            w_seoul.rect_pt[2] + 120.0,
            w_seoul.rect_pt[3] + 8.0,
        )
        _assert_fixture_ground_truth(fx, dst_bytes, [line0_band], extra_right_pt=36.0)


@pytest.mark.parametrize("encoding", ["ccitt", "ccitt_skew2", "flate_gray", "jpeg", "mrc"])
def test_e2e_guardrail3_other_lines_and_columns_untouched(tmp_path: Path, encoding: str):
    """Item 6d (Guardrail 3): longer edit moving neighbours on Line 0 leaves Line 1 pixels & hidden words untouched,
    and editing Column 0 of a 2-column vertical scan leaves Column 1 bit-identical."""
    fx = build_scan_fixture(encoding, scenario="horizontal", with_ocr=True, page_size_pt=(460.0, 240.0))
    w_formed = fx.word("formed", line=0)
    line1_words = [w for w in fx.words if w.line == 1]

    src = fx.write(tmp_path / f"g3_{encoding}_src.pdf")
    dst = tmp_path / f"g3_{encoding}_dst.pdf"
    reports = session.apply(
        src,
        dst,
        [session.TextEdit(1, list(w_formed.rect_pt), "formulated", "edit_printed", scope="word")],
    )
    assert float(reports[0].get("shift_px", 0.0)) > 20.0
    assert reports[0]["scan_gate"]["ok"] is True

    scale = fx.dpi / 72.0
    y_split_px = int(round(120.0 * scale))  # midway between Line 0 (y~82 pt) and Line 1 (y~154 pt)
    with pymupdf.open(src) as orig, pymupdf.open(dst) as edited:
        mat = pymupdf.Matrix(scale, scale)
        pa = orig[0].get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
        pb = edited[0].get_pixmap(matrix=mat, colorspace=pymupdf.csRGB, alpha=False)
        rgb_a = np.frombuffer(pa.samples, np.uint8).reshape(pa.height, pa.width, 3)
        rgb_b = np.frombuffer(pb.samples, np.uint8).reshape(pb.height, pb.width, 3)
        # Every single sample on the lower half of the page (containing all of Line 1) is bit-identical!
        np.testing.assert_array_equal(rgb_b[y_split_px:], rgb_a[y_split_px:])

        # Line 1 hidden OCR words retain exact text and coordinates.
        orig_l1 = [w for w in orig[0].get_text("words") if w[1] > 120.0]
        edit_l1 = [w for w in edited[0].get_text("words") if w[1] > 120.0]
        assert [w[4] for w in edit_l1] == [w[4] for w in orig_l1] == [w.text for w in line1_words]
        for wa, wb in zip(orig_l1, edit_l1):
            assert max(abs(a - b) for a, b in zip(wa[:4], wb[:4])) < 1e-3

    # Also verify adjacent column isolation on the 2-column vertical Korean scan (Col 0 edited at x~268 pt, Col 1 at x~176 pt).
    if encoding == "ccitt":
        fx_v = build_scan_fixture("ccitt", scenario="vertical_kr", with_ocr=True)
        v_src = fx_v.write(tmp_path / "g3_vert_src.pdf")
        v_dst = tmp_path / "g3_vert_dst.pdf"
        w_col0 = fx_v.word("대한민", line=0)
        rep_v = session.apply(
            v_src,
            v_dst,
            [session.TextEdit(1, list(w_col0.rect_pt), "대한법", "edit_printed", scope="word")],
        )
        assert rep_v[0]["scan_gate"]["ok"] is True
        x_split_px = int(round(220.0 * (fx_v.dpi / 72.0)))
        with pymupdf.open(v_src) as vo, pymupdf.open(v_dst) as ve:
            raw_o = overlay.decode_pixels(vo, vo[0].get_images()[0][0])
            raw_e = overlay.decode_pixels(ve, ve[0].get_images()[0][0])
            np.testing.assert_array_equal(raw_e[:, :x_split_px], raw_o[:, :x_split_px])


@pytest.mark.parametrize("with_ocr", [False, True])
def test_e2e_mrc_neighbour_push_preserves_foreground_colour(tmp_path: Path, with_ocr: bool):
    fx = build_scan_fixture("mrc", scenario="horizontal", with_ocr=with_ocr)
    src = fx.write(tmp_path / "mrc_src.pdf")
    dst = tmp_path / "mrc_dst.pdf"
    w_in = fx.word("in", line=0)
    reports = session.apply(
        src, dst, [session.TextEdit(1, list(w_in.rect_pt), "inside_long_run", "edit_printed", scope="word")]
    )
    assert reports[0]["writer"] == "clone"
    dst_bytes = dst.read_bytes()
    _assert_pdf_and_patent_invariants(
        fx.pdf_bytes,
        dst_bytes,
        expected_new_texts=["inside_long_run"],
        forbidden_xmp_texts=["in", "inside_long_run"],
        gate_reports=reports,
        expected_writers=("clone",),
    )
    scale = fx.dpi / 72.0
    with pymupdf.open(stream=dst_bytes, filetype="pdf") as doc:
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        sub = rgb[int(68 * scale) : int(88 * scale), int(225 * scale) :]
        ink_pixels = sub[sub.mean(axis=2) < 215]
        assert ink_pixels.shape[0] >= 20, "moved 'Seoul' ink missing"
        med_rgb = np.median(ink_pixels, axis=0)
        de = scancheck._ciede2000(med_rgb, np.array([34.0, 38.0, 78.0]))
        assert de <= 8.0, f"moved MRC neighbour foreground colour drifted: RGB={med_rgb.tolist()} CIEDE2000={de:.2f}"


@pytest.mark.parametrize("with_ocr", [False, True])
def test_e2e_ccitt_neighbour_push_leaves_zero_vacated_descender_bits(tmp_path: Path, with_ocr: bool):
    fx = build_scan_fixture("ccitt", scenario="horizontal", with_ocr=with_ocr)
    src = fx.write(tmp_path / "ccitt_src.pdf")
    dst = tmp_path / "ccitt_dst.pdf"
    w_num = fx.word("number", line=1)
    w_app = fx.word("approved", line=1)
    reports = session.apply(
        src, dst, [session.TextEdit(1, list(w_num.rect_pt), "numbering_extended", "edit_printed", scope="word")]
    )
    assert reports[0]["writer"] == "clone"
    dst_bytes = dst.read_bytes()
    _assert_pdf_and_patent_invariants(
        fx.pdf_bytes,
        dst_bytes,
        expected_new_texts=["numbering_extended"],
        forbidden_xmp_texts=["number", "numbering_extended"],
        gate_reports=reports,
        expected_writers=("clone",),
    )
    with pymupdf.open(stream=dst_bytes, filetype="pdf") as doc:
        pd = overlay.decode_pixels(doc, doc[0].get_images()[0][0])[..., 0] < 128
        bx0, _by0, bx1, by1 = w_app.bbox_px
        vacated_descender_bits = int(pd[by1 - 5 : by1 + 1, bx0:bx1].sum())
        assert vacated_descender_bits == 0, f"leftover descender bits in vacated slot: {vacated_descender_bits}"


@pytest.mark.parametrize("with_ocr", [
    pytest.param(False, marks=pytest.mark.xfail(strict=True, reason="Needs T3 M2 line-frame vertical column push planner")),
    True,  # passes since R44 (XPASS on every run before 0.5.0)
])
def test_e2e_vertical_kr_long_edit_pushes_column_without_squashing(tmp_path: Path, with_ocr: bool):
    fx = build_scan_fixture("ccitt", scenario="vertical_kr", with_ocr=with_ocr)
    src = fx.write(tmp_path / "v_src.pdf")
    dst = tmp_path / "v_dst.pdf"
    w_top = fx.word("대한민", line=0)
    reports = session.apply(
        src, dst, [session.TextEdit(1, list(w_top.rect_pt), "대한민국민주", "edit_printed", scope="word")]
    )
    dst_bytes = dst.read_bytes()
    _assert_pdf_and_patent_invariants(
        fx.pdf_bytes,
        dst_bytes,
        expected_new_texts=["대한민국민주"],
        forbidden_xmp_texts=["대한민", "대한민국민주"],
        gate_reports=reports,
    )
    assert reports[0].get("scale_x", 1.0) >= 0.85, f"vertical cells squashed: scale_x={reports[0].get('scale_x')}"


def test_e2e_writer_populates_scan_gate_plan(tmp_path: Path):
    fx = build_scan_fixture("flate_gray", scenario="horizontal", with_ocr=True)
    src = fx.write(tmp_path / "g_src.pdf")
    dst = tmp_path / "g_dst.pdf"
    w0 = fx.word("2024", line=0)
    reports = session.apply(
        src, dst, [session.TextEdit(1, list(w0.rect_pt), "2042", "edit_printed", scope="word")]
    )
    assert reports[0]["writer"] == "clone"
    assert reports[0]["scan_gate"]["status"] in ("ok", "unchecked")
    assert reports[0]["scan_gate"]["ok"] is True


def test_http_ui_rejects_stale_version_and_stale_source_revision():
    fx = build_scan_fixture("flate_gray", scenario="horizontal", with_ocr=True)
    w0 = fx.word("2024", line=0)
    w1 = fx.word("1420", line=1)

    ui_session = ui.Session(allow_ocr=False)
    handler = ui.make_handler(ui_session, TOKEN, PORT)
    try:
        info0 = _http_call(handler, "upload", fx.pdf_bytes)
        style0 = _http_call(handler, "line-style", {"page": 1, "rect": list(w1.rect_pt), "text": "1420"})
        assert style0["source_revision"]

        info1 = _http_edit_word(handler, w0.rect_pt, "2042")
        assert info1["version"] == info0["version"] + 1
        saved_v1 = _http_call(handler, "download")

        err_ver = _http_call(
            handler,
            "edit-text",
            {"page": 1, "rect": list(w1.rect_pt), "value": "1424", "scope": "word", "version": info0["version"]},
            status=409,
        )
        assert err_ver["code"] == "edit_stale"

        err_style = _http_call(
            handler,
            "edit-text",
            {
                "page": 1,
                "rect": list(w1.rect_pt),
                "value": "1424",
                "scope": "word",
                "version": info1["version"],
                "line_style": style0,
            },
            status=409,
        )
        assert err_style["code"] == "edit_stale"
        assert _http_call(handler, "download") == saved_v1
    finally:
        ui_session.close()


def test_http_ui_enforce_gate_surfaces_scan_refusal_and_keeps_session_intact(monkeypatch):
    fx = build_scan_fixture("flate_gray", scenario="horizontal", with_ocr=True)
    w0 = fx.word("2024", line=0)
    b_clean, a_clean, p_clean = _synthetic_gray_scene(with_metrics=True)
    bad_img = a_clean.layers["image"].copy()
    bad_img[44:52, 70:96, 0] = 242  # chopped descender
    a_bad = Window(**{**a_clean.__dict__, "layers": {"image": bad_img}})

    real_edit_scan = scan_writer.edit_scan
    monkeypatch.setattr(clone_edit, "reopen_window", lambda doc, before: a_bad, raising=False)

    def edit_scan_with_bad_gate(doc, op, layer_rect, spelling):
        rep = real_edit_scan(doc, op, layer_rect, spelling)
        rep["scan_gate"] = (GateInput(before=b_clean, plan=p_clean),)
        return rep

    ui_session = ui.Session(allow_ocr=False, enforce_scan_gate=True)
    handler = ui.make_handler(ui_session, TOKEN, PORT)
    try:
        info0 = _http_call(handler, "upload", fx.pdf_bytes)
        with patch.object(scan_writer, "edit_scan", side_effect=edit_scan_with_bad_gate):
            err_ko = _http_call(
                handler,
                "edit-text",
                {"page": 1, "rect": list(w0.rect_pt), "value": "2042", "scope": "word"},
                status=400,
                lang="ko",
            )
            err_en = _http_call(
                handler,
                "edit-text",
                {"page": 1, "rect": list(w0.rect_pt), "value": "2042", "scope": "word"},
                status=400,
                lang="en",
            )
        assert err_ko["code"] == "neighbour_risk"
        assert err_ko["code"] in REFUSAL_CODES
        assert "저장하지 않았습니다" in err_ko["error"]
        assert "nothing was saved" in err_en["error"]
        assert ui_session.info()["version"] == info0["version"]
        assert not ui_session.info()["can_download"]
    finally:
        ui_session.close()


def test_original_font_objects_on_sibling_page_stay_byte_identical(tmp_path: Path):
    fx = build_scan_fixture("ccitt", scenario="horizontal", with_ocr=False)
    with pymupdf.open(stream=fx.pdf_bytes, filetype="pdf") as doc:
        p2 = doc.new_page(width=300, height=200)
        bundled_ng = Path(fonts.__file__).parent / "assets" / "fonts" / "NanumGothic-Regular.ttf"
        sub = fonts.subset_font(bundled_ng, "원본페이지글꼴보존")
        p2.insert_font(fontname="OrigNG", fontbuffer=sub.buffer)
        p2.insert_text((30, 80), "원본페이지글꼴보존", fontname="OrigNG", fontsize=14)
        src_bytes = doc.tobytes(garbage=3, deflate=True)

    src = tmp_path / "two_page_src.pdf"
    dst = tmp_path / "two_page_dst.pdf"
    src.write_bytes(src_bytes)
    w0 = fx.word("2024", line=0)
    reports = session.apply(
        src, dst, [session.TextEdit(1, list(w0.rect_pt), "2042", "edit_printed", scope="word")]
    )
    _assert_pdf_and_patent_invariants(
        src_bytes,
        dst.read_bytes(),
        expected_new_texts=["2042"],
        forbidden_xmp_texts=["2024", "2042"],
        gate_reports=reports,
    )
