"""Find the source face of printed glyphs and use it for characters the PDF lacks.

Fixtures are generated in ``tmp_path`` from bundled fonts. Network access is
blocked: catalog downloads go through a fake fetch.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import re
from pathlib import Path

import pymupdf
import pytest
from fontTools.ttLib import TTFont

from pdf_patch import font_catalog, fonts, reflow
from pdf_patch.ui import Session, StaleRequest, UIError

BUNDLED = Path(fonts.__file__).resolve().parent / "assets" / "fonts"
REALTEST = Path(__file__).resolve().parent.parent / "out" / "realtest"
LINES = ["신청인은 본 서류를 기한 내에 제출할 것을 서약하고", "보고합니다."]


def _clear():
    for cached in (fonts._index, font_catalog.installed_faces, font_catalog._file_faces,
                   font_catalog._prints_as_of, font_catalog._cmap):
        getattr(cached, "cache_clear", lambda: None)()


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(BUNDLED))
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "font-cache"))

    _clear()
    yield tmp_path / "font-cache"
    _clear()


def _anonymous_subset(face: str, text: str) -> bytes:
    """A subset whose names say nothing about the face it came from."""
    subset = fonts.subset_font(str(BUNDLED / face), text)
    with TTFont(io.BytesIO(subset.buffer)) as tt:
        for record in tt["name"].names:
            if record.nameID in (1, 3, 4, 6, 16):
                record.string = "MysteryFace"
        out = io.BytesIO()
        tt.save(out)
    return out.getvalue()


def _document(tmp_path: Path, face: str = "NanumGothic-Regular.ttf") -> Path:
    src = tmp_path / "source.pdf"
    data = _anonymous_subset(face, "".join(LINES) + " ")
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=240)
        page.insert_font(fontname="KorF", fontbuffer=data)
        for i, line in enumerate(LINES):
            page.insert_text((40, 90 + i * 20), line, fontname="KorF", fontsize=12)
        doc.save(src)
    return src


def _samples(page) -> list[tuple]:
    return [(page.number, chr(c[0]), c[2], span["size"], c[3])
            for span in page.get_texttrace() for c in span["chars"]]


def test_identify_ranks_the_source_face_first(offline, tmp_path):
    for face, other in (("NanumGothic-Regular.ttf", "Myeongjo"), ("NanumMyeongjo-Regular.ttf", "Gothic")):
        with pymupdf.open(_document(tmp_path, face)) as doc:
            page = doc[0]
            chars = [(ch, origin, size, bbox) for _, ch, origin, size, bbox in _samples(page)
                     if ch in font_catalog.SAMPLE]
            ranked = font_catalog.identify(font_catalog.page_prints(page, chars))
        assert ranked and ranked[0].score >= font_catalog.MATCH
        assert ranked[0].source == "installed" and Path(ranked[0].path).name == face
        assert other not in ranked[0].family
        assert all(m.score < ranked[0].score for m in ranked if other in m.family)


def test_missing_glyph_uses_the_identified_face(offline, tmp_path):
    src = _document(tmp_path)
    dst = tmp_path / "out.pdf"
    with pymupdf.open(src) as doc:
        rect = doc[0].search_for("서류를")[0]
    report = reflow.reflow_text(str(src), str(dst), 1, rect, "똠방서류를")
    assert report["status"] == "ok"
    assert report.get("found_fonts") == ["NanumGothic"]
    assert not report.get("stand_in_chars")
    with pymupdf.open(dst) as doc:
        drawn = {chr(c[0]): span["font"] for span in doc[0].get_texttrace() for c in span["chars"]}
    assert "NanumGothic" in drawn["똠"]


def test_downloaded_face_is_used_and_named_by_weight(offline, tmp_path, monkeypatch):
    """With no installed match the closest catalog face is fetched once and cached."""
    data = (BUNDLED / "NanumGothic-Regular.ttf").read_bytes()
    face = dict(family="Test Gothic", weight=400, variable=False, sha256=hashlib.sha256(data).hexdigest())
    calls = []

    def fetch(entry):
        calls.append(entry)
        return data

    path = font_catalog.acquire(face, fetch)
    assert path.is_file() and path.parent == offline and path.read_bytes() == data
    assert font_catalog.acquire(face, fetch) == path and len(calls) == 1

    with TTFont(io.BytesIO(data)) as tt:
        font_catalog._name_static(tt, "Test Gothic", 500)
        assert tt["name"].getDebugName(4) == "Test Gothic Medium"
        assert tt["OS/2"].usWeightClass == 500


def test_unreachable_download_falls_back_to_a_stand_in_with_a_notice(offline, tmp_path, monkeypatch):
    src = _document(tmp_path)
    dst = tmp_path / "out.pdf"
    # Nothing installed agrees, and the catalog face cannot be fetched offline.
    monkeypatch.setattr(font_catalog, "installed_faces", lambda *a: ())
    with pymupdf.open(src) as doc:
        rect = doc[0].search_for("서류를")[0]
    report = reflow.reflow_text(str(src), str(dst), 1, rect, "똠방서류를")
    assert report["status"] == "ok"
    assert "똠" in report["stand_in_chars"] and report["stand_in_font"]
    assert "Nanum Gothic" in report["source_font"] and "source_font_provider" not in report
    # The browser edition fetches this one published file instead.
    assert re.fullmatch(r"NanumGothic-[0-9]{3}\.ttf", report["source_file"])


def test_web_build_publishes_each_free_face_once(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("wasm_build", Path(__file__).parents[1] / "tools/wasm_build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    faces = [{"family": "Nanum Gothic", "weight": 400}, {"family": "Gowun Batang", "weight": 700}]
    monkeypatch.setattr(font_catalog, "catalog", lambda: faces)

    def acquire(face):
        path = font_catalog.cached_path(face)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(face["family"].encode())
        return path

    monkeypatch.setattr(font_catalog, "acquire", acquire)
    (tmp_path / "fonts").mkdir()
    (tmp_path / "fonts" / "Retired-400.ttf").write_bytes(b"old")  # a face an earlier build published
    (tmp_path / "fonts" / ".published.json").write_text('["Retired-400.ttf"]')
    published = build.publish_fonts(tmp_path)
    assert sorted(published) == ["GowunBatang-700.ttf", "NanumGothic-400.ttf"]
    assert sorted(p.name for p in (tmp_path / "fonts").iterdir() if p.name != ".published.json") == sorted(published)
    assert published["NanumGothic-400.ttf"]["sha256"] == hashlib.sha256(b"Nanum Gothic").hexdigest()


def test_commercial_faces_are_named_with_their_provider():
    assert font_catalog.commercial("ABCDEF+HYSinMyeongJo-Medium") == ("HY신명조", "한컴오피스")
    assert font_catalog.commercial("HumanMyeongjo")[1] == "한컴오피스"
    assert font_catalog.commercial("NanumGothic") is None


def _w(text, space_after=False):
    return reflow.Word(text=text, rect=(0, 0, 1, 1), unrot_rect=(0, 0, 1, 1), baseline=1, font="", size=10,
                       space_after=space_after)


def test_glued_particle_stays_attached_when_lines_reflow():
    assert reflow._line_glued(_w("네이버"), "는")
    assert reflow._line_glued(_w("서류"), "를,")
    assert not reflow._line_glued(_w("중요한"), "이")
    assert not reflow._line_glued(_w("AI"), "는")
    # A printed space at the line end, or a page that never prints one, means a real space.
    assert not reflow._line_glued(_w("금과", True), "은")
    assert not reflow._line_glued(_w("금과", None), "은")
    assert reflow._join_lines([[_w("플랫폼"), _w("네이버")], [_w("는"), _w("로그인을")]]) == "플랫폼 네이버는 로그인을"
    assert reflow._join_lines([[_w("제출할")], [_w("것을")]]) == "제출할 것을"


def test_line_break_without_space_evidence_keeps_the_space(offline):
    doc = pymupdf.open()
    page = doc.new_page(width=220, height=200)
    page.insert_font(fontname="NG", fontfile=str(BUNDLED / "NanumGothic-Regular.ttf"))
    page.insert_text((20, 40), "오늘 시장에서 금과", fontname="NG", fontsize=12)
    page.insert_text((20, 55), "은 가격이 올랐다", fontname="NG", fontsize=12)
    session = Session()
    info = session.load_upload(doc.tobytes(), "silver.pdf")
    word = next(w for w in session.word_targets(1) if w["text"] == "오늘")
    session.correct_text({"page": 1, "rect": word["rect"], "value": "지난주보다", "layer_rect": word.get("layer_rect"),
                          "scope": "word", "fit": "auto", "doc_id": info["doc_id"], "version": info["version"]})
    with pymupdf.open(session.preview) as saved:
        assert "금과 은" in " ".join(saved[0].get_text().split())


def test_uploaded_font_is_kept_for_later_edits(offline, monkeypatch):
    session = Session()
    info = session.add_font((BUNDLED / "NanumMyeongjo-Regular.ttf").read_bytes(), "내 글꼴.ttf")
    assert "Nanum" in info["font"]
    kept = list((offline / "user").iterdir())
    assert len(kept) == 1 and kept[0].suffix == ".ttf"
    with pytest.raises(UIError):
        session.add_font(b"not a font", "bad.ttf")


def test_damaged_cached_face_is_fetched_again(offline):
    data = (BUNDLED / "NanumGothic-Regular.ttf").read_bytes()
    face = dict(family="Test Gothic", weight=400, variable=False, sha256=hashlib.sha256(data).hexdigest())
    calls = []
    path = font_catalog.acquire(face, lambda entry: calls.append(entry) or data)
    path.write_bytes(data[:1000])  # damaged or replaced behind our back
    assert font_catalog.acquire(face, lambda entry: calls.append(entry) or data).read_bytes() == data
    assert len(calls) == 2
    assert not list(offline.glob("*.part"))


def test_cached_weight_is_not_taken_for_another_weight(offline):
    offline.mkdir(parents=True, exist_ok=True)
    (offline / "TestGothic-900.ttf").write_bytes((BUNDLED / "NanumGothic-Regular.ttf").read_bytes())
    _clear()
    assert not fonts.resolve("TestGothic-Regular", "sans").exact
    (offline / "TestGothic-400.ttf").write_bytes((BUNDLED / "NanumGothic-Regular.ttf").read_bytes())
    _clear()
    assert fonts.resolve("TestGothic-Regular", "sans").exact


@pytest.mark.parametrize("name, cached, exact", [
    ("Pretendard-700", "Pretendard-700.ttf", True),
    ("BlackHanSans-Regular", "BlackHanSans-400.ttf", True),
    ("Gowun Batang Regular", "GowunBatang-400.ttf", True),
    ("TestGothic-Regular", "TestGothicCoding-400.ttf", False),
    ("Pretendard-Regular", "Pretendard-900.ttf", False),
    ("Pretendard-Bold", "Pretendard-700.ttf", True),
    ("Jua-Regular", "Jua-400.ttf", True),
])
def test_cached_catalog_files_match_family_and_weight(offline, monkeypatch, name, cached, exact):
    monkeypatch.setattr(font_catalog, "_cached_ok", lambda face, path: True)  # stand-in bytes
    offline.mkdir(parents=True, exist_ok=True)
    (offline / cached).write_bytes((BUNDLED / "NanumGothic-Regular.ttf").read_bytes())
    _clear()
    assert fonts._family_and_weight(name)[1] is not None
    fonts._index.cache_clear()
    path, found = fonts._primary(fonts._index(tuple(fonts.font_dirs())), name, "sans")
    assert (found and Path(path).name == cached) is exact


def _stand_in_session(tmp_path, monkeypatch):
    session = Session()
    info = session.load_upload(_document(tmp_path).read_bytes(), "source.pdf")
    word = next(w for w in session.word_targets(1) if w["text"] == "서류를")
    body = {"page": 1, "rect": word["rect"], "value": "똠방서류를", "layer_rect": word.get("layer_rect"),
            "scope": "word", "fit": "auto", "doc_id": info["doc_id"]}
    with monkeypatch.context() as hidden:
        hidden.setattr(font_catalog, "installed_faces", lambda *a: ())
        first = session.correct_text({**body, "version": info["version"]})
    assert first["warning"]["code"] == "font_stand_in"
    return session, body, first


def test_font_retry_redraws_the_stand_in_in_place(offline, tmp_path, monkeypatch):
    session, body, first = _stand_in_session(tmp_path, monkeypatch)
    session.add_font((BUNDLED / "NanumGothic-Regular.ttf").read_bytes(), "NanumGothic.ttf")
    uploaded = list((offline / "user").iterdir())
    assert len(uploaded) == 1  # kept in the test's own cache
    real = font_catalog.installed_faces
    # Only the uploaded copy may supply the face, not the bundled one.
    monkeypatch.setattr(font_catalog, "installed_faces",
                        lambda *a: tuple(f for f in real(*a) if Path(f[0]).parent == uploaded[0].parent))
    retried = session.retry_text_edit({**body, "version": first["version"]})
    assert not retried.get("warning") and retried["version"] == first["version"] + 1
    # History is untouched: one undo goes back to the original, and there is nothing to redo.
    restored = session.history(redo=False)
    assert restored["can_redo"] and not restored["can_undo"]
    with pymupdf.open(session.preview) as doc:
        assert "똠방" not in doc[0].get_text()


def test_failed_font_retry_changes_nothing(offline, tmp_path, monkeypatch):
    session, body, first = _stand_in_session(tmp_path, monkeypatch)

    def broken(*args, **kwargs):
        raise UIError("verification failed")

    monkeypatch.setattr(session, "_apply", broken)
    with pytest.raises(UIError):
        session.retry_text_edit({**body, "version": first["version"]})
    info = session._info_unlocked()
    assert info["version"] == first["version"] and info["can_undo"] and not info["can_redo"]
    with pymupdf.open(session.preview) as doc:
        assert "똠방서류를" in "".join(doc[0].get_text().split())


def test_font_retry_refuses_after_another_change(offline, tmp_path, monkeypatch):
    session, body, first = _stand_in_session(tmp_path, monkeypatch)
    undone = session.history(redo=False)
    with pytest.raises(StaleRequest):
        session.retry_text_edit({**body, "version": undone["version"]})
    assert session._info_unlocked()["can_redo"]  # the undone edit is still there to redo


def _saved_pair(tmp_path, *versions):
    paths = []
    for name, items in zip("pab", versions):
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=200)
        page.insert_font(fontname="NG", fontfile=str(BUNDLED / "NanumGothic-Regular.ttf"))
        for x, y, text, *style in items:
            if text == "MARK":
                page.draw_rect(pymupdf.Rect(x, y, x + 2, y + 2), color=(0, 0, 0), fill=(0, 0, 0))
            else:
                page.insert_text((x, y), text, fontname="NG", fontsize=12, **(style[0] if style else {}))
        doc.save(tmp_path / f"{name}.pdf")
        paths.append(str(tmp_path / f"{name}.pdf"))
    return paths


ALPHA = (20, 40, "Alpha")
BETA = (56, 40, "Beta")


def _write_and_append(lines, value, *, width=135, rotation=0, font=None, size=12, extra=()):
    doc = pymupdf.open()
    page = doc.new_page(width=width, height=260)
    name = font or "NG"
    if font is None:
        page.insert_font(fontname="NG", fontfile=str(BUNDLED / "NanumGothic-Regular.ttf"))
    for i, line in enumerate(lines):
        page.insert_text((10, 40 + i * size * 1.25), line, fontname=name, fontsize=size)
    for x, y, text, big in extra:
        page.insert_text((x, y), text, fontname=name, fontsize=big)
    page.set_rotation(rotation)
    session = Session()
    info = session.load_upload(doc.tobytes(), "append.pdf")
    clicked = value.split()[0]
    word = next(w for w in session.word_targets(1) if w["text"] == clicked)
    session.correct_text({"page": 1, "rect": word["rect"], "value": value, "layer_rect": word.get("layer_rect"),
                          "scope": "word", "fit": "auto", "doc_id": info["doc_id"], "version": info["version"]})
    with pymupdf.open(session.preview) as saved:
        return " ".join(saved[0].get_text().split())


def test_cached_face_damaged_after_indexing_is_not_used(offline, monkeypatch):
    data = (BUNDLED / "NanumGothic-Regular.ttf").read_bytes()
    face = dict(family="Do Hyeon", weight=400, variable=False, sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(font_catalog, "_cached_names", lambda: {"DoHyeon-400.ttf": face})
    target = font_catalog.cache_dir() / "DoHyeon-400.ttf"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    _clear()
    assert fonts.resolve("DoHyeon-Regular", "sans").exact
    target.write_bytes(data[:-10] + b"corrupted!")
    assert not fonts.resolve("DoHyeon-Regular", "sans").exact


def test_type3_piece_naming_another_face_is_not_borrowed(offline, tmp_path):
    src = REALTEST / "chrome-saved.pdf"
    if not src.exists():
        pytest.skip("private Chrome fixture")
    doc = pymupdf.open(src)
    descriptor = int(doc.xref_get_key(26, "FontDescriptor")[1].split()[0])
    other = doc.get_new_xref()
    doc.update_object(other, doc.xref_object(descriptor))
    doc.xref_set_key(other, "FontWeight", "900")
    doc.xref_set_key(other, "FontName", "/Other-Black")
    doc.xref_set_key(26, "FontDescriptor", f"{other} 0 R")
    doc.save(tmp_path / "conflict.pdf")
    with pymupdf.open(tmp_path / "conflict.pdf") as d:
        number, rect = next((p.number + 1, r) for p in d for r in p.search_for("운영비"))
    report = reflow.reflow_text(str(tmp_path / "conflict.pdf"), str(tmp_path / "out.pdf"), number, rect, "운금비")
    assert "금" in report.get("stand_in_chars", "")


@pytest.mark.parametrize("name, installed", [
    ("KCC간판체-Regular", "KCC은영체-Regular.ttf"),
    ("ABCDEF+HY견고딕", "HY신명조.ttf"),
])
def test_other_korean_families_are_not_the_same_face(name, installed):
    path, exact = fonts._primary({installed.lower(): "/fonts/" + installed,
                                  "nanumgothic.ttf": "/fonts/NanumGothic.ttf"}, name, "sans")
    assert not exact


def test_right_to_left_growth_is_not_accepted(tmp_path):
    from types import SimpleNamespace

    from pdf_patch import native_edit, ui

    plan, previous, saved = _saved_pair(tmp_path, [ALPHA, BETA], [ALPHA], [ALPHA, BETA])
    with pymupdf.open(previous) as doc:
        rect = doc[0].search_for("Alpha")[0]
    edit = SimpleNamespace(page=1, rect=list(rect), value="Alpha דוד", scope="word", kind="edit_text",
                           line_style=None, blank_bounds=None)
    with pytest.raises(native_edit.EditNotApplied):
        ui._check_saved_edit(previous, saved, edit, {"affected_rect": [10, 15, 320, 76]})


def _two_page_session(tmp_path, monkeypatch, offline):
    data = _anonymous_subset("NanumGothic-Regular.ttf", "".join(LINES) + " ")
    with pymupdf.open() as doc:
        for _ in range(2):
            page = doc.new_page(width=595, height=240)
            page.insert_font(fontname="KorF", fontbuffer=data)
            for i, line in enumerate(LINES):
                page.insert_text((40, 90 + i * 20), line, fontname="KorF", fontsize=12)
        raw = doc.tobytes()
    real = font_catalog.installed_faces

    def only_supplied(*a):  # only a supplied file may supply the face
        return tuple(f for f in real(*a) if Path(f[0]).parent == offline / "user")

    only_supplied.cache_clear = real.cache_clear
    monkeypatch.setattr(font_catalog, "installed_faces", only_supplied)
    session = Session()
    session.load_upload(raw, "two.pdf")
    return session


def _edit(session, page, text, value):
    word = next(w for w in session.word_targets(page) if w["text"] == text)
    return session.correct_text({"page": page, "rect": word["rect"], "value": value,
                                 "layer_rect": word.get("layer_rect"), "scope": "word", "fit": "auto",
                                 "doc_id": session.doc_id, "version": session.version})


def _page_pixels(session, number):
    with pymupdf.open(session.preview) as doc:
        return doc[number - 1].get_pixmap(dpi=72).samples


def test_font_retry_leaves_earlier_edits_as_they_were(offline, tmp_path, monkeypatch):
    session = _two_page_session(tmp_path, monkeypatch, offline)
    assert _edit(session, 1, "서류를", "똠방서류를")["warning"]["code"] == "font_stand_in"
    page_one = _page_pixels(session, 1)
    second = _edit(session, 2, "서류를", "뷁서류를")
    assert second["warning"]["code"] == "font_stand_in"
    session.add_font((BUNDLED / "NanumGothic-Regular.ttf").read_bytes(), "NanumGothic.ttf")
    retried = session.retry_text_edit({"doc_id": session.doc_id, "version": second["version"]})
    assert not retried.get("warning")
    assert _page_pixels(session, 1) == page_one  # the accepted page-1 edit is not redrawn


def test_later_edit_after_a_supplied_face_leaves_earlier_edits_alone(offline, tmp_path, monkeypatch):
    session = _two_page_session(tmp_path, monkeypatch, offline)
    _edit(session, 1, "서류를", "똠방서류를")
    before = _page_pixels(session, 1)
    session.add_font((BUNDLED / "NanumGothic-Regular.ttf").read_bytes(), "NanumGothic.ttf")
    _edit(session, 2, "서류를", "뷁서류를")
    assert _page_pixels(session, 1) == before


@pytest.mark.parametrize("stored, exact", [
    ("EastSeaDokdo-Regular-0123456789ab.ttf", False),
    ("Dokdo-Regular-0123456789ab.ttf", True),
])
def test_supplied_file_is_the_face_only_for_its_own_family(offline, stored, exact):
    _, found = fonts._primary({stored.lower(): str(offline / "user" / stored), "nanumgothic.ttf": "/f/NanumGothic.ttf"},
                              "ABCDEF+Dokdo Regular", "sans")
    assert found is exact


def test_growing_paragraph_may_still_narrow_when_gaps_cannot_be_kept(offline):
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    for x, y, text in ((20, 40, "Alpha"), (20, 72, "Lower"), (78, 72, "Second")):
        page.insert_text((x, y), text, fontname="helv", fontsize=12)
    session = Session()
    session.load_upload(doc.tobytes(), "p.pdf")
    word = next(w for w in session.word_targets(1) if w["text"] == "Alpha")
    session.correct_text({"page": 1, "rect": word["rect"], "value": "Bravo\nBeta", "layer_rect": word.get("layer_rect"),
                          "scope": "paragraph", "fit": "auto", "doc_id": session.doc_id, "version": session.version})
    with pymupdf.open(session.preview) as saved:
        assert " ".join(saved[0].get_text().split()) == "Bravo Beta Lower Second"


def test_web_build_keeps_font_files_it_did_not_make(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    import wasm_build

    monkeypatch.setattr(font_catalog, "catalog", lambda: [])
    (tmp_path / "fonts").mkdir()
    for name in ("Local.ttf", "Local-400.ttf"):
        (tmp_path / "fonts" / name).write_bytes(b"mine")
    with pytest.raises(ValueError):
        wasm_build.publish_fonts(tmp_path)
    assert all((tmp_path / "fonts" / name).read_bytes() == b"mine" for name in ("Local.ttf", "Local-400.ttf"))


def test_type3_glyph_the_word_already_prints_is_kept(offline, tmp_path):
    src = REALTEST / "chrome-saved.pdf"
    if not src.exists():
        pytest.skip("private Chrome fixture")
    doc = pymupdf.open(src)
    descriptor = int(doc.xref_get_key(26, "FontDescriptor")[1].split()[0])
    other = doc.get_new_xref()
    doc.update_object(other, doc.xref_object(descriptor))
    doc.xref_set_key(other, "FontWeight", "900")
    doc.xref_set_key(other, "FontName", "/Other-Black")
    doc.xref_set_key(26, "FontDescriptor", f"{other} 0 R")
    doc.save(tmp_path / "conflict.pdf")
    with pymupdf.open(tmp_path / "conflict.pdf") as d:
        number, rect = next((p.number + 1, r) for p in d for r in p.search_for("인건비"))
    report = reflow.reflow_text(str(tmp_path / "conflict.pdf"), str(tmp_path / "out.pdf"), number, rect, "항건비")
    assert "건" not in report.get("stand_in_chars", "")


def test_fetched_face_draws_the_edit_as_every_redraw_will(offline, tmp_path, monkeypatch):
    # Nanum Gothic is not installed: the face the PDF names is fetched during the first edit.
    others = tmp_path / "fonts"
    others.mkdir()
    for path in BUNDLED.iterdir():
        if path.name != "NanumGothic-Regular.ttf":
            (others / path.name).write_bytes(path.read_bytes())
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", str(others))
    _clear()
    data = (BUNDLED / "NanumGothic-Regular.ttf").read_bytes()  # the catalog's pinned Nanum Gothic
    monkeypatch.setattr(font_catalog, "download", lambda face: data)
    text = "신청인은 서류를 기한 내에 제출하고 보고합니다"
    with pymupdf.open() as doc:
        for _ in range(2):
            page = doc.new_page(width=420, height=200)
            page.insert_font(fontname="NG", fontbuffer=fonts.subset_font(str(BUNDLED / "NanumGothic-Regular.ttf"),
                                                                         text).buffer)
            page.insert_text((20, 60), text, fontname="NG", fontsize=16)
            page.insert_text((20, 120), "Alpha", fontname="helv", fontsize=12)
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "fetch.pdf")
    assert not _edit(session, 1, "신청인은", "신청자는").get("warning")
    page_one = _page_pixels(session, 1)
    _edit(session, 2, "Alpha", "Bravo")
    assert _page_pixels(session, 1) == page_one
    _edit(session, 1, "Alpha", "Bravo")  # a later edit on the same page passes its own check


def test_reloading_the_same_recipe_keeps_how_edits_were_drawn(offline, tmp_path, monkeypatch):
    session = _two_page_session(tmp_path, monkeypatch, offline)
    _edit(session, 1, "서류를", "똠방서류를")
    page_one = _page_pixels(session, 1)
    session.add_font((BUNDLED / "NanumGothic-Regular.ttf").read_bytes(), "NanumGothic.ttf")
    session.load_recipe(session.recipe())
    _edit(session, 2, "서류를", "뷁서류를")
    assert _page_pixels(session, 1) == page_one


def test_field_values_never_switch_to_a_supplied_face(offline):
    face = REALTEST / "Dokdo-Regular.ttf"
    if not face.exists():
        pytest.skip("Dokdo fixture")
    data = face.read_bytes()
    with pymupdf.open() as doc:
        for _ in range(2):
            page = doc.new_page(width=420, height=200)
            page.insert_font(fontname="DK", fontbuffer=data)
            page.insert_text((20, 60), "성명", fontname="DK", fontsize=16)
            page.insert_text((20, 120), "Alpha", fontname="helv", fontsize=12)
        doc.subset_fonts()
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "field.pdf")
    field = session.add_free(1, 80, 55)
    session.set_value(field["id"], "홍길동")
    page_one = _page_pixels(session, 1)
    session.add_font(data, "Dokdo-Regular.ttf")
    _edit(session, 2, "Alpha", "Bravo")
    assert _page_pixels(session, 1) == page_one


@pytest.mark.parametrize("before, particle, joined", [
    ("금과", "은", False), ("네이버", "는", True), ("서류", "를", True), ("같", "은", True),
    ("서울", "로", True), ("서울", "으로", False), ("친구", "과", False),
])
def test_particle_joins_only_where_its_form_fits(before, particle, joined):
    assert reflow._line_glued(_w(before), particle) is joined


@pytest.mark.parametrize("stored, exact", [
    ("Gaegu-Bold-0123456789ab.ttf", False),
    ("Gaegu-Regular-0123456789ab.ttf", True),
])
def test_supplied_file_in_another_weight_is_not_the_face(offline, stored, exact):
    _, found = fonts._primary({stored.lower(): str(offline / "user" / stored), "nanumgothic.ttf": "/f/NanumGothic.ttf"},
                              "ABCDEF+Gaegu-Regular", "sans")
    assert found is exact


@pytest.mark.parametrize("panel", [(52, 5, 220, 39.75), (52, 31.5, 220, 39.75)])
def test_word_appended_under_any_later_artwork_is_refused(offline, panel):
    from pdf_patch import native_edit

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((20, 40), "Alpha", fontname="helv", fontsize=12)
    page.draw_rect(pymupdf.Rect(*panel), color=None, fill=(.2, .4, .8))
    session = Session()
    session.load_upload(doc.tobytes(), "panel.pdf")
    with pytest.raises(native_edit.EditNotApplied):
        _edit(session, 1, "Alpha", "Alpha Beta")


def test_fetched_named_face_is_drawn_as_every_redraw_will(offline, monkeypatch):
    """A face fetched during the first draw: the accepted edit is the one later redraws repeat."""
    face = REALTEST / "Dokdo-Regular.ttf"  # the catalog's pinned Dokdo (OFL)
    if not face.exists():
        pytest.skip("Dokdo fixture")
    data = face.read_bytes()
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    with pymupdf.open() as doc:
        for _ in range(2):
            page = doc.new_page(width=420, height=200)
            page.insert_font(fontname="DK", fontbuffer=data)
            page.insert_text((20, 60), "신청인은 서류를 제출하고 기한을 지킨다", fontname="DK", fontsize=16)
            page.insert_text((20, 120), "Alpha", fontname="helv", fontsize=12)
        doc.subset_fonts()
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "dokdo.pdf")
    assert not _edit(session, 1, "신청인은", "신청자는").get("warning")
    page_one = _page_pixels(session, 1)
    _edit(session, 2, "Alpha", "Bravo")
    assert _page_pixels(session, 1) == page_one


def test_web_build_keeps_a_catalog_named_file_it_did_not_make(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    import wasm_build

    faces = [{"family": "Dokdo", "weight": 400}]
    monkeypatch.setattr(font_catalog, "catalog", lambda: faces)

    def acquire(face):
        path = font_catalog.cached_path(face)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"catalog")
        return path

    monkeypatch.setattr(font_catalog, "acquire", acquire)
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "cache"))
    (tmp_path / "site" / "fonts").mkdir(parents=True)
    (tmp_path / "site" / "fonts" / "Dokdo-400.ttf").write_bytes(b"someone else's")
    with pytest.raises(ValueError):
        wasm_build.publish_fonts(tmp_path / "site")
    assert (tmp_path / "site" / "fonts" / "Dokdo-400.ttf").read_bytes() == b"someone else's"


def test_supplied_file_weight_is_read_from_the_file(offline):
    (offline / "user").mkdir(parents=True, exist_ok=True)
    bold = offline / "user" / "Gaegu-Bold (1).ttf"
    with TTFont(BUNDLED / "NanumGothic-Regular.ttf") as tt:
        tt["OS/2"].usWeightClass = 700
        tt.save(bold)
    _, found = fonts._primary({"gaegu-bold_1_-0123456789ab.ttf": str(bold),
                               "nanumgothic.ttf": str(BUNDLED / "NanumGothic-Regular.ttf")},
                              "ABCDEF+Gaegu-Regular", "sans")
    assert not found


@pytest.mark.parametrize("panel", ["stroke", "fill"])
def test_word_appended_under_a_later_thick_line_is_refused(offline, panel):
    from pdf_patch import native_edit

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((20, 40), "Alpha", fontname="helv", fontsize=12)
    if panel == "stroke":
        page.draw_line((52, 35.6), (220, 35.6), color=(.2, .4, .8), width=8.25)
    else:
        page.draw_rect(pymupdf.Rect(52, 31.5, 220, 39.75), color=None, fill=(.2, .4, .8))
    session = Session()
    session.load_upload(doc.tobytes(), "line.pdf")
    with pytest.raises(native_edit.EditNotApplied):
        _edit(session, 1, "Alpha", "Alpha Beta")


def test_fetched_face_that_no_longer_fits_keeps_the_earlier_fonts(offline, monkeypatch):
    face = REALTEST / "Dokdo-Regular.ttf"
    if not face.exists():
        pytest.skip("Dokdo fixture")
    data = face.read_bytes()
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=200)
        page.insert_font(fontname="DK", fontbuffer=data)
        page.draw_rect(pymupdf.Rect(15, 20, 55, 48))
        page.insert_text((20, 40), "신청인", fontname="DK", fontsize=16)
        page.insert_text((20, 120), "신청인은 서류를 제출하고 기한을 지킨다", fontname="DK", fontsize=16)
        page.insert_text((20, 170), "Alpha", fontname="helv", fontsize=12)
        doc.subset_fonts()
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "box.pdf")
    _edit(session, 1, "신청인", "Illinois")
    shown = _page_pixels(session, 1)
    _edit(session, 1, "Alpha", "Bravo")  # a later redraw repeats the accepted edit
    assert _page_pixels(session, 1)[:len(shown) // 2] == shown[:len(shown) // 2]


def test_word_with_an_invisible_letter_is_refused(offline):
    from pdf_patch import native_edit

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.draw_rect(pymupdf.Rect(0, 0, 75, 80), color=None, fill=(0, 0, .5))
    page.insert_text((20, 40), "Alpha", fontname="helv", fontsize=12, color=(1, 1, 1))
    session = Session()
    session.load_upload(doc.tobytes(), "white.pdf")
    with pytest.raises(native_edit.EditNotApplied):
        _edit(session, 1, "Alpha", "Alpha Fees")


def _boxed_dokdo(pages=1):
    data = (REALTEST / "Dokdo-Regular.ttf").read_bytes()
    with pymupdf.open() as doc:
        for _ in range(pages):
            page = doc.new_page(width=420, height=200)
            page.insert_font(fontname="DK", fontbuffer=data)
            page.draw_rect(pymupdf.Rect(15, 20, 55, 48))
            page.insert_text((20, 40), "신청인", fontname="DK", fontsize=16)
            page.insert_text((20, 120), "신청인은 서류를 제출하고 기한을 지킨다", fontname="DK", fontsize=16)
        doc.subset_fonts()
        return doc.tobytes(), data


def test_cached_face_that_does_not_fit_falls_back_on_every_page(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=2)
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "Illinois")
    _edit(session, 2, "신청인", "Illinois")  # Dokdo is cached now; it still does not fit
    recipe = session.recipe()
    fresh = Session()
    fresh.load_upload(raw, "boxes.pdf")
    fresh.load_recipe(json.loads(json.dumps(recipe)))  # cache already holds Dokdo


def test_recipe_without_pins_replays_with_a_face_cached_since(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo()
    old = Session()
    old.load_upload(raw, "box.pdf")
    _edit(old, 1, "신청인", "Illinois")  # offline: drawn with a stand-in, as 0.5.1 would
    recipe = old.recipe()
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    font_catalog.acquire([f for f in font_catalog.catalog() if f["family"] == "Dokdo"][0])
    _clear()
    fresh = Session()
    fresh.load_upload(raw, "box.pdf")
    fresh.load_recipe(recipe)


def test_field_sizing_ignores_faces_fetched_for_text_edits(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo()

    def entered():
        session = Session()
        session.load_upload(raw, "box.pdf")
        session.type_blank({"page": 1, "x": 80, "y": 35, "value": "홍길동",
                            "doc_id": session.doc_id, "version": session.version})
        return _page_pixels(session, 1)

    before = entered()
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    font_catalog.acquire([f for f in font_catalog.catalog() if f["family"] == "Dokdo"][0])
    _clear()
    assert entered() == before


@pytest.mark.parametrize("name", ["Gaegu.ttf", "Gaegu-Regular.ttf", "Gaegu-400.ttf"])
def test_supplied_file_named_as_the_face_must_have_its_weight(offline, name):
    (offline / "user").mkdir(parents=True, exist_ok=True)
    bold = offline / "user" / name
    with TTFont(BUNDLED / "NanumGothic-Regular.ttf") as tt:
        tt["OS/2"].usWeightClass = 700
        tt.save(bold)
    stem = name.lower().replace(".ttf", "")
    _, found = fonts._primary({f"{stem}-0123456789ab.ttf": str(bold), f"{stem}.ttf": str(bold),
                               "nanumgothic.ttf": str(BUNDLED / "NanumGothic-Regular.ttf")},
                              "ABCDEF+Gaegu-Regular", "sans")
    assert not found


def test_web_build_without_fonts_refuses_files_it_did_not_make(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    import wasm_build

    monkeypatch.setattr(wasm_build, "artifacts", lambda download: (_ for _ in ()).throw(AssertionError("built")))
    (tmp_path / "fonts").mkdir()
    (tmp_path / "fonts" / "Local-400.ttf").write_bytes(b"mine")
    with pytest.raises(ValueError):
        wasm_build.build(tmp_path)
    assert (tmp_path / "fonts" / "Local-400.ttf").read_bytes() == b"mine"


def _notes_page(lower):
    doc = pymupdf.open()
    page = doc.new_page(width=260, height=200)
    page.insert_text((20, 40), "Notes", fontname="helv", fontsize=12)
    lower(page)
    return doc.tobytes()


def _paragraph_edit(session, old, value):
    w = next(x for x in session.word_targets(1) if x["text"] == old)
    return session.correct_text({"page": 1, "rect": w["rect"], "value": value, "layer_rect": w.get("layer_rect"),
                                 "scope": "paragraph", "fit": "auto", "doc_id": session.doc_id,
                                 "version": session.version})


def test_growth_that_fits_above_the_next_paragraph_leaves_it_alone(offline):
    def lower(page):
        page.insert_text((20, 72), "25 m", fontname="helv", fontsize=12)
        page.insert_text((44, 68), "2", fontname="helv", fontsize=8)

    session = Session()
    session.load_upload(_notes_page(lower), "notes.pdf")
    _paragraph_edit(session, "Notes", "First\nNext")
    with pymupdf.open(session.preview) as doc:
        spans = {s["text"].strip(): s["origin"][1] for b in doc[0].get_text("dict")["blocks"]
                 for ln in b.get("lines", ()) for s in ln["spans"]}
    assert abs(spans["25 m"] - 72) < .5 and abs(spans["2"] - 68) < .5


@pytest.mark.parametrize("font", ["Helvetica-Oblique", "Times-Italic", "Helvetica-BoldOblique"])
def test_growth_that_fits_is_accepted_above_slanted_text(offline, font):
    short = {"Helvetica-Oblique": "heit", "Times-Italic": "tiit", "Helvetica-BoldOblique": "hebi"}[font]
    session = Session()
    session.load_upload(_notes_page(lambda p: p.insert_text((20, 72), "Amount", fontname=short, fontsize=12)),
                        "slanted.pdf")
    _paragraph_edit(session, "Notes", "First\nNext")


def test_a_face_already_cached_is_not_written_again(offline, monkeypatch):
    face = REALTEST / "Dokdo-Regular.ttf"
    if not face.exists():
        pytest.skip("Dokdo fixture")
    data = face.read_bytes()
    entry = [f for f in font_catalog.catalog() if f["family"] == "Dokdo"][0]
    name = font_catalog.cached_path(entry).name
    assert font_catalog.register(name, data)
    stamp = font_catalog.cached_path(entry).stat().st_mtime_ns
    assert not font_catalog.register(name, data)  # nothing new to retry with
    assert font_catalog.cached_path(entry).stat().st_mtime_ns == stamp


def test_collection_face_in_another_weight_is_not_exact(offline):
    from fontTools.ttLib import TTCollection

    faces = []
    for weight in (700, 300):
        tt = TTFont(BUNDLED / "NanumGothic-Regular.ttf")
        tt["OS/2"].usWeightClass = weight
        faces.append(tt)
    ttc = TTCollection()
    ttc.fonts = faces
    (offline / "user").mkdir(parents=True, exist_ok=True)
    path = offline / "user" / "Gaegu.ttc"  # a supplied collection
    ttc.save(path)
    assert not fonts._weighs(str(path), 400)
    assert not fonts._weighs(str(path), 400, 0)
    assert fonts._weighs(str(path), 700, 0)


def test_web_build_refuses_a_fonts_file(tmp_path):
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    import wasm_build

    (tmp_path / "fonts").write_bytes(b"not ours")
    with pytest.raises(ValueError):
        wasm_build.build(tmp_path)
    assert (tmp_path / "fonts").read_bytes() == b"not ours"


@pytest.mark.parametrize("font, link", [("helv", True), ("heit", False), ("tiit", False), ("hebi", False)])
def test_paragraph_growth_moves_no_paragraph_beyond_the_one_it_reaches(offline, font, link):
    doc = pymupdf.open()
    page = doc.new_page(width=260, height=215)
    page.insert_text((20, 40), "Notes", fontname="helv", fontsize=12)
    page.insert_text((20, 72), "Middle", fontname="helv", fontsize=12)
    page.insert_text((20, 108), "Amount", fontname=font, fontsize=12)
    if link:
        page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(20, 95.1, 60, 111.59),
                          "uri": "https://example.com"})
    session = Session()
    session.load_upload(doc.tobytes(), "three.pdf")
    _paragraph_edit(session, "Notes", "One\nTwo\nThree")
    with pymupdf.open(session.preview) as saved:
        spans = {s["text"].strip(): s["origin"][1] for b in saved[0].get_text("dict")["blocks"]
                 for ln in b.get("lines", ()) for s in ln["spans"]}
    assert abs(spans["Amount"] - 108) < .5


def test_new_word_with_an_invisible_narrow_last_letter_is_refused(offline):
    from pdf_patch import native_edit

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.draw_rect(pymupdf.Rect(0, 0, 80, 80), color=None, fill=(0, 0, .5))
    page.insert_text((20, 40), "New", fontname="helv", fontsize=12, color=(1, 1, 1))
    session = Session()
    session.load_upload(doc.tobytes(), "navy.pdf")
    with pytest.raises(native_edit.EditNotApplied):
        _edit(session, 1, "New", "New Report")


def test_recipe_replay_falls_back_only_for_the_edit_that_needs_it(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=2)
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "신청금")
    _edit(session, 2, "신청인", "Illinois")
    page_one = _page_pixels(session, 1)
    fresh = Session()
    fresh.load_upload(raw, "boxes.pdf")
    fresh.load_recipe(json.loads(json.dumps(session.recipe())))
    assert _page_pixels(fresh, 1) == page_one


def test_installed_file_with_a_prefix_before_the_family_is_the_face(tmp_path):
    bold = tmp_path / "DD5-NotoSerifKR-Bold.ttf"
    with TTFont(BUNDLED / "NanumGothic-Regular.ttf") as tt:
        tt["OS/2"].usWeightClass = 700
        tt.save(bold)
    path, found = fonts._primary({"dd5-notoserifkr-bold.ttf": str(bold),
                                  "nanumgothic.ttf": str(BUNDLED / "NanumGothic-Regular.ttf")},
                                 "NotoSerifKR-Bold", "serif")
    assert found and path == str(bold)


@pytest.mark.parametrize("width, old, value", [(51, "New", "New to"), (61, "New", "New 10%")])
def test_short_new_word_with_an_invisible_letter_is_refused(offline, width, old, value):
    from pdf_patch import native_edit

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.draw_rect(pymupdf.Rect(0, 0, width, 80), color=None, fill=(0, 0, .5))
    page.insert_text((20, 40), old, fontname="helv", fontsize=12, color=(1, 1, 1))
    session = Session()
    session.load_upload(doc.tobytes(), "short.pdf")
    with pytest.raises(native_edit.EditNotApplied):
        _edit(session, 1, old, value)


@pytest.mark.parametrize("name, parsed", [
    ("ABCDEF+Arial Bold Italic", ("arialitalic", 700)),
    ("Arial-BoldItalicMT", ("arialitalic", 700)),
    ("arial bold italic", ("arialitalic", 700)),
    ("Arial Bold", ("arial", 700)),
    ("Times-Italic", ("timesitalic", 400)),
    ("Gowun Batang Regular", ("gowunbatang", 400)),
])
def test_slanted_faces_are_their_own_faces(name, parsed):
    assert fonts._family_and_weight(name) == parsed


@pytest.mark.skipif(not Path("/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf").exists(),
                    reason="macOS Arial Bold Italic")
def test_installed_bold_italic_face_is_found(offline, monkeypatch):
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", "/System/Library/Fonts/Supplemental:" + str(BUNDLED))
    _clear()
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_font(fontname="AB", fontfile="/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf")
    page.insert_text((30, 50), "Test", fontname="AB", fontsize=12)
    doc.subset_fonts()
    session = Session()
    session.load_upload(doc.tobytes(), "arial.pdf")
    result = _edit(session, 1, "Test", "Text")
    assert not result.get("warning")
    with pymupdf.open(session.preview) as saved:
        assert all("Arial Bold Italic" in f[3] for f in saved[0].get_fonts())


def test_recipe_replay_falls_back_only_for_the_edit_that_needs_it_in_any_order(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=2)
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "Illinois")
    _edit(session, 2, "신청인", "신청금")
    page_two = _page_pixels(session, 2)
    fresh = Session()
    fresh.load_upload(raw, "boxes.pdf")
    fresh.load_recipe(json.loads(json.dumps(session.recipe())))
    assert _page_pixels(fresh, 2) == page_two


def test_index_filtered_for_a_moment_is_reused():
    fonts._index.cache_clear()
    dirs = tuple(fonts.font_dirs())
    with fonts.fonts_as_of(0.):
        first = fonts._index(dirs)
        assert fonts._index(dirs) is first


def test_web_build_refuses_a_linked_font_file(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    import wasm_build

    faces = [{"family": "Dokdo", "weight": 400}]
    monkeypatch.setattr(font_catalog, "catalog", lambda: faces)

    def acquire(face):
        path = font_catalog.cached_path(face)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"catalog")
        return path

    monkeypatch.setattr(font_catalog, "acquire", acquire)
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "cache"))
    outside = tmp_path / "outside.ttf"
    outside.write_bytes(b"keep me")
    fonts_dir = tmp_path / "site" / "fonts"
    fonts_dir.mkdir(parents=True)
    (fonts_dir / ".published.json").write_text('["Dokdo-400.ttf"]')
    (fonts_dir / "Dokdo-400.ttf").symlink_to(outside)
    with pytest.raises(ValueError):
        wasm_build.publish_fonts(tmp_path / "site")
    assert outside.read_bytes() == b"keep me"


def test_slanted_bold_new_percentage_must_show(offline):
    from pdf_patch import native_edit

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.draw_rect(pymupdf.Rect(0, 0, 65, 80), color=None, fill=(0, 0, .5))
    page.insert_text((20, 40), "Save", fontname="hebi", fontsize=12, color=(1, 1, 1))
    session = Session()
    session.load_upload(doc.tobytes(), "save.pdf")
    with pytest.raises(native_edit.EditNotApplied):
        _edit(session, 1, "Save", "Save 10%")


def test_weight_on_another_scale_says_nothing(offline):
    (offline / "user").mkdir(parents=True, exist_ok=True)
    odd = offline / "user" / "Skia.ttf"
    with TTFont(BUNDLED / "NanumGothic-Regular.ttf") as tt:
        tt["OS/2"].usWeightClass = 5
        tt.save(odd)
    assert fonts._weighs(str(odd), 400)


@pytest.mark.skipif(not Path("/System/Library/Fonts/Supplemental/Skia.ttf").exists(), reason="macOS Skia")
def test_installed_skia_face_is_found(offline, monkeypatch):
    monkeypatch.setenv("PDF_PATCH_FONT_DIRS", "/System/Library/Fonts/Supplemental:" + str(BUNDLED))
    _clear()
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_font(fontname="SK", fontfile="/System/Library/Fonts/Supplemental/Skia.ttf")
    page.insert_text((30, 50), "Test", fontname="SK", fontsize=12)
    doc.subset_fonts()
    session = Session()
    session.load_upload(doc.tobytes(), "skia.pdf")
    assert not _edit(session, 1, "Test", "Text").get("warning")


def test_recipe_keeps_the_fonts_each_edit_was_drawn_with(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=2)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "신청금")  # offline: a stand-in
    page_one = _page_pixels(session, 1)
    session.add_font(data, "Dokdo-Regular.ttf")
    _edit(session, 2, "신청인", "신청금")  # now in Dokdo
    recipe = json.loads(json.dumps(session.recipe()))
    fresh = Session()
    fresh.load_upload(raw, "boxes.pdf")
    fresh.load_recipe(recipe)
    assert _page_pixels(fresh, 1) == page_one


def test_named_lookups_are_reused():
    fonts._index.cache_clear()
    fonts.resolve("TimesNewRomanPSMT", "serif")
    hits = fonts._primary_for.cache_info().hits
    fonts.resolve("TimesNewRomanPSMT", "serif")
    assert fonts._primary_for.cache_info().hits > hits


def test_web_build_does_not_write_through_a_linked_manifest(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    import wasm_build

    monkeypatch.setattr(font_catalog, "catalog", lambda: [])
    outside = tmp_path / "outside.json"
    outside.write_text("[]")
    fonts_dir = tmp_path / "site" / "fonts"
    fonts_dir.mkdir(parents=True)
    os.link(outside, fonts_dir / ".published.json")
    wasm_build.publish_fonts(tmp_path / "site")
    assert outside.read_text() == "[]"
    assert os.stat(fonts_dir / ".published.json").st_ino != os.stat(outside).st_ino



def test_installed_files_are_taken_by_name_as_before(tmp_path):
    # 0.5.1's lookup for installed files, whatever their weight tables say (Lucida Grande).
    odd = tmp_path / "LucidaGrande.ttc"
    odd.write_bytes(b"")
    path, found = fonts._primary({"lucidagrande.ttc": str(odd),
                                  "nanumgothic.ttf": str(BUNDLED / "NanumGothic-Regular.ttf")},
                                 "LucidaGrande", "sans")
    assert found and path == str(odd)
    assert fonts._weighs(str(odd), 400, 0)


def test_reloading_a_recipe_takes_its_font_moments(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=2)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "신청금")  # offline: a stand-in
    page_one = _page_pixels(session, 1)
    first = json.loads(json.dumps(session.recipe()))
    session.add_font(data, "Dokdo-Regular.ttf")
    held = session._stand_in
    session.retry_text_edit({"doc_id": session.doc_id, "version": session.version})
    assert _page_pixels(session, 1) != page_one and held
    _edit(session, 2, "신청인", "신청금")
    session.load_recipe(first)
    assert _page_pixels(session, 1) == page_one


def test_web_build_without_fonts_refuses_a_folder_in_place_of_a_font(tmp_path):
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    import wasm_build

    (tmp_path / "fonts" / "Dokdo-400.ttf").mkdir(parents=True)
    (tmp_path / "fonts" / ".published.json").write_text('["Dokdo-400.ttf"]')
    with pytest.raises(ValueError):
        wasm_build.build(tmp_path)


def test_recipe_reload_then_undo_keeps_each_edits_fonts(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=2)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "신청금")  # offline: a stand-in
    page_one = _page_pixels(session, 1)
    first = json.loads(json.dumps(session.recipe()))
    session.add_font(data, "Dokdo-Regular.ttf")
    session.retry_text_edit({"doc_id": session.doc_id, "version": session.version})
    _edit(session, 2, "신청인", "신청금")
    session.load_recipe(first)
    assert _page_pixels(session, 1) == page_one
    session.history(redo=False)  # back before the reload: page 1 in Dokdo
    undone = _page_pixels(session, 1)
    assert undone != page_one
    _edit(session, 2, "신청금", "신청서")
    assert _page_pixels(session, 1) == undone  # another page's edit leaves page 1 alone


def test_recipe_reload_right_after_a_font_retry_redraws(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=1)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "신청금")
    page_one = _page_pixels(session, 1)
    first = json.loads(json.dumps(session.recipe()))
    session.add_font(data, "Dokdo-Regular.ttf")
    session.retry_text_edit({"doc_id": session.doc_id, "version": session.version})
    assert _page_pixels(session, 1) != page_one
    session.load_recipe(first)
    assert _page_pixels(session, 1) == page_one


def test_paragraph_under_a_link_moves_as_in_0_5_1(offline):
    doc = pymupdf.open()
    page = doc.new_page(width=260, height=215)
    page.insert_text((20, 40), "Notes", fontname="helv", fontsize=12)
    page.insert_text((20, 86), "Website", fontname="helv", fontsize=12, color=(0, 0, 1))
    box = pymupdf.Rect([w for w in page.get_text("words") if w[4] == "Website"][0][:4])
    page.insert_link({"kind": pymupdf.LINK_URI, "from": box, "uri": "https://example.com"})
    session = Session()
    session.load_upload(doc.tobytes(), "link.pdf")
    _paragraph_edit(session, "Notes", "One\nTwo\nThree")
    with pymupdf.open(session.preview) as saved:
        moved = pymupdf.Rect([w for w in saved[0].get_text("words") if w[4] == "Website"][0][:4])
        link = pymupdf.Rect(saved[0].get_links()[0]["from"])
    assert moved.y0 - box.y0 < 4  # 0.5.1's push, not the authored gap
    assert (moved & link).height > .6 * box.height


@pytest.mark.skipif(not Path("/System/Library/Fonts/Supplemental/Arial Italic.ttf").exists(), reason="macOS Arial")
def test_supplied_italic_is_not_the_upright_face(offline):
    (offline / "user").mkdir(parents=True, exist_ok=True)
    italic = offline / "user" / "Arial_Italic-0123456789ab.ttf"
    italic.write_bytes(Path("/System/Library/Fonts/Supplemental/Arial Italic.ttf").read_bytes())
    idx = {italic.name.lower(): str(italic), "nanumgothic.ttf": str(BUNDLED / "NanumGothic-Regular.ttf")}
    assert not fonts._primary(idx, "Arial", "sans")[1]
    assert fonts._primary(idx, "Arial-Italic", "sans") == (str(italic), True)


def test_identification_reads_only_installed_files_it_has_reason_to(monkeypatch):
    asked = []
    monkeypatch.setattr(font_catalog, "installed_faces", lambda families=None: asked.append(families) or ())
    monkeypatch.setattr(font_catalog, "catalog", lambda: [])
    font_catalog.identify({}, names=frozenset({"ABCDEF+HYSinMyeongJo-Medium", "T3"}))
    assert asked and asked[-1] is not None and "hysinmyeongjo" in asked[-1]


def test_recipe_replayed_with_an_empty_font_cache_fetches_the_faces_it_used(offline, monkeypatch, tmp_path):
    face = REALTEST / "Dokdo-Regular.ttf"
    if not face.exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=1)
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "신청금")  # draws with the fetched Dokdo
    drawn = _page_pixels(session, 1)
    recipe = json.loads(json.dumps(session.recipe()))
    assert any("Dokdo-400.ttf" in e.get("catalog_used", []) for e in recipe["edits"].values())
    # Another computer, or a fresh browser tab: nothing cached yet.
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "elsewhere"))
    _clear()
    fresh = Session()
    fresh.load_upload(raw, "boxes.pdf")
    fresh.load_recipe(recipe)
    assert _page_pixels(fresh, 1) == drawn


def test_edit_drawn_before_a_fetch_does_not_use_the_face_on_replay(offline, monkeypatch, tmp_path):
    face = REALTEST / "Dokdo-Regular.ttf"
    if not face.exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=2)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "신청금")  # offline: a stand-in
    stand_in = _page_pixels(session, 1)
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    _edit(session, 2, "신청인", "신청금")  # now fetched
    recipe = json.loads(json.dumps(session.recipe()))
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "elsewhere"))
    _clear()
    fresh = Session()
    fresh.load_upload(raw, "boxes.pdf")
    fresh.load_recipe(recipe)
    assert _page_pixels(fresh, 1) == stand_in


def test_growing_paragraph_leaves_a_label_on_its_panel(offline):
    doc = pymupdf.open()
    page = doc.new_page(width=260, height=215)
    page.insert_text((20, 40), "Notes", fontname="helv", fontsize=12)
    page.draw_rect(pymupdf.Rect(10, 74, 100, 90), color=None, fill=(0, 0, .5))
    page.insert_text((20, 86), "SALE", fontname="helv", fontsize=12, color=(1, 1, 1))
    session = Session()
    session.load_upload(doc.tobytes(), "panel.pdf")
    _paragraph_edit(session, "Notes", "One\nTwo\nThree")
    with pymupdf.open(session.preview) as saved:
        label = pymupdf.Rect([w for w in saved[0].get_text("words") if w[4] == "SALE"][0][:4])
    assert label.y1 < 95  # pushed 2.9 pt as in 0.5.1, still mostly on the navy panel (to 90)


@pytest.mark.skipif(not Path("/System/Library/Fonts/Supplemental/Arial Narrow.ttf").exists(), reason="macOS Arial")
def test_supplied_wider_family_is_not_the_face(offline):
    (offline / "user").mkdir(parents=True, exist_ok=True)
    narrow = offline / "user" / "Arial_Narrow-0123456789ab.ttf"
    narrow.write_bytes(Path("/System/Library/Fonts/Supplemental/Arial Narrow.ttf").read_bytes())
    idx = {narrow.name.lower(): str(narrow), "nanumgothic.ttf": str(BUNDLED / "NanumGothic-Regular.ttf")}
    for name in ("Arial", "ArialMT", "ABCDEF+Arial"):
        assert not fonts._primary(idx, name, "sans")[1]
    assert fonts._primary(idx, "ArialNarrow", "sans") == (str(narrow), True)


def _cache_catalog_face(family: str, path: Path, monkeypatch) -> None:
    data = path.read_bytes()
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    font_catalog.acquire([f for f in font_catalog.catalog() if f["family"] == family][0])
    _clear()


def test_an_edit_drawn_with_a_cached_face_stays_so_when_another_page_is_edited(offline, monkeypatch):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    data = (REALTEST / "Dokdo-Regular.ttf").read_bytes()
    _cache_catalog_face("Dokdo", REALTEST / "Dokdo-Regular.ttf", monkeypatch)
    with pymupdf.open() as doc:
        for number in range(2):
            page = doc.new_page(width=420, height=200)
            if number == 0:
                page.insert_font(fontname="DK", fontbuffer=data)
                for _ in range(2):  # overprinted, as bold is sometimes made
                    page.insert_text((20, 40), "신청인", fontname="DK", fontsize=16)
            page.insert_text((20, 120), "Notes", fontname="helv", fontsize=12)
        doc.subset_fonts()
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "over.pdf")
    _edit(session, 1, "신청인", "Test")
    first = _page_pixels(session, 1)
    _edit(session, 2, "Notes", "News")
    assert _page_pixels(session, 1) == first
    _edit(session, 1, "Notes", "News")  # the same page: not refused


@pytest.mark.parametrize("value", ["신청인명", "신청인수"])
def test_extension_with_a_cached_face_saves_as_in_0_5_1(offline, monkeypatch, value):
    face = REALTEST / "GasoekOne-400.ttf"
    if not face.exists():
        pytest.skip("Gasoek One fixture")
    _cache_catalog_face("Gasoek One", face, monkeypatch)
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=200)
        page.insert_font(fontname="GS", fontbuffer=face.read_bytes())
        page.insert_text((20, 40), "신청인", fontname="GS", fontsize=16)
        doc.subset_fonts()
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "gasoek.pdf")
    _edit(session, 1, "신청인", value)
    with pymupdf.open(session.preview) as saved:
        assert value in saved[0].get_text()


def test_supplied_family_with_a_longer_name_is_not_the_face(offline):
    face = REALTEST / "EastSeaDokdo-400.ttf"
    if not face.exists():
        pytest.skip("East Sea Dokdo fixture")
    (offline / "user").mkdir(parents=True, exist_ok=True)
    supplied = offline / "user" / "East_Sea_Dokdo-Regular-0123456789ab.ttf"
    supplied.write_bytes(face.read_bytes())
    idx = {supplied.name.lower(): str(supplied), "nanumgothic.ttf": str(BUNDLED / "NanumGothic-Regular.ttf")}
    assert not fonts._primary(idx, "ABCDEF+Dokdo-Regular", "sans")[1]
    assert fonts._primary(idx, "EastSeaDokdo-Regular", "sans") == (str(supplied), True)


def test_recipe_replay_fetches_a_face_found_by_name(offline, monkeypatch, tmp_path):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    data = (REALTEST / "Dokdo-Regular.ttf").read_bytes()
    _cache_catalog_face("Dokdo", REALTEST / "Dokdo-Regular.ttf", monkeypatch)
    with pymupdf.open() as doc:  # too few letters to identify by shape: found by name
        page = doc.new_page(width=420, height=200)
        page.insert_font(fontname="DK", fontbuffer=data)
        page.insert_text((20, 40), "신청인", fontname="DK", fontsize=16)
        doc.subset_fonts()
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "named.pdf")
    _edit(session, 1, "신청인", "신청금")
    drawn = _page_pixels(session, 1)
    recipe = json.loads(json.dumps(session.recipe()))
    assert any("Dokdo-400.ttf" in e.get("catalog_used", []) for e in recipe["edits"].values())
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "elsewhere"))
    _clear()
    fresh = Session()
    fresh.load_upload(raw, "named.pdf")
    fresh.load_recipe(recipe)
    assert _page_pixels(fresh, 1) == drawn


def test_offline_replay_keeps_its_look_when_the_face_arrives_later(offline, monkeypatch, tmp_path):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=2)
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    _edit(session, 1, "신청인", "신청금")  # with the fetched Dokdo
    recipe = json.loads(json.dumps(session.recipe()))
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "elsewhere"))
    _clear()

    def offline_download(entry):
        raise OSError("offline")

    monkeypatch.setattr(font_catalog, "download", offline_download)
    fresh = Session()
    fresh.load_upload(raw, "boxes.pdf")
    fresh.load_recipe(recipe)  # offline: drawn without Dokdo
    replayed = _page_pixels(fresh, 1)
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)  # back online
    _edit(fresh, 2, "신청인", "신청금")
    assert _page_pixels(fresh, 1) == replayed


def _fresh_cache(monkeypatch, path):
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(path))
    _clear()


@pytest.mark.parametrize("value", ["Illinois", "신청금"])
def test_recipe_from_a_tab_without_the_supplied_face_replays_as_drawn(offline, monkeypatch, tmp_path, value):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=1)
    _fresh_cache(monkeypatch, tmp_path / "tab-b")
    other = Session()
    other.add_font(data, "Dokdo-Regular.ttf")  # tab B has the face, from before tab A's edit
    _fresh_cache(monkeypatch, tmp_path / "tab-a")
    first = Session()
    first.load_upload(raw, "boxes.pdf")
    _edit(first, 1, "신청인", value)  # tab A has no Dokdo: a stand-in
    drawn = _page_pixels(first, 1)
    recipe = json.loads(json.dumps(first.recipe()))
    _fresh_cache(monkeypatch, tmp_path / "tab-b")
    other.load_upload(raw, "boxes.pdf")
    other.load_recipe(recipe)
    assert _page_pixels(other, 1) == drawn


def test_recipe_drawn_with_a_supplied_face_replays_with_the_same_file(offline, monkeypatch, tmp_path):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=1)
    first = Session()
    first.load_upload(raw, "boxes.pdf")
    first.add_font(data, "Dokdo-Regular.ttf")
    _edit(first, 1, "신청인", "신청금")
    drawn = _page_pixels(first, 1)
    recipe = json.loads(json.dumps(first.recipe()))
    assert any(n.startswith("user/") for e in recipe["edits"].values() for n in e.get("catalog_used", []))
    _fresh_cache(monkeypatch, tmp_path / "later")
    other = Session()
    other.add_font(data, "Dokdo-Regular.ttf")  # the same file, supplied again
    other.load_upload(raw, "boxes.pdf")
    other.load_recipe(recipe)
    assert _page_pixels(other, 1) == drawn


def test_direct_writers_fall_back_as_in_0_5_1(offline, monkeypatch, tmp_path):
    from pdf_patch import native_edit, reflow
    from pdf_patch.session import TextEdit, apply

    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    data = (REALTEST / "Dokdo-Regular.ttf").read_bytes()
    _cache_catalog_face("Dokdo", REALTEST / "Dokdo-Regular.ttf", monkeypatch)
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=200)
        page.insert_font(fontname="DK", fontbuffer=data)
        page.draw_rect(pymupdf.Rect(15, 20, 56, 48))
        page.insert_text((20, 40), "신청인", fontname="DK", fontsize=16)
        page.insert_text((20, 120), "신청인은 서류를 제출하고 기한을 지킨다", fontname="DK", fontsize=16)
        doc.subset_fonts()
        src = tmp_path / "src.pdf"
        doc.save(src)
        rect = list(pymupdf.Rect([w for w in page.get_text("words") if w[4] == "신청인"][0][:4]))
    assert native_edit.edit_text(str(src), str(tmp_path / "a.pdf"), 1, rect, "Illinois", reflow=True).get("status") != "no_room"
    assert reflow.reflow_text(str(src), str(tmp_path / "b.pdf"), 1, rect, "Illinois").get("status") != "no_room"
    apply(src, tmp_path / "c.pdf", [TextEdit(page=1, rect=rect, value="Illinois", kind="edit_text", scope="word")])
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        with pymupdf.open(tmp_path / name) as saved:
            assert "Illinois" in saved[0].get_text()


def _render(path, page=0, zoom=4):
    with pymupdf.open(path) as doc:
        return doc[page].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).samples


def _without_cache(monkeypatch, tmp_path, run):
    """What the same call gives with no downloaded or supplied face on hand (0.5.1)."""
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "empty-cache"))
    _clear()
    try:
        return run()
    finally:
        monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "cache-back"))


def test_cli_fill_with_a_cached_face_writes_as_in_0_5_1(offline, monkeypatch, tmp_path):
    from pdf_patch import fill as fill_mod

    face = REALTEST / "GasoekOne-400.ttf"
    if not face.exists():
        pytest.skip("Gasoek One fixture")
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=200)
        page.insert_font(fontname="GS", fontbuffer=face.read_bytes())
        page.insert_text((20, 40), "생년월일", fontname="GS", fontsize=16)
        page.draw_rect(pymupdf.Rect(100, 24, 150, 46))
        page.insert_text((153, 40), "접수번호", fontname="GS", fontsize=16)
        page.draw_rect(pymupdf.Rect(230, 24, 330, 46))
        doc.subset_fonts()
        src = tmp_path / "form.pdf"
        doc.save(src)
    fields = fill_mod.detect(str(src)) if hasattr(fill_mod, "detect") else None
    ids = [f.id for f in fields] if fields else ["p1-f01"]
    values = {i: "19901231" for i in ids}
    _without_cache(monkeypatch, tmp_path, lambda: fill_mod.fill(str(src), str(tmp_path / "plain.pdf"), values))
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(offline))
    _clear()
    _cache_catalog_face("Gasoek One", face, monkeypatch)
    fill_mod.fill(str(src), str(tmp_path / "cached.pdf"), values)
    assert _render(tmp_path / "cached.pdf") == _render(tmp_path / "plain.pdf")


@pytest.mark.parametrize("fixture, family", [("GasoekOne-400.ttf", "Gasoek One"), ("Dokdo-Regular.ttf", "Dokdo")])
def test_a_face_that_shaped_the_fallback_is_kept_for_redraws(offline, monkeypatch, fixture, family):
    face = REALTEST / fixture
    if not face.exists():
        pytest.skip(f"{family} fixture")
    data = face.read_bytes()
    _cache_catalog_face(family, face, monkeypatch)
    with pymupdf.open() as doc:
        for number in range(2):
            page = doc.new_page(width=420, height=200)
            if number == 0:
                page.insert_font(fontname="FF", fontbuffer=data)
                page.insert_text((20, 40), "신청인", fontname="FF", fontsize=16)
            page.insert_text((20, 120), "Notes", fontname="helv", fontsize=12)
        doc.subset_fonts()
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "mark.pdf")
    _edit(session, 1, "신청인", "※신청인")
    first = _page_pixels(session, 1)
    _edit(session, 2, "Notes", "News")
    assert _page_pixels(session, 1) == first
    _edit(session, 1, "Notes", "News")  # the same page: not refused


@pytest.mark.parametrize("writer", ["native", "session"])
def test_text_past_its_space_with_a_cached_face_writes_as_in_0_5_1(offline, monkeypatch, tmp_path, writer):
    from pdf_patch import native_edit
    from pdf_patch.session import TextEdit, apply

    face = REALTEST / "Jua-400.ttf"
    if not face.exists():
        pytest.skip("Jua fixture")
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=200)
        page.insert_font(fontname="JU", fontbuffer=face.read_bytes())
        page.insert_text((20, 40), "Ohio", fontname="JU", fontsize=16)
        page.insert_text((74, 40), "Code", fontname="helv", fontsize=16)
        doc.subset_fonts()
        src = tmp_path / "words.pdf"
        doc.save(src)
        rect = list(pymupdf.Rect([w for w in page.get_text("words") if w[4] == "Ohio"][0][:4]))

    def run(dst):
        if writer == "native":
            return native_edit.edit_text(str(src), str(dst), 1, rect, "Tennessee")
        return apply(src, dst, [TextEdit(page=1, rect=rect, value="Tennessee", kind="edit_text", scope="line")])

    _without_cache(monkeypatch, tmp_path, lambda: run(tmp_path / "plain.pdf"))
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(offline))
    _clear()
    _cache_catalog_face("Jua", face, monkeypatch)
    run(tmp_path / "cached.pdf")
    assert _render(tmp_path / "cached.pdf", zoom=8) == _render(tmp_path / "plain.pdf", zoom=8)


def _gasoek_line(tmp_path, first, second, *, helv_at=None):
    face = REALTEST / "GasoekOne-400.ttf"
    if not face.exists():
        pytest.skip("Gasoek One fixture")
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=200)
        page.insert_font(fontname="GS", fontbuffer=face.read_bytes())
        page.insert_text((20, 40), first, fontname="GS", fontsize=16)
        if helv_at:
            page.insert_text((helv_at, 40), second, fontname="helv", fontsize=16)
        else:
            page.insert_text((20, 120), second, fontname="GS", fontsize=16)
        doc.subset_fonts()
        src = tmp_path / "line.pdf"
        doc.save(src)
        word = first.split()[0]
        rect = list(pymupdf.Rect([w for w in page.get_text("words") if w[4] == word][0][:4]))
    return src, rect, face.read_bytes()


@pytest.mark.parametrize("writer", ["native", "session"])
def test_a_failed_fallback_leaves_the_previous_output(offline, monkeypatch, tmp_path, writer):
    from pdf_patch import native_edit
    from pdf_patch.session import TextEdit, apply

    src, rect, _ = _gasoek_line(tmp_path, "100", "Code", helv_at=69)
    _cache_catalog_face("Gasoek One", REALTEST / "GasoekOne-400.ttf", monkeypatch)
    dst = tmp_path / "out.pdf"
    dst.write_bytes(b"previous output")
    with pytest.raises(Exception):
        if writer == "native":
            native_edit.edit_text(str(src), str(dst), 1, rect, "−123456")
        else:
            apply(src, dst, [TextEdit(page=1, rect=rect, value="−123456", kind="edit_text", scope="fixed")])
    assert dst.read_bytes() == b"previous output"
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".kept")] == []


def test_a_face_fetched_while_drawing_does_not_run_into_the_next_word(offline, monkeypatch, tmp_path):
    from pdf_patch import reflow

    src, rect, data = _gasoek_line(tmp_path, "등록번호 확인", "신청인은 서류를 제출하고 기한을 지킨다")

    def unavailable(entry):
        raise OSError("offline")

    monkeypatch.setattr(font_catalog, "download", unavailable)
    reflow.reflow_text(str(src), str(tmp_path / "plain.pdf"), 1, rect, "1234567890")
    monkeypatch.setenv("PDF_PATCH_FONT_CACHE", str(tmp_path / "fresh-cache"))
    _clear()
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)  # first use: fetched mid-draw
    reflow.reflow_text(str(src), str(tmp_path / "fetched.pdf"), 1, rect, "1234567890")
    for name in ("plain.pdf", "fetched.pdf"):
        with pymupdf.open(tmp_path / name) as saved:
            words = {w[4]: w for w in saved[0].get_text("words") if w[1] < 60}
            assert words["1234567890"][2] <= words["확인"][0] + .5, name  # laid out with the face drawn


def test_a_supplied_collection_does_not_lend_an_italic_face(offline):
    collection = Path("/System/Library/Fonts/Helvetica.ttc")
    if not collection.exists():
        pytest.skip("macOS Helvetica collection")
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=200)
        page.insert_text((20, 40), "City", fontname="helv", fontsize=16)
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "city.pdf")
    session.add_font(collection.read_bytes(), "Helvetica.ttc")
    _edit(session, 1, "City", "Gdańsk")
    with pymupdf.open(session.preview) as saved:
        for _, _, _, name, _, _ in [f for f in saved[0].get_fonts()]:
            assert "Oblique" not in name and "Italic" not in name


def test_a_recipe_keeps_a_supplied_name_with_dots(offline, monkeypatch, tmp_path):
    if not (REALTEST / "Dokdo-Regular.ttf").exists():
        pytest.skip("Dokdo fixture")
    raw, data = _boxed_dokdo(pages=1)
    session = Session()
    session.load_upload(raw, "boxes.pdf")
    session.add_font(data, "Dokdo...ttf")
    _edit(session, 1, "신청인", "신청금")
    recipe = json.loads(json.dumps(session.recipe()))
    fresh = Session()
    fresh.add_font(data, "Dokdo...ttf")
    fresh.load_upload(raw, "boxes.pdf")
    fresh.load_recipe(recipe)
    assert _page_pixels(fresh, 1) == _page_pixels(session, 1)


def test_document_writer_on_first_use_does_not_run_into_the_next_word(offline, monkeypatch, tmp_path):
    from pdf_patch import reflow

    src, rect, data = _gasoek_line(tmp_path, "등록번호 확인", "신청인은 서류를 제출하고 기한을 지킨다")
    monkeypatch.setattr(font_catalog, "download", lambda entry: data)  # fetched during the edit
    with pymupdf.open(src) as doc:
        reflow.edit_native_document(doc, 1, rect, "1234567890")
        doc.save(tmp_path / "doc.pdf")
    with pymupdf.open(tmp_path / "doc.pdf") as saved:
        words = {w[4]: w for w in saved[0].get_text("words") if w[1] < 60}
        assert words["1234567890"][2] <= words["확인"][0] + .5


def test_edits_need_no_hard_links(offline, monkeypatch):
    face = REALTEST / "GasoekOne-400.ttf"
    if not face.exists():
        pytest.skip("Gasoek One fixture")
    _cache_catalog_face("Gasoek One", face, monkeypatch)
    monkeypatch.delattr(os, "link")  # as in Pyodide
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=200)
        page.insert_font(fontname="GS", fontbuffer=face.read_bytes())
        page.insert_text((20, 40), "신청인", fontname="GS", fontsize=16)
        doc.subset_fonts()
        raw = doc.tobytes()
    session = Session()
    session.load_upload(raw, "gasoek.pdf")
    _edit(session, 1, "신청인", "신청인명")
    with pymupdf.open(session.preview) as saved:
        assert "신청인명" in saved[0].get_text()


def test_an_interrupted_retry_leaves_the_previous_output_and_its_neighbours(offline, monkeypatch, tmp_path):
    from pdf_patch import native_edit

    face = REALTEST / "Jua-400.ttf"
    if not face.exists():
        pytest.skip("Jua fixture")
    _cache_catalog_face("Jua", face, monkeypatch)
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=200)
        page.insert_font(fontname="JU", fontbuffer=face.read_bytes())
        page.insert_text((20, 40), "Ohio", fontname="JU", fontsize=16)
        page.insert_text((74, 40), "Code", fontname="helv", fontsize=16)
        doc.subset_fonts()
        src = tmp_path / "words.pdf"
        doc.save(src)
        rect = list(pymupdf.Rect([w for w in page.get_text("words") if w[4] == "Ohio"][0][:4]))
    dst = tmp_path / ("n" * 240 + ".pdf")  # a long name is fine
    dst.write_bytes(b"previous output")
    neighbour = tmp_path / f"{dst.name[:200]}.{os.getpid()}.kept"
    neighbour.write_bytes(b"someone else's file")
    real = native_edit.edit_text_document
    calls = []

    def interrupted(*a, **k):
        calls.append(1)
        if len(calls) == 2:  # the 0.5.1 retry
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(native_edit, "edit_text_document", interrupted)
    with pytest.raises(KeyboardInterrupt):
        native_edit.edit_text(str(src), str(dst), 1, rect, "Tennessee")
    assert dst.read_bytes() == b"previous output"
    assert neighbour.read_bytes() == b"someone else's file"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "font-cache") == sorted(
        [src.name, dst.name, neighbour.name])
    monkeypatch.setattr(native_edit, "edit_text_document", real)
    native_edit.edit_text(str(src), str(dst), 1, rect, "Tennessee")
    assert dst.read_bytes().startswith(b"%PDF")


def test_a_supplied_collection_is_not_taken_as_the_named_face(offline):
    supplied = offline / "user" / "Avenir_Next-0123456789ab.ttc"
    collection = Path("/System/Library/Fonts/Avenir Next.ttc")
    if not collection.exists():
        pytest.skip("macOS Avenir Next collection")
    supplied.parent.mkdir(parents=True, exist_ok=True)
    supplied.write_bytes(collection.read_bytes())
    idx = {supplied.name.lower(): str(supplied), "nanumgothic.ttf": str(BUNDLED / "NanumGothic-Regular.ttf")}
    assert not fonts._primary(idx, "AvenirNext-Regular", "sans")[1]


def test_scan_retries_are_not_refusals(offline, monkeypatch, tmp_path):
    from pdf_patch import scan_face

    face = REALTEST / "Jua-400.ttf"
    if not face.exists():
        pytest.skip("Jua fixture")
    _cache_catalog_face("Jua", face, monkeypatch)
    calls = []

    def run(out):
        calls.append(fonts._FONTS_AS_OF.get())
        raise scan_face._RetryWeight(0, {})

    with pytest.raises(scan_face._RetryWeight):
        fonts.released_fallback(run, tmp_path / "a.pdf", tmp_path / "b.pdf", passthrough=scan_face.RETRIES)
    assert calls == [None]


def test_growth_that_reaches_the_next_paragraph_keeps_their_gap(offline):
    def lower(page):
        page.insert_text((20, 72), "Second paragraph", fontname="helv", fontsize=12)

    session = Session()
    session.load_upload(_notes_page(lower), "push.pdf")
    _paragraph_edit(session, "Notes", "One\nTwo\nThree\nFour")
    with pymupdf.open(session.preview) as doc:
        lines = sorted((ln["bbox"][1], ln["bbox"][3], "".join(s["text"] for s in ln["spans"]))
                       for b in doc[0].get_text("dict")["blocks"] for ln in b.get("lines", ()))
    four = next(l for l in lines if l[2] == "Four")
    second = next(l for l in lines if l[2] == "Second paragraph")
    assert second[0] - four[1] >= 6  # moved clear of the growth, not merely touching it


def test_kept_gap_crosses_a_page_background(offline):
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=260)  # portrait, as a printed page
    page.draw_rect(pymupdf.Rect(10, 10, 190, 250), color=None, fill=(1, 1, 1))
    page.insert_text((20, 40), "Notes", fontname="helv", fontsize=12)
    page.insert_text((20, 72), "Second paragraph", fontname="helv", fontsize=12)
    session = Session()
    session.load_upload(doc.tobytes(), "push.pdf")
    _paragraph_edit(session, "Notes", "One\nTwo\nThree\nFour")
    with pymupdf.open(session.preview) as doc:
        lines = sorted((ln["bbox"][1], ln["bbox"][3], "".join(s["text"] for s in ln["spans"]))
                       for b in doc[0].get_text("dict")["blocks"] for ln in b.get("lines", ()))
    four = next(l for l in lines if l[2] == "Four")
    second = next(l for l in lines if l[2] == "Second paragraph")
    assert second[0] - four[1] >= 6


def test_released_edits_keep_0_5_1_gaps(offline):
    from pdf_patch import fonts

    def lower(page):
        page.insert_text((20, 72), "Second paragraph", fontname="helv", fontsize=12)

    session = Session()
    session.load_upload(_notes_page(lower), "push.pdf")
    with fonts.fonts_as_of(0.):
        assert fonts.layout_released()
    with fonts.watching_layout() as newer:
        _paragraph_edit(session, "Notes", "One\nTwo\nThree\nFour")
    assert newer  # this edit used the kept gap; a failure would have been redrawn as 0.5.1
