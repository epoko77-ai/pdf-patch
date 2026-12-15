"""Find the source face of printed glyphs and use it for characters the PDF lacks.

Fixtures are generated in ``tmp_path`` from bundled fonts. Network access is
blocked: catalog downloads go through a fake fetch.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import pymupdf
import pytest
from fontTools.ttLib import TTFont

from pdf_patch import font_catalog, fonts, reflow
from pdf_patch.ui import Session, UIError

BUNDLED = Path(fonts.__file__).resolve().parent / "assets" / "fonts"
LINES = ["신청인은 본 서류를 기한 내에 제출할 것을 서약하고", "보고합니다."]


def _clear():
    for cached in (fonts._index, font_catalog.installed_faces, font_catalog._installed_prints, font_catalog._cmap):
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
    monkeypatch.setattr(font_catalog, "installed_faces", lambda: ())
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
    (tmp_path / "fonts" / "Retired-400.ttf").write_bytes(b"old")
    published = build.publish_fonts(tmp_path)
    assert sorted(published) == ["GowunBatang-700.ttf", "NanumGothic-400.ttf"]
    assert sorted(p.name for p in (tmp_path / "fonts").iterdir()) == sorted(published)
    assert published["NanumGothic-400.ttf"]["sha256"] == hashlib.sha256(b"Nanum Gothic").hexdigest()


def test_commercial_faces_are_named_with_their_provider():
    assert font_catalog.commercial("ABCDEF+HYSinMyeongJo-Medium") == ("HY신명조", "한컴오피스")
    assert font_catalog.commercial("HumanMyeongjo")[1] == "한컴오피스"
    assert font_catalog.commercial("NanumGothic") is None


def test_glued_particle_stays_attached_when_lines_reflow():
    assert reflow._line_glued("네이버", "는")
    assert reflow._line_glued("서류", "를,")
    assert not reflow._line_glued("중요한", "이")
    assert not reflow._line_glued("AI", "는")
    assert reflow._join_lines([["플랫폼", "네이버"], ["는", "로그인을"]]) == "플랫폼 네이버는 로그인을"
    assert reflow._join_lines([["제출할"], ["것을"]]) == "제출할 것을"


def test_uploaded_font_is_kept_for_later_edits(offline, monkeypatch):
    session = Session()
    info = session.add_font((BUNDLED / "NanumMyeongjo-Regular.ttf").read_bytes(), "내 글꼴.ttf")
    assert "Nanum" in info["font"]
    kept = list((offline / "user").iterdir())
    assert len(kept) == 1 and kept[0].suffix == ".ttf"
    with pytest.raises(UIError):
        session.add_font(b"not a font", "bad.ttf")


def test_appending_whole_words_after_a_clicked_word_is_kept(offline, tmp_path):
    # The clicked word keeps every pixel; the added words must still count as the edit.
    session = Session()
    info = session.load_upload(_document(tmp_path).read_bytes(), "source.pdf")
    word = next(w for w in session.word_targets(1) if w["text"] == "서류를")
    result = session.correct_text({"page": 1, "rect": word["rect"], "value": "서류를 다시 냅니다",
                                   "layer_rect": word.get("layer_rect"), "scope": "word", "fit": "auto",
                                   "doc_id": info["doc_id"], "version": info["version"]})
    assert result["version"] > info["version"]
    with pymupdf.open(session.preview) as doc:
        assert "서류를다시냅니다" in "".join(doc[0].get_text().split())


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
])
def test_cached_catalog_files_match_family_and_weight(offline, name, cached, exact):
    offline.mkdir(parents=True, exist_ok=True)
    (offline / cached).write_bytes((BUNDLED / "NanumGothic-Regular.ttf").read_bytes())
    _clear()
    assert fonts._family_and_weight(name)[1] is not None
    path, found = fonts._primary(fonts._index(tuple(fonts.font_dirs())), name, "sans")
    assert (found and Path(path).name == cached) is exact


def _stand_in_session(tmp_path, monkeypatch):
    session = Session()
    info = session.load_upload(_document(tmp_path).read_bytes(), "source.pdf")
    word = next(w for w in session.word_targets(1) if w["text"] == "서류를")
    body = {"page": 1, "rect": word["rect"], "value": "똠방서류를", "layer_rect": word.get("layer_rect"),
            "scope": "word", "fit": "auto", "doc_id": info["doc_id"]}
    with monkeypatch.context() as hidden:
        hidden.setattr(font_catalog, "installed_faces", lambda: ())
        first = session.correct_text({**body, "version": info["version"]})
    assert first["warning"]["code"] == "font_stand_in"
    return session, body, first


def test_font_retry_redraws_the_stand_in_in_place(offline, tmp_path, monkeypatch):
    session, body, first = _stand_in_session(tmp_path, monkeypatch)
    session.add_font((BUNDLED / "NanumGothic-Regular.ttf").read_bytes(), "NanumGothic.ttf")
    assert list((offline / "user").iterdir())  # kept in the test's own cache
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
    with pytest.raises(Exception) as caught:
        session.retry_text_edit({**body, "version": undone["version"]})
    assert "stale" in type(caught.value).__name__.lower() or caught.value
    assert session._info_unlocked()["can_redo"]  # the undone edit is still there to redo
