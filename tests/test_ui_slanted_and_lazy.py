from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from threading import Event

import numpy as np
import pymupdf as pdf
import pytest

from acceptance.fixtures import make
from acceptance.pdf_oracle import verify
from pdf_patch import overlay, ui
from pdf_patch.fields import Field


@pytest.mark.parametrize("use_ocr", [False, True])
@pytest.mark.parametrize("text_matrix", [False, True])
def test_horizontal_print_and_diagonal_hidden_word(tmp_path, monkeypatch, use_ocr, text_matrix):
    src = tmp_path / "tilted.pdf"
    with pdf.open() as original, pdf.open() as scan:
        pg = original.new_page(width=240, height=160)
        pg.insert_text((20, 65), "AUTHOR", fontsize=16)
        pg.insert_text((100, 65), "WOOLF", fontsize=16)
        image = pg.get_pixmap(matrix=pdf.Matrix(3, 3))
        word = (99, 52, 159, 66, "WOOLF", 1, 0, 0)
        pg = scan.new_page(width=240, height=160)
        pg.insert_image(pg.rect, pixmap=image)
        pg.insert_text((20, 65), "AUTHOR", fontsize=16, render_mode=3)
        if text_matrix:
            show = b"BT 3 Tr /helv 16 Tf .81915 -.57358 .57358 .81915 100 95 Tm 110 Tz (WOOLF) Tj ET"
            pg.set_contents(overlay.new_stream_object(scan, "<<>>", pg.read_contents() + b"\n" + show))
        else:
            pg.insert_text((100, 65), "WOOLF", fontsize=16, render_mode=3,
                           morph=(pdf.Point(100, 65), pdf.Matrix(-35)))
        scan.save(src)
    monkeypatch.setattr(ui.local_ocr, "available", lambda: use_ocr)
    monkeypatch.setattr(ui.local_ocr, "page_words", lambda pg: [word])
    with closing(ui.Session(str(src), allow_ocr=use_ocr)) as session:
        target = next(w for w in session.word_targets(1) if w["text"] == "WOOLF")
        box = pdf.Rect(target["rect"])
        assert box.x0 < 102 and box.x1 > 154 and box.height < 17
        session.correct_text(dict(page=1, rect=list(box), layer_rect=target["layer_rect"], value="WAVES"))
        with pdf.open(src) as before, pdf.open(session.preview) as after:
            assert [w[4] for w in after[0].get_text("words")] == ["AUTHOR", "WAVES"]
            assert before[0].search_for("AUTHOR") == after[0].search_for("AUTHOR")
            readback, = after[0].search_for("WAVES")
            assert abs(readback.x1 - box.x1) < 1
            pix = [doc[0].get_pixmap(matrix=pdf.Matrix(2, 2)) for doc in [before, after]]
            delta = np.any(np.frombuffer(pix[0].samples, np.uint8).reshape(-1, 480, 3)
                           != np.frombuffer(pix[1].samples, np.uint8).reshape(-1, 480, 3), axis=2)
            region = (box * pdf.Matrix(2, 2)).irect
            assert delta[region.y0:region.y1, region.x0:region.x1].any()
            delta[region.y0:region.y1, region.x0:region.x1] = False
            assert not delta.any()


@pytest.mark.parametrize("hidden", [False, True])
def test_stationary_jpeg_title_keeps_source_ink(tmp_path, hidden):
    src = tmp_path / "title.pdf"
    with pdf.open() as original, pdf.open() as scan:
        pg = original.new_page(width=220, height=100)
        make.install(pg, "위임장")
        make.write(pg, (40, 60), "위임장", size=18)
        pix = pg.get_pixmap(matrix=pdf.Matrix(4, 4), colorspace=pdf.csGRAY)
        word = pg.search_for("위임장")[0]
        y, x = np.nonzero(np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width) < 180)
        ink = [float(v)/4 for v in (x.min()-1, y.min()-1, x.max()+2, y.max()+2)]
        page = scan.new_page(width=220, height=100)
        page.insert_image(page.rect, stream=pix.tobytes("jpeg", jpg_quality=85))
        if hidden:
            make.install(page, "위임장")
            make.write(page, (40, 60), "위임장", size=18, hidden=True)
        scan.save(src)
    with closing(ui.Session(str(src), allow_ocr=False)) as session:
        with pdf.open(src) as doc:
            spans = ui.inspector.text_spans(doc[0])
            match = ui._hidden_run(spans, pdf.Rect(ink), "위임장", doc[0].rotation_matrix) if hidden else None
        edit = dict(rect=ink, layer_rect=match[1] if match else None, page=1, value="확인서", scope="word")
        session.correct_text(edit)
        checked = verify(src, session.preview, [dict(key="title", page=1, rect=list(word), scan=True,
                                                    old="위임장", text="확인서", scan_edit=edit)], tmp_path)
        assert checked["errors"] == []


class PausedExecutor:
    def __init__(self):
        self.started = Event()
        self.result = Future()

    def submit(self, fn, *args):
        if args[-1] == 1:
            first = Future()
            first.set_result(fn(*args))
            return first
        self.started.set()
        assert self.result.set_running_or_notify_cancel()
        return self.result

    def shutdown(self, **kwargs):
        pass


@pytest.mark.parametrize("switch", [False, True])
def test_lazy_analysis_does_not_block_or_replace_edits(monkeypatch, switch):
    def fields(doc, page):
        assert page == 0  # Page 1 is read with the document; later pages wait for a request.
        return [Field("p1-f01", 1, "cell", [20, 20, 90, 60])]

    monkeypatch.setattr(ui, "detect_fields", fields)
    pool = PausedExecutor()
    with pdf.open() as source:
        for _ in range(3):
            source.new_page(width=200, height=100)
        raw = source.tobytes()
    with closing(ui.Session(defer_ocr=True, allow_ocr=False, ocr_executor=pool)) as session:
        info = session.load_upload(raw)
        assert info["pending_pages"] == [2, 3] and len(info["fields"]) == 1
        info = session.analyze_page(info["doc_id"], 1)
        assert info["pending_pages"] == [2, 3] and len(info["fields"]) == 1
        with ThreadPoolExecutor(1) as requests:
            result = requests.submit(session.analyze_page, info["doc_id"], 2)
            assert pool.started.wait(2)
            try:
                assert session.render(1).startswith(b"\x89PNG")
                session.set_value("p1-f01", "7")
                if switch:
                    session.load_upload(raw)
            finally:
                pool.result.set_result([Field("p2-f01", 2, "cell", [20, 20, 90, 60])])
            if switch:
                with pytest.raises(ui.UIError):
                    result.result()
                assert [f.id for f in session.fields] == ["p1-f01"] and session.info()["pending_pages"] == [2, 3]
            else:
                assert result.result()["values"] == {"p1-f01": "7"}
                assert session.analyze_page(info["doc_id"], 2)["pending_pages"] == [3]
                restored = session.history(False)
                assert not restored["values"] and [f["id"] for f in restored["fields"]] == ["p1-f01", "p2-f01"]
