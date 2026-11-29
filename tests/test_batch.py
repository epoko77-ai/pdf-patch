import csv
import json
from pathlib import Path
import sys

import pymupdf
import pytest

from pdf_patch import batch, cli
from pdf_patch.assets import samples


FORM = Path(samples.__file__).with_name("mandate.pdf")


def summary(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.parametrize("ext,delim", [("csv", ","), ("tsv", "\t")])
def test_batch_names_aliases_privacy_and_detection_once(tmp_path, monkeypatch, ext, delim):
    data, out = tmp_path / ("data." + ext), tmp_path / "forms"
    with data.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh, delimiter=delim)
        writer.writerows([["파일", "성 명", "주소"], ["../../CON", "가나다", "주소, 하나"],
                          ["../../CON", "라마바", "주소 둘"], ["CON", "두번째", ""], ["실패값", "열누락"]])
    real = batch.detect_fields
    calls = []
    def detect(doc, page, **opts):
        calls.append(page)
        return real(doc, page, **opts)
    monkeypatch.setattr(batch, "detect_fields", detect)
    result = batch.batch(FORM, data, out, name_column="파일")
    assert calls == [0]
    assert result["ok"] == 3 and result["failed"] == 1
    rows = summary(result["summary"])
    assert [(r["row"], r["status"], r["reason"]) for r in rows] == [
        ("2", "ok", ""), ("3", "ok", ""), ("4", "ok", ""), ("5", "failed", "column_count")]
    files = sorted(out.glob("*.pdf"))
    assert len(files) == 3 and any(f.name.startswith("_CON") for f in files)
    for f in files:
        assert f.read_bytes().startswith(FORM.read_bytes())
    with pymupdf.open(files[0]) as doc:
        assert any(n in doc[0].get_text() for n in ("가나다", "라마바", "두번째"))
    for value in ("CON", "가나다", "주소", "실패값", "열누락"):
        assert value not in str(rows)


def test_rerun_and_failures_do_not_publish_partial_files(tmp_path, monkeypatch, capsys):
    data = tmp_path / "rows.csv"
    data.write_text("성명\n민감정보\n민감정보\n쓰기오류\n", encoding="utf-8")
    out = tmp_path / "files"
    original = batch.fill
    def flaky(src, dst, values, **kw):
        if values["성명"] == "쓰기오류":
            Path(dst).write_bytes(b"partial")
            raise ValueError("sensitive value in exception: 쓰기오류")
        return original(src, dst, values, **kw)
    monkeypatch.setattr(batch, "fill", flaky)
    for _ in range(2):
        assert cli.main(["batch", str(FORM), str(data), "-o", str(out)]) == 1
    assert sorted(f.name for f in out.glob("*.pdf")) == ["민감정보-2.pdf", "민감정보-3.pdf", "민감정보-4.pdf", "민감정보.pdf"]
    assert len(list(out.glob("*.csv"))) == 2
    assert summary(out / "summary.csv")[-1]["reason"] == "fill_failed"
    report = str(capsys.readouterr()) + (out / "summary.csv").read_text(encoding="utf-8")
    assert "민감정보" not in report and "쓰기오류" not in report


@pytest.mark.parametrize("header", ["성명,성명", "성명,", "", ",주소"])
def test_reject_empty_or_duplicate_headers(tmp_path, header):
    data = tmp_path / "bad.csv"
    data.write_text(header + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="headers"):
        batch.batch(FORM, data, tmp_path / "out")


def test_unmatched_columns_and_name_only(tmp_path):
    data = tmp_path / "rows.csv"
    data.write_text("파일,미존재\nA,비밀\nB,\n", encoding="utf-8")
    result = batch.batch(FORM, data, tmp_path / "out", name_column="파일")
    assert [r["reason"] for r in summary(result["summary"])] == ["unknown_field", "empty_fields"]
    with pytest.raises(ValueError, match="filename column"):
        batch.batch(FORM, data, tmp_path / "out", name_column="없음")


@pytest.mark.parametrize(("value", "expected"), [
    ("CON.txt", "_CON.txt"), ("LPT2", "_LPT2"), (" . ", "row-0012"),
    ("작업.pdf", "작업"), ("../sub\\name", "_sub_name"), ("가\x00나", "가나")])
def test_safe_stems(value, expected):
    assert batch._stem(value, 12) == expected
    assert len(batch._stem("한글" * 200, 2).encode()) <= 172


def test_xlsx_dates_leading_zero_formula_and_empty_cells(tmp_path):
    from datetime import date
    xl = pytest.importorskip("openpyxl")
    data = tmp_path / "sheet.xlsx"
    book = xl.Workbook()
    sheet = book.active
    sheet.append(["성명", "생년월일", "주소"])
    sheet.append(["가나다", date(2000, 2, 29), 123])
    sheet["C2"].number_format = "00000"
    sheet.append(["수식", "=1+1", None])
    sheet.append(["빈셀", None, None])
    book.save(data)
    result = batch.batch(FORM, data, tmp_path / "out")
    assert result["ok"] == 2 and result["failed"] == 1
    assert summary(result["summary"])[1]["reason"] == "invalid_cell"
    with pymupdf.open(tmp_path / "out/가나다.pdf") as d:
        text = d[0].get_text()
        assert "00123" in text and "2000-02-29" in text


def test_missing_xlsx_extra_is_actionable(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    assert cli.main(["batch", str(FORM), str(tmp_path / "book.xlsx"), "-o", str(tmp_path / "out")]) == 1
    assert "openpyxl" in capsys.readouterr().err


def test_malformed_csv_row_keeps_preceding_reports(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text('성명\n정상\n"unfinished', encoding="utf-8")
    result = batch.batch(FORM, data, tmp_path / "out")
    assert result["ok"] == result["failed"] == 1
    assert summary(result["summary"])[-1]["reason"] == "invalid_record"


def test_cp949_csv_from_korean_excel(tmp_path):
    """Korean Excel's default "CSV" is CP949; it must read the same as UTF-8."""
    from pdf_patch.batch import _rows
    data = tmp_path / "excel.csv"
    data.write_bytes("성명,주소\n홍길동,서울특별시\n".encode("cp949"))
    with _rows(data) as rows:
        assert list(rows) == [["성명", "주소"], ["홍길동", "서울특별시"]]
