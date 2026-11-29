"""Fill one PDF per spreadsheet row; reports contain only row numbers and status codes."""

from __future__ import annotations

import csv
import io
from contextlib import contextmanager
from datetime import date, datetime
import itertools
from pathlib import Path
import re
import tempfile
import unicodedata
from zipfile import BadZipFile

import pymupdf

from .fields import detect_fields
from .fill import fill, match_values
from .i18n import tr


def _cell(cell) -> str | None:
    value = cell.value
    if value is None:
        return ""
    if cell.data_type in ("f", "e"):
        return None
    if isinstance(value, datetime) and value.time() == datetime.min.time():
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, int) and re.fullmatch(r"0{2,64}", cell.number_format):
        return str(value).zfill(len(cell.number_format))
    return str(value)


@contextmanager
def _rows(path: Path):
    ext = path.suffix.lower()
    if ext in (".csv", ".tsv"):
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            # Korean Excel saves "CSV (쉼표로 분리)" in the ANSI code page (CP949), not UTF-8.
            text = raw.decode("cp949")
        yield csv.reader(io.StringIO(text, newline=""), delimiter="\t" if ext == ".tsv" else ",", strict=True)
    elif ext == ".xlsx":
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise RuntimeError("install openpyxl for XLSX input") from None
        book = load_workbook(path, read_only=True, data_only=False, keep_links=False)
        try:
            yield ([_cell(cell) for cell in row] for row in book.worksheets[0].rows)
        finally:
            book.close()
    else:
        raise ValueError("expected CSV, TSV or XLSX")


def _stem(name: str, row: int) -> str:
    clean = unicodedata.normalize("NFC", name)
    clean = re.sub(r'[<>:"/\\|?*]', "_", clean)
    clean = "".join(c for c in clean if not unicodedata.category(c).startswith("C"))
    clean = clean.strip(" .")
    if clean.lower().endswith(".pdf"):
        clean = clean[:-4].rstrip(" .")
    # Leave space for a collision suffix, including on filesystems with byte limits.
    clean = clean.encode("utf-8")[:172].decode("utf-8", errors="ignore").rstrip(" .")
    if re.fullmatch(r"(?:con|conin\$|conout\$|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³]) *(?:\..*)?", clean, re.I):
        clean = "_" + clean
    return clean or f"row-{row:04}"


def _publish(staged: Path, stem: str, directory: Path, extension: str) -> Path:
    """Reserve a unique name without overwriting another run's output."""
    for number in itertools.count(1):
        suffix = "" if number == 1 else f"-{number}"
        dest = directory / f"{stem}{suffix}{extension}"
        try:
            with dest.open("xb"):
                pass
        except FileExistsError:
            continue
        try:
            staged.replace(dest)
        except OSError:
            dest.unlink(missing_ok=True)
            raise
        return dest


def _records(rows):
    """CSV parser errors can affect a single record. Keep completed rows reportable."""
    for number in itertools.count(2):
        try:
            row = next(rows)
        except StopIteration:
            return
        except UnicodeDecodeError:
            yield number, None
            return
        except csv.Error:
            row = None
        yield number, row


def batch(src: str | Path, data: str | Path, outdir: str | Path, *,
          name_column: str | None = None, ocr: bool = False) -> dict:
    """Use the first sheet or UTF-8 delimited data, detecting fields once per template page."""
    src, directory = Path(src), Path(outdir)
    with pymupdf.open(src) as doc:
        fields = [f for p in range(len(doc)) for f in detect_fields(doc, p, ocr=ocr)]
    directory.mkdir(exist_ok=True, parents=True)
    ok = failed = 0
    with _rows(Path(data)) as rows, tempfile.TemporaryDirectory(dir=directory) as work:
        header = [s.strip() if s else "" for s in next(rows, ())]
        if not header or "" in header or len(set(header)) != len(header):
            raise ValueError("invalid spreadsheet headers")
        if name_column is not None and name_column not in header:
            raise ValueError("missing filename column")
        name_key = name_column or ("성명" if "성명" in header else None)
        # A naming-only column need not appear on the form.
        keys = dict.fromkeys(header, "")
        if name_key:
            try:
                match_values(fields, {name_key: ""})
            except KeyError:
                del keys[name_key]
        path = Path(work) / "summary.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("row", "status", "reason"))
            staged = Path(work) / "filled.pdf"
            for number, row in _records(rows):
                reason = ""
                if row is None:
                    reason = "invalid_record"
                elif not row or all(cell == "" for cell in row):
                    continue
                elif len(row) != len(header):
                    reason = "column_count"
                elif None in row:
                    reason = "invalid_cell"
                else:
                    record = dict(zip(header, row))
                    values = {k: record[k] for k in keys if record[k].strip()}
                    if not values:
                        reason = "empty_fields"
                    else:
                        try:
                            result = fill(str(src), str(staged), values, fields=fields)
                            if not result or any(r.get("skipped") not in (None, "unchecked") for r in result):
                                reason = "field_skipped"
                            else:
                                _publish(staged, _stem(record.get(name_key, ""), number), directory, ".pdf")
                        except KeyError:
                            reason = "unknown_field"
                        except Exception:
                            # PDF libraries can include supplied text in their diagnostics.
                            reason = "fill_failed"
                writer.writerow((number, "failed" if reason else "ok", reason))
                if reason:
                    failed += 1
                else:
                    ok += 1
        summary = _publish(path, "summary", directory, ".csv")
    return {"ok": ok, "failed": failed, "summary": str(summary)}


def add_parser(sub) -> None:
    parser = sub.add_parser("batch", help=tr("help.batch"))
    parser.add_argument("pdf", help=tr("help.pdf"))
    parser.add_argument("data", help=tr("help.batchData"))
    parser.add_argument("-o", "--output", required=True, help=tr("help.batchOut"))
    parser.add_argument("--name-column", help=tr("help.nameColumn"))
    parser.add_argument("--ocr", action="store_true", help=tr("help.ocr"))

    def run(args):
        try:
            result = batch(args.pdf, args.data, args.output, name_column=args.name_column, ocr=args.ocr)
        except (csv.Error, UnicodeError, BadZipFile):
            raise ValueError("invalid spreadsheet") from None
        print(tr("cli.batchResult", **result))
        return int(bool(result["failed"]))

    parser.set_defaults(func=run)
