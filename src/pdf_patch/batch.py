"""Fill one PDF per spreadsheet row; reports contain only row numbers and status codes."""

from __future__ import annotations

import codecs
import csv
import io
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta
import itertools
from pathlib import Path
import posixpath
import re
import tempfile
import unicodedata
import warnings
from typing import BinaryIO, Iterator
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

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


def _open_xlsx(source: Path | BinaryIO):
    from openpyxl import load_workbook

    return load_workbook(source, read_only=True, data_only=False, keep_links=False)


def _xlsx_rows(book: ZipFile) -> Iterator[list]:
    """Read the first worksheet when the optional openpyxl package is unavailable (WASM)."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    workbook = ET.fromstring(book.read("xl/workbook.xml"))
    links = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    parts = {}
    for node in links:
        if node.get("TargetMode") != "External":
            path = posixpath.normpath(posixpath.join("xl", node.attrib["Target"])).lstrip("/")
            parts[node.attrib["Id"]] = node.attrib["Type"].rsplit("/", 1)[-1], path
    by_kind = {kind: path for kind, path in parts.values()}
    sheet = next(parts[node.get(rel)][1] for node in workbook.iter(ns + "sheet")
                 if node.get(rel) in parts and parts[node.get(rel)][0] == "worksheet")
    date1904 = workbook.find(ns + "workbookPr")
    mac_epoch = date1904 is not None and date1904.get("date1904") in ("1", "true")
    formats, styles, shared = {}, [], []
    if "styles" in by_kind:
        style = ET.fromstring(book.read(by_kind["styles"]))
        formats = {int(x.get("numFmtId")): x.get("formatCode") for x in style.iter(ns + "numFmt")}
        styles = [int(x.get("numFmtId", "0")) for x in style.findall(ns + "cellXfs/" + ns + "xf")]

    def elements(path: str, tag: str) -> Iterator[ET.Element]:
        with book.open(path) as stream:
            stack = []
            for event, elem in ET.iterparse(stream, events=("start", "end")):
                if event == "start":
                    stack.append(elem)
                else:
                    stack.pop()
                    if elem.tag == ns + tag:
                        yield elem
                        stack[-1].remove(elem)

    def rich_text(node: ET.Element) -> str:
        return "".join(t.text or "" for t in node.findall(ns + "t") + node.findall(ns + "r/" + ns + "t"))

    if "sharedStrings" in by_kind:
        shared = [rich_text(item) for item in elements(by_kind["sharedStrings"], "si")]

    def cell_value(cell: ET.Element) -> str | None:
        value = cell.findtext(ns + "v", "")
        kind = cell.get("t", "n")
        if cell.find(ns + "f") is not None or kind == "e":
            return None
        if kind == "inlineStr":
            inline = cell.find(ns + "is")
            return rich_text(inline) if inline is not None else ""
        if kind == "s":
            index = int(value)
            return shared[index] if 0 <= index < len(shared) else None
        if kind == "d" and value:
            parsed = datetime.fromisoformat(value.rstrip("Z"))
            return (parsed.date() if parsed.time() == datetime.min.time() else parsed).isoformat()
        if kind == "b":
            return str(value == "1")
        if kind == "n" and value:
            fmt = styles[int(cell.get("s", "0"))] if styles else 0
            code = formats.get(fmt, "")
            if re.fullmatch(r"0{2,64}", code):
                return str(int(value)).zfill(len(code))
            if fmt in range(14, 23) or re.search(r"[yd]", re.sub(r'"[^"]*"|\[[^]]*\]', "", code), re.I):
                serial = float(value)
                epoch = datetime(1904, 1, 1) if mac_epoch else datetime(1899, 12, 30)
                if not mac_epoch and 0 < serial < 60:
                    serial += 1
                dt = epoch + timedelta(days=serial)
                return (dt.date() if dt.time() == datetime.min.time() else dt).isoformat()
        return value

    width = 0
    previous = 0
    for element in elements(sheet, "row"):
        number = int(element.get("r", previous + 1))
        if not previous < number <= 1048576:
            raise ValueError("invalid row")
        for _ in range(previous + 1, number):
            yield []
        row = []
        for cell in element.findall(ns + "c"):
            index = len(row)
            if address := cell.get("r"):
                match = re.fullmatch(r"([A-Z]{1,3})[1-9][0-9]*", address)
                if match is None:
                    raise ValueError("invalid cell address")
                letters = match[1]
                index = 0
                for letter in letters:
                    index = index * 26 + ord(letter) - 64
                index -= 1
            if not len(row) <= index < 16384:
                raise ValueError("invalid column")
            row.extend([""] * (index - len(row)))
            try:
                row.append(cell_value(cell))
            except (ValueError, OverflowError, IndexError):
                row.append(None)
        if number == 1:
            width = len(row)
        row.extend([""] * (width - len(row)))
        yield row
        previous = number


def _decoded_cells(row: list[str]) -> list[str | None]:
    """Keep invalid bytes local to their cell even across text decoder read-ahead."""
    return [None if re.search(r"[\udc80-\udcff]", cell) else cell for cell in row]


def _private_xlsx_read(read, *args):
    """openpyxl can include the raw numeric cell in an invalid-date warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module=r"openpyxl(?:\.|$)")
        return read(*args)


@contextmanager
def spreadsheet_rows(source: BinaryIO, ext: str):
    """Iterate a seekable upload without retaining a decoded copy or a list of records."""
    if ext in (".csv", ".tsv"):
        source.seek(0)
        decoder = codecs.getincrementaldecoder("utf-8-sig")()
        encoding = "utf-8-sig"
        try:
            while chunk := source.read(65536):
                decoder.decode(chunk)
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            encoding = "cp949"
        source.seek(0)
        wrapper = io.TextIOWrapper(source, encoding=encoding, errors="surrogateescape", newline="")
        try:
            reader = csv.reader(wrapper, delimiter="\t" if ext == ".tsv" else ",", strict=True)
            yield map(_decoded_cells, reader)
        finally:
            wrapper.detach()
    elif ext == ".xlsx":
        with ZipFile(source) as archive:
            if sum(item.file_size for item in archive.infolist()) > 100 * 1024 * 1024:
                raise ValueError("spreadsheet too large")
            try:
                book = _private_xlsx_read(_open_xlsx, source)
            except ImportError:
                yield _xlsx_rows(archive)
                return
        with closing(book):
            sheet = book.worksheets[0]
            sheet.reset_dimensions()  # Ignore stale/inflated worksheet dimension declarations.

            def records():
                width = None
                rows = iter(sheet.rows)
                while (cells := _private_xlsx_read(next, rows, None)) is not None:
                    row = [_cell(cell) for cell in cells]
                    if width is None:
                        width = len(row)
                    yield row + [""] * (width - len(row))

            yield records()
    else:
        raise ValueError("expected CSV, TSV or XLSX")


@contextmanager
def _rows(path: Path):
    if path.suffix.lower() == ".xlsx":
        try:
            book = _open_xlsx(path)
        except ImportError:
            raise RuntimeError("install openpyxl for XLSX input") from None
        with closing(book):
            yield ([_cell(cell) for cell in row] for row in book.worksheets[0].rows)
        return
    with path.open("rb") as source, spreadsheet_rows(source, path.suffix.lower()) as rows:
        yield rows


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
