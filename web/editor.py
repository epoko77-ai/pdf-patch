"""A single-document browser session backed by Pyodide MEMFS."""
import json
from pathlib import Path

import pymupdf

from pdf_patch import fields, fill
from pdf_patch.geometry import rect_to_displayed
from observations import observed_words
from ocr_bridge import recognize

SOURCE = Path("/tmp/input.pdf")
OUTPUT = Path("/tmp/filled.pdf")
PREVIEW = Path("/tmp/preview.png")
by_page = {}


def reset():
    by_page.clear()
    for file in (SOURCE, OUTPUT, PREVIEW):
        file.unlink(missing_ok=True)


async def inspect_page(number):
    with pymupdf.open(SOURCE) as doc:
        if doc.needs_pass:
            raise ValueError("암호로 보호된 PDF입니다.")
        page = doc[number]
        if number not in by_page:
            if not page.get_text("words") and page.get_image_info():
                words = await recognize(page)
                with observed_words(SOURCE.read_bytes(), number, words):
                    found = fields.detect_fields(doc, number, ocr=True)
            else:
                found = fields.detect_fields(doc, number)
            by_page[number] = found
        zoom = min(2, 1600 / max(page.rect.width, page.rect.height))
        page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).save(str(PREVIEW))
        return json.dumps({
            "page": number, "pages": len(doc), "size": [page.rect.width, page.rect.height],
            "fields": [{"id": f.id, "label": f.label, "kind": f.kind,
                        "rect": list(rect_to_displayed(page, f.rect))} for f in by_page[number]],
        })


def export(values):
    all_fields = [f for found in by_page.values() for f in found]
    report = fill.fill(str(SOURCE), str(OUTPUT), json.loads(values), all_fields)
    with SOURCE.open("rb") as before, OUTPUT.open("rb") as after:
        while chunk := before.read(65536):
            if after.read(len(chunk)) != chunk:
                raise ValueError("원본 PDF의 증분 저장을 확인할 수 없습니다.")
        if not after.read(1):
            raise ValueError("PDF에 저장된 변경 사항이 없습니다.")
    return len(report)
