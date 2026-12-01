"""Positive and faulty downloads for items 12–14, built in pytest's temp directory."""

from pathlib import Path

import numpy as np
import pymupdf as pdf
import pytest

from pdf_patch import fonts, overlay
from pdf_patch.geometry import placements
from fixtures import make
from layout_oracle import PAGE_EDITS, PARAGRAPH_TEXT, SCAN_NEW
from pdf_oracle import plan, verify


@pytest.fixture(scope="module")
def sources(tmp_path_factory) -> dict[int, Path]:
    root = tmp_path_factory.mktemp("acceptance-fixtures")
    paths = {}
    for item, build in [(12, make.paragraph), (13, make.plain_document), (14, make.scan_line)]:
        paths[item] = root / f"{item}.pdf"
        build(paths[item])
    return paths


def wrapped(text: str, font: pdf.Font, size: float, width: float) -> str:
    lines = [""]
    for word in text.split():
        line = (lines[-1] + " " + word).strip()
        if font.text_length(line, fontsize=size) > width:
            lines.append(word)
        else:
            lines[-1] = line
    return "\n".join(lines)


def native_download(src: Path, dst: Path, item: int, fault: str) -> None:
    # Replace just the original paragraph streams, keeping the separate cell,
    # heading and inter-paragraph blank paper as independent pixel controls.
    with overlay.open_copy(str(src), str(dst)) as doc:
        page = doc[0]
        streams = page.get_contents()
        blocks = page.get_text("blocks")
        changes = {0: PARAGRAPH_TEXT} if item == 12 else {i: blocks[i][4] for i in (1, 3)}
        if item == 13:
            for old, new in PAGE_EDITS:
                changes = {i: s.replace(old, new) for i, s in changes.items()}
        font_path = make.FACE if item == 12 else make.FACE.with_name("NanumMyeongjo-Regular.ttf")
        font = pdf.Font(fontfile=str(font_path))
        page.insert_font(fontname="Rewrite", fontbuffer=fonts.subset_font(font_path, " ".join(changes.values())).buffer)
        for i, text in changes.items():
            size, width, leading = (14, 289, 1.32) if item == 12 else (11, 451, .96)
            x, y = (40, 85) if item == 12 else (72, 138.8 + (i - 1) * 48)
            if fault == "spill":
                x += 24
            if fault == "deleted":
                text = " ".join(text.split()[1:])
            if fault == "wrong order":
                text = " ".join(text.split()[::-1])
            if fault == "leading":
                leading += .25
            if fault == "small type":
                size -= 2
            if fault == "overlap":
                leading = .8
            if fault == "push" and i == 3:
                y += 10.56
            origin = pdf.Point(x, y)
            horizontal = .85 if fault == "condensed" else 1.
            page.insert_text(origin, wrapped(text, font, size, width / horizontal), fontsize=size,
                             fontname="Rewrite", lineheight=leading, render_mode=3 if fault == "hidden" else 0,
                             morph=(origin, pdf.Matrix(horizontal, 1)) if horizontal != 1 else None)
            added = page.get_contents()[-1]
            doc.update_stream(streams[i], doc.xref_stream(added))
            doc.update_stream(added, b"")
        if fault == "push":
            for i, dy in [(2, 10.56), (4, 21.12)]:
                doc.update_stream(streams[i], f"q 1 0 0 1 0 {-dy} cm\n".encode()
                                  + doc.xref_stream(streams[i]) + b"\nQ")
        if fault == "displaced":
            doc.update_stream(streams[4], b"q 1 0 0 1 0 -100 cm\n" + doc.xref_stream(streams[4]) + b"\nQ")
        if fault == "block collision":
            doc.update_stream(streams[2], b"q 1 0 0 1 0 27.5 cm\n" + doc.xref_stream(streams[2]) + b"\nQ")
        if fault == "stream order":
            order = streams.copy()
            order[1], order[2] = order[2], order[1]
            doc.xref_set_key(page.xref, "Contents", "[" + " ".join(f"{xref} 0 R" for xref in order) + "]")
        if fault == "exterior":
            # Blank space between two blocks, inside the overall page text envelope.
            page.draw_rect((132, 163, 134, 165), fill=(0, 0, 0))
        if fault == "cell":
            page.draw_rect((324, 197, 326, 199), fill=(0, 0, 0))
        overlay.save_incremental(doc)


def scan_download(src: Path, dst: Path, fault: str) -> tuple:
    with overlay.open_copy(str(src), str(dst)) as doc, pdf.open() as lettering:
        page = doc[0]
        image = page.get_images()[0][0]
        pixels = overlay.decode_pixels(doc, image).copy()
        # Copy the original ink to its intended destination BEFORE blanking it.
        suffix = pixels[134:186, 156:304].copy()
        pixels[134:186, 80:425] = 255
        x = {"stationary": 156, "overlap": 222}.get(fault, 248)
        y = 139 if fault == "baseline" else 134
        pixels[y:y + suffix.shape[0], x:x + suffix.shape[1]] = suffix
        native = lettering.new_page(width=340, height=180)
        make.install(native, SCAN_NEW)
        make.write(native, (42, 86), SCAN_NEW, size=16)
        pix = native.get_pixmap(matrix=pdf.Matrix(2, 2))
        raster = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
        pixels = np.minimum(pixels, raster)
        if fault == "duplicate":
            pixels[134:186, 455:603] = suffix
        if fault == "exterior":
            pixels[200:202, 500:502] = 0
        if fault == "unused paper":
            pixels[150, 632] = 254
        overlay.reencode_in_place(doc, image, pixels)
        if fault != "no layer":
            text = "접수" if fault == "stale" else SCAN_NEW
            make.install(page, text)
            make.write(page, (83 if fault == "detached" else 42, 86), text, size=16, hidden=True)
        overlay.save_incremental(doc)
        return (raster.min(axis=2) != 255).astype(np.uint8), placements(page)[0]


@pytest.mark.parametrize("item,fault,expected", [
    (12, "", None), (12, "condensed", None), (12, "hidden", "visibility"), (12, "spill", "column"),
    (12, "deleted", "readback"), (12, "wrong order", "word boxes"),
    (12, "small type", "vertical size"), (12, "leading", "leading"), (12, "overlap", "overlapping"),
    (12, "cell", "outside targets"),
    (13, "", None), (13, "push", None), (13, "displaced", "preceding text growth"),
    (13, "block collision", "overlaps the preceding block"),
    (13, "stream order", "readback"), (13, "exterior", "outside targets"),
    (14, "", None), (14, "stationary", "stationary"), (14, "baseline", "off baseline"),
    (14, "overlap", "overlaps"),
    (14, "duplicate", "duplicate suffix"), (14, "no layer", "OCR layer"), (14, "stale", "OCR layer"),
    (14, "detached", "detached"), (14, "exterior", "outside targets"), (14, "unused paper", "outside targets"),
])
def test_layout_download(sources, tmp_path, item, fault, expected):
    src = sources[item]
    dst = tmp_path / "edited.pdf"
    target = {"key": "edit", "page": 1, "checklist": item}
    if item == 14:
        target["stencil"] = scan_download(src, dst, fault)
    else:
        native_download(src, dst, item, fault)
    result = verify(src, dst, [target], str(tmp_path))
    if expected:
        assert any(expected in e for e in result["errors"]), result
    else:
        assert result["errors"] == []
        assert result["pages"][0]["outside_changed_px"] == 0


def test_plans(sources):
    paragraph = plan(sources[12], 6, 12)["edit"]
    assert 1.45 < len(paragraph["new"]) / len(paragraph["prefill"]) < 1.55
    assert paragraph["new"].count(".") >= 2
    assert paragraph["first"][1] < paragraph["last"][1]
    page = plan(sources[13], 4, 13)["edit"]
    assert sum(a != b for a, b in zip(page["original"], page["expected"])) == 2
    assert plan(sources[14], 8, 14)["edit"]["new"] == SCAN_NEW


def test_bundled_scan_line(tmp_path):
    src = Path(make.__file__).with_name("8-scan-line.pdf")
    dst = tmp_path / "edited.pdf"
    assert plan(src, 8, 14)["edit"]["new"] == SCAN_NEW
    stencil = scan_download(src, dst, "")
    target = {"key": "shift", "page": 1, "checklist": 14, "stencil": stencil}
    assert verify(src, dst, [target], str(tmp_path))["errors"] == []
