"""Generate reproducible acceptance PDFs using the bundled Korean fonts."""

import argparse
from pathlib import Path

import pymupdf as pdf

from pdf_patch import fonts


ROOT = Path(__file__).resolve().parents[3]
FACE = ROOT / "src/pdf_patch/assets/fonts/NanumGothic-Regular.ttf"


def write(page: pdf.Page, origin: tuple[float, float], text: str, *, size: int = 14, hidden: bool = False) -> None:
    page.insert_text(origin, text, fontsize=size, fontname="Nanum", lineheight=1.32,
                     render_mode=3 if hidden else 0)


def install(page: pdf.Page, text: str) -> None:
    page.insert_font(fontname="Nanum", fontbuffer=fonts.subset_font(FACE, text).buffer)


def save(doc: pdf.Document, path: Path) -> None:
    # These are new inputs. Omit the time-dependent file ID.
    doc.save(path, deflate=True, no_new_id=True)


def xobject(path: Path) -> None:
    first = "접수 방법을 선택하세요.\n자료는 방문 또는 등기로 보낼 수 있습니다."
    second = "처리 결과는 우편 안내문으로 알려 드립니다."
    with pdf.open() as form, pdf.open() as doc:
        inner = form.new_page(width=350, height=160)
        install(inner, first + second)
        write(inner, (12, 35), first)
        write(inner, (12, 106), second)
        page = doc.new_page(width=420, height=320)
        # show_pdf_page emits a placement Form which invokes the content Form.
        page.show_pdf_page(pdf.Rect(30, 48, 380, 208), form, 0)
        save(doc, path)


def paragraph(path: Path) -> None:
    body = ("작성한 신청서 원본은 안내 창구로 전달합니다.\n"
            "이후 담당자가 서명을 확인하고 번호를 적습니다.\n"
            "처리가 끝나면 결과를 우편으로 보냅니다.")
    cell = "주민등록사실확인서 보관표"
    with pdf.open() as doc:
        page = doc.new_page(width=430, height=320)
        install(page, body + cell)
        write(page, (40, 85), body)
        page.draw_rect((40, 177, 340, 220), width=1)
        write(page, (53, 203), cell)
        save(doc, path)


def plain_document(path: Path) -> None:
    """Reproduce the owner's plain-document text and layout for clean checkouts."""
    title = "2026년도 정보화 사업 추진 계획 안내"
    body = [
        "1. 추진 배경: 행정 문서의 디지털 전환을 위해 2026년 3월부터 단계적으로 시스템을 개편합니다.",
        "2. 사업 기간: 2026년 4월 1일부터 2026년 12월 31일까지이며, 예산은 총\n1,250,000,000원입니다.",
        "3. 담당 부서: 정보화담당관실 (전화 02-1234-5678), 담당자 홍길동 주무관.",
        "4. 문의 사항은 위 담당 부서로 연락하여 주시기 바랍니다.",
    ]
    with pdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        face = FACE.with_name("NanumMyeongjo-Regular.ttf")
        page.insert_font(fontname="Nanum", fontbuffer=fonts.subset_font(face, title + "".join(body)).buffer)
        page.insert_text((72, 90), title, fontsize=18, fontname="Nanum")
        for i, text in enumerate(body):
            page.insert_text((72, 138.8 + i * 48), text, fontsize=11, fontname="Nanum", lineheight=.96)
        save(doc, path)


def scan_line(path: Path) -> None:
    """One lossless 144-dpi scan, with two trailing words and a fixed footer."""
    with pdf.open() as lettering, pdf.open() as doc:
        source = lettering.new_page(width=340, height=180)
        install(source, "접수 서류 확인 아래 고정 문구")
        for x, word in [(42, "접수"), (80, "서류"), (119, "확인")]:
            write(source, (x, 86), word, size=16)
        source.draw_line((36, 114), (304, 114))
        write(source, (42, 144), "아래 고정 문구")
        page = doc.new_page(width=340, height=180)
        page.insert_image(page.rect, pixmap=source.get_pixmap(matrix=pdf.Matrix(2, 2)))
        save(doc, path)


def unfixable(path: Path) -> None:
    word = "접수증"
    at = (54, 93)
    with pdf.open() as lettering, pdf.open() as doc:
        original = lettering.new_page(width=340, height=200)
        install(original, word)
        write(original, at, word, size=22)
        svg = original.get_svg_image(text_as_path=True).encode()
        page = doc.new_page(width=340, height=200)
        with pdf.open(stream=svg, filetype="svg") as vector, pdf.open(stream=vector.convert_to_pdf()) as paths:
            page.show_pdf_page(page.rect, paths, 0)
        # A searchable accessibility layer makes the outlined word clickable.
        install(page, word)
        write(page, at, word, size=22, hidden=True)
        # An ordinary, independently editable reference number lets item 11
        # compare actual downloads before and after the rejected outline edit.
        page.insert_text((54, 150), "100", fontsize=14)
        save(doc, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "out/acceptance")
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "4-plain-document.pdf").exists():
        plain_document(directory / "4-plain-document.pdf")
    for name, generate in [("5-xobject-text.pdf", xobject), ("6-paragraph.pdf", paragraph),
                           ("7-unfixable.pdf", unfixable), ("8-scan-line.pdf", scan_line)]:
        generate(directory / name)
