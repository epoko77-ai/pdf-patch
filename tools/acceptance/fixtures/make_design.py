"""Build the poster/slide fixtures offline. Chrome is the default HTML print engine."""
from __future__ import annotations

import argparse
import base64
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pymupdf as pdf
from PIL import Image, ImageOps
from pdf_patch import fonts

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "src/pdf_patch/assets"
FONT = ASSETS / "fonts/NanumGothic-Regular.ttf"
TITLES = ["BREACH", "ARCHIVE", "기록과 기억", "OPEN LAB", "도시의 색", "NIGHT SHIFT"]
HEADS = ["개인정보 유출 대응", "기록 보존 안내", "기억을 담은 사진", "공개 연구 발표", "도시 디자인 산책", "야간 현장 기록"]
BODY = ["발표 김민수", "일시 금요일 오후", "장소 시민회관"]
COLORS = [(17, 21, 33), (10, 64, 81), (64, 33, 57), (23, 73, 52)]
OWNER = "19-breach-striped.pdf"


def backdrop(index: int, photo: Path) -> Image.Image:
    w, h = 720, 480
    if index % 4 == 3:
        sample = ImageOps.fit(Image.open(photo).convert("RGB"), (w, h))
        return Image.blend(sample, Image.new("RGB", (w, h), COLORS[index % 4]), .72)
    y, x = np.mgrid[:h, :w]
    if index % 4 == 0:
        shade = 14 * ((x + y) % 23 < 7)
    elif index % 4 == 1:
        shade = np.rint(32 * x / w + 12 * y / h)
    else:
        shade = 12 * (((x // 48) + (y // 48)) % 2)
    return Image.fromarray((shade[..., None] + COLORS[index % 4]).astype(np.uint8))


def native(path: Path, index: int, photo: Path) -> None:
    """Real text shows, including a Korean word with adjacent untouched white glyphs."""
    with pdf.open() as doc:
        pg = doc.new_page(width=540, height=360)
        background = backdrop(index, photo)
        pg.insert_image(pg.rect, pixmap=pdf.Pixmap(pdf.csRGB, *background.size, background.tobytes(), False))
        title, headline = TITLES[index % len(TITLES)], HEADS[index % len(HEADS)]
        face = fonts.subset_font(str(FONT), "".join([title, headline, *BODY]))
        pg.insert_font(fontname="Display", fontbuffer=face.buffer)
        light = (1, 1, 1) if index % 2 == 0 else (.78, 1, .88)
        for x, y, text, size, color in [(28, 91, title, 55, light), (28, 155, headline, 27, light),
                                         *((30, 215 + 18 * n, t, 13, (.93, .94, 1)) for n, t in enumerate(BODY))]:
            pg.insert_text((x, y), text, fontname="Display", fontsize=size, color=color)
        doc.save(path, deflate=True)


def outlines(path: Path) -> None:
    """Bake an actual font's contours into paths, without any text or OCR layer."""
    with pdf.open() as doc:
        pg = doc.new_page(width=400, height=200)
        pg.insert_text((35, 105), "접수 확인", fontsize=48, fontname="Headline", fontfile=str(FONT))
        with pdf.open(stream=pg.get_svg_image(text_as_path=True).encode(), filetype="svg") as svg:
            path.write_bytes(svg.convert_to_pdf())


def html_sources(tmp: Path, count: int, photo: Path) -> list[Path]:
    paths = []
    for i in range(count):
        image = io.BytesIO()
        backdrop(i, photo).save(image, format="PNG")
        bg = "url(data:image/png;base64," + base64.b64encode(image.getvalue()).decode() + ")"
        if i % 4 == 1:
            bg = "linear-gradient(115deg,#123953,#6a3269)"
        w, h = [(720, 480), (600, 600), (540, 720)][i % 3]
        html = tmp / f"card-{i+1:02}.html"
        html.write_text(f"""<!doctype html><html lang="ko"><meta charset="utf-8"><style>
        @font-face {{font-family:Poster;src:url('{FONT.as_uri()}')}}
        @page {{size:{w}px {h}px;margin:0}}
        * {{box-sizing:border-box}} body {{margin:0;font-family:Poster,sans-serif}}
        article {{width:{w}px;height:{h}px;padding:34px;background:{bg} center / cover;
          color:{['white', '#e3fbff', '#ffdc88'][i % 3]};print-color-adjust:exact}}
        h1 {{font-size:{54+i}px;margin:10px 0 25px}} h2 {{font-size:32px;margin:0 0 45px}}
        p {{font-size:19px;line-height:1.4;margin:0}}</style><article>
        <h1>{TITLES[i % 6]}</h1><h2>{HEADS[i % 6]}</h2><p>{'<br>'.join(BODY)}</p></article>""",
                        encoding="utf-8")
        paths.append(html)
    return paths


def print_html(paths: list[Path], output: Path, engine: str) -> None:
    if engine == "weasyprint":
        for html in paths:
            subprocess.run(["weasyprint", "-q", str(html), str(output / f"weasy-{html.stem}.pdf")], check=True)
        return
    script = """
    const {chromium} = require('playwright');
    const {pathToFileURL} = require('node:url');
    const path = require('node:path');
    (async () => {
      const args = process.env.PDF_PATCH_SINGLE_PROCESS ? ['--single-process','--in-process-gpu','--disable-gpu'] : [];
      const browser = await chromium.launch({args});
      try {
        const page = await browser.newPage();
        for (const html of process.argv.slice(2)) {
          await page.goto(pathToFileURL(html).href);
          await page.evaluate(() => document.fonts.ready);
          await page.pdf({path:path.join(process.argv[1], 'chrome-'+path.basename(html,'.html')+'.pdf'),
                          preferCSSPageSize:true,printBackground:true});
        }
      } finally { await browser.close(); }
    })().catch(e=>{console.error(e);process.exitCode=1});
    """
    subprocess.run(["node", "-e", script, str(output), *map(str, paths)], cwd=Path(__file__).resolve().parents[1],
                   check=True)


def pptx_source(tmp: Path, dest: Path) -> bool:
    """Use an available Pandoc installation to create a standalone native slide."""
    if not shutil.which("pandoc"):
        return False
    plain = tmp / "plain.pptx"
    subprocess.run(["pandoc", "-f", "markdown", "-t", "pptx", "-o", str(plain)],
                   input="# BREACH\n\n개인정보 유출 대응\n\n" + "\n\n".join(BODY), text=True, check=True)
    presentation = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    drawing = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    with ZipFile(plain) as source, ZipFile(dest, "w") as result:
        for entry in source.infolist():
            data = source.read(entry)
            if entry.filename == "ppt/slides/slide1.xml":
                slide = ET.fromstring(data)
                content = slide.find(presentation + "cSld")
                bg = ET.Element(presentation + "bg")
                content.insert(0, bg)
                props = ET.SubElement(bg, presentation + "bgPr")
                paint = ET.SubElement(props, drawing + "solidFill")
                ET.SubElement(paint, drawing + "srgbClr", val="193A52")
                for run in slide.iter(drawing + "r"):
                    style = run.find(drawing + "rPr")
                    if style is None:
                        style = ET.Element(drawing + "rPr")
                        run.insert(0, style)
                    fill = ET.Element(drawing + "solidFill")
                    style.insert(0, fill)
                    ET.SubElement(fill, drawing + "srgbClr", val="FFFFFF")
                data = ET.tostring(slide, encoding="utf-8", xml_declaration=True)
            result.writestr(entry, data)
    return True


def impress(tmp: Path, output: Path) -> None:
    executable = shutil.which("soffice")
    if not executable:
        return
    # A flat presentation is also sufficient to bootstrap a PPTX with Impress alone.
    odp = tmp / "impress.fodp"
    odp.write_text("""<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
      xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
      xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
      xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0"
      xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0"
      xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
      office:mimetype="application/vnd.oasis.opendocument.presentation" office:version="1.3">
      <office:automatic-styles><style:style style:name="panel" style:family="graphic">
      <style:graphic-properties draw:fill="solid" draw:fill-color="#193a52"/></style:style>
      <style:style style:name="headline" style:family="paragraph"><style:text-properties
      fo:color="#ffffff" fo:font-size="30pt"/></style:style></office:automatic-styles>
      <office:body><office:presentation><draw:page draw:name="Poster"><draw:frame draw:style-name="panel"
      svg:x="1cm" svg:y="1cm" svg:width="23cm" svg:height="16cm"><draw:text-box>
      <text:p text:style-name="headline">BREACH 개인정보 유출</text:p>
      <text:p text:style-name="headline">발표 일시 장소</text:p></draw:text-box></draw:frame>
      </draw:page></office:presentation></office:body></office:document>""", encoding="utf-8")
    base = [executable, "-env:UserInstallation=" + (tmp / "profile").as_uri(), "--headless", "--convert-to"]
    source = output / "impress.pptx"
    if not pptx_source(tmp, source):
        subprocess.run([*base, "pptx", "--outdir", str(output), str(odp)], check=True, timeout=90)
    subprocess.run([*base, "pdf", "--outdir", str(output), str(source)], check=True, timeout=90)
    with pdf.open(output / "impress.pdf") as doc:
        if not doc[0].get_text().strip():
            raise RuntimeError("Impress conversion lost the source text")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "out/design-corpus")
    parser.add_argument("--html-engine", choices=("chrome", "weasyprint"), default="chrome")
    parser.add_argument("--photo", type=Path, default=ASSETS / "samples/sample-seal.jpg")
    parser.add_argument("--owner-only", action="store_true", help="generate only the item 19 poster")
    args = parser.parse_args()
    output = args.directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.owner_only:
        native(output / OWNER, 0, args.photo)
        return
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        for i in range(12):
            native(output / (OWNER if i == 0 else f"native-{i:02}.pdf"), i, args.photo)
        outlines(output / "outline-only.pdf")
        print_html(html_sources(tmp, 9, args.photo), output, args.html_engine)
        impress(tmp, output)


if __name__ == "__main__":
    main()
