"""Exercise layout through the shared HTTP editor using generated, local fixtures."""
import json
import shutil
import subprocess
from pathlib import Path

import pymupdf as pdf
import pytest

from pdf_patch import overlay, ui
from test_ui_edit import client


def native_page(*, barrier=False):
    with pdf.open() as doc:
        pg = doc.new_page(width=310, height=300)
        pg.insert_text((24, 44), "First line of original words\nMore original words here",
                       fontsize=12, lineheight=1.2)
        if barrier:
            pg.draw_line((18, 66), (216, 66))
        pg.insert_text((24, 85), "Following paragraph", fontsize=12)
        pg.insert_text((230, 44), "Other", fontsize=13)
        pg.draw_line((220, 16), (220, 270))
        return doc.tobytes()


def scan_page():
    with pdf.open() as source, pdf.open() as doc:
        pg = source.new_page(width=360, height=220)
        pg.insert_text((36, 54), "Old nearby tail", fontsize=16)
        pg.insert_text((36, 160), "Footer", fontsize=12)
        scan = doc.new_page(width=360, height=220)
        scan.insert_image(scan.rect, pixmap=pg.get_pixmap(matrix=pdf.Matrix(2, 2)))
        for word in pg.get_text("words"):
            overlay.insert_hidden_text(scan, pdf.Rect(word[:4]), word[4])
        return doc.tobytes()


@pytest.mark.parametrize("scope", ["paragraph", "page"])
def test_multiline_layout_history_and_readback(client, scope):
    src = native_page()
    client("upload", src)
    blocks = client("blocks", {"page": 1})["blocks"]
    first = blocks[0]
    assert first["text"] == "First line of original words More original words here"
    content = "Short first line\nSecond line\nThird line\nFourth line\nFifth line"
    if scope == "page":
        content = "\n\n".join(content if b == first else b["text"].replace("Following", "Later") for b in blocks)
    client("edit-text", {"scope": scope, "rect": first["rect"], "value": content, "page": 1})
    recipe = client("recipe")
    output = client("download")
    assert output.startswith(src)
    with pdf.open(stream=src) as old, pdf.open(stream=output) as doc:
        page = doc[0]
        assert doc.version_count == old.version_count + 1
        text = page.get_text()
        assert text.index("Short first") < text.index("Fifth line") < text.index("paragraph")
        assert not page.search_for("original")
        assert page.search_for("paragraph")[0].y0 > page.search_for("Fifth line")[0].y1
        assert old[0].get_pixmap(clip=(220, 0, 310, 300)).samples == page.get_pixmap(clip=(220, 0, 310, 300)).samples
        assert "Short first" not in doc.get_xml_metadata()
    assert not client("undo", {})["can_undo"]
    assert client("redo", {})["can_download"]
    client("upload", src)
    client("recipe", {"recipe": recipe})
    with pdf.open(stream=client("download")) as doc:
        assert doc[0].get_text() == text


def test_block_has_no_room_above_a_rule(client):
    src = native_page(barrier=True)
    state = client("upload", src)
    block = client("blocks", {"page": 1})["blocks"][0]
    for fit in ("auto", "extend", "shrink"):
        issue = client("edit-text", {"page": 1, "rect": block["rect"], "value": "Line\n" * 20,
                                     "scope": "paragraph", "fit": fit}, status=400)
        assert issue["code"] == "no_room" and issue["error"]
        assert 0 < issue["extra_height_pt"] < 300 and issue["extra_width_pt"] == 0
        assert f'{issue["extra_height_pt"]:.2f} pt' in issue["error"]
        assert client("info")["version"] == state["version"] and not client("info")["can_undo"]


@pytest.mark.parametrize("scanned", [False, True])
def test_blank_paper_one_operation(client, scanned):
    src = scan_page() if scanned else native_page()
    client("upload", src)
    client("blank", {"page": 1, "x": 43, "y": 110, "value": "2026. 11. 30. 확인"})
    data = client("download")
    assert data.startswith(src)
    with pdf.open(stream=data) as doc, pdf.open(stream=src) as old:
        page = doc[0]
        hits = page.search_for("2026. 11. 30. 확인")
        assert hits and hits[0].contains((46, 110))
        assert "".join(page.get_text().split()).count("2026.11.30.확인") == 1
        assert doc.version_count == old.version_count + 1
        band = pdf.Rect(30, 94, 214, 128)
        assert page.get_pixmap(clip=band).samples != old[0].get_pixmap(clip=band).samples
        assert page.get_pixmap(clip=(0, 0, 310, 85)).samples == old[0].get_pixmap(clip=(0, 0, 310, 85)).samples
        spans = [s for s in page.get_texttrace() if band.intersects(s["bbox"])]
        assert spans and all((s["type"] == 3) == scanned for s in spans)
    assert not client("undo", {})["can_download"]


@pytest.mark.parametrize("in_form", [False, True])
def test_scan_never_wraps_and_keeps_footer_order(client, in_form):
    src = scan_page()
    if in_form:
        with pdf.open(stream=src) as inner, pdf.open() as wrapped:
            pg = wrapped.new_page(width=360, height=220)
            pg.show_pdf_page(pg.rect, inner)
            src = wrapped.tobytes()
    client("upload", src)
    word = next(w for w in client("words", {"page": 1})["words"] if w["text"] == "Old")
    issue = client("edit-text", {"page": 1, "rect": word["rect"], "value": "Long" * 55}, status=400)
    assert issue["code"] == "no_room"
    assert not client("info")["can_undo"]
    client("edit-text", {"page": 1, "rect": word["rect"], "value": "Longer"})
    with pdf.open(stream=client("download")) as doc:
        text = doc[0].get_text().split()
        assert text == ["Longer", "nearby", "tail", "Footer"]
        assert doc[0].search_for("Longer")[0].y1 < 75


def test_gesture_editor_and_blank_draft(client):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js unavailable")
    info = client("upload", native_page())
    payload = dict(info=info, words=client("words", {"page": 1})["words"],
                   blocks=client("blocks", {"page": 1})["blocks"])
    module = Path(ui.HTML).parent / "ui_static/printed.js"
    script = r"""
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const {createPrinted} = await import(process.argv[1]);
const {info, words, blocks} = JSON.parse(readFileSync(0));
const events = {}, nodes = [], writes = [];
const sheet = {isConnected:true, append(x){nodes.push(x)}, addEventListener(k, fn){events[k]=fn},
 getBoundingClientRect(){return {left:0,top:0,width:310,height:300}}};
const img = {tagName:'IMG',closest(){return null}};
globalThis.document={body:{classList:{contains(){return false}}},createElement(tag){return {
 tag, style:{}, children:[], get scrollWidth(){return (this.value || '').length * 10},
 append(child){this.children.push(child)}, setAttribute(){}, select(){}, focus(){},
 remove(){nodes.splice(nodes.indexOf(this),1)}}}};
let task;
const controller=createPrinted({state:()=>({info,mode:1}), t:k=>k, status(){}, action(fn){task=fn()},
 changed(){}, commitEditor:()=>controller.commit(), post:async (route,body)=>{
 if(route==='blocks')return {blocks};
 if(route==='words')return {words};
 writes.push([route,body]);return info;
}});
controller.bind(sheet,1);
const point=(w)=>[(w.rect[0]+w.rect[2])/2,(w.rect[1]+w.rect[3])/2];
function fire(name,p,detail,buttons){events[name]({target:img,clientX:p[0],clientY:p[1],
 button:0,buttons,detail,stopPropagation(){}})}
async function click(first, count, end){
 fire('pointerdown',first,count,1);
 if(end)fire('pointermove',end,count,1);
 fire('click',end||first,count,0);
 await new Promise(r=>setTimeout(r,count===1&&!end?290:20));await task;
 return nodes.at(-1);
}
function key(input,key,opts={}){input.onkeydown({key,...opts,stopPropagation(){},preventDefault(){}})}
for(const gesture of ['triple','drag','menu','button']){
 let group;
 if(gesture==='menu'){await controller.editPage(1);group=nodes.at(-1)}
 else group=await click(point(words[0]),gesture==='drag'?1:3,gesture==='drag'?point(words.find(w=>w.text==='More')):null);
 const [input,apply]=group.children;
 assert.equal(input.tag,'textarea');
 assert.equal(apply.textContent,'ui.apply');
 assert.equal(input.value,gesture==='menu'?blocks.map(b=>b.text).join('\n\n'):blocks[0].text);
 input.value='Edited\nparagraph';
 key(input,'Enter');assert(nodes.includes(group));
 if(gesture==='drag'){key(input,'Escape');assert(!nodes.includes(group));continue}
 if(gesture==='button')apply.onclick();
 else key(input,'Enter',gesture==='triple'?{metaKey:true}:{ctrlKey:true});
 await task;assert(!nodes.includes(group));
 assert.equal(writes.at(-1)[1].scope,gesture==='menu'?'page':'paragraph')
}
const blank=await click([25,150],1);assert.equal(blank.value,'');blank.value='New';
key(blank,'Enter');await task;
const [route,{rect,...body}]=writes.at(-1);
assert.deepEqual([route,body],['blank',{page:1,x:25,y:150,value:'New'}]);
assert(rect[0]===25 && rect[1]<150 && rect[2]>25 && rect[3]>150);
const word=await click(point(words[0]),1);
const initialWidth=parseFloat(word.style.width)*310/100;
assert(initialWidth>=199.99 && parseFloat(word.style.fontSize)>=16);
word.value='Longer replacement in the same word input';word.oninput();
assert(parseFloat(word.style.width)*310/100>initialWidth);
key(word,'Enter');await task;
assert.deepEqual(writes.at(-1)[1].rect,words[0].rect);
"""
    result = subprocess.run([node, "--input-type=module", "-e", script, module.as_uri()],
                            input=json.dumps(payload), capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("choice,lines", [("shrink", 4), ("extend", 5)])
def test_automatic_fit_and_explicit_fit_choice(client, choice, lines):
    with pdf.open() as doc:
        pg = doc.new_page(width=140, height=110)
        pg.insert_text((15, 44), "Seed", fontsize=12)
        if choice == "shrink":
            pg.draw_line((8, 86), (132, 86))
        src = doc.tobytes()
    client("upload", src)
    block = client("blocks", {"page": 1})["blocks"][0]
    body = {"page": 1, "rect": block["rect"], "value": "\n".join(["One"] * lines), "scope": "paragraph"}
    assert client("edit-text", body)["can_undo"]
    with pdf.open(stream=client("download")) as automatic:
        page = automatic[0]
        assert page.get_text().split() == ["One"] * lines
        assert all(span["size"] >= 12 * .90 - .01 for span in page.get_texttrace())
        assert max(w[3] for w in page.get_text("words")) <= (86 if choice == "shrink" else 110)
    client("undo", {})
    assert client("edit-text", body | {"fit": choice})["can_undo"]
    with pdf.open(stream=client("download")) as doc:
        spans = doc[0].get_texttrace()
        assert doc[0].get_text().split() == ["One"] * lines
        assert all(s["size"] < 12 if choice == "shrink" else s["size"] == pytest.approx(12) for s in spans)


def test_mixed_orientation_page_includes_both_text_runs(client):
    with pdf.open() as doc:
        pg = doc.new_page(width=240, height=240)
        pg.insert_text((20, 60), "Main paragraph", fontsize=13)
        pg.insert_text((200, 180), "Side", fontsize=11, rotate=90)
        source = doc.tobytes()
    client("upload", source)
    blocks = client("blocks", {"page": 1})["blocks"]
    assert [block["text"] for block in blocks] == ["Main paragraph", "Side"]
    client("edit-text", {"page": 1, "scope": "page", "rect": blocks[0]["rect"],
                         "value": "Main edited\n\nLabel"})
    with pdf.open(stream=client("download")) as edited:
        assert edited[0].get_text().split() == ["Main", "edited", "Label"]
        assert edited[0].get_texttrace()[-1]["dir"] == pytest.approx((0, -1))


def test_clipping_text_can_use_local_rewrite(client):
    from test_edit_sweep import wrapped_document

    client("upload", wrapped_document("chrome", render_mode=4))
    word = client("words", {"page": 1})["words"][0]
    client("edit-text", {"page": 1, "value": "Ward", "rect": word["rect"]})
    with pdf.open(stream=client("download")) as doc:
        assert doc[0].get_text().split() == ["Ward", "nearby", "Alpha", "Beta", "Gamma"]


def test_edit_inside_single_ocr_run_keeps_suffix_in_order(client, monkeypatch):
    from pdf_patch import ocr
    from test_ui_edit import paragraph_pdf

    with pdf.open(stream=paragraph_pdf()) as native, pdf.open() as doc:
        printed = native[0]
        page = doc.new_page(width=printed.rect.width, height=printed.rect.height)
        page.insert_image(page.rect, pixmap=printed.get_pixmap(matrix=pdf.Matrix(3, 3)))
        words = printed.get_text("words")
        for row in (words[:4], words[4:]):
            overlay.insert_hidden_text(page, pdf.Rect(row[0][:4]) | row[-1][:4], "".join(w[4] for w in row))
        source = doc.tobytes()
    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "page_words", lambda page: words)
    client("upload", source)
    target = next(w for w in client("words", {"page": 1})["words"] if w["text"] == "위임장")
    client("edit-text", {"page": 1, "value": "확인서", **target})
    with pdf.open(stream=client("download")) as edited:
        assert "".join(edited[0].get_text().split()) == "문서의확인서제목을확인하세요영수증은신청서에첨부합니다"
