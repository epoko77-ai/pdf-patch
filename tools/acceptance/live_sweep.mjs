// Run with Node 22+ from a checkout with pdf_patch installed in .venv.
// Each case opens the pristine file in a real picker. Only the offline oracle parses PDFs.
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs/promises';
import { createRequire } from 'node:module';
import path from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { supervised, trackChildren } from './live_watchdog.mjs';
import { choose, here, observeScanEdit, python, reason, root } from './browser.mjs';

const live = 'https://epoko77-ai.github.io/pdf-patch/';
const stall = 15000;
const viewport = { width: 1280, height: 800 };

// Keep the real-document geometry in the same isolated interpreter as the existing
// fixture oracles. Neither the downloaded PDF nor an application log sets the bounds.
const probe = String.raw`
import json, math, sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import cv2
import numpy as np
import pymupdf as pdf
from pdf_patch import fields, inspector, ocr, reflow, session, ui
from pdf_patch.fill import is_scanned
from pdf_patch.geometry import page_box, placements
sys.path.insert(0, sys.argv[1])
from layout_oracle import paragraph_rows
from fidelity import blank_reference, cover_typing, stationary_hidden_swap
from pdf_oracle import allowed_box, compare_fidelity, native_glyph_ink, pixels, raster, replacement_in_order
from sweep_oracle import replacement

def center(r):
    return (r.tl + r.br) / 2

def clean(s):
    return " ".join(s.split())

def usable(w, pg):
    r = pdf.Rect(w[:4]) * pg.rotation_matrix
    return (r in pg.rect and min(r.width, r.height) > 0 and w[4].strip()
            and w[4].isprintable() and "�" not in w[4])

def site(pg, box, route, source, old, at=None, allowed=None):
    return dict(page=pg.number+1, size=list(pg.rect.br), route=route, source=source,
                rect=list(box), allowed=list(allowed or box), at=list(at or center(box)), old=old)

def paper(pg):
    pix = pg.get_pixmap(colorspace=pdf.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)

def blank_site(pg, image, words, classify, native=False):
    # Examine the actual paper where the typed phrase would land, including the
    # click. A white sheet margin outside the scan is not a scan insertion site.
    occupied = [pdf.Rect(w[:4]) * pg.rotation_matrix for w in words]
    occupied += [pdf.Rect(f.rect) * pg.rotation_matrix
                 for f in fields.detect_fields(pg.parent, pg.number, signatures=True)]
    patches, toned, dark = [], [], []
    for y in np.linspace(12, pg.rect.height-12, 31):
        for x in np.linspace(5, pg.rect.width-70, 21):
            box = pdf.Rect(x-1, y-11, x+68, y+11)
            if box not in pg.rect or any(box.intersects(r) for r in occupied):
                continue
            roi = image[box.irect.y0:box.irect.y1, box.irect.x0:box.irect.x1]
            if roi.size:
                mean, std = roi.mean(), roi.std()
                p1, p90 = np.percentile(roi, [1, 90])
                candidate = (float(mean-std), x, y, box)
                if mean > 135 and p90-p1 < 32:
                    patches.append(candidate)
                elif mean > 0 and std < 10 and p90-p1 < 24:
                    (toned if mean > 55 else dark).append(candidate)
    for group, source in ((patches, "blank paper"), (toned, "toned blank paper"), (dark, "dark blank paper")):
        for _, x, y, box in sorted(group, key=lambda item: -item[0]):
            route = classify(pdf.Rect(x-2, y-2, x+2, y+2))
            if route.startswith("scan_") or native and route != inspector.NATIVE_TEXT:
                target = site(pg, box, route, source, "", pdf.Point(x, y))
                if native:
                    target["native_blank"] = True
                return target

def crop_words(pg, at):
    crop = pdf.Rect(at.x-100, at.y-65, at.x+100, at.y+65) & pg.rect
    return ui._region_words(pg, crop)

def layer_click(pg, word, layer, image):
    # A slanted or overlapping hidden OCR box can put its center on bare paper
    # or on another word. Keep the planned word and its original oracle bounds.
    box = pdf.Rect(word[:4]) * pg.rotation_matrix
    at = center(box)
    others = [pdf.Rect(w[:4]) * pg.rotation_matrix for w in layer if w is not word]
    bounds = (box & pg.rect).irect
    patch = image[bounds.y0:bounds.y1, bounds.x0:bounds.x1]
    if not patch.size:
        return at
    ink = patch < np.percentile(patch, 90) - 24
    cx, cy = int(at.x)-bounds.x0, int(at.y)-bounds.y0
    if not any(at in other for other in others):
        if ink[max(0, cy-3):cy+4, max(0, cx-3):cx+4].any() or not ink.any():
            return at
        diagonal = any(min(map(abs, span["dir"])) > .15 and
                       at in pdf.Rect(span["bbox"]) * pg.rotation_matrix for span in pg.get_texttrace())
        if not diagonal:
            return at
        for observed in crop_words(pg, at):
            point = center(pdf.Rect(observed["rect"]))
            if observed["text"] == word[4] and point in box and not any(point in other for other in others):
                return point
    yy, xx = np.nonzero(ink)
    x, y = xx + bounds.x0 + .5, yy + bounds.y0 + .5
    safe = (x >= box.x0+1) & (x <= box.x1-1) & (y >= box.y0+1) & (y <= box.y1-1)
    for other in others:
        if box.intersects(other):
            safe &= ~((x >= other.x0-1) & (x <= other.x1+1) & (y >= other.y0-1) & (y <= other.y1+1))
    if safe.any():
        x, y = x[safe], y[safe]
        i = np.argmin((x-at.x)**2 + (y-at.y)**2)
        return pdf.Point(x[i], y[i])
    return at

def regional_word(pg, runs, blank_at=None):
    # Both the rendered ink runs and _region_words use DISPLAY coordinates.
    # A word elsewhere in the crop does not establish text at this click.
    def word_sized(run):
        box = pdf.Rect(run[:4])
        return 4 <= box.height <= 36 and 8 <= box.width <= 150
    if blank_at is None:
        ordered = sorted(runs, key=lambda run: (not word_sized(run), run[1], run[0]))
    else:
        by_box = {tuple(run[:4]): run for run in runs}
        ordered = (by_box[tuple(box)] for box in ui.blank_samples(list(map(pdf.Rect, by_box)), pdf.Point(blank_at)))
    for run in ordered:
        r = pdf.Rect(run[:4])
        at = center(r)
        for word in crop_words(pg, at):
            box = pdf.Rect(word["rect"])
            w = (*(box * pg.derotation_matrix), word["text"], *run[5:])
            # Single-line OCR can label the entire crop as a letter or rule.
            # Require comparable ink geometry before using it as a source word.
            if (at in box and usable(w, pg) and any(c.isalnum() for c in w[4])
                    and box.height <= max(18, 2.5*r.height) and box.width <= max(24, 3*r.width)
                    and (blank_at is None or blank_reference([w], blank_at, pg.rotation_matrix))):
                return w, at

def blocks_for(pg, words, valid):
    # paragraph_targets joins producers that emit a new PDF block per baseline.
    # Source word positions separately establish whether it really spans lines.
    blocks = reflow.paragraph_targets(pg)
    options = []
    for b in blocks:
        box = pdf.Rect(b["rect"]) & pg.rect
        members = [w for w in words if center(pdf.Rect(w[:4]) * pg.rotation_matrix) in box]
        if not members:
            continue
        heights = [pdf.Rect(w[:4]).height for w in members]
        rows = paragraph_rows(members, max(1, median(heights)*.4))
        if len(rows) < 2 or len(b["text"].split()) < 2 or not clean(b["text"]).isprintable() or "�" in b["text"]:
            continue
        first = next((w for w in rows[0] if w in valid), None)
        if first:
            options.append((abs(len(b["text"])-72), box, b["text"], first, len(rows)))
    if not options:
        # Still exercise the gesture when the product's own block grouper
        # misses a genuine multi-baseline source block.
        for b in pg.get_text("blocks"):
            members = [w for w in words if w[5] == b[5] and w in valid]
            rows = reading_rows(members)
            if len(rows) >= 2 and len(b[4].split()) >= 2 and clean(b[4]).isprintable() and "�" not in b[4]:
                options.append((abs(len(b[4])-72), pdf.Rect(b[:4]) * pg.rotation_matrix,
                                clean(b[4]), rows[0][0], len(rows)))
    return blocks, sorted(options, key=lambda i: i[0])

def paragraph_space(pg, box, rows):
    # Reserve at most the additional 50% of baselines, and only until the
    # first pre-existing ink (including table rules) in the same column.
    unrot = box * pg.derotation_matrix
    extension = unrot.height / max(1, rows-.5) * math.ceil(rows/2)
    region = pdf.Rect(unrot.x0, unrot.y1, unrot.x1, unrot.y1+extension) & page_box(pg)
    if region.is_empty:
        return box
    # get_pixmap renders in displayed space, including /Rotate.
    image = np.rot90(paper(pg), pg.rotation//90)
    r = region.irect
    strip = image[math.ceil(region.y0):r.y1, r.x0:r.x1]
    occupied = np.flatnonzero(np.any(strip < 225, axis=1))
    if occupied.size:
        region.y1 = min(region.y1, math.ceil(region.y0)+int(occupied[0]))
    return box | (region * pg.rotation_matrix)

def page_plan(pg, words_only=False, target_word=None):
    log = pg.get_bboxlog()
    spans = inspector.text_spans(pg, log)
    plc = placements(pg)
    def classify(display):
        return inspector.classify_region(pg.parent, pg, display * pg.derotation_matrix,
                                         spans=spans, plc=plc, bboxlog=log).route
    route = classify(pg.rect)
    scan = route.startswith("scan_") or is_scanned(pg)
    native = route == inspector.NATIVE_TEXT and not scan and inspector.has_backdrop(pg, page_box(pg))
    image = paper(pg) if scan or native else None
    layer = [w for w in pg.get_text("words") if center(pdf.Rect(w[:4]) * pg.rotation_matrix) in pg.rect]
    actions, notes = {}, []
    source = "offline OCR" if scan and not layer else "PDF words"
    words = layer
    ocr_completed = False
    if scan and not layer:
        try:
            words = ocr.page_words(pg)
            ocr_completed = ocr.available()
        except (OSError, RuntimeError, ValueError) as exc:
            notes.append("offline OCR: " + str(exc))
    valid = [w for w in words if usable(w, pg)]
    if layer and any(not s.font for s in spans):
        # MuPDF can decode a few incidental ASCII bytes from a CID resource
        # with no descendant font. Select a word backed by a real font.
        mapped = [pdf.Rect(r) for s in spans if s.font for c, _, r in s.chars if c.isprintable() and c.strip()]
        unidentified = [center(pdf.Rect(r)) for s in spans if not s.font for c, _, r in s.chars]
        valid = [w for w in valid if any(center(r) in pdf.Rect(w[:4]) for r in mapped)]
        isolated = [w for w in valid if not any(p in pdf.Rect(w[:4]) for p in unidentified)]
        valid = isolated or valid
    scan_textless = False
    regional_at = None
    if scan and not valid and (ocr_completed or layer and ocr.available()):
        runs = ui._ink_words(pg)
        regional = regional_word(pg, runs)
        if regional:
            word, regional_at = regional
            valid, source = [word], "regional OCR in UI"
        else:
            # Missing recognition alone is ambiguous. Require no candidate ink
            # or a quiet interior with only edge/binding noise.
            interior = pg.rect + (pg.rect.width*.05, pg.rect.height*.05,
                                  -pg.rect.width*.05, -pg.rect.height*.05)
            crop = interior.irect
            middle = image[crop.y0:crop.y1, crop.x0:crop.x1]
            uniform = middle.size and np.ptp(cv2.medianBlur(middle, 5)) <= 36
            edge_noise = uniform and not any(center(pdf.Rect(w[:4])) in interior and
                        min(pdf.Rect(w[:4]).width, pdf.Rect(w[:4]).height) >= 4 for w in runs)
            scan_textless = ocr_completed and not layer and not spans and (not runs or bool(edge_noise))
            notes.append(f"No word at {len(runs)} regional ink candidates")
    valid.sort(key=lambda w: (not any(c.isalnum() for c in w[4]), not w[4].isalnum(),
                              min(pdf.Rect(w[:4]).width, pdf.Rect(w[:4]).height) < 2,
                              abs(len(w[4])-5), w[1], w[0]))
    if valid and source == "offline OCR":
        # Page OCR can turn stacked, rotated serial numbers into horizontal
        # Latin words. Prefer a corroborated source token when that happens.
        first = pdf.Rect(valid[0][:4]) * pg.rotation_matrix
        if first.height > 1.5 * first.width and valid[0][4].isascii():
            for i, w in enumerate(valid[:12]):
                at = center(pdf.Rect(w[:4]) * pg.rotation_matrix)
                if any(at in pdf.Rect(r["rect"]) and r["text"] == w[4] for r in crop_words(pg, at)):
                    valid.insert(0, valid.pop(i))
                    break
    blocks = []
    if route == inspector.NATIVE_TEXT:
        try:
            blocks, paragraphs = blocks_for(pg, layer, valid)
            if paragraphs:
                _, box, old, first, rows = paragraphs[0]
                at = center(pdf.Rect(first[:4]) * pg.rotation_matrix)
                actions["paragraph"] = site(pg, box, route, "multi-line block", old, at,
                                            paragraph_space(pg, box, rows))
                actions["paragraph"]["source_rows"] = rows
        except Exception as exc:
            notes.append("paragraph planner: " + str(exc))
    if route == inspector.NATIVE_TEXT and "paragraph" not in actions:
        # A single-line paragraph (e.g. a document identification header)
        # supports the same triple-click gesture. Prefer multiline across pages.
        for block in sorted(blocks, key=lambda b: -len(b["text"].split())):
            box = pdf.Rect(block["rect"])
            first = next((w for w in valid if center(pdf.Rect(w[:4]) * pg.rotation_matrix) in box), None)
            if first and block["text"].strip() and clean(block["text"]).isprintable() and "�" not in block["text"]:
                at = center(pdf.Rect(first[:4]) * pg.rotation_matrix)
                actions["paragraph"] = site(pg, box, route, "single-line block", block["text"], at,
                                            paragraph_space(pg, box, 1))
                actions["paragraph"]["source_rows"] = 1
                break
    if target_word is not None:
        valid = [w for w in valid if w[4] == target_word]
        if not valid and scan and layer:
            # Tracked lettering may extract as one PDF word per character.
            # Pick the complete word from the pristine optical/layer geometry.
            valid = [(*(pdf.Rect(w["rect"])*pg.derotation_matrix), w["text"])
                     for w in ui._word_targets(pg, True, True) if w["text"] == target_word]
            source = "source optical word"
    if valid:
        # Prefer an ordinary word over a footer or a single punctuation glyph.
        w = valid[0]
        r = pdf.Rect(w[:4]) * pg.rotation_matrix
        word_route = classify(r)
        at = layer_click(pg, w, layer, image) if image is not None and source == "PDF words" else regional_at
        actions["single"] = site(pg, r, word_route, source, w[4], at)
        # A native word may reflow in its original paragraph. A longer scan
        # word may occupy the following word-width on the same baseline.
        if word_route == inspector.NATIVE_TEXT:
            containers = [pdf.Rect(b["rect"]) for b in blocks if center(r) in pdf.Rect(b["rect"])]
            outer = min(containers, key=abs) | r if containers else r
        else:
            outer = pdf.Rect(r)
        if word_route == inspector.NATIVE_TEXT:
            outer |= pdf.Rect(r.x0, r.y0, min(pg.rect.x1, r.x1+r.width), r.y1)
        actions["long"] = site(pg, r, word_route, source, w[4], at, outer & pg.rect)
    no_blank = False
    if (scan or native) and not words_only:
        try:
            blank = blank_site(pg, image, words, classify, native)
            if blank:
                actions["blank"] = blank
            elif scan_textless and image.shape[0] >= 22 and image.shape[1] >= 69:
                # A grid miss alone cannot certify N/A. Check for full black
                # or strong texture in every possible writing window.
                means = cv2.boxFilter(image, cv2.CV_32F, (69, 22), anchor=(0, 0))
                squares = cv2.sqrBoxFilter(image, cv2.CV_32F, (69, 22), anchor=(0, 0))
                variance = (squares - means**2)[:image.shape[0]-21, :image.shape[1]-68]
                no_blank = not image.any() or bool(variance.min() > 64**2)
        except Exception as exc:
            notes.append("blank planner: " + str(exc))
    if route == inspector.VECTOR_OUTLINES and not spans and not plc:
        boxes = inspector.outline_boxes(pg)
        if boxes:
            rect = boxes[0] * pg.rotation_matrix
            for action in ("single", "long"):
                actions[action] = dict(**site(pg, rect, route, "vector contour", ""), outline=True)
    if not valid:
        notes.append("no usable " + source + " on page " + str(pg.number+1))
    return dict(page=pg.number+1, route=route, scan=scan, backdrop=native, actions=actions, notes=notes, no_blank=no_blank,
                no_text=(scan_textless or (not layer and not spans and not scan
                         and all(op in ("fill-path", "stroke-path") for op, _ in log)))
                        and not list(pg.annots() or ()) and not list(pg.widgets() or ()))

def plan(src, target_word=None, page=None, action=None):
    with pdf.open(src) as doc:
        pages = []
        no_modify = (not doc.needs_pass and doc.xref_get_key(-1, "Encrypt")[0] != "null"
                     and not (doc.permissions & pdf.PDF_PERM_MODIFY))
        if page is not None and not 1 <= page <= len(doc):
            raise ValueError(f"Requested page {page} outside 1–{len(doc)}")
        indices = [page-1] if page is not None else range(len(doc) if target_word else min(5, len(doc)))
        for i in indices:
            if not target_word and page is None and i >= 2 and sum("single" in p["actions"] and not p["actions"]["single"].get("outline")
                              for p in pages) >= 2:
                break
            if doc.needs_pass:
                pages.append(dict(page=i+1, route="encrypted", scan=False, actions={}, notes=["password required"]))
                break
            try:
                pages.append(page_plan(doc[i], words_only=target_word is not None or page is None and i >= 2,
                                       target_word=target_word))
                if target_word and pages[-1]["actions"].get("single", {}).get("old") == target_word:
                    break
            except Exception as exc:
                pages.append(dict(page=i+1, route="unknown", scan=False, actions={}, notes=[str(exc)]))
    if not pages:
        raise ValueError("PDF has no pages")
    variants = ["single", "long"]
    if any(p["route"] == inspector.NATIVE_TEXT for p in pages[:2]):
        variants.append("paragraph")
    if any(p["scan"] or p.get("backdrop") for p in pages[:2]):
        variants.append("blank")
    if target_word is not None:
        variants = ["single"]
    if action is not None:
        variants = [action]
    actions = []
    for variant in variants:
        searched = pages if variant in ("single", "long") else pages[:2]
        order = searched[::-1] if variant == "long" else searched
        candidates = [p["actions"][variant] for p in order if variant in p["actions"]]
        if target_word is not None:
            candidates = [c for c in candidates if c["old"] == target_word]
        if candidates:
            if variant == "paragraph":
                candidates.sort(key=lambda target: target["source_rows"] == 1)
            elif variant in ("single", "long"):
                candidates.sort(key=lambda target: (bool(target.get("outline")), target["source"] == "regional OCR in UI"))
            elif variant == "blank":
                shades = ["blank paper", "toned blank paper", "dark blank paper"]
                candidates.sort(key=lambda target: shades.index(target["source"]))
            target = candidates[0]
            value = None if target["source"] == "regional OCR in UI" and not target_word else replacement(target["old"], variant)
            if target_word:
                target["forced_word"] = True
            actions.append(dict(action=variant, value=value, **target))
        else:
            applicable = next((p for p in searched if variant == "blank" and p["scan"] or
                               variant == "paragraph" and p["route"] == inspector.NATIVE_TEXT), searched[0])
            scope = f"source pages {searched[0]['page']}–{searched[-1]['page']}"
            if target_word is not None:
                actions.append(dict(action=variant, page=applicable["page"], route=applicable["route"],
                                    unavailable=f"Word {target_word!r} not found on {scope}"))
                continue
            if all(p.get("no_text") and (variant != "blank" or not p["scan"] or p["no_blank"]) for p in searched):
                actions.append(dict(action=variant, page=applicable["page"], route=applicable["route"],
                                    notApplicable=("No blank writing site on the textless source pages" if variant == "blank"
                                                   else "No editable text on " + scope)))
                continue
            actions.append(dict(action=variant, page=applicable["page"], route=applicable["route"],
                                unavailable="No " + variant + " target on " + scope))
    if no_modify:
        for action in actions:
            action["no_modify"] = True
    return dict(pages=[{k:v for k,v in p.items() if k != "actions"} for p in pages], actions=actions)

def local_words(pg, area):
    return [w for w in pg.get_text("words") if center(pdf.Rect(w[:4])) in area]

def reading_rows(words):
    tolerance = max(1, .35 * median(w[3]-w[1] for w in words)) if words else 1
    return paragraph_rows(words, tolerance)

def occurrences(words, value, anchor):
    """Whole words in physical order, starting on the intended word or blank."""
    wanted = value.split()
    ordered = [w for row in reading_rows(words) for w in row]
    return [ordered[i:i+len(wanted)] for i, w in enumerate(ordered) if pdf.Rect(w[:4]).intersects(anchor)
            and [s[4] for s in ordered[i:i+len(wanted)]] == wanted]

def readable_ink(pg, image, group, native, stats):
    for w in group:
        box = pdf.Rect(w[:4])
        roi = image[pixels(box * pg.rotation_matrix, image.shape)]
        if not roi.size or np.max(np.ptp(roi.reshape(-1, 3), axis=0)) < 16:
            return False
        if native:
            proof = native_glyph_ink(pg, box, w[4])
            stats.setdefault("native_ink", []).append(proof)
            if "error" in proof:
                return False
    return True

def exterior_text(pg, allowed=None):
    # A deleted hidden OCR neighbour is invisible to a raster comparison.
    return sorted((ch, round(x, 1), round(y, 1)) for span in pg.get_texttrace()
                  for ch, _, (x, y), rect in span["chars"] if not (0 <= ch <= 0x10ffff and chr(ch).isspace())
                  and (allowed is None or center(pdf.Rect(rect)) not in allowed))

def scan_layout(old: pdf.Page, edit: dict, selected: pdf.Rect) -> tuple[pdf.Rect, np.ndarray, list]:
    """Replay the submitted word on the pristine input, before examining the download."""
    rect = pdf.Rect(edit["rect"]) * old.derotation_matrix
    op = session.TextEdit(old.number+1, list(rect), edit["value"], "edit_printed",
                          edit.get("layer_rect"), "word", edit.get("fit", "auto"))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "layout.pdf"
        report, = session.apply(old.parent.name, path, [op])
        area = pdf.Rect(report.get("affected_rect") or report["rect"])
        if (area.is_empty or not area.intersects(rect)
                or not (page_box(old) + (-.01,-.01,.01,.01)).contains(area)):
            raise ValueError("invalid scan layout extent")
        with pdf.open(path) as replay:
            page = replay[old.number]
            return area, raster(page), exterior_text(page, selected)

def verify(src, dest, target, crops=None):
    errors = []
    with pdf.open(src) as a, pdf.open(dest) as b:
        prefix = Path(dest).read_bytes().startswith(Path(src).read_bytes())
        revisions = b.version_count-a.version_count
        stats = dict(prefix=prefix, added_revisions=revisions, pages_checked=0, outside_px=0, inside_px=0)
        if not prefix or revisions != 1:
            errors.append("original prefix or single incremental revision missing")
        if len(a) != len(b):
            errors.append("page count changed")
        for i in range(min(len(a), len(b))):
            old, new = a[i], b[i]
            stats["pages_checked"] += 1
            allowed = None
            if i+1 == target["page"]:
                box, outer = pdf.Rect(target["rect"]), pdf.Rect(target["allowed"])
                unrot = outer * old.derotation_matrix
                anchor = box * old.derotation_matrix
                reference = anchor
                scan = target["route"].startswith("scan_") and not target.get("native_blank")
                optical = None
                layout = None
                scan_edit = target.get("scan_edit")
                source_label = target["old"]
                if scan and target["route"] == inspector.SCAN_WITH_TEXT_LAYER:
                    optical = [(*(pdf.Rect(w["rect"])*old.derotation_matrix), w["text"])
                               for w in ui._word_targets(old, True, True) if w["text"]]
                    matches = [pdf.Rect(w[:4]) for w in optical if w[4] == source_label and
                               pdf.Rect(w[:4]).intersects(anchor)]
                    if matches:
                        reference = min(matches, key=lambda r: abs(center(r)-center(anchor)))
                if scan and target["action"] in ("single", "long"):
                    if scan_edit is None:
                        run = ui._hidden_run(inspector.text_spans(old), reference, target["old"], old.rotation_matrix)
                        scan_edit = dict(rect=list(reference*old.rotation_matrix), value=target["value"],
                                         layer_rect=run[1] if run else None)
                    try:
                        selected = reference
                        shift = reflow.plan_scan_line_shift(old, selected, target["value"], use_ocr=False)
                        if shift.ok:
                            if target["action"] == "single":
                                unrot |= pdf.Rect(shift.affected_rect_unrot)
                            if shift.slanted_layer is not None:
                                reference = pdf.Rect(shift.rect)
                    except (ValueError, RuntimeError, NotImplementedError) as exc:
                        stats["scan_plan_note"] = str(exc)
                    if target["action"] == "long":
                        # The clone path can grow left and shift a bounded group
                        # of neighbors. A font advance from the reflow planner
                        # is not the geometry executed for this gesture.
                        fixed = allowed_box(old, unrot, placements(old))
                        try:
                            area, expected, neighbors = scan_layout(old, scan_edit, fixed)
                        except (ValueError, RuntimeError, NotImplementedError) as exc:
                            errors.append(f"cannot establish source line layout: {exc}")
                        else:
                            layout = fixed, expected, neighbors
                            unrot |= area
                            stats["scan_layout_rect"] = list(area)
                allowed = allowed_box(old, unrot, placements(old) if scan else [])
                stats["allowed_display_pt"] = list(allowed * old.rotation_matrix)
                if crops:
                    for pg, filename in zip((old, new), crops, strict=True):
                        pg.get_pixmap(dpi=200, clip=pdf.Rect(stats["allowed_display_pt"])).save(filename)
            if old.rect != new.rect or old.rotation != new.rotation or old.cropbox != new.cropbox:
                errors.append(f"page {i+1} geometry changed")
                continue
            before, after = raster(old), raster(new)
            changed = np.any(before != after, axis=2)
            if allowed is not None:
                roi = pixels(box, changed.shape)
                # A perceptible change in the selected area, plus bit-exact exterior.
                contrast = np.abs(before[roi].astype(np.int16) - after[roi])
                stats["inside_px"] = int(np.any(contrast > 16, axis=2).sum())
                if stats["inside_px"] < 4:
                    errors.append("no visible edit at the target")
                if layout is not None:
                    fixed, expected, neighbors = layout
                    wing = np.zeros_like(changed)
                    wing[pixels(allowed * old.rotation_matrix, changed.shape)] = True
                    wing[pixels(fixed * old.rotation_matrix, changed.shape)] = False
                    mismatch = int(np.any(expected[wing] != after[wing], axis=1).sum())
                    stats["scan_layout_mismatch_px"] = mismatch
                    if mismatch:
                        errors.append(f"{mismatch} pixels differ from the source line layout outside the selection")
                    if exterior_text(new, fixed) != neighbors:
                        errors.append("text outside the selection differs from the source line layout")
                changed[pixels(allowed * old.rotation_matrix, changed.shape)] = False
                source_words, saved_words = (local_words(pg, unrot) for pg in (old, new))
                rows = reading_rows(saved_words)
                physical = [w for row in rows for w in row]
                value = target["value"]
                fidelity_words = []
                blank_at = None
                cover = False
                if target["route"] == inspector.NATIVE_TEXT and not replacement_in_order(old, new, target["old"], value):
                    errors.append("full page extraction order differs after native replacement")
                if target["action"] == "paragraph":
                    fidelity_words = physical
                    # Check both stream order and physical word order. A hidden
                    # search layer over a garbled or overlapping paragraph fails.
                    for label, words in [("extraction", saved_words), ("layout", physical)]:
                        if clean(" ".join(w[4] for w in words)) != clean(value):
                            errors.append(f"paragraph {label} differs from the full replacement")
                    for row in rows:
                        if any(l[2]-r[0] > .1*min(l[2]-l[0], r[2]-r[0]) for l,r in zip(row,row[1:])):
                            errors.append("paragraph words overlap")
                            break
                        for w in row:
                            glyphs = after[pixels(pdf.Rect(w[:4]) * old.rotation_matrix, changed.shape)]
                            if not glyphs.size or np.max(np.ptp(glyphs.reshape(-1,3), axis=0)) < 16:
                                errors.append("paragraph word has no visible ink")
                                break
                    proof = native_glyph_ink(new, unrot, value)
                    stats["native_ink"] = [proof]
                    if "error" in proof:
                        errors.append("visible paragraph: " + proof["error"])
                else:
                    # Anchor the new phrase to the clicked word/typing area. An
                    # already-present match elsewhere in the paragraph cannot pass.
                    if target["action"] == "blank":
                        x, y = target["at"]
                        anchor = pdf.Rect(x-2, y-8, x+7, y+8) * old.derotation_matrix
                    def matches(pg, words):
                        runs = occurrences(words, value, anchor)
                        if runs:
                            return runs
                        # Hancom also encodes inter-word spaces by positioning.
                        positioned = [w for w in ui._native_words(pg) if center(pdf.Rect(w[:4])) in unrot]
                        return occurrences(positioned, value, anchor)
                    found = matches(new, saved_words)
                    fidelity_words = found[0] if found else []
                    if target["action"] == "blank":
                        blank_at = target["at"]
                        def exemplar(words):
                            return blank_reference(words, blank_at, old.rotation_matrix)
                        x, y = blank_at
                        probe = pdf.Rect(x-1, y-1, x+1, y+1) * old.derotation_matrix
                        if scan:
                            dark = session._flat_dark_scan(old, probe, printed=False)
                            optical = ui.blank_scan_words(old, pdf.Point(blank_at), dark=dark, allow_ocr=True)
                        closest = exemplar(optical) if scan else ui.native_blank_reference(old, pdf.Point(blank_at))
                        if scan and closest and old.get_text("words") and not dark:
                            # Keep the selected source word. A registered optical box for
                            # that same printed token can isolate it from neighboring ink.
                            raw = pdf.Rect(closest[:4])
                            hits = [(*(pdf.Rect(w["rect"])*old.derotation_matrix), w["text"])
                                    for w in ui._word_targets(old, True, True) if w["text"]]
                            matches_ref = [w for w in hits if w[4] == closest[4] and raw.intersects(w[:4])]
                            if matches_ref:
                                closest = max(matches_ref, key=lambda w: abs(raw & pdf.Rect(w[:4])))
                                optical = hits
                        if not closest and scan and ocr.available():
                            closest = exemplar(ocr.page_words(old))
                            if not closest:
                                # Page OCR misses small runs on illustrated covers.
                                # Read their actual pixels before declaring that
                                # this page has no comparable type.
                                runs = [w for w in ui._ink_words(old) if 4 <= w[3]-w[1] <= 36
                                        and w[2]-w[0] >= w[3]-w[1]]
                                candidate = regional_word(old, runs, blank_at=blank_at)
                                closest = exemplar([candidate[0]]) if candidate else None
                            if not closest:
                                closest = exemplar(ocr.page_words(old, dpi=144))
                            cover = closest is None and (i == 0 or np.all(before == before[0, 0]))
                        if closest:
                            reference, source_label = pdf.Rect(closest[:4]), closest[4]
                            stats["blank_reference"] = dict(text=source_label, rect=list(reference * old.rotation_matrix))
                        elif cover:
                            stats["blank_reference"] = None
                        else:
                            errors.append("no source type reference for blank insertion")
                    if not found or matches(old, source_words):
                        errors.append("replacement not newly readable at the click")
                    elif not any(readable_ink(new, after, group, target["route"] == inspector.NATIVE_TEXT or target.get("native_blank"), stats)
                                 for group in found):
                        errors.append("searchable replacement has no matching visible ink")
                    if target["old"] and any(w[4] == target["old"] and
                            center(pdf.Rect(w[:4])) in anchor for w in saved_words):
                        errors.append("old word still present at the click")
                if cover:
                    stats["fidelity"], failures = cover_typing(old, new, fidelity_words, blank_at, value)
                else:
                    stats["fidelity"], failures = compare_fidelity(old, new, reference, fidelity_words,
                        scan=scan, original_text=source_label, paragraph=target["action"] == "paragraph",
                        blank_at=blank_at, scan_edit=scan_edit, reference_words=optical)
                errors.extend(failures)
            count = int(changed.sum())
            if count:
                errors.append(f"page {i+1}: {count} changed pixels outside permitted area")
            if exterior_text(old, allowed) != exterior_text(new, allowed):
                # A displaced OCR glyph can sit outside its printed pixels.
                # Account for its exact identity at the old location, without
                # enlarging the pixel mask or exempting neighbouring glyphs.
                if (allowed is not None and scan and target["action"] == "single" and len(fidelity_words) == 1
                        and stationary_hidden_swap(old, new, reference, source_label, fidelity_words[0])):
                    stats["hidden_text_check"] = "exact word swap with every other glyph stationary"
                else:
                    errors.append(f"page {i+1}: text changed outside permitted area")
            stats["outside_px"] += count
            if target.get("owner_poster"):
                images = old.get_images(full=True)
                if not images or images != new.get_images(full=True) or any(
                        a.xref_stream_raw(im[0]) != b.xref_stream_raw(im[0]) for im in images):
                    errors.append("poster background image changed")
                colors = [{s["color"] for s in pg.get_texttrace() if s["type"] == 0
                           and pdf.Rect(s["bbox"]).intersects(anchor)} for pg in (old, new)]
                if colors[0] != colors[1]:
                    errors.append("headline paint changed")
    return dict(**stats, errors=errors)

pdf.TOOLS.mupdf_display_errors(False)
request = json.load(sys.stdin)
def owner_target(src):
    with pdf.open(src) as doc:
        pg = doc[0]
        word, = [w for w in pg.get_text("words") if w[4] == "개인정보"]
        r = pdf.Rect(word[:4])
        return dict(**site(pg, r, inspector.NATIVE_TEXT, "PDF words", word[4]), action="single",
                    value="보안정보", owner_poster=True)

print(json.dumps({"plan": plan, "verify": verify, "owner": owner_target}[sys.argv[2]](**request), ensure_ascii=True))
`;

export function pdfProbe(op, request, edition) {
  const proc = spawnSync(python, ['-BIc', probe, here, op], {
    cwd: root, input: JSON.stringify(request), encoding: 'utf8', timeout: 300000, maxBuffer: 8 << 20,
    env: edition === 'web' ? { ...process.env, PDF_PATCH_FONT_DIRS: path.join(root, 'src/pdf_patch/assets/fonts') } : process.env,
  });
  if (proc.error) throw proc.error;
  if (proc.status !== 0) throw Error((proc.stderr || proc.stdout || 'PDF probe ' + proc.signal).trim());
  return JSON.parse(proc.stdout);
}

function bounded(promise, ms, message) {
  let timer;
  return Promise.race([promise, new Promise((_, reject) => {
    timer = setTimeout(() => reject(Error(message)), ms);
  })]).finally(() => clearTimeout(timer));
}

// Exercise the same page, picker, keys, download and HTTP handler in VMs that
// prohibit TCP listeners. Only the transport differs from --desktop.
export async function pipeDesktop(page) {
  const handler = String.raw`
import base64, json, os, runpy, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from pdf_patch import ui
# Native libraries also write diagnostics directly to fd 1.
protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)
shim = runpy.run_path(str(Path("tests/test_ui_upload.py")))
session = ui.Session(defer_ocr=True)
handler = ui.make_handler(session, shim["TOKEN"], shim["PORT"])
writer = Lock()
def dispatch(q):
    try:
        status, headers, data = shim["_dispatch"](handler, q["method"], q["path"],
            headers=q["headers"], body=base64.b64decode(q["body"]))
        reply = dict(status=status, headers=headers, body=base64.b64encode(data).decode())
    except Exception as exc:
        reply = dict(error=str(exc))
    with writer:
        print(json.dumps([q["id"], reply]), file=protocol, flush=True)
try:
    with ThreadPoolExecutor(max_workers=8) as pool:
        for line in sys.stdin:
            pool.submit(dispatch, json.loads(line))
finally:
    session.close()
`;
  const child = spawn(python, ['-BIu', '-c', handler], {cwd: root});
  const exited = once(child, 'exit');
  const pending = new Map();
  let nextId = 0;
  let diagnostic = '';
  child.stderr.on('data', chunk => { diagnostic = (diagnostic + chunk).slice(-2048); });
  child.stdin.on('error', () => {}); // exit rejects all outstanding requests
  const lines = createInterface({input: child.stdout});
  lines.on('line', line => {
    const [id, reply] = JSON.parse(line);
    pending.get(id)?.resolve(reply);
    pending.delete(id);
  });
  child.once('exit', () => {
    for (const request of pending.values()) request.reject(Error(diagnostic || 'desktop handler closed'));
    pending.clear();
  });
  const origin = 'http://127.0.0.1:18765';
  await page.route(origin + '/**', async route => {
    const req = route.request();
    const {pathname, search} = new URL(req.url());
    try {
      const packet = {id: ++nextId, method: req.method(), path: pathname + search, headers: await req.allHeaders(),
        body: (req.postDataBuffer() || Buffer.alloc(0)).toString('base64')};
      const reply = await new Promise((resolve, reject) => {
        if (child.exitCode !== null || child.signalCode) return reject(Error(diagnostic));
        pending.set(packet.id, {resolve, reject});
        child.stdin.write(JSON.stringify(packet) + '\n');
      });
      if (reply.error) throw Error(reply.error);
      await route.fulfill({...reply, body: Buffer.from(reply.body, 'base64')});
    } catch (error) {
      if (!page.isClosed()) {
        console.error('Desktop handler:', reason(error));
        await route.abort().catch(() => {});
      }
    }
  });
  return {url: origin + '/?t=test-secret-token', exited, async stop() {
    child.stdin.end();
    try { await bounded(exited, 3000, 'desktop handler teardown'); }
    catch {
      child.kill('SIGKILL');
      await bounded(exited, 3000, 'desktop handler did not terminate');
    } finally {
      // A finishing OCR worker can still hold its inherited diagnostic pipe.
      child.stdout.destroy();
      child.stderr.destroy();
    }
  }};
}

async function desktopServer() {
  const child = spawn(python, ['-BIu', '-m', 'pdf_patch.cli', 'ui', '--no-browser'], { cwd: root });
  let stdout = '', stderr = '';
  // A helper can outlive the CLI and retain the inherited diagnostic pipe.
  // Waiting for 'close' even after SIGKILL used to block the entire sweep.
  const closed = once(child, 'exit');
  child.stderr.on('data', chunk => { stderr = (stderr + chunk).slice(-1000); });
  const ready = new Promise(resolve => child.stdout.on('data', chunk => {
    stdout = (stdout + chunk).slice(-4096);
    const url = stdout.match(/http:\/\/127\.0\.0\.1:\d+\/\?t=[\w-]+(?=\r?\n)/);
    if (url) resolve(url[0]);
  }));
  const stop = async () => {
    try {
      if (child.pid && child.exitCode === null && !child.signalCode) {
        child.kill('SIGINT'); // Let the CLI close its temporary editing session.
        try { await bounded(closed, 3000, 'desktop teardown timed out'); }
        catch { child.kill('SIGKILL'); await bounded(closed, 3000, 'desktop server did not terminate'); }
      }
    } finally { child.stdout.destroy(); child.stderr.destroy(); }
  };
  try {
    const url = await bounded(Promise.race([ready, closed.then(() => {
      throw Error('desktop server exited: ' + stderr);
    })]), stall, 'desktop startup timed out');
    return { url, stop, exited: closed };
  } catch (error) { await stop(); throw error; }
}

// A read-only snapshot of the visible UI; the worker/transport is never intercepted.
function screen({ stage, number, filename }) {
  const el = id => document.getElementById(id);
  const shown = node => node?.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true }) &&
    node.getBoundingClientRect().height > 0;
  const inView = node => {
    if (!shown(node)) return false;
    const b = node.getBoundingClientRect();
    return b.right > 0 && b.left < innerWidth && b.bottom > 0 && b.top < innerHeight;
  };
  const img = document.querySelector('.page[data-p="' + number + '"] > img');
  const input = img?.parentNode.querySelector('.printed-entry');
  const check = el('check-download');
  const ready = {
    open: el('doc-name')?.textContent === filename && shown(el('workspace')) && !el('switch-pdf')?.disabled,
    image: shown(img) && img.complete && img.naturalWidth > 0,
    prefill: shown(input) && !input.readOnly,
    apply: !shown(input),
    download: shown(check),
  }[stage];
  const status = el('status');
  const notice = [el('dialog-status'), el('start-error'), status?.classList.contains('error') && status]
    .find(n => n && inView(n) && n.textContent.trim());
  const message = notice?.innerText.trim() || '';
  // Only a specific, current refusal by the product qualifies. A generic error,
  // an OCR label warning in the background or a progress message proves nothing.
  const reasonKeys = ['ui.editSelection','ui.noRoom','ui.noBlocks','ui.edit_not_applied','ui.font_unavailable',
    'ui.edit_selection','ui.edit_memory','ui.edit_stale','ui.edit_forbidden','ui.ocr_unavailable',
    'err.password','err.pdf','err.empty','err.large','err.largeBody','err.incomplete','err.magic',
    'err.noPages','err.sec_needs_pass'];
  const locales = message ? Object.values(JSON.parse(el('catalogs')?.textContent || '{}')) : [];
  const recognized = locales.some(dict => [...reasonKeys, ...Object.keys(dict).filter(k => k.startsWith('err.sec_'))]
    .some(k => dict[k] && dict[k].split(/\{\w+\}/u).every(part => message.includes(part))));
  const securityReason = ['err.password', 'err.sec_needs_pass', 'err.sec_perm_no_modify'].find(
    key => locales.some(dict => dict[key] && message.includes(dict[key])));
  const unrelated = locales.some(dict => dict['ui.ocrFailed'] && message.includes(dict['ui.ocrFailed']));
  const meter = el('load-progress');
  const inline = img?.parentNode.querySelector('.printed-ocr-progress');
  const bar = inline?.querySelector('progress');
  return { ready, message: unrelated ? '' : message, recognized, securityReason, undo: !el('undo')?.disabled,
    responseMs: performance.getEntriesByName('sweep-click-response')[0]?.duration,
    inlineProgress: shown(inline) ? [bar?.value, bar?.max, inline.textContent.trim()].join('/') : '',
    progress: shown(meter) ? [meter.value, meter.max, el('load-caption')?.dataset.i18n].join('/') : '',
    editorKind: input?.tagName, value: input?.value, label: input?.getAttribute('aria-label'),
    field: shown(el('entry')), checkDisabled: shown(check) && check.disabled,
    wrongPage: !!document.querySelector('.printed-entry') && !input };
}

class Refusal extends Error {
  constructor(message, reason) { super(message); this.reason = reason; }
}

// Playwright's keyboard and evaluation calls can wait on a wedged renderer.
// Probe its event loop from Node even between the explicit UI state waits.
async function responsive(page, work) {
  let interval, pending = false, last = performance.now();
  const watchdog = new Promise((_, reject) => {
    interval = setInterval(() => {
      if (performance.now() - last >= stall) reject(Error('Chromium UI frozen for 15 s'));
      if (pending) return;
      pending = true;
      page.evaluate(() => document.readyState).then(() => { last = performance.now(); })
        .catch(() => {}).finally(() => { pending = false; });
    }, 200);
  });
  try { return await Promise.race([work(), watchdog]); }
  finally { clearInterval(interval); }
}

// The clock runs in Node so a frozen Chromium main thread cannot stop it. Only
// measured loader progress can extend the upload wait on large real documents.
async function waitUI(page, stage, target, filename, download, previousMessage = '') {
  const start = performance.now();
  let lastProgress, until = start + stall;
  let firstResponse = stage === 'prefill' ? start + 1000 : Infinity;
  while (true) {
    const remaining = Math.min(firstResponse, until) - performance.now();
    const timeout = firstResponse < until ? (target.action === 'blank' ? 'no editable blank input within 1 s of click' :
      'no visible editor or progress within 1 s of click') :
      'no UI response/progress for 15 s (' + stage + ')';
    if (remaining <= 0) throw Error(timeout);
    const result = await bounded(page.evaluate(screen, { stage, number: target.page, filename }), remaining, timeout);
    if (stage === 'prefill' && result.responseMs !== undefined) {
      assert.ok(result.responseMs <= 1000, 'first visible response took ' + Math.round(result.responseMs) + ' ms');
      firstResponse = Infinity;
    }
    if (download?.file) return { file: download.file };
    if (result.message !== previousMessage) previousMessage = '';
    if (result.message && result.message !== previousMessage &&
        !(stage === 'prefill' && result.ready && target.source === 'offline OCR')) {
      if (result.recognized && !(stage === 'apply' && result.undo))
        throw new Refusal(result.message, result.securityReason);
      throw Error(result.message);
    }
    if (stage === 'prefill' && (result.field || result.wrongPage)) throw Error('click opened another editor');
    const awaitingBlock = stage === 'prefill' && target.action === 'paragraph' && result.editorKind !== 'TEXTAREA';
    if (result.ready && firstResponse === Infinity && !awaitingBlock && !(stage === 'download' && download?.confirmed)) return result;
    const progress = stage === 'open' ? result.progress : stage === 'prefill' ? (result.inlineProgress || result.progress) : '';
    if (progress && progress !== lastProgress) {
      lastProgress = progress;
      until = performance.now() + stall;
    }
    await delay(80);
  }
}

function setStage(row, stage) {
  row.stage = stage;
  if (process.argv[2] === '--worker') process.send({ stage });
}

async function trial(page, url, src, target, dest, row) {
  const filename = path.basename(src);
  setStage(row, 'open');
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: stall });
  await choose(page, '#open-pdf', src);
  await waitUI(page, 'open', target, filename);
  if (target.unavailable) { setStage(row, 'target selection'); throw Error(target.unavailable); }
  const coach = page.locator('#dismiss-coach');
  if (await coach.isVisible()) await coach.click();
  const sheet = page.locator('.page[data-p="' + target.page + '"]');
  setStage(row, 'image');
  await sheet.scrollIntoViewIfNeeded();
  await waitUI(page, 'image', target, filename);
  setStage(row, 'prefill');
  const b = await sheet.boundingBox();
  const [x, y] = target.at.map((pt, i) => pt * [b.width, b.height][i] / target.size[i]);
  if (target.owner_poster) {
    await sheet.evaluate((el, size) => el.addEventListener('click', e => {
      const box = el.getBoundingClientRect();
      if (e.isTrusted) el.dataset.posterClick = JSON.stringify([
        (e.clientX-box.left)*size[0]/box.width, (e.clientY-box.top)*size[1]/box.height]);
    }, {capture:true, once:true}), target.size);
  }
  if (target.outline) {
    await sheet.click({ position: {x, y} });
    await page.locator('#status').filter({hasText: /vector outlines|벡터 윤곽선/u}).waitFor({timeout: stall});
    assert.equal(await sheet.locator('.printed-entry').count(), 0);
    assert.ok(await page.locator('#undo').isDisabled());
    throw new Refusal('Lettering consists of vector outlines', 'outlines');
  }
  if (target.route.startsWith('scan_') && target.action !== 'blank') {
    await sheet.hover({ position: { x, y } });
    const hover = sheet.locator('.word-hover');
    try { await hover.waitFor({ state: 'visible', timeout: 4000 }); }
    catch (error) { if (error.name !== 'TimeoutError') throw error; }
    const hit = await hover.evaluate((el, size) => {
      if (el.hidden) return null;
      const h = el.getBoundingClientRect(), p = el.parentNode.getBoundingClientRect();
      return [(h.left-p.left)*size[0]/p.width, (h.top-p.top)*size[1]/p.height,
        (h.right-p.left)*size[0]/p.width, (h.bottom-p.top)*size[1]/p.height];
    }, target.size);
    const [l,t,r,bt] = target.rect;
    if (hit && hit[0] <= target.at[0] && hit[2] >= target.at[0] && hit[1] <= target.at[1] && hit[3] >= target.at[1] &&
        Math.max(0, Math.min(r,hit[2])-Math.max(l,hit[0])) * Math.max(0, Math.min(bt,hit[3])-Math.max(t,hit[1]))
          >= .5 * Math.max((r-l)*(bt-t), (hit[2]-hit[0])*(hit[3]-hit[1]))) row.hover = target.hover = hit;
  }
  // Observe the paint following the actual paper gesture, including any time
  // spent in the click handler before Playwright's click promise returns.
  await sheet.evaluate((el, blank) => window.addEventListener('click', function observe(e) {
    if (!e.isTrusted || !el.contains(e.target)) return;
    window.removeEventListener('click', observe, true);
    const start = e.timeStamp;
    function painted() {
      const selector = blank ? 'input.printed-entry:not([readonly])' : '.printed-entry, .paper-pending, #entry';
      const visible = Array.from(el.querySelectorAll(selector)).some(node => {
        const b = node.getBoundingClientRect();
        return node.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true }) &&
          b.width > 0 && b.height > 0 && b.right > 0 && b.left < innerWidth && b.bottom > 0 && b.top < innerHeight;
      });
      if (visible) performance.measure('sweep-click-response', { start, end: performance.now() });
      else if (performance.now()-start < 1000) requestAnimationFrame(painted);
    }
    requestAnimationFrame(painted);
  }, true), target.action === 'blank');
  await sheet.click({ position: { x, y }, clickCount: target.action === 'paragraph' ? 3 : 1 });
  const seen = await waitUI(page, 'prefill', target, filename);
  row.responseMs = Math.round(seen.responseMs);
  const input = sheet.locator('.printed-entry');
  row.prefill = seen.value;
  assert.equal(seen.editorKind, target.action === 'paragraph' ? 'TEXTAREA' : 'INPUT', 'wrong editor scope');
  const blank = ['빈 곳에 입력', '새 글 입력', 'Type here', 'Add text'].includes(seen.label);
  assert.equal(blank, target.action === 'blank', 'blank/printed hit-test mismatch');
  if (target.owner_poster) {
    const click = JSON.parse(await sheet.getAttribute('data-poster-click'));
    const editor = await input.evaluate((el, [w, h]) => {
      const p = el.closest('.page').getBoundingClientRect(), r = el.getBoundingClientRect();
      return [(r.left-p.left)*w/p.width,(r.top-p.top)*h/p.height,
        (r.right-p.left)*w/p.width,(r.bottom-p.top)*h/p.height];
    }, target.size);
    for (const box of [target.rect, editor]) {
      assert.ok(box[0] <= click[0] && click[0] <= box[2] && box[1] <= click[1] && click[1] <= box[3],
        'headline click ' + JSON.stringify(click) + ' outside ' + JSON.stringify(box));
    }
  }
  if (blank) {
    // Blank inputs are sized to the neighbouring print. Measure the offered
    // writing area before typing while the source document is still pristine.
    const rect = await input.evaluate((e, [w, h]) => {
      const p = e.closest('.page').getBoundingClientRect(), b = e.getBoundingClientRect();
      return [(b.left-p.left)*w/p.width, (b.top-p.top)*h/p.height,
        (b.right-p.left)*w/p.width, (b.bottom-p.top)*h/p.height];
    }, target.size);
    assert.ok(Math.abs(rect[0]-target.at[0]) <= 2 && Math.abs((rect[1]+rect[3])/2-target.at[1]) <= 3 &&
      rect[2]-rect[0] <= 223 && rect[3]-rect[1] <= 50, 'blank editor misplaced or oversized');
    row.editorRect = target.allowed = rect;
  }
  const normalize = s => s.replace(/\s+/gu, ' ').trim();
  // Regional and full-page OCR can disagree. When the source OCR recognized
  // the word, type its planned correction even if the UI requests manual input.
  if (target.forced_word) {
    assert.equal(seen.value, target.old, 'prefill differs from requested word');
  } else if (target.source === 'regional OCR in UI') {
    assert.ok(seen.value.trim() && !/\s/u.test(seen.value), 'regional OCR did not read a word');
    const chars = Array.from(seen.value);
    const korean = /[가-힣]/u.test(seen.value);
    chars[0] = korean ? (chars[0] === '가' ? '나' : '가') : (chars[0] === 'X' ? 'Y' : 'X');
    target.old = seen.value;
    row.value = target.value = chars.join('') + (target.action === 'long' ? seen.value : '');
  } else if (target.source !== 'offline OCR') {
    assert.equal(normalize(seen.value), normalize(target.old), 'prefill differs from source target');
  }
  assert.ok(await input.evaluate(e => e === document.activeElement), 'paper click did not focus the editor');
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText(target.value);
  assert.equal(await input.inputValue(), target.value, 'typed text did not reach editor');
  setStage(row, 'apply');
  const previous = await page.evaluate(screen, { stage: 'apply', number: target.page, filename });
  const scanWord = target.route.startsWith('scan_') && target.action !== 'blank';
  const observedEdit = scanWord && await observeScanEdit(page);
  await page.keyboard.press(target.action === 'paragraph' ? 'Meta+Enter' : 'Enter');
  await waitUI(page, 'apply', target, filename, null, previous.message);
  if (scanWord) {
    row.scanEdit = target.scan_edit = await observedEdit();
    assert.equal(target.scan_edit.value, target.value);
  }
  setStage(row, 'download');
  const download = {};
  page.once('download', file => { download.file = file; });
  await page.locator('#download').click();
  const first = await waitUI(page, 'download', target, filename, download);
  if (!first.file) {
    assert.ok(!first.checkDisabled, 'download unavailable in pre-submission dialog');
    download.confirmed = true;
    await page.locator('#check-download').click();
    await waitUI(page, 'download', target, filename, download);
  }
  await bounded(download.file.saveAs(dest), stall, 'PDF download stalled for 15 s');
  await download.file.delete();
}

function countRows(rows) {
  const counts = { PASS: 0, EXPLAINED: 0, FAIL: 0, 'N/A': 0 };
  for (const row of rows) counts[row.status]++;
  return counts;
}

export async function stripedPoster(j) {
  const src = path.join(j.directory, '19-breach-striped.pdf');
  const fixture = spawnSync(python, ['-BI', path.join(here, 'fixtures/make_design.py'), '--owner-only', j.directory],
    { encoding: 'utf8' });
  assert.equal(fixture.status, 0, fixture.stderr);
  const target = pdfProbe('owner', { src });
  const dest = path.join(j.directory, 'headline.pdf');
  const row = {};
  await j.step('Click 개인정보 on the striped poster and save 보안정보', () =>
    trial(j.page, j.page.url(), src, target, dest, row));
  await j.step('Check headline paint, neighbours and original background image', () => {
    const result = pdfProbe('verify', { src, dest, target });
    j.result.observations.push({ ...row, pdf: result });
    assert.deepEqual(result.errors, []);
  });
}

async function writeReport(directory, report) {
  report.totals = countRows(report.results);
  report.byRoute = {};
  for (const row of report.results) {
    const routes = report.byRoute[row.edition] ??= {};
    const counts = routes[row.route] ??= countRows([]);
    counts[row.status]++;
  }
  const escape = value => String(value).replaceAll('|', '\\|').replace(/\s+/gu, ' ').trim();
  const lines = ['# Live PDF sweep', '', report.results.length + ' completed actions across ' +
    report.documents.length + ' selected documents. ' +
    Object.entries(report.totals).map(([s, n]) => s + ' ' + n).join(' · '), '',
    '| Edition | Source route | PASS | EXPLAINED | FAIL | N/A |', '|---|---|---:|---:|---:|---:|'];
  for (const [ed, routes] of Object.entries(report.byRoute)) {
    for (const [route, n] of Object.entries(routes))
      lines.push('| ' + [ed, route, n.PASS, n.EXPLAINED, n.FAIL, n['N/A']].join(' | ') + ' |');
  }
  const artifacts = report.keepPdfs ? ' Evidence |' : '';
  lines.push('', '| Edition | Document | Page | Route | Action | Outcome | Reason |' + artifacts,
    '|---|---|---:|---|---|---|---|' + (report.keepPdfs ? '---|' : ''));
  for (const r of report.results) {
    const status = r.video ? '[' + r.status + '](' + r.video + ')' : r.status;
    const cells = [r.edition, r.document, r.page, r.route, r.action, status, r.reason];
    if (report.keepPdfs) {
      const links = r.download ? ['[PDF](' + r.download + ')'] : [];
      r.crops?.forEach((file, i) => links.push('[' + ['before', 'after'][i] + '](' + file + ')'));
      cells.push(links.join(' · '));
    }
    lines.push('| ' + cells.map(escape).join(' | ') + ' |');
  }
  for (const [file, contents] of [['report.json', JSON.stringify(report, null, 2)], ['summary.md', lines.join('\n')]]) {
    const dest = path.join(directory, file);
    await fs.writeFile(dest + '.tmp', contents + '\n');
    await fs.rename(dest + '.tmp', dest);
  }
}

const help = `node tools/acceptance/live_sweep.mjs [--web URL | --web-dir DIR] [--desktop | --desktop-pipe] [--limit N] [--docs 'glob'] [--dry-run]
Default: Chromium headless at ${live}
--web-dir DIR tests a staged web release from disk using the browser's temporary-storage mode.
--desktop alone runs pdf-patch ui. Supply --web URL --desktop for both editions.
--desktop-pipe runs the desktop HTTP handler over a local pipe with single-process Chromium.
--docs matches a filename in the default corpus or a path glob relative to the checkout.
--limit caps the sorted document list. --dry-run prints target plans without starting Chromium.
--target WORD runs just the single-word correction on an exact source word. --page N selects a 1-based page.
--action long selects the longer replacement for that word. --action paragraph selects the page's paragraph. --action blank selects the paper insertion.
--keep-pdfs retains each download and 200-dpi before/after PNGs of its permitted area in the run directory.
Results: out/live-sweep/<timestamp>/{report.json,summary.md} and up to three failure WebMs.`;

async function selectFiles(pattern, limit) {
  const patterns = pattern && /[\\/]/.test(pattern) ? [pattern] : ['corpus/raw/*/*', 'out/realtest/*', 'out/design-corpus/**/*.pdf'];
  const files = new Set();
  for (const glob of patterns) {
    for await (const name of fs.glob(glob, { cwd: root })) {
      if (/\.pdf$/i.test(name) && (patterns.length === 1 || !pattern || path.matchesGlob(path.basename(name), pattern))) {
        const full = path.resolve(root, name);
        if ((await fs.stat(full)).isFile()) files.add(path.relative(root, full));
      }
    }
  }
  assert.ok(files.size, 'No matching PDFs');
  return [...files].sort().slice(0, limit);
}

async function runAction(job) {
  const { edition, src, target, directory, scratch, videoName, pipe, url, webDir } = job;
  const row = { stage: 'startup', status: 'FAIL', reason: '', video: null };
  const dest = job.artifact ? path.join(directory, job.artifact + '.pdf') : path.join(scratch, 'download.pdf');
  let browser, context, page, video, server;
  try {
    await fs.mkdir(scratch, { recursive: true });
    if (target.unavailable && !target.no_modify && target.route !== 'encrypted') {
      setStage(row, 'target selection');
      throw Error(target.unavailable);
    }
    // This is an isolated action process. Its parent can remove profiles and
    // desktop upload copies here even when a crashed child cannot clean up.
    Object.assign(process.env, { TMPDIR: scratch, TMP: scratch, TEMP: scratch });
    const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT_MODULE || 'playwright');
    browser = await chromium.launch({ headless: true, ...(process.env.PW_EXECUTABLE ? { executablePath: process.env.PW_EXECUTABLE } : process.env.PW_CHANNEL ? { channel: process.env.PW_CHANNEL } : {}),
      args: pipe ? ['--single-process', '--in-process-gpu', '--disable-gpu'] : [] });
    row.browser = browser.version();
    context = await browser.newContext({ viewport, locale: 'ko-KR', acceptDownloads: true,
      serviceWorkers: webDir ? 'block' : 'allow', ...(process.env.PW_NO_VIDEO ? {} : { recordVideo: { dir: scratch, size: viewport } }) });
    context.setDefaultTimeout(stall);
    if (edition === 'web' && webDir) await routeSite(context, url, webDir);
    page = await context.newPage();
    page.on('pageerror', error => { row.pageError = reason(error); });
    video = page.video();
    if (edition === 'desktop') server = pipe ? await pipeDesktop(page) : await desktopServer();
    const closed = new Promise((_, reject) => {
      page.once('crash', () => reject(Error('Chromium renderer crashed')));
      page.once('close', () => reject(Error('page closed during action')));
      browser.once('disconnected', () => reject(Error('Chromium disconnected during action')));
      server?.exited.then(([code, signal]) => reject(Error('desktop server exited (' + (signal ?? code) + ')')), reject);
    });
    await Promise.race([closed, responsive(page, () => trial(page, server?.url ?? url, src, target, dest, row))]);
    setStage(row, 'PDF oracle');
    const crops = job.artifact && ['before', 'after'].map(side => job.artifact + '-' + side + '.png');
    if (job.artifact) row.download = path.basename(dest);
    row.pdf = pdfProbe('verify', { src, dest, target, crops: crops?.map(name => path.join(directory, name)) }, edition);
    if (crops) row.crops = crops;
    if (row.pdf.errors.length) throw Error(row.pdf.errors.join('; '));
    row.status = 'PASS';
    row.reason = 'Readable replacement, measured ink fidelity, localized pixels and one appended revision';
  } catch (error) {
    const uneditable = (target.outline && error.reason === 'outlines') ||
      (target.no_modify && error.reason === 'err.sec_perm_no_modify') ||
      (target.route === 'encrypted' && ['err.password', 'err.sec_needs_pass'].includes(error.reason));
    row.status = error instanceof Refusal && uneditable ? 'EXPLAINED' : 'FAIL';
    row.reason = row.stage + ' — ' + reason(error);
  } finally {
    const stage = row.stage;
    async function cleanup(name, work) {
      setStage(row, name);
      let timer;
      try {
        // System Chrome can hang closing a page whose WASM worker is busy. The action and its PDF were already
        // verified above, so a teardown timeout is recorded as a harness note and the browser is abandoned.
        await Promise.race([work(), new Promise((_, reject) => { timer = setTimeout(() => reject(Object.assign(
          Error(name + ' timed out after 30 s'), { teardownTimeout: true })), 30000); })]);
      } catch (error) {
        row.reason += ' · ' + name + ': ' + reason(error);
        if (!error?.teardownTimeout) row.status = 'FAIL';
      } finally { clearTimeout(timer); }
    }
    await cleanup('page and video teardown', async () => {
      if (page && !page.isClosed()) await page.close();
      if (video && row.status === 'FAIL' && videoName) {
        await video.saveAs(path.join(directory, videoName));
        assert.ok((await fs.stat(path.join(directory, videoName))).size, 'empty recording');
        row.video = videoName;
      }
      if (video) await video.delete();
    });
    await cleanup('desktop server teardown', () => server?.stop());
    await cleanup('context teardown', () => context?.close());
    await cleanup('browser teardown', () => browser?.close());
    row.stage = stage;
  }
  return row;
}

// A staged web release can be served from disk in environments without TCP.
// Its real UI, dedicated workers, WASM and model bytes all run in Chromium.
export async function routeSite(context, url, directory) {
  const mime = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
    '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.webp': 'image/webp' };
  await context.route('**/*', async route => {
    const req = new URL(route.request().url());
    const filename = path.resolve(directory, '.' + decodeURIComponent(req.pathname === '/' ? '/index.html' : req.pathname));
    if (req.origin !== new URL(url).origin || !filename.startsWith(directory + path.sep)) return route.abort();
    try { await route.fulfill({ path: filename, contentType: mime[path.extname(filename)] || 'application/octet-stream' }); }
    catch { await route.abort().catch(() => {}); }
  });
}

async function main() {
  const { values } = parseArgs({ options: { web: { type: 'string' }, desktop: { type: 'boolean' },
    'desktop-pipe': { type: 'boolean' }, 'web-dir': { type: 'string' },
    target: { type: 'string' }, page: { type: 'string' }, action: { type: 'string' }, 'keep-pdfs': { type: 'boolean' },
    limit: { type: 'string' }, docs: { type: 'string' }, 'dry-run': { type: 'boolean' },
    help: { type: 'boolean', short: 'h' } } });
  if (values.help) { console.log(help); return; }
  const limit = values.limit === undefined ? Infinity : Number(values.limit);
  const page = values.page === undefined ? undefined : Number(values.page);
  assert.ok(page === undefined || Number.isSafeInteger(page) && page > 0, '--page must be a positive integer');
  assert.ok(values.target === undefined || /^\S+$/u.test(values.target), '--target requires one word');
  assert.ok(values.action === undefined || ['single', 'long', 'paragraph', 'blank'].includes(values.action), 'Unknown --action');
  assert.ok(!(['blank', 'paragraph'].includes(values.action) && values.target), 'Only word edits take a --target word');
  assert.ok(values.limit === undefined || Number.isSafeInteger(limit) && limit > 0, '--limit must be a positive integer');
  assert.ok(!(values.web && values['web-dir']), 'Choose --web or --web-dir');
  const webDir = values['web-dir'] && path.resolve(values['web-dir']);
  const url = values.web ?? (webDir ? 'https://pdf-patch.test/' : live);
  assert.ok(['http:', 'https:'].includes(new URL(url).protocol), '--web requires an HTTP(S) URL');
  const editions = values.desktop || values['desktop-pipe'] ? (values.web || webDir ? ['web', 'desktop'] : ['desktop']) : ['web'];
  let failures = 0, active, lastProgress = performance.now(), stage = 'setup';
  let activeDoc, action;
  const progress = next => { lastProgress = performance.now(); stage = next; };
  const watchdog = setInterval(() => {
    if (performance.now() - lastProgress < 600000) return; // per-action deadline (175 s) records slow actions; this only catches true hangs
    console.error('Global progress watchdog: hang at', stage, activeDoc, action || '');
    active?.kill();
    process.exit(1); // Last completed action is already in the atomic checkpoint.
  }, 1000);
  const interrupt = signal => {
    active?.kill();
    process.exit(signal === 'SIGINT' ? 130 : 143);
  };
  process.once('SIGINT', interrupt);
  process.once('SIGTERM', interrupt);
  async function run(job, onStage = progress) {
    active = supervised(new URL(import.meta.url), job, onStage);
    try { return await active.done; }
    finally { active = null; }
  }
  try {
    if (webDir) await fs.access(path.join(webDir, 'index.html'));
    const documents = await selectFiles(values.docs, limit);
    const report = { started: new Date().toISOString(), web: editions.includes('web') ? url : null,
      editions, documents, plans: {}, results: [] };
    if (values['keep-pdfs']) report.keepPdfs = true;
    if (values['desktop-pipe']) report.desktopTransport = 'HTTP handler over stdio';
    const directory = path.join(root, 'out/live-sweep', report.started.replace(/:/g, '-') + '-' + process.pid);
    const scratch = path.join(directory, 'working');
    if (!values['dry-run']) {
      await fs.mkdir(scratch, { recursive: true });
      if (webDir) report.webDirectory = webDir;
      await writeReport(directory, report);
    }
    for (const doc of documents) {
      const src = path.join(root, doc);
      let plan;
      activeDoc = doc;
      action = '';
      progress('source planner');
      try { plan = await run({ op: 'plan', src, target_word: values.target, page, action: values.action }); }
      catch (e) {
        const actions = values.action ? [values.action] : values.target ? ['single'] : ['single', 'long'];
        plan = { pages: [], actions: actions.map(action => ({
          action, page: page ?? 1, route: 'unknown', unavailable: 'source planner: ' + reason(e),
        })) };
      }
      if (values['dry-run']) {
        console.log(JSON.stringify({ document: doc, ...plan }));
        if ((values.target || values.action || page) && plan.actions.some(a => a.unavailable)) process.exitCode = 1;
        continue;
      }
      report.plans[doc] = plan;
      for (const edition of editions) {
        for (const planned of plan.actions) {
          const target = { ...planned };
          const row = { edition, document: doc, page: target.page, route: target.route, action: target.action,
            stage: 'startup', status: 'FAIL', reason: '', video: null };
          if (target.notApplicable) {
            report.results.push({ ...row, stage: 'target selection', status: 'N/A', reason: target.notApplicable });
            await writeReport(directory, report);
            continue;
          }
          action = edition + ' ' + target.action;
          progress('startup');
          const start = performance.now();
          const stageMs = {};
          let previous = start;
          function measure(next) {
            const now = performance.now();
            stageMs[stage] = (stageMs[stage] || 0) + Math.round(now - previous);
            previous = now;
            progress(next);
          }
          const working = path.join(scratch, 'action-' + (report.results.length+1));
          try {
            Object.assign(row, await run({ op: 'action', edition, src, target, directory, scratch: working,
              artifact: values['keep-pdfs'] ? (report.results.length+1) + '-' + edition + '-' + target.action : undefined,
              videoName: failures < 3 ? 'failure-' + (failures+1) + '.webm' : null,
              url, webDir, pipe: values['desktop-pipe'] }, measure));
            if (row.browser) report.browser = row.browser;
            delete row.browser;
          } catch (error) {
            row.stage = stage;
            row.reason = reason(error);
          }
          measure('action checkpoint');
          row.stageMs = stageMs;
          if (row.status === 'FAIL') failures++;
          row.ms = Math.round(performance.now() - start);
          report.results.push(row);
          await writeReport(directory, report);
          progress('action checkpoint');
          await fs.rm(working, { recursive: true, force: true });
          console.log(edition, doc, 'p' + target.page, target.action, row.status);
        }
      }
    }
    if (!values['dry-run']) {
      progress('final report');
      report.finished = new Date().toISOString();
      await writeReport(directory, report);
      await fs.rm(scratch, { recursive: true, force: true });
      console.log(path.join(directory, 'summary.md'));
      process.exitCode = failures ? 1 : 0;
    }
  } finally {
    clearInterval(watchdog);
    process.off('SIGINT', interrupt);
    process.off('SIGTERM', interrupt);
  }
}

if (process.argv[2] === '--worker' && process.send) {
  trackChildren();
  process.once('message', async job => {
    try {
      process.send({ stage: job.op === 'plan' ? 'source planner' : 'startup' });
      const result = job.op === 'plan' ? pdfProbe('plan', { src: job.src, target_word: job.target_word,
        page: job.page, action: job.action }) : await runAction(job);
      process.send({ result }, () => process.exit(0));
    } catch (error) { console.error(reason(error)); process.exit(1); }
  });
} else if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  await main();
}
