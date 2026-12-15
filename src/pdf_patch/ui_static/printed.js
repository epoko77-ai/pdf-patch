// Pointer coordinates and all overlays use the displayed page, in PDF points.
function outlineMessage(lang) {
  return (lang?.() || document.documentElement?.lang || "ko").startsWith("ko")
    ? "글자가 벡터 윤곽선으로 저장되어 수정할 수 없습니다. 다른 글자나 빈 곳을 선택하세요."
    : "This lettering is drawn as vector outlines. Choose another word or a blank area.";
}

export function createPrinted({ state, post, t, action, commitEditor, openField, changed, status, lang, blankEditor, allowHover = () => true, uploadFont }) {
  let draft = null, pendingClick = null;
  const pageEditors = new Map();

  function clearActions() {
    const el = document.getElementById?.("edit-actions");
    if (el) { el.replaceChildren(); el.hidden = true; }
  }

  function recovery(choices) {
    clearActions();
    const el = document.getElementById?.("edit-actions");
    if (!el) return;
    for (const [label, fn] of choices) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = t(label);
      button.setAttribute("aria-describedby", "status");
      button.onclick = () => action(fn);
      el.append(button);
    }
    el.hidden = false;
  }

  // A character missing from the source face was drawn in a similar face.
  // The person can supply the source font file and redo the same edit with it.
  function offerFont(payload) {
    recovery([["ui.uploadFont", () => new Promise((resolve, reject) => {
      const picker = document.createElement("input");
      picker.type = "file";
      picker.accept = ".ttf,.otf,.ttc,font/ttf,font/otf,font/collection";
      // Closing the dialog without a file must not leave the editor busy.
      picker.addEventListener("cancel", () => resolve());
      picker.onchange = async () => {
        try {
          const file = picker.files[0];
          if (!file) return resolve();
          await uploadFont(file);
          // The server takes the stand-in back and applies the edit again, or keeps it on failure.
          const result = await post("edit-text", { ...payload, retry_font: true });
          changed(result, payload.page);
          status(result.warning?.message || result.notice || t("ui.applied"));
          if (result.warning?.code === "font_stand_in") offerFont(payload); else clearActions();
          resolve();
        } catch (error) { reject(error); }
      };
      picker.click();
    })], ["ui.keepFont", clearActions]]);
  }

  function bounds(rects) {
    return [Math.min(...rects.map(r => r[0])), Math.min(...rects.map(r => r[1])),
            Math.max(...rects.map(r => r[2])), Math.max(...rects.map(r => r[3]))];
  }

  function position(el, [x, y, right, bottom], [width, height]) {
    Object.assign(el.style, { left: 100 * x / width + "%", top: 100 * y / height + "%",
      width: 100 * (right - x) / width + "%", height: 100 * (bottom - y) / height + "%" });
  }

  function close() {
    clearTimeout(pendingClick);
    clearActions();
    draft?.element.remove();
    draft = null;
  }

  function dirty() {
    return !!draft && !draft.loading && draft.input.value !== draft.original;
  }

  function openBlank(sheet, page, at, rect, size, label, note) {
    close();
    const input = document.createElement("input");
    input.type = "text";
    input.value = "";
    input.className = "printed-entry";
    input.placeholder = label;
    input.setAttribute("aria-label", label);
    input.setAttribute("aria-describedby", "status");
    input.maxLength = 4096;
    position(input, rect, size);
    const height = (rect[3] - rect[1]) * sheet.getBoundingClientRect().height / size[1];
    input.style.fontSize = Math.max(10, height * .85) + "px";
    const current = draft = { page, rect, at, scope: "blank", input, element: input, original: "" };
    input.onkeydown = e => {
      if (e.isComposing || e.keyCode === 229 || !["Enter", "Escape"].includes(e.key)) return;
      e.preventDefault();
      e.stopPropagation();
      if (e.key === "Enter") action(() => draft === current && commit(), true);
      else { close(); status(t("ui.canceled")); }
    };
    sheet.append(input);
    input.focus({ preventScroll: true });
    status(note);
    return input;
  }

  async function commit() {
    if (!draft) return;
    if (draft.loading) { close(); return; }
    if (dirty()) {
      const { page, rect, input, layerRect, scope, at, fit } = draft;
      const waiting = setTimeout(() => {
        if (draft?.input === input) status(t("ui.waitingEdit"));
      }, 4500);
      try {
        const payload = { page, rect, value: input.value, layer_rect: layerRect, scope, fit };
        const result = scope === "blank"
          ? await post("blank", { page, x: at[0], y: at[1], rect, value: input.value })
          : await post("edit-text", payload);
        close();
        changed(result, page);
        status(result.warning?.message || result.notice || t(result.edit_overflow ? "ui.editOverflow" : "ui.applied"));
        if (result.warning?.code === "font_stand_in" && uploadFont) offerFont(payload);
      } catch (error) {
        const options = [[error.code === "no_room" ? "ui.editShorter" : "ui.chooseWord", () => {
          if (error.code === "no_room") { input.focus(); input.select(); clearActions(); }
          else close();
        }]];
        if (error.code === "no_room" && ["paragraph", "page"].includes(scope)) {
          for (const mode of ["shrink", "extend"])
            options.push(["ui." + mode, () => { draft.fit = mode; return commit(); }]);
          options.push(["ui.cancel", close]);
        }
        recovery(options);
        throw error;
      } finally {
        clearTimeout(waiting);
      }
    } else close();
  }

  function bind(sheet, page) {
    const size = state().info.sizes[page - 1];
    const hover = document.createElement("div");
    hover.className = "word-hover";
    hover.hidden = true;
    sheet.append(hover);
    let key, request, words = [], start, last, dragging = false;
    const enabled = () => state().mode === 1 && !state().info.issued &&
      !document.body.classList.contains("draw-mode") && sheet.isConnected;
    const revision = () => state().info.doc_id + "/" + state().info.version;
    function targets() {
      if (key !== revision() || !request) {
        key = revision();
        const expected = key;
        words = [];
        request = post("words", { page }).then(r => {
          if (expected === revision()) words = r.words;
        }).catch(error => {
          if (expected === key) request = null;
          throw error;
        });
      }
      return request;
    }
    function point(e) {
      const b = sheet.getBoundingClientRect();
      return [(e.clientX - b.left) * size[0] / b.width, (e.clientY - b.top) * size[1] / b.height];
    }
    function hit(p) {
      return words.find(({ rect: [x, y, r, b] }) => p[0] >= x && p[0] <= r && p[1] >= y && p[1] <= b);
    }
    function range(first, end, whole) {
      if (!first) return [];
      if (!whole && !end) return [first];
      const lo = Math.min(first.rect[0], end?.[0] ?? Infinity);
      const hi = Math.max(first.rect[2], end?.[0] ?? -Infinity);
      return words.filter(w => w.line === first.line && (whole || (w.rect[2] >= lo && w.rect[0] <= hi)));
    }
    function highlight(p) {
      const selected = dragging ? range(hit(start), p, false) : range(hit(p));
      hover.hidden = !selected.length || !enabled();
      if (!hover.hidden) position(hover, bounds(selected.map(w => w.rect)), size);
    }
    function interactive(el) {
      return el === sheet || el.tagName === "IMG" || !!el.closest(".field-target");
    }

    async function open(at, end, whole, field, scope = "word") {
      await commitEditor();
      if (!enabled()) return;
      if (scope !== "page") await targets();
      if (!enabled()) return;
      const first = at && hit(at);
      if (first?.outline) {
        close();
        status(outlineMessage(lang));
        return;
      }
      const info = state().info;
      const scan = !first?.native && (info.scanned_pages.includes(page) || info.backdrop_pages?.includes(page)) &&
        (!first || !!first.layer_rect || first.text === null);
      const lastWord = end && hit(end);
      if (!scan && first && end && (lastWord ? lastWord.line !== first.line :
          end[1] < first.rect[1] || end[1] > first.rect[3])) scope = "paragraph";
      if (scope === "paragraph" && scan) scope = "word";
      const multi = scope === "paragraph" || scope === "page";
      let selected = range(first, end, whole);
      let original;
      if (multi) {
        const { blocks } = await post("blocks", { page });
        if (!enabled()) return;
        selected = scope === "page" ? blocks : blocks.filter(b => distance(b.rect, at) === 0).slice(0, 1);
        if (!selected.length) throw new Error(t("ui.noBlocks"));
        original = selected.map(b => b.text).join("\n\n");
      }
      const missed = !selected.length;
      if (missed) {
        if (field) { openField(field); return; }
        // A drawn region can recover faint text with regional OCR. An empty
        // click creates a draft only; Escape leaves history and fields alone.
        const clipped = r => r.map((v, i) => Math.max(0, Math.min(v, size[i % 2])));
        const ink = scan && (end || (await post("hit", { page,
          rect: clipped([at[0]-2, at[1]-2, at[0]+2, at[1]+2]) })).ink);
        if (!ink) {
          hover.hidden = true;
          if (blankEditor) return blankEditor(sheet, page, at, words, size);
          const nearby = words.reduce((best, w) => !best || distance(w.rect, at) < distance(best.rect, at) ? w : best, null);
          const h = Math.min(36, Math.max(8, nearby ? nearby.rect[3]-nearby.rect[1] : 13));
          return openBlank(sheet, page, at, [at[0], Math.max(0, at[1]-h*.65), Math.min(size[0], at[0]+220),
            Math.min(size[1], at[1]+h*.65)], size, t("ui.blankText"), t("ui.printedKeys"));
        } else {
          const region = clipped(end ? bounds([[...at, ...at], [...end, ...end]]) :
            [at[0]-42, at[1]-10, at[0]+42, at[1]+10]);
          if (region[2] - region[0] < 1 || region[3] - region[1] < 1)
            throw new Error(t("ui.editSelection"));
          selected = [{ rect: region, text: null }];
        }
      }
      const rect = bounds(selected.map(w => w.rect));
      const layers = selected.map(w => w.layer_rect).filter(Boolean);
      const input = document.createElement(multi ? "textarea" : "input");
      input.className = "printed-entry" + (multi ? " printed-block" : scope === "word" ? " printed-word" : "");
      if (!multi) input.type = "text";
      input.maxLength = multi ? 131072 : 4096;
      input.setAttribute("aria-label", t(multi ? (scope === "page" ? "ui.allText" : "ui.paragraph") : "ui.printedText"));
      const element = multi ? document.createElement("div") : input;
      if (multi) {
        element.className = "printed-block-editor";
        element.append(input);
      }
      position(element, rect, size);
      const fontPx = (multi ? 13 : rect[3] - rect[1]) * sheet.getBoundingClientRect().height / size[1] * .85;
      input.style.fontSize = Math.max(16, fontPx) + "px";
      const loading = selected.some(w => w.text === null);
      const current = draft = { page, rect, scope, at, fit: "auto", layerRect: layers.length ? bounds(layers) : null,
        input, element, loading, original: original ?? (loading ? "" : selected.map(w => w.text).join(" ")) };
      const apply = () => action(() => draft === current && enabled() && commit(), true);
      if (multi) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "primary";
        button.textContent = t("ui.apply");
        button.onclick = apply;
        element.append(button);
      }
      sheet.append(element);
      hover.hidden = true;
      input.readOnly = loading;
      input.value = current.original;
      function sizeWord() {
        if (scope !== "word") return;
        const width = sheet.getBoundingClientRect().width;
        const scale = width / size[0];
        // Measure the input's full text even after deleting or pasting. Shift
        // left only when its right edge would otherwise run off the paper.
        input.style.width = "1px";
        const desired = Math.min(width, Math.max(200, (input.scrollWidth || 0) + 8,
          (current.rect[2] - current.rect[0]) * scale));
        input.style.width = 100 * desired / width + "%";
        input.style.left = 100 * Math.min(current.rect[0] * scale, width - desired) / width + "%";
      }
      sizeWord();
      input.oninput = sizeWord;
      input.placeholder = loading ? t("ui.readingText") : "";
      input.focus({ preventScroll: true });
      input.select();
      status(t(multi ? "ui.blockKeys" : "ui.printedKeys"));
      input.onkeydown = e => {
        if (e.isComposing || e.keyCode === 229) return;
        if (e.key === "Enter" || e.key === "Escape") {
          e.stopPropagation();
          if (e.key === "Enter" && multi && !e.ctrlKey && !e.metaKey) return;
          e.preventDefault();
          if (e.key === "Enter" && current.loading) { status(t("ui.readingText")); return; }
          if (e.key === "Enter") apply();
          else { close(); status(t("ui.canceled")); }
        }
      };
      if (!multi) {
        input.ondblclick = e => {
          if (dirty()) return;
          e.preventDefault();
          close();
          action(() => open(at, null, true, null));
        };
        const opened = Date.now();
        input.onclick = e => {
          // The browser can restart its click count when the line input takes
          // the place of the paper under the pointer between clicks two and three.
          if ((e.detail < 3 && !(whole && Date.now()-opened < 450)) || scan || dirty()) return;
          close();
          action(() => open(at, null, true, null, "paragraph"));
        };
      }
      if (!loading) return;
      status(t("ui.readingText"));
      // Escape or another selection can dismiss a slow recognition request.
      // A gap between glyphs can look like a word boundary. Include the
      // neighbouring ink run so OCR can recover a word straddling that gap.
      const context = !missed && !whole && !end ? words.filter(w => w.line === selected[0].line &&
        w.text === null && Math.max(rect[0] - w.rect[2], w.rect[0] - rect[2]) < rect[3] - rect[1]) : [];
      const readRect = bounds([rect, ...context.map(w => w.rect)]);
      let readError = "";
      const timer = setTimeout(() => {
        if (draft !== current || !current.loading) return;
        current.loading = input.readOnly = false;
        input.placeholder = t("ui.typePrinted");
        status(t("ui.retryRead"));
      }, 4500);
      post("read-region", { page, rect: readRect }).then(({ words: found }) => {
        if (draft !== current || input.value !== current.original) return;
        let chosen = found;
        if (!whole && !end && found.length && (missed || context.length > 1 || found.length > 1)) {
          const nearest = found.reduce((a, b) => distance(a.rect, at) <= distance(b.rect, at) ? a : b);
          chosen = [nearest];
          const tolerance = (rect[3] - rect[1]) * .35;
          const sameRun = !missed && [0, 2].every(i => Math.abs(nearest.rect[i] - rect[i]) <= tolerance);
          current.rect = sameRun ? rect : nearest.rect;
          position(input, current.rect, size);
        }
        current.original = input.value = chosen.map(w => w.text).join(" ");
        sizeWord();
      }).catch(error => { readError = error.message || t("ui.retryRead"); }).finally(() => {
        clearTimeout(timer);
        if (draft !== current) return;
        current.loading = input.readOnly = false;
        input.placeholder = current.original ? "" : t("ui.typePrinted");
        status(readError || t(current.original ? "ui.printedKeys" : "ui.retryRead"), !!readError);
        if (document.activeElement === input) input.select();
      });
    }
    function distance([x, y, r, b], p) {
      return Math.hypot(Math.max(x - p[0], p[0] - r, 0), Math.max(y - p[1], p[1] - b, 0));
    }
    sheet.addEventListener("pointermove", e => {
      if (!allowHover()) return;
      if (!enabled() || !interactive(e.target)) { hover.hidden = true; return; }
      last = point(e);
      if (start && e.buttons && Math.hypot(last[0] - start[0], last[1] - start[1]) > 2) dragging = true;
      if (key !== revision() || !request) {
        targets().then(() => { if (last) highlight(last); }).catch(e => status(e.message, true));
      } else highlight(last);
    });
    sheet.addEventListener("pointerleave", () => { last = null; hover.hidden = true; });
    sheet.addEventListener("pointerdown", e => {
      if (!enabled() || e.button !== 0 || !interactive(e.target)) return;
      start = point(e);
      dragging = false;
      targets().catch(() => {});
    });
    sheet.addEventListener("pointercancel", () => { start = null; dragging = false; });
    sheet.addEventListener("click", e => {
      if (!enabled() || !e.detail || !interactive(e.target)) return;
      const at = start || point(e), end = dragging ? point(e) : null, whole = e.detail >= 2;
      const field = e.target.closest(".field-target");
      start = null;
      dragging = false;
      if (field && (field.closest(".filled") || (key === revision() && words.length && !hit(at)))) return;
      e.stopPropagation();
      clearTimeout(pendingClick);
      const scope = e.detail >= 3 ? "paragraph" : "word";
      pendingClick = setTimeout(() => action(() => open(at, end, whole, field, scope)), whole || end ? 0 : 275);
    }, true);
    if (page === 1) pageEditors.clear();
    pageEditors.set(page, () => open(null, null, false, null, "page"));
  }
  return { bind, close, commit, dirty, openBlank, editPage: page => pageEditors.get(page)?.() };
}

// Keep feedback at the paper click while an editor waits for words, a hit test,
// or a previous edit. Only the regional reader can confirm an empty OCR result.
export function createPageEditor(opts, { createScan, blankRect, needsInkVerification }) {
  let click = null, opening = null, paperPress = null;
  // Word lists can arrive before the click, or after a slow desktop OCR job.
  // Share their geometry with the instant paper hit-test for this revision.
  let wordRevision, interactionDoc;
  const allowHover = () => interactionDoc === opts.state().info.doc_id;
  const pageWords = new Map();
  const desktopReads = new Map();
  const revision = () => opts.state().info.doc_id + "/" + opts.state().info.version;
  function paperAt(sheet, at, size) {
    const img = sheet.querySelector("img");
    if (!img?.complete || !img.naturalWidth || !img.naturalHeight) return false;
    const sx = img.naturalWidth / size[0], sy = img.naturalHeight / size[1];
    const x = Math.max(0, Math.floor((at[0]-1)*sx)), y = Math.max(0, Math.floor((at[1]-5)*sy));
    const w = Math.min(img.naturalWidth, Math.ceil((at[0]+25)*sx)) - x;
    const h = Math.min(img.naturalHeight, Math.ceil((at[1]+5)*sy)) - y;
    if (w <= 0 || h <= 0) return false;
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return false;
    try {
      ctx.drawImage(img, x, y, w, h, 0, 0, w, h);
      const { data } = ctx.getImageData(0, 0, w, h);
      // Check the click and the start of the writing line. Paper can be
      // shaded or mottled. Sharp edges and strokes still need a word lookup.
      const channels = Array.from({ length: 3 }, () => new Uint8Array(w*h));
      let edges = 0;
      for (let i = 0; i < data.length; i += 4) {
        if (data[i+3] !== 255) return false;
        let edge = false;
        for (let c = 0; c < 3; c++) {
          const v = data[i+c];
          channels[c][i/4] = v;
          if ((i % (4*w) && Math.abs(v-data[i+c-4]) > 24) ||
              (i >= 4*w && Math.abs(v-data[i+c-4*w]) > 24)) edge = true;
        }
        if (edge && ++edges > Math.max(2, w*h*.015)) return false;
      }
      const tail = Math.floor(w*h*.01);
      return channels.every(samples => {
        samples.sort();
        return samples[samples.length-1-tail] - samples[tail] <= 56;
      });
    } catch { return false; }
  }
  function unrecognizedCopy() {
    const korean = String(opts.lang?.() || "ko").toLowerCase().startsWith("ko");
    return {
      label: korean ? "새 글 입력" : "Add text",
      note: korean ? "이 위치에서 읽을 글자를 찾지 못했습니다. 새 글을 입력하세요." :
        "No text found here. Type to add text at this spot.",
    };
  }
  const scan = createScan({
    ...opts, allowHover,
    action: paperAction,
    post: scanPost,
    status: scanStatus,
    outlineCopy: () => outlineMessage(opts.lang),
    blankCopy: kind => (kind === "coarse-ocr" ? unrecognizedCopy() : null),
  });
  const base = createPrinted({ ...opts, allowHover, action: paperAction, post: scanPost,
    blankEditor: (sheet, page, at, words, size) => scan.openBlank(sheet, page, at, blankRect(at, words, size), size, { words }),
  });
  const editor = scan.wrap(base);

  function paperAction(work, deferEnter) {
    const next = click;
    if (!next?.pending || deferEnter) return opts.action(work, deferEnter);
    return opts.action(async () => {
      if (click !== next || !next.sheet.isConnected) return;
      opening = next;
      try { await work(); }
      catch (error) { if (error.name !== "AbortError" || (click === next && next.sheet.isConnected)) throw error; }
      finally {
        opening = null;
        next.pending.remove();
        next.pending = null;
      }
    }, false, true);
  }

  async function scanPost(route, body) {
    if (route.split("?")[0] === "words") {
      // A pointer press speculatively promotes full-page OCR to the foreground.
      // On clear paper the click needs no words and the ensuing save takes priority.
      // A subsequent drag or word edit can still issue its ordinary foreground read.
      if (route === "words" && body.page === paperPress)
        throw new DOMException("Paper press needs no word prefetch", "AbortError");
      const expected = revision();
      // Desktop serves hover, background and foreground requests with the same
      // handler. Share its in-flight read. The web worker schedules each priority.
      const key = expected + "/" + body.page;
      let read = opts.transport?.() ? opts.post(route, body) : desktopReads.get(key);
      if (!read) {
        read = opts.post(route, body).finally(() => desktopReads.delete(key));
        desktopReads.set(key, read);
      }
      const result = await read;
      if (expected === revision() && !result.stale && Array.isArray(result.words)) {
        if (wordRevision !== expected) pageWords.clear();
        wordRevision = expected;
        pageWords.set(body.page, result.words);
        scan.cachePageWords(expected, body.page, result.words);
      }
      return result;
    }
    if (route === "hit" && opening) {
      const origin = opening;
      if (origin.pending) origin.pending.hidden = false;
      const hit = await opts.post(route, body);
      if (click !== origin || !origin.sheet.isConnected) throw new DOMException("Selection changed", "AbortError");
      return hit;
    }
    if (route !== "read-region") return opts.post(route, body);
    const origin = opening;
    const input = origin?.sheet.querySelector(".printed-entry");
    let result = await opts.post(route, body);
    const active = () => origin && click === origin && origin.page === body.page && input?.isConnected && !input.value;
    if (active() && input.readOnly && !origin.drag && !origin.whole && opts.state().info.allow_ocr !== false) {
      const [x, y] = origin.at, [l, top, r, b] = body.rect;
      const contains = ([l,t,r,b], x, y) => l <= x && x <= r && t <= y && y <= b;
      const hit = result.words.find(w => contains(w.rect, x, y));
      // A strike-through can join several words in the highlighted ink run.
      // Corroborate the clicked token's edges in a second, smaller crop.
      const cached = wordRevision === revision() ? pageWords.get(body.page) || [] : [];
      const ink = cached.find(w => w.text === null && !w.outline && contains(w.rect, x, y));
      const run = origin.hover || ink?.rect;
      const joined = hit && run && result.words.some(w => w !== hit &&
        contains(run, (w.rect[0]+w.rect[2])/2, (w.rect[1]+w.rect[3])/2));
      const rect = [Math.max(l, x-60), Math.max(top, y-32), Math.min(r, x+60), Math.min(b, y+32)];
      if ((!result.words.length || joined) && rect.some((v, i) => v !== body.rect[i])) {
        const retry = await opts.post(route, { ...body, rect });
        const words = retry.words.filter(w => contains(w.rect, x, y) &&
          (w.text.match(/[\p{L}\p{N}]/gu)?.length || 0) >= 2);
        if (joined) {
          const same = words.find(w => w.text === hit.text);
          if (same) {
            const common = hit.rect.map((v,i) => i < 2 ? Math.max(v, same.rect[i]) : Math.min(v, same.rect[i]));
            result = { ...result, words: [{ ...hit, rect: common }] };
          }
        } else result = { ...result, words };
      } else if (hit && ink && !joined) {
        // OCR can recognize a word from only its upper half. Confirm the ink
        // baseline against another recognized word on that same printed line.
        const [left, top, right, bottom] = ink.rect, [x0, y0, x1, y1] = hit.rect;
        const height = bottom-top;
        const upperHalf = x0 >= left && x1 <= right && y0 >= top && y1 <= bottom &&
          x1-x0 > .8*(right-left) && y1-y0 < .62*height && bottom-y1 > .25*height;
        const sameBaseline = w => {
          if (w === hit || Math.abs(w.rect[3]-bottom) >= .15*height) return false;
          const cx = (w.rect[0]+w.rect[2])/2, cy = (w.rect[1]+w.rect[3])/2;
          return cached.some(other => other !== ink && other.line === ink.line && contains(other.rect, cx, cy));
        };
        if (upperHalf && result.words.some(sameBaseline)) {
          result = { ...result, words: result.words.map(w => w === hit ? { ...w, rect: ink.rect } : w) };
        }
      }
    }
    if (active()) {
      origin.read = input;
      const hover = origin.hover;
      if (hover && !origin.drag && !origin.whole) {
        // Regional OCR refines coarse ink boxes. When it recognizes the very
        // same word within one PDF point, keep the bounds the user clicked.
        const tolerance = Math.min(1, (hover[2]-hover[0])*.12, (hover[3]-hover[1])*.12);
        result = { ...result, words: result.words.map(w => w.rect.every((v,i) => Math.abs(v-hover[i]) <= tolerance)
          ? { ...w, rect: hover } : w) };
      }
    }
    return result;
  }

  function scanStatus(message, error) {
    // The scan reader has selected the word at the point and unlocked this
    // specific input. Preserve manual edits and surface transport failures.
    const input = click?.read;
    const entry = opening?.sheet.querySelector(".printed-entry");
    if (entry && opening.pending) opening.pending.hidden = true;
    if (input?.isConnected && !input.readOnly) {
      click.read = null;
      if (!error && !input.value && !click.drag && opts.state().info.allow_ocr !== false) {
        const { sheet, page, at, size } = click;
        const rect = blankRect(at, [], size);
        scan.openBlank(sheet, page, at, rect, size, unrecognizedCopy());
        return;
      }
    }
    opts.status(message, error);
  }

  function bind(sheet, page) {
    const size = opts.state().info.sizes[page - 1];
    let down;
    sheet.addEventListener("pointerdown", e => {
      if (e.button === 0) interactionDoc = opts.state().info.doc_id;
      down = [e.clientX, e.clientY];
      paperPress = null;
      if (e.button !== 0 || (e.target !== sheet && e.target.tagName !== "IMG") ||
          !opts.state().info.scanned_pages.includes(page)) return;
      const b = sheet.getBoundingClientRect();
      const at = [(e.clientX-b.left)*size[0]/b.width, (e.clientY-b.top)*size[1]/b.height];
      if (paperAt(sheet, at, size)) paperPress = page;
    }, true);
    sheet.addEventListener("pointercancel", () => { down = null; });
    sheet.addEventListener("click", e => {
      const press = down;
      down = null;
      paperPress = null;
      if (e.target !== sheet && e.target.tagName !== "IMG" && !e.target.closest(".field-target")) return;
      click?.pending?.remove();
      click = null;
      if (!e.detail || opts.state().mode !== 1 || opts.state().info.issued || document.body.classList.contains("draw-mode")) return;
      if (!editor.dirty()) editor.close();
      const b = sheet.getBoundingClientRect();
      const drag = press && Math.hypot((e.clientX-press[0])*size[0]/b.width, (e.clientY-press[1])*size[1]/b.height) > 2;
      // Chrome truncates click coordinates to CSS pixels. The corresponding
      // stationary pointer press retains the subpixel position on the paper.
      const [cx, cy] = press && !drag && Math.abs(e.clientX-press[0]) < 1 && Math.abs(e.clientY-press[1]) < 1
        ? press : [e.clientX, e.clientY];
      const at = [(cx-b.left)*size[0]/b.width, (cy-b.top)*size[1]/b.height];
      const words = wordRevision === revision() ? pageWords.get(page) || [] : [];
      const info = opts.state().info;
      const isNativeBackdrop = !info.scanned_pages.includes(page) && !!info.backdrop_pages?.includes(page);
      const hasScan = info.scanned_pages.includes(page) || isNativeBackdrop;
      if (e.detail === 1 && !drag && !opts.state().busy && !e.target.closest(".field-target") &&
          hasScan && !words.some(word => {
            const [l,t,r,b] = word.rect;
            return l <= at[0] && at[0] <= r && t <= at[1] && at[1] <= b &&
              (word.outline || !needsInkVerification(word, true, null));
          }) &&
          paperAt(sheet, at, size)) {
        e.stopImmediatePropagation();
        opts.action(async () => {
          await opts.commitEditor();
          const blankWords = wordRevision === revision() ? pageWords.get(page) || [] : words;
          if (sheet.isConnected) {
            scan.openBlank(sheet, page, at, blankRect(at, blankWords, size), size, {
              words: blankWords,
              readWords: isNativeBackdrop && !blankWords.length ? () => scanPost("words", { page }) : null,
            });
          }
        });
        return;
      }
      const pending = document.createElement("div");
      pending.className = "paper-pending";
      pending.setAttribute("role", "status");
      const input = document.createElement("input");
      input.type = "text";
      input.readOnly = true;
      input.tabIndex = -1;
      input.placeholder = opts.t("ui.readingText");
      input.setAttribute("aria-label", input.placeholder);
      const bar = document.createElement("progress");
      bar.setAttribute("aria-label", input.placeholder);
      pending.append(input, bar);
      Object.assign(pending.style, { position: "absolute", display: "grid", zIndex: "4", pointerEvents: "none", width: "min(12em, 100%)" });
      sheet.append(pending);
      pending.style.left = Math.max(0, Math.min(e.clientX-b.left, b.width-pending.offsetWidth)) + "px";
      pending.style.top = Math.max(0, Math.min(e.clientY-b.top-10, b.height-pending.offsetHeight)) + "px";
      const highlight = sheet.querySelector(".word-hover");
      let hover;
      if (highlight && !highlight.hidden) {
        const r = highlight.getBoundingClientRect();
        if (e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom)
          hover = [(r.left-b.left)*size[0]/b.width, (r.top-b.top)*size[1]/b.height,
            (r.right-b.left)*size[0]/b.width, (r.bottom-b.top)*size[1]/b.height];
      }
      click = { sheet, page, size, at, pending, whole: e.detail >= 2, drag, hover };
      if (opts.state().busy) {
        // Closing the previous editor cancels its pending gesture timer. Deliver
        // this gesture after the write finishes so it survives that close.
        e.stopImmediatePropagation();
        const queued = click, target = e.target, detail = e.detail;
        queued.waiting = true;
        opts.action(() => setTimeout(() => {
          if (click !== queued || !sheet.isConnected) return;
          const b = sheet.getBoundingClientRect();
          (target.isConnected ? target : sheet).dispatchEvent(new MouseEvent("click", {
            detail, bubbles: true, cancelable: true,
            clientX: b.left + at[0]*b.width/size[0], clientY: b.top + at[1]*b.height/size[1],
          }));
        }, 0), false, true);
      }
    }, true);
    editor.bind(sheet, page);
    sheet.addEventListener("pointerdown", () => { paperPress = null; });
  }
  function close() {
    if (!opening && !(click?.waiting && opts.state().busy)) {
      click?.pending?.remove();
      click = null;
    }
    editor.close();
  }
  return { ...editor, bind, close, scan };
}
