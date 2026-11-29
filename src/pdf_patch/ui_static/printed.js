// Pointer coordinates and all overlays use the displayed page, in PDF points.
export function createPrinted({ state, post, t, action, commitEditor, openField, changed, status }) {
  let draft = null, pendingClick = null;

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
    draft?.input.remove();
    draft = null;
  }

  function dirty() {
    return !!draft && !draft.loading && draft.input.value !== draft.original;
  }

  async function commit() {
    if (!draft) return;
    if (draft.loading) { close(); return; }
    if (dirty()) {
      const { page, rect, input, layerRect } = draft;
      const result = await post("edit-text", { page, rect, value: input.value, layer_rect: layerRect });
      close();
      changed(result, page);
      status(t(result.edit_overflow ? "ui.editOverflow" : "ui.applied"));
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

    async function open(at, end, whole, field) {
      await commitEditor();
      if (!enabled()) return;
      if (state().info.scanned_pages.includes(page) && !words.length) status(t("ui.readingText"));
      await targets();
      if (!enabled()) return;
      let selected = range(hit(at), end, whole);
      const missed = !selected.length;
      if (!selected.length) {
        if (field) { openField(field); return; }
        if (!state().info.scanned_pages.includes(page)) { status(t("ui.selectPrinted")); return; }
        // Faint or touching words can escape ink segmentation. Recognize the
        // drawn rectangle, or a small neighbourhood around a single click.
        const region = end ? bounds([[...at, ...at], [...end, ...end]]) :
          [at[0] - 42, at[1] - 12, at[0] + 42, at[1] + 12];
        const clipped = region.map((v, i) => Math.max(0, Math.min(v, size[i % 2])));
        if (clipped[2] - clipped[0] < 1 || clipped[3] - clipped[1] < 1) return;
        selected = [{ rect: clipped, text: null }];
      }
      const rect = bounds(selected.map(w => w.rect));
      const layers = selected.map(w => w.layer_rect).filter(Boolean);
      const input = document.createElement("input");
      input.className = "printed-entry";
      input.type = "text";
      input.maxLength = 4096;
      input.setAttribute("aria-label", t("ui.printedText"));
      position(input, rect, size);
      const fontPx = (rect[3] - rect[1]) * sheet.getBoundingClientRect().height / size[1] * .85;
      input.style.fontSize = Math.max(10, fontPx) + "px";
      const loading = selected.some(w => w.text === null);
      const current = draft = { page, rect, layerRect: layers.length ? bounds(layers) : null,
        input, loading, original: loading ? "" : selected.map(w => w.text).join(" ") };
      sheet.append(input);
      hover.hidden = true;
      input.readOnly = loading;
      input.value = current.original;
      input.placeholder = loading ? t("ui.readingText") : "";
      input.focus({ preventScroll: true });
      input.select();
      input.onkeydown = e => {
        if (e.isComposing || e.keyCode === 229) return;
        if (e.key === "Enter" || e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          if (e.key === "Enter" && current.loading) return;
          if (e.key === "Enter") action(commit);
          else { close(); status(t("ui.canceled")); }
        }
      };
      input.ondblclick = e => {
        if (dirty()) return;
        e.preventDefault();
        close();
        action(() => open(at, null, true, null));
      };
      if (!loading) return;
      status(t("ui.readingText"));
      // Escape or another selection can dismiss a slow recognition request.
      // A gap between glyphs can look like a word boundary. Include the
      // neighbouring ink run so OCR can recover a word straddling that gap.
      const context = !missed && !whole && !end ? words.filter(w => w.line === selected[0].line &&
        w.text === null && Math.max(rect[0] - w.rect[2], w.rect[0] - rect[2]) < rect[3] - rect[1]) : [];
      const readRect = bounds([rect, ...context.map(w => w.rect)]);
      post("read-region", { page, rect: readRect }).then(({ words: found }) => {
        if (draft !== current) return;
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
      }).catch(() => {}).finally(() => {
        if (draft !== current) return;
        current.loading = input.readOnly = false;
        input.placeholder = current.original ? "" : t("ui.typePrinted");
        status(t(current.original ? "ui.printedKeys" : "ui.typePrinted"));
        if (document.activeElement === input) input.select();
      });
    }
    function distance([x, y, r, b], p) {
      return Math.hypot(Math.max(x - p[0], p[0] - r, 0), Math.max(y - p[1], p[1] - b, 0));
    }
    sheet.addEventListener("pointermove", e => {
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
      pendingClick = setTimeout(() => action(() => open(at, end, whole, field)), whole || end ? 0 : 275);
    }, true);
  }
  return { bind, close, commit, dirty };
}
