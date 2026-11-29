// Decisions stay in this tab until the reviewer requests a PDF or structured export.
export function createReview({ t, post, download, setImage, setStatus, action, saveBlob, token, info, available, sample }) {
  const el = id => document.getElementById("review-" + id);
  const text = (key, values) => t("ui.review" + key, values);
  const messages = {
    disagree: "Disagree", low_confidence: "LowConfidence", pattern: "Pattern",
    missing_text: "Missing", box_mismatch: "BoxMismatch",
  };
  let docId, scan, items = [], choices = new Map(), layers = new Set(), history = [];
  let page = 1, active = null, view = "queue", saved = false, auditReady = false;
  let layouts = new Map(), orders = new Map(), editing = false;

  function reset() {
    scan = null;
    items = [];
    choices.clear();
    layers.clear();
    orders.clear();
    layouts.clear();
    history = [];
    page = 1;
    active = null;
    view = "queue";
    editing = saved = auditReady = false;
    el("audit").checked = false;
    el("edit-form").hidden = true;
    el("text").value = "";
    el("select").replaceChildren();
    el("groups").replaceChildren();
    el("layout-data").replaceChildren();
    el("current").textContent = el("suggested").textContent = "";
    el("crop").removeAttribute("src");
    el("image").removeAttribute("src");
    delete el("crop").dataset.source;
    delete el("image").dataset.source;
  }

  function image(img, url) {
    if (img.dataset.source !== url) {
      img.dataset.source = url;
      setImage(img, url);
    }
  }

  function payload(forPdf = false) {
    return { scan_id: scan.scan_id, decisions: [...choices.values()], layers: [...layers],
      orders: Object.fromEntries([...orders].filter(([, o]) => !forPdf || o.pdf).map(([n, o]) => [n, o.ids])) };
  }

  function box(rect, current, number) {
    const [w, h] = info().sizes[page - 1];
    const mark = document.createElement("div");
    mark.className = current ? "review-box current" : "review-box";
    mark.style.left = 100 * rect[0] / w + "%";
    mark.style.top = 100 * rect[1] / h + "%";
    mark.style.width = 100 * (rect[2] - rect[0]) / w + "%";
    mark.style.height = 100 * (rect[3] - rect[1]) / h + "%";
    if (number) {
      const label = document.createElement("span");
      label.textContent = number;
      mark.append(label);
    }
    return mark;
  }

  function focusQueue() {
    editing = false;
    el("edit-form").hidden = true;
    el("text").value = "";
    el("queue").focus({ preventScroll: true });
  }

  function select(item) {
    active = item || null;
    if (active) page = active.page;
    editing = false;
    render();
  }

  function orderIds() {
    return orders.get(page)?.ids || layouts.get(page)?.blocks.map(b => b.id) || [];
  }

  function renderOrder(layout) {
    el("layout-note").textContent = text(layout.pdf_order ? "OrderHelp" : "ExportOrderOnly");
    const list = document.createElement("ol"), ids = orderIds();
    let dragged;
    for (const [pos, id] of ids.entries()) {
      const row = document.createElement("li"), line = document.createElement("div");
      const label = document.createElement("span");
      row.draggable = true;
      label.textContent = layout.blocks[id].text;
      line.append(label);
      for (const [key, delta] of [["Up", -1], ["Down", 1]]) {
        const button = document.createElement("button");
        button.textContent = delta < 0 ? "↑" : "↓";
        button.setAttribute("aria-label", text(key, { n: pos + 1 }));
        button.disabled = pos + delta < 0 || pos + delta >= ids.length;
        button.onclick = () => move(pos, pos + delta);
        line.append(button);
      }
      row.ondragstart = e => { dragged = pos; e.dataTransfer.setData("text/plain", String(pos)); };
      row.ondragover = e => { if (dragged != null) e.preventDefault(); };
      row.ondrop = e => {
        if (dragged == null) return;
        e.preventDefault();
        move(dragged, pos);
      };
      row.ondragend = () => { dragged = undefined; };
      row.append(line);
      list.append(row);
    }
    el("layout-data").append(list);
    if (!ids.length) el("layout-note").textContent = text("NoBlocks");
  }

  function renderTables(layout) {
    el("layout-note").textContent = layout.tables.length ? "" : text("NoTables");
    for (const grid of layout.tables) {
      const table = document.createElement("table");
      table.createCaption().textContent = text("TableSize", { n: grid.table_index + 1, r: grid.n_rows, c: grid.n_cols });
      const cells = new Map(grid.cells.map(cell => [[cell.row, cell.col].join(), cell]));
      const covered = new Set();
      for (let r = 0; r < grid.n_rows; r++) {
        const row = table.insertRow();
        for (let c = 0; c < grid.n_cols; c++) {
          const key = [r, c].join();
          if (covered.has(key)) continue;
          const td = row.insertCell(), cell = cells.get(key);
          if (!cell) continue;
          td.textContent = cell.text;
          td.rowSpan = cell.rowspan;
          td.colSpan = cell.colspan;
          for (let y = r; y < r + cell.rowspan; y++)
            for (let x = c; x < c + cell.colspan; x++) covered.add([y, x].join());
        }
      }
      el("layout-data").append(table);
    }
  }

  function groupedItems() {
    return Object.keys(scan.by_reason).flatMap(reason => items.filter(i => i.reason === reason));
  }

  function render() {
    const doc = info();
    el("name").textContent = doc?.filename || text("Choose");
    el("scan").disabled = !doc?.loaded;
    el("work").hidden = !scan;
    el("source-note").hidden = !doc?.can_download;
    if (!scan) return;
    const ids = orderIds();
    el("page").replaceChildren(...scan.pages.map(p => new Option(t("ui.pageN", { p: p.page }), p.page)));
    el("page").value = page;
    image(el("image"), `/api/review/page?t=${token}&scan_id=${scan.scan_id}&page=${page}`);
    el("image").style.aspectRatio = doc.sizes[page - 1].join(" / ");
    const marks = view === "order" && layouts.has(page) ? ids.map((id, i) => box(layouts.get(page).blocks[id].bbox, false, i + 1))
      : view === "queue" ? items.filter(i => i.page === page).map(i => box(i.display_bbox, i === active)) : [];
    el("boxes").replaceChildren(...marks);
    for (const button of document.querySelectorAll("[data-review-view]"))
      button.setAttribute("aria-pressed", String(button.dataset.reviewView === view));
    el("queue").hidden = view !== "queue";
    el("layout").hidden = view === "queue";
    el("undo").disabled = !history.length;
    el("audit-download").hidden = !auditReady || !el("audit").checked;
    el("save").disabled = !(layers.size || [...orders.values()].some(o => o.pdf) || [...choices.values()].some(c => c.action !== "keep"));
    if (view !== "queue") {
      el("layout-title").textContent = text(view === "order" ? "Order" : "Tables");
      el("layout-data").replaceChildren();
      const layout = layouts.get(page);
      el("use-order").hidden = view !== "order" || !layout?.pdf_order || !layout.blocks.length || orders.has(page);
      if (layout) (view === "order" ? renderOrder : renderTables)(layout);
      else el("layout-note").textContent = t("ui.loading");
      return;
    }
    const pending = items.length - choices.size;
    el("remaining").textContent = text("Remaining", { n: pending, total: items.length });
    el("progress").max = Math.max(1, items.length);
    el("progress").value = items.length ? choices.size : 1;
    const pageInfo = scan.pages[page - 1];
    el("ocr-note").hidden = scan.ocr_available;
    el("layer").hidden = !pageInfo.offer_full_ocr;
    el("create").disabled = !pageInfo.ocr_word_count;
    el("create").checked = layers.has(page);
    el("layer-help").textContent = text(pageInfo.ocr_word_count ? "LayerHelp" : "NoWords", { n: pageInfo.ocr_word_count });
    const groups = new Map();
    for (const item of items) {
      if (!groups.has(item.reason)) {
        const group = document.createElement("optgroup");
        group.label = text(messages[item.reason]) + " (" + scan.by_reason[item.reason] + ")";
        groups.set(item.reason, group);
      }
      const decision = choices.get(item.id);
      groups.get(item.reason).append(new Option(
        (decision ? text("Done") + " · " : "") + t("ui.pageN", { p: item.page }) + " · " +
        (item.current || item.suggested || text("EmptyWord")), item.id));
    }
    const buttons = [];
    for (const [reason, group] of groups) {
      const button = document.createElement("button");
      button.textContent = group.label;
      button.setAttribute("aria-pressed", String(active?.reason === reason));
      button.onclick = () => {
        if (!available()) return;
        select(items.find(i => i.reason === reason && !choices.has(i.id)) || items.find(i => i.reason === reason));
        focusQueue();
      };
      buttons.push(button);
    }
    el("groups").replaceChildren(...buttons);
    el("select").replaceChildren(...groups.values());
    el("select").value = active?.id ?? "";
    el("select-label").hidden = !items.length;
    el("detail").hidden = !active;
    el("empty").hidden = !!active;
    el("edit-form").hidden = !editing;
    if (active) {
      const choice = choices.get(active.id);
      el("item-title").textContent = text(messages[active.reason]) + (choice ? " · " + text("Done") : "");
      el("current").textContent = active.current || text("EmptyWord");
      el("suggested").textContent = active.suggested || text("NoSuggestion");
      el("decision").hidden = el("decision-label").hidden = !choice;
      el("decision").textContent = choice ? (choice.text ?? text(choice.action === "keep" ? "Kept" : "Accepted")) : "";
      el("accept").disabled = !active.suggested;
      image(el("crop"), `/api/review/crop?t=${token}&scan_id=${scan.scan_id}&id=${active.id}`);
    }
    const auto = items.filter(i => i.auto_acceptable && !choices.has(i.id)).length;
    el("auto").disabled = !auto;
    el("auto").textContent = text("Auto", { n: auto });
  }

  function record(undo) {
    history.push(undo);
    saved = auditReady = false;
  }

  function invalidate(pages) {
    const previous = new Map();
    for (const n of pages) {
      if (orders.has(n)) previous.set(n, orders.get(n));
      orders.delete(n);
      layouts.delete(n);
    }
    if (previous.size) setStatus(text("OrderReset"));
    return () => {
      for (const n of pages) layouts.delete(n);
      for (const [n, order] of previous) orders.set(n, order);
    };
  }

  function decide(batch) {
    if (!available() || !batch.length) return;
    const origin = active, old = batch.map(c => choices.get(c.id));
    const changedPages = new Set();
    batch.forEach((c, i) => {
      if (c.action !== "keep" || (old[i] && old[i].action !== "keep")) changedPages.add(items[c.id].page);
      choices.set(c.id, c);
    });
    const restore = invalidate(changedPages);
    record(() => {
      batch.forEach((c, i) => old[i] ? choices.set(c.id, old[i]) : choices.delete(c.id));
      restore();
      active = origin;
      if (origin) page = origin.page;
    });
    const ordered = groupedItems();
    const pending = ordered.slice(ordered.indexOf(active) + 1).find(i => !choices.has(i.id)) || ordered.find(i => !choices.has(i.id));
    select(pending || active);
    focusQueue();
  }

  function move(from, to) {
    if (!available() || from === to) return;
    const old = orders.get(page), number = page, next = [...orderIds()];
    next.splice(to, 0, next.splice(from, 1)[0]);
    orders.set(page, { ids: next, pdf: layouts.get(page).pdf_order });
    record(() => { if (old) orders.set(number, old); else orders.delete(number); });
    render();
    const buttons = el("layout-data").querySelectorAll("li")[to].querySelectorAll("button");
    (buttons[0].disabled ? buttons[1] : buttons[0]).focus();
    setStatus(text("Moved", { from: from + 1, to: to + 1 }));
  }

  async function loadLayout() {
    if (view !== "queue" && !layouts.has(page)) {
      layouts.set(page, await post("review/layout", { ...payload(), page }));
    }
    render();
  }

  function step(direction) {
    if (!available() || !items.length) return;
    const ordered = groupedItems();
    const i = active ? ordered.indexOf(active) : (direction > 0 ? -1 : 0);
    select(ordered[(i + direction + ordered.length) % ordered.length]);
    focusQueue();
  }
  el("open").onclick = () => document.getElementById("file-input").click();
  el("sample").onclick = () => action(sample);
  el("scan").onclick = () => action(async () => {
    if (history.length && !saved && !confirm(t("ui.confirmSwitch"))) return;
    setStatus(text("Scanning"));
    const result = await post("review/scan");
    reset();
    render();
    const queue = await post("review/queue", { scan_id: result.scan_id });
    scan = result;
    items = queue.items;
    select(items[0]);
    setStatus(text("Scanned", { n: scan.pages_scanned }));
    focusQueue();
  });
  el("select").onchange = () => { select(items[Number(el("select").value)]); focusQueue(); };
  el("page").onchange = () => action(async () => {
    page = Number(el("page").value);
    active = items.find(i => i.page === page && !choices.has(i.id)) || items.find(i => i.page === page);
    editing = false;
    await loadLayout();
  });
  for (const button of document.querySelectorAll("[data-review-view]")) button.onclick = () => action(async () => {
    view = button.dataset.reviewView;
    editing = false;
    render();
    await loadLayout();
  });
  el("prev").onclick = () => step(-1);
  el("next").onclick = () => step(1);
  el("accept").onclick = () => decide([{ id: active.id, action: "accept" }]);
  el("keep").onclick = () => decide([{ id: active.id, action: "keep" }]);
  el("auto").onclick = () => decide(items.filter(i => i.auto_acceptable && !choices.has(i.id))
    .map(i => ({ id: i.id, action: "accept" })));
  el("edit").onclick = () => {
    if (!available()) return;
    editing = true;
    el("edit-form").hidden = false;
    el("text").value = choices.get(active.id)?.text ?? (active.suggested || active.current);
    el("text").focus();
    el("text").select();
  };
  el("cancel").onclick = focusQueue;
  el("edit-form").onsubmit = e => {
    e.preventDefault();
    if (available() && el("text").value.trim()) decide([{ id: active.id, action: "edit", text: el("text").value.trim() }]);
  };
  el("use-order").onclick = () => {
    if (!available()) return;
    const number = page;
    orders.set(number, { ids: [...orderIds()], pdf: true });
    record(() => orders.delete(number));
    render();
    el("undo").focus();
  };
  el("create").onchange = () => {
    if (!available()) { render(); return; }
    const n = page, selected = el("create").checked, restore = invalidate([n]);
    if (selected) layers.add(n); else layers.delete(n);
    record(() => { if (selected) layers.delete(n); else layers.add(n); restore(); });
    render();
  };
  el("undo").onclick = () => action(async () => {
    if (!history.length) return;
    history.pop()();
    auditReady = saved = false;
    await loadLayout();
    if (view === "queue") focusQueue();
    setStatus(t("ui.undone"));
  });
  const filename = suffix => info().filename.replace(/\.pdf$/i, "") + suffix;
  el("audit").onchange = render;
  el("save").onclick = () => action(async () => {
    setStatus(text("Saving"));
    const audit = el("audit").checked;
    const pdf = await download("/api/review/apply", { ...payload(true), audit });
    saveBlob(pdf, filename(".reviewed.pdf"));
    saved = true;
    auditReady = audit;
    render();
    setStatus(text("Saved"));
  });
  el("audit-download").onclick = () => action(async () => {
    const blob = await download("/api/review/audit?scan_id=" + scan.scan_id);
    saveBlob(blob, filename(".review-audit.json"));
  });
  for (const button of document.querySelectorAll("[data-review-export]")) button.onclick = () => action(async () => {
    const format = button.dataset.reviewExport;
    const blob = await download("/api/review/export", { ...payload(), format });
    saveBlob(blob, filename(format === "csv" ? ".tables.csv" : ".review." + format));
    setStatus(text("Exported"));
  });

  document.addEventListener("keydown", e => {
    if (!available() || !scan || e.defaultPrevented || e.isComposing || e.keyCode === 229 ||
        e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    if (e.key === "Escape" && editing) { e.preventDefault(); focusQueue(); return; }
    if (!el("keys").checked || e.target.matches("input, select, textarea, [contenteditable=true]")) return;
    if (e.key === "Enter" && e.target.closest("button, a, summary")) return;
    const key = e.key.toLowerCase();
    const id = key === "u" ? "undo" : view === "queue" &&
      ({ enter: "accept", e: "edit", x: "keep", j: "next", k: "prev", a: "auto" })[key];
    if (!id || el(id).disabled || el(id).closest("[hidden]")) return;
    e.preventDefault();
    el(id).click();
  });
  return {
    enter() {
      if (docId !== info()?.doc_id) { reset(); docId = info()?.doc_id; }
      render();
    },
    dirty: () => docId === info()?.doc_id && history.length > 0 && !saved,
  };
}
