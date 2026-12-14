const { createBatch } = await import("./batch.js");
const { createPageEditor } = await import("./printed.js");
const { createReview } = await import("./review.js");
const scanModule = await import("./scan.js");
const token = new URLSearchParams(location.search).get("t") || "";
const encToken = encodeURIComponent(token);
const JSON_HEADERS = { "X-Token": token, "Content-Type": "application/json" };
const catalogs = JSON.parse(document.getElementById("catalogs").textContent);
function preference(key, fallback) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch (_) {
    return fallback;
  }
}
function remember(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch (_) {}
}
let lang = preference("pdf-patch.lang", navigator.language).toLowerCase().split("-")[0];
if (!Object.hasOwn(catalogs, lang)) lang = "en";

function t(key, values = {}) {
  return catalogs[lang][key].replace(/\{(\w+)\}/g, (_, name) => values[name]);
}
function request(path, opts = {}) {
  const send = window.pdfPatchTransport?.request || fetch;
  return send(path, { ...opts, headers: { ...opts.headers, "Accept-Language": lang } }).catch(error => {
    if (window.pdfPatchTransport) throw error;
    throw new Error(t("ui.connection"));
  });
}

function setImage(img, path) {
  if (pendingImages.delete(img)) previewObserver?.unobserve(img);
  if (window.pdfPatchTransport) return window.pdfPatchTransport.setImage(img, path);
  else img.src = path;
}

// Both transports render page previews on demand. Keep offscreen pages out
// of the render queue so a paper click can get its word and ink results.
let previewObserver, firstPreview, thumbnailQueue = Promise.resolve();
const pendingImages = new WeakMap();
const queuedThumbs = new WeakMap();
function setPageImage(img, path, defer) {
  if (!defer) {
    firstPreview = Promise.resolve(setImage(img, path)).then(() => img.decode?.()).catch(() => {});
    return;
  }
  pendingImages.set(img, path);
  if (typeof IntersectionObserver === "undefined") return;
  previewObserver ??= new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries) {
      if (!isIntersecting) continue;
      if (target.isConnected) loadPendingImage(target);
    }
  }, {rootMargin: "300px"});
  previewObserver.observe(img);
}

// Older webviews can still open the first page without rendering every scan.
let loadVisiblePreviews;
function loadPendingImage(img) {
  const path = img && pendingImages.get(img);
  if (!path) return;
  previewObserver?.unobserve(img);
  if (!path.startsWith("/api/thumb/")) {
    setImage(img, path);
    return;
  }
  if (queuedThumbs.get(img) === path) return;
  queuedThumbs.set(img, path);
  // One visible thumbnail at a time, after the first sheet is actually decoded.
  thumbnailQueue = thumbnailQueue.then(async () => {
    await firstPreview;
    // A thumbnail can require a full JPEG 2000 decode. Keep the worker
    // available for the next request from the focused paper editor.
    const pages = document.getElementById("pages");
    const editing = () => img.isConnected && pendingImages.get(img) === path &&
      pages.querySelector(".printed-entry, .paper-pending:not([hidden])");
    if (editing()) await new Promise(resolve => {
      const observer = new MutationObserver(() => {
        if (!editing()) { observer.disconnect(); resolve(); }
      });
      observer.observe(pages, {childList: true, subtree: true, attributes: true, attributeFilter: ["hidden"]});
    });
    if (!img.isConnected || pendingImages.get(img) !== path) return;
    await setImage(img, path);
    await img.decode?.();
  }).catch(() => {}).finally(() => {
    if (queuedThumbs.get(img) === path) queuedThumbs.delete(img);
  });
}
if (typeof IntersectionObserver === "undefined") {
  let scheduled = false;
  loadVisiblePreviews = () => {
    if (scheduled || !window.innerHeight) return;
    scheduled = true;
    setTimeout(() => {
      scheduled = false;
      for (const selector of [".page img", ".thumb img"]) {
        for (const img of document.querySelectorAll(selector)) {
          if (!pendingImages.has(img)) continue;
          const box = img.getBoundingClientRect();
          if (box.bottom > 0 && box.top < window.innerHeight) loadPendingImage(img);
        }
      }
    }, 0);
  };
  document.addEventListener("scroll", loadVisiblePreviews, true);
  window.addEventListener("resize", loadVisiblePreviews);
}

let mode = 0;
let fieldListOpen = false;
let drawingScreen = false;
let coachSeen = !!preference("pdf-patch.coach-seen", "");
let proposals = new Map(),
  designDoc = -1,
  applicantPreview = false;
let trial = {},
  publication = null,
  amountDraft = null,
  designDirty = false;
let submission = null,
  reference = null,
  receipt = null,
  invalidReference = false;
let sealId = null,
  modal = "",
  matches = {};
let activeCheck = [];
let recognition = null;
let positions = new Map();

let info = null;
let editor = null;
let editorReturnFocus = null;
let draftStyle = {};
let previewTimer, previewUrl;
let draftRevision = 0,
  previewPending = false,
  previewRendering = false;
let busy = false;
let pendingEnter = null;
let pendingPaperClick = null;
let selection = null;
let currentPage = 1;
let pageObserver = null;
let uploading = false;
let dragDepth = 0;

const $ = (id) => document.getElementById(id);

const printedOpts = {
  state: () => ({ info, mode, busy }), post, t, action, commitEditor, status: setStatus,
  openField: button => {
    const field = info.fields.find(f => f.id === button.closest(".f").dataset.id);
    if (!field || locked(field)) return false;
    openEditor(field, button);
    return true;
  },
  async findBlankField(page, at) {
    if (info.pending_pages.includes(page) && !await analyzePage(info.doc_id, page)) return;
    const field = info.fields.find(f => {
      const [l, t, r, b] = f.display_rect;
      return f.page === page && l <= at[0] && at[0] <= r && t <= at[1] && at[1] <= b && !locked(f);
    });
    return field && fieldElement(field.id)?.querySelector("button");
  },
  async applyBlankField(button, value) {
    if (!printedOpts.openField(button)) return false;
    if (fieldKind(editor) === "checkbox") $("check-entry").checked = true;
    else $("entry").value = value;
    await commitEditor();
    return true;
  },
  changed: (updated, page) => {
    info = updated;
    listFields();
    refreshImages(page);
  },
  uploadFont: (file) => {
    if (file.size > 40 * 1024 * 1024) throw new Error(t("err.large", { mb: 40 }));
    return uploadBytes("/api/font?name=" + encodeURIComponent(file.name || "font.ttf"), file, "application/octet-stream");
  },
};
const printed = createPageEditor({ ...printedOpts, lang: () => lang, transport: () => window.pdfPatchTransport }, scanModule);
const scan = printed.scan;

function setStatus(text, isError = false) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("error", !!isError);
  if (modal) $("dialog-status").textContent = isError ? text : "";
}

function showStartError(msg) {
  const box = $("start-error");
  if (!msg) {
    box.hidden = true;
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.hidden = false;
}

async function api(path, body) {
  const opts =
    body !== undefined
      ? { method: "POST", headers: JSON_HEADERS, body: JSON.stringify(body) }
      : { headers: { "X-Token": token } };
  const r = await request(path, opts);
  let j = {};
  try {
    j = await r.json();
  } catch (_) {}
  if (!r.ok || j.error) throw Object.assign(new Error(j.error || t("ui.http", { status: r.status })), { code: j.code });
  return j;
}

function pageEl(p) {
  return document.querySelector(`.page[data-p="${p}"]`);
}
function pct(v, total) {
  return (100 * v) / total + "%";
}

function pageImgUrl(p) {
  return `/api/page/${p}?t=${encToken}&d=${info.doc_id}&v=${info.version}${mode === 2 ? "&original=1" : ""}`;
}
function thumbImgUrl(p) {
  return `/api/thumb/${p}?t=${encToken}&d=${info.doc_id}&v=${info.version}${mode === 2 ? "&original=1" : ""}`;
}

function downloadFilename(name) {
  const base = name || "document.pdf";
  return base.toLowerCase().endsWith(".pdf") ? base.slice(0, -4) + ".filled.pdf" : base + ".filled.pdf";
}

function updateHeaderControls() {
  const loaded = !!(info && info.loaded);
  $("ocr-option").hidden = mode === 4 || info?.allow_ocr === false;
  const edit = loaded && mode === 1;
  $("edit-page").hidden = !edit || info.issued;
  const work = edit || (loaded && mode === 2);
  $("start-view").hidden = loaded || ![0, 1].includes(mode);
  $("workspace").hidden = !work && mode !== 2;
  $("workspace-body").hidden = !work;
  $("agency-heading").hidden = mode !== 2;
  for (const item of document.querySelectorAll("#advanced [data-mode]")) {
    if (Number(item.dataset.mode) === mode) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }
  $("receipt").hidden = mode !== 3;
  $("machine").hidden = mode !== 4;
  $("batch-panel").hidden = mode !== 5;
  $("editor-actions").hidden = !edit;
  $("back-editor").hidden = mode < 2 && !drawingScreen;
  $("doc-name").hidden = !loaded;
  $("doc-name").textContent = $("doc-name").title = info?.filename || "";
  $("resume-offer").hidden = !work || !info.can_resume;
  $("download").disabled = !!info?.can_resume;
  $("save").hidden = !edit || !info.can_save_local || info.can_resume;
  $("page-nav").hidden = !work || info.pages <= 1;
  $("tools").hidden = !work || (mode === 1 && !fieldListOpen);
  $("to-tools").hidden = !edit;
  $("to-tools").setAttribute("aria-expanded", String(fieldListOpen));
  $("toggle").hidden = !work;
  $("start-draw").hidden = !edit || info.issued;
  $("draw-instruction").hidden = !drawingScreen;
  $("recipe").hidden = !edit;
  $("design-steps").hidden = !loaded;
  if (!loaded) $("design-empty").hidden = true;
  if (work) refreshTools();
}

function dismissCoach() {
  $("coach").hidden = true;
}
$("dismiss-coach").onclick = async e => {
  const keyboard = !e.detail;
  dismissCoach();
  const doc = info.doc_id;
  if (keyboard && info.pending_pages.includes(currentPage)) {
    try { await analyzePage(doc, currentPage); }
    catch (error) { if (info.doc_id === doc) setStatus(error.message, true); }
  }
  if (info.doc_id === doc && (keyboard || document.activeElement === $("dismiss-coach")))
    $("pages").querySelector(".field-target:enabled")?.focus({ preventScroll: true });
};
$("pages").addEventListener("pointerdown", dismissCoach);
$("pages").addEventListener("focusin", dismissCoach);
function showCoach() {
  if (coachSeen || mode !== 1 || !info?.loaded) return;
  coachSeen = true;
  remember("pdf-patch.coach-seen", "1");
  if (!window.pdfPatchTransport) {
    // A host-only hint reaches /api/info on the next randomly assigned desktop port.
    try { document.cookie = "pdf-patch.coach-seen=1; Path=/api/info; Max-Age=34560000; SameSite=Strict"; } catch {}
  }
  $("coach").hidden = false;
}

function updateActivePage(p) {
  if (!info || !info.loaded) return;
  currentPage = Math.max(1, Math.min(info.pages, p));
  if (typeof IntersectionObserver === "undefined") {
    loadPendingImage(pageEl(currentPage)?.querySelector("img"));
    loadPendingImage(document.querySelector(`.thumb[data-p="${currentPage}"] img`));
  }
  $("edit-page").hidden = mode !== 1 || info.issued;
  $("page-indicator").textContent = `${currentPage} / ${info.pages}`;
  $("prev-page").disabled = currentPage <= 1;
  $("next-page").disabled = currentPage >= info.pages;
  document.querySelectorAll("#thumbs .thumb").forEach((btn) => {
    const active = Number(btn.dataset.p) === currentPage;
    btn.classList.toggle("active", active);
    if (active) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });
}

function scrollToPage(p) {
  const target = document.querySelector(`.page-wrap[data-p="${p}"]`);
  if (!target) return;
  updateActivePage(p);
  target.scrollIntoView({ behavior: "smooth", block: "start" });
}

function updateThumbBadges() {
  if (!info || !info.loaded || info.pages <= 1) return;
  const counts = {};
  for (const f of info.fields) {
    if (filled(f)) {
      counts[f.page] = (counts[f.page] || 0) + 1;
    }
  }
  document.querySelectorAll("#thumbs .thumb").forEach((btn) => {
    const p = Number(btn.dataset.p);
    const badge = btn.querySelector(".thumb-badge");
    const c = counts[p] || 0;
    badge.hidden = c === 0;
    badge.textContent = c ? t("ui.filledCount", { n: c }) : "";
  });
}

function orderedRows() {
  const middle = (f) => (f.display_rect[1] + f.display_rect[3]) / 2;
  const height = (f) => f.display_rect[3] - f.display_rect[1];
  const rows = [];
  for (const f of [...info.fields].sort((a, b) => a.page - b.page || middle(a) - middle(b))) {
    const row = rows[rows.length - 1];
    const first = row?.[0];
    if (
      first &&
      first.page === f.page &&
      middle(f) - middle(first) <= Math.max(3, Math.min(height(f), height(first)) / 2)
    ) {
      row.push(f);
    } else {
      rows.push([f]);
    }
  }
  return rows.map((row) => row.sort((a, b) => a.display_rect[0] - b.display_rect[0]));
}

function fieldElement(id) {
  return document.querySelector(`.f[data-id="${CSS.escape(id)}"]`);
}

function fieldName(f) {
  const label =
    (mode === 2 && proposals.get(f.id)?.name) || f.label || ($("auto-ocr").checked && recognition?.labels[f.id]);
  return label ? t("ui.fieldName", { page: f.page, label }) : t("ui.position", positions.get(f.id));
}

function refreshFieldNames(selected = $("field-list").value) {
  const options = [];
  let page = 0,
    rowNumber = 0;
  positions.clear();
  for (const row of orderedRows()) {
    if (row[0].page !== page) {
      page = row[0].page;
      rowNumber = 0;
    }
    rowNumber++;
    row.forEach((f, index) => {
      positions.set(f.id, { page, row: rowNumber, column: index + 1 });
      const prefix = locked(f) ? t("ui.lockSymbol") : "";
      const confidence = mode === 2 && !applicantPreview ? ` · ${Math.round(f.confidence * 100)}%` : "";
      options.push(new Option(prefix + t("ui.fieldOption", { name: fieldName(f), id: f.id }) + confidence, f.id));
      const el = fieldElement(f.id);
      if (el) nameOverlay(el, f);
    });
  }
  const list = $("field-list");
  list.replaceChildren(...options);
  list.disabled = $("delete-field").disabled = $("open-field").disabled = !options.length;
  if (positions.has(selected)) list.value = selected;
  if (editor) $("editor-title").textContent = fieldName(editor);
}

function nameOverlay(el, f) {
  const button = el.querySelector("button");
  const kind = Object.hasOwn(catalogs[lang], "ui." + f.kind) ? t("ui." + f.kind) : t("ui.kindText");
  el.title = (locked(f) ? t("ui.lockSymbol") : "") + t("ui.fieldTitle", { name: fieldName(f), kind });
  if (button) button.setAttribute("aria-label", el.title);
}

function listFields(selected = $("field-list").value) {
  const fields = orderedRows().flat();
  refreshFieldNames(selected);
  $("undo").disabled = !info.can_undo;
  $("redo").disabled = !info.can_redo;
  document.querySelectorAll(".f").forEach((el) => el.remove());
  fields.forEach(placeField);
  refreshTools();
}

function placeField(f) {
  const [w, h] = info.sizes[f.page - 1];
  const [left, top, right, bottom] = f.display_rect;
  const el = document.createElement("div");
  const isFilled = filled(f);
  el.className = `f ${f.kind}` + (isFilled ? " filled" : "");
  el.dataset.id = f.id;
  el.classList.toggle("locked", locked(f));
  el.tabIndex = -1;
  if (applicantPreview && trial[f.id]) el.textContent = trial[f.id];
  const button = document.createElement("button");
  button.type = "button";
  button.className = "field-target";
  button.disabled = locked(f);
  el.append(button);
  nameOverlay(el, f);
  Object.assign(el.style, {
    left: pct(left, w),
    top: pct(top, h),
    width: pct(right - left, w),
    height: pct(bottom - top, h),
  });
  button.onclick = (e) => {
    e.stopPropagation();
    selectField(f, button);
  };
  pageEl(f.page).appendChild(el);
}

function setupObserver() {
  loadVisiblePreviews?.();
  if (pageObserver) {
    pageObserver.disconnect();
    pageObserver = null;
  }
  if (!info || !info.loaded || info.pages <= 1 || typeof IntersectionObserver === "undefined") return;
  const ratios = new Map();
  pageObserver = new IntersectionObserver(
    (entries) => {
      for (const en of entries) ratios.set(Number(en.target.dataset.p), en.intersectionRatio);
      let bestP = currentPage,
        bestR = -1;
      for (const [p, r] of ratios.entries()) {
        if (r > bestR) {
          bestR = r;
          bestP = p;
        }
      }
      if (bestR > 0) updateActivePage(bestP);
    },
    { threshold: [0, 0.25, 0.5, 0.75, 1] },
  );
  document.querySelectorAll(".page-wrap").forEach((w) => pageObserver.observe(w));
}

// Queue one source page at a time so navigation and edits can run between reads.
let analysisJob;
const analysisMeter = document.createElement("label");
const analysisCaption = document.createElement("span");
const analysisBar = document.createElement("progress");
if (!$("load-meter")) {
  analysisMeter.id = "load-meter";
  analysisCaption.id = "load-caption";
  analysisBar.id = "load-progress";
}
analysisMeter.hidden = true;
analysisCaption.setAttribute("role", "status");
analysisMeter.append(analysisCaption, analysisBar);
$("feedback").prepend(analysisMeter);

function showAnalysis(name, done, total) {
  analysisCaption.textContent = t("ui.analyzing", { file: name }) + (total ? ` ${done} / ${total} ` : " ");
  if (total) {
    analysisBar.max = total;
    analysisBar.value = done;
  } else analysisBar.removeAttribute("value");
  analysisMeter.hidden = false;
}

async function analyzePage(doc, page) {
  const next = await api("/api/analyze-page", { doc_id: doc, page });
  if (info.doc_id !== doc || next.version !== info.version) return false;
  const known = new Set(info.fields.map(f => f.id));
  const added = next.fields.filter(f => f.page === page && !known.has(f.id));
  info.fields.push(...added);
  info.pending_pages = info.pending_pages.filter(p => p !== page);
  syncProposals();
  refreshFieldNames();
  if (pageEl(page)) added.forEach(placeField);
  refreshTools();
  return true;
}

function analyzePages(doc) {
  if (analysisJob?.doc === doc) return analysisJob.promise;
  const job = analysisJob = { doc };
  job.promise = analyzeFieldList(job).finally(() => {
    if (analysisJob === job) {
      analysisJob = null;
      if (!uploading) analysisMeter.hidden = true;
    }
  });
  return job.promise;
}

async function analyzeFieldList(job) {
  try {
    while (analysisJob === job && info.doc_id === job.doc && info.pending_pages.length) {
      showAnalysis(info.filename, info.pages - info.pending_pages.length, info.pages);
      const page = info.pending_pages.includes(currentPage) ? currentPage : info.pending_pages[0];
      await analyzePage(job.doc, page);
    }
    if (analysisJob === job && info.doc_id === job.doc) await recognizePages();
  } catch (error) {
    if (analysisJob === job && !uploading) setStatus(error.message, true);
  }
}

function stopFieldList() {
  analysisJob = null;
  analysisMeter.hidden = true;
}

const WARM_DELAY_MS = 1500;
let warmTimer = null;

function renderDocument() {
  previewObserver?.disconnect();
  thumbnailQueue = Promise.resolve();
  stopFieldList();
  closeEditor();
  scan.cancelPreload();
  // Open stays idle for the first click (FIXR35). Once the reader pauses, the
  // browser edition reads scanned pages in the background; any request pauses it.
  clearTimeout(warmTimer);
  const opened = info.doc_id;
  warmTimer = setTimeout(() => {
    if (info?.loaded && info.doc_id === opened && $("auto-ocr").checked) scan.onDocumentOpen(info);
  }, WARM_DELAY_MS);
  document.body.append($("editor"));
  stopDrawing();
  recognition = { doc: info.doc_id, seen: new Set(), labels: {}, running: false };
  $("ocr-progress").hidden = true;
  if (designDoc !== info.doc_id) {
    fieldListOpen = drawingScreen = false;
    dismissCoach();
    proposals = new Map();
    designDoc = info.doc_id;
    designDirty = false;
    applicantPreview = false;
    publication = null;
    trial = {};
    $("issuer-name").value = "";
    delete $("properties").dataset.field;
    $("manual").open = false;
    if (info.loaded && (mode === 0 || (mode === 2 && info.issued))) mode = 1;
  }
  syncProposals();
  batchPanel.sync();
  updateHeaderControls();
  const root = $("pages");
  const thumbs = $("thumbs");
  root.innerHTML = "";
  thumbs.innerHTML = "";
  if (!info || !info.loaded) {
    thumbs.hidden = true;
    setStatus("");
    return;
  }

  if (mode === 5) {
    $("batch-add-fields").hidden = !info?.loaded || info.fields.length > 0 || info.issued;
    refreshFieldNames();
    setStatus("");
    return;
  }
  if (mode === 4) {
    machineReadableReview.enter();
    setStatus(t("ui.reviewReady"));
    return;
  }
  const multi = info.pages > 1;
  thumbs.hidden = !multi;

  for (let p = 1; p <= info.pages; p++) {
    if (multi) {
      const tb = document.createElement("button");
      tb.type = "button";
      tb.className = "thumb";
      tb.dataset.p = p;
      const timg = document.createElement("img");
      timg.style.aspectRatio = info.sizes[p - 1].join(" / ");
      setPageImage(timg, thumbImgUrl(p), true);
      timg.loading = "lazy";
      const meta = document.createElement("span");
      meta.className = "thumb-meta";
      const num = document.createElement("span");
      const badge = document.createElement("span");
      badge.className = "thumb-badge";
      badge.hidden = true;
      meta.append(num, badge);
      tb.append(timg, meta);
      tb.addEventListener("click", () => scrollToPage(p));
      thumbs.appendChild(tb);
    }

    const wrap = document.createElement("div");
    wrap.className = "page-wrap";
    wrap.dataset.p = p;
    if (multi) {
      const plab = document.createElement("div");
      plab.className = "page-label";
      wrap.appendChild(plab);
    }
    const d = document.createElement("div");
    d.className = "page";
    d.dataset.p = p;
    const img = document.createElement("img");
    setPageImage(img, pageImgUrl(p), p > 1);
    img.draggable = false;
    const [pw, ph] = info.sizes[p - 1];
    img.style.aspectRatio = `${pw} / ${ph}`;
    d.appendChild(img);
    bindPlacement(d, p);
    printed.bind(d, p);
    wrap.appendChild(d);
    root.appendChild(wrap);
  }

  listFields();
  $("mp").max = info.pages;
  updateActivePage(1);
  updateThumbBadges();
  setupObserver();

  translatePages();
  setStatus("");
  showCoach();
  $("workspace").scrollTop = 0;
  window.scrollTo(0, 0);
  if (mode === 1 || mode === 2) analyzeOpeningPages(info.doc_id);
}

// After the first page is painted, offer the fields an applicant looks for first: every text page
// (about 0.1 s each, no OCR) and the first page if it is a scan (about 0.2 s, no OCR). Opening
// itself and later scan pages stay idle until they are needed (FIXR35).
async function analyzeOpeningPages(doc) {
  const wanted = info.pending_pages.filter(p => p === 1 || !info.scanned_pages.includes(p));
  try {
    for (const page of wanted) {
      if (info.doc_id !== doc || !info.pending_pages.includes(page)) continue;
      if (!await analyzePage(doc, page)) return;
    }
  } catch (error) {
    if (info.doc_id === doc) setStatus(error.message, true);
  }
}

function translatePages() {
  document.querySelectorAll(".page-wrap").forEach((wrap) => {
    const p = wrap.dataset.p;
    wrap.querySelector("img").alt = t("ui.pageN", { p });
    const label = wrap.querySelector(".page-label");
    if (label) label.textContent = t("ui.pageOf", { p, total: info.pages });
  });
  document.querySelectorAll(".thumb").forEach((btn) => {
    const p = btn.dataset.p;
    btn.setAttribute("aria-label", t("ui.go", { p }));
    btn.querySelector("img").alt = t("ui.thumb", { p });
    btn.querySelector(".thumb-meta span").textContent = t("ui.pageN", { p });
  });
  updateThumbBadges();
}

function syncScanPreload() {
  if ($("auto-ocr").checked) scan.onDocumentOpen(info);
  else scan.cancelPreload();
}

function recognizePages() {
  const job = recognition;
  if (mode === 4 || !job || !$("auto-ocr").checked || !info?.ocr_pages?.length) return;
  job.pending ??= readLabels(job).finally(() => { job.pending = null; });
  return job.pending;
}

async function readLabels(job) {
  job.running = true;
  try {
    for (const page of info.ocr_pages) {
      if (mode === 4 || recognition !== job || !$("auto-ocr").checked) break;
      if (job.seen.has(page) || !info.fields.some(f => f.page === page && !f.label)) continue;
      job.seen.add(page);
      $("ocr-progress").hidden = false;
      try {
        const result = await api("/api/ocr", { doc_id: job.doc, page });
        if (recognition !== job) break;
        Object.assign(job.labels, result.labels);
        for (const [id, label] of Object.entries(result.labels)) {
          const rule = proposals.get(id);
          if (rule && rule.name === id) rule.name = label + " (" + id + ")";
        }
        if (mode === 2 && selectedField() && !designDirty) readProperties(selectedField());
        refreshFieldNames();
      } catch (_) {
        if (recognition === job && $("auto-ocr").checked) setStatus(t("ui.ocrFailed"), true);
      }
    }
  } finally {
    job.running = false;
    if (recognition === job) $("ocr-progress").hidden = true;
  }
}

function refreshImages(onlyPage = null) {
  if (onlyPage != null) {
    const pimg = document.querySelector(`.page[data-p="${onlyPage}"] img`);
    if (pimg) setImage(pimg, pageImgUrl(onlyPage));
    const timg = document.querySelector(`#thumbs .thumb[data-p="${onlyPage}"] img`);
    if (timg) setImage(timg, thumbImgUrl(onlyPage));
  } else {
    document.querySelectorAll(".page img").forEach((img, i) => {
      setPageImage(img, pageImgUrl(i + 1), i > 0);
    });
    document.querySelectorAll("#thumbs .thumb img").forEach((img, i) => {
      setPageImage(img, thumbImgUrl(i + 1), true);
    });
  }
  for (const f of info.fields) fieldElement(f.id)?.classList.toggle("filled", filled(f));
  updateThumbBadges();
}

function post(path, body = {}) {
  return api("/api/" + path, { ...body, doc_id: info?.doc_id, version: info?.version });
}

async function action(work, deferEnter = false, deferClick = false) {
  if (busy || uploading) {
    if (deferEnter) {
      setStatus(t("ui.waitingEdit"));
      if (busy && !uploading) pendingEnter = work;
    }
    if (deferClick && busy && !uploading) pendingPaperClick = work;
    return;
  }
  busy = true;
  try {
    await work();
  } catch (e) {
    setStatus(t("ui.error", { message: e.message }), true);
  } finally {
    busy = false;
    const next = pendingEnter, click = pendingPaperClick;
    pendingEnter = pendingPaperClick = null;
    if (next) await action(next);
    if (click) await action(click);
  }
}

function entryData() {
  const value = fieldKind(editor) === "checkbox" ? ($("check-entry").checked ? "v" : "") : $("entry").value;
  return { id: editor.id, value, erase: $("erase-entry").checked, override: { ...draftStyle } };
}

function isDirty() {
  if (!editor) return printed.dirty();
  const { id, value, erase, override } = entryData();
  const saved = info.overrides[id] || {};
  return (
    value !== (info.values[id] || "") ||
    erase !== info.erase.includes(id) ||
    Object.keys(saved).length !== Object.keys(override).length ||
    Object.keys(override).some((key) => saved[key] !== override[key])
  );
}

function cancelPreview() {
  clearTimeout(previewTimer);
  draftRevision++;
  previewPending = false;
}

function clearPreview() {
  cancelPreview();
  if (previewUrl) {
    if (editor) setImage(pageEl(editor.page).querySelector("img"), pageImgUrl(editor.page));
    URL.revokeObjectURL(previewUrl);
    previewUrl = null;
  }
}

function previewDraft() {
  cancelPreview();
  if (applicantPreview || !isDirty()) {
    clearPreview();
    return;
  }
  previewTimer = setTimeout(() => {
    previewPending = true;
    renderDraft();
  }, 180);
}

async function renderDraft() {
  // One render in flight. While a scan is rendering, keep only the newest draft.
  if (previewRendering || !previewPending) return;
  previewPending = false;
  previewRendering = true;
  const revision = draftRevision,
    page = editor.page;
  try {
    const r = await request("/api/preview", {
      method: "POST",
      headers: JSON_HEADERS,
      body: JSON.stringify({ ...entryData(), doc_id: info.doc_id, version: info.version }),
    });
    if (!r.ok) throw new Error((await r.json()).error);
    const blob = await r.blob();
    if (revision !== draftRevision) return;
    const previous = previewUrl;
    previewUrl = URL.createObjectURL(blob);
    setImage(pageEl(page).querySelector("img"), previewUrl);
    if (previous) URL.revokeObjectURL(previous);
    setStatus(t("ui.preview"));
  } catch (e) {
    if (revision === draftRevision) setStatus(t("ui.previewError", { message: e.message }), true);
  } finally {
    previewRendering = false;
    if (previewPending) renderDraft();
  }
}

const ranges = ["size_delta", "dx", "dy", "ink_darkness"];

function showStyle() {
  for (const key of ranges) {
    const ink = key === "ink_darkness";
    const inferred = ink ? Math.round(100 * (1 - (editor.style.ink_gray ?? 35) / 255)) : 0;
    const n = draftStyle[key] ?? inferred;
    const output = document.querySelector(`output[for="${key}"]`);
    $(key).value = n;
    output.textContent = ink ? `${n}%` : `${n > 0 ? "+" : ""}${n} pt`;
    $(key).setAttribute("aria-valuetext", output.textContent);
  }
  const align = t(editor.kind === "gap" ? "ui.center" : "ui.left");
  $("align").options[0].textContent = t("ui.autoSetting", { setting: align });
  const font = t(editor.style.font_class === "sans" ? "ui.sans" : "ui.serif");
  $("font_class").options[0].textContent = t("ui.autoSetting", { setting: font });
  $("align").value = draftStyle.align || "";
  $("font_class").value = draftStyle.font_class || "";
}

function closeEditor(restoreFocus = false) {
  printed.close();
  if (!editor) return;
  clearPreview();
  fieldElement(editor.id)?.classList.remove("selected");
  const focus = editorReturnFocus === $("field-list") ? editorReturnFocus : fieldElement(editor.id);
  editor = null;
  $("editor").hidden = $("entry-guide").hidden = true;
  $("entry-guide").prepend($("entry-prompt"));
  amountDraft = null;
  if (restoreFocus) (focus?.querySelector("button") || focus || $("field-list")).focus({ preventScroll: true });
  editorReturnFocus = null;
}

function openEditor(f, trigger = null) {
  closeEditor();
  editor = f;
  editorReturnFocus = trigger;
  $("field-list").value = f.id;
  fieldElement(f.id)?.classList.add("selected");
  const check = fieldKind(f) === "checkbox";
  const scan = info.scanned_pages.includes(f.page);
  for (const id of ["text-label", "size-label", "align-label", "font-label"]) $(id).hidden = check;
  $("check-label").hidden = !check;
  $("ink-label").hidden = $("erase-label").hidden = !scan;
  $("editor-title").textContent = fieldName(f);
  $("entry").value = (applicantPreview ? trial[f.id] : info.values[f.id]) || "";
  $("check-entry").checked = !!(applicantPreview ? trial[f.id] : info.values[f.id]);
  $("erase-entry").checked = info.erase.includes(f.id);
  draftStyle = { ...info.overrides[f.id] };
  showStyle();
  $("editor").hidden = $("entry-guide").hidden = false;
  $("entry-error").hidden = true;
  $("entry").removeAttribute("aria-invalid");
  editorPrompt();
  pageEl(f.page).append($("editor"));
  positionEditor();
  refreshTools();
  const input = check ? $("check-entry") : $("entry");
  input.focus({ preventScroll: true });
  if (trigger === $("field-list")) $("editor").scrollIntoView({ block: "nearest" });
  if (!check) input.setSelectionRange(0, input.value.length);
}

async function commitEditor(restoreFocus = false) {
  await printed.commit();
  if (!editor) return;
  if (applicantPreview) {
    const data = entryData(),
      f = editor,
      rule = proposals.get(f.id);
    if (rule.group && data.value) {
      for (const [id, other] of proposals) if (other.group === rule.group) delete trial[id];
    }
    trial[f.id] = await formatEntry(f, data.value);
    closeEditor(restoreFocus);
    listFields(f.id);
    return;
  }
  if (isDirty()) {
    cancelPreview();
    const field = editor;
    $("editor").inert = true;
    let updated;
    try {
      const data = entryData();
      data.value = await formatEntry(field, data.value);
      updated = await post("value", data);
    } catch (error) {
      $("entry").setAttribute("aria-invalid","true");
      $("entry-error").textContent = error.message;
      $("entry-error").hidden = false;
      throw error;
    } finally {
      $("editor").inert = false;
    }

    closeEditor();
    info = updated;
    listFields(field.id);
    refreshImages();
    if (restoreFocus) fieldElement(field.id)?.focus({ preventScroll: true });
    const result = info.report.find((r) => r.field === field.id);
    setStatus(
      result?.font
        ? t("ui.appliedFont", {
            name: fieldName(field),
            font: result.font,
            fallback: result.font_exact ? "" : t("ui.fallback"),
          })
        : t("ui.applied"),
    );
  } else {
    closeEditor(restoreFocus);
  }
}

function edit(f, trigger) {
  return action(async () => {
    await commitEditor();
    openEditor(f, trigger);
  });
}

async function addField(payload) {
  await commitEditor();
  const f = await post("free", payload);
  info = await api("/api/info");
  listFields(f.id);
  if (mode === 2) {
    syncProposals();
    refreshTools();
  } else openEditor(f, fieldElement(f.id));
  setStatus(t("ui.added"));
}

function stopDrawing() {
  if (selection) {
    selection.box.remove();
    selection.page.classList.remove("drawing");
    if (selection.page.hasPointerCapture(selection.pointer)) selection.page.releasePointerCapture(selection.pointer);
    selection = null;
  }
  document.body.classList.remove("draw-mode");
  $("draw").setAttribute("aria-pressed", "false");
  if (drawingScreen) {
    drawingScreen = false;
    updateHeaderControls();
  }
}

function bindPlacement(page, number) {
  const [w, h] = info.sizes[number - 1];
  function point(e) {
    const b = page.getBoundingClientRect();
    return [
      Math.max(0, Math.min(w, ((e.clientX - b.left) * w) / b.width)),
      Math.max(0, Math.min(h, ((e.clientY - b.top) * h) / b.height)),
    ];
  }
  function bounds(e) {
    const [x, y] = point(e),
      [x0, y0] = selection.start;
    return [Math.min(x0, x), Math.min(y0, y), Math.max(x0, x), Math.max(y0, y)];
  }
  page.addEventListener("pointerdown", (e) => {
    if (
      !document.body.classList.contains("draw-mode") ||
      busy ||
      uploading ||
      selection ||
      e.button !== 0 ||
      e.target.tagName !== "IMG"
    )
      return;
    const box = document.createElement("div");
    box.className = "selection";
    page.appendChild(box);
    selection = { page, box, start: point(e), clientX: e.clientX, clientY: e.clientY, pointer: e.pointerId };
    page.classList.add("drawing");
    page.setPointerCapture(e.pointerId);
  });
  page.addEventListener("pointermove", (e) => {
    if (selection?.page !== page || selection.pointer !== e.pointerId) return;
    const [l, t, r, b] = bounds(e);
    Object.assign(selection.box.style, {
      left: pct(l, w),
      top: pct(t, h),
      width: pct(r - l, w),
      height: pct(b - t, h),
    });
  });
  page.addEventListener("pointerup", (e) => {
    if (selection?.page !== page || selection.pointer !== e.pointerId) return;
    const rect = bounds(e),
      [x, y] = selection.start;
    const drag = Math.hypot(e.clientX - selection.clientX, e.clientY - selection.clientY) >= 4;
    stopDrawing();
    action(() => addField(drag ? { page: number, rect } : { page: number, x, y }));
  });
  page.addEventListener("pointercancel", stopDrawing);
  page.addEventListener("lostpointercapture", () => {
    if (selection?.page === page) stopDrawing();
  });
}

function stepHistory(redo) {
  return action(async () => {
    const id = editor?.id || $("field-list").value;
    if (redo && isDirty()) {
      setStatus(t("ui.finishDraft"));
      return;
    }
    await commitEditor();
    if (!(redo ? info.can_redo : info.can_undo)) return;
    info = await post(redo ? "redo" : "undo");
    listFields(id);
    refreshImages();
    (fieldElement(id) || $("field-list")).focus({ preventScroll: true });
    setStatus(redo ? t("ui.redone") : t("ui.undone"));
  });
}

async function uploadFile(file) {
  if (!file || uploading || busy) return;
  showStartError("");

  const maxBytes = (info && info.max_upload_bytes) || 100 * 1024 * 1024;
  if (file.size === 0) {
    const msg = t("err.empty");
    setStatus(t("ui.error", { message: msg }), true);
    if (!info || !info.loaded) showStartError(msg);
    return;
  }
  if (file.size > maxBytes) {
    const mb = Math.max(1, Math.round(maxBytes / (1024 * 1024)));
    const msg = t("err.large", { mb });
    setStatus(t("ui.error", { message: msg }), true);
    if (!info || !info.loaded) showStartError(msg);
    return;
  }
  const hasPdfType = file.type === "application/pdf";
  const hasPdfExt = (file.name || "").toLowerCase().endsWith(".pdf");
  if ((file.type && !hasPdfType) || (!file.type && !hasPdfExt)) {
    const msg = t("ui.pdfOnly");
    setStatus(t("ui.error", { message: msg }), true);
    if (!info || !info.loaded) showStartError(msg);
    return;
  }

  uploading = true;
  $("open-pdf").disabled = true;
  $("switch-pdf").disabled = true;
  try {
    if (info?.loaded && (info.can_undo || info.can_redo || designDirty || machineReadableReview.dirty() || isDirty())) {
      // window.confirm pauses page execution, including paint and worker replies.
      const dialog = $("switch-confirm");
      dialog.returnValue = "";
      const decision = new Promise(resolve => dialog.addEventListener("close",
        () => resolve(dialog.returnValue === "open"), { once: true }));
      dialog.showModal();
      if (!await decision) return;
    }
    showAnalysis(file.name);
    const r = await request(`/api/upload?name=${encodeURIComponent(file.name || "document.pdf")}`, {
      method: "POST",
      headers: { "X-Token": token, "Content-Type": "application/pdf" },
      body: file,
    });
    let j = {};
    try {
      j = await r.json();
    } catch (_) {}
    if (!r.ok || j.error) throw Object.assign(new Error(j.error || t("ui.http", { status: r.status })), { code: j.code });
    info = j;
    if (![2, 4, 5].includes(mode)) mode = 1;
    showStartError("");
    renderDocument();
  } catch (e) {
    setStatus(t("ui.error", { message: e.message }), true);
    if (!info || !info.loaded) showStartError(e.message);
  } finally {
    uploading = false;
    if (!analysisJob) analysisMeter.hidden = true;
    $("open-pdf").disabled = false;
    $("switch-pdf").disabled = false;
    $("file-input").value = "";
  }
}

$("switch-continue").onclick = () => $("switch-confirm").close("open");
$("switch-cancel").onclick = () => $("switch-confirm").close();

async function download(recipe, checked = false) {
  await commitEditor();
  if (!recipe && !checked) {
    const check = await post("check");
    if (check.issues.length) {
      showCheck(check.issues);
      return;
    }
  }
  const r = await request(recipe ? "/api/recipe" : "/api/download", { headers: { "X-Token": token } });
  if (!r.ok) throw new Error((await r.json()).error);
  const url = URL.createObjectURL(await r.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = downloadFilename(info.filename) + (recipe ? ".pdfpatch.json" : "");
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
  setStatus(t("ui.downloaded", { file: a.download }));
}

// Button bindings
const pickFile = () => {
  if (!uploading) $("file-input").click();
};
$("open-pdf").addEventListener("click", (e) => {
  e.stopPropagation();
  pickFile();
});
$("switch-pdf").addEventListener("click", pickFile);
$("drop-zone").addEventListener("click", pickFile);
$("drop-zone").addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    pickFile();
  }
});
$("file-input").addEventListener("change", (e) => {
  const file = e.target.files && e.target.files[0];
  if (file) uploadFile(file);
});

$("toggle").addEventListener("click", (e) => {
  const on = document.body.classList.toggle("hide-fields");
  e.target.textContent = on ? t("ui.show") : t("ui.hide");
  e.target.setAttribute("aria-pressed", String(on));
});
$("download").addEventListener("click", () => action(() => download(false)));
$("save-recipe").addEventListener("click", () => action(() => download(true)));
$("save").addEventListener("click", () =>
  action(async () => {
    await commitEditor();
    const check = await post("check");
    if (check.issues.length) {
      showCheck(check.issues);
      return;
    }
    const r = await post("save");
    setStatus(t("ui.saved", { file: r.saved }));
  }),
);
$("load-recipe").onclick = () => $("recipe-file").click();
$("recipe-file").onchange = (e) =>
  action(async () => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    if (file.size > info.max_upload_bytes) throw new Error(t("err.largeBody"));
    let recipe;
    try {
      recipe = JSON.parse(await file.text());
    } catch (_) {
      throw new Error(t("ui.invalidRecipe"));
    }
    await commitEditor();
    info = await post("recipe", { recipe });
    listFields();
    refreshImages();
    setStatus(t("ui.recipeApplied"));
  });
$("prev-page").addEventListener("click", () => scrollToPage(currentPage - 1));
$("next-page").addEventListener("click", () => scrollToPage(currentPage + 1));
$("open-field").onclick = () => selectField(selectedField(), $("field-list"));
$("delete-field").onclick = () =>
  action(async () => {
    const id = $("field-list").value;
    info = await post("delete", { id });
    closeEditor();
    listFields();
    refreshImages();
    ($("field-list").disabled ? $("draw") : $("field-list")).focus({ preventScroll: true });
    setStatus(t("ui.deleted"));
  });
$("field-list").onchange = () =>
  action(async () => {
    const id = $("field-list").value;
    await commitEditor();
    $("field-list").value = id;
    if ($("manual").open) loadCoordinates();
    refreshTools();
  });
function loadCoordinates() {
  const f = selectedField();
  $("mp").value = f?.page || currentPage;
  if (!f) return;
  const [x, y, right, bottom] = f.display_rect;
  for (const [id, value] of Object.entries({ mx: x, my: y, mw: right - x, mh: bottom - y }))
    $(id).value = +value.toFixed(3);
}
$("manual").ontoggle = () => {
  if ($("manual").open) loadCoordinates();
};
$("resize").onclick = () =>
  action(async () => {
    const f = selectedField(),
      x = $("mx").valueAsNumber,
      y = $("my").valueAsNumber;
    if (!f || $("mp").valueAsNumber !== f.page) throw new Error(t("ui.samePage"));
    await commitEditor();
    info = await post("resize", { id: f.id, rect: [x, y, x + $("mw").valueAsNumber, y + $("mh").valueAsNumber] });
    publication = null;
    listFields(f.id);
    refreshImages();
    setStatus(t("ui.applied"));
  });
$("to-tools").onclick = () => {
  fieldListOpen = !fieldListOpen;
  updateHeaderControls();
  if (fieldListOpen) {
    analyzePages(info.doc_id);
    $("field-list").focus();
  }
  else {
    stopFieldList();
    $("advanced").querySelector("summary").focus({ preventScroll: true });
  }
  positionEditor();
};
$("manual-form").onsubmit = (e) => {
  e.preventDefault();
  const x = $("mx").valueAsNumber,
    y = $("my").valueAsNumber;
  action(() =>
    addField({ page: $("mp").valueAsNumber, rect: [x, y, x + $("mw").valueAsNumber, y + $("mh").valueAsNumber] }),
  );
};
$("draw").onclick = () => {
  const on = document.body.classList.toggle("draw-mode");
  $("draw").setAttribute("aria-pressed", String(on));
  setStatus(on ? t("ui.drawHint") : t("ui.drawEnd"));
};
$("undo").onclick = () => stepHistory(false);
$("redo").onclick = () => stepHistory(true);
$("cancel").onclick = () => {
  closeEditor(true);
  setStatus(t("ui.canceled"));
};
$("reset-style").onclick = () => {
  draftStyle = {};
  showStyle();
  previewDraft();
};
function draftInput(e) {
  $("entry-error").hidden = true;
  $("entry").removeAttribute("aria-invalid");
  if (editor && e.target === $("entry") && fieldKind(editor) === "rrn") {
    const match = /^(\d{6})[- ]?([\d*•●]{1,7})$/.exec(e.target.value);
    if (match) e.target.value = match[1] + "-" + "*".repeat(match[2].length);
  }
  if (e.target === $("entry") && amountDraft !== null) {
    amountDraft = null;
    $("amount").setAttribute("aria-pressed", "false");
  }
  const key = e.target.id;
  if ([...ranges, "align", "font_class"].includes(key)) {
    const value = ranges.includes(key) ? e.target.valueAsNumber : e.target.value;
    if (value || key === "ink_darkness") draftStyle[key] = value;
    else delete draftStyle[key];
    showStyle();
    positionEditor();
  }
  previewDraft();
}
$("editor").oninput = $("dialog-style").oninput = draftInput;
$("editor").onsubmit = (e) => {
  e.preventDefault();
  action(() => commitEditor(true));
};

function moveEditor(offset, tab = false) {
  const fields = orderedRows()
    .flat()
    .filter((f) => !locked(f));
  const index = fields.findIndex((f) => f.id === editor.id);
  const next = fields[index + offset];
  return action(async () => {
    try {
      await commitEditor();
    } catch (error) {
      if (tab) $("apply-entry").focus();
      throw error;
    }
    if (next) {
      openEditor(next, fieldElement(next.id));
      if (offset) fieldElement(next.id)?.scrollIntoView({ block: "nearest" });
    } else {
      ($("tools").hidden ? $("download") : $("field-list")).focus({ preventScroll: true });
    }
  });
}

document.addEventListener("keydown", (e) => {
  if ($("dialog").open || ![1, 2].includes(mode) || !info?.loaded || busy || uploading || e.isComposing || e.keyCode === 229)
    return;
  if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === "z") {
    if (e.target.matches("input, textarea, select")) return;
    e.preventDefault();
    if (!e.repeat) stepHistory(e.shiftKey);
  } else if (e.key === "Escape") {
    e.preventDefault();
    stopDrawing();
    closeEditor(true);
    setStatus(t("ui.canceled"));
  } else if (editor && e.key === "Tab" && [$("entry"), $("check-entry")].includes(e.target)) {
    e.preventDefault();
    moveEditor(e.shiftKey ? -1 : 1, true);
  } else if (editor && e.key === "ArrowDown" && e.target === $("entry") && !applicantPreview) {
    e.preventDefault();
    $("style-btn").click();
  } else if (editor && $("editor").contains(e.target) && e.target.tagName !== "BUTTON" && e.key === "Enter") {
    e.preventDefault();
    moveEditor(e.shiftKey ? 0 : 1);
  }
});

// Window-wide drag & drop (both start page and switching documents)
function hasFiles(e) {
  return !!(e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files"));
}
window.addEventListener("dragenter", (e) => {
  if (!hasFiles(e) || (mode === 5 && batchPanel.acceptsRoster())) return;
  e.preventDefault();
  dragDepth++;
  $("drop-zone").classList.add("dragover");
  $("drop-overlay-sub").textContent = info && info.loaded ? t("ui.dropSwitch") : t("ui.dropLocal");
  $("drop-overlay").hidden = false;
});
window.addEventListener("dragover", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = "copy";
});
window.addEventListener("dragleave", (e) => {
  if (!hasFiles(e)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) {
    $("drop-zone").classList.remove("dragover");
    $("drop-overlay").hidden = true;
  }
});
function dropFile(file) {
  if (file && mode === 5 && batchPanel.acceptsRoster()) return batchPanel.drop(file);
  if (file && mode === 3) return action(() => loadSubmission(file));
  if (file) return uploadFile(file);
}
window.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  $("drop-zone").classList.remove("dragover");
  $("drop-overlay").hidden = true;
  dropFile(e.dataTransfer.files && e.dataTransfer.files[0]);
});

function translate() {
  document.documentElement.lang = lang;
  for (const option of languageOptions)
    option.setAttribute("aria-pressed", String(option.value === lang));
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  for (const attr of ["aria-label", "title", "alt"]) {
    document.querySelectorAll("[data-i18n-" + attr + "]").forEach((el) => {
      el.setAttribute(attr, t(el.getAttribute("data-i18n-" + attr)));
    });
  }
  $("toggle").textContent = t(document.body.classList.contains("hide-fields") ? "ui.show" : "ui.hide");
  updateHeaderControls();
  if (info?.loaded) {
    translatePages();
    refreshFieldNames();
    if (editor) showStyle();
  }
  translateExtra();
  if (mode === 5) batchPanel.translate();
  if (mode === 4) machineReadableReview.enter();
  else if (info) setStatus("");
  else setStatus(t("ui.loading"));
}

function changeLanguage(value) {
  const x = window.scrollX,
    y = window.scrollY,
    workspace = $("workspace").scrollTop,
    sidebar = $("tools").scrollTop,
    dialog = $("dialog").scrollTop;
  lang = value;
  remember("pdf-patch.lang", lang);
  translate();
  document.dispatchEvent(new Event("pdf-patch-language"));
  const restore = () => {
    window.scrollTo(x, y);
    $("workspace").scrollTop = workspace;
    $("tools").scrollTop = sidebar;
    $("dialog").scrollTop = dialog;
  };
  restore();
  requestAnimationFrame(restore);
}
const languagePicker = $("language-picker");
const languageOptions = [...languagePicker.querySelectorAll("button")];
for (const option of languageOptions) {
  option.onclick = () => {
    changeLanguage(option.value);
    $("dialog").close();
  };
}
languagePicker.onkeydown = (e) => {
  if (["ArrowDown", "ArrowUp"].includes(e.key)) {
    e.preventDefault();
    const current = languageOptions.indexOf(document.activeElement);
    const next = Math.max(0, Math.min(languageOptions.length - 1, current + (e.key === "ArrowDown" ? 1 : -1)));
    languageOptions[next].focus({ preventScroll: true });
  }
};

const advanced = $("advanced");
$("edit-page").onclick = () => action(() => printed.editPage(currentPage));
advanced.addEventListener("click", e => {
  if (e.target.closest("button")) advanced.open = false;
});
advanced.onkeydown = e => {
  if (e.key === "Escape" && advanced.open) {
    e.preventDefault();
    e.stopPropagation();
    advanced.open = false;
    advanced.querySelector("summary").focus();
  }
};
document.addEventListener("pointerdown", e => {
  if (!advanced.contains(e.target)) advanced.open = false;
});
advanced.onfocusout = e => {
  if (e.relatedTarget && !advanced.contains(e.relatedTarget)) advanced.open = false;
};

window.addEventListener("resize", positionEditor);
const launchUrl = new URL(location.href);
if (launchUrl.searchParams.get("ocr") === "1") {
  remember("pdf-patch.auto-ocr", "on");
  launchUrl.searchParams.delete("ocr");
  history.replaceState(null, "", launchUrl);
} else {
  $("auto-ocr").checked = preference("pdf-patch.auto-ocr", "on") !== "off";
}
$("auto-ocr").onchange = (e) => {
  remember("pdf-patch.auto-ocr", e.target.checked ? "on" : "off");
  if (!info?.loaded) return;
  syncScanPreload();
  if (e.target.checked) analyzePages(info.doc_id);
  refreshFieldNames();
  $("ocr-progress").hidden = !e.target.checked || !recognition.running;
};
const batchPanel = createBatch({
  t, post, request, uploadBytes, action, setStep, saveBlob, fieldName, setStatus,
  info: () => info, headers: JSON_HEADERS, recognizePages: () => analyzePages(info.doc_id), open: () => $("file-input").click(),
  stamp: () => $("mark").click(),
});
export const machineReadableReview = createReview({
  t, post, setImage, setStatus, action, saveBlob, token: encToken,
  info: () => info, available: () => mode === 4 && !modal && !busy && !uploading,
  sample: () => sample("review"),
  async download(path, body) {
    const response = await request(path, body === undefined ? { headers: { "X-Token": token } } : {
      method: "POST", headers: JSON_HEADERS, body: JSON.stringify({ ...body, doc_id: info.doc_id, version: info.version }),
    });
    if (!response.ok) throw new Error((await response.json()).error);
    return response.blob();
  },
});
function selectedField() {
  return info?.fields.find((f) => f.id === $("field-list").value);
}

function suggestKind(f) {
  const name = f.label || recognition?.labels[f.id] || f.context;
  if (f.kind === "checkbox") return "checkbox";
  if (/주민.*번호|resident.*id/i.test(name)) return "rrn";
  if (/생년월일|신청일|작성일|날짜|일자|date/i.test(name)) return "date";
  if (/금액|수량|합계|amount|quantity|^[원년월일]$/i.test(name)) return "number";
  return "text";
}

function fieldKind(f) {
  return (applicantPreview && proposals.get(f.id)?.kind) || f.rule?.kind || suggestKind(f);
}

function syncProposals() {
  const used = new Set(Array.from(proposals.values(), (p) => p.name));
  for (const f of info?.fields || []) {
    if (proposals.has(f.id)) continue;
    const label = f.label || recognition?.labels[f.id] || f.context || f.id;
    let name = label,
      n = 2;
    while (used.has(name)) name = label + " " + n++;
    used.add(name);
    proposals.set(f.id, {
      id: f.id,
      name,
      kind: suggestKind(f),
      required: false,
      role: "applicant",
      group: "",
      accepted: null, // Unreviewed suggestions can be tried before choosing what to publish.
    });
  }
}

function locked(f) {
  const rule = proposals.get(f.id);
  return info.can_resume || f.locked ||
    (applicantPreview && (rule?.role !== "applicant" || (applicantPreview === "rules" && !rule.accepted)));
}

function filled(f) {
  if (mode === 2) return applicantPreview && !!trial[f.id];
  return !!info.values[f.id]?.trim() || info.marked.includes(f.id) ||
    (info.prefilled.includes(f.id) && !info.erase.includes(f.id));
}

function fieldProgress() {
  const required = info.fields.filter(
    (f) => !locked(f) && (applicantPreview ? proposals.get(f.id)?.required : f.rule?.required),
  );
  const editable = info.fields.filter(f => !f.locked && (!applicantPreview || !locked(f)));
  if (!required.length) return t("ui.filledProgress", {done: editable.filter(filled).length, total: editable.length});
  return t("ui.progress", {
    done: required.filter(filled).length,
    total: required.length,
    count: info.fields.filter(filled).length,
  });
}

function setStep(id, step) {
  Array.from($(id).children).forEach((item, n) => {
    if (n === step) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
}

function refreshTools() {
  if (!info?.loaded) return;
  syncProposals();
  const design = mode === 2 && !applicantPreview;
  const f = selectedField(),
    canEdit = !!f && !locked(f);
  $("fill-summary").hidden = design;
  $("issuer").hidden = mode !== 2;
  $("properties").hidden = !design || !f || info.issued;
  const accepted = info.fields.some(f => {
    const rule = proposals.get(f.id);
    return rule?.accepted && rule.role === "applicant";
  });
  $("accept").disabled = info.issued || !info.fields.length;
  $("applicant").disabled = info.issued || !info.fields.length;
  $("publish").disabled = info.issued || !accepted;
  $("publish").title = !accepted ? t("ui.noAccepted") : "";
  $("issuer-name").disabled = info.issued;
  $("design-empty").hidden = !design || info.fields.length > 0;
  $("design-issued").hidden = !design || !info.issued;
  $("delete-field").hidden = $("manual").hidden = $("draw").hidden = info.issued || applicantPreview;
  $("delete-field").disabled = !f;
  $("open-field").disabled = !f || (!canEdit && !design);
  $("field-list").disabled = !info.fields.length;
  $("review").hidden = $("compare").hidden = applicantPreview;
  $("mark").hidden = $("personal").hidden = $("style-btn").hidden = mode !== 1;
  $("mark").disabled = !info.fields.some(f => !locked(f));
  $("style-btn").disabled = !canEdit;
  $("undo").hidden = $("redo").hidden = applicantPreview;
  $("today").hidden = !canEdit || design || !(fieldKind(f) === "date" || /^[년월일]$/.test(f.label));
  $("amount").hidden = !canEdit || design || !/금액|합계|총액|원|amount/i.test(f.label + f.context);
  $("amount").disabled = !!f?.rule && f.rule.kind === "number";
  $("amount").title = $("amount").disabled ? t("ui.numericRule") : "";
  $("amount").setAttribute("aria-pressed", String(!!amountDraft));
  $("progress").textContent = !info.fields.length ? t("ui.noBlanks") : fieldProgress();
  $("applicant").textContent = t(applicantPreview ? "ui.backRules" : "ui.applicantPreview");
  for (const id of ["accept", "publish", "issuer-name"]) {
    const el = $(id);
    (el.closest("label") || el).hidden = !design;
  }
  $("template-download").hidden = $("issued-download").hidden = !publication || !design;
  $("suggestions").textContent = t("ui.acceptCount", {
    done: info.fields.filter((f) => proposals.get(f.id)?.accepted).length,
    total: info.fields.length,
  });
  setStep("design-steps", applicantPreview ? 4 : publication ? 3 : designDirty ? 2 : 1);
  $("resize").disabled = !f;
  if (design && f && $("properties").dataset.field !== f.id) readProperties(f);
}

function readProperties(f) {
  const r = proposals.get(f.id);
  $("properties").dataset.field = f.id;
  $("rule-name").value = r.name;
  $("rule-kind").value = r.kind;
  $("role").value = r.role;
  $("group").value = r.group;
  $("required").checked = r.required;
  $("accepted").checked = r.accepted;
  $("group").disabled = r.kind !== "checkbox";
}

function saveProperties() {
  const f = selectedField();
  if (!f || mode !== 2 || applicantPreview || $("properties").dataset.field !== f.id) return;
  const r = proposals.get(f.id);
  Object.assign(r, {
    name: $("rule-name").value.trim(),
    kind: $("rule-kind").value,
    role: $("role").value,
    required: $("required").checked,
    group: $("rule-kind").value === "checkbox" ? $("group").value.trim() : "",
  });
  if ($("accepted").checked !== !!r.accepted) r.accepted = $("accepted").checked;
  publication = null;
  designDirty = true;
  $("group").disabled = r.kind !== "checkbox";
  refreshTools();
}

function selectField(f, trigger) {
  if (!f) return;
  if (mode === 2 && !applicantPreview) {
    $("field-list").value = f.id;
    readProperties(f);
    refreshTools();
    if (!info.issued) $("rule-name").focus();
  } else if (locked(f)) {
    setStatus(t("ui.locked"), true);
  } else {
    edit(f, trigger);
  }
}

function editorPrompt() {
  if (!editor) return;
  const kind = fieldKind(editor);
  const label = (editor.label || recognition?.labels[editor.id] || editor.context || "").replace(/\s+/g, "");
  const named = [
    [/생년월일|출생일|birth/i, "birthHint"],
    [/성명|이름|name/i, "nameHint"],
    [/이메일|전자우편|e-?mail/i, "emailHint"],
    [/주소|address/i, "addressHint"],
    [/전화|휴대|연락처|phone|mobile/i, "phoneHint"],
    [/금액|합계|총액|^원$|amount/i, "amountHint"],
  ];
  const hints = { date: "dateHint", number: "numberHint", rrn: "maskId", checkbox: "check" };
  let key = named.find(([pattern]) => pattern.test(label))?.[1];
  if (kind === "checkbox" || kind === "rrn" || (key === "amountHint" && editor.rule?.kind === "number"))
    key = hints[kind];
  else if (editor.kind === "sign") key = "signHint";
  else if (!key) key = /^[년월일]$/.test(label) ? "dateHint" : hints[kind];
  const name = editor.label || recognition?.labels[editor.id] || editor.context;
  $("entry-prompt").textContent = key
    ? t("ui." + key)
    : name
      ? t("ui.labeledHint", { label: name })
      : t("ui.textHint");
}
function positionEditor() {
  if (!editor || $("editor").hidden) return;
  const paper = pageEl(editor.page);
  if (!paper) return;
  const [w, h] = info.sizes[editor.page - 1];
  const [l, top, r, b] = editor.display_rect;
  const scale = paper.clientWidth / w;
  const box = $("editor");
  Object.assign(box.style, { left: pct(l, w), top: pct(top, h), width: pct(r - l, w), height: pct(b - top, h) });
  const size = Math.max(1, (editor.style.size_pt || 10) + (draftStyle.size_delta || 0));
  Object.assign($("entry").style, {
    fontSize: size * scale + "px",
    fontFamily:
      (draftStyle.font_class || editor.style.font_class) === "sans"
        ? '"NanumGothic", "Malgun Gothic", sans-serif'
        : '"NanumMyeongjo", "Batang", serif',
    textAlign: draftStyle.align || (editor.kind === "gap" ? "center" : "left"),
  });
  // On a tightly ruled form, move the hint to the tools panel so the next row stays readable.
  const hint = $("entry-prompt");
  box.append(hint);
  hint.classList.remove("inside");
  const hintEnd = l + hint.offsetWidth / scale,
    hintBottom = b + (hint.offsetHeight + 2) / scale;
  const crowded =
    hintBottom > h ||
    info.fields.some(
      (f) =>
        f.id !== editor.id &&
        f.page === editor.page &&
        f.display_rect[0] < hintEnd &&
        f.display_rect[2] > l &&
        f.display_rect[1] < hintBottom &&
        f.display_rect[3] > b,
    );
  if (crowded && hintEnd <= r && box.clientHeight > size * scale + 2 * hint.offsetHeight + 6)
    hint.classList.add("inside");
  else if (crowded || hintEnd > w) $("entry-guide").prepend(hint);
}

async function formatEntry(f, value) {
  if (!value.trim()) return value;
  if (fieldKind(f) === "rrn") {
    if (!/^\d{6}[- ]?[\d*•●]{7}$/.test(value)) throw new Error(t("ui.maskId"));
    return value.slice(0, 6) + "-*******";
  }
  const name = (f.label || recognition?.labels[f.id] || "") + " " + f.context;
  let kind;
  if (fieldKind(f) === "date") kind = "date";
  else if (/사업자.*번호|business.*number/i.test(name)) kind = "business";
  else if (/법인.*번호|corporate.*number/i.test(name)) kind = "corporate";
  else if (/휴대|전화|연락처|mobile|phone/i.test(name)) kind = /^01/.test(value) ? "mobile" : "phone";
  if (!kind) return value;
  return (await post("format", { kind, value })).value;
}

async function goMode(next) {
  await commitEditor();
  stopDrawing();

  if (mode !== next) {
    applicantPreview = false;
    stopFieldList();
  }
  drawingScreen = false;
  dismissCoach();
  mode = next;
  if (info?.loaded && ![4, 5].includes(mode) && pageEl(1)) {
    listFields();
    refreshImages();
  }
  updateHeaderControls();
  if (mode === 5) {
    batchPanel.sync();
    $("batch-add-fields").hidden = !info?.loaded || info.fields.length > 0 || info.issued;
    if (info?.loaded) {
      refreshFieldNames();
      analyzePages(info.doc_id);
    }
  } else if (mode === 4) machineReadableReview.enter();
  else if (info?.loaded && [1, 2].includes(mode)) {
    if (!pageEl(1)) renderDocument();
    if (mode === 2) analyzePages(info.doc_id);
  }
  showCoach();
  setStatus("");
  $("workspace").scrollTop = 0;
  window.scrollTo(0, 0);
  (mode >= 2 ? $("back-editor") : advanced.querySelector("summary")).focus({ preventScroll: true });
}

for (const el of document.querySelectorAll("[data-mode]")) el.onclick = () => action(() => goMode(+el.dataset.mode));

async function sample(kind) {
  if ((info?.can_undo || designDirty || machineReadableReview.dirty() || isDirty()) && !confirm(t("ui.confirmSwitch"))) return;
  setStatus(t("ui.loading"));
  info = await post("sample", { kind });
  if (![2, 4, 5].includes(mode)) mode = 1;
  renderDocument();
}
$("resume").onclick = () => action(async () => {
  info = await post("resume");
  renderDocument();
});
async function startDrawing() {
  await goMode(1);
  drawingScreen = true;
  updateHeaderControls();
  $("draw").click();
}
$("back-editor").onclick = () => action(() => goMode(1));
$("start-draw").onclick = $("batch-add-fields").onclick = () => action(startDrawing);
$("design-open").onclick = pickFile;
$("design-sample").onclick = () => action(() => sample("native"));
$("sample").onclick = () => action(() => sample("scan"));

const settings = ["language", "theme", "recipe"];
const titles = {
  language: "language",
  theme: "themeMenu",
  recipe: "recipe",
  style: "style",
  mark: "mark",
  profile: "personal",
  compare: "compare",
  check: "precheck",
  palette: "commands",
};
function openDialog(name) {
  modal = name;
  $("dialog-close").dataset.i18n = settings.includes(name) ? "ui.backEditor" : "ui.close";
  $("dialog-close").textContent = t($("dialog-close").dataset.i18n);
  for (const key of Object.keys(titles)) $("dialog-" + key).hidden = key !== name;
  $("dialog-status").textContent = "";
  $("dialog-title").textContent = t("ui." + titles[name]);
  if (!$("dialog").open) $("dialog").showModal();
  if (name === "palette") $("query").focus();
}
for (const name of settings) $(name).onclick = () => {
  openDialog(name);
  if (name === "language") languageOptions.find(option => option.value === lang)?.focus();
};
$("dialog-close").onclick = () => {
  const backToEditor = settings.includes(modal) && mode >= 2;
  $("dialog").close();
  if (backToEditor) action(() => goMode(1));
};
$("dialog").addEventListener("close", () => {
  if ($("dialog").open) return;
  const restoreEntry = settings.includes(modal);
  modal = "";
  if (restoreEntry) {
    const entry = editor ? $(fieldKind(editor) === "checkbox" ? "check-entry" : "entry")
      : document.querySelector(".printed-entry");
    (entry || advanced.querySelector("summary")).focus({ preventScroll: true });
  }
  matches = {};
  $("matches").replaceChildren();
  $("profile-value").value = "";
  $("consent").checked = false;
  sealId = null;
  placement = null;
  $("placement").hidden = true;
  $("placement-art").removeAttribute("src");
  $("placement-page").removeAttribute("src");
  $("seal-file").value = "";
  $("seal-image").removeAttribute("src");
  $("seal-image").hidden = true;
  resetPen();
});

function ensureEditor() {
  const f = selectedField();
  if (!f || locked(f)) throw new Error(t("ui.locked"));
  if (!editor || editor.id !== f.id) openEditor(f);
  return f;
}
$("style-btn").onclick = () =>
  action(() => {
    ensureEditor();
    openDialog("style");
    $("dx").disabled = $("dy").disabled = info.issued;
  });
$("apply-style").onclick = () =>
  action(async () => {
    await commitEditor();
    $("dialog").close();
  });
$("today").onclick = () =>
  action(async () => {
    const f = ensureEditor();
    const date = (await post("format", { kind: "date", value: "오늘" })).value;
    const parts = date.match(/\d+/g);
    $("entry").value = { 년: parts[0], 월: parts[1], 일: parts[2] }[f.label] || date;
    previewDraft();
  });
$("amount").onclick = () =>
  action(async () => {
    ensureEditor();
    if (amountDraft !== null) {
      $("entry").value = amountDraft;
      amountDraft = null;
    } else {
      const original = $("entry").value;
      const words = (await post("format", { kind: "amount", value: original })).value;
      amountDraft = original;
      $("entry").value = words;
    }
    refreshTools();
    previewDraft();
  });

async function precheck() {
  await commitEditor();
  showCheck((await post("check")).issues);
}
function showCheck(issues) {
  activeCheck = issues;
  openDialog("check");
  renderCheck();
}
function renderCheck() {
  $("check-summary").textContent = t(activeCheck.length ? "ui.checkIssues" : "ui.checkReady", {
    count: activeCheck.length,
  });
  $("check-download").textContent = t(activeCheck.length ? "ui.downloadDraft" : "ui.download");
  $("check-download").disabled = !info.can_download;
  $("check-items").replaceChildren();
  for (const issue of activeCheck) {
    const f = info.fields.find((f) => f.id === issue.id);
    if (!f) {
      const line = document.createElement("p");
      line.textContent = codeText(issue.code);
      $("check-items").append(line);
      continue;
    }
    const b = document.createElement("button");
    b.textContent = fieldName(f) + " · " + codeText(issue.code);
    b.onclick = () => {
      $("dialog").close();
      openEditor(f);
      fieldElement(f.id).scrollIntoView({ block: "center" });
    };
    $("check-items").append(b);
  }
}
$("review").onclick = () => action(precheck);
$("check-download").onclick = () => action(() => download(false, true));
$("compare").onclick = () =>
  action(async () => {
    const page = editor?.page || selectedField()?.page || currentPage;
    await commitEditor();
    setImage($("after"), pageImgUrl(page));
    setImage($("before"), pageImgUrl(page) + "&original=1");
    openDialog("compare");
  });
$("wipe").oninput = () => {
  $("before").style.clipPath = `inset(0 ${100 - +$("wipe").value}% 0 0)`;
};

$("properties").oninput = saveProperties;
$("properties").onsubmit = (e) => {
  e.preventDefault();
  saveProperties();
  refreshFieldNames();
  setStatus(t("ui.applied"));
};
$("accept").onclick = () => {
  for (const r of proposals.values()) r.accepted = true;
  if (selectedField()) readProperties(selectedField());
  designDirty = true;
  publication = null;
  refreshTools();
};
$("applicant").onclick = () =>
  action(async () => {
    if (applicantPreview) {
      closeEditor();
      applicantPreview = false;
    } else {
      await commitEditor();
      const reviewed = info.fields.some(f => proposals.get(f.id).accepted !== null);
      applicantPreview = reviewed ? "rules" : "suggestions";
    }
    trial = {};
    listFields();
    updateHeaderControls();
    if (applicantPreview) {
      const f = orderedRows()
        .flat()
        .find((f) => !locked(f));
      if (f) openEditor(f);
      else setStatus(t("ui.noAccepted"), true);
    }
  });
$("publish").onclick = () =>
  action(async () => {
    const fields = info.fields.map((f) => proposals.get(f.id)).filter((r) => r.accepted);
    publication = await post("publish", { issuer: $("issuer-name").value, fields });
    refreshTools();
    setStatus(t("ui.published"));
  });
$("issuer-name").oninput = () => {
  publication = null;
  designDirty = true;
  refreshTools();
};

function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob),
    a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
function saveJson(data, name) {
  saveBlob(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), name);
}
$("issued-download").onclick = () =>
  action(async () => {
    const r = await request("/api/published?id=" + publication.publication, { headers: { "X-Token": token } });
    if (!r.ok) throw new Error((await r.json()).error);
    saveBlob(await r.blob(), info.filename.replace(/\.pdf$/i, ".issued.pdf"));
  });
$("template-download").onclick = () => saveJson(publication.template, "template.json");

async function uploadBytes(path, file, type) {
  const r = await request(path, { method: "POST", headers: { "X-Token": token, "Content-Type": type }, body: file });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || t("err.request"));
  return data;
}
let placement = null,
  placementDrag = null;
const clamp = (value, min, max) => Math.max(min, Math.min(value, max));

$("mark").onclick = () =>
  action(async () => {
    await commitEditor();
    const fields = orderedRows()
      .flat()
      .filter((f) => !locked(f));
    const selected = selectedField();
    const signs = fields.filter((f) => f.kind === "sign" || /서명|날인|\(인\)|signature/i.test(f.label));
    const target =
      signs.find((f) => f === selected) ||
      signs.find((f) => f.page === currentPage) ||
      signs[0] ||
      fields.find((f) => f === selected) ||
      fields[0];
    if (!target) return;
    $("mark-target").replaceChildren(
      ...fields.map((f) => new Option(t("ui.fieldOption", { name: fieldName(f), id: f.id }), f.id)),
    );
    $("mark-target").value = target.id;
    openDialog("mark");
    $("place-seal").disabled = true;
    resetPen();
  });

function renderPlacement() {
  const {
    view: [x, y, w, h],
    rect: [l, top, r, b],
  } = placement;
  Object.assign($("placement-box").style, {
    left: pct(l - x, w),
    top: pct(top - y, h),
    width: pct(r - l, w),
    height: pct(b - top, h),
  });
}

function startPlacement(src, ratio, payload) {
  const f = info.fields.find((f) => f.id === $("mark-target").value);
  const [w, h] = info.sizes[f.page - 1],
    [l, top, r, b] = f.display_rect;
  const limit = info.issued ? f.display_rect : [0, 0, w, h];
  const marker = f.display_marker;
  const [ml, mt, mr, mb] = marker || f.display_rect;
  const cx = (ml + mr) / 2,
    cy = (mt + mb) / 2;
  const line = marker ? mb - mt : f.style.size_pt || Math.min(b - top, 14);
  // A real seal is pressed over "(인)" at about twice the text height; a signature runs a little smaller.
  const factor = payload && payload.seal_id ? 2.0 : 1.6;
  const height = Math.min(factor * line, limit[3] - limit[1], (limit[2] - limit[0]) / ratio, (r - l) / ratio);
  const width = height * ratio;
  const left = clamp(cx - width / 2, limit[0], limit[2] - width);
  const y = clamp(cy - height / 2, limit[1], limit[3] - height);
  // Keep the entire field and printed marker visible at a readable zoom.
  const x0 = Math.max(0, Math.min(l, ml) - 30),
    y0 = Math.max(0, Math.min(top, mt) - 32);
  const x1 = Math.min(w, Math.max(r, mr) + 30),
    y1 = Math.min(h, Math.max(b, mb) + 32);
  const view = [x0, y0, x1 - x0, y1 - y0];
  placement = {
    f,
    src,
    ratio,
    payload,
    view,
    rect: [left, y, left + width, y + height],
    limit: [Math.max(x0, limit[0]), Math.max(y0, limit[1]), Math.min(x1, limit[2]), Math.min(y1, limit[3])],
  };
  $("placement").hidden = false;
  $("placement-art").src = src;
  setImage($("placement-page"), pageImgUrl(f.page) + (mode === 5 ? "&original=1" : ""));
  $("placement-view").style.aspectRatio = view[2] + "/" + view[3];
  Object.assign($("placement-page").style, {
    width: pct(w, view[2]),
    height: pct(h, view[3]),
    left: pct(-x0, view[2]),
    top: pct(-y0, view[3]),
  });
  renderPlacement();
  $("placement").scrollIntoView({ block: "nearest" });
}
$("mark-target").onchange = () => {
  if (placement) startPlacement(placement.src, placement.ratio, placement.payload);
};

function changePlacement(rect, dx, dy, resize) {
  const [l, top, r, b] = rect,
    [x0, y0, x1, y1] = placement.limit;
  const width = r - l,
    height = b - top;
  if (resize) {
    const maxWidth = Math.min(x1 - l, (y1 - top) * placement.ratio);
    const newWidth = clamp(
      width + (Math.abs(dx) >= Math.abs(dy) ? dx : dy * placement.ratio),
      Math.min(3, maxWidth),
      maxWidth,
    );
    placement.rect = [l, top, l + newWidth, top + newWidth / placement.ratio];
  } else {
    const x = clamp(l + dx, x0, x1 - width),
      y = clamp(top + dy, y0, y1 - height);
    placement.rect = [x, y, x + width, y + height];
  }
  renderPlacement();
}
const placementBox = $("placement-box");
placementBox.onpointerdown = (e) => {
  if (e.button !== 0 || placementDrag) return;
  placementDrag = {
    pointer: e.pointerId,
    x: e.clientX,
    y: e.clientY,
    rect: [...placement.rect],
    resize: e.target === $("placement-size"),
  };
  placementBox.setPointerCapture(e.pointerId);
  e.preventDefault();
};
placementBox.onpointermove = (e) => {
  if (placementDrag?.pointer !== e.pointerId) return;
  const scale = placement.view[2] / $("placement-view").clientWidth;
  changePlacement(
    placementDrag.rect,
    (e.clientX - placementDrag.x) * scale,
    (e.clientY - placementDrag.y) * scale,
    placementDrag.resize,
  );
};
placementBox.onlostpointercapture = () => {
  placementDrag = null;
};
placementBox.onkeydown = (e) => {
  const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (!delta) return;
  e.preventDefault();
  changePlacement(placement.rect, ...delta, e.target === $("placement-size"));
};

function previewSeal() {
  const img = $("seal-image");
  startPlacement(img.src, img.naturalWidth / img.naturalHeight, { seal_id: sealId });
}
$("seal-file").onchange = (e) =>
  action(async () => {
    const file = e.target.files[0];
    sealId = null;
    placement = null;
    $("placement").hidden = $("place-seal").disabled = $("seal-image").hidden = true;
    if (!file) return;
    if (file.size > 8 * 1024 * 1024) throw new Error(t("err.large", { mb: 8 }));
    const result = await uploadBytes("/api/seal?doc=" + info.doc_id, file, file.type);
    if (modal !== "mark") return;
    sealId = result.id;
    $("seal-image").src = "data:image/png;base64," + result.png;
    await $("seal-image").decode();
    if (modal !== "mark") return;
    $("place-seal").disabled = false;
    previewSeal();
  });
$("place-seal").onclick = previewSeal;
$("confirm-mark").onclick = () =>
  action(async () => {
    const { f, rect, payload } = placement;
    if (mode === 5) {
      await batchPanel.setMark({ id: f.id, display_rect: rect, ...payload });
      $("dialog").close();
      return;
    }
    info = await post("stamp", { id: f.id, display_rect: rect, ...payload });
    $("dialog").close();
    listFields(f.id);
    refreshImages(f.page);
    fieldElement(f.id)?.scrollIntoView({ block: "nearest" });
    setStatus(t("ui.applied"));
  });

const canvas = $("signature");
let strokes = [],
  pen = null,
  keyPoint = [44, 100],
  keyDraw = false;
function drawStrokes(ctx) {
  // Same cubic control points and two-unit pen width as stamp.signature_path.
  const points = [];
  for (const line of strokes) {
    ctx.beginPath();
    ctx.moveTo(...line[0]);
    points.push(line[0]);
    for (let i = 1; i < line.length; i++) {
      const a = line[i - 1],
        b = line[i],
        prev = line[Math.max(0, i - 2)],
        next = line[Math.min(line.length - 1, i + 1)];
      const c = a.map((v, j) => v + (b[j] - prev[j]) / 6),
        d = b.map((v, j) => v - (next[j] - a[j]) / 6);
      ctx.bezierCurveTo(...c, ...d, ...b);
      points.push(c, d, b);
    }
    if (line.length === 1) ctx.lineTo(line[0][0] + 0.01, line[0][1] + 0.01);
    ctx.stroke();
  }
  return points;
}
function paintPen() {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 2;
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.strokeStyle = "#2d2926";
  drawStrokes(ctx);
  if (document.activeElement === canvas) {
    ctx.strokeStyle = "#814000";
    ctx.strokeRect(keyPoint[0] - 4, keyPoint[1] - 4, 8, 8);
  }
  $("place-pen").disabled = !strokes.length;
}
function invalidatePenPreview() {
  if (placement?.payload.strokes) {
    placement = null;
    $("placement").hidden = true;
  }
}
function resetPen() {
  invalidatePenPreview();
  strokes = [];
  pen = null;
  keyPoint = [44, 100];
  keyDraw = false;
  $("pen-feedback").textContent = "";
  paintPen();
}
function penPoint(e) {
  const r = canvas.getBoundingClientRect();
  return [
    Math.max(0, Math.min(600, ((e.clientX - r.left) * 600) / r.width)),
    Math.max(0, Math.min(200, ((e.clientY - r.top) * 200) / r.height)),
  ];
}
canvas.onpointerdown = (e) => {
  if (pen !== null || e.button !== 0) return;
  invalidatePenPreview();
  pen = e.pointerId;
  canvas.setPointerCapture(pen);
  strokes.push([penPoint(e)]);
  paintPen();
};
canvas.onpointermove = (e) => {
  if (e.pointerId === pen) {
    strokes.at(-1).push(penPoint(e));
    paintPen();
  }
};
canvas.onpointerup = canvas.onpointercancel = () => {
  pen = null;
};
canvas.onfocus = canvas.onblur = paintPen;
canvas.onkeydown = (e) => {
  const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (e.key === " ") {
    keyDraw = !keyDraw;
    if (keyDraw) strokes.push([[...keyPoint]]);
  } else if (delta) {
    const step = e.shiftKey ? 1 : 8;
    keyPoint = keyPoint.map((v, i) => Math.max(0, Math.min(i ? 200 : 600, v + delta[i] * step)));
    if (keyDraw) strokes.at(-1).push([...keyPoint]);
  } else return;
  invalidatePenPreview();
  e.preventDefault();
  $("pen-feedback").textContent = t(keyDraw ? "ui.penDown" : "ui.penUp", { x: keyPoint[0], y: keyPoint[1] });
  paintPen();
};
$("clear-pen").onclick = resetPen;
$("place-pen").onclick = () => {
  const art = document.createElement("canvas");
  const ctx = art.getContext("2d");
  const points = drawStrokes(ctx);
  const xs = points.map((p) => p[0]),
    ys = points.map((p) => p[1]);
  const x = Math.min(...xs) - 1,
    y = Math.min(...ys) - 1;
  const w = Math.max(...xs) + 1 - x,
    h = Math.max(...ys) + 1 - y;
  art.width = Math.ceil(w);
  art.height = Math.ceil(h);
  ctx.translate(-x, -y);
  ctx.lineWidth = 2;
  ctx.lineCap = ctx.lineJoin = "round";
  drawStrokes(ctx);
  startPlacement(art.toDataURL(), w / h, { strokes: structuredClone(strokes) });
};

const profileLabels = [
  "name",
  "englishName",
  "birth",
  "address",
  "postcode",
  "mobile",
  "landline",
  "email",
  "bank",
  "account",
  "holder",
  "organization",
  "position",
  "business",
];
const profileNames = [
  "성명",
  "영문성명",
  "생년월일",
  "주소",
  "우편번호",
  "휴대전화",
  "전화",
  "이메일",
  "은행",
  "계좌",
  "예금주",
  "소속",
  "직위",
  "사업자등록번호",
];
function showProfile() {
  const old = $("profile-key").value;
  $("profile-key").replaceChildren(...profileNames.map((k, i) => new Option(t("ui.profile." + profileLabels[i]), k)));
  if (old) $("profile-key").value = old;
  const selected = new Map(Array.from($("matches").querySelectorAll("input"), (i) => [i.value, i.checked]));
  $("matches").replaceChildren();
  for (const [id, value] of Object.entries(matches)) {
    const label = document.createElement("label"),
      input = document.createElement("input");
    input.type = "checkbox";
    input.value = id;
    input.checked = selected.get(id) ?? true;
    label.append(input, document.createTextNode(fieldName(info.fields.find((f) => f.id === id)) + " · " + value));
    $("matches").append(label);
  }
  if (!Object.keys(matches).length) $("matches").textContent = t("ui.noMatches");
  $("apply-profile").disabled = !Object.keys(matches).length;
}
$("personal").onclick = () =>
  action(async () => {
    await commitEditor();
    openDialog("profile");
    showProfile();
    const data = await post("profile/match");
    if (modal === "profile") {
      matches = data.matches;
      showProfile();
    }
  });
$("profile-form").onsubmit = (e) => {
  e.preventDefault();
  action(async () => {
    await post("profile/save", {
      values: { [$("profile-key").value]: $("profile-value").value },
      consent: $("consent").checked,
    });
    $("profile-value").value = "";
    $("consent").checked = false;
    matches = (await post("profile/match")).matches;
    showProfile();
    $("dialog-status").textContent = t("ui.profileSaved");
  });
};
$("apply-profile").onclick = () =>
  action(async () => {
    const ids = Array.from($("matches").querySelectorAll("input:checked"), (el) => el.value);
    info = await post("profile/apply", { ids });
    $("dialog").close();
    listFields();
    refreshImages();
    setStatus(t("ui.applied"));
  });

function codeText(code) {
  const key = "vcode." + code;
  if (Object.hasOwn(catalogs[lang], key)) return t(key);
  const labels = { required: "required_missing", missing: "required_missing" };
  if (labels[code]) return t("vcode." + labels[code]);
  const extra = { kind: "badFormat", pattern: "badFormat", max_len: "tooLong", exclusive: "exclusive" };
  return extra[code] ? t("ui." + extra[code]) : t("ui.finding", { code });
}
function renderReceipt() {
  setStep("verify-steps", receipt ? 2 : submission ? 1 : 0);
  $("verify-run").disabled = !submission || invalidReference;
  $("clear-reference").disabled = !reference && !$("reference-file").value;
  $("report-download").hidden = !receipt;
  const noPolicy = receipt?.violations.some(v => v.code === "no_policy");
  $("no-policy").hidden = !noPolicy;
  $("verdict").className = receipt?.status || "";
  $("verdict").textContent = !receipt || receipt.status === "no_policy"
    ? ""
    : receipt.ok
      ? "PASS"
      : receipt.status === "failed"
        ? "FAIL"
        : t("ui.verifyUncertain");
  $("violations").replaceChildren();
  $("field-results").replaceChildren();
  for (const v of receipt?.violations || []) {
    if (noPolicy && v.code === "no_policy") continue;
    const li = document.createElement("li"),
      message = [v.field, codeText(v.code)].filter(Boolean).join(" · ");
    if (v.page && submission.sizes[v.page - 1]) {
      const b = document.createElement("button");
      b.textContent = t("ui.pageN", { p: v.page }) + " · " + message;
      b.onclick = () => {
        $("receipt-page").value = v.page;
        renderReceiptPage();
        $("receipt-sheet").scrollIntoView({ block: "nearest" });
      };
      li.append(b);
    } else li.textContent = message;
    $("violations").append(li);
  }
  for (const field of receipt?.fields || []) {
    const li = document.createElement("li");
    const status = field.codes.length
      ? field.codes.map(codeText).join(" · ")
      : t(field.filled ? "ui.fieldPresent" : "ui.fieldEmpty");
    li.textContent = t("ui.fieldName", { page: field.page, label: field.name }) + " · " + status;
    $("field-results").append(li);
  }
  $("receipt-page-label").hidden = !submission;
  renderReceiptPage();
}
function renderReceiptPage() {
  const sheet = $("receipt-sheet");
  sheet.replaceChildren();
  if (!submission) return;
  const page = +$("receipt-page").value || 1,
    [w, h] = submission.sizes[page - 1];
  const img = document.createElement("img");
  img.alt = t("ui.pageN", { p: page });
  img.style.aspectRatio = w + "/" + h;
  setImage(img, "/api/submission-page/" + page + "?t=" + encToken + "&id=" + submission.submission);
  sheet.append(img);
  for (const r of receipt?.regions || []) {
    if (r.page !== page) continue;
    const box = document.createElement("div"),
      [x, y, right, bottom] = r.display_rect;
    box.className = "region";
    box.setAttribute("aria-hidden", "true");
    Object.assign(box.style, {
      left: pct(x, w),
      top: pct(y, h),
      width: pct(right - x, w),
      height: pct(bottom - y, h),
    });
    sheet.append(box);
  }
}
async function runVerify() {
  receipt = null;
  renderReceipt();
  if (invalidReference) throw new Error(t("ui.invalidReference"));
  setStatus(t("ui.verifying"));
  receipt = await api("/api/verify", { submission: submission.submission, reference });
  renderReceipt();
  setStatus(receipt.status === "no_policy" ? t("ui.noPolicy") : $("verdict").textContent);
}
async function loadSubmission(file) {
  examples = [];
  $("verify-examples").hidden = true;
  submission = null;
  receipt = null;
  renderReceipt();
  if (!file) return;
  if (file.size > info.max_upload_bytes)
    throw new Error(t("err.large", { mb: Math.round(info.max_upload_bytes / 1048576) }));
  submission = await uploadBytes("/api/submission?name=" + encodeURIComponent(file.name), file, "application/pdf");
  $("receipt-page").replaceChildren(...submission.sizes.map((_, i) => new Option(String(i + 1), String(i + 1))));
  await runVerify();
}
let examples = [];
function showExample(index) {
  submission = examples[index];
  receipt = submission.receipt;
  $("receipt-page").replaceChildren(...submission.sizes.map((_, i) => new Option(String(i + 1), String(i + 1))));
  for (const [i, id] of ["example-filled", "example-changed"].entries()) {
    $(id).setAttribute("aria-pressed", String(index === i));
    $(id).textContent = t(i ? "ui.changedCopy" : "ui.filledCopy") + " · " + (examples[i].receipt.ok ? "PASS" : "FAIL");
  }
  renderReceipt();
  setStatus($("verdict").textContent);
}
$("verify-sample").onclick = () => action(async () => {
  setStatus(t("ui.verifying"));
  examples = (await api("/api/verify-sample", {})).examples;
  reference = null;
  invalidReference = false;
  $("reference-file").value = $("submission-file").value = "";
  $("verify-examples").hidden = false;
  showExample(1);
});
$("example-filled").onclick = () => showExample(0);
$("example-changed").onclick = () => showExample(1);
$("design-submission").onclick = () => action(async () => {
  if ((info?.can_undo || designDirty || machineReadableReview.dirty() || isDirty()) && !confirm(t("ui.confirmSwitch"))) return;
  info = await post("design-submission", { submission: submission.submission, filename: submission.filename });
  mode = 2;
  renderDocument();
});
$("submission-file").onchange = (e) => action(() => loadSubmission(e.target.files[0]));
$("reference-file").onchange = (e) =>
  action(async () => {
    const file = e.target.files[0];
    reference = null;
    receipt = null;
    invalidReference = !!file;
    renderReceipt();
    if (!file) return;
    if (file.size > 1048576) throw new Error(t("err.largeBody"));
    const raw = await file.text();
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error();
    } catch (_) {
      throw new Error(t("ui.invalidReference"));
    }
    reference = raw;
    invalidReference = false;
    if (submission) await runVerify();
    else renderReceipt();
  });
$("clear-reference").onclick = () =>
  action(async () => {
    $("reference-file").value = "";
    reference = null;
    invalidReference = false;
    if (submission) await runVerify();
    else renderReceipt();
  });
$("receipt-page").onchange = renderReceiptPage;
$("verify-run").onclick = () => action(runVerify);
$("report-download").onclick = () => saveJson(receipt, "verification.json");

const osTheme = matchMedia("(prefers-color-scheme: dark)");
let themeChoice = preference("pdf-patch.theme", "");
function applyTheme() {
  const dark = (themeChoice || (osTheme.matches ? "dark" : "light")) === "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  for (const option of $("dialog-theme").querySelectorAll("button"))
    option.setAttribute("aria-pressed", String(option.value === themeChoice));
}
for (const option of $("dialog-theme").querySelectorAll("button")) option.onclick = () => {
  themeChoice = option.value;
  remember("pdf-patch.theme", themeChoice);
  applyTheme();
  $("dialog").close();
};
osTheme.addEventListener("change", applyTheme);
function renderCommands() {
  $("command-list").replaceChildren();
  const commands = [
    ...document.querySelectorAll("[data-mode]"),
    ...[
      "sample",
      "open-pdf",
      "switch-pdf",
      "open-field",
      "style-btn",
      "mark",
      "personal",
      "draw",
      "review",
      "compare",
      "accept",
      "applicant",
      "publish",
      "verify-run",
      "review-scan",
      "review-save",
      "report-download",
      "download",
      "undo",
      "redo",
      "theme",
    ].map($),
  ];
  const query = $("query").value.trim().toLocaleLowerCase();
  for (const command of commands) {
    if (
      (!command.getClientRects().length && !command.closest("#advanced-options")) ||
      command.hidden ||
      command.disabled ||
      !command.textContent.toLocaleLowerCase().includes(query)
    )
      continue;
    const button = document.createElement("button");
    button.textContent = command.textContent;
    button.onclick = () => {
      $("dialog").close();
      requestAnimationFrame(() => command.click());
    };
    $("command-list").append(button);
  }
}
function palette() {
  if (modal && modal !== "palette") return;
  $("query").value = "";
  openDialog("palette");
  renderCommands();
}
$("commands").onclick = palette;
$("query").oninput = renderCommands;
$("query").onkeydown = (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    $("command-list").firstElementChild?.click();
  }
};
document.addEventListener("keydown", (e) => {
  if (!$("switch-confirm").open && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    palette();
  }
});
function translateExtra() {
  editorPrompt();
  if (!$("entry-error").hidden) $("entry-error").textContent = t("ui.badFormat");

  if (modal) $("dialog-title").textContent = t("ui." + titles[modal]);
  if (modal === "palette") renderCommands();
  if (modal === "profile") showProfile();
  if (modal === "check") renderCheck();
  renderReceipt();
  positionEditor();
}
applyTheme();
if (window.pdfPatchTransport?.initialInfo) {
  info = window.pdfPatchTransport.initialInfo;
  translate();
  renderDocument();
  window.pdfPatchTransport.activate?.(dropFile);
} else {
  translate();
  api("/api/info")
    .then((j) => {
      if (j.coach_seen) {
        coachSeen = true;
        remember("pdf-patch.coach-seen", "1");
      }
      if (info?.loaded) return;
      info = j;
      renderDocument();
    })
    .catch((e) => {
      setStatus(t("ui.error", { message: e.message }), true);
      showStartError(t("ui.connection"));
      $("start-view").hidden = false;
    });
}
