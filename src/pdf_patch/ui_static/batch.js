// Roster values live in the local handler. Keep only the mapping, three previews and download Blobs here.
export function createBatch({ t, post, request, uploadBytes, action, setStep, saveBlob, fieldName,
  info, headers, open, stamp, setStatus, recognizePages }) {
  const el = id => document.getElementById("batch-" + id);
  let identity, step = 0, sheet, mapping = [], formats = [], mark = false;
  let name = "", page = 1, previews = [], examples, generation = 0, zip, summary, progress;
  const fields = () => (info()?.fields || []).filter(f => !f.locked);
  const label = f => t("ui.fieldOption", { name: fieldName(f), id: f.id });
  const config = () => ({ sheet: sheet.sheet, mapping, formats,
    name_column: name === "" ? null : Number(name), mark: mark && el("stamp").checked });

  function show(next) {
    step = next;
    setStep("batch-steps", step);
    for (let i = 0; i < 5; i++) el("step-" + i).hidden = i !== step;
    el("back").hidden = step === 0;
    el("next").hidden = step !== 2 && step !== 3;
    el("next").textContent = t(step === 3 ? "ui.batchMake" : "ui.batchPreview");
    const useMark = el("stamp").checked;
    el("next").disabled = useMark ? !mark : !mapping.some(Boolean);
    el("position").hidden = !el("stamp").checked;
    el("document").textContent = info()?.loaded ? info().filename : t("ui.batchChoose");
    el("current").disabled = !fields().length || info().can_resume;
    if (info()?.can_resume) el("document").textContent += " · " + t("ui.batchCleanForm");
  }

  function suggestFormat(index) {
    const field = fields().find(f => f.id === mapping[index]);
    if (!field) return "";
    const description = [field.rule?.name, field.label, sheet.headers[index]].join(" ");
    if (field.rule?.kind === "date" || /날짜|월일|일자|신청일|작성일|date/i.test(description)) return "date";
    if (/전화|연락처|휴대|phone|mobile/i.test(description)) return "phone";
    if (/금액|amount/i.test(description)) return "amount";
    return "";
  }

  function paintExamples() {
    if (!sheet) return;
    Array.from(el("mapping").children).forEach((row, index) => {
      const error = examples?.errors[index];
      row.lastElementChild.textContent = error ? reasonText(error) : examples?.values[index] || "—";
    });
  }

  async function example() {
    const ticket = ++generation;
    const response = await post("batch/example", config());
    if (generation === ticket) {
      examples = response;
      paintExamples();
    }
  }

  const reasonKeys = { invalid_record: "batchInvalidRecord", empty_fields: "batchNoValues", invalid_cell: "batchInvalidCell",
    column_count: "batchColumnCount", required_field: "batchRequired", invalid_format: "badFormat",
    field_skipped: "batchSkipped", fill_failed: "batchFailed" };
  const reasonText = code => t("ui." + reasonKeys[code]);

  function columns() {
    const available = fields();
    const rows = sheet.headers.map((header, index) => {
      const tr = document.createElement("tr"), title = document.createElement("th");
      title.scope = "row";
      title.textContent = header;
      tr.append(title);
      function select(key, options, value, change) {
        const cell = document.createElement("td"), input = document.createElement("select");
        input.setAttribute("aria-label", header + " · " + t(key));
        input.replaceChildren(...options);
        input.value = value;
        input.onchange = () => change(input.value);
        cell.append(input);
        tr.append(cell);
      }
      select("ui.batchField", [new Option(t("ui.batchSkip"), ""), ...available.map(f => new Option(label(f), f.id))],
        mapping[index], value => {
          if (value) {
            const previous = mapping.indexOf(value);
            if (previous >= 0 && previous !== index) { mapping[previous] = ""; formats[previous] = ""; }
          }
          mapping[index] = value;
          formats[index] = suggestFormat(index);
          examples = null;
          columns();
          el("mapping").children[index].children[1].firstElementChild.focus();
          refreshExample();
        });
      select("ui.batchFormat", ["", "date", "phone", "amount"].map((value, i) =>
        new Option(t(["ui.batchPlain", "ui.batchDate", "ui.batchPhone", "ui.batchAmount"][i]), value)),
        formats[index], value => { formats[index] = value; refreshExample(); });
      tr.append(document.createElement("td"));
      return tr;
    });
    el("mapping").replaceChildren(...rows);
    el("name").replaceChildren(new Option(t("ui.batchRowName"), ""),
      ...sheet.headers.map((h, i) => new Option(h, String(i))));
    el("name").value = name;
    const missing = available.filter(f => !mapping.includes(f.id)).map(label);
    const skipped = sheet.headers.filter((_, i) => !mapping[i]);
    el("unmatched").textContent = t("ui.batchUnmatched", {
      columns: skipped.join(", ") || "—", fields: missing.join(", ") || "—",
    });
    el("count").textContent = t("ui.batchCount", { n: sheet.count });
    el("warning").hidden = sheet.count <= 500;
    show(step);
    paintExamples();
  }

  function refreshExample() {
    example().catch(error => {
      setStatus(error.message, true);
      examples = null;
      paintExamples();
    });
  }

  async function load(file, ext) {
    if (!["csv", "xlsx", "tsv"].includes(ext)) throw Error(t("ui.batchSheetError"));
    const doc = info();
    if (file.size > doc.max_upload_bytes) throw Error(t("err.large", { mb: doc.max_upload_bytes / 1048576 }));
    await recognizePages();
    const data = await uploadBytes("/api/batch/upload?format=" + ext + "&doc=" + doc.doc_id, file,
      "application/octet-stream");
    if (info().doc_id !== doc.doc_id) return;
    sheet = data;
    mapping = [...data.mapping];
    formats = mapping.map((_, i) => suggestFormat(i));
    examples = zip = summary = null;
    name = "";
    mark = data.has_seal;
    el("stamp").checked = false;
    el("paste").value = "";
    show(2);
    columns();
    await example();
  }

  function paintPreviews() {
    el("previews").replaceChildren(...previews.map(result => {
      const figure = document.createElement("figure"), caption = document.createElement("figcaption");
      caption.textContent = t("ui.batchRow", { n: result.row });
      figure.append(caption);
      if (result.reason) {
        const error = document.createElement("p");
        error.textContent = reasonText(result.reason);
        figure.append(error);
      } else {
        const img = document.createElement("img");
        img.alt = caption.textContent + " · " + t("ui.pageN", { p: page });
        img.src = "data:image/png;base64," + result.png;
        figure.append(img);
      }
      return figure;
    }));
  }

  async function preview() {
    const options = config();
    const ticket = ++generation;
    el("next").disabled = true;
    previews = [];
    paintPreviews();
    el("page").disabled = true;
    try {
      for (let index = 0; index < Math.min(3, sheet.count); index++) {
        const result = await post("batch/preview", { ...options, index, page });
        if (ticket !== generation) return;
        previews.push(result);
        paintPreviews();
      }
      el("next").disabled = false;
    } finally {
      el("page").disabled = false;
    }
  }

  async function binary(route, payload) {
    const doc = info();
    const response = await request("/api/batch/" + route, { method: "POST", headers,
      body: JSON.stringify({ ...payload, doc_id: doc.doc_id, version: doc.version }) });
    if (!response.ok) throw Error((await response.json()).error || t("err.request"));
    return response;
  }

  function paintProgress() {
    if (!progress) return;
    el("progress").max = sheet.count;
    el("progress").value = progress.done;
    el("result").textContent = t("ui.batchProgress", { ...progress, total: sheet.count,
      failed: progress.done - progress.ok });
  }

  async function build() {
    const run = await post("batch/start", config());
    const id = { sheet: sheet.sheet, run: run.run };
    show(4);
    el("zip").disabled = el("summary").disabled = el("back").disabled = true;
    zip = summary = null;
    progress = { done: 0, ok: 0 };
    paintProgress();
    const parts = [];
    try {
      for (let index = 0; index < run.count; index++) {
        const response = await binary("next", { ...id, index });
        const chunk = await response.blob();
        if (chunk.size) parts.push(chunk);
        progress = { done: Number(response.headers.get("X-Batch-Done")), ok: Number(response.headers.get("X-Batch-Ok")) };
        paintProgress();
      }
      summary = await (await binary("summary", id)).blob();
      zip = new Blob(parts, { type: "application/zip" });
      el("zip").disabled = el("summary").disabled = false;
    } finally {
      el("back").disabled = false;
    }
  }

  function drop(file) {
    if (file) return action(() => load(file, file.name.split(".").pop().toLowerCase()));
  }

  el("open").onclick = open;
  el("current").onclick = () => show(1);
  el("file").onchange = async e => { await drop(e.target.files[0]); e.target.value = ""; };
  el("read").onclick = () => action(() => load(new Blob([el("paste").value]), "tsv"));
  el("name").onchange = e => { name = e.target.value; };
  el("stamp").onchange = () => {
    if (el("stamp").checked && !mark) stamp();
    show(step);
  };
  el("position").onclick = stamp;
  el("back").onclick = () => action(() => {
    show(step - 1);
    if (step === 2) columns();
  });
  el("page").onchange = () => {
    return action(async () => {
      page = Number(el("page").value);
      await preview();
    });
  };
  el("next").onclick = () => action(async () => {
    if (step === 3) return build();
    show(3);
    el("page").replaceChildren(...info().sizes.map((_, i) => new Option(String(i + 1), String(i + 1))));
    el("page").value = String(page);
    await preview();
  });
  el("zip").onclick = () => saveBlob(zip, "forms.zip");
  el("summary").onclick = () => saveBlob(summary, "summary.csv");

  return {
    drop, acceptsRoster: () => step === 1,
    sync() {
      const key = [info()?.doc_id, info()?.version].join("/");
      if (identity !== key) {
        identity = key;
        generation++;
        sheet = zip = summary = examples = progress = null;
        mark = el("stamp").checked = false;
        el("paste").value = el("file").value = "";
        mapping = [];
        previews = [];
        for (const id of ["previews", "mapping", "name", "unmatched"]) el(id).replaceChildren();
        page = 1;
        step = 0;
      }
      show(step);
    },
    async setMark(payload) {
      await post("batch/mark", { sheet: sheet.sheet, ...payload });
      mark = el("stamp").checked = true;
      show(step);
    },
    translate() {
      show(step);
      if (step === 2) columns();
      if (step === 3) paintPreviews();
      if (step === 4) paintProgress();
    },
  };
}
