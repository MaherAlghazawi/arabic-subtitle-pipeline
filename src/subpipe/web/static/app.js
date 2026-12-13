"use strict";

const $ = (id) => document.getElementById(id);

const PROVIDER_NAMES = {
  anthropic: { name: "Claude", note: "Anthropic" },
  openai: { name: "GPT", note: "OpenAI" },
  ollama: { name: "Ollama", note: "على جهازك، بلا إنترنت" },
};

const FLAG_LABELS = {
  low_asr_confidence: "تفريغ غير مؤكد",
  llm_uncertain: "ترجمة غير مؤكدة",
  glossary_miss: "مصطلح من المسرد مفقود",
  alignment_fallback: "توقيت تقريبي",
  timing_estimated: "توقيت مقسوم تقديريًا",
  line_too_long: "سطر طويل",
  too_many_lines: "أسطر كثيرة",
  reading_speed: "سريع القراءة",
  too_short: "قصير جدًا",
  too_long: "طويل جدًا",
  gap_too_small: "فاصل قصير",
};

const FILE_LABELS = {
  "output.ar.srt": ["الترجمة العربية", "ملف SRT جاهز لأي مشغّل أو محرر ترجمة"],
  "source.en.srt": ["النص الإنجليزي", "التفريغ الأصلي بتوقيته"],
  "review_report.md": ["تقرير المراجعة", "الأسطر المشكوك فيها أولًا، للقراءة"],
  "review_report.csv": ["تقرير المراجعة (جدول)", "يفتح في Excel"],
  "run_log.json": ["سجل التشغيل", "الأوقات والتكلفة وعدد الرموز"],
  "preview.mp4": ["المعاينة", "آخر مقطع معاينة أنشأته"],
};

const STAGE_ORDER = ["audio", "transcribe", "align", "translate", "subtitles"];

let config = null;
let job = null;
let pollTimer = null;
let clock = null;
let startedAt = 0;

/* ---------- helpers ---------- */

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) {
    if (c === null || c === undefined) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function clockText(seconds) {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function timecode(t) {
  const ms = Math.round(t * 1000);
  const h = Math.floor(ms / 3600000);
  const m = Math.floor((ms % 3600000) / 60000);
  const s = Math.floor((ms % 60000) / 1000);
  const pad = (n, w = 2) => String(n).padStart(w, "0");
  return `${h ? pad(h) + ":" : ""}${pad(m)}:${pad(s)}.${pad(ms % 1000, 3).slice(0, 1)}`;
}

const arNum = new Intl.NumberFormat("ar", { maximumFractionDigits: 1 });

async function api(path, options = {}) {
  const res = await fetch(path, options);
  let body = null;
  try {
    body = await res.json();
  } catch {
    body = null;
  }
  if (!res.ok) {
    let msg = body && body.detail;
    if (Array.isArray(msg)) msg = "بعض القيم غير صحيحة.";
    throw new Error(msg || `تعذّر الاتصال بالخادم (${res.status}).`);
  }
  return body;
}

function show(state) {
  for (const id of ["state-empty", "state-running", "state-error", "state-done"]) {
    $(id).hidden = id !== state;
  }
}

/* ---------- form setup ---------- */

function buildProviders() {
  const box = $("providers");
  const first = config.providers.find((p) => p.id === config.default_provider && p.ready)
    || config.providers.find((p) => p.ready)
    || config.providers[0];
  for (const p of config.providers) {
    const meta = PROVIDER_NAMES[p.id] || { name: p.id, note: "" };
    const input = el("input", {
      type: "radio",
      name: "provider",
      value: p.id,
      checked: p.id === first.id,
      disabled: !p.ready,
      "data-ready": p.ready ? "1" : null,
    });
    const status = p.ready
      ? el("span", { class: "ready" }, p.id === "ollama" ? "محلي" : "المفتاح موجود")
      : el("span", { class: "missing" }, p.id === "ollama" ? "غير مشغّل" : "لا يوجد مفتاح");
    const row = el(
      "label",
      { class: "provider" + (p.ready ? "" : " off") },
      input,
      el("span", { class: "p-name" }, meta.name, el("small", {}, meta.note)),
      status,
    );
    input.addEventListener("change", updateModelHint);
    box.append(row);
  }
  updateModelHint();
}

function currentProvider() {
  if ($("local").checked) return "ollama";
  const checked = document.querySelector('input[name="provider"]:checked');
  return checked ? checked.value : "anthropic";
}

function updateModelHint() {
  const p = config.providers.find((x) => x.id === currentProvider());
  $("model").placeholder = p ? p.model : "";
  $("model-hint").textContent = p
    ? `اتركه فارغًا لاستخدام ${p.model}.`
    : "اتركه فارغًا لاستخدام النموذج الافتراضي.";
  const radios = document.querySelectorAll('input[name="provider"]');
  radios.forEach((r) => (r.disabled = $("local").checked || !r.dataset.ready));
}

function buildWhisper() {
  const sel = $("whisper_model");
  for (const m of config.whisper_models) {
    sel.append(el("option", { value: m, selected: m === config.whisper_model }, m));
  }
  if (!config.align_available) {
    $("align").checked = false;
    $("align").disabled = true;
    $("align-hint").textContent = "غير مثبّت على هذا الخادم (pip install \".[align]\").";
  }
}

function setupDrop() {
  const drop = $("drop");
  const input = $("video");
  const showName = () => {
    const f = input.files[0];
    if (!f) return;
    $("drop-main").textContent = f.name;
    $("drop-sub").textContent = `${arNum.format(f.size / 1048576)} م.ب، اضغط لتغييره`;
    drop.classList.add("has-file");
  };
  input.addEventListener("change", showName);
  ["dragenter", "dragover"].forEach((ev) =>
    drop.addEventListener(ev, (e) => {
      e.preventDefault();
      drop.classList.add("over");
    }),
  );
  ["dragleave", "drop"].forEach((ev) =>
    drop.addEventListener(ev, () => drop.classList.remove("over")),
  );
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      showName();
    }
  });
}

function formError(text) {
  const box = $("form-error");
  box.textContent = text || "";
  box.hidden = !text;
}

/* ---------- running a job ---------- */

async function submit(e) {
  e.preventDefault();
  formError("");
  const file = $("video").files[0];
  if (!file) {
    formError("اختر فيديو أولًا.");
    $("drop").focus();
    return;
  }
  const data = new FormData();
  data.append("video", file);
  data.append("provider", currentProvider());
  data.append("model", $("model").value.trim());
  data.append("whisper_model", $("whisper_model").value);
  data.append("align", $("align").checked ? "true" : "false");
  data.append("local", $("local").checked ? "true" : "false");
  const glossary = $("glossary").files[0];
  if (glossary) data.append("glossary", glossary);

  $("run").disabled = true;
  $("run").textContent = "جارٍ الرفع…";
  try {
    job = await api("/api/jobs", { method: "POST", body: data });
  } catch (err) {
    formError(err.message);
    resetButton();
    return;
  }
  $("run").textContent = "جارٍ العمل…";
  startRunning(file.name);
  poll();
}

function resetButton() {
  $("run").disabled = false;
  $("run").textContent = "أنشئ الترجمة العربية";
}

function startRunning(name) {
  $("running-name").textContent = name;
  for (const li of $("stages").children) li.className = "";
  if (!$("align").checked) $("stages").querySelector('[data-stage="align"]').className = "skip";
  startedAt = Date.now();
  $("elapsed").textContent = "0:00";
  clearInterval(clock);
  clock = setInterval(() => {
    $("elapsed").textContent = clockText((Date.now() - startedAt) / 1000);
  }, 1000);
  show("state-running");
  // On narrow screens the results sit under the form, so bring them into view.
  if (window.matchMedia("(max-width: 900px)").matches) {
    const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    document.querySelector(".results").scrollIntoView({ behavior: smooth ? "smooth" : "auto" });
  }
}

function markStages(stage) {
  const at = STAGE_ORDER.indexOf(stage);
  for (const li of $("stages").children) {
    if (li.className === "skip") continue;
    const i = STAGE_ORDER.indexOf(li.dataset.stage);
    li.className = at < 0 ? "" : i < at ? "done" : i === at ? "now" : "";
    if (i === at) li.setAttribute("aria-current", "step");
    else li.removeAttribute("aria-current");
  }
}

async function poll() {
  clearTimeout(pollTimer);
  try {
    job = await api(`/api/jobs/${job.id}`);
  } catch (err) {
    pollTimer = setTimeout(poll, 3000);
    return;
  }
  if (job.status === "queued" || job.status === "running") {
    markStages(job.stage);
    pollTimer = setTimeout(poll, 1000);
    return;
  }
  clearInterval(clock);
  resetButton();
  if (job.status === "error") {
    $("error-text").textContent = job.error;
    show("state-error");
    return;
  }
  renderDone();
}

/* ---------- results ---------- */

function renderDone() {
  const s = job.summary;
  const stats = $("stats");
  stats.replaceChildren();
  const add = (value, label, cls) =>
    stats.append(el("div", { class: cls || null }, el("dt", {}, label), el("dd", {}, value)));
  add(arNum.format(s.subtitles), "سطر ترجمة");
  add(arNum.format(s.flagged), "تحتاج مراجعة", s.flagged ? "warn" : null);
  add(clockText(s.total_s || 0), "وقت المعالجة");
  add(
    s.cost_usd === null || s.cost_usd === undefined
      ? "مجانًا"
      : `$${s.cost_usd < 0.01 ? s.cost_usd.toFixed(4) : s.cost_usd.toFixed(2)}`,
    "تكلفة الترجمة",
  );

  renderReview();
  renderFiles();
  $("pv-video").hidden = true;
  $("pv-status").textContent = "تُحرق الترجمة على جزء من الفيديو لتراها كما سيراها المشاهد.";
  selectTab($("tab-review"), false);
  show("state-done");
}

function renderReview() {
  const list = $("review");
  list.replaceChildren();
  const onlyFlagged = $("only-flagged").checked;
  const rows = job.rows.filter((r) => !onlyFlagged || r.flags.length);
  if (!rows.length) {
    list.append(
      el(
        "li",
        { class: "row clean" },
        onlyFlagged
          ? "لا توجد أسطر تحتاج مراجعة. ألغِ التحديد أعلاه لرؤية كل الترجمة."
          : "لا توجد أسطر.",
      ),
    );
    return;
  }
  for (const r of rows) {
    const level = r.risk >= 3 ? "r-high" : r.flags.length ? "r-mid" : "";
    const tags = el("ul", { class: "tags" });
    for (const f of r.flags) {
      const high = ["low_asr_confidence", "llm_uncertain", "glossary_miss"].includes(f);
      tags.append(el("li", { class: "tag " + (high ? "t-high" : "t-mid") }, FLAG_LABELS[f] || f));
    }
    list.append(
      el(
        "li",
        { class: `row ${level}` },
        el("p", { class: "time", dir: "ltr" }, el("b", {}, `#${r.index}`), `${timecode(r.start)} – ${timecode(r.end)}`),
        el("p", { class: "ar", dir: "rtl" }, r.translation),
        el("p", { class: "en", dir: "ltr", lang: "en" }, r.source),
        r.flags.length ? tags : null,
        ...noteLines(r.notes),
      ),
    );
  }
}

// The pipeline writes notes as "LLM: …", "Glossary: …" or "ASR: …". The ASR note is
// raw decoder numbers that the flag already explains, so the page leaves it out.
function noteLines(notes) {
  const label = { "LLM: ": "ملاحظة الترجمة: ", "Glossary: ": "المسرد: " };
  const out = [];
  for (const n of notes || []) {
    const prefix = Object.keys(label).find((k) => n.startsWith(k));
    if (n.startsWith("ASR: ")) continue;
    const text = prefix ? label[prefix] + n.slice(prefix.length) : n;
    out.push(el("p", { class: "notes", dir: "auto" }, text));
  }
  return out;
}

function renderFiles() {
  const list = $("files");
  list.replaceChildren();
  for (const name of job.files) {
    const [title, desc] = FILE_LABELS[name] || [name, ""];
    list.append(
      el(
        "li",
        {},
        el(
          "div",
          {},
          el("span", { class: "f-name" }, title),
          el("span", { class: "f-desc" }, desc),
          el("span", { class: "f-file", dir: "ltr" }, name),
        ),
        el("a", { href: `/api/jobs/${job.id}/files/${name}`, download: true }, "تنزيل"),
      ),
    );
  }
}

async function makePreview() {
  const btn = $("pv-run");
  const status = $("pv-status");
  btn.disabled = true;
  status.textContent = "جارٍ إنشاء المعاينة، قد يستغرق ذلك دقيقة…";
  try {
    const res = await api(`/api/jobs/${job.id}/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start: Number($("pv-start").value) || 0,
        duration: Number($("pv-duration").value) || 60,
      }),
    });
    const video = $("pv-video");
    video.src = res.url;
    video.hidden = false;
    status.textContent = "المعاينة جاهزة.";
    job.files = job.files.includes("preview.mp4") ? job.files : [...job.files, "preview.mp4"];
    renderFiles();
  } catch (err) {
    status.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

/* ---------- tabs ---------- */

function selectTab(tab, focus = true) {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute("aria-selected", on ? "true" : "false");
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
  }
  if (focus) tab.focus();
}

function setupTabs() {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => selectTab(t));
    t.addEventListener("keydown", (e) => {
      // RTL: the right arrow moves to the previous tab.
      const step = { ArrowLeft: 1, ArrowRight: -1 }[e.key];
      if (step) {
        e.preventDefault();
        selectTab(tabs[(i + step + tabs.length) % tabs.length]);
      } else if (e.key === "Home") {
        e.preventDefault();
        selectTab(tabs[0]);
      } else if (e.key === "End") {
        e.preventDefault();
        selectTab(tabs[tabs.length - 1]);
      }
    });
  });
}

/* ---------- start ---------- */

async function init() {
  setupDrop();
  setupTabs();
  $("job-form").addEventListener("submit", submit);
  $("local").addEventListener("change", updateModelHint);
  $("only-flagged").addEventListener("change", renderReview);
  $("pv-run").addEventListener("click", makePreview);
  try {
    config = await api("/api/config");
  } catch (err) {
    formError(err.message);
    $("run").disabled = true;
    return;
  }
  buildProviders();
  buildWhisper();
}

init();
