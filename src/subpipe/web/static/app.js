"use strict";

const $ = (id) => document.getElementById(id);

const PROVIDERS = {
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
  too_many_lines: "أكثر من سطرين",
  reading_speed: "سريع القراءة",
  too_short: "قصير جدًا",
  too_long: "طويل جدًا",
  gap_too_small: "فاصل قصير",
};
// Flags about meaning (worth reading closely) versus layout and timing.
const MEANING_FLAGS = new Set(["low_asr_confidence", "llm_uncertain", "glossary_miss"]);

const FILE_LABELS = {
  "output.ar.srt": ["الترجمة العربية", "ملف SRT لأي مشغّل أو محرر ترجمة"],
  "source.en.srt": ["النص الإنجليزي", "التفريغ الأصلي بتوقيته"],
  "review_report.md": ["تقرير المراجعة", "الأسطر المشكوك فيها أولًا"],
  "review_report.csv": ["تقرير المراجعة كجدول", "يفتح في Excel"],
  "run_log.json": ["سجل التشغيل", "الأوقات والتكلفة وعدد الرموز"],
  "preview.mp4": ["مقطع بترجمة محروقة", "آخر مقطع أنشأته"],
};

const STAGE_ORDER = ["audio", "transcribe", "align", "translate", "subtitles"];
const STAGE_TEXT = {
  audio: "نستخرج الصوت من الفيديو",
  transcribe: "نحوّل الكلام الإنجليزي إلى نص",
  align: "نضبط توقيت كل كلمة",
  translate: "نترجم إلى العربية مع مراعاة السياق",
  subtitles: "نقسّم الترجمة إلى أسطر على الشاشة",
};

const arNum = new Intl.NumberFormat("ar");

let config = null;
let job = null;
let pollTimer = null;
let clock = null;
let startedAt = 0;
let cueEnd = null;

/* ---------- helpers ---------- */

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function clockText(seconds) {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function timecode(t, withHours = false) {
  const ms = Math.round(t * 1000);
  const h = Math.floor(ms / 3600000);
  const m = Math.floor((ms % 3600000) / 60000);
  const s = Math.floor((ms % 60000) / 1000);
  const p = (n, w = 2) => String(n).padStart(w, "0");
  if (withHours) return `${p(h)}:${p(m)}:${p(s)},${p(ms % 1000, 3)}`;
  return `${h ? p(h) + ":" : ""}${p(m)}:${p(s)}.${Math.floor((ms % 1000) / 100)}`;
}

function money(usd) {
  if (usd === null || usd === undefined) return "مجانًا";
  if (usd === 0) return "$0";
  return `$${usd < 0.01 ? usd.toFixed(4) : usd.toFixed(2)}`;
}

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

function setView(view) {
  document.body.dataset.view = view;
  $("stage").hidden = view === "done";
  $("result").hidden = view !== "done";
  $("form-fields").disabled = view === "running";
}

function setCue(main, sub) {
  $("cue-main").textContent = main;
  $("cue-sub").textContent = sub || "";
  $("cue-sub").hidden = !sub;
}

/* ---------- form ---------- */

function buildProviders() {
  const box = $("providers");
  box.replaceChildren();
  const first =
    config.providers.find((p) => p.id === config.default_provider && p.ready) ||
    config.providers.find((p) => p.ready) ||
    config.providers[0];
  for (const p of config.providers) {
    const meta = PROVIDERS[p.id] || { name: p.id, note: "" };
    const input = el("input", {
      type: "radio",
      name: "provider",
      value: p.id,
      checked: p.id === first.id,
      disabled: !p.ready,
      "data-ready": p.ready ? "1" : null,
    });
    input.addEventListener("change", updateModelHint);
    const state = p.ready
      ? el("span", { class: "p-state ready" }, p.id === "ollama" ? "يعمل" : "المفتاح موجود")
      : el("span", { class: "p-state missing" }, p.id === "ollama" ? "غير مشغّل" : "لا يوجد مفتاح");
    box.append(
      el(
        "label",
        { class: "provider" },
        input,
        el("span", { class: "p-name" }, meta.name, el("small", {}, meta.note)),
        state,
      ),
    );
  }
  updateModelHint();
}

function currentProvider() {
  if ($("local").checked) return "ollama";
  const checked = document.querySelector('input[name="provider"]:checked');
  return checked ? checked.value : "anthropic";
}

function updateModelHint() {
  const local = $("local").checked;
  document.querySelectorAll('input[name="provider"]').forEach((r) => {
    r.disabled = local || !r.dataset.ready;
  });
  const p = config.providers.find((x) => x.id === currentProvider());
  $("model").placeholder = p && p.model ? p.model : "";
  $("model-hint").textContent =
    p && p.model ? `اتركه فارغًا لاستخدام ${p.model}.` : "اكتب اسم النموذج.";
}

function buildWhisper() {
  const sel = $("whisper_model");
  sel.replaceChildren();
  for (const m of config.whisper_models) {
    sel.append(el("option", { value: m, selected: m === config.whisper_model }, m));
  }
  if (!config.align_available) {
    $("align").checked = false;
    $("align").disabled = true;
    $("align-hint").textContent = "غير مثبّت على هذا الجهاز. ثبّته بـ pip install -e \".[align]\".";
  }
}

function setupDrop() {
  const drop = $("drop");
  const input = $("video");
  const showName = () => {
    const f = input.files[0];
    if (!f) return;
    $("drop-main").textContent = f.name;
    $("drop-sub").textContent = `${arNum.format(Math.round((f.size / 1048576) * 10) / 10)} م.ب. اضغط لاختيار ملف آخر.`;
    drop.classList.add("has-file");
    formError("");
  };
  input.addEventListener("change", showName);
  for (const ev of ["dragenter", "dragover"]) {
    drop.addEventListener(ev, (e) => {
      e.preventDefault();
      drop.classList.add("over");
    });
  }
  for (const ev of ["dragleave", "drop"]) {
    drop.addEventListener(ev, () => drop.classList.remove("over"));
  }
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      showName();
    }
  });
}

function formError(text) {
  $("form-error").textContent = text || "";
  $("form-error").hidden = !text;
}

/* ---------- running ---------- */

async function submit(e) {
  e.preventDefault();
  formError("");
  const file = $("video").files[0];
  if (!file) {
    formError("اختر فيديو أولًا.");
    $("video").focus();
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

  const run = $("run");
  run.disabled = true;
  run.textContent = "جارٍ رفع الفيديو…";
  try {
    job = await api("/api/jobs", { method: "POST", body: data });
  } catch (err) {
    formError(err.message);
    resetRun();
    return;
  }
  run.textContent = "جارٍ العمل…";
  startRunning(file.name);
  poll();
}

function resetRun() {
  $("run").disabled = false;
  $("run").textContent = "أنشئ الترجمة العربية";
}

function startRunning(name) {
  setView("running");
  $("error-box").hidden = true;
  for (const li of $("stages").children) li.className = "";
  if (!$("align").checked) $("stages").querySelector('[data-stage="align"]').className = "skip";
  setCue(name, "نجهّز الملف");
  startedAt = Date.now();
  clearInterval(clock);
  const tick = () => {
    $("screen-tc").textContent = timecode((Date.now() - startedAt) / 1000, true);
  };
  tick();
  clock = setInterval(tick, 250);
  if (window.matchMedia("(max-width: 820px)").matches) {
    const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    $("stage").scrollIntoView({ behavior: smooth ? "smooth" : "auto" });
  }
}

function markStages(stage) {
  const at = STAGE_ORDER.indexOf(stage);
  for (const li of $("stages").children) {
    if (li.classList.contains("skip")) continue;
    const i = STAGE_ORDER.indexOf(li.dataset.stage);
    li.className = at < 0 ? "" : i < at ? "done" : i === at ? "now" : "";
    if (i === at) li.setAttribute("aria-current", "step");
    else li.removeAttribute("aria-current");
  }
  if (STAGE_TEXT[stage]) {
    setCue(job.name, `${STAGE_TEXT[stage]}، مرّ ${clockText((Date.now() - startedAt) / 1000)}`);
  }
}

async function poll() {
  clearTimeout(pollTimer);
  try {
    job = await api(`/api/jobs/${job.id}`);
  } catch {
    pollTimer = setTimeout(poll, 3000);
    return;
  }
  if (job.status === "queued" || job.status === "running") {
    markStages(job.stage);
    pollTimer = setTimeout(poll, 1000);
    return;
  }
  clearInterval(clock);
  resetRun();
  if (job.status === "error") {
    setView("setup");
    setCue("لم تكتمل الترجمة", job.name);
    $("error-text").textContent = job.error;
    $("error-box").hidden = false;
    for (const li of $("stages").children) {
      if (li.classList.contains("now")) li.className = "";
    }
    return;
  }
  renderDone();
}

/* ---------- result ---------- */

function renderDone() {
  const s = job.summary;
  setView("done");
  window.scrollTo(0, 0);

  $("job-name").textContent = job.name;
  const who = PROVIDERS[s.provider] ? PROVIDERS[s.provider].name : s.provider;
  const parts = [`ترجمها ${who}`];
  if (s.model) parts.push(`بالنموذج ${s.model}`);
  if (s.media_duration_s) parts.push(`لفيديو مدته ${clockText(s.media_duration_s)}`);
  $("job-sub").textContent = parts.join(" ");

  const stats = $("stats");
  stats.replaceChildren();
  const add = (value, label, cls) =>
    stats.append(el("div", { class: cls || null }, el("dt", {}, label), el("dd", {}, value)));
  add(arNum.format(s.subtitles), "سطر ترجمة");
  add(arNum.format(s.flagged), "تحتاج مراجعة", s.flagged ? "warn" : null);
  add(clockText(s.total_s || 0), "وقت المعالجة");
  add(money(s.cost_usd), "التكلفة");

  $("dl-srt").href = `/api/jobs/${job.id}/files/output.ar.srt`;
  $("count-flagged").textContent = arNum.format(s.flagged);
  $("count-all").textContent = arNum.format(s.subtitles);
  document.querySelector('input[name="view"][value="flagged"]').checked = s.flagged > 0;
  document.querySelector('input[name="view"][value="all"]').checked = s.flagged === 0;

  setupPlayer();
  renderCues();
  renderFiles();
  $("pv-status").textContent = "";
  selectTab($("tab-review"), false);
}

function setupPlayer() {
  const video = $("player");
  video.pause();
  video.replaceChildren();
  $("player-msg").hidden = true;
  $("now-line").textContent = "";
  video.src = `/api/jobs/${job.id}/media`;
  const track = el("track", {
    kind: "subtitles",
    srclang: "ar",
    label: "العربية",
    src: `/api/jobs/${job.id}/subtitles.vtt`,
    default: true,
  });
  video.append(track);
  track.addEventListener("load", () => {
    track.track.mode = "showing";
  });
  video.onerror = () => {
    $("player-msg").hidden = false;
  };
  video.ontimeupdate = () => {
    if (cueEnd !== null && video.currentTime >= cueEnd) {
      video.pause();
      cueEnd = null;
    }
    highlightPlaying(video.currentTime);
  };
}

function highlightPlaying(t) {
  let current = null;
  for (const li of $("review").children) {
    const on = li.dataset.start !== undefined && t >= +li.dataset.start && t < +li.dataset.end;
    li.classList.toggle("playing", on);
    if (on) current = li;
  }
  const row = job.rows.find((r) => t >= r.start && t < r.end);
  $("now-line").textContent = row ? row.translation : "";
  return current;
}

function playCue(r) {
  const video = $("player");
  if (!$("player-msg").hidden) return;
  video.currentTime = r.start + 0.01;
  cueEnd = r.end;
  video.play().catch(() => {});
}

function noteLines(notes) {
  const label = { "LLM: ": "ملاحظة الترجمة: ", "Glossary: ": "المسرد: " };
  const out = [];
  for (const n of notes || []) {
    if (n.startsWith("ASR: ")) continue; // raw decoder numbers; the flag already says it
    const prefix = Object.keys(label).find((k) => n.startsWith(k));
    out.push(
      el("p", { class: "note", dir: "auto" }, prefix ? label[prefix] + n.slice(prefix.length) : n),
    );
  }
  return out;
}

function renderCues() {
  const list = $("review");
  list.replaceChildren();
  const view = document.querySelector('input[name="view"]:checked').value;
  const rows =
    view === "flagged"
      ? job.rows.filter((r) => r.flags.length)
      : [...job.rows].sort((a, b) => a.start - b.start);
  $("list-hint").textContent =
    view === "flagged"
      ? "مرتبة من الأخطر إلى الأقل. الأحمر يمس المعنى، والبني يمس الطول أو التوقيت."
      : "بترتيب ظهورها في الفيديو.";
  if (!rows.length) {
    list.append(
      el(
        "li",
        { class: "empty-list" },
        el("b", {}, "لا توجد أسطر تحتاج مراجعة"),
        "كل الأسطر ضمن القواعد. اختر «كل الأسطر» لقراءة الترجمة كاملة.",
      ),
    );
    return;
  }
  for (const r of rows) {
    const meaning = r.flags.some((f) => MEANING_FLAGS.has(f));
    const level = meaning ? "r-high" : r.flags.length ? "r-mid" : "";
    const chips = r.flags.length
      ? el(
          "ul",
          { class: "chips" },
          r.flags.map((f) =>
            el("li", { class: "chip " + (MEANING_FLAGS.has(f) ? "c-high" : "c-mid") }, FLAG_LABELS[f] || f),
          ),
        )
      : null;
    const li = el(
      "li",
      {
        class: `cue ${level}`,
        tabindex: "0",
        "data-start": r.start,
        "data-end": r.end,
        "aria-label": `السطر ${r.index}، ${timecode(r.start)}`,
      },
      el("p", { class: "tc", dir: "ltr" }, el("b", {}, `#${r.index}`), el("span", {}, timecode(r.start))),
      el("p", { class: "ar", dir: "rtl" }, r.translation),
      el("p", { class: "en", dir: "ltr", lang: "en" }, r.source),
      chips,
      noteLines(r.notes),
    );
    li.addEventListener("click", () => playCue(r));
    li.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        playCue(r);
      }
    });
    list.append(li);
  }
  highlightPlaying($("player").currentTime || 0);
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
        el("a", { class: "button", href: `/api/jobs/${job.id}/files/${name}`, download: true }, "تنزيل"),
      ),
    );
  }
}

async function makePreview() {
  const btn = $("pv-run");
  const status = $("pv-status");
  btn.disabled = true;
  status.textContent = "جارٍ إنشاء المقطع، قد يستغرق دقيقة…";
  try {
    const res = await api(`/api/jobs/${job.id}/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start: Number($("pv-start").value) || 0,
        duration: Number($("pv-duration").value) || 60,
      }),
    });
    status.replaceChildren("المقطع جاهز. ");
    const old = document.querySelector(".export video");
    if (old) old.remove();
    status.after(el("video", { src: res.url, controls: true, playsinline: true }));
    if (!job.files.includes("preview.mp4")) job.files.push("preview.mp4");
    renderFiles();
  } catch (err) {
    status.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
}

function newJob() {
  $("player").pause();
  setView("setup");
  setCue("ستظهر ترجمتك هنا", "اختر فيديو من اللوحة، ثم اضغط «أنشئ الترجمة العربية»");
  $("screen-tc").textContent = "00:00:00,000";
  for (const li of $("stages").children) li.className = "";
  window.scrollTo(0, 0);
  $("video").focus();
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
      const step = { ArrowLeft: 1, ArrowRight: -1 }[e.key]; // RTL order
      if (step) {
        e.preventDefault();
        selectTab(tabs[(i + step + tabs.length) % tabs.length]);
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
  document.querySelectorAll('input[name="view"]').forEach((r) => r.addEventListener("change", renderCues));
  $("pv-run").addEventListener("click", makePreview);
  $("new-job").addEventListener("click", newJob);
  api("/api/meta")
    .then((m) => ($("version").textContent = `v${m.version}`))
    .catch(() => {});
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
