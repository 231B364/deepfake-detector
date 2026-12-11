// Deepfake Detector web app. Plain JavaScript, no build step.
const $ = (id) => document.getElementById(id);

const LIMIT_MB = { image: 15, video: 150 };
const MODEL_NAMES = {
  simple_cnn: "Simple CNN",
  efficientnet_b0: "EfficientNet-B0",
  freq_fusion: "Frequency fusion",
  smaug_pretrained: "Smaug (pretrained)",
};
const VERDICT = {
  REAL: { text: "Likely real", tone: "real" },
  FAKE: { text: "Likely AI-generated", tone: "fake" },  // "AI-generated" is kept on one line
  UNCERTAIN: { text: "Can't tell", tone: "unsure" },
};
const VIEW_NOTES = {
  original: "",
  heatmap: "Bright areas influenced the decision most. Dimmed areas mattered little.",
  spectrum:
    "The image's frequency spectrum. Camera photos fade smoothly out from the centre; " +
    "grids or bright dots away from the centre are typical of AI upsampling.",
};

const state = { file: null, kind: null, url: null, fps: null, started: 0 };
const pct = (p) => `${(p * 100).toFixed(1)}%`;
const AIGEN = '<span class="nobr">AI-generated</span>';
const modelName = (m) => MODEL_NAMES[m] || m;

// ------------------------------------------------------------------ status
async function checkHealth() {
  const el = $("status");
  const text = $("status-text");
  try {
    const h = await (await fetch("/api/health")).json();
    if (h.model_loaded) {
      el.dataset.state = "ready";
      text.textContent = `${modelName(h.model)} ready`;
      const acc = h.val_metrics && h.val_metrics.accuracy;
      el.title = acc != null ? `Validation accuracy ${pct(acc)}. Trained ${h.trained_at || "at an unknown time"}.` : "";
    } else {
      el.dataset.state = "missing";
      text.textContent = "No trained model yet";
      el.title = "Train a model first. See the README.";
    }
  } catch {
    el.dataset.state = "offline";
    text.textContent = "Can't reach the server";
    el.title = "";
  }
}

// ------------------------------------------------------------------ panels
function show(panel) {
  for (const id of ["idle", "working", "result", "problem"]) $(id).hidden = id !== panel;
}

function showProblem(title, text) {
  $("stage").classList.remove("is-working");
  $("problem-title").textContent = title;
  $("problem-text").textContent = text;
  show("problem");
}

// ------------------------------------------------------------------ choosing a file
function openPicker() { $("file").click(); }

function takeFile(file) {
  if (!file) return;
  const kind = file.type.startsWith("video/") ? "video" : file.type.startsWith("image/") ? "image" : null;
  if (!kind) {
    showProblem("This file type isn't supported", "Choose a JPG, PNG, WEBP or BMP image, or an MP4, MOV, AVI, MKV or WEBM video.");
    return;
  }
  if (file.size > LIMIT_MB[kind] * 1024 * 1024) {
    showProblem("This file is too large", `${kind === "image" ? "Images" : "Videos"} can be up to ${LIMIT_MB[kind]} MB. Try a smaller or compressed copy.`);
    return;
  }
  state.file = file;
  state.kind = kind;
  if (state.url) URL.revokeObjectURL(state.url);
  state.url = URL.createObjectURL(file);

  $("empty").hidden = true;
  $("specimen").hidden = false;
  $("views").hidden = true;
  $("view-note").textContent = "";
  $("filmstrip").hidden = true;
  $("filmstrip").innerHTML = "";
  for (const id of ["view-heatmap", "view-spectrum"]) $(id).hidden = true;
  $("frame").dataset.view = "original";

  const img = $("view-original");
  const vid = $("view-video");
  img.hidden = kind !== "image";
  vid.hidden = kind !== "video";
  if (kind === "image") {
    img.classList.remove("is-small");
    img.onload = () => img.classList.toggle("is-small", img.naturalWidth < 300 && img.naturalHeight < 300);
    img.src = state.url;
    vid.removeAttribute("src");
  } else {
    vid.src = state.url;
  }
  analyse();
}

function reset() {
  state.file = null;
  if (state.url) URL.revokeObjectURL(state.url);
  state.url = null;
  $("file").value = "";
  $("specimen").hidden = true;
  $("empty").hidden = false;
  $("view-video").removeAttribute("src");
  $("stage").classList.remove("is-working");
  show("idle");
}

// ------------------------------------------------------------------ analysis
async function analyse() {
  if (!state.file) return;
  $("stage").classList.add("is-working");
  $("working-name").textContent = state.file.name || "your image";
  show("working");
  state.started = performance.now();

  const form = new FormData();
  form.append("file", state.file, state.file.name || "pasted.png");
  const url = state.kind === "image"
    ? "/api/predict/image?gradcam=true&spectrum=true"
    : `/api/predict/video?thumbnails=true&num_frames=${$("frames").value}`;

  let response;
  try {
    response = await fetch(url, { method: "POST", body: form });
  } catch {
    showProblem("Can't reach the server", "Start it with: python -m uvicorn api.main:app --port 8000, then try again.");
    checkHealth();
    return;
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 503) {
      showProblem("No trained model on the server", "Train one first (see the README), then reload this page.");
    } else if (response.status === 413) {
      showProblem("This file is too large", data.detail || "Try a smaller copy.");
    } else {
      showProblem("This file couldn't be checked", data.detail || `The server answered with error ${response.status}.`);
    }
    return;
  }
  render(data);
}

function render(d) {
  $("stage").classList.remove("is-working");
  const v = VERDICT[d.label] || VERDICT.UNCERTAIN;
  const seconds = ((performance.now() - state.started) / 1000).toFixed(1);

  const verdict = $("verdict");
  verdict.innerHTML = v.text.replace("AI-generated", AIGEN);
  verdict.dataset.tone = v.tone;

  const p = pct(d.prob_fake);
  const cut = pct(d.threshold);
  let lede;
  if (d.label === "FAKE") lede = `The model gives this a <strong>${p}</strong> chance of being ${AIGEN}. Scores above ${cut} count as ${AIGEN}.`;
  else if (d.label === "REAL") lede = `The model gives this a <strong>${p}</strong> chance of being ${AIGEN}, below its ${cut} cut-off.`;
  else lede = `A score of <strong>${p}</strong> is too close to the ${cut} cut-off to call. A larger or less compressed copy may give a clearer answer.`;
  if (d.frames) lede += ` This is the average over ${d.frames_analyzed} frames.`;
  $("lede").innerHTML = lede;

  // scale: needle starts at the left and travels to the score
  const result = $("result");
  result.classList.remove("is-new");
  $("needle").style.left = "0%";
  const t = d.threshold * 100;
  $("zone-real").style.width = `${t}%`;
  $("zone-fake").style.width = `${100 - t}%`;
  $("cut").style.left = `${t}%`;
  $("cut-label").style.left = `${t}%`;
  $("cut-label").textContent = `Cut-off ${cut}`;

  // video extras
  $("video-summary").hidden = !d.frames;
  if (d.frames) {
    const above = d.frames.filter((f) => f.prob_fake >= d.threshold).length;
    $("frames-line").textContent =
      `${above} of ${d.frames_analyzed} frames score above the cut-off. Select a frame to jump to it.`;
    state.fps = d.fps;
    drawFilmstrip(d.frames, d.threshold);
  }

  // facts
  const facts = [["File", d.filename || "Pasted image"]];
  if (d.width) facts.push(["Size", `${d.width} × ${d.height} px`]);
  if (d.frames) facts.push(["Highest frame score", pct(d.max_prob_fake)]);
  facts.push(["Model", modelName(d.model)], ["Checked in", `${seconds} s`]);
  $("facts").replaceChildren(...facts.flatMap(([k, val]) => {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = val;
    return [dt, dd];
  }));

  // evidence views (images only)
  const hasViews = Boolean(d.gradcam || d.spectrum);
  $("views").hidden = !hasViews;
  if (d.gradcam) $("view-heatmap").src = d.gradcam;
  if (d.spectrum) $("view-spectrum").src = d.spectrum;
  setView("original");

  const raw = structuredClone(d);
  for (const k of ["gradcam", "spectrum"]) if (raw[k]) raw[k] = `${raw[k].slice(0, 40)}… (image data)`;
  if (raw.frames) raw.frames.forEach((f) => { if (f.thumbnail) f.thumbnail = "(image data)"; });
  $("raw").textContent = JSON.stringify(raw, null, 2);

  show("result");
  requestAnimationFrame(() => {
    result.classList.add("is-new");
    requestAnimationFrame(() => { $("needle").style.left = `${d.prob_fake * 100}%`; });
  });
  if (window.matchMedia("(max-width: 860px)").matches) {
    $("readout").scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function setView(view) {
  document.querySelectorAll("#views [role=tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.view === view)));
  if (state.kind !== "image") return;
  $("frame").dataset.view = view;
  $("view-heatmap").hidden = view !== "heatmap";
  $("view-spectrum").hidden = view !== "spectrum";
  $("view-note").textContent = VIEW_NOTES[view];
}

function drawFilmstrip(frames, threshold) {
  const strip = $("filmstrip");
  strip.replaceChildren(...frames.map((f) => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.tone = f.prob_fake >= threshold ? "fake" : "real";
    b.title = `Frame ${f.frame}: ${pct(f.prob_fake)} chance of AI generation`;
    const img = document.createElement("img");
    img.alt = `Frame ${f.frame}`;
    if (f.thumbnail) img.src = f.thumbnail;
    const bar = document.createElement("span");
    bar.className = "bar-mini";
    const fill = document.createElement("span");
    fill.style.width = `${Math.max(2, f.prob_fake * 100)}%`;
    bar.append(fill);
    const label = document.createElement("span");
    label.className = "pct";
    label.textContent = `${Math.round(f.prob_fake * 100)}%`;
    b.append(img, bar, label);
    b.addEventListener("click", () => {
      strip.querySelectorAll("button").forEach((x) => x.removeAttribute("aria-current"));
      b.setAttribute("aria-current", "true");
      const vid = $("view-video");
      if (state.fps) { vid.pause(); vid.currentTime = f.frame / state.fps; }
    });
    li.append(b);
    return li;
  }));
  strip.hidden = false;
}

// ------------------------------------------------------------------ wiring
$("choose").addEventListener("click", (e) => { e.stopPropagation(); openPicker(); });
$("again").addEventListener("click", () => { reset(); openPicker(); });
$("problem-again").addEventListener("click", () => { reset(); openPicker(); });
$("file").addEventListener("change", (e) => takeFile(e.target.files[0]));
$("frames").addEventListener("change", () => { if (state.kind === "video") analyse(); });
document.querySelectorAll("#views [role=tab]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
$("views").addEventListener("keydown", (e) => {
  if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
  const tabs = [...document.querySelectorAll("#views [role=tab]")];
  const i = tabs.findIndex((t) => t.getAttribute("aria-selected") === "true");
  const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
  setView(next.dataset.view);
  next.focus();
});

const stage = $("stage");
$("empty").addEventListener("click", openPicker);
["dragenter", "dragover"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.add("is-over"); }));
["dragleave", "drop"].forEach((ev) => stage.addEventListener(ev, (e) => { e.preventDefault(); stage.classList.remove("is-over"); }));
stage.addEventListener("drop", (e) => takeFile(e.dataTransfer.files[0]));
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) takeFile(item.getAsFile());
});

checkHealth();
setInterval(checkHealth, 30000);
