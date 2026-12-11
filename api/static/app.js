// Front-end for the Deepfake Detector API. Plain JavaScript, no build step.
const $ = (id) => document.getElementById(id);
const state = { mode: "image", file: null, objectUrl: null };

const LIMITS = { image: 15, video: 150 };
const ACCEPT = { image: "image/*", video: "video/*" };
const HINTS = {
  image: "JPG, PNG, WEBP · up to 15 MB",
  video: "MP4, MOV, AVI, MKV, WEBM · up to 150 MB",
};

// ---------------------------------------------------------------- status
async function checkHealth() {
  const el = $("status"), text = $("status-text");
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    if (h.model_loaded) {
      const auc = h.val_metrics && h.val_metrics.auc != null ? ` · val AUC ${(+h.val_metrics.auc).toFixed(2)}` : "";
      el.className = "status status--ok";
      text.textContent = `Model: ${h.model}${auc}`;
      el.title = `Checkpoint trained ${h.trained_at || "?"} · device ${h.device}`;
    } else {
      el.className = "status status--warn";
      text.textContent = "No trained model yet: see README";
      el.title = h.error || "";
    }
  } catch {
    el.className = "status status--down";
    text.textContent = "API offline";
  }
}

// ---------------------------------------------------------------- mode / file
function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".tab").forEach((t) => {
    const on = t.dataset.mode === mode;
    t.classList.toggle("is-active", on);
    t.setAttribute("aria-selected", on);
  });
  $("file").accept = ACCEPT[mode];
  $("drop-hint").textContent = HINTS[mode];
  $("opt-gradcam").hidden = mode !== "image";
  $("opt-frames").hidden = mode !== "video";
  reset();
}

function setFile(file) {
  hideError();
  if (!file) return;
  const isVideo = file.type.startsWith("video/");
  const isImage = file.type.startsWith("image/");
  if ((state.mode === "image" && !isImage) || (state.mode === "video" && !isVideo)) {
    if (isVideo || isImage) setMode(isVideo ? "video" : "image");
    else return showError("Unsupported file type.");
  }
  if (file.size > LIMITS[state.mode] * 1024 * 1024) {
    return showError(`File is too large (max ${LIMITS[state.mode]} MB).`);
  }
  state.file = file;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = URL.createObjectURL(file);
  $("drop-empty").hidden = true;
  $("preview-img").hidden = state.mode !== "image";
  $("preview-video").hidden = state.mode !== "video";
  if (state.mode === "image") $("preview-img").src = state.objectUrl;
  else $("preview-video").src = state.objectUrl;
  $("analyze").disabled = false;
  $("reset").hidden = false;
  $("result").hidden = true;
}

function reset() {
  state.file = null;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = null;
  $("file").value = "";
  $("drop-empty").hidden = false;
  $("preview-img").hidden = true;
  $("preview-video").hidden = true;
  $("preview-video").removeAttribute("src");
  $("analyze").disabled = true;
  $("reset").hidden = true;
  $("result").hidden = true;
  hideError();
}

function showError(msg) { $("error").textContent = msg; $("error").hidden = false; }
function hideError() { $("error").hidden = true; }

// ---------------------------------------------------------------- analyse
async function analyze() {
  if (!state.file) return;
  const btn = $("analyze");
  btn.disabled = true;
  btn.classList.add("is-busy");
  hideError();
  const form = new FormData();
  form.append("file", state.file);
  const url = state.mode === "image"
    ? `/api/predict/image?gradcam=${$("gradcam").checked}`
    : `/api/predict/video?num_frames=${$("frames").value}`;
  try {
    const r = await fetch(url, { method: "POST", body: form });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || `Request failed (${r.status})`);
    render(data);
  } catch (e) {
    showError(e.message || String(e));
  } finally {
    btn.disabled = false;
    btn.classList.remove("is-busy");
  }
}

function render(d) {
  const verdict = $("verdict");
  verdict.textContent = d.label;
  verdict.className = `verdict verdict--${d.label}`;
  $("prob").textContent = (d.prob_fake * 100).toFixed(1);
  $("confidence").textContent = `${Math.round(d.confidence * 100)}%`;
  $("threshold").textContent = d.threshold.toFixed(2);
  $("meter-fill").style.left = `calc(${d.prob_fake * 100}% - 2px)`;
  $("meter-thr").style.left = `${d.threshold * 100}%`;

  const gc = $("gradcam-block");
  gc.hidden = !d.gradcam;
  if (d.gradcam) {
    $("cmp-original").src = state.objectUrl;
    $("cmp-gradcam").src = d.gradcam;
  }

  $("video-block").hidden = !d.frames;
  $("result").hidden = false;
  if (d.frames) {
    drawFrames(d.frames, d.threshold);
    $("video-summary").textContent =
      `${d.frames_analyzed} frames analysed · ${Math.round(d.fake_frame_ratio * 100)}% look fake · ` +
      `highest frame score ${(d.max_prob_fake * 100).toFixed(1)}%`;
  }

  const raw = { ...d };
  if (raw.gradcam) raw.gradcam = raw.gradcam.slice(0, 60) + "… (base64 PNG)";
  $("raw").textContent = JSON.stringify(raw, null, 2);
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function drawFrames(frames, thr) {
  const svg = $("frame-chart");
  const W = Math.max(300, Math.round(svg.getBoundingClientRect().width) || 600), H = 180, pad = 16;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const n = frames.length;
  const bw = (W - pad * 2) / n;
  const y = (p) => H - pad - p * (H - pad * 2);
  let s = "";
  frames.forEach((f, i) => {
    const h = f.prob_fake * (H - pad * 2);
    const color = f.prob_fake >= thr ? "var(--fake)" : "var(--real)";
    s += `<rect x="${pad + i * bw + bw * 0.15}" y="${y(f.prob_fake)}" width="${bw * 0.7}" height="${h}" rx="2" fill="${color}" opacity=".85"><title>Frame ${f.frame}: ${(f.prob_fake * 100).toFixed(1)}%</title></rect>`;
  });
  s += `<line x1="${pad}" x2="${W - pad}" y1="${y(thr)}" y2="${y(thr)}" stroke="var(--muted)" stroke-dasharray="5 4"/>`;
  s += `<text x="${W - pad}" y="${y(thr) - 5}" text-anchor="end" font-size="11" fill="var(--muted)">threshold</text>`;
  svg.innerHTML = s;
}

// ---------------------------------------------------------------- wiring
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => setMode(t.dataset.mode)));
$("file").addEventListener("change", (e) => setFile(e.target.files[0]));
$("analyze").addEventListener("click", analyze);
$("reset").addEventListener("click", (e) => { e.preventDefault(); reset(); });
$("frames").addEventListener("input", (e) => ($("frames-val").textContent = e.target.value));

const dz = $("dropzone");
dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("is-over"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("is-over"); }));
dz.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) { setMode("image"); setFile(item.getAsFile()); }
});

checkHealth();
setInterval(checkHealth, 30000);
// Clicking the video's own controls shouldn't reopen the file picker.
$("preview-video").addEventListener("click", (e) => e.preventDefault());
