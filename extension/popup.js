const DEFAULT_API = "http://127.0.0.1:8000";
const $ = (id) => document.getElementById(id);
const MODEL_NAMES = { simple_cnn: "Simple CNN", efficientnet_b0: "EfficientNet-B0", freq_fusion: "Frequency fusion", smaug_pretrained: "Smaug (pretrained)" };
const VERDICT = {
  REAL: ["Likely real", "real"],
  FAKE: ["Likely AI-generated", "fake"],
  UNCERTAIN: ["Can't tell", "unsure"],
};

async function apiUrl() {
  const { apiUrl } = await chrome.storage.local.get("apiUrl");
  return (apiUrl || DEFAULT_API).replace(/\/+$/, "");
}

async function checkStatus() {
  const el = $("status");
  const text = $("status-text");
  try {
    const h = await (await fetch(`${await apiUrl()}/api/health`)).json();
    el.dataset.state = h.model_loaded ? "ready" : "missing";
    text.textContent = h.model_loaded
      ? `Connected, using ${MODEL_NAMES[h.model] || h.model}`
      : "Connected, but no model is trained yet";
  } catch {
    el.dataset.state = "offline";
    text.textContent = "Can't reach the server. Start it, then reopen this popup.";
  }
}

function showResult(r) {
  if (!r) return;
  $("result").hidden = false;
  const verdict = $("verdict");
  if (r.error) {
    verdict.dataset.tone = "error";
    verdict.textContent = "That image couldn't be checked";
    $("detail").textContent = r.error;
  } else {
    const [label, tone] = VERDICT[r.label] || VERDICT.UNCERTAIN;
    verdict.dataset.tone = tone;
    verdict.textContent = label;
    $("detail").textContent = `${(r.prob_fake * 100).toFixed(1)}% chance of being AI-generated (cut-off ${(r.threshold * 100).toFixed(0)}%).`;
  }
  $("source").textContent = r.srcUrl ? `Last checked: ${r.srcUrl}` : "";
}

$("file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("result").hidden = false;
  $("verdict").dataset.tone = "";
  $("verdict").textContent = "Checking…";
  $("detail").textContent = file.name;
  $("source").textContent = "";
  const reader = new FileReader();
  reader.onload = () => {
    chrome.runtime.sendMessage({ type: "analyze-dataurl", dataUrl: reader.result, name: file.name }, (res) => {
      if (!res) return showResult({ error: "The extension didn't respond. Reload it in chrome://extensions." });
      showResult(res.ok ? { ...res.result, srcUrl: file.name } : { error: res.error });
    });
  };
  reader.readAsDataURL(file);
  e.target.value = "";
});

$("settings").addEventListener("submit", async (e) => {
  e.preventDefault();
  await chrome.storage.local.set({ apiUrl: $("api-url").value.trim() || DEFAULT_API });
  $("saved").hidden = false;
  setTimeout(() => ($("saved").hidden = true), 1500);
  checkStatus();
});

(async () => {
  $("api-url").value = await apiUrl();
  const { lastResult } = await chrome.storage.local.get("lastResult");
  showResult(lastResult);
  checkStatus();
})();
