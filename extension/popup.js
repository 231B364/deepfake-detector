const DEFAULT_API = "http://127.0.0.1:8000";
const $ = (id) => document.getElementById(id);

async function apiUrl() {
  const { apiUrl } = await chrome.storage.local.get("apiUrl");
  return (apiUrl || DEFAULT_API).replace(/\/+$/, "");
}

async function checkStatus() {
  const el = $("status"), text = $("status-text");
  try {
    const r = await fetch(`${await apiUrl()}/api/health`);
    const h = await r.json();
    el.className = `status ${h.model_loaded ? "ok" : "warn"}`;
    text.textContent = h.model_loaded ? `Connected · ${h.model}` : "API up, but no trained model";
  } catch {
    el.className = "status down";
    text.textContent = "API offline: start the server";
  }
}

function showResult(r) {
  if (!r) return;
  $("result").hidden = false;
  if (r.error) {
    $("label").className = "label ERROR";
    $("label").textContent = r.error;
    $("prob").textContent = "";
  } else {
    $("label").className = `label ${r.label}`;
    $("label").textContent = r.label;
    $("prob").textContent = `${(r.prob_fake * 100).toFixed(1)}% fake`;
  }
  $("source").textContent = r.srcUrl ? `Last checked: ${r.srcUrl}` : "";
}

$("file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("result").hidden = false;
  $("label").className = "label";
  $("label").textContent = "Analysing…";
  $("prob").textContent = "";
  const fr = new FileReader();
  fr.onload = () => {
    chrome.runtime.sendMessage({ type: "analyze-dataurl", dataUrl: fr.result, name: file.name }, (res) => {
      if (!res) return showResult({ error: "No response from extension" });
      showResult(res.ok ? { ...res.result, srcUrl: file.name } : { error: res.error });
    });
  };
  fr.readAsDataURL(file);
});

$("save").addEventListener("click", async () => {
  const v = $("api-url").value.trim();
  await chrome.storage.local.set({ apiUrl: v || DEFAULT_API });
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
