// Service worker: adds a right-click menu on images, sends the image to the
// local API and shows the verdict as a small card on the page.

const DEFAULT_API = "http://127.0.0.1:8000";
const MENU_ID = "dfd-check-image";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: MENU_ID,
    title: "Check image for deepfake / AI generation",
    contexts: ["image"],
  });
});

async function getApiUrl() {
  const { apiUrl } = await chrome.storage.local.get("apiUrl");
  return (apiUrl || DEFAULT_API).replace(/\/+$/, "");
}

// Fetch the image bytes. Try from the extension first (works for most sites
// thanks to host_permissions); if that fails (blob: URLs, sites that need the
// page's cookies) fetch it from inside the page instead.
async function fetchImageBlob(srcUrl, tabId) {
  if (!srcUrl.startsWith("blob:")) {
    try {
      const r = await fetch(srcUrl);
      if (r.ok) return await r.blob();
    } catch (_) { /* fall through */ }
  }
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId },
    func: async (url) => {
      const r = await fetch(url);
      const b = await r.blob();
      return await new Promise((res) => {
        const fr = new FileReader();
        fr.onload = () => res(fr.result);
        fr.readAsDataURL(b);
      });
    },
    args: [srcUrl],
  });
  return await (await fetch(result)).blob();
}

async function analyzeBlob(blob, filename = "image") {
  const api = await getApiUrl();
  const form = new FormData();
  const ext = (blob.type.split("/")[1] || "png").replace("jpeg", "jpg").replace("svg+xml", "svg");
  form.append("file", blob, `${filename}.${ext}`);
  let r;
  try {
    r = await fetch(`${api}/api/predict/image`, { method: "POST", body: form });
  } catch (e) {
    throw new Error(`Cannot reach the API at ${api}. Is the server running?`);
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `API error ${r.status}`);
  return data;
}

// Injected into the page to draw/update a result card. Must be self-contained.
function renderCard(payload) {
  const ID = "__dfd_result_card__";
  const esc = (v) => String(v).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  let card = document.getElementById(ID);
  if (!card) {
    card = document.createElement("div");
    card.id = ID;
    card.style.cssText = [
      "position:fixed", "top:16px", "right:16px", "z-index:2147483647", "width:300px",
      "font:14px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif", "color:#1b1e2b",
      "background:#fff", "border:1px solid #e3e5ee", "border-radius:14px",
      "box-shadow:0 10px 30px rgba(0,0,0,.18)", "padding:14px 16px",
    ].join(";");
    document.documentElement.appendChild(card);
  }
  const colors = { REAL: "#12a150", FAKE: "#dc3545", UNCERTAIN: "#d98a00" };
  const close = '<button id="__dfd_close__" style="position:absolute;top:8px;right:10px;border:0;background:none;font-size:18px;cursor:pointer;color:#6b7085">×</button>';
  card.style.position = "fixed";
  if (payload.state === "loading") {
    card.innerHTML = `${close}<b>Deepfake Detector</b><div style="margin-top:6px;color:#6b7085">Analysing image…</div>`;
  } else if (payload.state === "error") {
    card.innerHTML = `${close}<b>Deepfake Detector</b><div style="margin-top:6px;color:#dc3545">${esc(payload.message)}</div>`;
  } else {
    const d = payload.result;
    const c = colors[d.label] || "#1b1e2b";
    const pct = (d.prob_fake * 100).toFixed(1);
    card.innerHTML = `${close}
      <div style="font-size:12px;color:#6b7085">Deepfake Detector</div>
      <div style="font-size:22px;font-weight:800;letter-spacing:.05em;color:${c};margin:4px 0">${esc(d.label)}</div>
      <div>Probability fake: <b>${pct}%</b> · confidence ${Math.round(d.confidence * 100)}%</div>
      <div style="position:relative;height:8px;border-radius:99px;margin:10px 0 4px;background:linear-gradient(90deg,#d6f2e2,#f1f2f6 50%,#f9d7db)">
        <div style="position:absolute;top:-3px;left:calc(${pct}% - 2px);width:4px;height:14px;background:#1b1e2b;border-radius:2px"></div>
      </div>
      <div style="font-size:11px;color:#6b7085">Model: ${esc(d.model)} · this is an estimate, not proof</div>`;
  }
  card.querySelector("#__dfd_close__").onclick = () => card.remove();
  if (payload.state !== "loading") {
    clearTimeout(window.__dfdTimer);
    window.__dfdTimer = setTimeout(() => card && card.remove(), 15000);
  }
}

async function showCard(tabId, payload) {
  try {
    await chrome.scripting.executeScript({ target: { tabId }, func: renderCard, args: [payload] });
  } catch (_) {
    // Some pages (chrome://, the Web Store) can't be scripted: results are still in the popup.
  }
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_ID || !tab) return;
  await showCard(tab.id, { state: "loading" });
  try {
    const blob = await fetchImageBlob(info.srcUrl, tab.id);
    const result = await analyzeBlob(blob, "web-image");
    await chrome.storage.local.set({ lastResult: { ...result, srcUrl: info.srcUrl, at: Date.now() } });
    await showCard(tab.id, { state: "done", result });
  } catch (e) {
    await chrome.storage.local.set({ lastResult: { error: e.message, srcUrl: info.srcUrl, at: Date.now() } });
    await showCard(tab.id, { state: "error", message: e.message });
  }
});

// The popup asks the worker to analyse uploaded files too, so there is one code path.
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg && msg.type === "analyze-dataurl") {
    fetch(msg.dataUrl)
      .then((r) => r.blob())
      .then((b) => analyzeBlob(b, msg.name || "upload"))
      .then(async (result) => {
        await chrome.storage.local.set({ lastResult: { ...result, srcUrl: msg.name, at: Date.now() } });
        sendResponse({ ok: true, result });
      })
      .catch((e) => sendResponse({ ok: false, error: e.message }));
    return true; // async response
  }
});
