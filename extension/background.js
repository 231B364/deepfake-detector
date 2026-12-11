// Service worker: adds a right-click menu on images, sends the image to the
// local API and shows the verdict as a small card on the page.

const DEFAULT_API = "http://127.0.0.1:8000";
const MENU_ID = "dfd-check-image";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: MENU_ID,
    title: "Check image for AI generation",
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
    throw new Error(`Can't reach the server at ${api}. Start it, then try again.`);
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `API error ${r.status}`);
  return data;
}

// Injected into the page to draw/update a result card. Must be self-contained.
function renderCard(payload) {
  const ID = "__dfd_result_card__";
  const esc = (v) => String(v).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  if (payload.fontUrl && !window.__dfdFont) {
    try {
      const face = new FontFace("DFD Archivo", `url(${payload.fontUrl})`, { weight: "100 900", stretch: "62% 125%" });
      document.fonts.add(face);
      face.load().catch(() => {});
      window.__dfdFont = true;
    } catch (_) { /* system font fallback */ }
  }
  let card = document.getElementById(ID);
  if (!card) {
    card = document.createElement("div");
    card.id = ID;
    card.setAttribute("role", "status");
    card.style.cssText = [
      "position:fixed", "top:16px", "right:16px", "z-index:2147483647", "width:300px",
      "box-sizing:border-box", "padding:16px 18px 14px",
      "font:13.5px/1.5 'DFD Archivo',system-ui,-apple-system,'Segoe UI',sans-serif",
      "font-variant-numeric:tabular-nums", "color:#e4e8ef", "text-align:left",
      "background:#151a23", "border:1px solid #2c3546", "border-radius:8px",
      "box-shadow:0 18px 40px rgba(5,8,14,.55)",
    ].join(";");
    document.documentElement.appendChild(card);
  }
  const tones = { REAL: ["Likely real", "#5ed3a5"], FAKE: ["Likely AI-generated", "#ff7a93"], UNCERTAIN: ["Can't tell", "#efc15a"] };
  const head = '<div style="display:flex;justify-content:space-between;align-items:center;color:#8b95a7;font-size:12px">' +
    '<span>Deepfake Detector</span>' +
    '<button id="__dfd_close__" aria-label="Close" style="all:unset;cursor:pointer;color:#8b95a7;font-size:18px;line-height:1;padding:0 2px">×</button></div>';
  if (payload.state === "loading") {
    card.innerHTML = `${head}<div style="margin-top:8px">Checking this image…</div>`;
  } else if (payload.state === "error") {
    card.innerHTML = `${head}<div style="margin-top:8px;color:#ff7a93;font-weight:650">That image couldn't be checked</div>` +
      `<div style="margin-top:4px;color:#8b95a7">${esc(payload.message)}</div>`;
  } else {
    const d = payload.result;
    const [word, color] = tones[d.label] || tones.UNCERTAIN;
    const p = Math.max(0, Math.min(100, d.prob_fake * 100));
    const t = Math.max(0, Math.min(100, d.threshold * 100));
    card.innerHTML = `${head}
      <div style="margin-top:8px;font-size:24px;line-height:1.05;font-weight:820;font-stretch:116%;letter-spacing:-.02em;color:${color}">${esc(word)}</div>
      <div style="margin-top:6px">${p.toFixed(1)}% chance of being AI-generated.</div>
      <div style="position:relative;height:10px;margin:14px 0 6px">
        <span style="position:absolute;top:3px;left:0;width:${t}%;height:4px;background:rgba(94,211,165,.4);border-radius:2px 0 0 2px"></span>
        <span style="position:absolute;top:3px;right:0;width:${100 - t}%;height:4px;background:rgba(255,122,147,.4);border-radius:0 2px 2px 0"></span>
        <span style="position:absolute;top:-3px;bottom:-3px;left:${t}%;width:1px;background:#8b95a7"></span>
        <span style="position:absolute;top:-5px;left:calc(${p}% - 2px);width:4px;height:20px;border-radius:2px;background:#e4e8ef;box-shadow:0 0 0 3px #151a23"></span>
      </div>
      <div style="display:flex;justify-content:space-between;color:#8b95a7;font-size:11.5px"><span>Real</span><span>AI-generated</span></div>
      <div style="margin-top:10px;padding-top:10px;border-top:1px solid #1f2632;color:#8b95a7;font-size:11.5px">A probability, not proof.</div>`;
  }
  card.querySelector("#__dfd_close__").onclick = () => card.remove();
  clearTimeout(window.__dfdTimer);
  if (payload.state !== "loading") {
    window.__dfdTimer = setTimeout(() => card && card.remove(), 15000);
  }
}

async function showCard(tabId, payload) {
  try {
    const fontUrl = chrome.runtime.getURL("fonts/archivo-variable.woff2");
    await chrome.scripting.executeScript({ target: { tabId }, func: renderCard, args: [{ ...payload, fontUrl }] });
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
