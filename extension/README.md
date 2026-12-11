# Chrome extension

Right-click any image on any website and see whether it looks AI-generated. The extension sends the image to **your** Deepfake Detector API (local or deployed), so nothing goes to third parties.

## Install (developer mode)

1. Start the API from the repository root:
   ```bash
   python -m uvicorn api.main:app --port 8000
   ```
2. Open `chrome://extensions` (Edge: `edge://extensions`, Brave: `brave://extensions`).
3. Turn on **Developer mode**.
4. Click **Load unpacked** and choose this `extension/` folder.
5. Pin the extension (puzzle-piece icon → pin).

## Use

- **Right-click an image → "Check image for deepfake / AI generation".** A result card appears in the top-right corner of the page and disappears after 15 seconds.
- **Click the toolbar icon** to see the API status and the last result, upload an image from your computer, or change the **API URL** under *Settings* (e.g. `https://your-app.onrender.com` after deployment).

## How it works

| File | Role |
|---|---|
| `manifest.json` | Manifest V3: permissions for context menus, storage, scripting and all URLs (to download images) |
| `background.js` | Service worker: creates the menu, fetches the image (from the page if needed, e.g. `blob:` URLs), POSTs it to `/api/predict/image`, injects the result card |
| `popup.html/.js/.css` | Toolbar popup: status, upload, last result, settings |
| `icons/` | Extension icons |

## Troubleshooting

- **"Cannot reach the API"**: the server isn't running, or the API URL in Settings is wrong.
- **No card on some pages**: Chrome blocks extensions on `chrome://` pages and the Web Store. The result is still shown in the popup.
- **Changed the code?** Click the ↻ reload button on the extension's card in `chrome://extensions`.
