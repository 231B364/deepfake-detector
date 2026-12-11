# API + web app

`main.py` is a FastAPI server. It serves the web app (`static/`) at `/` and a JSON API under `/api/`.

## Run

From the **repository root** (not this folder):

```bash
python -m uvicorn api.main:app --reload --port 8000
```

- Web app: http://127.0.0.1:8000
- Interactive API docs (try requests in the browser): http://127.0.0.1:8000/docs

To make it reachable from other devices on your Wi-Fi (e.g. a phone during the demo), add `--host 0.0.0.0` and open `http://<your-laptop-IP>:8000`.

## Endpoints

| Method | Path | Input | Output |
|---|---|---|---|
| GET | `/api/health` | — | `model_loaded`, model name, validation metrics |
| POST | `/api/predict/image` | multipart `file`; `?gradcam=true` | `label` (REAL/FAKE/UNCERTAIN), `prob_fake`, `confidence`, `threshold`, `gradcam` (data URL) |
| POST | `/api/predict/video` | multipart `file`; `?num_frames=16` (1–64) | the same, plus `frames[]`, `fake_frame_ratio`, `max_prob_fake` |
| POST | `/api/reload` | — | Reloads the checkpoint from disk |

```bash
curl -F "file=@photo.jpg" "http://127.0.0.1:8000/api/predict/image?gradcam=false"
```

```python
import requests
r = requests.post("http://127.0.0.1:8000/api/predict/image", files={"file": open("photo.jpg", "rb")})
print(r.json())
```

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `DFD_MODEL` | `models/deepfake_detector.pt` | Checkpoint to serve |
| `DFD_FACE_CROP` | `0` | `1` = crop the largest face before classifying |
| `DFD_DEVICE` | `auto` | `cpu` / `cuda` / `mps` |

Limits: images up to 15 MB, videos up to 150 MB. Errors: `400` unreadable file, `413` too large, `503` no trained model.

## Web app

Plain HTML/CSS/JS in `static/`, with no build step and no npm. Edit the files and refresh the browser. It supports drag and drop, paste (Ctrl+V), image and video tabs, a Grad-CAM side-by-side view, a per-frame chart for videos, and dark mode.
