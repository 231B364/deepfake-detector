# 🔍 Deepfake & AI-Generated Image Detector

An end-to-end system that tells whether an **image or video is real or AI-generated / manipulated**, explains *why* with a heatmap, and works from a **web app**, a **REST API**, the **command line** and a **Chrome extension**.

> B.Tech CSE 8th-semester major project. The core idea is a **spatial + frequency fusion** model: a pretrained EfficientNet looks at the pixels, while a second branch looks at the image's Fourier spectrum, where image generators leave tell-tale upsampling artifacts.

![Web app showing a verdict](docs/images/web-image.png)

| Frequency view (what the model's frequency branch reads) | Video, frame by frame |
|---|---|
| ![frequency view](docs/images/web-frequency.png) | ![video](docs/images/web-video.png) |

| Chrome extension popup | Result card on any web page |
|---|---|
| ![extension popup](docs/images/extension-popup.png) | ![extension card](docs/images/extension-card.png) |

*(These screenshots come from the built-in demo model, which is trained on synthetic data. The web app and extension use a dark theme with the Archivo typeface, bundled so they work offline.)*

---

## Contents
1. [Features](#features)
2. [Project structure](#project-structure)
3. [Quick start: running in 5 minutes](#quick-start-running-in-5-minutes)
4. [Use a pretrained detector (no training)](#use-a-pretrained-detector-no-training)
5. [Train on a real dataset](#train-on-a-real-dataset)
6. [Training on a free GPU (Google Colab)](#training-on-a-free-gpu-google-colab)
7. [Evaluate](#evaluate)
8. [Use the detector](#use-the-detector) (CLI, web app, API, Chrome extension)
9. [The three models](#the-three-models)
10. [Tests](#tests) · [Docker](#docker) · [Put this on GitHub](#put-this-on-github) · [Working as a team](#working-as-a-team)
11. [Troubleshooting](#troubleshooting)
12. [Limitations & ethics](#limitations--ethics)

More docs: [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md) (timeline, experiments, report outline, viva questions) · [`docs/DATASETS.md`](docs/DATASETS.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Features

- **Three models:** CNN baseline → fine-tuned EfficientNet-B0 → **proposed frequency-fusion model**
- **Images and videos.** Videos are sampled frame by frame, with a per-frame chart.
- **Explainable:** switch between the original, a Grad-CAM **heatmap** of the regions that drove the decision, and the image's **frequency spectrum**, where generator artifacts show up as bright dots or grids.
- **Honest output:** probability, confidence, and an **UNCERTAIN** verdict instead of a forced guess
- **Robustness tests** against JPEG compression, blur, resizing and noise (one flag)
- **Report-ready outputs:** metrics JSON, confusion matrix, ROC curve, training curves, robustness chart
- **FastAPI backend** with interactive docs at `/docs`
- **Chrome extension:** right-click any image on any website → instant verdict
- **Optional face cropping** for face-swap deepfakes
- **Docker**, **pytest** suite, and one-command **quickstart** scripts for Windows / macOS / Linux

---

## Project structure

```
deepfake-detector/
├── deepfake_detector/        # Core ML package
│   ├── data.py               #   dataset loading + augmentations
│   ├── models.py             #   simple_cnn, efficientnet_b0, freq_fusion
│   ├── train.py              #   training loop (early stopping, best-checkpoint, curves)
│   ├── evaluate.py           #   metrics, ROC, confusion matrix, robustness study
│   ├── predict.py            #   Predictor class + CLI for images / folders / videos
│   ├── pretrained.py         #   ready-made Smaug detector (--backend pretrained)
│   ├── gradcam.py            #   Grad-CAM explanations
│   ├── faces.py              #   optional face cropping (OpenCV)
│   ├── metrics.py, checkpoint.py, utils.py
├── api/
│   ├── main.py               # FastAPI server
│   └── static/               # web app (HTML/CSS/JS, no build step)
├── extension/                # Chrome extension (Manifest V3)
├── scripts/
│   ├── make_demo_dataset.py  # synthetic data for a 2-minute test run
│   ├── download_dataset.py   # CIFAKE / 140k faces from Kaggle
│   ├── prepare_dataset.py    # split your own images into train/val/test
│   └── extract_frames.py     # video datasets → face-crop images
├── tests/                    # pytest suite (20 tests)
├── docs/                     # project guide, datasets, architecture, screenshots
├── models/                   # trained checkpoint goes here (not committed to Git)
├── data/ runs/ outputs/      # datasets, training runs, evaluation results (not committed)
├── quickstart.sh / .bat      # one-command demo
├── start_pretrained.sh / .bat # web app with the pretrained detector
├── requirements.txt, requirements-dev.txt, requirements-pretrained.txt
└── Dockerfile, docker-compose.yml
```

---

## Quick start: running in 5 minutes

**You need:** Python **3.9–3.12** ([python.org](https://www.python.org/downloads/); on Windows tick *"Add Python to PATH"*), Git, and about 3 GB of free disk space (mostly PyTorch). No GPU needed for the demo.

### Option A: one command

```bash
# Windows: double-click quickstart.bat, or in Command Prompt:
quickstart.bat

# macOS / Linux:
bash quickstart.sh
```

It creates a virtual environment, installs everything, generates a synthetic demo dataset, trains a small model (about 2–4 minutes on a laptop CPU), evaluates it and starts the web app. Then open **http://127.0.0.1:8000**.

### Option B: step by step (recommended, so you understand each part)

**1. Create and activate a virtual environment**

```bash
# Windows (Command Prompt)
python -m venv .venv
.venv\Scripts\activate

# Windows (PowerShell): if activation is blocked, first run:
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

You should now see `(.venv)` at the start of your prompt. **Activate it every time you open a new terminal.**

**2. Install dependencies**

```bash
pip install --upgrade pip
pip install -r requirements-dev.txt
```

> 💡 Have an NVIDIA GPU? Install the CUDA build of PyTorch first, using the command from [pytorch.org/get-started](https://pytorch.org/get-started/locally/), then run the line above.

**3. Make the demo dataset, then train, evaluate and predict**

All commands run **from the repository root** (the folder with this README).

```bash
python scripts/make_demo_dataset.py --out data/demo

python -m deepfake_detector.train --data-dir data/demo --model simple_cnn --img-size 128 --epochs 5

python -m deepfake_detector.evaluate --data-dir data/demo --out-dir outputs/eval_demo --robustness

python -m deepfake_detector.predict data/demo/test/fake/fake_00000.png data/demo/test/real/real_00000.png
```

**4. Start the web app**

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Open **http://127.0.0.1:8000** and drop in an image. The API docs are at **http://127.0.0.1:8000/docs**.

✅ If all of that works, your setup is correct. Now train on real data 👇

---

## Use a pretrained detector (no training)

The demo model only knows the synthetic demo data, so it calls almost every real-world AI image "real". Even a model trained on CIFAKE (32 px, older Stable Diffusion) struggles with today's generators. To check real images right away, use the **pretrained backend**: [abacusai/Smaug-AI-Image-Detector](https://huggingface.co/abacusai/Smaug-AI-Image-Detector) (Apache-2.0), an open-source detector trained on current generators such as GPT Image, Nano Banana, Midjourney 7 and FLUX.2. It scores up to three 528 px crops at native resolution and runs on a GPU, Apple Silicon or a plain CPU (about 1 GB).

```bash
# Windows: double-click start_pretrained.bat   |   macOS / Linux: bash start_pretrained.sh
# (installs the extra packages, then starts the web app with the pretrained detector)

# Or by hand, with the venv active:
pip install -r requirements-pretrained.txt
python -m deepfake_detector.predict photo.jpg --backend pretrained          # add --fast for 1 crop
python -m deepfake_detector.evaluate --data-dir data/custom --backend pretrained --robustness

# Web app / API / Chrome extension:
set DFD_BACKEND=pretrained && python -m uvicorn api.main:app --port 8000      # Windows (Command Prompt)
DFD_BACKEND=pretrained python -m uvicorn api.main:app --port 8000             # macOS / Linux
```

The first run downloads the weights (~1 GB) from Hugging Face and caches them. The model's code is pinned to a fixed commit in `deepfake_detector/pretrained.py`. Grad-CAM heatmaps are only available for models you train yourself; the spectrum view works with both.

**For the report:** run `evaluate` with `--backend pretrained` and with your own checkpoint on the same test set (ideally your own photos plus images from recent generators, see `docs/DATASETS.md` section 2) and compare them. The pretrained model's accuracy figures come from its publisher; measure it on your own data before quoting numbers.

---

## Train on a real dataset

The demo data only proves the pipeline works. For real results use **CIFAKE** first (details and alternatives are in [`docs/DATASETS.md`](docs/DATASETS.md)):

```bash
# 1. Get the data (Kaggle API, or add --zip path/to/archive.zip if you downloaded it in the browser)
python scripts/download_dataset.py --name cifake
#    On a laptop CPU, take a subset:  --max-per-class 5000

# 2. Train (pretrained EfficientNet downloads ImageNet weights automatically the first time)
python -m deepfake_detector.train --data-dir data/cifake --model efficientnet_b0 --epochs 10

# 3. Train the proposed model
python -m deepfake_detector.train --data-dir data/cifake --model freq_fusion --epochs 10
```

Useful training options:

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `efficientnet_b0` | `simple_cnn`, `efficientnet_b0` or `freq_fusion` |
| `--img-size` | 224 | input resolution (use 128 to train faster on CPU) |
| `--epochs` / `--patience` | 10 / 3 | max epochs / stop early after N epochs without improvement |
| `--batch-size` | 32 | lower it (16, 8) if you get out-of-memory errors |
| `--lr` | 3e-4 | learning rate (AdamW, cosine schedule) |
| `--limit-train` / `--limit-val` | all | use a balanced random subset for quick experiments |
| `--no-pretrained` | off | don't download ImageNet weights |
| `--export` | `models/deepfake_detector.pt` | where the best model is copied for the API / predict |

Each run saves `best.pt`, `last.pt`, `history.json`, `summary.json` and `training_curves.png` in `runs/<run-name>/`.

> ⚠️ The **latest** training run always overwrites `models/deepfake_detector.pt`. To keep several models, pass `--export models/<name>.pt`, then point the tools at it with `--checkpoint` (CLI) or `DFD_MODEL` (API).

---

## Training on a free GPU (Google Colab)

Training EfficientNet on 100k images is slow on a laptop. Use Colab (free T4 GPU): **Runtime → Change runtime type → T4 GPU**, then run these cells:

```python
!git clone https://github.com/<your-username>/deepfake-detector.git
%cd deepfake-detector
!pip install -q -r requirements-dev.txt

# Upload your kaggle.json when prompted
from google.colab import files; files.upload()
!mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

!python scripts/download_dataset.py --name cifake
!python -m deepfake_detector.train --data-dir data/cifake --model freq_fusion --epochs 10 --num-workers 2
!python -m deepfake_detector.evaluate --data-dir data/cifake --robustness

# Download the trained model to your computer, then put it in models/
files.download("models/deepfake_detector.pt")
```

Colab deletes files when the session ends, so download your model and `outputs/` folder, or mount Google Drive. Kaggle Notebooks (free P100/T4) work the same way.

---

## Evaluate

```bash
python -m deepfake_detector.evaluate --data-dir data/cifake --robustness
```

This prints a Markdown table you can paste into your report, and saves `metrics.json`, `confusion_matrix.png`, `roc_curve.png`, `robustness.json` and `robustness.png` in `outputs/eval/` (change it with `--out-dir`). Use `--checkpoint` to evaluate a specific model, and `--split val` to evaluate on validation data.

Demo-model results from our test run (**synthetic data, for checking the pipeline only, not project results**):

| Condition | Accuracy | ROC-AUC | F1 |
|---|---|---|---|
| clean | 1.000 | 1.000 | 1.000 |
| JPEG quality 75 | 0.970 | 1.000 | 0.971 |
| JPEG quality 50 | 0.955 | 1.000 | 0.957 |
| Gaussian blur | 0.940 | 1.000 | 0.943 |
| Resize 0.5× | 0.895 | 0.997 | 0.905 |
| Gaussian noise | 0.655 | 0.974 | 0.473 |

Even on toy data you can see the effect your report should discuss: **noise hides the generator's fingerprint**, so fakes start to look real. Accuracy falls while AUC stays high, which means the ranking still works but the threshold is no longer right.

| Training curves (demo) | Robustness (demo) |
|---|---|
| ![](docs/images/demo-training-curves.png) | ![](docs/images/demo-robustness.png) |

---

## Use the detector

### 1. Command line

```bash
python -m deepfake_detector.predict photo.jpg                          # one image
python -m deepfake_detector.predict my_folder/ --gradcam-dir outputs/gc # a folder + heatmaps
python -m deepfake_detector.predict clip.mp4 --frames 24                # a video
python -m deepfake_detector.predict face.jpg --face-crop --json         # crop face, JSON output
```

Example output:
```
     FAKE  P(fake)=0.962  confidence=88%  photo.jpg
     REAL  P(fake)=0.041  confidence=95%  holiday.jpg
UNCERTAIN  P(fake)=0.533  confidence=54%  edited.png
```

### 2. Web app

```bash
python -m uvicorn api.main:app --reload --port 8000
```
Open http://127.0.0.1:8000. Drop in an image or video, browse for one, or **paste an image (Ctrl+V)**. It works out whether the file is an image or a video by itself. For images, switch between **Original**, **Heatmap** and **Frequency** under the picture. For videos, select any frame in the strip to jump to it. The top right shows which model is loaded.

Settings (environment variables):

| Variable | Default | Purpose |
|---|---|---|
| `DFD_MODEL` | `models/deepfake_detector.pt` | which checkpoint to serve |
| `DFD_FACE_CROP` | `0` | `1` = crop the largest face first (for face-swap models) |
| `DFD_DEVICE` | `auto` | `cpu`, `cuda` or `mps` |

```bash
# Windows (Command Prompt)
set DFD_MODEL=models\cifake_fusion.pt && python -m uvicorn api.main:app --port 8000
# macOS / Linux
DFD_MODEL=models/cifake_fusion.pt python -m uvicorn api.main:app --port 8000
```

After retraining, either restart the server or call `POST /api/reload`.

### 3. REST API

```bash
curl http://127.0.0.1:8000/api/health
curl -F "file=@photo.jpg" "http://127.0.0.1:8000/api/predict/image"
curl -F "file=@photo.jpg" "http://127.0.0.1:8000/api/predict/image?gradcam=true&spectrum=true"
curl -F "file=@clip.mp4"  "http://127.0.0.1:8000/api/predict/video?num_frames=16&thumbnails=true"
```

```json
{ "label": "FAKE", "prob_fake": 0.9314, "confidence": 0.7771, "threshold": 0.5,
  "filename": "photo.jpg", "width": 1024, "height": 768, "model": "freq_fusion" }
```

The full reference is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#api-reference), or try it live at `/docs`.

### 4. Chrome extension

1. Start the API server (step 2 above).
2. Open `chrome://extensions` and switch on **Developer mode** (top right).
3. Click **Load unpacked** and select the `extension/` folder.
4. Right-click any image on any website → **"Check image for AI generation"**. A result card appears on the page.
5. Click the extension icon to upload an image, see the last result, or change the API URL (for example, if you deploy the API online).

See [`extension/README.md`](extension/README.md) for details.

---

## The three models

| `--model` | Idea | Params | When to use |
|---|---|---|---|
| `simple_cnn` | 4-block CNN trained from scratch | 1.2 M | Demos, CPU-only, baseline row in the report |
| `efficientnet_b0` | ImageNet-pretrained EfficientNet-B0, fine-tuned | 4.0 M | Strong baseline |
| `freq_fusion` ⭐ | EfficientNet-B0 (pixels) + CNN on the log-Fourier spectrum, fused | 4.7 M | **Proposed method**: compare it against the other two |

Why the frequency branch helps, plus diagrams: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The 20 tests cover data loading, all three models, metrics, training, evaluation, image and video prediction, Grad-CAM, the pretrained backend (with a stand-in model, so no download is needed), and every API endpoint. Run them before every push.

---

## Docker

Serve the API and web app without installing Python packages locally:

```bash
# put your trained model at models/deepfake_detector.pt first
docker compose up --build
# open http://127.0.0.1:8000
```

The same image can be deployed to Render, Railway, Google Cloud Run or a Hugging Face Space (Docker type).

---

## Put this on GitHub

You received this project as a zip file. To publish it as your team's repository:

1. On github.com click **New repository**, name it `deepfake-detector`, and **don't** add a README, .gitignore or license (they're already here).
2. In the unzipped folder:

```bash
git init            # skip if the folder already has a .git folder (the zip includes one)
git add .
git commit -m "Initial commit"      # skip if there's nothing to commit
git branch -M main
git remote add origin https://github.com/<your-username>/deepfake-detector.git
git push -u origin main
```

3. Add your teammates: **Settings → Collaborators → Add people**.

Datasets, `runs/`, `outputs/` and `*.pt` models are deliberately **not** pushed (`.gitignore`), because they're too big for Git. Share trained models through Google Drive or GitHub Releases.

## Working as a team

```bash
git checkout -b feature/robustness-eval   # one branch per task
# ...edit, run tests...
git add . && git commit -m "Add blur levels to robustness eval"
git push -u origin feature/robustness-eval
# open a Pull Request on GitHub → a teammate reviews → merge into main
git checkout main && git pull              # start the next task from an up-to-date main
```

Who-does-what suggestions and a week-by-week plan are in [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | Reinstall Python with *Add to PATH* ticked, or use `py` instead of `python` |
| `No module named deepfake_detector` / `api` | Run commands from the **repository root**, with the venv activated |
| `Checkpoint not found: models/deepfake_detector.pt` | Train a model first (Quick start, step 3), or pass `--checkpoint` / set `DFD_MODEL` |
| Web app shows "No trained model yet" | Same as above, then restart the server or `POST /api/reload` |
| Warning *"Could not download ImageNet weights"* | No internet or a firewall (college Wi-Fi often blocks it). Retry on another network, or use `--no-pretrained` (lower accuracy) |
| `CUDA out of memory` | Lower `--batch-size` (16 or 8) or `--img-size` |
| Training very slow | Use `--img-size 128`, `--limit-train 10000`, or train on Colab |
| Windows: `DataLoader` worker errors | Add `--num-workers 0` |
| Pretrained backend: `needs extra packages` | `pip install -r requirements-pretrained.txt` |
| Pretrained backend: download fails | Needs internet access to huggingface.co the first time; afterwards it runs from the cache |
| Every real-world AI image comes out "REAL" | You're using the demo model. Train on real data, or use the pretrained backend |
| PowerShell won't activate the venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use Command Prompt |
| Video: "Could not open video" | Re-encode to MP4 (H.264), e.g. `ffmpeg -i in.mov out.mp4` |
| Extension says "API offline" | Start the server; check the API URL in the extension's Settings |
| Port 8000 already in use | Use `--port 8001`, and update the extension's API URL |

---

## Limitations & ethics

- The output is a **probability, not proof**. Never use it as the only evidence against a person or a piece of content.
- Detectors trained on one generator often **generalise poorly** to new ones. Test this (Experiment 3 in the project guide) and report it honestly.
- Heavy compression, resizing, screenshots and adversarial edits can fool it.
- Only use datasets under their licences, and respect the access terms of FaceForensics++ and Celeb-DF.

## License

MIT. See [LICENSE](LICENSE).
