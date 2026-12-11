# Datasets

Every dataset must end up in this layout (the scripts do it for you):

```
data/<name>/
├── train/  real/  fake/
├── val/    real/  fake/
└── test/   real/  fake/
```

Folder names are case-insensitive (`REAL`/`FAKE` work too). Label convention: **real = 0, fake = 1**.

| Dataset | What's inside | Size | Use it for | How to get it |
|---|---|---|---|---|
| **demo** (synthetic) | Generated shapes; fakes carry GAN-style upsampling artifacts | 1,200 images, 128 px | Checking that everything runs | `python scripts/make_demo_dataset.py` |
| **CIFAKE** ⭐ start here | Real CIFAR-10 photos vs. Stable Diffusion images | 120k images, 32 px | First real results, fast to train | Kaggle (below) |
| **140k Real and Fake Faces** | Real FFHQ faces vs. StyleGAN faces | 140k images, 256 px | Face-focused results | Kaggle (below) |
| **Your own collection** | Your photos + images from Midjourney / DALL-E / SD / Gemini | any | Generalisation test (good for the report!) | `scripts/prepare_dataset.py` |
| **Celeb-DF v2 / FaceForensics++ / DFDC** | Face-swap deepfake *videos* | 10-500 GB | Video deepfakes (advanced) | Request access from the authors; then `scripts/extract_frames.py` |

> ⚠️ The demo dataset is only for testing the pipeline. **Never report demo numbers as project results.**

---

## 1. Kaggle datasets (CIFAKE, 140k faces)

### Option A: Kaggle API (good for Colab and servers)

1. Create a free account on kaggle.com.
2. Go to **Settings → API → Create New Token**. This downloads `kaggle.json`.
3. Put it where the Kaggle tool looks for it:
   - Windows: `C:\Users\<you>\.kaggle\kaggle.json`
   - macOS / Linux: `~/.kaggle/kaggle.json`, then run `chmod 600 ~/.kaggle/kaggle.json`
4. Install the tool and download:

```bash
pip install kaggle
python scripts/download_dataset.py --name cifake
python scripts/download_dataset.py --name faces140k
```

> Never commit `kaggle.json` to GitHub. It's already in `.gitignore`.

### Option B: download in the browser (no API key)

1. Open the dataset page and click **Download**:
   - CIFAKE: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
   - 140k faces: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
2. Then organise the zip:

```bash
python scripts/download_dataset.py --name cifake --zip "C:\Users\<you>\Downloads\archive.zip"
```

### Smaller subsets for laptops

Training on all 100k+ images on a laptop CPU is slow. Use a subset while developing:

```bash
python scripts/download_dataset.py --name cifake --max-per-class 5000
```

That keeps 5,000 train images per class and 1,000 per class for val and test. You can also cap images at training time with `--limit-train 10000 --limit-val 2000`.

CIFAKE has no validation split, so the script moves 10% of train into `val/` (`--val-fraction`).

---

## 2. Your own images

Collect real photos (your phone, Unsplash, etc.) and AI images (generate them with several different tools) into two folders, then:

```bash
python scripts/prepare_dataset.py --real-dir my_real --fake-dir my_fake --out data/custom
```

This makes a 70 / 15 / 15 train/val/test split. A great experiment for the report: **train on CIFAKE, test on `data/custom`**. That shows how well the model generalises to generators it never saw:

```bash
python -m deepfake_detector.evaluate --data-dir data/custom --out-dir outputs/eval_custom
```

---

## 3. Video deepfake datasets (advanced)

1. Request access (academic use; your guide may need to sign the form):
   - Celeb-DF v2: https://github.com/yuezunli/celeb-deepfakeforensics
   - FaceForensics++: https://github.com/ondyari/FaceForensics
2. Put real videos in one folder and fake videos in another, then extract face crops:

```bash
python scripts/extract_frames.py --real-videos videos/real --fake-videos videos/fake \
    --out data/celebdf --frames-per-video 10 --face-crop
```

3. Train with `--model efficientnet_b0` or `freq_fusion`, and run the API with `DFD_FACE_CROP=1` so uploads get cropped the same way.

**Why the script splits by video, not by frame:** frames from the same video look almost identical. If some frames are in train and others in test, the model "recognises" the video instead of detecting the fake, and accuracy looks far better than it really is. This is called **data leakage**, and examiners often ask about it.
