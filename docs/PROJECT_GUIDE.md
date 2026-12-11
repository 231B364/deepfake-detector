# Project Guide: plan, experiments, report and viva

This file is for the **team**, not the code. Use it for the synopsis, weekly reviews, the final report and the viva.

---

## 1. Synopsis material

**Title:** Detecting AI-Generated and Manipulated Images and Videos Using Spatial–Frequency Fusion and Explainable Deep Learning

**Abstract (draft, about 150 words):**
Generative models such as GANs and diffusion models now produce images that humans cannot reliably tell apart from real photographs. This enables misinformation, fraud and impersonation. This project builds an end-to-end system that detects AI-generated and manipulated media. We propose a dual-branch classifier: an ImageNet-pretrained EfficientNet-B0 learns spatial cues, while a lightweight CNN learns from the image's Fourier spectrum, where generator upsampling leaves characteristic artifacts. The two feature sets are fused for the final decision. Grad-CAM heatmaps make each decision interpretable. The model is evaluated on public benchmarks (CIFAKE, 140k Real and Fake Faces) using accuracy, F1 and ROC-AUC, and its robustness to JPEG compression, blur, resizing and noise is measured. The system is deployed as a REST API with a web interface and a Chrome extension, so users can check images directly while browsing.

**Problem statement:** Existing detectors are usually research code. They are hard to use, give no explanation, and their accuracy collapses when images are compressed or come from unseen generators. People need a usable, explainable and robust tool.

**Objectives:**
1. Build and compare three detectors: a CNN baseline, a fine-tuned EfficientNet-B0, and the proposed spatial–frequency fusion model.
2. Achieve high accuracy and ROC-AUC on public benchmarks.
3. Measure robustness to real-world degradations and generalisation to unseen generators.
4. Explain predictions with Grad-CAM.
5. Deploy as an API, a web app and a browser extension, with video support.

**Novelty / contribution (what to emphasise):** frequency-domain fusion · robustness study · cross-generator test on your own collected images · explainability · a usable end-to-end product (most student projects stop at a notebook).

**Tools:** Python, PyTorch, torchvision, OpenCV, scikit-learn, FastAPI, HTML/CSS/JS, Chrome Extensions (Manifest V3), Docker, Git/GitHub, Google Colab (GPU).

---

## 2. Timeline (8th semester, about 16 weeks)

| Week | Milestone | Deliverable |
|---|---|---|
| 1 | Set up the repo, run `quickstart`, read 5 key papers | Everyone runs the demo; literature notes |
| 2 | Synopsis + presentation | Synopsis approved |
| 3 | Download CIFAKE; first run of the `simple_cnn` baseline | Baseline numbers |
| 4–5 | Train `efficientnet_b0` (Colab GPU); tune lr / epochs / img-size | Strong baseline |
| 6–7 | Train `freq_fusion`; ablation study | Comparison table (Experiment 1) |
| 8 | **Mid-semester evaluation**: demo the web app + results so far | Mid-sem PPT |
| 9 | Robustness evaluation (`--robustness`) | Experiment 2 table + chart |
| 10 | Collect your own dataset (≥300 real + ≥300 fake from 3+ generators); cross-generator test | Experiment 3 |
| 11 | 140k faces dataset; (optional) video dataset + face crop | Experiment 4 |
| 12 | Polish the web app + extension; Docker; deploy (Render / Railway / HF Spaces) | Live demo link |
| 13 | Grad-CAM analysis: pick 10 examples, including failure cases | Figures for the report |
| 14 | Report writing | Draft report |
| 15 | Research paper (optional, but it scores well) + final PPT | Paper draft |
| 16 | Final viva + demo | 🎉 |

## 3. Suggested team split (4 members; merge roles if you are 3)

| Member | Owns | Main files |
|---|---|---|
| A: ML lead | Training, tuning, the `freq_fusion` model, ablations | `deepfake_detector/models.py`, `train.py` |
| B: Data & evaluation | Datasets, own data collection, robustness, metrics, plots | `scripts/`, `evaluate.py`, `docs/DATASETS.md` |
| C: Backend & deployment | API, video pipeline, Docker, cloud deployment, tests | `api/main.py`, `predict.py`, `Dockerfile`, `tests/` |
| D: Frontend & UX | Web app, Chrome extension, screenshots, PPT design | `api/static/`, `extension/` |

Everyone writes their own chapter of the report and must be able to explain the whole pipeline in the viva.

---

## 4. Experiments to run (copy these commands)

Use a GPU (Colab or Kaggle). Save every `outputs/` folder and fill these tables in the report.

### Experiment 1: model comparison (CIFAKE)
```bash
python -m deepfake_detector.train --data-dir data/cifake --model simple_cnn      --img-size 128 --epochs 10 --run-name cifake_cnn      --export models/cifake_cnn.pt
python -m deepfake_detector.train --data-dir data/cifake --model efficientnet_b0 --img-size 224 --epochs 10 --run-name cifake_effnet   --export models/cifake_effnet.pt
python -m deepfake_detector.train --data-dir data/cifake --model freq_fusion     --img-size 224 --epochs 10 --run-name cifake_fusion   --export models/cifake_fusion.pt

for m in cifake_cnn cifake_effnet cifake_fusion; do
  python -m deepfake_detector.evaluate --data-dir data/cifake --checkpoint models/$m.pt --out-dir outputs/$m --robustness
done
```

| Model | Params | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Simple CNN | 1.2 M | | | | | |
| EfficientNet-B0 | 4.0 M | | | | | |
| **Freq-Fusion (ours)** | 4.7 M | | | | | |

### Experiment 2: robustness (from `robustness.json`)
| Condition | CNN acc | EffNet acc | Fusion acc |
|---|---|---|---|
| clean / jpeg_q75 / jpeg_q50 / blur / resize 0.5× / noise | | | |

### Experiment 3: generalisation to unseen generators
Train on CIFAKE (Stable Diffusion), test on your own Midjourney / DALL-E / Gemini images:
```bash
python -m deepfake_detector.evaluate --data-dir data/custom --checkpoint models/cifake_fusion.pt --out-dir outputs/generalisation
```
Expect a drop. **Explaining why it drops is a strong discussion point.**

### Experiment 4: faces
Repeat Experiment 1 on `data/faces140k`.

### Ablation ideas (pick 1–2)
- With vs. without JPEG augmentation (edit `build_transforms` in `data.py`)
- `img-size` 128 vs. 224
- Pretrained vs. `--no-pretrained`

---

## 5. Report outline

1. **Introduction**: motivation (misinformation, fraud), problem statement, objectives, scope
2. **Literature review**: GANs and diffusion models; detection methods (CNN-based, frequency-based, Xception on FaceForensics++, CLIP-based universal detectors); research gap
3. **Requirements & design**: functional and non-functional requirements, architecture (copy the diagrams from `docs/ARCHITECTURE.md`), use cases, DFD/UML
4. **Methodology**: datasets, pre-processing and augmentation, the three models, loss (BCE with `pos_weight`), optimiser, threshold selection, Grad-CAM
5. **Implementation**: modules, API, web app, extension, testing, deployment
6. **Results & discussion**: Experiments 1–4, training curves, confusion matrices, ROC curves, Grad-CAM examples, failure analysis
7. **Conclusion & future work**: audio deepfakes, CLIP/ViT backbones, temporal video models, mobile app
8. **References** (IEEE style)

### Key references
- Frank et al., *Leveraging Frequency Analysis for Deep Fake Image Recognition*, ICML 2020
- Wang et al., *CNN-generated images are surprisingly easy to spot… for now*, CVPR 2020
- Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*, ICCV 2019
- Ojha et al., *Towards Universal Fake Image Detectors that Generalize Across Generative Models*, CVPR 2023
- Bird & Lotfi, *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*, IEEE Access 2024
- Tan & Le, *EfficientNet: Rethinking Model Scaling for CNNs*, ICML 2019
- Selvaraju et al., *Grad-CAM*, ICCV 2017

---

## 6. Viva questions you should be ready for

1. **Why ROC-AUC and not just accuracy?** AUC measures ranking quality across all thresholds and isn't affected by the threshold choice or class balance.
2. **How is the threshold chosen?** By maximising Youden's J (TPR − FPR) on the validation set, never on the test set.
3. **Why a frequency branch?** Generator upsampling creates periodic artifacts that show up as spectral peaks; CNNs on raw pixels can miss them.
4. **What is Grad-CAM?** It weights the last conv feature maps by the average gradient of the output, which shows which regions drove the decision.
5. **What is data leakage, and how did you avoid it?** It's when test information reaches training. For video we split by video ID, not by frame; the threshold is tuned on val, not test.
6. **Why JPEG augmentation?** Social media recompresses images, which erases high-frequency fingerprints. Training with it makes the model robust.
7. **Why pretrained weights?** Transfer learning: ImageNet features converge faster and generalise better, especially with limited data and compute.
8. **Why BCE with `pos_weight`?** It's one-logit binary classification, and `pos_weight` corrects class imbalance.
9. **Limitations?** Weaker on unseen generators, adversarial attacks, heavy compression, and video without face crops. It gives a probability, not proof.
10. **Ethics?** False positives can wrongly discredit real content, so the UI shows an UNCERTAIN verdict and a disclaimer.
