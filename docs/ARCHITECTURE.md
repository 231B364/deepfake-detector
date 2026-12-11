# Architecture

## System overview

```mermaid
flowchart LR
    subgraph Clients
        W[Web app<br/>api/static]
        E[Chrome extension<br/>extension/]
        C[CLI<br/>predict.py]
    end
    subgraph Server["FastAPI server (api/main.py)"]
        R1["/api/predict/image"]
        R2["/api/predict/video"]
        R3["/api/health"]
    end
    subgraph Core["deepfake_detector package"]
        P[Predictor]
        F[FaceCropper<br/>optional]
        M[Model<br/>simple_cnn / efficientnet_b0 / freq_fusion]
        G[Grad-CAM]
    end
    CK[(models/deepfake_detector.pt)]

    W -- upload --> R1 & R2
    E -- right-click image --> R1
    C --> P
    R1 & R2 & R3 --> P
    P --> F --> M
    P --> G --> M
    CK --> P
```

## Training pipeline

```mermaid
flowchart LR
    D[(data/name/train,val,test)] --> A[Augment: JPEG, blur,<br/>crop, flip, colour jitter]
    A --> T[train.py<br/>AdamW + cosine LR<br/>BCE with pos_weight]
    T -->|best val AUC| CK[(runs/name/best.pt)]
    CK -->|copy| EX[(models/deepfake_detector.pt)]
    EX --> EV[evaluate.py<br/>metrics, ROC, confusion matrix,<br/>robustness tests]
```

## Proposed model: frequency-fusion detector (`freq_fusion`)

```mermaid
flowchart TB
    X[Input image 3×224×224] --> S[Spatial branch<br/>EfficientNet-B0, ImageNet-pretrained]
    X --> FFT[Grayscale → 2-D FFT → log magnitude<br/>→ per-image standardisation]
    FFT --> FB[Frequency branch<br/>4 conv blocks]
    S -->|1280-d| CAT((concat))
    FB -->|128-d| CAT
    CAT --> H[MLP head 1408 → 256 → 1]
    H --> O["sigmoid → P(fake)"]
```

**Why it helps:** generators build images by repeatedly upsampling feature maps. That leaves periodic patterns (a "checkerboard") that are faint in pixel space but show up as clear peaks in the Fourier spectrum. The spatial branch sees *what* is in the image (faces, textures, lighting errors); the frequency branch sees *how it was made*. Combining both gives the classifier complementary evidence.

## Inference details

| Step | What happens |
|---|---|
| Pre-processing | Optional face crop (OpenCV Haar cascade), resize, centre-crop, ImageNet normalisation |
| Decision | `P(fake) ≥ threshold` → FAKE. The threshold is picked on the validation set (Youden's J) and stored in the checkpoint |
| Uncertainty | If confidence < 60%, the verdict is **UNCERTAIN** instead of a forced guess |
| Video | Sample *N* evenly spaced frames → classify each → average. Also reports the share of frames that look fake |
| Explanation | Grad-CAM on the last conv layer of the spatial backbone, plus the log-magnitude Fourier spectrum for display |

## Checkpoint format

`torch.save` dictionary: `model_name`, `img_size`, `threshold`, `class_names`, `state_dict`, `metrics` (validation), `train_args`, `created_at`, `version`. A checkpoint is self-describing, so `predict.py`, `evaluate.py` and the API need only its path.

## API reference

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/api/health` | — | `model_loaded`, model name, validation metrics |
| POST | `/api/predict/image` | form field `file`; `?gradcam=true`, `?spectrum=true` | `label`, `prob_fake`, `confidence`, `threshold`, optional `gradcam` and `spectrum` (PNG data URLs) |
| POST | `/api/predict/video` | form field `file`; `?num_frames=16`, `?thumbnails=true` | the same fields plus `frames[]` (with optional JPEG `thumbnail`), `fps`, `fake_frame_ratio`, `max_prob_fake` |
| POST | `/api/reload` | — | Reloads the checkpoint after retraining |
| GET | `/docs` | — | Interactive Swagger UI |

Limits: images up to 15 MB, videos up to 150 MB. Errors: 400 bad file, 413 too large, 503 no trained model.
