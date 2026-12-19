# DocGuard KYC

Lightweight, edge-ready **KYC document quality classifier** built with **PyTorch**, **`timm` (`mobilenetv3_small_100`)**, and **ONNX Runtime**. It screens uploaded ID card images before OCR/verification across 5 quality classes: `valid`, `blur`, `glare`, `cropped`, and `rotated`.

> **Zero PII:** All training, validation, and test images are 100% synthetic mock ID cards generated locally with Pillow and OpenCV — no real faces, names, ID numbers, or documents are used.

---

## Links

- **Hugging Face Model:** `<TODO: https://huggingface.co/<username>/docguard-kyc-mobilenetv3>`
- **Kaggle Dataset:** `<TODO: https://www.kaggle.com/datasets/<username>/docguard-synthetic-kyc-document-quality>`
- **Model Card:** [artifacts/HF_MODEL_CARD.md](artifacts/HF_MODEL_CARD.md)

---

## Sample Dataset Grid

![DocGuard KYC Sample Classes](artifacts/sample_grid.png)

---

## Architecture & Pipeline

```text
Synthetic Mock ID Cards (500 base templates, 640×480)
        │
        ├─► Split 70% train / 15% val / 15% test (zero data leakage)
        │
        ▼
Class Transforms per Split (5 balanced classes = 2,500 images)
  valid | blur | glare | cropped | rotated
        │
        ▼
PyTorch + timm: mobilenetv3_small_100 (pretrained, 224×224, ImageNet norm)
  AdamW (lr=3e-4, wd=1e-4) • CosineAnnealingLR • CrossEntropyLoss • 12 epochs
        │
        ▼
Best Checkpoint (val macro-F1 = 0.9947 @ epoch 8)
  artifacts/docguard_mobilenetv3.pt (5.94 MB)
        │
        ▼
ONNX Export (opset 17, dynamic batch axis, verified tol ≤ 1e-4)
  artifacts/docguard_mobilenetv3.onnx (5.82 MB)
        │
        ▼
ONNX Runtime CPU Inference (~1.48 ms/image)
```

### Dataset Split Summary

| Split | Base Cards | `valid` | `blur` | `glare` | `cropped` | `rotated` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` (70%) | 350 | 350 | 350 | 350 | 350 | 350 | **1,750** |
| `val` (15%) | 75 | 75 | 75 | 75 | 75 | 75 | **375** |
| `test` (15%) | 75 | 75 | 75 | 75 | 75 | 75 | **375** |
| **Total** | **500** | **500** | **500** | **500** | **500** | **500** | **2,500** |

---

## Evaluation Metrics

Metrics from [artifacts/metrics.json](artifacts/metrics.json) evaluated on the held-out test set (`N = 375`, best checkpoint from epoch `8`):

### Overall Summary

| Metric | Value |
| --- | ---: |
| **Test Accuracy** | **99.73%** (`374 / 375`) |
| **Test Macro-F1** | **0.9973** |
| **Test Loss** | `0.0089` |
| **Best Val Macro-F1** | `0.9947` (epoch `8`) |
| **PyTorch CPU Latency (1 img)** | `11.08 ms` mean (`p50: 10.76 ms`, `p95: 13.24 ms`) |
| **ONNX Runtime CPU Latency (1 img)** | **`1.48 ms` mean** (`p50: 1.48 ms`, `p95: 1.59 ms`) |
| **ONNX Max Parity Diff (`bs=1` / `bs=4`)** | `3.53e-05` / `8.96e-05` (`tol = 1e-04`) |

### Per-Class Test Metrics

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `valid` | 0.9868 | 1.0000 | 0.9934 | 75 |
| `blur` | 1.0000 | 1.0000 | 1.0000 | 75 |
| `glare` | 1.0000 | 0.9867 | 0.9933 | 75 |
| `cropped` | 1.0000 | 1.0000 | 1.0000 | 75 |
| `rotated` | 1.0000 | 1.0000 | 1.0000 | 75 |

### Confusion Matrix

![DocGuard KYC Confusion Matrix](artifacts/confusion_matrix.png)

*(Only 1 misclassification across 375 test images: 1 `glare` sample predicted as `valid`.)*

---

## Project Structure

```text
docguard-kyc/
├── app/
│   └── api.py                    # FastAPI + Uvicorn triage API (ONNX Runtime)
├── data/                         # Generated dataset (train / val / test) + dataset_summary.json
├── artifacts/
│   ├── docguard_mobilenetv3.pt   # Best PyTorch checkpoint (5.94 MB)
│   ├── docguard_mobilenetv3.onnx # Exported ONNX model, opset 17 (5.82 MB)
│   ├── labels.json               # Class index mapping & normalization stats
│   ├── metrics.json              # Full evaluation metrics & training history
│   ├── confusion_matrix.png      # Test-set confusion matrix
│   ├── sample_grid.png           # 5-class side-by-side preview
│   ├── HF_MODEL_CARD.md          # Hugging Face Hub model card
│   └── dataset-metadata.json     # Kaggle CLI dataset metadata
├── src/
│   ├── generate_data.py          # Zero-PII synthetic dataset generator
│   ├── train.py                  # MobileNetV3-Small training & evaluation
│   ├── export_onnx.py            # ONNX export, graph check & parity test
│   └── inference.py              # Standalone ONNX Runtime CLI inference
├── requirements.txt
└── README.md
```

---

## Setup & Reproduction

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Generate the zero-PII synthetic dataset (2,500 images)
python src/generate_data.py

# 4. Train MobileNetV3-Small and evaluate on test set
python src/train.py

# 5. Export to ONNX (opset 17, dynamic batch) and verify parity
python src/export_onnx.py
```

### Inference CLI

`src/inference.py` requires only `onnxruntime`, `numpy`, and `Pillow` (no PyTorch/`timm` dependency at runtime):

```powershell
python src/inference.py data/test/glare/doc_0000_glare.jpg
```

Example output:

```text
Image          : data\test\glare\doc_0000_glare.jpg
Predicted label: glare
Confidence     : 100.00% (1.000000)
Inference time : 2.01 ms
```

Pass `--json` for structured JSON output including all class probabilities.

### Triage API (FastAPI + Uvicorn)

Start the REST service (loads `artifacts/docguard_mobilenetv3.onnx` once at startup):

```powershell
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Triage an uploaded image (`POST /triage` — use `curl.exe` in Windows PowerShell):

```bash
curl -X POST http://localhost:8000/triage \
  -F "file=@data/test/glare/doc_0000_glare.jpg"
```

Example response:

```json
{
  "label": "glare",
  "confidence": 1.0,
  "status": "REJECT",
  "user_message": "Bright glare detected on the card. Move away from direct light or tilt the document slightly and retake.",
  "latency_ms": 1.66,
  "probabilities": {
    "blur": 0.0,
    "cropped": 0.0,
    "glare": 1.0,
    "rotated": 0.0,
    "valid": 0.0
  }
}
```

Decision rules:
- `ACCEPT`: `label == "valid"` and `confidence >= 0.80`
- `REJECT`: defect class (`blur`, `glare`, `cropped`, `rotated`) and `confidence >= 0.80`
- `MANUAL_REVIEW`: any prediction with `confidence < 0.80`

Override defaults with `DOCGUARD_MODEL_PATH`, `DOCGUARD_LABELS_PATH`, and `DOCGUARD_ACCEPT_THRESHOLD`.

---

## Limitations

- Trained solely on **synthetic mock ID cards**. Expect a domain gap on real-world passports, driver's licenses, variable camera sensors, cluttered backgrounds, hands/fingers, and severe perspective distortion.
- **Single-label classification:** documents exhibiting multiple simultaneous defects (e.g., blurred *and* rotated) are assigned a single top class.
- Fine-tune or calibrate thresholds on licensed/consented real-domain data before using in production KYC pipelines.
