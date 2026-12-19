---
license: mit
library_name: timm
pipeline_tag: image-classification
tags:
  - image-classification
  - pytorch
  - onnx
  - kyc
  - document-quality
  - mobilenetv3
  - synthetic-data
metrics:
  - accuracy
  - f1
---

# DocGuard KYC — MobileNetV3-Small Document Quality Classifier

A lightweight **MobileNetV3-Small** (`mobilenetv3_small_100`) image classifier trained to detect common KYC document capture defects before OCR and identity verification.

- **Formats:** PyTorch (`docguard_mobilenetv3.pt`, 5.94 MB) & ONNX opset 17 (`docguard_mobilenetv3.onnx`, 5.82 MB, dynamic batch axis)
- **Input:** RGB image resized to `224×224`, scaled to `[0, 1]`, normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
- **ONNX Runtime CPU Latency:** `1.48 ms` mean per image (`p50: 1.48 ms`, `p95: 1.59 ms`)
- **Dataset:** 2,500 zero-PII synthetic mock ID cards (500 base templates split 70/15/15 prior to defect transforms)

---

## Labels

Defined in `labels.json`:

| Index | Label | Description |
| ---: | --- | --- |
| `0` | `blur` | Gaussian or directional motion blur |
| `1` | `cropped` | 18%–35% of one side or corner clipped outside the frame |
| `2` | `glare` | Bright white/warm-yellow radial specular highlights on the card |
| `3` | `rotated` | Rotated `±15°–45°`, `90°`, or `180°` with neutral/dark padding |
| `4` | `valid` | Complete, sharp, properly framed card with mild brightness/JPEG variation |

---

## Evaluation Metrics

Evaluated on the held-out synthetic test split (`N = 375`, best checkpoint from epoch `8`, val macro-F1 `0.9947`):

| Metric | Value |
| --- | ---: |
| **Test Accuracy** | `99.73%` (`374 / 375`) |
| **Test Macro-F1** | `0.9973` |
| **Test Cross-Entropy Loss** | `0.0089` |
| **PyTorch CPU Latency (mean)** | `11.08 ms` |
| **ONNX Runtime CPU Latency (mean)** | `1.48 ms` |
| **PyTorch vs ONNX Max Diff (`bs=1` / `bs=4`)** | `3.53e-05` / `8.96e-05` (`tol = 1e-04`) |

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `blur` | 1.0000 | 1.0000 | 1.0000 | 75 |
| `cropped` | 1.0000 | 1.0000 | 1.0000 | 75 |
| `glare` | 1.0000 | 0.9867 | 0.9933 | 75 |
| `rotated` | 1.0000 | 1.0000 | 1.0000 | 75 |
| `valid` | 0.9868 | 1.0000 | 0.9934 | 75 |

---

## Quick ONNX Inference (10 Lines)

```python
import numpy as np, onnxruntime as ort
from PIL import Image
LABELS = ["blur", "cropped", "glare", "rotated", "valid"]
img = np.asarray(Image.open("doc.jpg").convert("RGB").resize((224, 224)), np.float32) / 255.0
x = ((img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
sess = ort.InferenceSession("docguard_mobilenetv3.onnx", providers=["CPUExecutionProvider"])
logits = sess.run(["logits"], {"input": x})[0][0]
probs = np.exp(logits - logits.max())
probs /= probs.sum()
print(LABELS[int(probs.argmax())], f"{probs.max():.4f}")
```

---

## Training Summary

- **Backbone:** `timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=5)`
- **Optimizer / Scheduler:** `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), `CosineAnnealingLR`
- **Loss / Batch / Epochs:** `CrossEntropyLoss`, batch size `32`, `12` epochs (seed `42`, CPU training)

---

## Limitations

- **Synthetic domain gap:** Trained exclusively on procedurally generated mock ID cards with clean neutral backgrounds. Real-world documents involve diverse layouts, holograms, shadows, fingers/occlusions, cluttered surfaces, and heavy perspective skew.
- **Single-label output:** Only one defect class is predicted per image; co-occurring defects (e.g., blur + glare) are not jointly labeled.
- **Intended use:** Prototyping, benchmarking, and pre-screening demos. Do not deploy directly in regulated production KYC workflows without fine-tuning, calibration, and validation on real, consented documents.
