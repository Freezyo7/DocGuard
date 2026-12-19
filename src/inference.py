"""Run single-image KYC document quality inference with ONNX Runtime.

Example:
    python src/inference.py data/test/valid/doc_0001_valid.jpg
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

DEFAULT_MODEL = Path("artifacts/docguard_mobilenetv3.onnx")
DEFAULT_LABELS = Path("artifacts/labels.json")


def load_metadata(labels_path: Path) -> Tuple[List[str], int, np.ndarray, np.ndarray]:
    """Load class names and normalization parameters from labels.json."""
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    meta = json.loads(labels_path.read_text(encoding="utf-8"))
    if "classes" in meta:
        classes = list(meta["classes"])
    else:
        idx_map: Dict[str, str] = meta["idx_to_class"]
        classes = [idx_map[str(i)] for i in range(len(idx_map))]

    img_size = int(meta.get("image_size", 224))
    mean = np.array(meta.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(meta.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 3, 1, 1)
    return classes, img_size, mean, std


def preprocess_image(
    image_path: Path,
    img_size: int,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Load, resize (bilinear), and normalize an image into NCHW float32 tensor."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    with Image.open(image_path) as img:
        img = img.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # HWC -> NCHW
    arr = (arr - mean) / std
    return np.ascontiguousarray(arr, dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax over the last dimension."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def predict(
    image_path: Path,
    model_path: Path = DEFAULT_MODEL,
    labels_path: Path = DEFAULT_LABELS,
) -> Dict[str, object]:
    """Run ONNX Runtime inference on one image and return label, confidence, and latency."""
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    classes, img_size, mean, std = load_metadata(labels_path)
    tensor = preprocess_image(image_path, img_size, mean, std)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    t0 = time.perf_counter()
    logits = session.run([output_name], {input_name: tensor})[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs = softmax(logits[0])
    pred_idx = int(np.argmax(probs))
    pred_label = classes[pred_idx]
    confidence = float(probs[pred_idx])

    return {
        "image": str(image_path),
        "label": pred_label,
        "confidence": confidence,
        "inference_time_ms": latency_ms,
        "probabilities": {classes[i]: float(probs[i]) for i in range(len(classes))},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify a KYC document image using ONNX Runtime.")
    parser.add_argument("image", type=Path, help="Path to input image.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to ONNX model.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="Path to labels.json.")
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict(args.image, model_path=args.model, labels_path=args.labels)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(f"Image          : {result['image']}")
    print(f"Predicted label: {result['label']}")
    print(f"Confidence     : {result['confidence'] * 100:.2f}% ({result['confidence']:.6f})")
    print(f"Inference time : {result['inference_time_ms']:.2f} ms")


if __name__ == "__main__":
    main()
