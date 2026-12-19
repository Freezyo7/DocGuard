"""Quantize DocGuard KYC ONNX model (INT8 dynamic) and benchmark runtimes.

Compares three variants on ``data/test``:
1. PyTorch FP32 (``artifacts/docguard_mobilenetv3.pt``)
2. ONNX FP32    (``artifacts/docguard_mobilenetv3.onnx``)
3. ONNX INT8    (``artifacts/docguard_mobilenetv3_int8.onnx``, dynamic QUInt8)

Measures:
- File size (MB)
- Average single-image CPU inference latency (ms) (plus p50 / p95)
- Test macro-F1 and accuracy across all images in ``data/test``

Outputs:
- ``artifacts/docguard_mobilenetv3_int8.onnx``
- ``artifacts/benchmark_table.md``
- ``artifacts/benchmark_chart.png``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import timm
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score


def load_test_samples(
    data_dir: Path,
    classes: List[str],
    img_size: int,
    mean: np.ndarray,
    std: np.ndarray,
) -> Tuple[List[np.ndarray], List[int]]:
    """Preload and preprocess all images in ``data/test`` once for fair benchmarking."""
    class_to_idx = {c: i for i, c in enumerate(classes)}
    tensors: List[np.ndarray] = []
    targets: List[int] = []

    for cls_name in classes:
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            with Image.open(img_path) as img:
                img = img.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
                arr = np.asarray(img, dtype=np.float32) / 255.0
            arr = np.transpose(arr, (2, 0, 1))[None, ...]
            arr = ((arr - mean) / std).astype(np.float32)
            tensors.append(np.ascontiguousarray(arr))
            targets.append(class_to_idx[cls_name])

    if not tensors:
        raise RuntimeError(f"No test images found under {data_dir}")
    return tensors, targets


def quantize_model(fp32_onnx: Path, int8_onnx: Path) -> None:
    """Apply ONNX Runtime dynamic INT8 (QUInt8) weight quantization."""
    int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QUInt8,
    )


def benchmark_pytorch(
    ckpt_path: Path,
    tensors: List[np.ndarray],
    targets: List[int],
    warmup: int = 10,
) -> Dict[str, object]:
    """Benchmark PyTorch FP32 single-image CPU latency and accuracy/macro-F1."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_name = str(ckpt.get("model_name", "mobilenetv3_small_100"))
    num_classes = int(ckpt.get("num_classes", len(ckpt["classes"])))
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    torch_tensors = [torch.from_numpy(x) for x in tensors]
    preds: List[int] = []
    timings_ms: List[float] = []

    with torch.inference_mode():
        for i in range(min(warmup, len(torch_tensors))):
            _ = model(torch_tensors[i])

        for x in torch_tensors:
            t0 = time.perf_counter()
            logits = model(x)
            t1 = time.perf_counter()
            timings_ms.append((t1 - t0) * 1000.0)
            preds.append(int(torch.argmax(logits, dim=1).item()))

    arr = np.array(timings_ms, dtype=np.float64)
    return {
        "name": "PyTorch FP32",
        "path": ckpt_path.as_posix(),
        "size_mb": ckpt_path.stat().st_size / (1024 * 1024),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "accuracy": float(accuracy_score(targets, preds)),
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "num_samples": len(targets),
    }


def benchmark_onnx(
    name: str,
    onnx_path: Path,
    tensors: List[np.ndarray],
    targets: List[int],
    warmup: int = 10,
) -> Dict[str, object]:
    """Benchmark an ONNX model with ONNX Runtime CPUExecutionProvider."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    for i in range(min(warmup, len(tensors))):
        _ = session.run([output_name], {input_name: tensors[i]})

    preds: List[int] = []
    timings_ms: List[float] = []
    for x in tensors:
        t0 = time.perf_counter()
        logits = session.run([output_name], {input_name: x})[0]
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)
        preds.append(int(np.argmax(logits[0])))

    arr = np.array(timings_ms, dtype=np.float64)
    return {
        "name": name,
        "path": onnx_path.as_posix(),
        "size_mb": onnx_path.stat().st_size / (1024 * 1024),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "accuracy": float(accuracy_score(targets, preds)),
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "num_samples": len(targets),
    }


def save_markdown_table(results: List[Dict[str, object]], out_path: Path) -> None:
    """Save benchmark comparison as a clean Markdown table."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_size = float(results[0]["size_mb"])
    base_lat = float(results[0]["mean_ms"])
    n_samples = int(results[0]["num_samples"])

    lines = [
        "# DocGuard KYC — Quantization & Runtime Benchmark",
        "",
        f"Evaluated on `data/test` (`N = {n_samples}` images, single-image CPU inference, `batch_size = 1`).",
        "",
        "| Model Variant | File Size (MB) | Size vs PT FP32 | Avg Latency (ms) | p50 / p95 (ms) | Speedup vs PT | Macro-F1 | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in results:
        size_mb = float(r["size_mb"])
        mean_ms = float(r["mean_ms"])
        p50_ms = float(r["p50_ms"])
        p95_ms = float(r["p95_ms"])
        size_ratio = (size_mb / base_size) * 100.0
        speedup = base_lat / max(mean_ms, 1e-9)
        lines.append(
            f"| **{r['name']}** | {size_mb:.2f} | {size_ratio:.1f}% | "
            f"{mean_ms:.2f} | {p50_ms:.2f} / {p95_ms:.2f} | {speedup:.2f}x | "
            f"{float(r['macro_f1']):.4f} | {float(r['accuracy']) * 100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "> **Note:** Dynamic INT8 quantization uses `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)`. "
            "CPU latency measures pure model forward time on preloaded `224×224` float32 tensors after 10 warmup runs.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def save_benchmark_chart(results: List[Dict[str, object]], out_path: Path) -> None:
    """Render a clean 3-panel high-DPI benchmark comparison chart."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = [str(r["name"]) for r in results]
    sizes = [float(r["size_mb"]) for r in results]
    lats = [float(r["mean_ms"]) for r in results]
    f1s = [float(r["macro_f1"]) for r in results]
    n_samples = int(results[0]["num_samples"])

    colors = ["#475569", "#2563EB", "#10B981"]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.6), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    panels = [
        (axes[0], sizes, "File Size (MB)", "Lower is better", "{:.2f} MB", (0, max(sizes) * 1.24)),
        (axes[1], lats, "Avg CPU Latency (ms)", "Lower is better", "{:.2f} ms", (0, max(lats) * 1.24)),
        (axes[2], f1s, "Test Macro-F1", "Higher is better", "{:.4f}", (0.0, 1.18)),
    ]

    for ax, values, title, hint, fmt, ylim in panels:
        ax.set_facecolor("#F8FAFC")
        bars = ax.bar(x, values, width=0.56, color=colors, edgecolor="#FFFFFF", linewidth=1.2, zorder=3)
        ax.set_title(f"{title}\n({hint})", fontsize=11, fontweight="bold", pad=14, color="#0F172A")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9.5, fontweight="bold", color="#1E293B")
        ax.set_ylim(*ylim)
        if title == "Test Macro-F1":
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.9, zorder=0)
        ax.tick_params(axis="y", labelsize=9, colors="#475569")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#CBD5E1")

        # Value annotations above bars
        y_span = ylim[1] - ylim[0]
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + y_span * 0.025,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0F172A",
            )

    fig.suptitle(
        "DocGuard KYC — PyTorch FP32 vs ONNX FP32 vs ONNX INT8 (CPU)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
        color="#0F172A",
    )
    fig.text(
        0.5,
        0.905,
        f"MobileNetV3-Small (224×224)  •  Held-out test set N = {n_samples}  •  Single-image CPU inference (batch_size = 1)",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.875))
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize ONNX model to INT8 and benchmark runtimes.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--pt-model", type=Path, default=Path("artifacts/docguard_mobilenetv3.pt"))
    parser.add_argument("--onnx-fp32", type=Path, default=Path("artifacts/docguard_mobilenetv3.onnx"))
    parser.add_argument("--onnx-int8", type=Path, default=Path("artifacts/docguard_mobilenetv3_int8.onnx"))
    parser.add_argument("--labels", type=Path, default=Path("artifacts/labels.json"))
    parser.add_argument("--table-out", type=Path, default=Path("artifacts/benchmark_table.md"))
    parser.add_argument("--chart-out", type=Path, default=Path("artifacts/benchmark_chart.png"))
    parser.add_argument("--warmup", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = json.loads(args.labels.read_text(encoding="utf-8"))
    classes = list(meta["classes"])
    img_size = int(meta.get("image_size", 224))
    mean = np.array(meta.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(meta.get("std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 3, 1, 1)

    print(f"Quantizing {args.onnx_fp32} -> {args.onnx_int8} (dynamic QUInt8)...")
    quantize_model(args.onnx_fp32, args.onnx_int8)
    print(f"Saved INT8 model: {args.onnx_int8} ({args.onnx_int8.stat().st_size / (1024 * 1024):.2f} MB)")

    print(f"Loading test images from {args.data_dir}...")
    tensors, targets = load_test_samples(args.data_dir, classes, img_size, mean, std)
    print(f"Loaded {len(tensors)} test images across {len(classes)} classes.")

    print("Benchmarking PyTorch FP32...")
    pt_res = benchmark_pytorch(args.pt_model, tensors, targets, warmup=args.warmup)

    print("Benchmarking ONNX FP32...")
    onnx_fp32_res = benchmark_onnx("ONNX FP32", args.onnx_fp32, tensors, targets, warmup=args.warmup)

    print("Benchmarking ONNX INT8...")
    onnx_int8_res = benchmark_onnx("ONNX INT8", args.onnx_int8, tensors, targets, warmup=args.warmup)

    results = [pt_res, onnx_fp32_res, onnx_int8_res]
    save_markdown_table(results, args.table_out)
    save_benchmark_chart(results, args.chart_out)

    print("\n=== Benchmark Summary ===")
    for r in results:
        print(
            f"{str(r['name']):<14} | size={float(r['size_mb']):5.2f} MB | "
            f"latency={float(r['mean_ms']):5.2f} ms (p50={float(r['p50_ms']):5.2f}, p95={float(r['p95_ms']):5.2f}) | "
            f"macro_F1={float(r['macro_f1']):.4f} | acc={float(r['accuracy']) * 100:.2f}%"
        )
    print(f"\nSaved: {args.table_out}")
    print(f"Saved: {args.chart_out}")


if __name__ == "__main__":
    main()
