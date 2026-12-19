"""Export DocGuard KYC PyTorch checkpoint to ONNX and verify parity.

Exports ``artifacts/docguard_mobilenetv3.pt`` to
``artifacts/docguard_mobilenetv3.onnx`` with:
- Opset 17
- Dynamic batch axis on both ``input`` and ``logits``
- ONNX graph check via ``onnx.checker``
- Numerical parity check against PyTorch via ONNX Runtime (tol = 1e-4)
"""

from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch


def load_pytorch_model(ckpt_path: Path) -> Tuple[torch.nn.Module, Dict[str, object]]:
    """Rebuild the timm model and load weights from checkpoint metadata."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_name = str(ckpt.get("model_name", "mobilenetv3_small_100"))
    num_classes = int(ckpt.get("num_classes", len(ckpt["classes"])))
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def export_to_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    img_size: int,
    opset: int = 17,
) -> None:
    """Export model to ONNX format with a dynamic batch dimension."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    export_kwargs = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    }
    # PyTorch 2.9+ defaults to the dynamo exporter; use legacy TorchScript exporter
    # when available for direct opset 17 + dynamic_axes single-file export.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.inference_mode():
        torch.onnx.export(model, dummy_input, str(onnx_path), **export_kwargs)

    # Validate exported ONNX graph structure
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)


def verify_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    img_size: int,
    batch_sizes: Tuple[int, ...] = (1, 4),
    tol: float = 1e-4,
    seed: int = 42,
) -> Dict[int, float]:
    """Compare PyTorch vs ONNX Runtime outputs across batch sizes."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    rng = np.random.default_rng(seed)
    diffs: Dict[int, float] = {}

    for bs in batch_sizes:
        sample = rng.standard_normal((bs, 3, img_size, img_size), dtype=np.float32)
        with torch.inference_mode():
            pt_out = model(torch.from_numpy(sample)).numpy()
        ort_out = session.run([output_name], {input_name: sample})[0]

        if pt_out.shape != ort_out.shape:
            raise AssertionError(
                f"Output shape mismatch for batch_size={bs}: PyTorch {pt_out.shape} vs ORT {ort_out.shape}"
            )

        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        diffs[bs] = max_diff
        status = "PASS" if max_diff <= tol else "FAIL"
        print(f"Parity check (batch_size={bs}): max_abs_diff={max_diff:.2e} (tol={tol:.0e}) [{status}]")
        if max_diff > tol:
            raise AssertionError(
                f"ONNX output exceeded tolerance {tol} for batch_size={bs}: max_abs_diff={max_diff:.2e}"
            )

    return diffs


def benchmark_ort_latency(
    onnx_path: Path,
    img_size: int,
    warmup: int = 10,
    runs: int = 100,
) -> Dict[str, float]:
    """Measure single-image ONNX Runtime CPU inference latency (ms)."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    sample = np.random.default_rng(0).standard_normal((1, 3, img_size, img_size), dtype=np.float32)

    for _ in range(warmup):
        _ = session.run([output_name], {input_name: sample})

    timings_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = session.run([output_name], {input_name: sample})
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)

    arr = np.array(timings_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export DocGuard KYC checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/docguard_mobilenetv3.pt"),
        help="Path to PyTorch checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/docguard_mobilenetv3.onnx"),
        help="Destination ONNX model path.",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--tol", type=float, default=1e-4, help="Max allowed abs diff.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model, ckpt = load_pytorch_model(args.checkpoint)
    img_size = int(ckpt.get("image_size", 224))
    classes = list(ckpt.get("classes", []))

    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Model: {ckpt.get('model_name')} | Classes: {classes} | Image size: {img_size}x{img_size}")
    print(f"Exporting to {args.output} (opset={args.opset}, dynamic batch axis)...")

    export_to_onnx(model, args.output, img_size=img_size, opset=args.opset)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"ONNX graph check passed. Saved: {args.output} ({size_mb:.2f} MB)")

    verify_parity(model, args.output, img_size=img_size, batch_sizes=(1, 4), tol=args.tol)

    latency = benchmark_ort_latency(args.output, img_size=img_size)
    print(
        f"ONNX Runtime CPU latency (1 image): {latency['mean_ms']:.2f} ms mean "
        f"(p50={latency['p50_ms']:.2f} ms, p95={latency['p95_ms']:.2f} ms)"
    )


if __name__ == "__main__":
    main()
