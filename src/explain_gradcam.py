"""Generate Grad-CAM explainability overlays for DocGuard KYC.

Computes Grad-CAM heatmaps on the last spatial Conv2d layer of
``artifacts/docguard_mobilenetv3.pt`` (auto-detected, e.g. ``blocks.5.0.conv``
with 7x7 spatial resolution before global average pooling) for 1 test sample
from each of the 5 classes, and saves a clean 2x5 side-by-side grid
(row 1: original, row 2: Grad-CAM overlay) to ``artifacts/gradcam_grid.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image

DISPLAY_ORDER: Tuple[str, ...] = ("valid", "blur", "glare", "cropped", "rotated")


def load_model(ckpt_path: Path) -> Tuple[nn.Module, List[str], int, np.ndarray, np.ndarray, str]:
    """Load trained timm model and preprocessing metadata from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_name = str(ckpt.get("model_name", "mobilenetv3_small_100"))
    classes = list(ckpt["classes"])
    num_classes = int(ckpt.get("num_classes", len(classes)))
    img_size = int(ckpt.get("image_size", 224))
    mean = np.array(ckpt.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.array(ckpt.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)

    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, classes, img_size, mean, std, model_name


def find_last_spatial_conv(model: nn.Module, img_size: int) -> Tuple[str, nn.Module]:
    """Find the last Conv2d layer producing a spatial feature map (H > 1, W > 1)."""
    spatial_convs: List[Tuple[str, nn.Module]] = []
    hooks = []

    def _make_hook(name: str, module: nn.Module):
        def _hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor) and out.ndim == 4 and out.shape[2] > 1 and out.shape[3] > 1:
                spatial_convs.append((name, module))

        return _hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(_make_hook(name, module)))

    with torch.inference_mode():
        _ = model(torch.zeros(1, 3, img_size, img_size, dtype=torch.float32))

    for h in hooks:
        h.remove()

    if not spatial_convs:
        raise RuntimeError("Could not locate any spatial Conv2d layer in model.")
    return spatial_convs[-1]


def preprocess_image(
    image_path: Path,
    img_size: int,
    mean: np.ndarray,
    std: np.ndarray,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Return display RGB image (H, W, 3) uint8 and normalized input tensor (1, 3, H, W)."""
    with Image.open(image_path) as img:
        orig_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        resized = img.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0

    norm = (arr - mean[None, None, :]) / std[None, None, :]
    tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1))[None, ...]).float()
    return orig_rgb, tensor


def compute_gradcam(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
) -> Tuple[np.ndarray, int, float]:
    """Compute Grad-CAM heatmap in [0, 1], predicted class index, and confidence."""
    activation: Dict[str, torch.Tensor] = {}

    def _fwd_hook(_mod, _inp, out):
        activation["value"] = out
        if out.requires_grad:
            out.retain_grad()

    hook = target_layer.register_forward_hook(_fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = model(x)
        probs = torch.softmax(logits[0], dim=0)
        pred_idx = int(torch.argmax(probs).item())
        conf = float(probs[pred_idx].item())

        cls_idx = pred_idx if target_class is None else target_class
        score = logits[0, cls_idx]
        score.backward()

        act = activation["value"].detach()[0]  # (C, H, W)
        grad = activation["value"].grad.detach()[0]  # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = torch.relu((weights * act).sum(dim=0)).numpy()
    finally:
        hook.remove()

    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max - cam_min > 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)
    return cam.astype(np.float32), pred_idx, conf


def overlay_heatmap(
    orig_rgb: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Resize Grad-CAM heatmap onto original RGB image using JET colormap."""
    h, w = orig_rgb.shape[:2]
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    blended = orig_rgb.astype(np.float32) * (1.0 - alpha) + heatmap_rgb * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def save_gradcam_grid(
    entries: List[Dict[str, object]],
    out_path: Path,
    model_name: str,
    layer_name: str,
) -> None:
    """Save a clean 2x5 grid: top row original, bottom row Grad-CAM overlay."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cols = len(entries)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.25 * n_cols + 0.7, 6.2), dpi=240)
    fig.patch.set_facecolor("#0F141C")

    badge_colors = {
        "valid": "#22C55E",
        "blur": "#F59E0B",
        "glare": "#EAB308",
        "cropped": "#EF4444",
        "rotated": "#6366F1",
    }

    for col, item in enumerate(entries):
        true_cls = str(item["true_label"])
        pred_cls = str(item["pred_label"])
        conf = float(item["confidence"])
        orig_rgb = item["orig_rgb"]
        overlay_rgb = item["overlay_rgb"]
        accent = badge_colors.get(true_cls, "#38BDF8")

        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        ax_top.imshow(orig_rgb)
        ax_bot.imshow(overlay_rgb)

        ax_top.set_title(
            true_cls.upper(),
            fontsize=11.5,
            fontweight="bold",
            color=accent,
            pad=8,
        )

        match_tag = "OK" if pred_cls == true_cls else "MISS"
        ax_bot.set_title(
            f"Pred: {pred_cls} ({conf * 100:.1f}%) [{match_tag}]",
            fontsize=9.2,
            color="#E2E8F0" if pred_cls == true_cls else "#FCA5A5",
            pad=6,
        )

        for ax in (ax_top, ax_bot):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#334155")
                spine.set_linewidth(1.1)

    axes[0, 0].set_ylabel("Original", fontsize=11, fontweight="bold", color="#F1F5F9", labelpad=10)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=11, fontweight="bold", color="#F1F5F9", labelpad=10)

    fig.suptitle(
        "DocGuard KYC — Grad-CAM Explainability (5 Document Quality Classes)",
        fontsize=14.5,
        fontweight="bold",
        color="#F8FAFC",
        y=0.965,
    )
    fig.text(
        0.5,
        0.905,
        f"Model: {model_name}   •   Target layer: {layer_name} (7×7 spatial)   •   Warm colors = highest influence on prediction",
        ha="center",
        fontsize=9.8,
        color="#94A3B8",
    )

    # Compact horizontal colorbar legend at bottom
    cax = fig.add_axes([0.36, 0.045, 0.28, 0.022])
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low", "Medium", "High"])
    cbar.ax.tick_params(labelsize=8.5, colors="#CBD5E1", length=0)
    cbar.outline.set_edgecolor("#475569")

    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.11, wspace=0.08, hspace=0.18)
    fig.savefig(out_path, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)


def pick_test_sample(data_dir: Path, cls_name: str, sample_index: int = 0) -> Path:
    cls_dir = data_dir / cls_name
    files = sorted(
        p for p in cls_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if not files:
        raise FileNotFoundError(f"No images found in {cls_dir}")
    return files[min(sample_index, len(files) - 1)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Grad-CAM 2x5 grid for DocGuard KYC.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/docguard_mobilenetv3.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/gradcam_grid.png"))
    parser.add_argument("--alpha", type=float, default=0.45, help="Heatmap overlay blend ratio.")
    parser.add_argument("--sample-index", type=int, default=0, help="Sorted index per class folder.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, classes, img_size, mean, std, model_name = load_model(args.checkpoint)
    layer_name, target_layer = find_last_spatial_conv(model, img_size=img_size)
    print(f"Loaded {args.checkpoint} ({model_name})")
    print(f"Target Grad-CAM layer: {layer_name}")

    ordered_classes = [c for c in DISPLAY_ORDER if c in classes] or classes
    entries: List[Dict[str, object]] = []

    for cls_name in ordered_classes:
        img_path = pick_test_sample(args.data_dir, cls_name, sample_index=args.sample_index)
        orig_rgb, tensor = preprocess_image(img_path, img_size, mean, std)
        cam, pred_idx, conf = compute_gradcam(model, target_layer, tensor)
        overlay_rgb = overlay_heatmap(orig_rgb, cam, alpha=args.alpha)
        pred_label = classes[pred_idx]
        entries.append(
            {
                "path": str(img_path),
                "true_label": cls_name,
                "pred_label": pred_label,
                "confidence": conf,
                "orig_rgb": orig_rgb,
                "overlay_rgb": overlay_rgb,
            }
        )
        print(f"  {cls_name:<8} | {img_path.name:<22} -> pred={pred_label:<8} ({conf * 100:.2f}%)")

    save_gradcam_grid(entries, args.output, model_name=model_name, layer_name=layer_name)
    print(f"Saved Grad-CAM grid: {args.output}")


if __name__ == "__main__":
    main()
