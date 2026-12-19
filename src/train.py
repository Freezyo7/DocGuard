"""Train MobileNetV3-Small (timm) for 5-class KYC document quality classification.

Classes are loaded from ``data/train``, ``data/val``, and ``data/test`` via
``torchvision.datasets.ImageFolder`` (sorted alphabetically).

Outputs saved under ``artifacts/``:
- ``docguard_mobilenetv3.pt``: best checkpoint selected by validation macro-F1
- ``labels.json``: class index mappings
- ``metrics.json``: test accuracy, macro-F1, per-class metrics, CPU latency, and history
- ``confusion_matrix.png``: high-DPI confusion matrix visualization
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MODEL_NAME = "mobilenetv3_small_100"
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PREFERRED_CLASS_ORDER = ("valid", "blur", "glare", "cropped", "rotated")


def set_seed(seed: int) -> None:
    """Make training deterministic across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(img_size: int = IMG_SIZE) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return train and eval transforms.

    Avoids label-altering augmentations (blur, crop, rotation, glare/brightness)
    so ground-truth document quality classes remain intact.
    """
    base = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    train_tf = transforms.Compose(base)
    eval_tf = transforms.Compose(base)
    return train_tf, eval_tf


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, object]:
    """Run evaluation on a DataLoader and return loss, predictions, and metrics."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "preds": all_preds,
        "targets": all_targets,
    }


def benchmark_cpu_latency(
    model: nn.Module,
    img_size: int = IMG_SIZE,
    warmup: int = 10,
    runs: int = 100,
) -> Dict[str, float]:
    """Measure single-image CPU inference latency (ms)."""
    cpu_model = model.to(torch.device("cpu")).eval()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = cpu_model(dummy)

        timings_ms: List[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = cpu_model(dummy)
            t1 = time.perf_counter()
            timings_ms.append((t1 - t0) * 1000.0)

    arr = np.array(timings_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "runs": runs,
        "warmup": warmup,
    }


def save_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    out_path: Path,
    accuracy: float,
    macro_f1: float,
) -> None:
    """Render and save a clean high-DPI confusion matrix heatmap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1))

    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Row-normalized recall", rotation=270, labelpad=16, fontsize=10, color="#334155")
    cbar.ax.tick_params(labelsize=9, colors="#475569")

    labels_upper = [c.upper() for c in classes]
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels_upper, fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_yticklabels(labels_upper, fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=10, color="#0F172A")
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold", labelpad=10, color="#0F172A")

    # Annotate cells with count + percentage
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(cm[i, j])
            pct = cm_norm[i, j] * 100.0
            text_color = "#FFFFFF" if cm_norm[i, j] >= 0.55 else "#0F172A"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
                color=text_color,
            )

    # Subtle grid lines between cells
    ax.set_xticks(np.arange(-0.5, len(classes), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(classes), 1), minor=True)
    ax.grid(which="minor", color="#E2E8F0", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.suptitle(
        f"DocGuard KYC — Confusion Matrix ({MODEL_NAME})",
        fontsize=13,
        fontweight="bold",
        y=0.975,
        color="#0F172A",
    )
    fig.text(
        0.5,
        0.922,
        f"Test Accuracy: {accuracy * 100:.2f}%   |   Macro-F1: {macro_f1:.4f}   |   N = {int(cm.sum())} images",
        ha="center",
        fontsize=9.8,
        color="#475569",
    )

    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.0)

    fig.tight_layout(rect=(0, 0, 1, 0.895))
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def reorder_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    desired_order: Tuple[str, ...] = PREFERRED_CLASS_ORDER,
) -> Tuple[np.ndarray, List[str]]:
    """Reorder matrix rows/cols for readable presentation if all classes match."""
    if set(classes) == set(desired_order):
        order = [classes.index(c) for c in desired_order]
        return cm[np.ix_(order, order)], list(desired_order)
    return cm, classes


def train(args: argparse.Namespace) -> Dict[str, object]:
    set_seed(args.seed)
    data_dir: Path = args.data_dir
    artifacts_dir: Path = args.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = device.type == "cuda"
    num_workers = args.num_workers if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"

    print(f"Device: {device} | AMP: {use_amp} | Model: {MODEL_NAME} | Epochs: {args.epochs}")

    train_tf, eval_tf = build_transforms(args.img_size)
    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tf)

    if not (train_ds.classes == val_ds.classes == test_ds.classes):
        raise ValueError(
            f"Class mismatch across splits: train={train_ds.classes}, "
            f"val={val_ds.classes}, test={test_ds.classes}"
        )

    classes = list(train_ds.classes)
    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}")
    print(f"Split sizes -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = artifacts_dir / "docguard_mobilenetv3.pt"
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    history: List[Dict[str, float]] = []

    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=pin_memory)
            targets = targets.to(device, non_blocking=pin_memory)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            running_correct += int((torch.argmax(logits, dim=1) == targets).sum().item())
            running_total += bs

        scheduler.step()
        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)

        val_res = evaluate(model, val_loader, criterion, device, use_amp)
        ep_sec = time.perf_counter() - ep_t0
        current_lr = float(optimizer.param_groups[0]["lr"])

        history.append(
            {
                "epoch": epoch,
                "lr": round(current_lr, 8),
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(float(val_res["loss"]), 5),
                "val_acc": round(float(val_res["accuracy"]), 5),
                "val_macro_f1": round(float(val_res["macro_f1"]), 5),
                "epoch_sec": round(ep_sec, 2),
            }
        )

        # Save best checkpoint by validation macro-F1 (tie-break by lower val loss)
        is_best = (val_res["macro_f1"] > best_val_f1 + 1e-6) or (
            abs(float(val_res["macro_f1"]) - best_val_f1) <= 1e-6
            and float(val_res["loss"]) < best_val_loss
        )
        marker = ""
        if is_best:
            best_val_f1 = float(val_res["macro_f1"])
            best_val_loss = float(val_res["loss"])
            best_epoch = epoch
            torch.save(
                {
                    "model_name": MODEL_NAME,
                    "num_classes": num_classes,
                    "classes": classes,
                    "class_to_idx": train_ds.class_to_idx,
                    "idx_to_class": {i: c for i, c in enumerate(classes)},
                    "image_size": args.img_size,
                    "mean": list(IMAGENET_MEAN),
                    "std": list(IMAGENET_STD),
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_f1,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            marker = "  [BEST]"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:5.1f}s) | "
            f"lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_res['loss']:.4f} acc={val_res['accuracy']:.4f} "
            f"macro_f1={val_res['macro_f1']:.4f}{marker}",
            flush=True,
        )

    total_train_sec = time.perf_counter() - t_start
    print(f"\nTraining finished in {total_train_sec:.1f}s. Best val macro-F1={best_val_f1:.4f} at epoch {best_epoch}.")

    # Load best checkpoint for test evaluation
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])

    test_res = evaluate(model, test_loader, criterion, device, use_amp)
    y_true: List[int] = list(test_res["targets"])
    y_pred: List[int] = list(test_res["preds"])

    test_acc = float(accuracy_score(y_true, y_pred))
    test_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec, rec, f1_per, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )

    per_class: Dict[str, Dict[str, float]] = {}
    for idx, cls_name in enumerate(classes):
        per_class[cls_name] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1_per[idx]), 4),
            "support": int(sup[idx]),
        }

    # Confusion matrix (save ordered version for clean visual readability)
    cm_raw = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_plot, plot_classes = reorder_confusion_matrix(cm_raw, classes)
    cm_path = artifacts_dir / "confusion_matrix.png"
    save_confusion_matrix(cm_plot, plot_classes, cm_path, test_acc, test_macro_f1)

    # Single-image CPU inference latency benchmark
    print("Benchmarking single-image CPU inference latency...")
    latency = benchmark_cpu_latency(model, img_size=args.img_size, warmup=10, runs=100)

    # Save labels.json
    labels_payload = {
        "classes": classes,
        "class_to_idx": {c: i for i, c in enumerate(classes)},
        "idx_to_class": {str(i): c for i, c in enumerate(classes)},
        "image_size": args.img_size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
    }
    labels_path = artifacts_dir / "labels.json"
    labels_path.write_text(json.dumps(labels_payload, indent=2), encoding="utf-8")

    # Save metrics.json
    metrics_payload = {
        "project": "docguard-kyc",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": MODEL_NAME,
        "pretrained": True,
        "device_trained": str(device),
        "mixed_precision": use_amp,
        "seed": args.seed,
        "hyperparameters": {
            "image_size": args.img_size,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "optimizer": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "scheduler": "CosineAnnealingLR",
            "loss": "CrossEntropyLoss",
        },
        "best_checkpoint": {
            "path": ckpt_path.as_posix(),
            "best_epoch": best_epoch,
            "best_val_macro_f1": round(best_val_f1, 4),
            "best_val_loss": round(best_val_loss, 4),
            "training_time_sec": round(total_train_sec, 2),
        },
        "test_metrics": {
            "num_samples": len(y_true),
            "loss": round(float(test_res["loss"]), 4),
            "accuracy": round(test_acc, 4),
            "macro_f1": round(test_macro_f1, 4),
            "per_class": per_class,
            "confusion_matrix_order": plot_classes,
            "confusion_matrix": cm_plot.tolist(),
        },
        "cpu_inference_latency": latency,
        "history": history,
        "artifacts": {
            "checkpoint": ckpt_path.as_posix(),
            "labels": labels_path.as_posix(),
            "confusion_matrix": cm_path.as_posix(),
        },
    }
    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n=== Test Results ===")
    print(f"Accuracy : {test_acc * 100:.2f}%")
    print(f"Macro-F1 : {test_macro_f1:.4f}")
    print(f"CPU latency (1 image): {latency['mean_ms']:.2f} ms mean (p50={latency['p50_ms']:.2f} ms, p95={latency['p95_ms']:.2f} ms)")
    print("Per-class metrics:")
    for cls_name, vals in per_class.items():
        print(
            f"  {cls_name:<8} P={vals['precision']:.4f}  R={vals['recall']:.4f}  "
            f"F1={vals['f1']:.4f}  (n={vals['support']})"
        )
    print(f"\nSaved: {ckpt_path}")
    print(f"Saved: {labels_path}")
    print(f"Saved: {metrics_path}")
    print(f"Saved: {cm_path}")
    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DocGuard KYC document quality classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
