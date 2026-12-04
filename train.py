"""Phase 2 training script for custom from-scratch CNN detection on COCO data."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import IMAGENET_MEAN, IMAGENET_STD, build_dataloaders


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible initialization and batching."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select CUDA when available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ResidualStage(nn.Module):
    """Two-conv 3x3 residual block with optional 1x1 skip projection and 2x spatial pooling."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

        # 1x1 projection aligns channel dimensions when stage width doubles.
        self.skip: nn.Module = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + identity)
        return self.pool(out)


class CustomCircuitCNN(nn.Module):
    """4-stage residual CNN from scratch predicting object presence and [cx, cy, w, h]."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        # Four 2x pooling stages reduce 128x128 inputs to 8x8 maps with low CPU cost.
        self.backbone = nn.Sequential(
            ResidualStage(in_channels, 32),
            ResidualStage(32, 64),
            ResidualStage(64, 128),
            ResidualStage(128, 256),
        )
        self.head_pool = nn.AdaptiveAvgPool2d(1)
        self.head_proj = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1),
        )
        self.presence_head = nn.Linear(128, 1)
        self.bbox_head = nn.Linear(128, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.head_proj(self.head_pool(self.backbone(x)))
        # Squeeze only the trailing head dim so batch_size=1 still preserves shape [B].
        presence_logit = self.presence_head(features).squeeze(-1)
        bbox_pred = torch.sigmoid(self.bbox_head(features))
        return presence_logit, bbox_pred


def prepare_batch_targets(
    targets: list[dict[str, Any]],
    img_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract normalized largest-box [cx, cy, w, h] targets and binary presence flags on device."""
    batch_size = len(targets)
    presence = torch.zeros((batch_size,), dtype=torch.float32, device=device)
    bbox_targets = torch.zeros((batch_size, 4), dtype=torch.float32, device=device)
    has_box = torch.zeros((batch_size,), dtype=torch.bool, device=device)

    scale = float(img_size)
    for idx, tgt in enumerate(targets):
        boxes = tgt["boxes"]
        if boxes.shape[0] == 0:
            continue
        areas = boxes[:, 2] * boxes[:, 3]
        best_idx = int(torch.argmax(areas).item())
        x, y, w, h = boxes[best_idx].tolist()

        cx = (x + 0.5 * w) / scale
        cy = (y + 0.5 * h) / scale
        nw = w / scale
        nh = h / scale

        presence[idx] = 1.0
        has_box[idx] = True
        bbox_targets[idx] = torch.tensor(
            [
                min(max(cx, 0.0), 1.0),
                min(max(cy, 0.0), 1.0),
                min(max(nw, 0.0), 1.0),
                min(max(nh, 0.0), 1.0),
            ],
            dtype=torch.float32,
            device=device,
        )

    return presence, bbox_targets, has_box


def _compute_batch_iou(pred_cxcywh: torch.Tensor, tgt_cxcywh: torch.Tensor) -> float:
    """Compute mean axis-aligned IoU on normalized [cx, cy, w, h] boxes."""
    if pred_cxcywh.shape[0] == 0:
        return 0.0
    px1 = pred_cxcywh[:, 0] - 0.5 * pred_cxcywh[:, 2]
    py1 = pred_cxcywh[:, 1] - 0.5 * pred_cxcywh[:, 3]
    px2 = pred_cxcywh[:, 0] + 0.5 * pred_cxcywh[:, 2]
    py2 = pred_cxcywh[:, 1] + 0.5 * pred_cxcywh[:, 3]

    tx1 = tgt_cxcywh[:, 0] - 0.5 * tgt_cxcywh[:, 2]
    ty1 = tgt_cxcywh[:, 1] - 0.5 * tgt_cxcywh[:, 3]
    tx2 = tgt_cxcywh[:, 0] + 0.5 * tgt_cxcywh[:, 2]
    ty2 = tgt_cxcywh[:, 1] + 0.5 * tgt_cxcywh[:, 3]

    inter_w = torch.clamp(torch.min(px2, tx2) - torch.max(px1, tx1), min=0.0)
    inter_h = torch.clamp(torch.min(py2, ty2) - torch.max(py1, ty1), min=0.0)
    inter = inter_w * inter_h

    area_p = torch.clamp(px2 - px1, min=0.0) * torch.clamp(py2 - py1, min=0.0)
    area_t = torch.clamp(tx2 - tx1, min=0.0) * torch.clamp(ty2 - ty1, min=0.0)
    union = torch.clamp(area_p + area_t - inter, min=1e-6)
    return float((inter / union).mean().item())


def compute_detection_loss(
    presence_logit: torch.Tensor,
    bbox_pred: torch.Tensor,
    presence_target: torch.Tensor,
    bbox_target: torch.Tensor,
    has_box: torch.Tensor,
    bbox_weight: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine BCE presence loss with SmoothL1 box loss masked to positive-box samples."""
    presence_loss = F.binary_cross_entropy_with_logits(presence_logit, presence_target)
    if bool(has_box.any().item()):
        bbox_loss = F.smooth_l1_loss(bbox_pred[has_box], bbox_target[has_box])
    else:
        bbox_loss = presence_logit.new_zeros(())
    total_loss = presence_loss + bbox_weight * bbox_loss
    return total_loss, presence_loss, bbox_loss


def _cxcywh_to_xyxy_px(box_norm: np.ndarray, img_size: int) -> tuple[int, int, int, int]:
    cx, cy, w, h = (float(v) * img_size for v in box_norm)
    x1 = int(np.clip(round(cx - 0.5 * w), 0, img_size - 1))
    y1 = int(np.clip(round(cy - 0.5 * h), 0, img_size - 1))
    x2 = int(np.clip(round(cx + 0.5 * w), 0, img_size - 1))
    y2 = int(np.clip(round(cy + 0.5 * h), 0, img_size - 1))
    return x1, y1, x2, y2


def render_prediction_strip(
    images: torch.Tensor,
    bbox_target: torch.Tensor,
    has_box: torch.Tensor,
    presence_logit: torch.Tensor,
    bbox_pred: torch.Tensor,
    img_size: int,
    max_samples: int = 4,
) -> torch.Tensor:
    """Denormalize samples and overlay GT (green) and predicted (red) boxes for TensorBoard."""
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    probs = torch.sigmoid(presence_logit).detach().cpu().numpy()
    preds = bbox_pred.detach().cpu().numpy()
    tgts = bbox_target.detach().cpu().numpy()
    flags = has_box.detach().cpu().numpy()
    imgs_np = images[:max_samples].detach().cpu().numpy()

    panels: list[np.ndarray] = []
    for i in range(imgs_np.shape[0]):
        hwc = np.transpose(imgs_np[i], (1, 2, 0))
        rgb = np.clip((hwc * std + mean) * 255.0, 0.0, 255.0).astype(np.uint8).copy()

        if flags[i]:
            gx1, gy1, gx2, gy2 = _cxcywh_to_xyxy_px(tgts[i], img_size)
            cv2.rectangle(rgb, (gx1, gy1), (gx2, gy2), (40, 220, 40), 2)

        px1, py1, px2, py2 = _cxcywh_to_xyxy_px(preds[i], img_size)
        cv2.rectangle(rgb, (px1, py1), (px2, py2), (240, 50, 50), 2)
        cv2.putText(
            rgb,
            f"p={probs[i]:.2f}",
            (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
        panels.append(rgb)

    strip = np.concatenate(panels, axis=1)
    chw = np.transpose(strip, (2, 0, 1)).astype(np.float32) / 255.0
    return torch.from_numpy(chw)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    img_size: int,
    bbox_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
    capture_preview: bool = False,
) -> tuple[dict[str, float], torch.Tensor | None]:
    """Run one train or eval pass, keeping metric aggregation in a single shared loop."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss_sum = 0.0
    pres_loss_sum = 0.0
    bbox_loss_sum = 0.0
    correct = 0
    total_samples = 0
    iou_sum = 0.0
    pos_batches = 0
    preview_strip: torch.Tensor | None = None

    with torch.set_grad_enabled(is_train):
        for batch_idx, (images, targets) in enumerate(loader):
            images = images.to(device)
            presence_tgt, bbox_tgt, has_box = prepare_batch_targets(
                targets, img_size=img_size, device=device
            )

            if is_train:
                optimizer.zero_grad()
            presence_logit, bbox_pred = model(images)
            loss, pres_loss, bbox_loss = compute_detection_loss(
                presence_logit,
                bbox_pred,
                presence_tgt,
                bbox_tgt,
                has_box,
                bbox_weight=bbox_weight,
            )
            if is_train:
                loss.backward()
                optimizer.step()
            elif capture_preview and batch_idx == 0:
                preview_strip = render_prediction_strip(
                    images=images,
                    bbox_target=bbox_tgt,
                    has_box=has_box,
                    presence_logit=presence_logit,
                    bbox_pred=bbox_pred,
                    img_size=img_size,
                )

            bs = images.shape[0]
            total_samples += bs
            total_loss_sum += float(loss.item()) * bs
            pres_loss_sum += float(pres_loss.item()) * bs
            bbox_loss_sum += float(bbox_loss.item()) * bs
            preds_pos = torch.sigmoid(presence_logit) >= 0.5
            correct += int((preds_pos == (presence_tgt >= 0.5)).sum().item())

            if bool(has_box.any().item()):
                iou_sum += _compute_batch_iou(bbox_pred[has_box].detach(), bbox_tgt[has_box])
                pos_batches += 1

    metrics = {
        "loss": round(total_loss_sum / max(total_samples, 1), 5),
        "presence_loss": round(pres_loss_sum / max(total_samples, 1), 5),
        "bbox_loss": round(bbox_loss_sum / max(total_samples, 1), 5),
        "presence_acc": round(correct / max(total_samples, 1), 4),
        "mean_iou": round(iou_sum / max(pos_batches, 1), 4),
    }
    return metrics, preview_strip


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    img_size: int,
    bbox_weight: float,
) -> dict[str, float]:
    """Run one manual training epoch and return averaged losses, accuracy, and IoU."""
    metrics, _ = _run_epoch(
        model, loader, device, img_size, bbox_weight, optimizer=optimizer
    )
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    img_size: int,
    bbox_weight: float,
) -> tuple[dict[str, float], torch.Tensor | None]:
    """Evaluate validation split and render a prediction strip from batch 0."""
    return _run_epoch(
        model, loader, device, img_size, bbox_weight, optimizer=None, capture_preview=True
    )


def _log_tensorboard(
    writer: SummaryWriter,
    epoch: int,
    lr: float,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    preview_strip: torch.Tensor | None,
) -> None:
    """Write per-epoch scalar metrics and validation box previews to TensorBoard."""
    for key in ("loss", "presence_loss", "bbox_loss", "presence_acc", "mean_iou"):
        writer.add_scalar(f"{key}/train", train_metrics[key], epoch)
        writer.add_scalar(f"{key}/val", val_metrics[key], epoch)
    writer.add_scalar("lr", lr, epoch)
    if preview_strip is not None:
        writer.add_image("val/predictions_gt_green_pred_red", preview_strip, epoch)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train custom from-scratch CNN on COCO PCB dataset."
    )
    parser.add_argument("--annotations-path", type=Path, default=Path("data/annotations.json"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw_images"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bbox-weight", type=float, default=5.0)
    parser.add_argument(
        "--patience", type=int, default=3, help="Early stopping patience in epochs."
    )
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = args.runs_dir / "tb"
    ckpt_path = args.runs_dir / "best_model.pt"
    metrics_path = args.runs_dir / "metrics_log.json"

    train_loader, val_loader = build_dataloaders(
        annotations_path=args.annotations_path,
        images_dir=args.images_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        val_split=args.val_split,
        seed=args.seed,
    )

    model = CustomCircuitCNN(in_channels=3).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1
    )
    writer = SummaryWriter(log_dir=str(tb_dir))

    print(
        f"[info] Training CustomCircuitCNN ({param_count:,} params) on {device} | "
        f"train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, epochs={args.epochs}"
    )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    stopped_early = False
    history: list[dict[str, Any]] = []

    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch - 1)

            current_lr = float(optimizer.param_groups[0]["lr"])
            train_metrics = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                device=device,
                img_size=args.img_size,
                bbox_weight=args.bbox_weight,
            )
            val_metrics, preview_strip = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                img_size=args.img_size,
                bbox_weight=args.bbox_weight,
            )
            scheduler.step()
            elapsed = round(time.perf_counter() - t0, 2)

            _log_tensorboard(writer, epoch, current_lr, train_metrics, val_metrics, preview_strip)

            epoch_record = {
                "epoch": epoch,
                "lr": round(current_lr, 6),
                "duration_sec": elapsed,
                "train": train_metrics,
                "val": val_metrics,
            }
            history.append(epoch_record)

            print(
                f"Epoch {epoch}/{args.epochs} ({elapsed}s) | lr={current_lr:.6f} | "
                f"train_loss={train_metrics['loss']:.4f} "
                f"(acc={train_metrics['presence_acc']:.3f}, iou={train_metrics['mean_iou']:.3f}) | "
                f"val_loss={val_metrics['loss']:.4f} "
                f"(acc={val_metrics['presence_acc']:.3f}, iou={val_metrics['mean_iou']:.3f})"
            )

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch
                epochs_without_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": best_val_loss,
                        "img_size": args.img_size,
                    },
                    ckpt_path,
                )
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= args.patience:
                    stopped_early = True
                    print(
                        f"[info] Early stopping triggered at epoch {epoch} "
                        f"(patience={args.patience})."
                    )
                    break
    finally:
        writer.flush()
        writer.close()

    log_payload = {
        "config": {
            "model": "CustomCircuitCNN",
            "trainable_params": param_count,
            "device": str(device),
            "img_size": args.img_size,
            "batch_size": args.batch_size,
            "epochs_requested": args.epochs,
            "initial_lr": args.lr,
            "bbox_weight": args.bbox_weight,
            "patience": args.patience,
            "seed": args.seed,
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
        },
        "summary": {
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 5),
            "epochs_completed": len(history),
            "stopped_early": stopped_early,
            "checkpoint_path": str(ckpt_path),
            "tensorboard_dir": str(tb_dir),
        },
        "epochs": history,
    }
    metrics_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
    print(
        f"[done] Best model saved to {ckpt_path} "
        f"(epoch {best_epoch}, val_loss={best_val_loss:.5f})"
    )
    print(f"[done] Structured metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
