"""Phase 2 PyTorch Dataset and DataLoader utilities for COCO vision data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _polygon_area(pts: np.ndarray) -> float:
    """Compute signed-free polygon area via the shoelace formula for (N, 2) points."""
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _load_coco_index(
    annotations_path: Path,
    images_dir: Path,
    allowed_image_ids: set[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]], dict[int, int], dict[int, str]]:
    """Parse COCO JSON into image records, per-image annotations, and contiguous class labels."""
    data = json.loads(Path(annotations_path).read_text(encoding="utf-8"))

    categories = sorted(data.get("categories", []), key=lambda c: int(c["id"]))
    cat_id_to_label = {int(cat["id"]): idx for idx, cat in enumerate(categories)}
    label_to_name = {idx: str(cat["name"]) for idx, cat in enumerate(categories)}

    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in data.get("annotations", []):
        img_id = int(ann["image_id"])
        if int(ann["category_id"]) not in cat_id_to_label:
            continue
        anns_by_image.setdefault(img_id, []).append(ann)

    records: list[dict[str, Any]] = []
    for img in data.get("images", []):
        img_id = int(img["id"])
        if allowed_image_ids is not None and img_id not in allowed_image_ids:
            continue
        img_path = Path(images_dir) / str(img["file_name"])
        if not img_path.is_file():
            raise FileNotFoundError(f"COCO image file missing on disk: {img_path}")
        records.append(
            {
                "id": img_id,
                "path": img_path,
                "width": int(img["width"]),
                "height": int(img["height"]),
            }
        )

    return records, anns_by_image, cat_id_to_label, label_to_name


def _build_affine_matrix(
    orig_w: int,
    orig_h: int,
    img_size: int,
    augment: bool,
    rng: np.random.Generator,
    max_rotation: float = 12.0,
    max_translate: float = 0.08,
    scale_range: tuple[float, float] = (0.9, 1.1),
) -> np.ndarray:
    """Compose augmentation affine and resize scale into a single 2x3 matrix.

    Using homogeneous 3x3 matrix multiplication before slicing [:2, :] guarantees
    that rotation around the original image center, pixel translation, and final
    resize scaling apply in the exact same coordinate chain for image and targets.
    """
    m_aug = np.eye(3, dtype=np.float64)
    if augment:
        angle = float(rng.uniform(-max_rotation, max_rotation))
        scale = float(rng.uniform(scale_range[0], scale_range[1]))
        rot_2x3 = cv2.getRotationMatrix2D((orig_w / 2.0, orig_h / 2.0), angle, scale)
        rot_2x3[0, 2] += float(rng.uniform(-max_translate, max_translate) * orig_w)
        rot_2x3[1, 2] += float(rng.uniform(-max_translate, max_translate) * orig_h)
        m_aug[:2, :] = rot_2x3

    sx = img_size / float(orig_w)
    sy = img_size / float(orig_h)
    m_resize = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    composed = m_resize @ m_aug
    return composed[:2, :]


def _apply_affine_points(points: np.ndarray, matrix_2x3: np.ndarray) -> np.ndarray:
    """Project (N, 2) points using a 2x3 affine matrix."""
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    homo = np.hstack([points.astype(np.float64), ones])
    return homo @ matrix_2x3.T


def _transform_bbox(
    bbox: list[float],
    matrix_2x3: np.ndarray,
    img_size: int,
    min_box_px: float = 1.0,
) -> list[float] | None:
    """Warp all 4 bbox corners, clamp [x_min, y_min, x_max, y_max], and drop degenerate boxes."""
    x, y, w, h = (float(v) for v in bbox)
    if w <= 0.0 or h <= 0.0:
        return None

    # Transforming all 4 corners accounts for axis-aligned expansion under rotation.
    corners = np.array(
        [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
        dtype=np.float64,
    )
    warped = _apply_affine_points(corners, matrix_2x3)

    # Clamp extremes before subtracting so edge boxes never yield negative widths/heights.
    x_min = float(np.clip(warped[:, 0].min(), 0.0, float(img_size)))
    y_min = float(np.clip(warped[:, 1].min(), 0.0, float(img_size)))
    x_max = float(np.clip(warped[:, 0].max(), 0.0, float(img_size)))
    y_max = float(np.clip(warped[:, 1].max(), 0.0, float(img_size)))

    new_w = x_max - x_min
    new_h = y_max - y_min
    if new_w < min_box_px or new_h < min_box_px:
        return None

    return [x_min, y_min, new_w, new_h]


def _transform_polygons(
    segmentation: Any,
    matrix_2x3: np.ndarray,
    img_size: int,
    min_poly_area: float = 1.0,
) -> list[torch.Tensor]:
    """Transform COCO polygon points with the affine matrix and clamp inside [0, img_size]."""
    if not isinstance(segmentation, list):
        return []

    transformed: list[torch.Tensor] = []
    for raw_poly in segmentation:
        if not isinstance(raw_poly, list) or len(raw_poly) < 6 or len(raw_poly) % 2 != 0:
            continue
        pts = np.asarray(raw_poly, dtype=np.float64).reshape(-1, 2)
        warped = _apply_affine_points(pts, matrix_2x3)
        warped = np.clip(warped, 0.0, float(img_size))
        if _polygon_area(warped) >= min_poly_area:
            transformed.append(torch.from_numpy(warped.astype(np.float32)))
    return transformed


def _normalize_to_tensor(
    rgb_img: np.ndarray,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> torch.Tensor:
    """Scale uint8 RGB image to [0, 1], standardize per channel, and convert to (C, H, W)."""
    scaled = rgb_img.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normed = (scaled - mean_arr) / std_arr
    chw = np.transpose(normed, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw)).float()


class COCOVisionDataset(Dataset):
    """COCO dataset applying seeded OpenCV affine + resize transforms to images and targets."""

    def __init__(
        self,
        annotations_path: str | Path,
        images_dir: str | Path,
        img_size: int = 128,
        augment: bool = True,
        seed: int = 42,
        allowed_image_ids: set[int] | None = None,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        self.annotations_path = Path(annotations_path)
        self.images_dir = Path(images_dir)
        self.img_size = int(img_size)
        self.augment = augment
        self.seed = int(seed)
        self.mean = mean
        self.std = std
        self._epoch = 0

        (
            self.records,
            self.anns_by_image,
            self.cat_id_to_label,
            self.label_to_name,
        ) = _load_coco_index(
            self.annotations_path,
            self.images_dir,
            allowed_image_ids=allowed_image_ids,
        )

    @property
    def num_classes(self) -> int:
        return len(self.cat_id_to_label)

    def set_epoch(self, epoch: int) -> None:
        """Advance deterministic per-sample RNG across training epochs."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        rec = self.records[idx]
        bgr = cv2.imread(str(rec["path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode image via OpenCV: {rec['path']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]

        # Deterministic per-(seed, epoch, idx) RNG keeps transforms repeatable across workers.
        rng = np.random.default_rng(self.seed + idx + self._epoch * 100_003)
        matrix_2x3 = _build_affine_matrix(
            orig_w=orig_w,
            orig_h=orig_h,
            img_size=self.img_size,
            augment=self.augment,
            rng=rng,
        )

        warped = cv2.warpAffine(
            rgb,
            matrix_2x3,
            (self.img_size, self.img_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        image_tensor = _normalize_to_tensor(warped, mean=self.mean, std=self.std)

        boxes: list[list[float]] = []
        labels: list[int] = []
        polygons: list[list[torch.Tensor]] = []

        for ann in self.anns_by_image.get(rec["id"], []):
            warped_box = _transform_bbox(ann["bbox"], matrix_2x3, img_size=self.img_size)
            if warped_box is None:
                continue
            boxes.append(warped_box)
            labels.append(self.cat_id_to_label[int(ann["category_id"])])
            polygons.append(
                _transform_polygons(ann.get("segmentation", []), matrix_2x3, img_size=self.img_size)
            )

        boxes_tensor = (
            torch.tensor(boxes, dtype=torch.float32)
            if boxes
            else torch.zeros((0, 4), dtype=torch.float32)
        )
        labels_tensor = (
            torch.tensor(labels, dtype=torch.int64)
            if labels
            else torch.zeros((0,), dtype=torch.int64)
        )

        target: dict[str, Any] = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "polygons": polygons,
            "image_id": torch.tensor(rec["id"], dtype=torch.int64),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
        }
        return image_tensor, target


def collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Stack image tensors into (B, C, H, W) while preserving variable-size per-image targets."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


def build_dataloaders(
    annotations_path: str | Path = Path("data/annotations.json"),
    images_dir: str | Path = Path("data/raw_images"),
    img_size: int = 128,
    batch_size: int = 16,
    val_split: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Split COCO image IDs deterministically and return train/val DataLoaders."""
    data = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
    image_ids = sorted(int(img["id"]) for img in data.get("images", []))
    if len(image_ids) < 2:
        raise ValueError(
            f"Need at least 2 images to build train/val splits, found {len(image_ids)}"
        )

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(image_ids).tolist()
    n_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * val_split))))
    val_ids = set(shuffled[:n_val])
    train_ids = set(shuffled[n_val:])

    train_ds = COCOVisionDataset(
        annotations_path=annotations_path,
        images_dir=images_dir,
        img_size=img_size,
        augment=True,
        seed=seed,
        allowed_image_ids=train_ids,
    )
    val_ds = COCOVisionDataset(
        annotations_path=annotations_path,
        images_dir=images_dir,
        img_size=img_size,
        augment=False,
        seed=seed,
        allowed_image_ids=val_ids,
    )

    train_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=train_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader


def _run_self_test() -> None:
    """Validate shapes, batching, zero-annotation handling, and affine geometry alignment."""
    annotations_path = Path("data/annotations.json")
    images_dir = Path("data/raw_images")

    train_loader, val_loader = build_dataloaders(
        annotations_path=annotations_path,
        images_dir=images_dir,
        img_size=128,
        batch_size=16,
        val_split=0.2,
        seed=42,
    )
    assert len(train_loader) > 0 and len(val_loader) > 0, "Expected non-empty DataLoaders"

    # Synthetic white rectangle sanity check to prove affine matrix warps image and box identically.
    synth = np.zeros((200, 300, 3), dtype=np.uint8)
    synth_bbox = [60.0, 40.0, 120.0, 80.0]
    cv2.rectangle(synth, (60, 40), (180, 120), (255, 255, 255), thickness=-1)
    test_rng = np.random.default_rng(7)
    mat = _build_affine_matrix(300, 200, img_size=128, augment=True, rng=test_rng)
    warped_synth = cv2.warpAffine(synth, mat, (128, 128), flags=cv2.INTER_NEAREST)
    warped_box = _transform_bbox(synth_bbox, mat, img_size=128)
    assert warped_box is not None, "Synthetic box should stay inside frame"
    ys, xs = np.where(warped_synth[:, :, 0] > 0)
    wx, wy, ww, wh = warped_box
    assert abs(xs.min() - wx) <= 2.0 and abs(ys.min() - wy) <= 2.0
    assert abs((xs.max() + 1) - (wx + ww)) <= 2.0 and abs((ys.max() + 1) - (wy + wh)) <= 2.0

    # Full dataset iteration sanity check across train and val batches.
    total_boxes = 0
    total_polys = 0
    zero_box_imgs = 0
    multi_box_imgs = 0

    for split_name, loader in (("train", train_loader), ("val", val_loader)):
        for batch_idx, (images, targets) in enumerate(loader):
            assert images.dtype == torch.float32
            assert images.ndim == 4 and images.shape[1:] == (3, 128, 128)
            assert torch.isfinite(images).all(), (
                f"Non-finite pixels in {split_name} batch {batch_idx}"
            )
            assert len(targets) == images.shape[0]

            for tgt in targets:
                boxes = tgt["boxes"]
                labels = tgt["labels"]
                polys = tgt["polygons"]
                assert boxes.ndim == 2 and boxes.shape[1] == 4
                assert labels.ndim == 1 and labels.shape[0] == boxes.shape[0]
                assert len(polys) == boxes.shape[0]

                if boxes.shape[0] == 0:
                    zero_box_imgs += 1
                elif boxes.shape[0] > 1:
                    multi_box_imgs += 1

                if boxes.shape[0] > 0:
                    assert (boxes[:, 0] >= 0.0).all() and (boxes[:, 1] >= 0.0).all()
                    assert (boxes[:, 2] > 0.0).all() and (boxes[:, 3] > 0.0).all()
                    assert (boxes[:, 0] + boxes[:, 2] <= 128.0 + 1e-4).all()
                    assert (boxes[:, 1] + boxes[:, 3] <= 128.0 + 1e-4).all()
                    total_boxes += int(boxes.shape[0])

                for obj_polys in polys:
                    for poly in obj_polys:
                        assert poly.ndim == 2 and poly.shape[1] == 2 and poly.shape[0] >= 3
                        assert (poly >= 0.0).all() and (poly <= 128.0 + 1e-4).all()
                        total_polys += 1

    print(
        f"[self-test OK] train_batches={len(train_loader)}, val_batches={len(val_loader)}, "
        f"train_imgs={len(train_loader.dataset)}, val_imgs={len(val_loader.dataset)}, "
        f"boxes={total_boxes}, polygons={total_polys}, "
        f"zero_ann_imgs={zero_box_imgs}, multi_ann_imgs={multi_box_imgs}"
    )


if __name__ == "__main__":
    _run_self_test()
