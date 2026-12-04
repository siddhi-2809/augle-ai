"""Phase 1 data collection and zero-shot COCO annotation pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, TypeVar
from urllib.parse import quote_plus

import numpy as np
import requests
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from playwright.sync_api import BrowserContext, Page, sync_playwright
from ultralytics import YOLOE

T = TypeVar("T")

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducible sampling and model inference."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def retry_call(
    func: Callable[[], T],
    retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    """Retry a callable with exponential backoff so transient network errors don't abort the run."""
    wait = delay
    for attempt in range(1, retries + 1):
        try:
            return func()
        except exceptions:
            if attempt == retries:
                raise
            time.sleep(wait)
            wait *= backoff
    raise RuntimeError("Unreachable retry state")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "object"


def _build_queries(category: str) -> list[str]:
    """Generate focused query variants to gather enough unique high-res URLs for one category."""
    return [
        category,
        f"{category} high resolution",
        f"{category} close up",
        f"{category} top view",
        f"{category} macro photo",
    ]


def _scrape_bing_urls(page: Page, query: str, max_urls: int) -> list[str]:
    """Extract original high-res image URLs embedded in Bing Image search result metadata."""
    search_url = (
        f"https://www.bing.com/images/search?q={quote_plus(query)}"
        "&qft=+filterui:imagesize-large&form=IRFLTR"
    )
    retry_call(lambda: page.goto(search_url, wait_until="domcontentloaded", timeout=25000))
    page.wait_for_timeout(1200)

    urls: list[str] = []
    seen: set[str] = set()

    for _ in range(8):
        raw_items = page.eval_on_selector_all(
            "a.iusc",
            "els => els.map(e => e.getAttribute('m')).filter(Boolean)",
        )
        for item in raw_items:
            try:
                murl = json.loads(item).get("murl")
            except json.JSONDecodeError:
                continue
            if (
                isinstance(murl, str)
                and murl.startswith(("http://", "https://"))
                and murl not in seen
            ):
                seen.add(murl)
                urls.append(murl)
                if len(urls) >= max_urls:
                    return urls

        # Trigger lazy-loaded result batches when scrolling down.
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(900)
        load_more = page.locator("a.btn_seemore")
        if load_more.count() > 0 and load_more.first.is_visible():
            try:
                load_more.first.click(timeout=2000)
                page.wait_for_timeout(900)
            except Exception:
                pass

    return urls


def _scrape_wikimedia_urls(page: Page, query: str, max_urls: int) -> list[str]:
    """Fallback scraper using Wikimedia Commons MediaSearch for clean open-licensed photos."""
    search_url = (
        "https://commons.wikimedia.org/w/index.php"
        f"?search={quote_plus(query)}&title=Special:MediaSearch&type=image"
    )
    retry_call(lambda: page.goto(search_url, wait_until="domcontentloaded", timeout=25000))
    page.wait_for_timeout(1500)

    urls: list[str] = []
    seen: set[str] = set()

    for _ in range(5):
        thumbs = page.eval_on_selector_all(
            "img.sd-image",
            "els => els.map(e => e.currentSrc || e.src).filter(Boolean)",
        )
        for src in thumbs:
            # Upscale Wikimedia thumbnail URLs when possible so they pass the min-size check.
            hi_res = re.sub(r"/\d+px-([^/]+)$", r"/1024px-\1", src)
            if hi_res.startswith(("http://", "https://")) and hi_res not in seen:
                seen.add(hi_res)
                urls.append(hi_res)
                if len(urls) >= max_urls:
                    return urls
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(900)

    return urls


def scrape_image_urls(category: str, needed_count: int) -> list[str]:
    """Collect candidate high-resolution image URLs via headless Chromium with source fallback."""
    # Oversample URLs since some links fail to download or fall below the minimum resolution.
    url_target = max(needed_count * 3, 60)
    collected: list[str] = []
    seen: set[str] = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context: BrowserContext = browser.new_context(
            user_agent=DEFAULT_USER_AGENT,
            viewport={"width": 1366, "height": 900},
        )
        page = context.new_page()

        try:
            for query in _build_queries(category):
                if len(collected) >= url_target:
                    break
                try:
                    batch = _scrape_bing_urls(page, query, url_target - len(collected))
                    for url in batch:
                        if url not in seen:
                            seen.add(url)
                            collected.append(url)
                except Exception as exc:
                    print(f"[warn] Bing scrape failed for '{query}': {exc}")

            if len(collected) < url_target:
                try:
                    fallback_batch = _scrape_wikimedia_urls(
                        page, category, url_target - len(collected)
                    )
                    for url in fallback_batch:
                        if url not in seen:
                            seen.add(url)
                            collected.append(url)
                except Exception as exc:
                    print(f"[warn] Wikimedia fallback scrape failed: {exc}")
        finally:
            context.close()
            browser.close()

    return collected


def _validate_and_decode_image(raw_bytes: bytes, min_size: int) -> Image.Image | None:
    """Verify image integrity, apply EXIF orientation, and enforce minimum dimensions."""
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < min_size or height < min_size:
                return None
            # Normalize to RGB so downstream detectors never hit palette/CMYK mode issues.
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def _scan_existing_images(raw_dir: Path, min_size: int) -> tuple[list[Path], set[str]]:
    """Index already-downloaded valid images and their hashes so re-runs avoid duplicate work."""
    valid_paths: list[Path] = []
    seen_hashes: set[str] = set()
    if not raw_dir.exists():
        return valid_paths, seen_hashes

    for path in sorted(raw_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        try:
            data = path.read_bytes()
            with Image.open(BytesIO(data)) as img:
                w, h = img.size
            if w < min_size or h < min_size:
                continue
            seen_hashes.add(hashlib.sha256(data).hexdigest())
            valid_paths.append(path)
        except Exception:
            continue

    return valid_paths, seen_hashes


def download_valid_images(
    urls: list[str],
    raw_dir: Path,
    category: str,
    target_count: int,
    min_size: int,
    existing_paths: list[Path],
    seen_hashes: set[str],
) -> list[Path]:
    """Download, verify, deduplicate, and save high-res images until target_count is reached."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = list(existing_paths)
    slug = _slugify(category)
    next_idx = len(saved_paths) + 1

    session = requests.Session()
    session.headers.update({"User-Agent": DEFAULT_USER_AGENT})

    def fetch_bytes(url: str) -> bytes:
        resp = session.get(url, timeout=12)
        resp.raise_for_status()
        return resp.content

    for url in urls:
        if len(saved_paths) >= target_count:
            break
        try:
            data = retry_call(
                lambda u=url: fetch_bytes(u),
                retries=2,
                delay=0.5,
                exceptions=(requests.RequestException,),
            )
        except Exception:
            continue

        img = _validate_and_decode_image(data, min_size=min_size)
        if img is None:
            continue

        out_buf = BytesIO()
        img.save(out_buf, format="JPEG", quality=92)
        jpeg_bytes = out_buf.getvalue()
        digest = hashlib.sha256(jpeg_bytes).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)

        while True:
            out_path = raw_dir / f"{slug}_{next_idx:04d}.jpg"
            next_idx += 1
            if not out_path.exists():
                break

        out_path.write_bytes(jpeg_bytes)
        saved_paths.append(out_path)

    return saved_paths


def _polygon_area(coords: list[float]) -> float:
    """Compute polygon area via the shoelace formula for flat [x1, y1, ...] coordinates."""
    xs = coords[0::2]
    ys = coords[1::2]
    if len(xs) < 3:
        return 0.0
    area = 0.0
    n = len(xs)
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) * 0.5


def _clip_polygon(poly_xy: np.ndarray, width: int, height: int) -> list[float]:
    """Clamp mask polygon vertices to image bounds and flatten to COCO [x1, y1, ...] format."""
    if poly_xy.ndim != 2 or poly_xy.shape[0] < 3:
        return []
    clipped = np.column_stack(
        [
            np.clip(poly_xy[:, 0], 0.0, float(width)),
            np.clip(poly_xy[:, 1], 0.0, float(height)),
        ]
    )
    return [round(float(v), 2) for v in clipped.reshape(-1)]


def _build_detection_prompts(category: str) -> list[str]:
    """Expand multi-word technical categories with short synonyms for stronger CLIP recall."""
    prompts = [category]
    if category.strip().lower() == "printed circuit board":
        prompts.extend(["circuit board", "electronic circuit board"])
    return list(dict.fromkeys(prompts))


def run_zero_shot_annotation(
    image_paths: list[Path],
    category: str,
    model_name: str = "yoloe-11s-seg.pt",
    conf: float = 0.12,
) -> dict[str, Any]:
    """Run open-vocabulary YOLOE detection/segmentation and build a COCO dataset dict."""
    model = YOLOE(model_name)
    model.set_classes(_build_detection_prompts(category))

    images_coco: list[dict[str, Any]] = []
    annotations_coco: list[dict[str, Any]] = []
    categories_coco = [{"id": 1, "name": category, "supercategory": "object"}]

    ann_id = 1
    for img_id, img_path in enumerate(image_paths, start=1):
        with Image.open(img_path) as im:
            width, height = im.size

        images_coco.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        )

        # Class-agnostic NMS merges overlapping boxes emitted by synonym prompts.
        results = model.predict(
            source=str(img_path),
            conf=conf,
            iou=0.5,
            agnostic_nms=True,
            verbose=False,
        )
        if not results:
            continue
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            continue

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        masks_xy = result.masks.xy if result.masks is not None else None

        for det_idx, box in enumerate(boxes_xyxy):
            x1 = float(np.clip(box[0], 0.0, float(width)))
            y1 = float(np.clip(box[1], 0.0, float(height)))
            x2 = float(np.clip(box[2], 0.0, float(width)))
            y2 = float(np.clip(box[3], 0.0, float(height)))
            w = round(x2 - x1, 2)
            h = round(y2 - y1, 2)
            if w <= 0.0 or h <= 0.0:
                continue

            bbox = [round(x1, 2), round(y1, 2), w, h]
            segmentation: list[list[float]] = []
            area = round(w * h, 2)

            if masks_xy is not None and det_idx < len(masks_xy):
                poly = _clip_polygon(masks_xy[det_idx], width=width, height=height)
                if len(poly) >= 6:
                    poly_area = round(_polygon_area(poly), 2)
                    if poly_area > 0.0:
                        segmentation = [poly]
                        area = poly_area

            annotations_coco.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": area,
                    "segmentation": segmentation,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    return {
        "info": {
            "description": f"Zero-shot collected dataset for '{category}'",
            "version": "1.0",
        },
        "licenses": [],
        "categories": categories_coco,
        "images": images_coco,
        "annotations": annotations_coco,
    }


def validate_coco_schema(coco: dict[str, Any]) -> None:
    """Verify COCO structure, foreign-key references, non-negative bboxes, and positive areas."""
    for key in ("images", "annotations", "categories"):
        if key not in coco or not isinstance(coco[key], list) or len(coco[key]) == 0:
            raise ValueError(f"COCO dataset must contain a non-empty '{key}' list.")

    category_ids: set[int] = set()
    for cat in coco["categories"]:
        if not {"id", "name"}.issubset(cat):
            raise ValueError(f"Category missing required keys: {cat}")
        cid = cat["id"]
        if not isinstance(cid, int) or cid in category_ids:
            raise ValueError(f"Invalid or duplicate category id: {cid}")
        category_ids.add(cid)

    image_dims: dict[int, tuple[int, int]] = {}
    for img in coco["images"]:
        if not {"id", "file_name", "width", "height"}.issubset(img):
            raise ValueError(f"Image entry missing required keys: {img}")
        iid = img["id"]
        if not isinstance(iid, int) or iid in image_dims:
            raise ValueError(f"Invalid or duplicate image id: {iid}")
        if img["width"] <= 0 or img["height"] <= 0:
            raise ValueError(
                f"Image {iid} has non-positive dimensions: {img['width']}x{img['height']}"
            )
        image_dims[iid] = (img["width"], img["height"])

    ann_ids: set[int] = set()
    for ann in coco["annotations"]:
        required = {"id", "image_id", "category_id", "bbox", "area", "iscrowd"}
        if not required.issubset(ann):
            raise ValueError(f"Annotation missing required keys: {ann}")

        aid = ann["id"]
        if not isinstance(aid, int) or aid in ann_ids:
            raise ValueError(f"Invalid or duplicate annotation id: {aid}")
        ann_ids.add(aid)

        if ann["image_id"] not in image_dims:
            raise ValueError(f"Annotation {aid} references unknown image_id={ann['image_id']}")
        if ann["category_id"] not in category_ids:
            raise ValueError(
                f"Annotation {aid} references unknown category_id={ann['category_id']}"
            )

        bbox = ann["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Annotation {aid} has invalid bbox format: {bbox}")
        x, y, w, h = bbox
        img_w, img_h = image_dims[ann["image_id"]]
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            raise ValueError(f"Annotation {aid} has non-positive/negative bbox: {bbox}")
        if x + w > img_w + 1e-2 or y + h > img_h + 1e-2:
            raise ValueError(f"Annotation {aid} bbox {bbox} exceeds image bounds {img_w}x{img_h}")

        if not isinstance(ann["area"], (int, float)) or ann["area"] <= 0:
            raise ValueError(f"Annotation {aid} must have positive area, got {ann['area']}")

        seg = ann.get("segmentation", [])
        if isinstance(seg, list):
            for poly in seg:
                if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                    raise ValueError(f"Annotation {aid} has malformed polygon segmentation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape high-res images with Playwright and export zero-shot COCO annotations."
    )
    parser.add_argument(
        "--category", default="printed circuit board", help="Target object category."
    )
    parser.add_argument("--target-count", type=int, default=150, help="Minimum images to collect.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Output directory.")
    parser.add_argument(
        "--min-size", type=int, default=256, help="Minimum image width/height in px."
    )
    parser.add_argument("--model", default="yoloe-11s-seg.pt", help="Ultralytics YOLOE weights.")
    parser.add_argument("--conf", type=float, default=0.12, help="Detection confidence threshold.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on images scraped/annotated for quick test runs.",
    )
    parser.add_argument(
        "--skip-scrape-if-exists",
        action="store_true",
        help="Reuse images already in raw_images/ without running Playwright.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    raw_dir = args.output_dir / "raw_images"
    annotations_path = args.output_dir / "annotations.json"

    goal_count = min(args.target_count, args.max_images) if args.max_images else args.target_count
    existing_paths, seen_hashes = _scan_existing_images(raw_dir, min_size=args.min_size)
    print(f"[info] Found {len(existing_paths)} valid existing images in {raw_dir}")

    if args.skip_scrape_if_exists and existing_paths:
        image_paths = existing_paths[:goal_count]
    elif len(existing_paths) >= goal_count:
        image_paths = existing_paths[:goal_count]
    else:
        needed = goal_count - len(existing_paths)
        print(f"[info] Scraping URLs for '{args.category}' (need {needed} more valid images)...")
        urls = scrape_image_urls(args.category, needed_count=needed)
        print(f"[info] Collected {len(urls)} candidate URLs; downloading and validating...")
        image_paths = download_valid_images(
            urls=urls,
            raw_dir=raw_dir,
            category=args.category,
            target_count=goal_count,
            min_size=args.min_size,
            existing_paths=existing_paths,
            seen_hashes=seen_hashes,
        )

    if len(image_paths) < goal_count:
        raise RuntimeError(
            f"Only collected {len(image_paths)} valid images (target was {goal_count})."
        )

    if args.max_images:
        image_paths = image_paths[: args.max_images]

    print(f"[info] Running zero-shot annotation ({args.model}) on {len(image_paths)} images...")
    coco_data = run_zero_shot_annotation(
        image_paths=image_paths,
        category=args.category,
        model_name=args.model,
        conf=args.conf,
    )

    validate_coco_schema(coco_data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    annotations_path.write_text(json.dumps(coco_data, indent=2), encoding="utf-8")

    print(
        f"[done] Saved {annotations_path} | "
        f"images={len(coco_data['images'])}, "
        f"annotations={len(coco_data['annotations'])}, "
        f"categories={len(coco_data['categories'])}"
    )


if __name__ == "__main__":
    main()
