"""Phase 3 vector-grounded dataset & training auditor with Python tool calling."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import requests

_DEFAULT_STORE: InMemoryVectorStore | None = None


def _resolve_input_path(primary: str | Path, fallback: str | Path) -> Path:
    """Resolve an artifact path, checking primary location first then repo root."""
    p_primary = Path(primary)
    if p_primary.is_file():
        return p_primary
    p_fallback = Path(fallback)
    if p_fallback.is_file():
        return p_fallback
    raise FileNotFoundError(f"Could not find file at '{p_primary}' or '{p_fallback}'.")


def _tokenize_for_embedding(text: str) -> list[str]:
    """Extract word unigrams, bigrams, and character trigrams for resilient matching."""
    words = re.findall(r"[a-z0-9_.-]+", text.lower())
    tokens = list(words)
    tokens.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    for w in words:
        if len(w) >= 3:
            tokens.extend(w[i : i + 3] for i in range(len(w) - 2))
    return tokens


def _hash_token(token: str, dim: int) -> tuple[int, float]:
    """Map a token deterministically to (bucket_index, sign) using MD5."""
    digest = hashlib.md5(token.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return bucket, sign


class InMemoryVectorStore:
    """Lightweight dense TF-IDF feature-hashed vector store backed by NumPy."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.chunks: list[str] = []
        self.idf = np.ones((dim,), dtype=np.float32)
        self.embeddings = np.zeros((0, dim), dtype=np.float32)

    def _tf_vector(self, text: str) -> np.ndarray:
        counts = np.zeros((self.dim,), dtype=np.float32)
        for tok in _tokenize_for_embedding(text):
            idx, sign = _hash_token(tok, self.dim)
            counts[idx] += sign
        # Sublinear TF damping prevents repeated numbers/keys from dominating cosine score.
        nonzero = counts != 0.0
        counts[nonzero] = np.sign(counts[nonzero]) * (1.0 + np.log1p(np.abs(counts[nonzero])))
        return counts

    def add_texts(self, texts: list[str]) -> None:
        """Index text chunks and compute smoothed IDF-weighted unit vectors."""
        self.chunks = list(texts)
        if not self.chunks:
            self.embeddings = np.zeros((0, self.dim), dtype=np.float32)
            return

        tf_matrix = np.vstack([self._tf_vector(t) for t in self.chunks])
        df = np.sum(tf_matrix != 0.0, axis=0).astype(np.float32)
        n_docs = float(len(self.chunks))
        self.idf = (np.log((1.0 + n_docs) / (1.0 + df)) + 1.0).astype(np.float32)

        weighted = tf_matrix * self.idf
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        self.embeddings = (weighted / norms).astype(np.float32)

    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[str, float]]:
        """Return top-k (chunk_text, cosine_similarity) matches sorted descending."""
        if not self.chunks:
            return []
        q_vec = self._tf_vector(query) * self.idf
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return [(c, 0.0) for c in self.chunks[:top_k]]
        q_unit = q_vec / q_norm
        scores = self.embeddings @ q_unit
        k = min(max(top_k, 1), len(self.chunks))
        top_idx = np.argsort(-scores)[:k]
        return [(self.chunks[int(i)], round(float(scores[int(i)]), 4)) for i in top_idx]

    def retrieve_context(self, query: str, top_k: int = 4) -> list[str]:
        """Return top-k retrieved context chunk strings."""
        return [text for text, _ in self.retrieve(query, top_k=top_k)]


def retrieve_context(
    query: str,
    top_k: int = 4,
    store: InMemoryVectorStore | None = None,
) -> list[str]:
    """Retrieve the top-k relevant context chunks from the provided or default vector store."""
    global _DEFAULT_STORE
    active_store = store or _DEFAULT_STORE
    if active_store is None:
        coco_path = _resolve_input_path("data/annotations.json", "annotations.json")
        metrics_path = _resolve_input_path("runs/metrics_log.json", "metrics_log.json")
        chunks = build_context_chunks(coco_path, metrics_path)
        active_store = InMemoryVectorStore()
        active_store.add_texts(chunks)
        _DEFAULT_STORE = active_store
    return active_store.retrieve_context(query, top_k=top_k)


def audit_bounding_boxes(
    coco_path: str,
    small_area_threshold: float = 2500.0,
    large_area_ratio_threshold: float = 0.85,
) -> dict[str, Any]:
    """Audit COCO bounding boxes for extreme sizes, class distribution, and unannotated images."""
    data = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    images_by_id: dict[int, dict[str, Any]] = {int(img["id"]): img for img in images}
    cat_names: dict[int, str] = {int(c["id"]): str(c["name"]) for c in categories}

    ann_counts_per_image: dict[int, int] = {img_id: 0 for img_id in images_by_id}
    class_counts: dict[str, int] = {name: 0 for name in cat_names.values()}

    box_records: list[dict[str, Any]] = []
    small_outliers: list[dict[str, Any]] = []
    large_outliers: list[dict[str, Any]] = []

    for ann in annotations:
        img_id = int(ann["image_id"])
        img_meta = images_by_id.get(img_id)
        if img_meta is None:
            continue

        ann_counts_per_image[img_id] = ann_counts_per_image.get(img_id, 0) + 1
        cat_name = cat_names.get(int(ann["category_id"]), f"category_{ann['category_id']}")
        class_counts[cat_name] = class_counts.get(cat_name, 0) + 1

        img_w = float(img_meta.get("width", 0))
        img_h = float(img_meta.get("height", 0))
        img_area = img_w * img_h
        x, y, w, h = (float(v) for v in ann["bbox"])
        box_area = round(max(w, 0.0) * max(h, 0.0), 2)
        # Guard against zero-area image metadata so division never raises ZeroDivisionError.
        area_ratio = round(box_area / img_area, 4) if img_area > 0.0 else 0.0

        rec = {
            "annotation_id": int(ann["id"]),
            "image_id": img_id,
            "file_name": str(img_meta.get("file_name", "")),
            "category": cat_name,
            "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
            "area": box_area,
            "image_area": round(img_area, 2),
            "area_ratio": area_ratio,
        }
        box_records.append(rec)

        if box_area < small_area_threshold:
            small_outliers.append(rec)
        if area_ratio >= large_area_ratio_threshold:
            large_outliers.append(rec)

    zero_ann_files = [
        str(images_by_id[img_id].get("file_name", img_id))
        for img_id, count in ann_counts_per_image.items()
        if count == 0
    ]
    areas = [r["area"] for r in box_records]
    ratios = [r["area_ratio"] for r in box_records]

    small_sorted = sorted(small_outliers, key=lambda r: r["area"])
    large_sorted = sorted(large_outliers, key=lambda r: -r["area_ratio"])
    overall_smallest = sorted(box_records, key=lambda r: r["area"])[:5]
    overall_largest = sorted(box_records, key=lambda r: -r["area_ratio"])[:5]

    return {
        "coco_path": str(coco_path),
        "total_images": len(images),
        "annotated_images": len(images) - len(zero_ann_files),
        "zero_annotation_images": len(zero_ann_files),
        "zero_annotation_sample": zero_ann_files[:10],
        "total_annotations": len(box_records),
        "class_distribution": class_counts,
        "thresholds": {
            "small_area_threshold": small_area_threshold,
            "large_area_ratio_threshold": large_area_ratio_threshold,
        },
        "area_stats": {
            "min_area": round(min(areas), 2) if areas else 0.0,
            "median_area": round(statistics.median(areas), 2) if areas else 0.0,
            "mean_area": round(statistics.mean(areas), 2) if areas else 0.0,
            "max_area": round(max(areas), 2) if areas else 0.0,
            "mean_area_ratio": round(statistics.mean(ratios), 4) if ratios else 0.0,
        },
        "small_box_count": len(small_sorted),
        "small_boxes": small_sorted[:10],
        "near_full_frame_count": len(large_sorted),
        "near_full_frame_boxes": large_sorted[:10],
        "smallest_5_overall": overall_smallest,
        "largest_5_ratio_overall": overall_largest,
    }


def audit_training_metrics(metrics_path: str) -> dict[str, Any]:
    """Summarize training/validation progression, best checkpoint, and generalization gap."""
    payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    epochs = payload.get("epochs", [])
    summary = payload.get("summary", {})
    config = payload.get("config", {})

    if not epochs:
        return {
            "metrics_path": str(metrics_path),
            "config": config,
            "summary": summary,
            "epochs": 0,
        }

    first = epochs[0]
    last = epochs[-1]
    best_ep = int(summary.get("best_epoch", last["epoch"]))
    best_record = next((e for e in epochs if int(e["epoch"]) == best_ep), last)

    train_start = float(first["train"]["loss"])
    train_end = float(last["train"]["loss"])
    val_start = float(first["val"]["loss"])
    val_end = float(last["val"]["loss"])

    return {
        "metrics_path": str(metrics_path),
        "model": config.get("model"),
        "device": config.get("device"),
        "trainable_params": config.get("trainable_params"),
        "epochs_completed": len(epochs),
        "stopped_early": summary.get("stopped_early", False),
        "best_epoch": best_ep,
        "best_val_loss": summary.get("best_val_loss"),
        "best_val_acc": best_record["val"]["presence_acc"],
        "best_val_iou": best_record["val"]["mean_iou"],
        "train_loss_change": f"{train_start:.4f} -> {train_end:.4f}",
        "val_loss_change": f"{val_start:.4f} -> {val_end:.4f}",
        "final_val_acc": last["val"]["presence_acc"],
        "final_val_iou": last["val"]["mean_iou"],
        "lr_range": f"{first['lr']} -> {last['lr']}",
        "best_epoch_generalization_gap": round(
            float(best_record["val"]["loss"]) - float(best_record["train"]["loss"]), 5
        ),
    }


def build_context_chunks(coco_path: Path, metrics_path: Path) -> list[str]:
    """Chunk COCO annotations and training metrics into concise, retrieval-ready documents."""
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    bbox_audit = audit_bounding_boxes(str(coco_path))

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    widths = [int(i["width"]) for i in images] or [0]
    heights = [int(i["height"]) for i in images] or [0]
    seg_count = sum(1 for a in annotations if a.get("segmentation"))

    smallest_brief = [
        (b["file_name"], b["area"], b["area_ratio"]) for b in bbox_audit["smallest_5_overall"]
    ]
    largest_brief = [
        (b["file_name"], b["area"], b["area_ratio"]) for b in bbox_audit["largest_5_ratio_overall"]
    ]
    chunks: list[str] = [
        (
            f"[Dataset Overview] File={coco_path.as_posix()} | "
            f"total_images={bbox_audit['total_images']} | "
            f"annotated_images={bbox_audit['annotated_images']} | "
            f"zero_annotation_images={bbox_audit['zero_annotation_images']} | "
            f"total_annotations={bbox_audit['total_annotations']} | "
            f"resolution_width_range={min(widths)}..{max(widths)}px | "
            f"resolution_height_range={min(heights)}..{max(heights)}px."
        ),
        (
            f"[Category & Box Stats] class_distribution={bbox_audit['class_distribution']} | "
            f"polygons_present={seg_count}/{len(annotations)} | "
            f"min_area={bbox_audit['area_stats']['min_area']} | "
            f"median_area={bbox_audit['area_stats']['median_area']} | "
            f"mean_area={bbox_audit['area_stats']['mean_area']} | "
            f"max_area={bbox_audit['area_stats']['max_area']} | "
            f"mean_area_ratio={bbox_audit['area_stats']['mean_area_ratio']}."
        ),
        (
            f"[Unannotated Images] zero_annotation_count={bbox_audit['zero_annotation_images']} "
            f"out of {bbox_audit['total_images']} images | "
            f"sample_files={bbox_audit['zero_annotation_sample']}."
        ),
        (
            f"[Box Outliers] small_boxes_below_2500={bbox_audit['small_box_count']} "
            f"(smallest_5={smallest_brief}) | "
            f"near_full_frame_ge_0.85={bbox_audit['near_full_frame_count']} "
            f"(largest_5={largest_brief})."
        ),
    ]

    # Group image summaries in slices of 15 so every filename stays searchable without bloat.
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in annotations:
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    for start in range(0, len(images), 15):
        batch = images[start : start + 15]
        entries = []
        for img in batch:
            iid = int(img["id"])
            img_anns = anns_by_img.get(iid, [])
            img_area = max(int(img["width"]) * int(img["height"]), 1)
            ratios = [round((a["bbox"][2] * a["bbox"][3]) / img_area, 3) for a in img_anns]
            entries.append(f"{img['file_name']}(boxes={len(img_anns)}, ratios={ratios})")
        chunks.append(f"[Image Batch {start + 1}-{start + len(batch)}] " + "; ".join(entries))

    cfg = metrics.get("config", {})
    summ = metrics.get("summary", {})
    chunks.append(
        f"[Training Summary] File={metrics_path.as_posix()} | model={cfg.get('model')} | "
        f"params={cfg.get('trainable_params')} | device={cfg.get('device')} | "
        f"img_size={cfg.get('img_size')} | batch_size={cfg.get('batch_size')} | "
        f"train_samples={cfg.get('train_samples')} | val_samples={cfg.get('val_samples')} | "
        f"best_epoch={summ.get('best_epoch')} | best_val_loss={summ.get('best_val_loss')} | "
        f"stopped_early={summ.get('stopped_early')}."
    )

    for ep in metrics.get("epochs", []):
        tr = ep["train"]
        va = ep["val"]
        chunks.append(
            f"[Training Epoch {ep['epoch']}] lr={ep['lr']} | duration={ep['duration_sec']}s | "
            f"train_loss={tr['loss']} (pres={tr['presence_loss']}, bbox={tr['bbox_loss']}, "
            f"acc={tr['presence_acc']}, iou={tr['mean_iou']}) | "
            f"val_loss={va['loss']} (pres={va['presence_loss']}, bbox={va['bbox_loss']}, "
            f"acc={va['presence_acc']}, iou={va['mean_iou']})."
        )

    return chunks


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "audit_bounding_boxes",
            "description": (
                "Inspect COCO bounding boxes for suspiciously small or near-full-frame boxes, "
                "compute area ratios, class distribution, and zero-annotation image counts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "coco_path": {
                        "type": "string",
                        "description": "Path to COCO annotations JSON.",
                    },
                    "small_area_threshold": {"type": "number", "default": 2500.0},
                    "large_area_ratio_threshold": {"type": "number", "default": 0.85},
                },
                "required": ["coco_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_training_metrics",
            "description": (
                "Summarize epoch-by-epoch training/validation metrics and best checkpoint."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metrics_path": {"type": "string", "description": "Path to metrics_log.json."},
                },
                "required": ["metrics_path"],
            },
        },
    },
]


def execute_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a structured tool call to the corresponding Python audit function."""
    if name == "audit_bounding_boxes":
        return audit_bounding_boxes(**arguments)
    if name == "audit_training_metrics":
        return audit_training_metrics(**arguments)
    raise ValueError(f"Unsupported tool call requested: {name}")


def _select_tools_for_query(
    query: str,
    coco_path: Path,
    metrics_path: Path,
    small_area: float,
    large_ratio: float,
) -> list[tuple[str, dict[str, Any]]]:
    """Choose relevant tools deterministically when running without an external LLM API."""
    q = query.lower()
    calls: list[tuple[str, dict[str, Any]]] = []
    bbox_pattern = (
        r"\b(box|boxes|bbox|bboxes|small|large|area|areas|"
        r"outlier|outliers|class|unannotated|health|dataset)\b"
    )
    if re.search(bbox_pattern, q):
        calls.append(
            (
                "audit_bounding_boxes",
                {
                    "coco_path": str(coco_path),
                    "small_area_threshold": small_area,
                    "large_area_ratio_threshold": large_ratio,
                },
            )
        )
    if re.search(r"\b(train|training|epoch|epochs|loss|iou|lr|progression|health|metrics)\b", q):
        calls.append(("audit_training_metrics", {"metrics_path": str(metrics_path)}))
    if not calls:
        calls.append(("audit_bounding_boxes", {"coco_path": str(coco_path)}))
        calls.append(("audit_training_metrics", {"metrics_path": str(metrics_path)}))
    return calls


def _resolve_llm_config() -> tuple[str, str, str | None, str] | None:
    """Resolve (endpoint_url, model, api_key, mode_label) from local or OpenAI env vars."""
    local_base = os.getenv("LOCAL_LLM_BASE_URL", "").strip().rstrip("/")
    if local_base:
        endpoint = (
            local_base
            if local_base.endswith("/chat/completions")
            else f"{local_base}/chat/completions"
        )
        model = os.getenv("LOCAL_LLM_MODEL", "").strip() or "llama3.1"
        api_key = os.getenv("LOCAL_LLM_API_KEY", "").strip() or None
        return endpoint, model, api_key, f"Local LLM tool-calling ({local_base}, {model})"

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        model = os.getenv("OPENAI_MODEL", "").strip() or "gpt-4o-mini"
        return (
            "https://api.openai.com/v1/chat/completions",
            model,
            openai_key,
            f"OpenAI tool-calling ({model})",
        )
    return None


def _try_llm_tool_loop(
    query: str,
    retrieved: list[tuple[str, float]],
    coco_path: Path,
    metrics_path: Path,
) -> tuple[str, str] | None:
    """Run tool-calling against a configured local OpenAI-compatible or OpenAI endpoint."""
    cfg = _resolve_llm_config()
    if cfg is None:
        return None
    endpoint, model, api_key, mode_label = cfg

    context_block = "\n".join(f"- (score={s}) {txt}" for txt, s in retrieved)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an ML dataset and training auditor. Always call the provided Python tools"
                f" (coco_path='{coco_path}', metrics_path='{metrics_path}') before reporting "
                "numbers, and cite both retrieved context snippets and exact tool outputs."
            ),
        },
        {
            "role": "user",
            "content": f"Query: {query}\n\nRetrieved Context:\n{context_block}",
        },
    ]

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    timeout = float(os.getenv("LLM_TIMEOUT", "15"))

    for _ in range(3):
        resp = requests.post(
            endpoint,
            headers=headers,
            json={"model": model, "messages": messages, "tools": TOOL_SCHEMAS, "temperature": 0.1},
            timeout=timeout,
        )
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        messages.append(msg)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            content = str(msg.get("content") or "").strip()
            return (content, mode_label) if content else None

        for idx, tc in enumerate(tool_calls):
            fn_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments")
            if isinstance(raw_args, dict):
                fn_args = raw_args
            else:
                fn_args = json.loads(raw_args or "{}")
            result = execute_tool_call(fn_name, fn_args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id") or f"call_{idx}_{fn_name}",
                    "content": json.dumps(result),
                }
            )
    return None


def _format_box_entries(boxes: list[dict[str, Any]], limit: int = 3) -> list[str]:
    return [
        (
            f"       - ann={b['annotation_id']} file={b['file_name']} bbox={b['bbox']} "
            f"area={b['area']} ratio={b['area_ratio']}"
        )
        for b in boxes[:limit]
    ]


def _format_local_audit_report(
    query: str,
    retrieved: list[tuple[str, float]],
    tool_outputs: list[tuple[str, dict[str, Any], dict[str, Any]]],
) -> str:
    """Format a grounded audit report from retrieved context snippets and executed Python tools."""
    lines = [
        f"QUERY: {query}",
        "MODE: Offline structured tool-calling fallback",
        "",
        "RETRIEVED CONTEXT SNIPPETS:",
    ]
    for idx, (chunk, score) in enumerate(retrieved, start=1):
        lines.append(f"  [{idx}] (sim={score:.4f}) {chunk}")

    lines.append("")
    lines.append("EXECUTED TOOL CALLS & FINDINGS:")
    for name, args, out in tool_outputs:
        lines.append(f"  -> Tool: {name}({json.dumps(args)})")
        if name == "audit_bounding_boxes":
            stats = out["area_stats"]
            small_thresh = out["thresholds"]["small_area_threshold"]
            large_thresh = out["thresholds"]["large_area_ratio_threshold"]
            lines.append(
                f"     Images: {out['total_images']} total | "
                f"{out['annotated_images']} annotated | "
                f"{out['zero_annotation_images']} zero-annotation "
                f"({out['zero_annotation_sample'][:5]}...)"
            )
            lines.append(
                f"     Classes: {out['class_distribution']} | "
                f"Total boxes: {out['total_annotations']}"
            )
            lines.append(
                f"     Area stats (px^2): min={stats['min_area']}, "
                f"median={stats['median_area']}, mean={stats['mean_area']}, "
                f"max={stats['max_area']}, mean_ratio={stats['mean_area_ratio']}"
            )
            lines.append(
                f"     Small boxes (< {small_thresh} px^2): {out['small_box_count']}"
            )
            lines.extend(_format_box_entries(out["small_boxes"]))
            lines.append(
                f"     Near-full-frame boxes (>= {large_thresh} ratio): "
                f"{out['near_full_frame_count']}"
            )
            lines.extend(_format_box_entries(out["near_full_frame_boxes"]))
            lines.append("     Smallest 3 boxes overall:")
            lines.extend(_format_box_entries(out["smallest_5_overall"]))
        elif name == "audit_training_metrics":
            lines.append(
                f"     Model: {out['model']} ({out['trainable_params']} params) "
                f"on {out['device']} | epochs={out['epochs_completed']} "
                f"(early_stop={out['stopped_early']})"
            )
            lines.append(
                f"     Best checkpoint: epoch {out['best_epoch']} | "
                f"val_loss={out['best_val_loss']} | val_acc={out['best_val_acc']} | "
                f"val_iou={out['best_val_iou']} | gap={out['best_epoch_generalization_gap']}"
            )
            lines.append(
                f"     Trends: train_loss {out['train_loss_change']} | "
                f"val_loss {out['val_loss_change']} | lr {out['lr_range']} | "
                f"final_val_acc={out['final_val_acc']} | final_val_iou={out['final_val_iou']}"
            )
    return "\n".join(lines)


def run_audit_query(
    query: str,
    store: InMemoryVectorStore,
    coco_path: Path,
    metrics_path: Path,
    top_k: int = 4,
    small_area: float = 2500.0,
    large_ratio: float = 0.85,
    force_offline: bool = False,
) -> str:
    """Retrieve vector context, run LLM or fallback tool-calling, and return a grounded report."""
    retrieved = store.retrieve(query, top_k=top_k)

    if not force_offline:
        try:
            llm_res = _try_llm_tool_loop(query, retrieved, coco_path, metrics_path)
            if llm_res:
                llm_answer, mode_label = llm_res
                header = f"QUERY: {query}\nMODE: {mode_label}\n\n"
                return header + llm_answer
        except Exception as exc:
            print(f"[warn] LLM API unavailable ({exc}); falling back to offline tool executor.")

    selected = _select_tools_for_query(query, coco_path, metrics_path, small_area, large_ratio)
    tool_outputs = [(name, args, execute_tool_call(name, args)) for name, args in selected]
    return _format_local_audit_report(query, retrieved, tool_outputs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit COCO dataset and training metrics via RAG + tools."
    )
    parser.add_argument("--annotations-path", type=Path, default=Path("data/annotations.json"))
    parser.add_argument("--metrics-path", type=Path, default=Path("runs/metrics_log.json"))
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--small-area", type=float, default=2500.0)
    parser.add_argument("--large-ratio", type=float, default=0.85)
    parser.add_argument(
        "--offline", action="store_true", help="Skip API calls and use local tool executor."
    )
    parser.add_argument("--query", type=str, default=None, help="Run a single custom audit query.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coco_path = _resolve_input_path(args.annotations_path, "annotations.json")
    metrics_path = _resolve_input_path(args.metrics_path, "metrics_log.json")

    chunks = build_context_chunks(coco_path, metrics_path)
    store = InMemoryVectorStore()
    store.add_texts(chunks)
    print(f"[info] Indexed {len(chunks)} chunks into InMemoryVectorStore (dim={store.dim}).")

    queries = (
        [args.query]
        if args.query
        else [
            (
                "Audit for suspiciously small or extreme near-full-frame bounding boxes "
                "and inspect exact areas."
            ),
            (
                "Audit dataset health, class distribution, zero-annotation images, "
                "and training progression."
            ),
        ]
    )

    for idx, q in enumerate(queries, start=1):
        print("=" * 88)
        print(f"DEMO AUDIT #{idx}")
        print("=" * 88)
        report = run_audit_query(
            query=q,
            store=store,
            coco_path=coco_path,
            metrics_path=metrics_path,
            top_k=args.top_k,
            small_area=args.small_area,
            large_ratio=args.large_ratio,
            force_offline=args.offline,
        )
        print(report)
        print()


if __name__ == "__main__":
    main()
