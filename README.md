# PCB Vision Pipeline (Collect, Train, Audit)

Three-stage Python pipeline for collecting, training on, and auditing a `"printed circuit board"` detection dataset on CPU.

## Pipeline Stages

1. **Collection & Zero-Shot Annotation (`collect_and_annotate.py`)**
   - Uses Playwright (headless Chromium) to collect candidate high-resolution image URLs from Bing Images with a Wikimedia Commons fallback, retries transient network failures, checks image integrity and minimum resolution (`>= 256px`), deduplicates by SHA-256 hash, and saves RGB JPEGs to `data/raw_images/`.
   - Runs zero-shot detection and segmentation with `ultralytics.YOLOE` (`yoloe-11s-seg.pt`, `conf=0.12`, class-agnostic NMS) across prompts (`"printed circuit board"`, `"circuit board"`, `"electronic circuit board"`) to produce bounding boxes and polygon segmentations.
   - Writes `data/annotations.json` in COCO format and validates schema fields via `validate_coco_schema()`.

2. **Dataset Preprocessing & Custom CNN Training (`dataset.py`, `train.py`)**
   - `dataset.py` defines `COCOVisionDataset`, combining seeded affine transforms (`cv2.getRotationMatrix2D`) with resize scaling to `128x128` via `3x3` homogeneous matrix multiplication before slicing `[:2, :]`. The resulting `2x3` matrix transforms image pixels, bounding-box corners, and polygon vertices, clamping `[x_min, y_min, x_max, y_max]` within `[0, img_size]` before converting boxes back to `[x, y, w, h]`.
   - `train.py` trains `CustomCircuitCNN` from scratch without a pre-trained backbone, logs scalar metrics and validation box previews to TensorBoard (`runs/tb/`), saves the lowest-validation-loss checkpoint to `runs/best_model.pt`, and writes epoch logs to `runs/metrics_log.json`.

3. **RAG & Tool-Based Data Auditor (`llm_auditor.py`)**
   - Splits `data/annotations.json` and `runs/metrics_log.json` into 20 summary chunks indexed in `InMemoryVectorStore` (1024-D L2-normalized feature-hashed TF-IDF vectors).
   - Exposes `audit_bounding_boxes()` and `audit_training_metrics()` as Python functions, supporting local OpenAI-compatible servers (`LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, optional `LOCAL_LLM_API_KEY`) and OpenAI (`OPENAI_API_KEY`), with a deterministic offline fallback when no server is reachable.

---

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\playwright.exe install chromium


# Phase 1: Collect >=150 high-res PCB images and generate validated COCO JSON
.venv\Scripts\python.exe collect_and_annotate.py

# Reuse cached images or test on a small subset
.venv\Scripts\python.exe collect_and_annotate.py --max-images 20 --skip-scrape-if-exists

# Phase 2a: Verify dataset loading, transforms, and box/polygon coordinates
.venv\Scripts\python.exe dataset.py

# Phase 2b: Train CustomCircuitCNN (defaults: 5 epochs, batch size 16, 128x128)
.venv\Scripts\python.exe train.py

# View TensorBoard scalars and validation previews
.venv\Scripts\tensorboard.exe --logdir runs/tb

# Phase 3: Run audit queries (uses offline fallback unless an LLM endpoint is reachable)
.venv\Scripts\python.exe llm_auditor.py

# Optional: Connect to a local OpenAI-compatible endpoint (such as Ollama)
$env:LOCAL_LLM_BASE_URL = "http://localhost:11434/v1"
$env:LOCAL_LLM_MODEL = "llama3.1"
.venv\Scripts\python.exe llm_auditor.py