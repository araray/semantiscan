# Semantiscan — ML Models, GPU Setup & Dependency Guide

> **Scope:** Every external ML model, runtime framework, and optional heavy
> dependency used by the rich document ingestion pipeline.  Covers
> auto-download behavior, cache locations, GPU setup, configuration,
> and cross-platform instructions (Linux, macOS, Windows).

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Global Model Cache Configuration](#2-global-model-cache-configuration)
3. [PyTorch & torchvision — GPU Framework](#3-pytorch--torchvision--gpu-framework)
4. [OCR Engines](#4-ocr-engines)
   - 4.1 Tesseract
   - 4.2 EasyOCR
   - 4.3 PaddleOCR
5. [Language Identification](#5-language-identification)
6. [Formula Recognition — pix2tex](#6-formula-recognition--pix2tex)
7. [Chemistry — DECIMER](#7-chemistry--decimer)
8. [Image Embeddings — CLIP/SigLIP](#8-image-embeddings--clipsiglip)
9. [Vision Captioning — llmcore VLM](#9-vision-captioning--llmcore-vlm)
10. [Table Extraction — pdfplumber](#10-table-extraction--pdfplumber)
11. [Chart Linearization](#11-chart-linearization)
12. [Dependency Matrix Summary](#12-dependency-matrix-summary)
13. [GPU Driver & CUDA Setup](#13-gpu-driver--cuda-setup)
14. [Troubleshooting](#14-troubleshooting)

---

## 1. Architecture Overview

Semantiscan's enrichment pipeline is built on a **graceful degradation**
model.  Every ML dependency is optional.  The system detects what's
installed at import time (via `importlib.util.find_spec()` — no heavy
imports) and adjusts capabilities accordingly:

```
Level 0: Text only     — no optional deps needed
Level 1: + OCR + LID   — Tesseract or EasyOCR + langdetect
Level 2: + VLM         — llmcore + a VLM-capable provider
Level 3: + Multimodal  — pix2tex, pdfplumber, DECIMER
Level 4: + Web         — httpx (enrichment APIs)
Level 5: + Full        — CLIP image embeddings (sentence-transformers)
```

**Critical design principle:**  No ML library is imported at module top
level.  All heavy imports (torch, torchvision, timm, tensorflow,
PaddlePaddle, easyocr, paddleocr, pix2tex, DECIMER, sentence-transformers)
are deferred to first actual use.  This means:

- `pytest` collects instantly (no 30s framework init)
- Import errors from version mismatches only surface when the specific
  engine is invoked — not when importing unrelated modules
- The `has_*()` functions report availability without side effects

---

## 2. Global Model Cache Configuration

### Config key

```toml
[semantiscan.document]
model_cache_dir = ""   # empty = each library uses its own default
```

When set (e.g., `model_cache_dir = "/data/models/semantiscan"`), it
provides a single directory where *all* auto-downloaded models should
reside.  Individual libraries use subdirectories:

```
/data/models/semantiscan/
├── easyocr/              # EasyOCR detection + recognition models
├── paddleocr/            # PaddleOCR det/rec/cls models
├── huggingface/          # pix2tex, DECIMER, CLIP models
├── fasttext/             # lid.176.bin
└── torch/                # sentence-transformers cache
```

### Environment variables (per-library overrides)

| Library | Env Var | Default Location |
|---------|---------|-----------------|
| HuggingFace (general) | `HF_HOME` | `~/.cache/huggingface/` |
| PyTorch hub | `TORCH_HOME` | `~/.cache/torch/` |
| sentence-transformers | `SENTENCE_TRANSFORMERS_HOME` | `~/.cache/torch/sentence_transformers/` |
| EasyOCR | `EASYOCR_MODULE_PATH` | `~/.EasyOCR/` |
| PaddleOCR < 3.0 | — | `~/.paddleocr/` |
| PaddleOCR ≥ 3.0 | `PADDLE_PDX_CACHE_HOME` | `~/.paddlex/` |
| fastText LID | `FASTTEXT_LID_MODEL` | `~/.cache/semantiscan/lid.176.bin` |
| DECIMER | `HF_HOME` | `~/.cache/huggingface/` |
| pix2tex | `HF_HOME` | `~/.cache/pix2tex/` |

### Redirecting all downloads

To point everything to a single directory (e.g., `/mnt/models`):

```bash
# Add to your shell profile (~/.bashrc, ~/.zshrc, etc.)
export HF_HOME="/mnt/models/huggingface"
export TORCH_HOME="/mnt/models/torch"
export SENTENCE_TRANSFORMERS_HOME="/mnt/models/torch/sentence_transformers"
export EASYOCR_MODULE_PATH="/mnt/models/easyocr"
export PADDLE_PDX_CACHE_HOME="/mnt/models/paddleocr"
export FASTTEXT_LID_MODEL="/mnt/models/fasttext/lid.176.bin"
```

On **Windows** (PowerShell, persistent):
```powershell
[Environment]::SetEnvironmentVariable("HF_HOME", "D:\models\huggingface", "User")
[Environment]::SetEnvironmentVariable("TORCH_HOME", "D:\models\torch", "User")
[Environment]::SetEnvironmentVariable("SENTENCE_TRANSFORMERS_HOME", "D:\models\torch\sentence_transformers", "User")
[Environment]::SetEnvironmentVariable("EASYOCR_MODULE_PATH", "D:\models\easyocr", "User")
[Environment]::SetEnvironmentVariable("PADDLE_PDX_CACHE_HOME", "D:\models\paddleocr", "User")
```

---

## 3. PyTorch & torchvision — GPU Framework

**Who needs it:** EasyOCR, pix2tex, sentence-transformers (CLIP),
DECIMER (indirectly via tensorflow — separate section), any VLM-based
enricher running local models.

**Why:** PyTorch is the inference runtime for all torch-based ML models.
torchvision provides image pre-processing transforms.  **They must be
version-matched** — a torch/torchvision mismatch causes:

```
RuntimeError: operator torchvision::nms does not exist
```

### 3.1 Checking your GPU driver

#### Linux

```bash
nvidia-smi
# Look for "CUDA Version: XX.Y" in the top-right of the table
# This is the MAXIMUM CUDA version your driver supports

# Also check driver version:
nvidia-smi --query-gpu=driver_version --format=csv,noheader
```

#### macOS

macOS does not support NVIDIA CUDA.  Use `device = "mps"` for Apple
Silicon (M1/M2/M3/M4) GPU acceleration via Metal Performance Shaders:

```bash
# Check for Apple Silicon
sysctl -n machdep.cpu.brand_string
# If it says "Apple M1/M2/M3/M4", MPS is available

# Verify in Python:
python -c "import torch; print(torch.backends.mps.is_available())"
```

#### Windows

```powershell
nvidia-smi
# Same output format as Linux — check "CUDA Version: XX.Y"

# Alternative via PowerShell:
Get-WmiObject Win32_VideoController | Select-Object Name, DriverVersion
```

### 3.2 Installing the correct version

**The rule:** Your PyTorch CUDA version must be ≤ your driver's CUDA
version.  E.g., if `nvidia-smi` shows CUDA 12.9, you can install
PyTorch for CUDA 12.1, 12.4, or 12.6 — all are forward-compatible.

#### Linux

```bash
# CUDA 12.x (most common — covers CUDA 12.1 through 12.9 drivers)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# CUDA 11.8 (older GPUs: GTX 10xx, some cloud instances)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CPU only (no GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Force reinstall (fix version mismatch)
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

#### macOS

```bash
# macOS — CPU + MPS (Apple Silicon)
pip install torch torchvision
# MPS acceleration is automatic on Apple Silicon — no special install needed
```

#### Windows

```powershell
# CUDA 12.x
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3.3 Verifying the installation

```python
import torch
print(f"PyTorch:     {torch.__version__}")
print(f"CUDA avail:  {torch.cuda.is_available()}")
print(f"CUDA version:{torch.version.cuda}")
print(f"GPU:         {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

import torchvision
print(f"torchvision: {torchvision.__version__}")
```

**Expected:** `torch` and `torchvision` versions should share the same
CUDA suffix (e.g., both `+cu124` or both `+cpu`).

### 3.4 Auto-download behavior

PyTorch itself does **not** auto-download models.  However, libraries
built on PyTorch (EasyOCR, pix2tex, sentence-transformers) download
their own model weights on first use.

### 3.5 Disk usage

| Component | Size |
|-----------|------|
| torch (CPU) | ~280 MB |
| torch (CUDA 12.x) | ~2.0 GB |
| torchvision | ~30 MB |

---

## 4. OCR Engines

### 4.1 Tesseract (Tier 3 — Baseline)

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.ocr]` with `engine = "tesseract"` |
| **Install** | System package + Python binding |
| **Auto-downloads** | **No** — language packs are system packages |
| **Models location** | System-managed (`/usr/share/tesseract-ocr/` on Linux) |
| **GPU** | None (CPU only) |
| **Size** | ~30 MB base + ~15 MB per language pack |

**Used by:** `TesseractOcrEngine` → `ocr_enricher.enrich_with_ocr()` → orchestrator Stage 4 (ENRICH).

#### Installation

**Linux (Debian/Ubuntu):**
```bash
sudo apt install tesseract-ocr tesseract-ocr-eng
# Additional languages:
sudo apt install tesseract-ocr-deu tesseract-ocr-fra tesseract-ocr-por \
  tesseract-ocr-spa tesseract-ocr-chi-sim tesseract-ocr-jpn tesseract-ocr-kor
pip install pytesseract Pillow
```

**macOS:**
```bash
brew install tesseract tesseract-lang
pip install pytesseract Pillow
```

**Windows:**
```powershell
# Download installer from https://github.com/UB-Mannheim/tesseract/wiki
# Add to PATH: C:\Program Files\Tesseract-OCR
pip install pytesseract Pillow
```

#### Config

```toml
[semantiscan.document.ocr]
enabled = true
engine = "tesseract"
tesseract_languages = "eng"           # "eng+deu+fra" for multiple
dpi = 300
confidence_threshold = 0.3
```

---

### 4.2 EasyOCR (Tier 3 — Secondary)

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.ocr]` with `engine = "easyocr"` |
| **Install** | `pip install easyocr` |
| **Auto-downloads** | **Yes** — detection + recognition models on first use |
| **Models location** | `~/.EasyOCR/model/` (override: `EASYOCR_MODULE_PATH`) |
| **GPU** | Optional (CUDA via torch) |
| **Size** | ~100–200 MB per language pack |

**Used by:** `EasyOcrEngine` → `ocr_enricher.enrich_with_ocr()` → orchestrator Stage 4 (ENRICH).

**Auto-downloaded models:**

| Model | Size | When |
|-------|------|------|
| CRAFT text detection | ~90 MB | First OCR call |
| Per-language recognition | ~50–100 MB each | First call with that language |

#### Installation

```bash
# All platforms:
pip install easyocr
# GPU support requires matching torch — see Section 3
```

#### Config

```toml
[semantiscan.document.ocr]
engine = "easyocr"
# EasyOCR uses BCP47 language codes directly
```

#### Customizing model location

```bash
export EASYOCR_MODULE_PATH="/data/models/easyocr"
```

---

### 4.3 PaddleOCR (Tier 1 — Layout-Aware)

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.ocr]` with `engine = "paddleocr"` |
| **Install** | `pip install paddleocr paddlepaddle` |
| **Auto-downloads** | **Yes** — detection, recognition, angle classification models |
| **Models location** | `~/.paddleocr/` (v2) or `~/.paddlex/` (v3+) |
| **GPU** | Optional (`paddleocr_use_gpu = true`) |
| **Size** | ~150 MB (mobile) to ~500 MB (server) per model set |

**Used by:** `PaddleOcrEngine` → `ocr_enricher.enrich_with_ocr()` → orchestrator Stage 4 (ENRICH).

**Auto-downloaded models (PP-OCRv5):**

| Model | Purpose | Size | Downloaded when |
|-------|---------|------|----------------|
| PP-OCRv5_mobile_det | Text detection | ~5 MB | First OCR call |
| PP-OCRv5_mobile_rec | Text recognition | ~12 MB | First OCR call |
| PP-LCNet_x0_25_textline_ori | Angle classification | ~2 MB | If `use_angle_cls=true` |

#### Installation

**Linux:**
```bash
# CPU only:
pip install paddleocr paddlepaddle

# GPU (CUDA 11.8):
pip install paddleocr paddlepaddle-gpu==3.2.0 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu118/

# GPU (CUDA 12.x):
pip install paddleocr paddlepaddle-gpu==3.2.0 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu124/
```

**macOS:**
```bash
pip install paddleocr paddlepaddle
# No GPU support on macOS (PaddlePaddle doesn't support MPS)
```

**Windows:**
```powershell
pip install paddleocr paddlepaddle
# GPU: pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
```

#### Config

```toml
[semantiscan.document.ocr]
engine = "paddleocr"
paddleocr_use_gpu = false             # true for CUDA-equipped systems
paddleocr_use_angle_cls = true        # detect rotated text
```

#### Customizing model location

```bash
# PaddleOCR ≥ 3.0:
export PADDLE_PDX_CACHE_HOME="/data/models/paddleocr"

# Must be set BEFORE importing paddleocr
```

#### Pre-downloading models (offline/air-gapped)

Models are available on HuggingFace:
- Collection: https://huggingface.co/collections/PaddlePaddle/pp-ocrv5

```python
from paddleocr import PaddleOCR
# This triggers download; run once with internet access
ocr = PaddleOCR(lang="en", use_gpu=False, show_log=True)
```

---

## 5. Language Identification

### 5.1 fastText LID (Recommended)

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.lid]` with `engine = "fasttext"` |
| **Install** | `pip install fasttext` + manual model download |
| **Auto-downloads** | **No** — model must be downloaded manually |
| **Models location** | Configurable via `fasttext_model_path` |
| **GPU** | None (CPU only, fast) |
| **Size** | ~131 MB (lid.176.bin) |

**Used by:** `FasttextLanguageDetector` → `ocr_enricher.enrich_with_language_detection()` → orchestrator Stage 4 (ENRICH).

#### Model download

```bash
# Linux/macOS:
mkdir -p ~/.cache/semantiscan
wget -O ~/.cache/semantiscan/lid.176.bin \
  https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin

# Windows (PowerShell):
mkdir -Force "$env:USERPROFILE\.cache\semantiscan"
Invoke-WebRequest -Uri "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin" `
  -OutFile "$env:USERPROFILE\.cache\semantiscan\lid.176.bin"
```

#### Config

```toml
[semantiscan.document.lid]
engine = "fasttext"
fasttext_model_path = ""              # auto-detects from standard locations
```

**Auto-detection search order:**
1. `FASTTEXT_LID_MODEL` environment variable
2. `~/.cache/semantiscan/lid.176.bin`
3. `~/.cache/fasttext/lid.176.bin`
4. `/usr/share/fasttext/lid.176.bin`

### 5.2 langdetect (Lightweight Fallback)

| Aspect | Detail |
|--------|--------|
| **Install** | `pip install langdetect` |
| **Auto-downloads** | **No** (pure Python, bundled profiles) |
| **Size** | ~2 MB |

### 5.3 charrange (Zero-Dependency)

Built-in Unicode script heuristic.  No install, no model, no download.
Detects script families (Latin, Cyrillic, CJK, Arabic, Devanagari, etc.)
but cannot distinguish languages within the same script (e.g., English
vs French).

---

## 6. Formula Recognition — pix2tex

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.formulas]` with `engine = "pix2tex"` |
| **Install** | `pip install pix2tex` |
| **Auto-downloads** | **Yes** — model weights from HuggingFace on first use |
| **Models location** | `~/.cache/pix2tex/` or `HF_HOME` |
| **GPU** | Optional (CUDA via torch) |
| **Size** | ~100 MB (model) + ~1.5 GB (torch + timm deps) |
| **Depends on** | torch, torchvision, timm |

**Used by:** `Pix2TexFormulaRecognizer` → `MultimodalEnricher` → orchestrator Stage 4 (ENRICH).

**Purpose:** Converts equation images (from scanned PDFs, screenshots) to LaTeX strings.  Critical for scientific/mathematical document retrieval — LaTeX is searchable; equation images are not.

#### Installation

```bash
pip install pix2tex
# Pulls torch, timm, torchvision as dependencies
# Ensure torch version matches your GPU — see Section 3
```

#### Config

```toml
[semantiscan.document.formulas]
enabled = false                       # set true to activate
engine = "pix2tex"                    # "pix2tex" | "vlm"
device = "cpu"                        # "cpu" | "cuda" | "mps"
```

#### Auto-downloaded models

On first `recognize()` call, pix2tex downloads:

| Model | Source | Size |
|-------|--------|------|
| `pix2tex` weights | HuggingFace (`breezedeus/pix2tex-mfr`) | ~100 MB |
| ResNet encoder + Transformer decoder | Bundled with weights | included |

---

## 7. Chemistry — DECIMER

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.chemistry]` with `engine = "decimer"` |
| **Install** | `pip install decimer` |
| **Auto-downloads** | **Yes** — TensorFlow model from HuggingFace |
| **Models location** | `~/.cache/huggingface/` or `HF_HOME` |
| **GPU** | Optional (CUDA via TensorFlow) |
| **Size** | ~200 MB (model) + ~500 MB (TensorFlow) |
| **Depends on** | TensorFlow (NOT PyTorch) |

**Used by:** `DecimerChemistryExtractor` → `MultimodalEnricher` → orchestrator Stage 4 (ENRICH).

**Purpose:** Converts molecular structure diagram images to SMILES notation.  Essential for chemistry/pharmacology document retrieval.

#### Installation

```bash
pip install decimer
# Pulls tensorflow — independent from torch
```

**Alternative: OSRA CLI**

OSRA is a classic C++ tool — no Python model download:

```bash
# Linux:
sudo apt install osra
# Config: engine = "osra", osra_path = "osra"
```

#### Config

```toml
[semantiscan.document.chemistry]
enabled = false
engine = "decimer"                    # "decimer" | "osra" | "vlm"
device = "cpu"                        # "cpu" | "cuda" (TF GPU)
```

---

## 8. Image Embeddings — CLIP/SigLIP

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.image_embeddings]` |
| **Install** | `pip install sentence-transformers Pillow` |
| **Auto-downloads** | **Yes** — CLIP model from HuggingFace on first use |
| **Models location** | `~/.cache/torch/sentence_transformers/` or `SENTENCE_TRANSFORMERS_HOME` |
| **GPU** | Optional (CUDA or MPS via torch) |
| **Size** | ~600 MB (ViT-L/14) or ~350 MB (ViT-B/32) |
| **Depends on** | torch, torchvision, transformers |

**Used by:** `ClipImageEmbedder` → orchestrator Stage 8b (IMAGE_EMBED).

**Purpose:** Computes dense vector embeddings for document images
(diagrams, charts, figures), enabling text-to-image and image-to-image
similarity search.  Stored in a separate `{collection}_images` vector
collection.

#### Available models

| Model Name | Dimension | Size | Speed | Quality |
|------------|-----------|------|-------|---------|
| `clip-ViT-L-14` | 768 | ~600 MB | Slower | Best |
| `clip-ViT-B-32` | 512 | ~350 MB | Fastest | Good |
| `clip-ViT-B-16` | 512 | ~400 MB | Medium | Better |

#### Config

```toml
[semantiscan.document.image_embeddings]
enabled = false
model = "clip-ViT-L-14"              # see table above
device = "cpu"                        # "cpu" | "cuda" | "mps"
collection_suffix = "_images"
```

#### Customizing model location

```bash
export SENTENCE_TRANSFORMERS_HOME="/data/models/sentence_transformers"
```

---

## 9. Vision Captioning — llmcore VLM

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.vlm]` + `[semantiscan.document.vision]` |
| **Install** | llmcore + a VLM-capable provider |
| **Auto-downloads** | **Depends on provider** — local Ollama models download on pull |
| **Models location** | Provider-specific (Ollama: `~/.ollama/models/`) |
| **GPU** | Strongly recommended for local VLMs |

**Used by:** `LlmcoreVisionCaptioner` → `MultimodalEnricher` → orchestrator Stage 4 (ENRICH).  Also used as fallback engine for formulas, tables, charts, and chemistry when specialized engines are unavailable.

**Purpose:** Generates natural-language descriptions of figures, diagrams,
and general images.  Captions are injected into nearby text chunks for
retrieval.

#### Installation (local VLM via Ollama)

```bash
# Install Ollama: https://ollama.ai
# Pull a VLM:
ollama pull qwen2.5-vl:7b            # 4.7 GB — good balance
ollama pull llama3.2-vision:11b       # 6.4 GB — stronger
ollama pull moondream:latest          # 1.7 GB — lightweight
```

#### Config

```toml
[semantiscan.document.vlm]
enabled = false
provider = "llmcore"
model = "qwen2.5-vl:7b"              # Ollama model name
device = "cuda"                       # GPU strongly recommended

[semantiscan.document.vision]
enabled = false
model = ""                            # uses VLM defaults if empty
```

---

## 10. Table Extraction — pdfplumber

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.tables]` |
| **Install** | `pip install pdfplumber` |
| **Auto-downloads** | **No** (rule-based, no ML model) |
| **Size** | ~2 MB |
| **GPU** | None |

**Used by:** `PdfplumberTableExtractor` → `MultimodalEnricher` → orchestrator Stage 4 (ENRICH).

**Purpose:** Extracts structured table data (rows, columns, cells) from
PDF pages using geometric line-detection heuristics.

```toml
[semantiscan.document.tables]
enabled = false
engine = "pdfplumber"
```

---

## 11. Chart Linearization

| Aspect | Detail |
|--------|--------|
| **Config section** | `[semantiscan.document.charts]` |
| **Install** | Uses VLM backend (no additional install) |
| **Auto-downloads** | Via VLM provider |

**Used by:** `VlmChartLinearizer` → `MultimodalEnricher` → orchestrator Stage 4 (ENRICH).

**Purpose:** Converts chart/graph images into tabular text
representations (series names, x-values, y-values) for embedding.

```toml
[semantiscan.document.charts]
enabled = false
engine = "vlm"
```

---

## 12. Dependency Matrix Summary

| Component | pip Package | Auto-Downloads Models | GPU Backend | Disk (models) | Disk (package) |
|-----------|------------|----------------------|-------------|---------------|----------------|
| **Tesseract** | `pytesseract` + system pkg | No | None | 15 MB/lang | ~30 MB |
| **EasyOCR** | `easyocr` | Yes (~200 MB) | torch CUDA | 100–200 MB | ~50 MB |
| **PaddleOCR** | `paddleocr` + `paddlepaddle` | Yes (~150 MB) | PaddlePaddle CUDA | 20–500 MB | ~300 MB |
| **fastText LID** | `fasttext` | No (manual 131 MB) | None | 131 MB | ~5 MB |
| **langdetect** | `langdetect` | No | None | 0 | ~2 MB |
| **pix2tex** | `pix2tex` | Yes (~100 MB) | torch CUDA | ~100 MB | ~1.5 GB* |
| **DECIMER** | `decimer` | Yes (~200 MB) | TensorFlow CUDA | ~200 MB | ~500 MB* |
| **CLIP embeddings** | `sentence-transformers` | Yes (350–600 MB) | torch CUDA/MPS | 350–600 MB | ~2 GB* |
| **pdfplumber** | `pdfplumber` | No | None | 0 | ~2 MB |
| **llmcore VLM** | `llmcore` + provider | Provider-dependent | Provider GPU | Varies | ~50 MB |

*\* Includes torch/tensorflow runtime — shared across components.*

### torch dependency chain

```
easyocr ──────────┐
pix2tex ──────────┤
sentence-transformers ─┤──→ torch + torchvision
CLIP models ──────┘

DECIMER ──────────────→ tensorflow  (separate, does NOT need torch)

paddleocr ────────────→ paddlepaddle (separate, does NOT need torch)
```

---

## 13. GPU Driver & CUDA Setup

### 13.1 Check current driver

| Platform | Command | What to look for |
|----------|---------|-----------------|
| **Linux** | `nvidia-smi` | "CUDA Version: X.Y" (top-right) |
| **macOS** | N/A | No NVIDIA; use `device = "mps"` for Apple Silicon |
| **Windows** | `nvidia-smi` | Same as Linux |

### 13.2 CUDA compatibility matrix

| Driver CUDA Version | Compatible PyTorch CUDA | Install URL suffix |
|---------------------|------------------------|-------------------|
| 12.9, 12.8, 12.7, 12.6 | cu124 | `https://download.pytorch.org/whl/cu124` |
| 12.4, 12.3, 12.2, 12.1 | cu121 | `https://download.pytorch.org/whl/cu121` |
| 11.8, 11.7 | cu118 | `https://download.pytorch.org/whl/cu118` |
| No GPU | cpu | `https://download.pytorch.org/whl/cpu` |

**Rule:** PyTorch CUDA version ≤ driver CUDA version.  Forward-compatible.

### 13.3 Complete GPU setup commands

#### Linux (NVIDIA)

```bash
# 1. Check driver
nvidia-smi

# 2. Install torch for your CUDA version (example: CUDA 12.x driver)
pip install --force-reinstall torch torchvision \
  --index-url https://download.pytorch.org/whl/cu124

# 3. Verify
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

#### macOS (Apple Silicon)

```bash
# 1. Check hardware
sysctl -n machdep.cpu.brand_string

# 2. Install torch (MPS auto-enabled on Apple Silicon)
pip install torch torchvision

# 3. Verify MPS
python -c "import torch; print(torch.backends.mps.is_available())"

# 4. Set device in semantiscan config:
#    device = "mps"
```

#### macOS (Intel)

```bash
# CPU only — no GPU acceleration available
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Set device = "cpu" in all config sections
```

#### Windows (NVIDIA)

```powershell
# 1. Check driver
nvidia-smi

# 2. Install
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Verify
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

### 13.4 PaddlePaddle GPU setup (separate from torch)

PaddleOCR uses PaddlePaddle, not PyTorch.  Install separately:

```bash
# CUDA 11.8:
pip install paddlepaddle-gpu==3.2.0 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu118/

# CUDA 12.x:
pip install paddlepaddle-gpu==3.2.0 \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu124/

# Verify:
python -c "import paddle; print(paddle.device.is_compiled_with_cuda())"
```

### 13.5 TensorFlow GPU setup (for DECIMER)

DECIMER uses TensorFlow, not PyTorch:

```bash
# TensorFlow 2.x auto-detects CUDA if installed correctly
pip install tensorflow

# Verify:
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## 14. Troubleshooting

### `RuntimeError: operator torchvision::nms does not exist`

**Cause:** torch and torchvision version mismatch.

**Fix:**
```bash
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### pytest hangs during collection

**Cause:** An ML library is being imported eagerly at module level.

**Check:** If you've modified enrichment code, ensure no top-level
`import easyocr`, `import paddleocr`, `from pix2tex import ...`, etc.
All must use `importlib.util.find_spec()` for detection and lazy imports.

### EasyOCR: `FileNotFoundError` for model files

**Cause:** Model cache directory doesn't exist or is read-only.

**Fix:**
```bash
mkdir -p ~/.EasyOCR/model
# Or redirect:
export EASYOCR_MODULE_PATH="/path/with/write/access"
```

### PaddleOCR: hangs on first use

**Cause:** Auto-downloading models (can be slow on first run).

**Fix:** Pre-download by running once interactively:
```python
from paddleocr import PaddleOCR
ocr = PaddleOCR(lang="en", show_log=True)  # shows download progress
```

### DECIMER: `tensorflow` import errors

**Cause:** TensorFlow version incompatibility or missing CUDA libs.

**Fix:**
```bash
pip install --upgrade tensorflow
# For GPU: ensure CUDA toolkit + cuDNN match TF requirements
# See: https://www.tensorflow.org/install/pip
```

### `device = "mps"` errors on macOS

**Cause:** MPS backend not available (Intel Mac) or torch version too old.

**Fix:**
```bash
pip install --upgrade torch torchvision
# MPS requires torch ≥ 1.12 and Apple Silicon (M1+)
```

### Models downloading to wrong location

**Cause:** Environment variables not set, or set after import.

**Fix:** Set env vars **before** any Python imports:
```bash
# In your shell profile, BEFORE running semantiscan:
export HF_HOME="/your/path"
export SENTENCE_TRANSFORMERS_HOME="/your/path"
export PADDLE_PDX_CACHE_HOME="/your/path"
```

### Finding what's currently downloaded

```bash
# HuggingFace models:
du -sh ~/.cache/huggingface/

# EasyOCR models:
du -sh ~/.EasyOCR/

# PaddleOCR models:
du -sh ~/.paddleocr/ ~/.paddlex/ 2>/dev/null

# sentence-transformers:
du -sh ~/.cache/torch/sentence_transformers/

# fastText LID:
ls -lh ~/.cache/semantiscan/lid.176.bin ~/.cache/fasttext/lid.176.bin 2>/dev/null

# Total:
echo "=== Total model disk usage ==="
du -shc ~/.cache/huggingface ~/.EasyOCR ~/.paddleocr ~/.paddlex \
  ~/.cache/torch ~/.cache/semantiscan ~/.cache/pix2tex 2>/dev/null | tail -1
```

---

## Appendix: Config Reference Quick Card

```toml
[semantiscan.document]
model_cache_dir = ""                  # Global model directory (empty = per-lib defaults)

[semantiscan.document.ocr]
engine = "tesseract"                  # "tesseract" | "easyocr" | "paddleocr"
paddleocr_use_gpu = false
device = "cpu"                        # implied by engine choice

[semantiscan.document.lid]
engine = "charrange"                  # "fasttext" | "langdetect" | "charrange"
fasttext_model_path = ""

[semantiscan.document.vlm]
enabled = false
provider = "llmcore"
model = ""
device = "cpu"

[semantiscan.document.formulas]
enabled = false
engine = "pix2tex"                    # "pix2tex" | "vlm"
device = "cpu"

[semantiscan.document.tables]
enabled = false
engine = "pdfplumber"                 # "pdfplumber" | "vlm"

[semantiscan.document.charts]
enabled = false
engine = "vlm"

[semantiscan.document.vision]
enabled = false
model = ""
device = "cpu"

[semantiscan.document.chemistry]
enabled = false
engine = "decimer"                    # "decimer" | "osra" | "vlm"
device = "cpu"

[semantiscan.document.image_embeddings]
enabled = false
model = "clip-ViT-L-14"
device = "cpu"
collection_suffix = "_images"
```
