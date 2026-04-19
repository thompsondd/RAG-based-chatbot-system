# Vietnamese Legal RAG System

A Retrieval-Augmented Generation (RAG) system for Vietnamese legal documents with hybrid retrieval combining dense embeddings (E5-small) and lexical search (BM25 + PyVi tokenization).

---

## 🔗 Quick Access for Evaluators

**📄 Full Technical Report:** `RAG_Report_XeLaTeX_Complete.tex` (LaTeX) or compiled PDF

**💻 Source Code Repository:**
```
https://github.com/thompsondd/RAG-based-chatbot-system.git
```

**📊 Dataset & Pre-computed Indexes:**
```
https://drive.google.com/drive/folders/1L8lZ2gAIZPFRIMEj14DVN0IKkMhEyoSI
```

**Contents:**
- Vietnamese legal Q&A dataset (~2,746 pairs)
- Pre-computed FAISS indexes (baseline & improved)
- Processed legal documents (cleaned, split, chunked)
- Pre-trained embeddings and BM25 indexes

**🚀 Quick Start:** See [Usage](#usage) section below or Section 3.3 of the technical report.

---

## Table of Contents

- [Overview](#overview)
- [Key Improvements](#key-improvements)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Data Processing](#data-processing)
  - [Building Indexes](#building-indexes)
  - [Running Evaluations](#running-evaluations)
- [Project Structure](#project-structure)
- [Results](#results)
- [Requirements](#requirements)
- [Notebooks](#notebooks)
- [Troubleshooting](#troubleshooting)

## Overview

This project implements an advanced RAG system for Vietnamese legal document question-answering. The system is designed to answer questions about Vietnamese banking regulations (specifically Circular 50/2024/TT-NHNN on online banking security) with high accuracy and proper legal citations.

**Objective**: Improve upon a baseline RAG system (using vietnamese-sbert + FAISS) by implementing:
1. Advanced data preprocessing pipeline (cleaning, splitting, table detection)
2. Better embeddings (multilingual-e5-small)
3. Hybrid retrieval (Dense + BM25 with Vietnamese word tokenization)
4. Tier-based legal chunking strategy
5. Enhanced prompt engineering for legal compliance

For complete technical details, see [FINAL_RAG_REPORT.md](FINAL_RAG_REPORT.md).

## Key Improvements

### 1. Data Processing Pipeline (3 Steps)

**Step 1: Document Cleaning** (`data_processing/clean_documents.py`)
- Unicode normalization (NFKC)
- Fix broken line breaks
- Remove special characters and metadata markers

**Step 2: Section Splitting** (`data_processing/split_documents_v2.py`)
- Split documents into header/body/addons
- Detect legal structure (CHƯƠNG, Mục, Điều)
- Multi-process parallel processing

**What `header`, `body`, `addons`, and `tables/` mean**

- **`header/`** — Front matter before the main instrument heading (issuing authority, number, dates, abstract). Ends where the script finds the formal document-type line (e.g. THÔNG TƯ, NGHỊ ĐỊNH).
- **`body/`** — Core legal text from that heading onward: chapters, articles, clauses (primary source for legal Q&A chunks).
- **`addons/`** — Supplements after the body: annexes, forms (`Mẫu số …`), `--- … ---` blocks, and raw table-like regions detected by heuristics (e.g. `STT` columns).
- **`tables/`** — JSON exports of tables parsed from `addons/`; the addon file keeps a `[TABLE_REF: …]` marker so tabular content can be rendered to text at retrieval time.

**Step 3: Table Detection & JSON Export** (`data_processing/reformat_tables_v2.py`)
- Detect tables in addon files
- Export to structured JSON format
- Replace with reference markers

### 2. Dense Embedding Upgrade

- **Baseline**: `keepitreal/vietnamese-sbert` (monolingual, basic)
- **Improved**: `intfloat/multilingual-e5-small` (384-dim, contrastive pre-training)
- **Key Feature**: Asymmetric retrieval with `query:` and `passage:` prefixes

### 3. Lexical Retrieval (BM25 + PyVi)

- **Algorithm**: BM25 (Best Matching 25) for exact term matching
- **Vietnamese Optimization**: PyVi word tokenizer preserves compound words
  - Example: "ngân hàng" → "ngân_hàng" (not "ngân" + "hàng")
- **Benefit**: Captures exact legal references (decree numbers, article citations)

### 4. Hybrid Retrieval with RRF

- **Method**: Reciprocal Rank Fusion combines Dense + BM25 results
- **Formula**: `Score = 1 / (k + rank)` with k=60
- **Advantage**: No score normalization needed, distribution-agnostic fusion

### 5. Tier-based Legal Chunking

- **Tier A**: Short documents → single chunk
- **Tier B**: Structured parsing by legal markers (CHƯƠNG, Điều)
- **Tier C**: Context-aware headers (document ID + section)

## System Architecture

```
Query → [Dense Retrieval (E5) + BM25 (PyVi)] 
      → RRF Fusion 
      → Top-K Chunks 
      → Context Building 
      → LLM (Qwen1.5-1.8B) 
      → Answer
```

See [FINAL_RAG_REPORT.md](FINAL_RAG_REPORT.md) for detailed architecture diagrams.

## Installation

### Prerequisites

- Python 3.12+
- CUDA-capable GPU (recommended, 8GB+ VRAM)
- UV package manager (or pip)

### Setup Steps

1. **Clone or extract the submission folder**

2. **Install UV** (if not already installed):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

3. **Install dependencies**:
```bash
cd submission/
uv sync
```

Or use the automated setup script:
```bash
./scripts/setup_environment.sh
```

4. **Activate the environment**:
```bash
source .venv/bin/activate
```

## Configuration

The system requires data and indexes from the original project. Update paths in `config.py`:

```python
# Base paths (relative to submission/)
BASE_DIR = Path(__file__).parent.resolve()

# Update these to point to your data locations:
RAW_DATA_DIR = BASE_DIR.parent / "Dataset" / "export_1"
CLEANED_DATA_DIR = BASE_DIR.parent / "Dataset" / "export_1_cleaned"
PROCESSED_DATA_DIR = BASE_DIR.parent / "Dataset" / "export_final"
INDEXES_DIR = BASE_DIR.parent / "legal_rag" / "indexes"
FAISS_DB_BASELINE_DIR = BASE_DIR.parent / "legal_rag" / "faiss_db_baseline"
QUESTIONS_FILE = BASE_DIR.parent / "RES.xlsx"
```

**Note**: Data files (~14GB) remain in their original locations outside the submission folder.

## Usage

### Data Processing

Process raw documents through the 3-step pipeline:

```bash
# Step 1: Clean documents
python data_processing/clean_documents.py \
    -i ../Dataset/export_1 \
    -o ../Dataset/export_1_cleaned

# Step 2: Split into sections
python data_processing/split_documents_v2.py \
    ../Dataset/export_1_cleaned \
    ../Dataset/export_final

# Step 3: Reformat tables
python data_processing/reformat_tables_v2.py \
    ../Dataset/export_final/addons \
    ../Dataset/export_final/addons
```

### Building Indexes

#### Baseline Index (vietnamese-sbert + FAISS)

```bash
python evaluation/scripts/build_faiss_baseline.py \
    --documents-dir ../Dataset/export_1 \
    --output-dir ../legal_rag/faiss_db_baseline
```

#### Improved Indexes (E5 + BM25)

Run the Jupyter notebooks to build improved indexes:
- `notebooks/Baseline.ipynb` - Baseline system demo
- `notebooks/lab4.ipynb` - Improved system with E5 + BM25

Or use the automated script:
```bash
./scripts/build_indexes.sh
```

### Running Evaluations

Evaluate all three systems (Baseline, FAISS-only, Hybrid):

```bash
# Baseline (vietnamese-sbert)
python evaluation/scripts/eval_baseline.py \
    --faiss-db ../legal_rag/faiss_db_baseline \
    --questions ../RES.xlsx \
    --device cuda \
    --top-k 5

# FAISS-only (E5-small)
python evaluation/scripts/eval_faiss_only.py \
    --questions ../RES.xlsx \
    --device cuda

# Hybrid (E5 + BM25 + PyVi)
python evaluation/scripts/eval_hybrid_pyvi.py \
    --questions ../RES.xlsx \
    --device cuda
```

Or use the automated script:
```bash
./scripts/run_evaluation.sh
```

Results are saved in `evaluation/results/` as CSV and JSONL files.

## Project Structure

```
submission/
├── README.md                      # This file
├── FINAL_RAG_REPORT.md           # Complete evaluation report (Vietnamese)
├── requirements.txt               # Python dependencies
├── pyproject.toml                # UV project configuration
├── config.py                     # Data path configuration
├── .gitignore                    # Git ignore patterns
│
├── notebooks/                    # Jupyter notebooks
│   ├── Baseline.ipynb           # Baseline RAG (vietnamese-sbert)
│   └── lab4.ipynb               # Improved RAG (E5 + BM25)
│
├── legal_rag/                    # Core RAG package
│   ├── __init__.py
│   ├── bm25.py                  # BM25 indexer with PyVi tokenization
│   ├── chunking.py              # Tier-based legal chunking
│   ├── embedding.py             # E5-small dense embedder
│   ├── hybrid.py                # RRF hybrid search
│   ├── schema.py                # Data schemas (Chunk, SearchResult)
│   └── tables.py                # Table rendering utilities
│
├── data_processing/             # Data preparation scripts
│   ├── clean_documents.py       # Step 1: Unicode & line break fixing
│   ├── split_documents_v2.py    # Step 2: Section splitting
│   ├── reformat_tables_v2.py    # Step 3: Table detection & JSON
│   └── table_formatter.py       # Table formatting utilities
│
├── evaluation/                  # Evaluation framework
│   ├── __init__.py
│   ├── pipeline.py             # Shared evaluation pipeline
│   └── scripts/
│       ├── build_faiss_baseline.py   # Build baseline FAISS index
│       ├── eval_baseline.py          # Evaluate baseline
│       ├── eval_faiss_only.py        # Evaluate FAISS-only (E5)
│       ├── eval_hybrid_pyvi.py       # Evaluate hybrid (E5+BM25)
│       └── compare_results.py        # Compare evaluation results
│
└── scripts/                     # Utility scripts
    ├── setup_environment.sh     # Automated environment setup
    ├── build_indexes.sh         # Build all indexes
    └── run_evaluation.sh        # Run full evaluation suite
```

## Results

Performance comparison on **150** Vietnamese legal Q&A pairs (first 150 rows from `RES.xlsx`; the full workbook contains approximately **2,746** questions):

| Metric | Baseline (v-sbert) | FAISS (E5) | Hybrid (E5+BM25) | Improvement |
|--------|-------------------|------------|------------------|-------------|
| Cosine Similarity | 0.6047 ± 0.141 | 0.9234 ± 0.026 | **0.9221 ± 0.029** | **+52.47%** |
| Jaccard Similarity | 0.1619 ± 0.071 | 0.2889 ± 0.115 | **0.2912 ± 0.120** | **+79.86%** |
| Token Overlap | 0.2032 ± 0.109 | 0.2886 ± 0.170 | **0.2993 ± 0.166** | **+47.28%** |
| BLEU Score | 0.1524 ± 0.108 | 0.1992 ± 0.172 | **0.2173 ± 0.163** | **+42.57%** |
| ROUGE-L | 0.1694 ± 0.083 | 0.2309 ± 0.136 | **0.2381 ± 0.125** | **+40.54%** |

**Key Findings:**
- E5 embeddings provide massive semantic understanding improvement (+52% Cosine Similarity)
- BM25 + PyVi boosts lexical accuracy (+80% Jaccard Similarity)
- Hybrid system excels at exact legal term matching while maintaining semantic relevance

See [FINAL_RAG_REPORT.md](FINAL_RAG_REPORT.md) for detailed analysis.

## Requirements

### Core Dependencies

```
faiss-cpu>=1.13.2           # Vector similarity search
sentence-transformers>=5.3.0 # E5 embeddings
transformers>=4.40.0         # LLM (Qwen)
torch>=2.0.0                 # Deep learning backend
pyvi>=0.1.1                  # Vietnamese word tokenization
rank-bm25>=0.2.2             # BM25 algorithm
```

### Data Processing

```
langchain-community>=0.4.1
langchain-text-splitters>=0.3.0
numpy>=2.2.6
pandas>=2.3.3
openpyxl>=3.1.0
```

### Utilities

```
tqdm>=4.67.3                # Progress bars
scikit-learn>=1.7.2         # Metrics
accelerate>=0.20.0          # Multi-GPU support
```

See `requirements.txt` for complete list.

## Notebooks

### `notebooks/Baseline.ipynb`

Demonstrates the baseline RAG system:
- Uses `keepitreal/vietnamese-sbert` embeddings
- FAISS dense vector search only
- `RecursiveCharacterTextSplitter` for chunking
- Simple prompt template

### `notebooks/lab4.ipynb`

Demonstrates the improved RAG system:
- E5-small embeddings with prefix optimization
- BM25 + PyVi tokenization
- RRF hybrid retrieval
- Tier-based legal chunking
- Enhanced prompt engineering

## Troubleshooting

### Import Errors

If you encounter import errors:
```python
# Add submission/ to PYTHONPATH
import sys
sys.path.insert(0, '/path/to/submission')
```

### CUDA Out of Memory

Reduce batch sizes in evaluation scripts:
```bash
python evaluation/scripts/eval_hybrid_pyvi.py \
    --questions ../RES.xlsx \
    --device cuda \
    --batch-size 4  # Reduce from default 16
```

### Missing Data Files

Ensure paths in `config.py` point to correct locations:
```bash
# Check if data exists
ls ../Dataset/export_1
ls ../legal_rag/indexes
ls ../RES.xlsx
```

### PyVi Installation Issues

If PyVi fails to install, try:
```bash
pip install pyvi --no-cache-dir
```

## Citation

If you use this code, please cite:

- **E5 Embeddings**: Wang et al. (2022), "Text Embeddings by Weakly-Supervised Contrastive Pre-training"
- **BM25**: Robertson et al. (2009), "The Probabilistic Relevance Framework: BM25 and Beyond"
- **RRF**: Cormack et al. (2009), "Reciprocal Rank Fusion outperforms Condorcet"
- **RAG**: Lewis et al. (2020), "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"

## License

This project is for academic/educational purposes.

## Contact

For questions or issues, refer to the complete technical report in [FINAL_RAG_REPORT.md](FINAL_RAG_REPORT.md).
