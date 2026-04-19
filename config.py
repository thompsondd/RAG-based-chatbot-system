"""
Configuration file for Vietnamese Legal RAG system.

IMPORTANT: Update these paths to point to your actual data locations.
The default paths assume the submission/ folder is placed next to the
original project structure.

Directory structure assumption:
    project_root/
    ├── Dataset/
    │   ├── export_1/           # Raw documents
    │   ├── export_1_cleaned/   # Cleaned documents
    │   └── export_final/       # Processed documents (header/body/addons/tables)
    ├── legal_rag/
    │   ├── indexes/            # chunks.pkl, embeddings.npy
    │   └── faiss_db_baseline/  # Baseline FAISS index
    ├── RES.xlsx                # Questions file
    └── submission/             # This package
"""

import os
from pathlib import Path

# Base directory (location of this config file)
BASE_DIR = Path(__file__).parent.resolve()

# ========================================
# DATA PATHS - UPDATE THESE AS NEEDED
# ========================================

# Raw data from export (for baseline system)
RAW_DATA_DIR = BASE_DIR.parent / "Dataset" / "export_1"

# Cleaned data (output from clean_documents.py)
CLEANED_DATA_DIR = BASE_DIR.parent / "Dataset" / "export_1_cleaned"

# Processed data (output from split_documents_v2.py)
# Contains: header/, body/, addons/, tables/
PROCESSED_DATA_DIR = BASE_DIR.parent / "Dataset" / "export_final"

# Indexes directory (for improved system)
# Contains: chunks.pkl, embeddings.npy (built from lab4.ipynb)
INDEXES_DIR = BASE_DIR.parent / "legal_rag" / "indexes"

# Baseline FAISS database directory
# Contains: index.faiss, chunks.pkl (built from build_faiss_baseline.py)
FAISS_DB_BASELINE_DIR = BASE_DIR.parent / "legal_rag" / "faiss_db_baseline"

# Questions file (Excel; ~2746 Q&A rows in RES.xlsx — evaluation scripts typically use --max-rows 150)
QUESTIONS_FILE = BASE_DIR.parent / "RES.xlsx"

# ========================================
# OUTPUT PATHS
# ========================================

# Evaluation results output directory
EVALUATION_RESULTS_DIR = BASE_DIR / "evaluation" / "results"

# Create output directories if they don't exist
EVALUATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ========================================
# MODEL CONFIGURATIONS
# ========================================

# Embedding models
BASELINE_EMBEDDING_MODEL = "keepitreal/vietnamese-sbert"
IMPROVED_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# LLM model
LLM_MODEL = "Qwen/Qwen3-1.7B"  # or Qwen1.5-1.8B

# Retrieval parameters
TOP_K_RETRIEVE = 5  # Number of chunks to retrieve
MAX_CONTEXT_TOKENS = 2048  # Maximum context tokens for LLM

# BM25 parameters
BM25_K1 = 1.5
BM25_B = 0.75

# RRF parameters
RRF_K = 60  # Constant for reciprocal rank fusion

# ========================================
# VALIDATION
# ========================================

def validate_paths():
    """Validate that all required paths exist."""
    errors = []
    
    if not RAW_DATA_DIR.exists():
        errors.append(f"Raw data directory not found: {RAW_DATA_DIR}")
    
    if not QUESTIONS_FILE.exists():
        errors.append(f"Questions file not found: {QUESTIONS_FILE}")
    
    if errors:
        print("WARNING: Configuration issues detected:")
        for err in errors:
            print(f"  - {err}")
        print("\nPlease update paths in config.py")
        return False
    
    print("Configuration validated successfully!")
    return True

if __name__ == "__main__":
    print("Configuration Summary:")
    print(f"  Raw Data: {RAW_DATA_DIR}")
    print(f"  Processed Data: {PROCESSED_DATA_DIR}")
    print(f"  Indexes: {INDEXES_DIR}")
    print(f"  Questions: {QUESTIONS_FILE}")
    print(f"  Results Output: {EVALUATION_RESULTS_DIR}")
    print()
    validate_paths()
