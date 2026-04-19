#!/bin/bash
set -e

echo "========================================="
echo "Building Indexes for Vietnamese Legal RAG"
echo "========================================="

# Check if we're in submission directory
if [ ! -f "README.md" ]; then
    echo "ERROR: Run this script from the submission/ directory"
    exit 1
fi

echo ""
echo "[1/2] Building Baseline FAISS Index (vietnamese-sbert)..."
echo "       This will create ../legal_rag/faiss_db_baseline/"
echo ""

python evaluation/scripts/build_faiss_baseline.py \
    --documents-dir ../Dataset/export_1 \
    --output-dir ../legal_rag/faiss_db_baseline

echo ""
echo "[2/2] Building Improved Indexes (E5 + BM25 + PyVi)..."
echo "       These indexes require running notebooks or custom scripts:"
echo ""
echo "       Option 1: Run notebooks/lab4.ipynb to build:"
echo "                 - chunks.pkl"
echo "                 - embeddings.npy"
echo "                 - BM25 index"
echo ""
echo "       Option 2: Create custom script based on lab4.ipynb cells"
echo ""
echo "       Output location: ../legal_rag/indexes/"
echo ""

echo "========================================="
echo "Baseline index building complete!"
echo "For improved indexes, see notebooks/lab4.ipynb"
echo "========================================="
