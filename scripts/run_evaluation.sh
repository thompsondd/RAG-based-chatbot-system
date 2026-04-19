#!/bin/bash
set -e

echo "========================================="
echo "Running Vietnamese Legal RAG Evaluation"
echo "========================================="

# Check if we're in submission directory
if [ ! -f "README.md" ]; then
    echo "ERROR: Run this script from the submission/ directory"
    exit 1
fi

# Check GPU availability
if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "WARNING: CUDA not available. Evaluations will be slow on CPU."
    DEVICE="cpu"
else
    echo "GPU detected: $(python3 -c 'import torch; print(torch.cuda.get_device_name(0))')"
    DEVICE="cuda"
fi

echo ""
echo "[1/3] Running Baseline Evaluation (vietnamese-sbert + FAISS)..."
echo ""

python evaluation/scripts/eval_baseline.py \
    --faiss-db ../legal_rag/faiss_db_baseline \
    --questions ../RES.xlsx \
    --device $DEVICE \
    --top-k 5 \
    --max-rows 150

echo ""
echo "[2/3] Running FAISS-Only Evaluation (E5-small)..."
echo ""

python evaluation/scripts/eval_faiss_only.py \
    --questions ../RES.xlsx \
    --device $DEVICE \
    --max-rows 150

echo ""
echo "[3/3] Running Hybrid Evaluation (E5 + BM25 + PyVi)..."
echo ""

python evaluation/scripts/eval_hybrid_pyvi.py \
    --questions ../RES.xlsx \
    --device $DEVICE \
    --max-rows 150

echo ""
echo "========================================="
echo "Evaluation Complete!"
echo "========================================="
echo ""
echo "Results saved in: evaluation/results/"
echo ""
echo "Files generated:"
echo "  - rag_baseline_metrics_*.csv"
echo "  - results_faiss_only_*.csv"
echo "  - results_hybrid_pyvi_*.csv"
echo "  - Corresponding .jsonl files with detailed outputs"
echo ""
echo "Use evaluation/scripts/compare_results.py to analyze differences"
echo ""
