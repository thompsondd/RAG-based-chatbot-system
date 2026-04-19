#!/usr/bin/env python3
"""Evaluate RAG with dense retrieval only. Writes to evaluation/results/."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

_EVAL_ROOT = Path(__file__).resolve().parent.parent
if str(_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_EVAL_ROOT))

from pipeline import default_indexes_dir, default_questions_path, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="FAISS / dense-only RAG evaluation")
    parser.add_argument(
        "--indexes-dir",
        type=Path,
        default=None,
        help="Directory with chunks.pkl and embeddings.npy (default: legal_rag/indexes)",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Excel with columns Câu Hỏi, Trả lời",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Limit rows for smoke tests")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for LLM inference (default: 16, increase for multi-GPU)")
    parser.add_argument("--no-multi-gpu", action="store_true", help="Disable multi-GPU parallelism (use single GPU only)")
    parser.add_argument("--output-suffix", type=str, default=None, help="Optional suffix for output filename (default: timestamp)")
    args = parser.parse_args()

    indexes_dir = args.indexes_dir or default_indexes_dir()
    questions_path = args.questions or default_questions_path()
    
    # Generate unique output stem with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = args.output_suffix if args.output_suffix else timestamp
    output_stem = f"results_faiss_only_{suffix}"

    run_evaluation(
        "faiss",
        output_stem,
        indexes_dir,
        questions_path,
        max_rows=args.max_rows,
        batch_size=args.batch_size,
        use_multi_gpu=not args.no_multi_gpu,
    )


if __name__ == "__main__":
    main()
