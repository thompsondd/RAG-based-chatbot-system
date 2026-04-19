#!/usr/bin/env python3
"""Evaluate hybrid RAG (dense + BM25 VietnameseWordTokenizer / pyvi). Writes to evaluation/results/."""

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
    parser = argparse.ArgumentParser(description="Hybrid RAG with BM25 VietnameseWordTokenizer")
    parser.add_argument("--indexes-dir", type=Path, default=None)
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for LLM inference (default: 16, increase for multi-GPU)")
    parser.add_argument("--no-multi-gpu", action="store_true", help="Disable multi-GPU parallelism (use single GPU only)")
    parser.add_argument("--output-suffix", type=str, default=None, help="Optional suffix for output filename (default: timestamp)")
    args = parser.parse_args()
    
    # Generate unique output stem with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = args.output_suffix if args.output_suffix else timestamp
    output_stem = f"results_hybrid_pyvi_{suffix}"

    run_evaluation(
        "hybrid_pyvi",
        output_stem,
        args.indexes_dir or default_indexes_dir(),
        args.questions or default_questions_path(),
        max_rows=args.max_rows,
        batch_size=args.batch_size,
        use_multi_gpu=not args.no_multi_gpu,
    )


if __name__ == "__main__":
    main()
