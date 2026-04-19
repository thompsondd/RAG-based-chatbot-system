#!/usr/bin/env python3
"""Run Baseline.ipynb-style RAG evaluation (vietnamese-sbert + LangChain FAISS + Qwen1.5-1.8B).

Build the matching FAISS index with baseline chunking via build_faiss_baseline.py (separate from
legal_rag/indexes dense chunks). Writes results as JSONL + metrics CSV under legal_rag/evaluation/results/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFacePipeline
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

_EVAL_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_LEGAL_RAG_ROOT = _REPO_ROOT / "legal_rag"

if str(_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_EVAL_ROOT))

from pipeline import default_questions_path  # noqa: E402

EMBEDDING_MODEL = "keepitreal/vietnamese-sbert"
LLM_MODEL_ID = "Qwen/Qwen1.5-1.8B"


def append_jsonl(path: Path, record: dict) -> None:
    """Append a single record to a JSONL file."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def default_faiss_db() -> Path:
    """Prefer baseline-built index (Baseline.ipynb chunking), then legacy faiss_db."""
    candidates = [
        Path.cwd() / "faiss_db_baseline",
        _REPO_ROOT / "faiss_db_baseline",
        _LEGAL_RAG_ROOT / "faiss_db_baseline",
        Path.cwd() / "faiss_db",
        _REPO_ROOT / "faiss_db",
        _LEGAL_RAG_ROOT / "faiss_db",
    ]
    for p in candidates:
        if p.is_dir() and (p / "index.faiss").exists():
            return p
    return _LEGAL_RAG_ROOT / "faiss_db_baseline"


def resolve_questions_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for p in (
        _REPO_ROOT / "res.csv",
        _LEGAL_RAG_ROOT / "res.csv",
        _EVAL_ROOT / "res.csv",
        _REPO_ROOT / "RES.csv",
    ):
        if p.exists():
            return p
    return default_questions_path()


def resolve_runtime_device() -> str:
    """Prefer CUDA, then MPS, else CPU (for --device auto)."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_embed_device(device: str) -> str:
    if device == "auto":
        return resolve_runtime_device()
    return device


def build_llm(device: str) -> HuggingFacePipeline:
    """Match Baseline.ipynb: Qwen1.5-1.8B text-generation pipeline."""
    model_kwargs = {}
    pipeline_kwargs = {"max_new_tokens": 256, "do_sample": False, "temperature": 0.0}
    if device == "auto":
        device = resolve_runtime_device()
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return HuggingFacePipeline.from_model_id(
            model_id=LLM_MODEL_ID,
            task="text-generation",
            device=0,
            model_kwargs=model_kwargs,
            pipeline_kwargs=pipeline_kwargs,
        )
    if device == "mps":
        return HuggingFacePipeline.from_model_id(
            model_id=LLM_MODEL_ID,
            task="text-generation",
            device_map="mps",
            model_kwargs=model_kwargs,
            pipeline_kwargs=pipeline_kwargs,
        )
    # cpu
    return HuggingFacePipeline.from_model_id(
        model_id=LLM_MODEL_ID,
        task="text-generation",
        device=-1,
        model_kwargs=model_kwargs,
        pipeline_kwargs=pipeline_kwargs,
    )


def load_questions_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported questions format: {path} (use .csv, .xlsx, .xls)")


def normalize_text(text: str) -> str:
    text = str(text).lower().replace("\n", " ").strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def cosine_similarity_score(pred: str, true: str, emb_model: HuggingFaceEmbeddings) -> float:
    if not pred or not true:
        return 0.0
    pred_vec = emb_model.embed_query(pred)
    true_vec = emb_model.embed_query(true)
    return float(cosine_similarity([pred_vec], [true_vec])[0][0])


def jaccard_similarity(pred: str, true: str) -> float:
    pred_words = set(normalize_text(pred).split())
    true_words = set(normalize_text(true).split())
    if pred_words and true_words:
        return len(pred_words & true_words) / len(pred_words | true_words)
    return 0.0


def token_overlap_score(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not true_words:
        return 0.0
    return sum((Counter(pred_words) & Counter(true_words)).values()) / len(true_words)


def bleu_score_simple(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    overlap = sum((Counter(pred_words) & Counter(true_words)).values())
    precision = overlap / len(pred_words)
    bp = 1.0 if len(pred_words) >= len(true_words) else np.exp(1 - len(true_words) / len(pred_words))
    return float(bp * precision)


def rouge_l_score(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    m, n = len(pred_words), len(true_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_words[i - 1] == true_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    precision = lcs / m
    recall = lcs / n
    if (precision + recall) > 0:
        return float(2 * precision * recall / (precision + recall))
    return 0.0


def rag_query(
    question: str,
    vectorstore: FAISS,
    llm: HuggingFacePipeline,
    k: int = 5,
) -> str:
    docs = vectorstore.similarity_search(question, k=k)
    context_texts = []
    for doc in docs:
        if hasattr(doc, "page_content"):
            context_texts.append(doc.page_content)
        elif isinstance(doc, dict) and "page_content" in doc:
            context_texts.append(doc["page_content"])
        else:
            context_texts.append(str(doc))
    context = "\n".join(context_texts)

    prompt = f"""
Bạn là một trợ lý thông minh. Trả lời câu hỏi dựa trên ngữ cảnh sau.
Nếu không đủ thông tin, hãy nói rõ điều đó, không được tự bịa đặt.

Ngữ cảnh:
{context}

Câu hỏi: {question}
Trả lời ngắn gọn và chính xác nhất có thể:
"""

    output = llm.generate(
        [prompt],
        pipeline_kwargs={"max_new_tokens": 256, "do_sample": False},
        skip_prompt=True,
    )
    return output.generations[0][0].text.strip()


def print_metrics_summary(df: pd.DataFrame) -> None:
    metric_cols = [
        "Cosine_Similarity",
        "Jaccard_Similarity",
        "Token_Overlap",
        "BLEU_Score",
        "ROUGE_L",
    ]
    present = [c for c in metric_cols if c in df.columns]
    if not present:
        return
    print("\nMean metrics:")
    for c in present:
        print(f"  {c}: {df[c].mean():.4f} (std {df[c].std():.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline RAG eval (Baseline.ipynb parity)")
    parser.add_argument(
        "--faiss-db",
        type=Path,
        default=None,
        help="FAISS directory (default: faiss_db_baseline from build_faiss_baseline.py, else faiss_db)",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Questions file (.csv or .xlsx); default: res.csv if present else pipeline default",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Limit rows for smoke tests")
    parser.add_argument("--top-k", type=int, default=5, help="Retrieval top-k (default: 5)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu", "mps"),
        help="Device for embeddings + LLM (default: auto)",
    )
    parser.add_argument(
        "--output-suffix",
        type=str,
        default=None,
        help="Optional suffix for output CSV stem (default: timestamp)",
    )
    args = parser.parse_args()

    faiss_path = args.faiss_db or default_faiss_db()
    questions_path = resolve_questions_path(args.questions)

    embed_device = resolve_embed_device(args.device)
    print(f"Embedding device: {embed_device}")
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": embed_device},
    )

    print(f"Loading FAISS from {faiss_path.resolve()} …")
    vectorstore = FAISS.load_local(
        str(faiss_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    llm_mode = resolve_runtime_device() if args.device == "auto" else args.device
    print(f"Loading LLM {LLM_MODEL_ID} (device mode: {llm_mode}) …")
    llm = build_llm(args.device)

    df = load_questions_table(questions_path)
    if args.max_rows is not None:
        df = df.head(args.max_rows)
    print(f"Questions: {len(df)} (from {questions_path})")

    results_dir = _EVAL_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = args.output_suffix if args.output_suffix else timestamp
    jsonl_path = results_dir / f"rag_baseline_metrics_{suffix}.jsonl"
    csv_path = results_dir / f"rag_baseline_metrics_{suffix}.csv"

    rows: list[dict[str, float | int]] = []
    for pos in tqdm(range(len(df)), desc="Baseline RAG eval"):
        row = df.iloc[pos]
        question = row["Câu Hỏi"]
        ground_truth = str(row["Trả lời"]).strip()
        try:
            response = rag_query(str(question), vectorstore, llm, k=args.top_k)
        except Exception as e:
            print(f"Error at question {pos}: {e}")
            err_record = {
                "question_id": pos,
                "question": str(question),
                "error": repr(e),
                "timestamp": datetime.now().isoformat(),
            }
            append_jsonl(jsonl_path, err_record)
            continue

        metrics = {
            "Cosine_Similarity": cosine_similarity_score(response, ground_truth, embeddings),
            "Jaccard_Similarity": jaccard_similarity(response, ground_truth),
            "Token_Overlap": token_overlap_score(response, ground_truth),
            "BLEU_Score": bleu_score_simple(response, ground_truth),
            "ROUGE_L": rouge_l_score(response, ground_truth),
        }
        
        record = {
            "question_id": pos,
            "question": str(question),
            "answer": response,
            "ground_truth": ground_truth,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
        }
        append_jsonl(jsonl_path, record)
        
        metrics_with_id = {"question_id": pos, **metrics}
        rows.append(metrics_with_id)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved:\n  {jsonl_path.resolve()}\n  {csv_path.resolve()}")
    print_metrics_summary(results_df)


if __name__ == "__main__":
    main()
