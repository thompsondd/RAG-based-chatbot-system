#!/usr/bin/env python3
"""Build LangChain FAISS with Baseline.ipynb chunking (flat .txt, RecursiveCharacterTextSplitter).

Saves to a directory separate from any newer pipeline indexes (e.g. legal_rag/indexes).
Use with eval_baseline.py which expects keepitreal/vietnamese-sbert + this index.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LEGAL_RAG_ROOT = _REPO_ROOT / "legal_rag"

DEFAULT_DOCUMENTS_DIR = _REPO_ROOT / "Dataset" / "export_1"
DEFAULT_OUTPUT_DIR = _LEGAL_RAG_ROOT / "faiss_db_baseline"
EMBEDDING_MODEL = "keepitreal/vietnamese-sbert"

DEFAULT_EXCLUDE_NAMES = frozenset({"processing_report.txt", "processing.log"})


def resolve_embed_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


def discover_txt_files(documents_dir: Path, *, recursive: bool) -> list[Path]:
    if not documents_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {documents_dir}")
    if recursive:
        paths = sorted(documents_dir.rglob("*.txt"))
    else:
        paths = sorted(p for p in documents_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
    out = [p for p in paths if p.name not in DEFAULT_EXCLUDE_NAMES and p.suffix.lower() == ".txt"]
    return out


def load_text_documents(paths: list[Path]) -> list[Document]:
    documents: list[Document] = []
    for file_path in tqdm(paths, desc="Loading .txt"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        raw_docs = loader.load()
        for doc in raw_docs:
            content = doc.page_content.replace("\n", " ").lower().strip()
            doc.page_content = content
            documents.append(doc)
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index (Baseline.ipynb chunking + vietnamese-sbert)")
    parser.add_argument(
        "--documents-dir",
        type=Path,
        default=DEFAULT_DOCUMENTS_DIR,
        help=f"Root folder of legal .txt files (default: {DEFAULT_DOCUMENTS_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"FAISS save directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True, help="Find .txt recursively (default: true)")
    parser.add_argument("--chunk-size", type=int, default=2000, help="RecursiveCharacterTextSplitter chunk_size (default: 2000)")
    parser.add_argument("--chunk-overlap", type=int, default=50, help="RecursiveCharacterTextSplitter overlap (default: 50)")
    parser.add_argument("--embed-batch-size", type=int, default=1024, help="Texts per embed batch (default: 1024)")
    parser.add_argument("--max-files", type=int, default=None, help="Limit number of .txt files (smoke test)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu", "mps"),
        help="Device for sentence-transformers backend (default: auto)",
    )
    args = parser.parse_args()

    paths = discover_txt_files(args.documents_dir.resolve(), recursive=args.recursive)
    if args.max_files is not None:
        paths = paths[: args.max_files]
    if not paths:
        raise RuntimeError(f"No .txt files found under {args.documents_dir} (recursive={args.recursive})")

    print(f"Found {len(paths)} text files under {args.documents_dir}")
    raw_documents = load_text_documents(paths)
    print(f"Loaded {len(raw_documents)} documents")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        length_function=len,
    )
    texts = []
    for doc in tqdm(raw_documents, desc="Splitting into chunks"):
        texts.extend(text_splitter.split_documents([doc]))
    print(f"Total chunks: {len(texts)}")

    device = resolve_embed_device(args.device)
    print(f"Embedding model: {EMBEDDING_MODEL} (device={device})")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device},
    )

    vectorstore = None
    for i in tqdm(
        range(0, len(texts), args.embed_batch_size),
        desc="Embedding + FAISS",
        unit="batch",
    ):
        batch = texts[i : i + args.embed_batch_size]
        batch_texts = [t.page_content for t in batch]
        batch_embeddings = embeddings.embed_documents(batch_texts)
        if vectorstore is None:
            vectorstore = FAISS.from_texts(batch_texts, embeddings)
        else:
            vectorstore.add_texts(batch_texts, embedding=batch_embeddings)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(args.output_dir))
    print(f"Saved FAISS index to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
