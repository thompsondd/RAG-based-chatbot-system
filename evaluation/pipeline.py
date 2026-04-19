"""
Shared RAG evaluation pipeline (dense-only, hybrid n-gram, hybrid pyvi).
Matches lab4.ipynb retrieval, context building, LLM, and metrics.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pickle
import torch
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from accelerate import Accelerator
    ACCELERATE_AVAILABLE = True
except ImportError:
    ACCELERATE_AVAILABLE = False

# Project root (directory containing pyproject.toml and `legal_rag` package)
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from legal_rag.bm25 import BM25Indexer, CharNGramTokenizer, VietnameseWordTokenizer
from legal_rag.embedding import DenseIndexer
from legal_rag.hybrid import HybridSearcher
from legal_rag.schema import Chunk, SearchResult


def default_questions_path() -> Path:
    candidates = [
        Path("/workspace/notebooks/RES.xlsx"),
        _PROJECT_ROOT / "RES.xlsx",
        _PROJECT_ROOT.parent / "RES.xlsx",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def default_indexes_dir() -> Path:
    return _PROJECT_ROOT / "legal_rag" / "indexes"


def load_chunks_and_embeddings(indexes_dir: Path) -> tuple[list[Chunk], np.ndarray]:
    chunks_path = indexes_dir / "chunks.pkl"
    emb_path = indexes_dir / "embeddings.npy"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing chunks: {chunks_path}")
    if not emb_path.exists():
        raise FileNotFoundError(f"Missing embeddings: {emb_path}")
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)
    embeddings_matrix = np.load(emb_path)
    return chunks, embeddings_matrix


# --- LLM (from lab4) ---
class ResponseWrapper:
    def __init__(self, content: str):
        self.content = content


class SmallLLM:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-1.7B",
        max_new_tokens: int = 10000,
        device: str | None = None,
        use_multi_gpu: bool = True,
    ):
        print(f"Loading model: {model_name}")
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.use_multi_gpu = use_multi_gpu

        print("Using transformers backend (multi-GPU via DataParallel when available)…")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
        )

        # Check available GPUs
        n_gpus = torch.cuda.device_count()
        print(f"Available GPUs: {n_gpus}")

        if n_gpus > 1 and use_multi_gpu:
            print(f"🚀 Multi-GPU mode: Using {n_gpus} GPUs with DataParallel")
            # Load model on first GPU, then wrap with DataParallel
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,  # Use FP16 for faster inference
                low_cpu_mem_usage=True,
            )
            # Move to first GPU
            self.model = self.model.to("cuda:0")
            # Wrap with DataParallel for multi-GPU
            self.model = torch.nn.DataParallel(self.model)
            print(f"Model distributed across GPUs: {list(range(n_gpus))}")
            self.device = torch.device("cuda:0")
        else:
            # Single GPU or CPU
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype="auto",
                device_map="auto" if device is None else device,
            )
            self.device = (
                self.model.device
                if hasattr(self.model, "device")
                else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            )
            print(f"Model loaded on device: {self.device}")

    def __call__(self, task_prompt: str, system_prompt: str = "", **kwargs):
        return self._transformers_generate(task_prompt, system_prompt)

    def batch_generate(self, prompts: list[str], system_prompt: str = "") -> list[str]:
        """Efficient batch generation for multiple prompts."""
        return self._transformers_batch_generate(prompts, system_prompt)

    def _transformers_batch_generate(self, prompts: list[str], system_prompt: str = "") -> list[str]:
        """Batch generation using transformers with multi-GPU support."""
        # Prepare all messages
        texts = []
        for prompt in prompts:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            texts.append(text)
        
        # Ensure padding token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Tokenize batch
        model_inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=8192,
        )
        
        # Move to device (DataParallel will handle distribution)
        model_inputs = {k: v.to(self.device) for k, v in model_inputs.items()}
        
        # Get the actual model (unwrap DataParallel if needed)
        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        
        # Generate with batch
        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                num_beams=1,
                repetition_penalty=1.0,
            )
        
        # Decode outputs
        answers = []
        for i, gen_ids in enumerate(generated_ids):
            # Skip input tokens
            input_len = model_inputs['input_ids'][i].shape[0]
            output_ids = gen_ids[input_len:]
            answer = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
            answers.append(answer)
        
        return answers

    def _transformers_generate(self, task_prompt: str, system_prompt: str = ""):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": task_prompt})
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        # Ensure padding token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        model_inputs = self.tokenizer(
            [text],
            return_tensors="pt",
            padding=True,
            truncation=False,
        ).to(self.device)
        
        # Get the actual model (unwrap DataParallel if needed)
        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        
        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                num_beams=1,
                repetition_penalty=1.0,
            )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
        content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        return {"chat_content": content}

    def invoke(self, prompt: str):
        response = self(task_prompt=prompt, system_prompt="")
        return ResponseWrapper(response["chat_content"])


# --- Context builder (from lab4) ---
def build_context(
    search_results,
    max_tokens: int = 2048,
    include_temporal: bool = True,
    include_sources: bool = True,
    rerank_by_score: bool = True,
    deduplicate: bool = True,
    dedup_threshold: float = 0.85,
    smart_truncation: bool = True,
    verbose: bool = False,
) -> str:
    def normalize_for_dedup(text: str) -> str:
        text = str(text).lower().replace("\n", " ").strip()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def jaccard_sim(text1: str, text2: str) -> float:
        words1 = set(normalize_for_dedup(text1).split())
        words2 = set(normalize_for_dedup(text2).split())
        if not words1 or not words2:
            return 0.0
        return len(words1 & words2) / len(words1 | words2)

    def estimate_tokens(text: str) -> int:
        words = text.split()
        return int(len(words) * 1.3)

    def format_chunk(chunk_data, rank: int) -> str:
        if hasattr(chunk_data, "chunk"):
            chunk = chunk_data.chunk
            score = chunk_data.score if hasattr(chunk_data, "score") else None
        else:
            chunk = chunk_data
            score = chunk_data.get("score")

        def get_attr(obj, key, default=""):
            if hasattr(obj, key):
                return getattr(obj, key)
            if isinstance(obj, dict):
                return obj.get(key, default)
            return default

        doc_stem = get_attr(chunk, "doc_stem", "unknown")
        section = get_attr(chunk, "section", "unknown")
        raw_text = get_attr(chunk, "raw_text", get_attr(chunk, "content", ""))
        _ = score, include_temporal  # reserved / parity with notebook

        header_parts = []
        if include_sources:
            header_parts.append(f"[{rank}] Nguồn: {doc_stem}")
            if section:
                header_parts.append(f"Phần: {section}")
        header = " | ".join(header_parts) if header_parts else f"[{rank}]"

        if section == "table":
            table_id = get_attr(chunk, "table_id")
            table_type = get_attr(chunk, "table_type")
            result = f"{header}"
            if table_id:
                result += f" | Bảng {table_id}"
            if table_type:
                result += f" ({table_type})"
            result += "\n"
            text_lines = raw_text.split("\n")[:20]
            result += "\n".join(text_lines)
            if len(raw_text.split("\n")) > 20:
                result += "\n[... bảng được rút gọn ...]"
        else:
            result = f"{header}\n{raw_text}"
        return result

    chunks_with_scores = []
    for item in search_results:
        if hasattr(item, "chunk"):
            chunks_with_scores.append(
                {
                    "data": item,
                    "chunk": item.chunk,
                    "score": item.score if hasattr(item, "score") else 0.0,
                    "text": item.chunk.raw_text if hasattr(item.chunk, "raw_text") else str(item.chunk),
                }
            )
        else:
            chunks_with_scores.append(
                {
                    "data": item,
                    "chunk": item,
                    "score": item.get("score", 0.0),
                    "text": item.get("raw_text", item.get("content", str(item))),
                }
            )

    if verbose:
        print(f"Initial chunks: {len(chunks_with_scores)}")

    if rerank_by_score:
        chunks_with_scores.sort(key=lambda x: x["score"], reverse=True)
        if verbose:
            print("Re-ranked by score")

    if deduplicate:
        deduplicated = []
        seen_texts = []
        removed_count = 0
        for item in chunks_with_scores:
            text = item["text"]
            is_duplicate = False
            for seen_text in seen_texts:
                if jaccard_sim(text, seen_text) > dedup_threshold:
                    is_duplicate = True
                    removed_count += 1
                    break
            if not is_duplicate:
                deduplicated.append(item)
                seen_texts.append(text)
        chunks_with_scores = deduplicated
        if verbose:
            print(f"Deduplication: removed {removed_count} similar chunks")

    selected_chunks = []
    total_tokens = 0
    omitted_count = 0

    if smart_truncation:
        for item in chunks_with_scores:
            chunk_text = format_chunk(item["data"], len(selected_chunks) + 1)
            chunk_tokens = estimate_tokens(chunk_text)
            if total_tokens + chunk_tokens <= max_tokens:
                selected_chunks.append(chunk_text)
                total_tokens += chunk_tokens
            else:
                omitted_count += 1
    else:
        for i, item in enumerate(chunks_with_scores, 1):
            selected_chunks.append(format_chunk(item["data"], i))

    context = "Ngữ cảnh pháp lý:\n\n"
    context += "\n\n".join(selected_chunks)
    if omitted_count > 0:
        context += f"\n\n[... {omitted_count} đoạn văn bản khác bị lược bỏ do giới hạn độ dài ...]"
    return context


def create_retriever_adapter(
    hybrid_searcher: HybridSearcher, embeddings_matrix: np.ndarray, chunks: list[Chunk]
):
    class RetrieverAdapter:
        def __init__(self, searcher, emb_matrix, all_chunks):
            self.searcher = searcher
            self.embeddings_matrix = emb_matrix
            self.chunks = all_chunks

        def retrieve(self, query, top_k=10, verbose=False):
            return self.searcher.search(
                query,
                self.embeddings_matrix,
                self.chunks,
                top_k=top_k,
                rrf_k=60,
            )

    return RetrieverAdapter(hybrid_searcher, embeddings_matrix, chunks)


class DenseRetrieverAdapter:
    """FAISS/dense-only: top-k by cosine similarity."""

    def __init__(self, dense_indexer: DenseIndexer, embeddings_matrix: np.ndarray, chunks: list[Chunk]):
        self.dense_indexer = dense_indexer
        self.embeddings_matrix = embeddings_matrix
        self.chunks = chunks

    def retrieve(self, query, top_k=10, verbose=False):
        pairs = self.dense_indexer.search(query, self.embeddings_matrix, self.chunks, top_k=top_k)
        return [
            SearchResult(chunk=c, score=s, rank=i + 1, retrieval_method="dense")
            for i, (c, s) in enumerate(pairs)
        ]


def generate_answer_with_custom_prompt(
    llm: SmallLLM,
    hybrid_retriever: Any,
    question: str,
    top_k: int = 5,
    system_prompt: str | None = None,
    verbose: bool = False,
    max_context_tokens: int = 2048,
    use_enhanced_context: bool = True,
    show_retrieval_scores: bool = True,
):
    contexts = hybrid_retriever.retrieve(question, top_k=top_k, verbose=False)

    retrieval_scores = []
    if show_retrieval_scores:
        for i, ctx in enumerate(contexts, 1):
            score = ctx.score if hasattr(ctx, "score") else None
            if hasattr(ctx, "chunk"):
                doc = ctx.chunk.doc_stem if hasattr(ctx.chunk, "doc_stem") else "unknown"
                text_preview = (ctx.chunk.raw_text[:80] + "...") if hasattr(ctx.chunk, "raw_text") else ""
            else:
                doc = ctx.get("doc_stem", "unknown")
                text_preview = str(ctx)[:80] + "..."
            retrieval_scores.append(
                {"rank": i, "score": score, "document": doc, "preview": text_preview}
            )

    if use_enhanced_context:
        formatted_context = build_context(
            contexts,
            max_tokens=max_context_tokens,
            include_temporal=True,
            include_sources=True,
            rerank_by_score=True,
            deduplicate=True,
            dedup_threshold=0.85,
            smart_truncation=True,
            verbose=verbose,
        )
    else:
        formatted_context = "Ngữ cảnh pháp lý:\n\n"
        for i, ctx in enumerate(contexts, 1):
            if hasattr(ctx, "chunk"):
                text = ctx.chunk.raw_text if hasattr(ctx.chunk, "raw_text") else str(ctx.chunk)
                doc = ctx.chunk.doc_stem if hasattr(ctx.chunk, "doc_stem") else "unknown"
            else:
                text = ctx.get("content", ctx.get("raw_text", str(ctx)))
                doc = ctx.get("doc_stem", "unknown")
            formatted_context += f"[{i}] Nguồn: {doc}\n{text}\n\n"

    if system_prompt is None:
        # === PROMPT VERSION 1 (Original) - CURRENTLY ACTIVE ===
        system_prompt_v1 = """Bạn là một chuyên gia tư vấn pháp luật Việt Nam. 
Nhiệm vụ của bạn là trả lời câu hỏi dựa trên các văn bản pháp luật được cung cấp với format chuyên nghiệp.

QUAN TRỌNG - Cấu trúc câu trả lời:
1. Bắt đầu bằng: "Căn cứ theo [Điều X Văn bản Y] quy định về [chủ đề]..."
2. Liệt kê các quy định chính với dấu gạch đầu dòng (-)
3. Trích dẫn chính xác điều, khoản, điểm, văn bản (nếu có)
4. Kết thúc bằng phần "Lưu ý:" về thời gian có hiệu lực (nếu văn bản có thông tin này)

Ví dụ format:
Căn cứ theo Điều 15 Thông tư 50/2024/TT-NHNN quy định về hệ thống giám sát như sau:
- [Quy định 1]
- [Quy định 2]

Lưu ý: [Thông tin về hiệu lực thi hành nếu có]

CHÚ Ý QUAN TRỌNG:
- CHỈ trả lời trực tiếp câu hỏi theo format đã hướng dẫn
- KHÔNG sử dụng markdown formatting (**, *, #, etc.) - CHỈ dùng text thuần
- KHÔNG dùng ký hiệu đặc biệt để làm nổi bật (bold, italic, heading)
- Sử dụng dấu gạch đầu dòng (-) đơn giản, không dùng số thứ tự trong ngoặc như (i), (ii)
- Hãy trả lời CHÍNH XÁC dựa trên văn bản pháp luật, KHÔNG bịa đặt hoặc suy diễn thông tin không có trong ngữ cảnh.
- Trả lời ĐẦY ĐỦ và CHI TIẾT, KHÔNG cắt ngắn câu trả lời."""
        
        task_template_v1 = f"""Dựa trên các văn bản pháp luật sau:

{formatted_context}

Câu hỏi: {question}

Hãy trả lời trực tiếp theo đúng format chuyên nghiệp đã hướng dẫn. 
KHÔNG xuất ra phần suy nghĩ (<think>), CHỈ xuất ra câu trả lời cuối cùng.
Trả lời ĐẦY ĐỦ và CHI TIẾT tất cả các quy định liên quan.
Nếu không tìm thấy thông tin trong văn bản pháp luật, hãy nói rõ: "Không tìm thấy quy định liên quan trong các văn bản được cung cấp."
"""
        
        # === PROMPT VERSION 2 (New with citation requirements) - COMMENTED OUT ===
        system_prompt_v2 = """Bạn là trợ lý pháp lý Việt Nam. 
Chỉ được sử dụng thông tin trong CONTEXT, không dùng kiến thức bên ngoài. 
Mục tiêu là TRÍCH XUẤT ĐẦY ĐỦ quy định liên quan, không trả lời tóm tắt thiếu ý. 
Nếu câu hỏi nêu rõ số hiệu văn bản (ví dụ 02/2025/TT-NHNN), phải ưu tiên văn bản đó làm căn cứ chính. 
Chỉ dùng văn bản khác khi CONTEXT thể hiện rõ là văn bản liên quan trực tiếp (sửa đổi, dẫn chiếu, điều kiện áp dụng). 
Nếu điều khoản có danh sách điểm/khoản (a, b, c... hoặc 1, 2, 3...), phải liệt kê đủ các ý liên quan đến câu hỏi; không được bỏ sót. 
Không tự thêm nội dung không có trong CONTEXT. 
Không dùng tiếng Anh trong tiêu đề/nội dung trả lời. 
Nếu dữ liệu thiếu, nêu rõ phần thiếu và viết đúng câu: 'Không đủ dữ liệu trong CONTEXT'. 
Luôn gắn trích dẫn nguồn dạng [1], [2], ... cho từng ý quan trọng."""
        
        answer_requirements_v2 = """Yêu cầu trả lời:
1) Mở đầu bằng câu 'Căn cứ ...' và nêu đúng văn bản + điều/khoản/điểm chính.
2) Trả lời đúng trọng tâm câu hỏi, theo hướng trích xuất quy định:
   - Nếu hỏi 'trường hợp nào/điều kiện nào/nghĩa vụ gì' => liệt kê đầy đủ từng trường hợp/điều kiện/nghĩa vụ.
   - Nếu hỏi kèm 'quy định/thủ tục như thế nào' => nêu thêm phần thủ tục, trình tự, lưu ý áp dụng (nếu có trong CONTEXT).
3) Giữ sát câu chữ pháp lý trong CONTEXT; không diễn giải suy đoán.
4) Nếu có ngoại lệ/giới hạn/phạm vi áp dụng trong điều khoản thì phải nêu đủ.
5) Kết thúc bằng 'Tóm lại:' với kết luận ngắn gọn, đúng với các ý đã liệt kê ở trên.
6) Không được kết thúc khi chưa liệt kê đủ các ý liên quan trong điều/khoản chính.
7) Không dùng cách ghi sai định dạng như 'Điều 12.0' hoặc 'Khoản 1.0'; ghi đúng 'Điều 12', 'khoản 1'.
8) Mỗi ý quan trọng phải có trích dẫn [n]. Nếu không đủ dữ liệu thì ghi: 'Không đủ dữ liệu trong CONTEXT'."""
        
        task_template_v2 = f"""{system_prompt_v2}

{answer_requirements_v2}

CONTEXT:
{formatted_context}

Câu hỏi: {question}

KHÔNG xuất ra phần suy nghĩ (<think>), CHỈ xuất ra câu trả lời cuối cùng theo đúng yêu cầu trên."""
        
        # === SELECT ACTIVE VERSION HERE ===
        system_prompt = system_prompt_v2
        task_template = task_template_v2
        
        # To use version 2, uncomment these lines and comment the lines above:
        # system_prompt = system_prompt_v2
        # task_template = task_template_v2

    response = llm.invoke(task_template)
    answer = response.content
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL)
    answer = re.sub(r"</?think>", "", answer)
    answer = re.sub(r"\*\*([^*]+)\*\*", r"\1", answer)
    answer = re.sub(r"\*([^*]+)\*", r"\1", answer)
    answer = re.sub(r"#{1,6}\s+", "", answer)
    answer = re.sub(r"\.{4,}", "...", answer)
    answer = answer.strip()

    return {
        "answer": answer,
        "contexts": contexts,
        "formatted_context": formatted_context,
        "retrieval_scores": retrieval_scores,
    }


# --- Metrics (from lab4) ---
def normalize_text(text: str) -> str:
    text = str(text).lower().replace("\n", " ").strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def cosine_similarity_score(pred: str, true: str, emb_model: DenseIndexer) -> float:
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


def load_processed_ids(jsonl_path: Path) -> set[int]:
    if not jsonl_path.exists():
        return set()
    done: set[int] = set()
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line)
                done.add(int(data["question_id"]))
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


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


Mode = Literal["faiss", "hybrid_ngram", "hybrid_pyvi"]


def build_retriever(
    mode: Mode,
    dense_indexer: DenseIndexer,
    embeddings_matrix: np.ndarray,
    chunks: list[Chunk],
) -> Any:
    if mode == "faiss":
        print(
            "[Retriever] mode=faiss — dense-only (E5 cosine similarity). "
            "No BM25; HybridSearcher not used."
        )
        return DenseRetrieverAdapter(dense_indexer, embeddings_matrix, chunks)
    if mode == "hybrid_ngram":
        print(
            "[Retriever] mode=hybrid_ngram — BM25Indexer + "
            "CharNGramTokenizer(n=3) (char n-grams + word splits), "
            "then HybridSearcher RRF with dense."
        )
        tok = CharNGramTokenizer(n=3)
        bm25 = BM25Indexer(tokenizer=tok.tokenize)
        bm25.build_index(chunks, show_progress=True)
        return create_retriever_adapter(HybridSearcher(dense_indexer, bm25), embeddings_matrix, chunks)
    if mode == "hybrid_pyvi":
        print(
            "[Retriever] mode=hybrid_pyvi — BM25Indexer + "
            "VietnameseWordTokenizer (pyvi word segmentation + decree patterns), "
            "then HybridSearcher RRF with dense."
        )
        tok = VietnameseWordTokenizer()
        bm25 = BM25Indexer(tokenizer=tok.tokenize)
        bm25.build_index(chunks, show_progress=True)
        return create_retriever_adapter(HybridSearcher(dense_indexer, bm25), embeddings_matrix, chunks)
    raise ValueError(mode)


def run_evaluation(
    mode: Mode,
    output_stem: str,
    indexes_dir: Path,
    questions_path: Path,
    llm_model: str = "Qwen/Qwen3-1.7B",
    max_new_tokens: int = 10000,
    top_k_retrieve: int = 5,
    max_context_tokens: int = 2048,
    max_rows: int | None = None,
    batch_size: int = 8,
    use_multi_gpu: bool = True,
) -> Path:
    script_dir = Path(__file__).resolve().parent
    results_dir = script_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / f"{output_stem}.jsonl"
    csv_path = results_dir / f"{output_stem}.csv"

    print("=" * 72)
    print(f"Evaluation run: {output_stem}  |  retrieval mode: {mode}")
    print(f"Indexes: {indexes_dir.resolve()}")
    print(f"Results: {(script_dir / 'results').resolve()}")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/6] Device: {device}")
    if torch.cuda.is_available():
        print(f"       GPU: {torch.cuda.get_device_name(0)}")

    print("[2/6] Loading chunks + dense embedding matrix …")
    chunks, embeddings_matrix = load_chunks_and_embeddings(indexes_dir)
    print(f"      Loaded {len(chunks)} chunks, embeddings shape {embeddings_matrix.shape}")

    embedder_batch_size = 64 if device == "cuda" else 16
    print(
        f"[3/6] Loading dense embedder intfloat/multilingual-e5-small "
        f"(embedder batch_size={embedder_batch_size}) …"
    )
    dense_indexer = DenseIndexer(
        model_name="intfloat/multilingual-e5-small",
        device=device,
        batch_size=embedder_batch_size,
    )

    print("[4/6] Building retriever …")
    retriever = build_retriever(mode, dense_indexer, embeddings_matrix, chunks)
    print("      Retriever ready.")

    if not questions_path.exists():
        raise FileNotFoundError(f"Questions file not found: {questions_path}")

    print(f"[5/6] Loading questions from {questions_path} …")
    df_q = pd.read_excel(questions_path)
    if max_rows is not None:
        df_q = df_q.head(max_rows)
    print(f"      Questions to evaluate: {len(df_q)}")

    processed = load_processed_ids(jsonl_path)
    if processed:
        print(f"      Resume: {len(processed)} question_ids already in {jsonl_path.name}")

    pending = [pos for pos in range(len(df_q)) if pos not in processed]
    if not pending:
        print("Nothing to do: all question_ids already present in JSONL.")
    else:
        print(f"      Will run {len(pending)} questions (skipped {len(df_q) - len(pending)} already done).")

    if pending:
        print(f"[6/6] Loading LLM {llm_model} …")
        llm = SmallLLM(
            llm_model,
            max_new_tokens=max_new_tokens,
            device=None,
            use_multi_gpu=use_multi_gpu,
        )
        n_gpus = torch.cuda.device_count()
        if n_gpus > 1:
            print(f"       LLM backend: transformers with DataParallel on {n_gpus} GPUs")
            print(f"       LLM batch size: {batch_size} questions/batch")
            print(
                f"       For optimal multi-GPU throughput, tune --batch-size "
                f"(current: {batch_size})"
            )
        else:
            print(f"       LLM backend: transformers, device: {llm.device}")
            if batch_size > 1:
                print(f"       Batch processing enabled with batch size: {batch_size}")
        print("--- Per-question progress (retrieve + metrics + generate) ---")
        
        # Process in batches for better throughput
        for batch_start in tqdm(
            range(0, len(pending), batch_size),
            desc=f"{output_stem} [batches]",
            unit="batch",
            dynamic_ncols=True,
        ):
            batch_indices = pending[batch_start : batch_start + batch_size]
            
            # Step 1: Retrieve contexts for all questions in batch
            batch_data = []
            for pos in batch_indices:
                row = df_q.iloc[pos]
                question = row["Câu Hỏi"]
                ground_truth = str(row["Trả lời"]).strip()
                
                try:
                    contexts = retriever.retrieve(question, top_k=top_k_retrieve, verbose=False)
                    formatted_context = build_context(
                        contexts,
                        max_tokens=max_context_tokens,
                        include_temporal=True,
                        include_sources=True,
                        rerank_by_score=True,
                        deduplicate=True,
                        dedup_threshold=0.85,
                        smart_truncation=True,
                        verbose=False,
                    )
                    batch_data.append({
                        "pos": pos,
                        "question": question,
                        "ground_truth": ground_truth,
                        "formatted_context": formatted_context,
                        "error": None,
                    })
                except Exception as e:
                    batch_data.append({
                        "pos": pos,
                        "question": question,
                        "ground_truth": ground_truth,
                        "formatted_context": None,
                        "error": e,
                    })
            
            # Step 2: Batch LLM generation (only for non-error items)
            valid_items = [item for item in batch_data if item["error"] is None]
            if valid_items:
                system_prompt = """Bạn là một chuyên gia tư vấn pháp luật Việt Nam. 
Nhiệm vụ của bạn là trả lời câu hỏi dựa trên các văn bản pháp luật được cung cấp với format chuyên nghiệp.

QUAN TRỌNG - Cấu trúc câu trả lời:
1. Bắt đầu bằng: "Căn cứ theo [Điều X Văn bản Y] quy định về [chủ đề]..."
2. Liệt kê các quy định chính với dấu gạch đầu dòng (-)
3. Trích dẫn chính xác điều, khoản, điểm, văn bản (nếu có)
4. Kết thúc bằng phần "Lưu ý:" về thời gian có hiệu lực (nếu văn bản có thông tin này)

Ví dụ format:
Căn cứ theo Điều 15 Thông tư 50/2024/TT-NHNN quy định về hệ thống giám sát như sau:
- [Quy định 1]
- [Quy định 2]

Lưu ý: [Thông tin về hiệu lực thi hành nếu có]

CHÚ Ý QUAN TRỌNG:
- CHỈ trả lời trực tiếp câu hỏi theo format đã hướng dẫn
- KHÔNG sử dụng markdown formatting (**, *, #, etc.) - CHỈ dùng text thuần
- KHÔNG dùng ký hiệu đặc biệt để làm nổi bật (bold, italic, heading)
- Sử dụng dấu gạch đầu dòng (-) đơn giản, không dùng số thứ tự trong ngoặc như (i), (ii)
- Hãy trả lời CHÍNH XÁC dựa trên văn bản pháp luật, KHÔNG bịa đặt hoặc suy diễn thông tin không có trong ngữ cảnh.
- Trả lời ĐẦY ĐỦ và CHI TIẾT, KHÔNG cắt ngắn câu trả lời."""
                
                prompts = []
                for item in valid_items:
                    task_template = f"""Dựa trên các văn bản pháp luật sau:

{item['formatted_context']}

Câu hỏi: {item['question']}

Hãy trả lời trực tiếp theo đúng format chuyên nghiệp đã hướng dẫn. 
KHÔNG xuất ra phần suy nghĩ (<think>), CHỈ xuất ra câu trả lời cuối cùng.
Trả lời ĐẦY ĐỦ và CHI TIẾT tất cả các quy định liên quan.
Nếu không tìm thấy thông tin trong văn bản pháp luật, hãy nói rõ: "Không tìm thấy quy định liên quan trong các văn bản được cung cấp."
"""
                    prompts.append(task_template)
                
                # Use the new batch_generate method
                answers = llm.batch_generate(prompts, system_prompt)
                
                # Assign answers back to valid items
                for item, answer in zip(valid_items, answers):
                    # Post-process answer
                    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL)
                    answer = re.sub(r"</?think>", "", answer)
                    answer = re.sub(r"\*\*([^*]+)\*\*", r"\1", answer)
                    answer = re.sub(r"\*([^*]+)\*", r"\1", answer)
                    answer = re.sub(r"#{1,6}\s+", "", answer)
                    answer = re.sub(r"\.{4,}", "...", answer)
                    item["answer"] = answer.strip()
            
            # Step 3: Compute metrics and save
            for item in batch_data:
                try:
                    if item["error"] is not None:
                        err_record = {
                            "question_id": item["pos"],
                            "question": item["question"],
                            "error": repr(item["error"]),
                            "timestamp": datetime.now().isoformat(),
                        }
                        append_jsonl(jsonl_path, err_record)
                    else:
                        metrics = {
                            "Cosine_Similarity": cosine_similarity_score(
                                item["answer"], item["ground_truth"], dense_indexer
                            ),
                            "Jaccard_Similarity": jaccard_similarity(item["answer"], item["ground_truth"]),
                            "Token_Overlap": token_overlap_score(item["answer"], item["ground_truth"]),
                            "BLEU_Score": bleu_score_simple(item["answer"], item["ground_truth"]),
                            "ROUGE_L": rouge_l_score(item["answer"], item["ground_truth"]),
                        }
                        record = {
                            "question_id": item["pos"],
                            "question": item["question"],
                            "answer": item["answer"],
                            "ground_truth": item["ground_truth"],
                            "metrics": metrics,
                            "timestamp": datetime.now().isoformat(),
                        }
                        append_jsonl(jsonl_path, record)
                except Exception as e:
                    err_record = {
                        "question_id": item["pos"],
                        "question": item.get("question", ""),
                        "error": repr(e),
                        "timestamp": datetime.now().isoformat(),
                    }
                    append_jsonl(jsonl_path, err_record)
                    print(f"Error on question {item['pos']}: {e}")
            
            if device == "cuda" and batch_start % 50 == 0:
                torch.cuda.empty_cache()
    else:
        print("[6/6] Skipping LLM (no pending questions); rebuilding CSV only.")

    # Merge with existing JSONL for full CSV
    if jsonl_path.exists():
        print("Rebuilding CSV from JSONL (rows with metrics only) …")
        all_rows = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "metrics" in data:
                        all_rows.append({"question_id": data["question_id"], **data["metrics"]})
                except json.JSONDecodeError:
                    continue
        pd.DataFrame(all_rows).sort_values("question_id").to_csv(csv_path, index=False)
        print(f"      CSV rows written: {len(all_rows)}")

    print(f"\nSaved:\n  {jsonl_path}\n  {csv_path}")
    if csv_path.exists():
        print_metrics_summary(pd.read_csv(csv_path))
    return csv_path
