"""
Data schema for legal document chunks and index records.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from pathlib import Path


@dataclass
class Chunk:
    """
    A single retrieval unit (chunk) from the legal corpus.
    
    Follows Tier A-C from the plan:
    - Tier A: one chunk per file (header/body/addons)
    - Tier B: sub-chunks for long bodies
    - Tier C: deterministic context prefix included
    """
    chunk_id: str  # Unique identifier: {doc_stem}_{section}_{sub_idx}
    doc_stem: str  # e.g. "99_2023_QH15"
    section: str   # "header", "body", "addons", or "table"
    source_path: str  # Relative path from Dataset/export_final/
    
    # Content
    raw_text: str  # Original text without prefix
    context_prefix: str  # Deterministic header e.g. "Văn bản: 99_2023_QH15 | Phần: body"
    text_for_embedding: str  # Full text with passage: prefix
    
    # Metadata
    sub_chunk_idx: int = 0  # 0 if not sub-chunked
    token_count: Optional[int] = None
    
    # For tables
    table_id: Optional[int] = None
    table_type: Optional[str] = None  # "vertical" or "horizontal"
    parent_doc_stem: Optional[str] = None  # For tables linking back
    line_range: Optional[List[int]] = None  # [start, end]
    json_path: Optional[str] = None  # Path to original JSON for tables
    
    # For sub-chunks
    dieu_id: Optional[str] = None  # e.g. "Điều 5" if detected
    
    def __post_init__(self):
        """Build text_for_embedding with passage: prefix."""
        if not self.text_for_embedding:
            self.text_for_embedding = f"passage: {self.context_prefix}{self.raw_text}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            'chunk_id': self.chunk_id,
            'doc_stem': self.doc_stem,
            'section': self.section,
            'source_path': self.source_path,
            'raw_text': self.raw_text,
            'context_prefix': self.context_prefix,
            'text_for_embedding': self.text_for_embedding,
            'sub_chunk_idx': self.sub_chunk_idx,
            'token_count': self.token_count,
            'table_id': self.table_id,
            'table_type': self.table_type,
            'parent_doc_stem': self.parent_doc_stem,
            'line_range': self.line_range,
            'json_path': self.json_path,
            'dieu_id': self.dieu_id,
        }


@dataclass
class IndexedChunk:
    """A chunk with its dense embedding and BM25 index position."""
    chunk: Chunk
    embedding: Optional[Any] = None  # numpy array (384-dim for e5-small)
    bm25_idx: Optional[int] = None  # Position in BM25 corpus


@dataclass
class SearchResult:
    """A single search result with score and source chunk."""
    chunk: Chunk
    score: float
    rank: int
    retrieval_method: str  # "dense", "bm25", or "hybrid"
    
    def __repr__(self):
        return f"SearchResult(rank={self.rank}, score={self.score:.4f}, doc={self.chunk.doc_stem}, section={self.chunk.section})"
