"""
Chunking logic for Vietnamese legal documents.
Implements Tier A (file-level) and Tier B (structure-aware splitting).
"""

import re
from pathlib import Path
from typing import List, Tuple, Optional
from tqdm import tqdm
from .schema import Chunk


class LegalChunker:
    """
    Chunks legal documents following the plan's tiered approach.
    
    - Tier A: One chunk per file (default)
    - Tier B: Split long files on structural boundaries
    - Tier C: Add deterministic context headers
    """
    
    def __init__(self, max_tokens: int = 450, overlap_tokens: int = 60, show_progress: bool = False):
        """
        Args:
            max_tokens: Split threshold (leave room for prefix in 512 limit)
            overlap_tokens: Token overlap between sub-chunks
            show_progress: Show progress bar for structural splitting (auto-deletes when done)
        """
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.show_progress = show_progress
        
        # Vietnamese legal structure patterns
        self.major_patterns = [
            re.compile(r'^CHƯƠNG\s+[IVXLCDM\d]+', re.IGNORECASE),  # CHƯƠNG I, CHƯƠNG 1
            re.compile(r'^Mục\s+\d+', re.IGNORECASE),  # Mục 1
            re.compile(r'^Điều\s+\d+', re.IGNORECASE),  # Điều 5
        ]
        
        self.minor_patterns = [
            re.compile(r'^Khoản\s+\d+', re.IGNORECASE),  # Khoản 1
            re.compile(r'^Điểm\s+[a-z]\)', re.IGNORECASE),  # Điểm a)
            re.compile(r'^\d+\.'),  # 1.
            re.compile(r'^[a-z]\)'),  # a)
        ]
    
    def estimate_tokens(self, text: str) -> int:
        """
        Rough token estimate for Vietnamese text.
        Conservative: ~0.7 tokens per character for multilingual models.
        """
        return int(len(text) * 0.7)
    
    def extract_dieu_id(self, text: str) -> Optional[str]:
        """Extract Điều number if present at the start of text."""
        match = re.match(r'(Điều\s+\d+)', text, re.IGNORECASE)
        return match.group(1) if match else None
    
    def build_context_prefix(self, doc_stem: str, section: str, dieu_id: Optional[str] = None) -> str:
        """
        Build Tier C deterministic context header.
        Format: "Văn bản: {stem} | Phần: {section} | Điều X —"
        """
        prefix = f"Văn bản: {doc_stem} | Phần: {section}"
        if dieu_id:
            prefix += f" | {dieu_id}"
        return prefix + " — "
    
    def split_on_structure(self, text: str, use_minor: bool = False) -> List[Tuple[str, Optional[str]]]:
        """
        Split text on structural boundaries (hierarchical).
        
        Args:
            text: Text to split
            use_minor: If True, also split on minor patterns (Khoản, Điểm)
        
        Returns:
            List of (chunk_text, dieu_id_if_found).
        """
        lines = text.split('\n')
        chunks = []
        current_chunk = []
        current_dieu = None
        
        # Choose patterns based on granularity
        patterns = self.major_patterns + (self.minor_patterns if use_minor else [])
        
        for line in lines:
            # Check for structural boundary
            is_boundary = any(p.match(line) for p in patterns)
            
            if is_boundary and current_chunk:
                # Save previous chunk
                chunk_text = '\n'.join(current_chunk)
                chunks.append((chunk_text, current_dieu))
                current_chunk = [line]
                # Update dieu_id if this is a Điều boundary
                if any(p.match(line) for p in self.major_patterns):
                    current_dieu = self.extract_dieu_id(line)
            else:
                current_chunk.append(line)
                if not current_dieu:
                    current_dieu = self.extract_dieu_id(line)
        
        # Last chunk
        if current_chunk:
            chunks.append(('\n'.join(current_chunk), current_dieu))
        
        return chunks if chunks else [(text, None)]
    
    def add_overlap(self, chunks: List[str]) -> List[str]:
        """Add overlapping context between chunks."""
        if len(chunks) <= 1:
            return chunks
        
        overlapped = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped.append(chunk)
            else:
                # Take last ~overlap_tokens from previous chunk
                prev_lines = chunks[i-1].split('\n')
                # Estimate: take last 1-3 sentences
                overlap_text = '\n'.join(prev_lines[-2:]) if len(prev_lines) > 1 else prev_lines[-1]
                overlapped.append(overlap_text + '\n' + chunk)
        
        return overlapped
    
    def chunk_file(
        self,
        doc_stem: str,
        section: str,
        file_path: Path,
        corpus_root: Path
    ) -> List[Chunk]:
        """
        Main chunking function: Tier A → Tier B → Tier C.
        
        Args:
            doc_stem: Document identifier (e.g. "99_2023_QH15")
            section: "header", "body", or "addons"
            file_path: Absolute path to file
            corpus_root: Path to Dataset/export_final/ for relative paths
            
        Returns:
            List of Chunk objects ready for indexing
        """
        text = file_path.read_text(encoding='utf-8')
        relative_path = str(file_path.relative_to(corpus_root))
        
        # Tier A: try one chunk first
        token_count = self.estimate_tokens(text)
        
        if token_count <= self.max_tokens:
            # Fits in one chunk
            context_prefix = self.build_context_prefix(doc_stem, section)
            chunk = Chunk(
                chunk_id=f"{doc_stem}_{section}_0",
                doc_stem=doc_stem,
                section=section,
                source_path=relative_path,
                raw_text=text,
                context_prefix=context_prefix,
                text_for_embedding="",  # Will be built in __post_init__
                sub_chunk_idx=0,
                token_count=token_count,
            )
            return [chunk]
        
        # Tier B: split on structure (hierarchical approach)
        # First try: split on major boundaries (CHƯƠNG, Mục, Điều)
        structural_chunks = self.split_on_structure(text, use_minor=False)
        
        # Check if chunks are still too long
        final_chunks = []
        chunk_iter = tqdm(
            structural_chunks, 
            desc=f"Splitting {doc_stem}_{section}",
            leave=False,
            disable=not self.show_progress
        )
        
        for chunk_text, dieu_id in chunk_iter:
            if self.estimate_tokens(chunk_text) > self.max_tokens:
                # Still too long: try splitting on minor boundaries (Khoản, Điểm)
                sub_chunks = self.split_on_structure(chunk_text, use_minor=True)
                
                # If still too long after minor split, use line-based split
                for sub_text, sub_dieu in sub_chunks:
                    if self.estimate_tokens(sub_text) > self.max_tokens:
                        # Last resort: split by line count
                        lines = sub_text.split('\n')
                        mid = len(lines) // 2
                        final_chunks.extend([
                            ('\n'.join(lines[:mid]), dieu_id or sub_dieu),
                            ('\n'.join(lines[mid:]), dieu_id or sub_dieu)
                        ])
                    else:
                        final_chunks.append((sub_text, dieu_id or sub_dieu))
            else:
                final_chunks.append((chunk_text, dieu_id))
        
        # Add overlap
        texts_only = [c[0] for c in final_chunks]
        overlapped_texts = self.add_overlap(texts_only)
        
        # Build Chunk objects with Tier C context
        result = []
        chunk_build_iter = tqdm(
            enumerate(zip(overlapped_texts, [c[1] for c in final_chunks])),
            desc=f"Building chunks for {doc_stem}_{section}",
            total=len(overlapped_texts),
            leave=False,  # Auto-delete when done
            disable=not self.show_progress
        )
        
        for idx, (text_chunk, dieu_id) in chunk_build_iter:
            context_prefix = self.build_context_prefix(doc_stem, section, dieu_id)
            chunk = Chunk(
                chunk_id=f"{doc_stem}_{section}_{idx}",
                doc_stem=doc_stem,
                section=section,
                source_path=relative_path,
                raw_text=text_chunk,
                context_prefix=context_prefix,
                text_for_embedding="",
                sub_chunk_idx=idx,
                token_count=self.estimate_tokens(text_chunk),
                dieu_id=dieu_id,
            )
            result.append(chunk)
        
        return result
