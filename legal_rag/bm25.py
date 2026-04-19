"""
BM25 lexical search with Vietnamese word tokenization.
"""

import os
import re
from concurrent.futures import ProcessPoolExecutor
from typing import List, Callable, Optional
from rank_bm25 import BM25Okapi
from .schema import Chunk


def _tokenize_text(args):
    """Helper for parallel tokenization (must be module-level for pickle)."""
    text, tokenizer = args
    return tokenizer(text)


class VietnameseWordTokenizer:
    """
    Vietnamese word tokenizer with proper segmentation and filtering.
    Uses pyvi for compound word recognition (e.g., 'cộng hoà' → 'cộng_hoà').
    Filters out meaningless tokens (special characters, newlines, punctuation).
    Preserves legal decree/article number patterns (e.g., '123/2024/NĐ-CP').
    """
    
    def __init__(self, lowercase: bool = True, keep_numbers: bool = True):
        """
        Args:
            lowercase: Lowercase tokens after segmentation
            keep_numbers: Keep numeric tokens (useful for decree/article numbers)
        """
        self.lowercase = lowercase
        self.keep_numbers = keep_numbers
        
        # Unicode pattern for English + Vietnamese characters (+ underscore for compound words)
        # Vietnamese range: \u00C0-\u1EF9 covers all Vietnamese diacritics
        self.valid_pattern = re.compile(r'^[a-zA-Z\u00C0-\u1EF9_]+$')
        
        # Pattern for pure numbers
        self.number_pattern = re.compile(r'^\d+$')
        
        # Pattern for legal decree/article numbers: 123/2024/NĐ-CP, 12/2023/TT-BTC, etc.
        # More flexible pattern to catch various formats
        self.decree_pattern = re.compile(r'\d+/\d+/[\w\u00C0-\u1EF9-]+', re.IGNORECASE)
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize Vietnamese text with word segmentation and filtering.
        
        Steps:
        1. Extract decree numbers (123/2024/NĐ-CP)
        2. Remove decree numbers from text
        3. Use pyvi to segment compound words (cộng hoà → cộng_hoà)
        4. Filter out meaningless tokens (special chars, pure punctuation)
        5. Lowercase for normalization
        6. Append decree numbers to final token list
        
        Returns:
            List of clean, meaningful tokens
        """
        try:
            from pyvi import ViTokenizer
            
            # Step 1: Extract decree numbers
            decree_numbers = []
            for match in self.decree_pattern.finditer(text):
                decree_num = match.group(0)
                if self.lowercase:
                    decree_numbers.append(decree_num.lower())
                else:
                    decree_numbers.append(decree_num)
            
            # Step 2: Remove decree numbers from text (replace with spaces)
            cleaned_text = self.decree_pattern.sub(' ', text)
            
            # Step 3: Vietnamese word segmentation on cleaned text
            segmented = ViTokenizer.tokenize(cleaned_text)
            tokens = segmented.split()
            
            # Step 4: Filter tokens (Vietnamese/English words and numbers)
            filtered_tokens = []
            for token in tokens:
                if self.valid_pattern.match(token):
                    filtered_tokens.append(token)
                elif self.keep_numbers and self.number_pattern.match(token):
                    filtered_tokens.append(token)
            
            # Step 5: Lowercase regular tokens
            if self.lowercase:
                filtered_tokens = [t.lower() for t in filtered_tokens]
            
            # Step 6: Append decree numbers (already lowercased if needed)
            filtered_tokens.extend(decree_numbers)
            
            return filtered_tokens
            
        except ImportError:
            print("WARNING: pyvi not installed. Run: uv add pyvi")
            print("Falling back to simple word split (not recommended).")
            tokens = text.split()
            # Apply basic filtering even without pyvi
            filtered_tokens = []
            for token in tokens:
                # Keep decree patterns
                if self.decree_pattern.match(token):
                    filtered_tokens.append(token.lower() if self.lowercase else token)
                elif self.valid_pattern.match(token):
                    filtered_tokens.append(token.lower() if self.lowercase else token)
                elif self.keep_numbers and self.number_pattern.match(token):
                    filtered_tokens.append(token)
            return filtered_tokens


class CharNGramTokenizer:
    """
    Character n-gram tokenizer for Vietnamese BM25.
    Practical middle ground per the plan - no external NLP deps.
    """
    
    def __init__(self, n: int = 3, lowercase: bool = True):
        """
        Args:
            n: N-gram size (3-5 recommended)
            lowercase: Lowercase text before tokenization
        """
        self.n = n
        self.lowercase = lowercase
    
    def tokenize(self, text: str) -> List[str]:
        """Generate character n-grams from text."""
        if self.lowercase:
            text = text.lower()
        
        # Also include whitespace-split tokens for exact matches
        word_tokens = text.split()
        
        # Generate character n-grams
        ngrams = []
        clean_text = ''.join(text.split())  # Remove whitespace for n-grams
        for i in range(len(clean_text) - self.n + 1):
            ngrams.append(clean_text[i:i+self.n])
        
        # Combine both for hybrid lexical matching
        return word_tokens + ngrams


class BM25Indexer:
    """
    BM25 lexical search index.
    Complements dense search for exact matches (decree numbers, citations).
    Now uses Vietnamese word tokenization by default for better semantic matching.
    """
    
    def __init__(
        self,
        tokenizer: Optional[Callable[[str], List[str]]] = None,
        ngram_size: int = 3
    ):
        """
        Args:
            tokenizer: Custom tokenizer function, or None for default VietnameseWordTokenizer
            ngram_size: N-gram size if using CharNGramTokenizer (deprecated, for backward compatibility)
        """
        if tokenizer is None:
            # Use Vietnamese word tokenizer by default
            tokenizer = VietnameseWordTokenizer().tokenize
        
        self.tokenizer = tokenizer
        self.bm25 = None
        self.chunks = None
        self.tokenized_corpus = None
    
    def build_index(self, chunks: List[Chunk], show_progress: bool = False, num_workers: Optional[int] = None):
        """
        Build BM25 index from chunks.
        Uses raw_text (without passage: prefix) for lexical matching.

        Args:
            chunks: Chunks to index.
            show_progress: If True, show a tqdm bar while tokenizing each chunk.
            num_workers: Number of parallel workers for tokenization.
                        None = auto (cpu_count - 1), 1 = sequential, >1 = parallel.
        """
        print(f"Building BM25 index for {len(chunks)} chunks...")

        self.chunks = chunks

        # Tokenize corpus - use raw_text + context_prefix for better matching
        corpus_texts = [f"{chunk.context_prefix}{chunk.raw_text}" for chunk in chunks]
        
        # Determine workers
        if num_workers is None:
            num_workers = max(1, os.cpu_count() - 1)//2 if os.cpu_count() else 1
        
        # Parallel tokenization for speed
        if num_workers > 1 and len(corpus_texts) > 100:
            print(f"      Using {num_workers} workers for parallel tokenization...")
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                tasks = [(text, self.tokenizer) for text in corpus_texts]
                if show_progress:
                    from tqdm import tqdm
                    self.tokenized_corpus = list(tqdm(
                        executor.map(_tokenize_text, tasks, chunksize=max(1, len(corpus_texts) // (num_workers * 4))),
                        total=len(corpus_texts),
                        desc="BM25 tokenize corpus",
                        unit="chunk",
                    ))
                else:
                    self.tokenized_corpus = list(executor.map(_tokenize_text, tasks, chunksize=max(1, len(corpus_texts) // (num_workers * 4))))
        else:
            # Sequential fallback (small corpus or single worker)
            if show_progress:
                from tqdm import tqdm
                self.tokenized_corpus = [
                    self.tokenizer(text)
                    for text in tqdm(
                        corpus_texts,
                        desc="BM25 tokenize corpus",
                        unit="chunk",
                    )
                ]
            else:
                self.tokenized_corpus = [self.tokenizer(text) for text in corpus_texts]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print("BM25 index built.")
    
    def search(
        self,
        query: str,
        top_k: int = 10
    ) -> List[tuple[Chunk, float]]:
        """
        BM25 search.
        
        Args:
            query: User question (no prefix needed for BM25)
            top_k: Number of results
            
        Returns:
            List of (chunk, score) sorted by BM25 score descending
        """
        if self.bm25 is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        tokenized_query = self.tokenizer(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = [(self.chunks[idx], float(scores[idx])) for idx in top_indices]
        
        return results
