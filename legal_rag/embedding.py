"""
Embedding and dense indexing with multilingual-e5-small.
GPU-friendly for notebook usage.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Optional
from tqdm import tqdm
from .schema import Chunk, IndexedChunk


class DenseIndexer:
    """
    Dense vector indexing using multilingual-e5-small.
    Implements E5 prefix rules and normalization from the plan.
    """
    
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: Optional[str] = None,
        batch_size: int = 32
    ):
        """
        Args:
            model_name: HuggingFace model ID (default: multilingual-e5-small)
            device: "cuda", "cpu", or None for auto
            batch_size: Batch size for encoding
        """
        print(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = 512  # E5-small max
        self.batch_size = batch_size
        self.dim = 384  # multilingual-e5-small embedding dimension
        
        print(f"Model loaded on device: {self.model.device}")
        print(f"Embedding dimension: {self.dim}")
    
    def embed_chunks(
        self,
        chunks: List[Chunk],
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Embed chunks with passage: prefix and L2 normalization.
        
        Args:
            chunks: List of Chunk objects (text_for_embedding already has passage: prefix)
            show_progress: Show tqdm progress bar
            
        Returns:
            Normalized embeddings array (N, 384)
        """
        texts = [chunk.text_for_embedding for chunk in chunks]
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2 normalize for cosine similarity
            convert_to_numpy=True
        )
        
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a search query with query: prefix.
        
        Args:
            query: User question (without prefix)
            
        Returns:
            Normalized embedding vector (384,)
        """
        # Add query: prefix per E5 spec
        query_text = f"query: {query}"
        
        embedding = self.model.encode(
            [query_text],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        
        return embedding[0]
    
    def build_index(
        self,
        chunks: List[Chunk],
        show_progress: bool = True
    ) -> tuple[List[IndexedChunk], np.ndarray]:
        """
        Build dense index from chunks.
        
        Returns:
            (indexed_chunks, embeddings_matrix)
        """
        print(f"Embedding {len(chunks)} chunks...")
        embeddings = self.embed_chunks(chunks, show_progress=show_progress)
        
        indexed_chunks = [
            IndexedChunk(chunk=chunk, embedding=emb)
            for chunk, emb in zip(chunks, embeddings)
        ]
        
        return indexed_chunks, embeddings
    
    def search(
        self,
        query: str,
        embeddings_matrix: np.ndarray,
        chunks: List[Chunk],
        top_k: int = 10
    ) -> List[tuple[Chunk, float]]:
        """
        Dense search with cosine similarity.
        
        Args:
            query: User question
            embeddings_matrix: Pre-computed chunk embeddings (N, 384)
            chunks: Corresponding chunks
            top_k: Number of results
            
        Returns:
            List of (chunk, score) sorted by score descending
        """
        query_emb = self.embed_query(query)
        
        # Cosine similarity (already normalized, so just dot product)
        scores = embeddings_matrix @ query_emb
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = [(chunks[idx], float(scores[idx])) for idx in top_indices]
        
        return results
