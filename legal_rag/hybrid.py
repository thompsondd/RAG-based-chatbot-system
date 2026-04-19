"""
Hybrid search with Reciprocal Rank Fusion (RRF).
Combines dense (E5) and lexical (BM25) retrieval.
"""

from typing import List, Dict, Set
from .schema import Chunk, SearchResult


def reciprocal_rank_fusion(
    dense_results: List[tuple[Chunk, float]],
    bm25_results: List[tuple[Chunk, float]],
    k: int = 60,
    top_k: int = 10
) -> List[SearchResult]:
    """
    Fuse dense and BM25 results using Reciprocal Rank Fusion.
    
    RRF score = sum(1 / (k + rank)) for each retrieval method.
    
    Args:
        dense_results: List of (chunk, score) from dense search
        bm25_results: List of (chunk, score) from BM25 search
        k: RRF constant (typically 60)
        top_k: Number of final results
        
    Returns:
        Fused and re-ranked SearchResult list
    """
    # Build rank maps
    dense_ranks = {chunk.chunk_id: rank for rank, (chunk, _) in enumerate(dense_results, start=1)}
    bm25_ranks = {chunk.chunk_id: rank for rank, (chunk, _) in enumerate(bm25_results, start=1)}
    
    # Collect all unique chunks
    all_chunk_ids: Set[str] = set(dense_ranks.keys()) | set(bm25_ranks.keys())
    
    # Build chunk lookup
    chunk_map: Dict[str, Chunk] = {}
    for chunk, _ in dense_results:
        chunk_map[chunk.chunk_id] = chunk
    for chunk, _ in bm25_results:
        chunk_map[chunk.chunk_id] = chunk
    
    # Compute RRF scores
    rrf_scores = {}
    for chunk_id in all_chunk_ids:
        score = 0.0
        if chunk_id in dense_ranks:
            score += 1.0 / (k + dense_ranks[chunk_id])
        if chunk_id in bm25_ranks:
            score += 1.0 / (k + bm25_ranks[chunk_id])
        rrf_scores[chunk_id] = score
    
    # Sort by RRF score
    sorted_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    
    # Build SearchResult objects
    results = [
        SearchResult(
            chunk=chunk_map[chunk_id],
            score=score,
            rank=rank,
            retrieval_method="hybrid"
        )
        for rank, (chunk_id, score) in enumerate(sorted_ids, start=1)
    ]
    
    return results


class HybridSearcher:
    """
    Combines dense and BM25 search with RRF fusion.
    """
    
    def __init__(self, dense_indexer, bm25_indexer):
        """
        Args:
            dense_indexer: DenseIndexer instance
            bm25_indexer: BM25Indexer instance
        """
        self.dense_indexer = dense_indexer
        self.bm25_indexer = bm25_indexer
    
    def search(
        self,
        query: str,
        embeddings_matrix,
        chunks: List[Chunk],
        top_k: int = 10,
        rrf_k: int = 60,
        dense_top_k: int = 100,
        bm25_top_k: int = 100
    ) -> List[SearchResult]:
        """
        Hybrid search: dense + BM25 with RRF fusion.
        
        Args:
            query: User question
            embeddings_matrix: Dense embeddings
            chunks: All chunks
            top_k: Final number of results
            rrf_k: RRF constant
            dense_top_k: Retrieve this many from dense search
            bm25_top_k: Retrieve this many from BM25 search
            
        Returns:
            Fused SearchResult list
        """
        # Get dense results
        dense_results = self.dense_indexer.search(
            query, embeddings_matrix, chunks, top_k=dense_top_k
        )
        
        # Get BM25 results
        bm25_results = self.bm25_indexer.search(query, top_k=bm25_top_k)
        
        # Fuse with RRF
        fused_results = reciprocal_rank_fusion(
            dense_results, bm25_results, k=rrf_k, top_k=top_k
        )
        
        return fused_results
