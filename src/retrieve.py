"""
retrieve.py - Query-time retrieval from FAISS index.
"""

from typing import List, Dict, Tuple
import numpy as np


def retrieve(
    query_embedding: np.ndarray,
    index,
    chunks: List[Dict],
    top_k: int = 5,
) -> List[Dict]:
    """
    Retrieve the top-k most relevant chunks for a query embedding.

    Args:
        query_embedding: 1D numpy array for the query.
        index: Loaded FAISS index.
        chunks: List of chunk metadata dicts (aligned with index).
        top_k: Number of results to return.

    Returns:
        List of chunk dicts with an added 'score' key.
    """
    query_vec = query_embedding.reshape(1, -1).astype("float32")
    scores, indices = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = dict(chunks[idx])
        chunk["score"] = float(score)
        results.append(chunk)

    return results
