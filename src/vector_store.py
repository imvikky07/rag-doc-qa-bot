"""
vector_store.py - FAISS-based vector store with local persistence.

FAISS is used for efficient similarity search.
Metadata (chunks) is stored alongside the index using pickle.
"""

import os
import pickle
from typing import List, Dict, Tuple
import numpy as np


INDEX_FILE = "faiss.index"
META_FILE = "faiss_meta.pkl"


def _get_paths(store_dir: str) -> Tuple[str, str]:
    os.makedirs(store_dir, exist_ok=True)
    return (
        os.path.join(store_dir, INDEX_FILE),
        os.path.join(store_dir, META_FILE),
    )


def build_index(embeddings: np.ndarray, chunks: List[Dict], store_dir: str) -> None:
    """
    Build a FAISS flat L2 index from embeddings and persist to disk.

    Args:
        embeddings: numpy array of shape (n, dim).
        chunks: List of chunk metadata dicts.
        store_dir: Directory to save the index and metadata.
    """
    import faiss

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product (cosine on normalized vectors)
    index.add(embeddings.astype("float32"))

    index_path, meta_path = _get_paths(store_dir)
    faiss.write_index(index, index_path)

    with open(meta_path, "wb") as f:
        pickle.dump(chunks, f)

    print(f"  Index saved: {index.ntotal} vectors in {store_dir}")


def load_index(store_dir: str):
    """Load FAISS index and metadata from disk."""
    import faiss

    index_path, meta_path = _get_paths(store_dir)

    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"No index found in '{store_dir}'. Run indexing first with: python main.py --index"
        )

    index = faiss.read_index(index_path)

    with open(meta_path, "rb") as f:
        chunks = pickle.load(f)

    return index, chunks


def index_exists(store_dir: str) -> bool:
    """Return True if a persisted index exists."""
    index_path, meta_path = _get_paths(store_dir)
    return os.path.exists(index_path) and os.path.exists(meta_path)
