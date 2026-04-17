"""
embed.py - Embedding module with automatic offline fallback.

Primary:  sentence-transformers all-MiniLM-L6-v2 (semantic, 384-dim)
Fallback: TF-IDF via scikit-learn (fully offline, no downloads)

The fallback activates automatically when the model cannot be downloaded
(e.g. no internet access or HuggingFace is blocked). Once the primary
model is downloaded once, it is cached locally and no network access is
needed for subsequent runs.

To force the model to download from a mirror, set in .env:
  HF_ENDPOINT=https://hf-mirror.com
"""

import os
import pickle
from typing import List
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
STORE_DIR = os.getenv("STORE_DIR", "vector_store")
TFIDF_CACHE_FILE = "tfidf_vectorizer.pkl"

_st_model = None
_tfidf_model = None
_mode = None


def _try_load_st_model():
    global _st_model
    if _st_model is not None:
        return _st_model
    try:
        from sentence_transformers import SentenceTransformer
        # print(f"  Loading embedding model: {MODEL_NAME}")
        _st_model = SentenceTransformer(MODEL_NAME)
        return _st_model
    except Exception as e:
        # print(f"  sentence-transformers unavailable ({type(e).__name__}). Using TF-IDF fallback.")
        return None


def _get_mode():
    global _mode
    if _mode is not None:
        return _mode
    if _try_load_st_model() is not None:
        _mode = "sentence_transformers"
        # print("  Embedding mode: sentence-transformers (semantic)")
    else:
        _mode = "tfidf"
        # print("  Embedding mode: TF-IDF (offline, no download required)")
    return _mode


def _tfidf_cache_path():
    return os.path.join(os.getenv("STORE_DIR", "vector_store"), TFIDF_CACHE_FILE)


def _tfidf_fit(texts: List[str]):
    global _tfidf_model
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(
        max_features=8192,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
    )
    vectorizer.fit(texts)
    _tfidf_model = vectorizer
    cache_path = _tfidf_cache_path()
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(vectorizer, f)
    return vectorizer


def _tfidf_load():
    global _tfidf_model
    if _tfidf_model is not None:
        return _tfidf_model
    cache_path = _tfidf_cache_path()
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            _tfidf_model = pickle.load(f)
        return _tfidf_model
    return None


def _tfidf_encode(vectorizer, texts: List[str]) -> np.ndarray:
    X = vectorizer.transform(texts)
    X_dense = np.asarray(X.todense(), dtype="float32")
    norms = np.linalg.norm(X_dense, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X_dense / norms


def embed_chunks(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Embed a list of texts for indexing.
    In TF-IDF mode, fits the vectorizer on this corpus.
    Returns float32 ndarray of shape (len(texts), dim).
    """
    mode = _get_mode()
    if mode == "sentence_transformers":
        return _st_model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

    # print(f"  Fitting TF-IDF vectorizer on {len(texts)} texts...")
    vectorizer = _tfidf_fit(texts)
    return _tfidf_encode(vectorizer, texts)


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query. Returns float32 1D array.
    In TF-IDF mode, loads the vectorizer fitted during indexing.
    """
    mode = _get_mode()
    if mode == "sentence_transformers":
        return _st_model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")[0]

    vectorizer = _tfidf_load()
    if vectorizer is None:
        raise RuntimeError(
            "TF-IDF vectorizer not found. Run indexing first:\n"
            "  python main.py --index"
        )
    return _tfidf_encode(vectorizer, [query])[0]
