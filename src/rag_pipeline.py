"""
rag_pipeline.py - End-to-end RAG pipeline orchestration.

Two entry points:
  - run_indexing(): Ingest -> chunk -> embed -> store
  - run_query():   Embed query -> retrieve -> generate
"""

import os
from typing import Dict

from src.ingest import ingest_documents
from src.chunk import chunk_pages
from src.embed import embed_chunks, embed_query
from src.vector_store import build_index, load_index, index_exists
from src.retrieve import retrieve
from src.generate import generate_answer

DATA_DIR = os.getenv("DATA_DIR", "data")
STORE_DIR = os.getenv("STORE_DIR", "vector_store")
TOP_K = int(os.getenv("TOP_K", "5"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


def run_indexing() -> None:
    """Full indexing pipeline: ingest -> chunk -> embed -> persist."""
    print("\n[1/4] Ingesting documents...")
    pages = ingest_documents(DATA_DIR)

    print("\n[2/4] Chunking pages...")
    chunks = chunk_pages(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    print("\n[3/4] Generating embeddings (batch)...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_chunks(texts)
    print(f"  Embedding shape: {embeddings.shape}")

    print("\n[4/4] Building and saving FAISS index...")
    build_index(embeddings, chunks, STORE_DIR)

    print("\nIndexing complete.")


def run_query(question: str) -> Dict:
    """
    Query pipeline: embed query -> retrieve chunks -> generate answer.

    Returns:
        Dict with keys: answer, citations, retrieved_chunks.
    """
    if not index_exists(STORE_DIR):
        raise RuntimeError(
            f"No index found in '{STORE_DIR}'. Run indexing first:\n"
            "  python main.py --index"
        )

    index, chunks = load_index(STORE_DIR)
    query_emb = embed_query(question)
    retrieved = retrieve(query_emb, index, chunks, top_k=TOP_K)
    result = generate_answer(question, retrieved)
    result["retrieved_chunks"] = retrieved
    return result
