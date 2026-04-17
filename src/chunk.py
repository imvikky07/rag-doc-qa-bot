"""
chunk.py - Fixed-size chunking with overlap.

Strategy: Fixed-size character chunking with overlap.
Rationale: Simple, predictable, and works well across all document types.
Overlap ensures context is not lost at chunk boundaries.
"""

from typing import List, Dict


def chunk_pages(
    pages: List[Dict],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Dict]:
    """
    Split page-level dicts into fixed-size chunks with overlap.

    Args:
        pages: List of {text, page, filename} dicts from ingest.
        chunk_size: Target character count per chunk.
        chunk_overlap: Number of overlapping characters between chunks.

    Returns:
        List of chunk dicts with keys: text, filename, page, chunk_index.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks = []
    chunk_index = 0

    for page in pages:
        text = page["text"].strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "filename": page["filename"],
                    "page": page["page"],
                    "chunk_index": chunk_index,
                    "section": f"page {page['page']}, chunk {chunk_index}",
                })
                chunk_index += 1

            if end >= len(text):
                break
            start = end - chunk_overlap

    print(f"  Total chunks created: {len(chunks)}")
    return chunks
