"""
ingest.py - Document ingestion module
Supports PDF, TXT, and DOCX formats.
"""

import os
from pathlib import Path
from typing import List, Dict


def load_pdf(filepath: str) -> List[Dict]:
    """Extract text from PDF, page by page."""
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("pdfplumber is required: pip install pdfplumber")

    pages = []
    with pdfplumber.open(filepath) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append({
                    "text": text,
                    "page": i + 1,
                    "filename": Path(filepath).name,
                })
    return pages


def load_txt(filepath: str) -> List[Dict]:
    """Load plain text file, split into sections as logical pages."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    if not text:
        return []

    # Split on double newlines to create logical page sections
    sections = [s.strip() for s in text.split("\n\n") if s.strip()]

    # Group every 3 sections into one "page" to avoid too many tiny pages
    pages = []
    group_size = 3
    for i in range(0, len(sections), group_size):
        group = "\n\n".join(sections[i:i + group_size])
        pages.append({
            "text": group,
            "page": (i // group_size) + 1,
            "filename": Path(filepath).name,
        })
    return pages

def load_docx(filepath: str) -> List[Dict]:
    """Extract text from DOCX paragraph by paragraph, grouped as sections."""
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx is required: pip install python-docx")

    doc = Document(filepath)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if not full_text:
        return []
    return [{
        "text": full_text,
        "page": 1,
        "filename": Path(filepath).name,
    }]


def ingest_documents(data_dir: str) -> List[Dict]:
    """
    Load all supported documents from data_dir.
    Returns a list of page-level dicts with keys: text, page, filename.
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    loaders = {
        ".pdf": load_pdf,
        ".txt": load_txt,
        ".docx": load_docx,
    }

    all_pages = []
    files_found = sorted(data_path.iterdir())

    for filepath in files_found:
        ext = filepath.suffix.lower()
        if ext not in loaders:
            continue
        loader = loaders[ext]
        pages = loader(str(filepath))
        all_pages.extend(pages)
        print(f"  Loaded: {filepath.name} ({len(pages)} page(s))")

    if not all_pages:
        raise ValueError(f"No supported documents found in {data_dir}")

    print(f"  Total pages loaded: {len(all_pages)}")
    return all_pages
