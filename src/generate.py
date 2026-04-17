"""
generate.py - Answer generation using Ollama (local LLM).

Strictly answers only from retrieved context.
Falls back to "Answer not found in documents." when context is insufficient.
"""

import json
import os
import urllib.request
import urllib.error
from typing import List, Dict

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "180"))

NOT_FOUND_MSG = "Answer not found in documents."

SYSTEM_PROMPT = (
    "You are a document Q&A assistant. Answer ONLY using the provided context.\n"
    "Rules:\n"
    "- Give a clean, direct answer in 2-4 sentences.\n"
    "- Do NOT include source labels like [Source 1] in your answer.\n"
    "- Do NOT repeat the question.\n"
    "- If the answer is not in the context, respond with exactly: "
    "Answer not found in documents.\n"
    "- Do not use your training knowledge."
)


def _build_prompt(question: str, chunks: List[Dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        label = c.get("section", f"page {c['page']}")
        parts.append(f"[Source {i}: {c['filename']}, {label}]\n{c['text']}")
    context = "\n\n".join(parts)
    return f"Context:\n{context}\n\nQuestion: {question}"


def _check_ollama_running():
    """Raise a helpful error if Ollama is not reachable."""
    try:
        urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
    except urllib.error.URLError as e:
        raise ConnectionError(
            f"Cannot reach Ollama at {OLLAMA_BASE_URL}.\n"
            "Fix: make sure Ollama is running:\n"
            "  1. Install Ollama from https://ollama.com\n"
            "  2. Run: ollama serve\n"
            f"  3. Pull the model: ollama pull {OLLAMA_MODEL}\n"
            f"  Original error: {e}"
        )


def _list_local_models() -> List[str]:
    """Return model names that are already pulled locally."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE_URL}/api/tags", timeout=5) as r:
            data = json.loads(r.read())
            return [m["name"].split(":")[0] for m in data.get("models", [])]
    except Exception:
        return []


def generate_answer(question: str, context_chunks: List[Dict]) -> Dict:
    """
    Generate an answer from context chunks using a local Ollama LLM.

    Returns:
        Dict with keys: answer (str), citations (list of dicts).
    """
    if not context_chunks:
        return {"answer": NOT_FOUND_MSG, "citations": []}

    _check_ollama_running()

    model = OLLAMA_MODEL
    local_models = _list_local_models()
    if local_models and model not in local_models:
        # Try to use whatever is available
        alt = local_models[0]
        print(f"  Warning: model '{model}' not found locally. Using '{alt}' instead.")
        print(f"  To use {model}, run: ollama pull {model}")
        model = alt

    prompt = _build_prompt(question, context_chunks)

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 512,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            answer = result.get("response", "").strip()
    except urllib.error.URLError as e:
        if "timed out" in str(e).lower():
            raise TimeoutError(
                f"Ollama timed out after {OLLAMA_TIMEOUT}s.\n"
                f"The model '{model}' may be loading or too large for your hardware.\n"
                f"Try a smaller model: ollama pull phi3\n"
                f"Then set OLLAMA_MODEL=phi3 in .env"
            )
        raise ConnectionError(f"Ollama request failed: {e}")

    citations = [
        {
            "filename": c["filename"],
            "page": c["page"],
            "chunk_index": c.get("chunk_index", 0),
            "score": round(c.get("score", 0.0), 4),
        }
        for c in context_chunks
    ]

    return {"answer": answer, "citations": citations}
