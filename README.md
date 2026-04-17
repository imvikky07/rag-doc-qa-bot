# RAG Document Q&A Bot

A fully local Retrieval-Augmented Generation (RAG) pipeline that lets you ask natural language questions against a collection of documents and receive accurate, grounded answers with source citations. No paid APIs. No internet required after setup.

---

## Important: Python Version

This project requires Python 3.11 exactly. The dependencies (sentence-transformers, faiss-cpu, pdfplumber) have known compatibility issues with Python 3.12 and above. Using any other version may cause silent failures or import errors.

Check your version before starting:

```bash
python --version
```

If you have multiple Python versions installed, use `py -3.11` instead of `python` on Windows.

---

## Tech Stack

| Component        | Tool                                      | Version  |
|------------------|-------------------------------------------|----------|
| Language         | Python                                    | 3.11     |
| PDF parsing      | pdfplumber                                | 0.11.4   |
| DOCX parsing     | python-docx                               | 1.1.2    |
| Embeddings       | sentence-transformers (all-MiniLM-L6-v2)  | 3.3.1    |
| Offline fallback | scikit-learn TfidfVectorizer              | 1.5.2    |
| Vector database  | FAISS (faiss-cpu)                         | 1.9.0    |
| LLM              | Ollama (phi3 recommended / mistral)       | latest   |
| Config           | python-dotenv                             | 1.0.1    |

---

## Architecture Overview

```
Documents (PDF / TXT / DOCX)
        |
   [ingest.py]         Load files, extract text page by page
        |
   [chunk.py]          Fixed-size chunking with overlap, store metadata
        |
   [embed.py]          Batch embed chunks (sentence-transformers or TF-IDF)
        |
 [vector_store.py]     Build FAISS index, persist to disk
        |
        +--- (index saved to vector_store/) ---+
                                               |
   User query (CLI)                            |
        |                                      |
   [embed.py]          Embed query with same model
        |
   [retrieve.py]       Top-k cosine similarity search against FAISS
        |
   [generate.py]       Build prompt with context, call Ollama LLM
        |
   Answer + Citations  Displayed in terminal
```

---

## Chunking Strategy

Fixed-size character chunking with overlap (500 characters per chunk, 100 character overlap).

This strategy was chosen because it is predictable and produces uniform chunk sizes across all document types. PDF and TXT files often have inconsistent paragraph boundaries after text extraction, which makes sentence or paragraph chunking unreliable. The 100-character overlap ensures that context is not lost at chunk boundaries. 500 characters is large enough to contain a meaningful passage and small enough to keep retrieval precise.

---

## Embedding Model and Vector Database

Embedding model: all-MiniLM-L6-v2 (sentence-transformers)

Chosen because it runs entirely locally after a one-time download of approximately 80MB, produces 384-dimensional dense vectors, and has strong semantic similarity performance for its size. No API key is required.

Automatic offline fallback: If huggingface.co is unreachable during the first run, the bot automatically switches to TfidfVectorizer from scikit-learn. This requires no download and is fitted directly on your document corpus at index time.

Vector database: FAISS (IndexFlatIP)

Chosen because it runs in-process with no server required, supports fast nearest-neighbor search, and persists to two local files. Inner product over L2-normalized vectors is mathematically equivalent to cosine similarity.

---

## Project Structure

```
project/
|- data/                      Source documents (PDF, TXT, DOCX)
|- src/
|   |- ingest.py              Load and extract text from documents
|   |- chunk.py               Fixed-size chunking with overlap
|   |- embed.py               Batch embedding with offline fallback
|   |- vector_store.py        Build, save, and load FAISS index
|   |- retrieve.py            Top-k similarity search
|   |- generate.py            Ollama LLM answer generation
|   |- rag_pipeline.py        Orchestrates indexing and query pipelines
|- main.py                    CLI entry point
|- requirements.txt
|- README.md
|- .env                       Local configuration (never commit this)
```

---

## Setup Instructions

### 1. Verify Python version

```bash
python --version
# Must output Python 3.11.x
```

### 2. Clone the repository

```bash
git clone https://github.com/imvikky07/rag-doc-qa-bot
cd rag-doc-qa-bot
```

### 3. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install Ollama and pull a model

Download Ollama from https://ollama.com and install it.

Ollama starts automatically in the background after installation on Windows. To verify:

```bash
ollama list
```

Pull a model. phi3 is recommended for speed on CPU:

```bash
ollama pull phi3
```

If you prefer better answer quality and have more RAM:

```bash
ollama pull mistral
```

### 6. Configure environment variables

Edit the `.env` file in the project root:

```
OLLAMA_MODEL=phi3
OLLAMA_TIMEOUT=180
TOP_K=3
CHUNK_SIZE=500
CHUNK_OVERLAP=100
```

Increase OLLAMA_TIMEOUT if generation times out on your machine.

### 7. Add your documents

Place 4 to 5 documents (PDF, TXT, or DOCX) in the `data/` folder. At least one must be a PDF. Each document should be at least 500 words.

### 8. Index your documents

```bash
python main.py --index
```

This loads all documents, chunks them, embeds them, and saves the FAISS index to `vector_store/`. Run this once. Re-run it only when your documents change.

### 9. Start the Q&A bot

Interactive mode:

```bash
python main.py --query
```

Single question and exit:

```bash
python main.py --query --ask "What is machine learning?"
```

Index and immediately start querying:

```bash
python main.py --index --query
```

---

## Environment Variables

| Variable          | Default                   | Description                                      |
|-------------------|---------------------------|--------------------------------------------------|
| DATA_DIR          | data                      | Folder containing source documents               |
| STORE_DIR         | vector_store              | Folder where FAISS index is saved                |
| OLLAMA_BASE_URL   | http://localhost:11434    | Ollama API endpoint                              |
| OLLAMA_MODEL      | mistral                   | Ollama model name (phi3 recommended for speed)   |
| OLLAMA_TIMEOUT    | 180                       | LLM generation timeout in seconds                |
| TOP_K             | 3                         | Number of chunks retrieved per query             |
| CHUNK_SIZE        | 500                       | Characters per chunk                             |
| CHUNK_OVERLAP     | 100                       | Overlapping characters between chunks            |
| HF_ENDPOINT       | (unset)                   | HuggingFace mirror URL if huggingface.co blocked |

Never commit the .env file with real values to a public repository.

---

## Example Queries

Questions that work against the included documents:

```
What is artificial intelligence?
What causes climate change?
What is a primary key in a database?
What is a list in Python?
What are the effects of rising sea levels?
What is the difference between WHERE and HAVING in SQL?
How is Python used in data science?
What is feature engineering?
```

Questions outside the documents (should return "Answer not found in documents."):

```
Who is MS Dhoni?
What is the capital of France?
What is blockchain?
```

---

## Troubleshooting

sentence-transformers fails to load at index time:
The bot automatically switches to TF-IDF mode. This is expected when huggingface.co is blocked or unreachable. TF-IDF is fully offline and works without any download. To use the neural model, set HF_ENDPOINT=https://hf-mirror.com in .env and re-run indexing.

Cannot reach Ollama:
Make sure Ollama is installed and running. On Windows it runs in the background automatically after installation. Verify with: ollama list

Model not found locally:
Run ollama pull phi3 before querying. The model must be downloaded before use.

Generation times out:
Increase OLLAMA_TIMEOUT in .env, or switch to a smaller model. Run: ollama pull tinyllama and set OLLAMA_MODEL=tinyllama in .env

Re-indexing after document changes:
Delete the vector_store/ folder and run python main.py --index again.

Wrong Python version:
If you see import errors or unexpected crashes, confirm you are using Python 3.11 with: python --version. Create your venv explicitly with: py -3.11 -m venv venv on Windows.

---

## Known Limitations

- Generation speed is slow on CPU-only machines. This is a hardware constraint, not a code issue. phi3 and tinyllama are the fastest options available through Ollama.
- Scanned PDFs (image-based) are not supported. Only PDFs with selectable text extract correctly.
- TF-IDF fallback uses keyword overlap rather than semantic similarity. Paraphrased or conceptually similar questions may retrieve less relevant chunks compared to the neural embedding model.
- Only the top-k retrieved chunks are passed to the LLM. Answers that require synthesis across many sections of a document may be incomplete.
- The bot has no memory between questions. Each query is independent.
- Python 3.12 and above are not supported due to dependency compatibility issues.
