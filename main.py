"""
main.py - CLI entry point for the RAG Document Q&A Bot.

Usage:
    python main.py --index          # Index documents in /data
    python main.py --query          # Start interactive Q&A session
    python main.py --index --query  # Index then immediately start Q&A
    python main.py --index --query --ask "What is RAG?"  # One-shot query
"""

import argparse
import sys
import textwrap

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DIVIDER = "-" * 60


def cmd_index():
    from src.rag_pipeline import run_indexing
    run_indexing()


def _print_result(result: dict) -> None:
    print(f"\nAnswer:")
    print(textwrap.fill(result["answer"], width=70, subsequent_indent="  "))

    # Only show sources if answer was actually found
    if result["answer"] != "Answer not found in documents.":
        print("\nSources:")
        seen = set()
        for c in result.get("citations", []):
            key = (c["filename"], c["page"])
            if key not in seen:
                print(f"  - {c['filename']}  (page {c['page']})  [score: {c['score']}]")
                seen.add(key)

        print("\nRetrieved Chunks:")
        for i, chunk in enumerate(result.get("retrieved_chunks", []), 1):
            preview = chunk["text"][:200].replace("\n", " ")
            print(f"\n  [{i}] {chunk['filename']} | page {chunk['page']}")
            print(f"      {preview}...")

    print("\n" + DIVIDER)


def cmd_query(one_shot: str = None):
    from src.rag_pipeline import run_query
    from src.vector_store import index_exists
    import os

    store_dir = os.getenv("STORE_DIR", "vector_store")
    if not index_exists(store_dir):
        print("No index found. Run indexing first:")
        print("  python main.py --index")
        sys.exit(1)

    if one_shot:
        try:
            result = run_query(one_shot)
            _print_result(result)
        except (ConnectionError, TimeoutError) as e:
            print(f"\nOllama error: {e}")
            sys.exit(1)
        return

    print("\nDocument Q&A Bot")
    print("Type your question and press Enter. Type 'exit' or 'quit' to stop.")
    print(DIVIDER)

    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("Exiting.")
            break

        try:
            result = run_query(question)
            _print_result(result)
        except (ConnectionError, TimeoutError) as e:
            print(f"\nOllama error: {e}")
            print("The bot is still running. Try again or type 'exit' to quit.")
        except Exception as e:
            print(f"\nUnexpected error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Document Q&A Bot",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--index",
        action="store_true",
        help="Ingest documents and build the vector index.",
    )
    parser.add_argument(
        "--query",
        action="store_true",
        help="Start the interactive Q&A CLI.",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        metavar="QUESTION",
        help="Ask a single question and exit (use with --query).",
    )
    args = parser.parse_args()

    if not args.index and not args.query:
        parser.print_help()
        sys.exit(0)

    if args.index:
        cmd_index()

    if args.query:
        cmd_query(one_shot=args.ask)


if __name__ == "__main__":
    main()
