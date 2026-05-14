"""
One-time setup script: fetch PubMed abstracts → build ChromaDB vector store.

Run from the project root:
    python scripts/build_corpus.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from src.rag.fetch_corpus import save_corpus
from src.rag.build_vectorstore import build

if __name__ == "__main__":
    print("=== Step 1: Fetching corpus from PubMed ===")
    n = save_corpus()

    if n == 0:
        print("No documents fetched. Check your ENTREZ_EMAIL and network connection.")
        sys.exit(1)

    print("\n=== Step 2: Building ChromaDB vector store ===")
    build()

    print("\nSetup complete. You can now run: python main.py")
