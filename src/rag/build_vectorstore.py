"""
Build the ChromaDB vector store from the corpus in data/corpus/.
Run once: python scripts/build_corpus.py
"""
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.config import (
    CORPUS_DIR, VECTORSTORE_DIR, CHROMA_COLLECTION,
    EMBEDDING_MODEL, GOOGLE_API_KEY, CHUNK_SIZE, CHUNK_OVERLAP
)


def build():
    if not os.path.exists(CORPUS_DIR) or not os.listdir(CORPUS_DIR):
        raise FileNotFoundError(
            f"Corpus directory is empty: {CORPUS_DIR}\n"
            "Run scripts/build_corpus.py first."
        )

    print("Loading documents...")
    loader = DirectoryLoader(CORPUS_DIR, glob="*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
    docs = loader.load()
    print(f"  Loaded {len(docs)} documents")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"  Split into {len(chunks)} chunks")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )

    print("Building vector store (this may take a minute)...")
    batch_size = 50
    vectorstore = None
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        print(f"  Embedding batch {i // batch_size + 1}/{-(-len(chunks) // batch_size)} ({len(batch)} chunks)...")
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                collection_name=CHROMA_COLLECTION,
                persist_directory=VECTORSTORE_DIR,
            )
        else:
            vectorstore.add_documents(batch)

    print(f"  Vector store saved to {VECTORSTORE_DIR}")
    print(f"  Collection '{CHROMA_COLLECTION}' contains {vectorstore._collection.count()} vectors")
    return vectorstore


def load():
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )
    return Chroma(
        collection_name=CHROMA_COLLECTION,
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings,
    )
