"""
FocusGuard — RAG Step 1: Build Vector Index
=============================================
Run this ONCE to build the ChromaDB vector database.
Uses ChromaDB's built-in embeddings — no internet needed.

Run: python rag/build_index.py
"""

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pathlib import Path

KB_DIR     = Path(__file__).parent / "knowledge_base"
DB_DIR     = Path(__file__).parent / "chroma_db"
CHUNK_SIZE = 150   # words per chunk


def chunk_text(text: str) -> list:
    words  = text.split()
    chunks = []
    step   = int(CHUNK_SIZE * 0.8)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        if chunk.strip():
            chunks.append(chunk.strip())
    return chunks


def build():
    print("\n" + "="*55)
    print("  FocusGuard — Building RAG Vector Index")
    print("="*55)

    DB_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Delete old collection if exists
    try:
        client.delete_collection("focusguard_kb")
        print("  Old index cleared.")
    except Exception:
        pass

    # Use default embedding function (no internet, no external model)
    ef = DefaultEmbeddingFunction()

    collection = client.create_collection(
        name="focusguard_kb",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )

    total_chunks = 0
    txt_files    = list(KB_DIR.glob("*.txt"))

    if not txt_files:
        print(f"\n  [ERROR] No .txt files in {KB_DIR}")
        return

    for txt_file in txt_files:
        print(f"\n  Processing: {txt_file.name}")
        text   = txt_file.read_text(encoding="utf-8")
        chunks = chunk_text(text)

        ids       = [f"{txt_file.stem}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": txt_file.name} for _ in chunks]

        collection.add(
            documents=chunks,
            ids=ids,
            metadatas=metadatas
        )

        print(f"  → {len(chunks)} chunks added")
        total_chunks += len(chunks)

    print("\n" + "="*55)
    print(f"  Done! Total chunks: {total_chunks}")
    print(f"  DB saved at: {DB_DIR}")
    print("="*55)


if __name__ == "__main__":
    build()