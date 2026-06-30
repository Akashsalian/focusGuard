"""
FocusGuard — RAG Retriever
============================
Searches ChromaDB using built-in embeddings (no internet needed).
"""

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pathlib import Path

DB_DIR = Path(__file__).parent / "chroma_db"


class Retriever:
    def __init__(self):
        self.ready      = False
        self.collection = None
        self._load()

    def _load(self):
        if not DB_DIR.exists():
            print("[Retriever] No DB found. Run build_index.py first.")
            return
        try:
            ef              = DefaultEmbeddingFunction()
            client          = chromadb.PersistentClient(path=str(DB_DIR))
            self.collection = client.get_collection(
                "focusguard_kb",
                embedding_function=ef
            )
            self.ready = True
            print(f"[Retriever] Loaded. {self.collection.count()} chunks in DB.")
        except Exception as e:
            print(f"[Retriever] Load error: {e}")

    def search(self, query: str, top_k: int = 3) -> list:
        if not self.ready:
            return ["Knowledge base not ready. Run build_index.py first."]
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(top_k, self.collection.count())
            )
            return results["documents"][0] if results["documents"] else []
        except Exception as e:
            print(f"[Retriever] Search error: {e}")
            return []