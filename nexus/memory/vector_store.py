import os
from typing import Any, Dict, List

import chromadb


class NexusMemoryStore:
    """Persistent semantic archive for approved NEXUS reports."""

    def __init__(self, persist_dir: str = "data/chroma_db"):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="nexus_execution_history"
        )

    def save_memory(
        self, doc_id: str, document: str, metadata: Dict[str, Any]
    ) -> None:
        """Insert or replace a report in the vector archive."""
        if not doc_id or not document.strip():
            raise ValueError("A non-empty document ID and document are required.")
        safe_metadata = {
            str(key): str(value) for key, value in (metadata or {}).items()
        }
        self.collection.upsert(
            documents=[document],
            metadatas=[safe_metadata],
            ids=[doc_id],
        )

    def query_memories(
        self, query_text: str, n_results: int = 3
    ) -> List[Dict[str, Any]]:
        """Return the closest saved reports for a semantic query."""
        if not query_text.strip():
            return []
        collection_count = self.collection.count()
        if collection_count == 0:
            return []

        results = self.collection.query(
            query_texts=[query_text],
            n_results=min(max(1, int(n_results)), collection_count),
        )
        formatted_results = []
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]

        for index, document in enumerate(documents):
            formatted_results.append(
                {
                    "document": document,
                    "metadata": metadatas[index] if index < len(metadatas) else {},
                    "id": ids[index] if index < len(ids) else "unknown",
                }
            )
        return formatted_results
