import math
import os
from typing import Any, Dict, List, Optional

import chromadb


DEFAULT_APPROVED_MEMORY_MAX_DISTANCE = 1.0


def get_approved_memory_max_distance(raw_value: Optional[str] = None) -> float:
    """Return a validated relevance cutoff, optionally overridden by the environment."""
    if raw_value is None:
        raw_value = os.getenv("NEXUS_MEMORY_MAX_DISTANCE")
    if raw_value is None or not raw_value.strip():
        return DEFAULT_APPROVED_MEMORY_MAX_DISTANCE
    try:
        distance = float(raw_value)
    except (TypeError, ValueError):
        return DEFAULT_APPROVED_MEMORY_MAX_DISTANCE
    if not math.isfinite(distance) or distance < 0:
        return DEFAULT_APPROVED_MEMORY_MAX_DISTANCE
    return distance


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
        self,
        query_text: str,
        n_results: int = 3,
        max_distance: Optional[float] = None,
        approved_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return semantically close archived reports, with Chroma distances.

        Chroma's default L2 distance is lower for closer matches. The distance
        cutoff is configurable because useful thresholds depend on the embedding
        model and collection configuration.
        """
        if not query_text or not query_text.strip():
            return []
        collection_count = self.collection.count()
        if collection_count == 0:
            return []

        query_args: Dict[str, Any] = {
            "query_texts": [query_text.strip()],
            "n_results": min(max(1, int(n_results)), collection_count),
            "include": ["documents", "metadatas", "distances"],
        }
        if approved_only:
            query_args["where"] = {"type": "approved_final_report"}

        results = self.collection.query(**query_args)
        formatted_results: List[Dict[str, Any]] = []
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        for index, document in enumerate(documents):
            distance = distances[index] if index < len(distances) else None
            if max_distance is not None and distance is not None:
                if float(distance) > float(max_distance):
                    continue
            metadata = metadatas[index] if index < len(metadatas) else {}
            formatted_results.append(
                {
                    "document": document,
                    "metadata": metadata or {},
                    "id": ids[index] if index < len(ids) else "unknown",
                    "distance": float(distance) if distance is not None else None,
                }
            )
        return formatted_results
