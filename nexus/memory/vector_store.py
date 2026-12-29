import os
from typing import Any, Dict, List, Optional

import chromadb


class NexusMemoryStore:
    """Semantic archive and retrieval layer for approved NEXUS reports.

    Chroma's default collection distance space is squared L2. The distance
    threshold is intentionally configurable because useful cutoffs depend on
    the embedding function and the collection's distance space.
    """

    def __init__(
        self,
        persist_dir: str = "data/chroma_db",
        max_distance: float = 1.5,
    ):
        if max_distance < 0:
            raise ValueError("max_distance must be non-negative.")

        os.makedirs(persist_dir, exist_ok=True)
        self.max_distance = float(max_distance)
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
        approved_only: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return relevant reports, optionally restricted to approved memories.

        Legacy records are supported when they have either status="approved"
        or type="approved_final_report". New records should store both fields.
        Smaller Chroma distances represent closer semantic matches.
        """
        if not query_text or not query_text.strip():
            return []

        collection_count = self.collection.count()
        if collection_count == 0:
            return []

        result_limit = min(max(1, int(n_results)), collection_count)
        distance_limit = (
            self.max_distance if max_distance is None else float(max_distance)
        )
        if distance_limit < 0:
            raise ValueError("max_distance must be non-negative.")

        query_options: Dict[str, Any] = {}
        if approved_only:
            # Include existing approved reports written before status metadata
            # was added, while excluding unapproved or draft records.
            query_options["where"] = {
                "$or": [
                    {"status": {"$eq": "approved"}},
                    {"type": {"$eq": "approved_final_report"}},
                ]
            }

        results = self.collection.query(
            query_texts=[query_text],
            n_results=result_limit,
            include=["documents", "metadatas", "distances"],
            **query_options,
        )

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        formatted_results: List[Dict[str, Any]] = []
        for index, document in enumerate(documents):
            if not document:
                continue

            metadata = metadatas[index] if index < len(metadatas) else {}
            metadata = metadata or {}
            if approved_only:
                is_approved = (
                    metadata.get("status") == "approved"
                    or metadata.get("type") == "approved_final_report"
                )
                if not is_approved:
                    continue

            distance = (
                float(distances[index])
                if index < len(distances) and distances[index] is not None
                else None
            )
            if distance is not None and distance > distance_limit:
                continue

            formatted_results.append(
                {
                    "document": document,
                    "metadata": metadata,
                    "id": ids[index] if index < len(ids) else "unknown",
                    "distance": distance,
                }
            )

        return formatted_results
