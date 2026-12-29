import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import chromadb
from chromadb.config import Settings


DEFAULT_APPROVED_MEMORY_MAX_DISTANCE = 1.0
COLLECTION_NAME = "nexus_execution_history"


def get_approved_memory_max_distance(raw_value: Optional[str] = None) -> float:
    """Return a validated relevance cutoff, optionally overridden by the environment."""
    if raw_value is None:
        raw_value = os.getenv("NEXUS_MEMORY_MAX_DISTANCE")
    if raw_value is None or not str(raw_value).strip():
        return DEFAULT_APPROVED_MEMORY_MAX_DISTANCE
    try:
        distance = float(raw_value)
    except (TypeError, ValueError):
        return DEFAULT_APPROVED_MEMORY_MAX_DISTANCE
    if not math.isfinite(distance) or distance < 0:
        return DEFAULT_APPROVED_MEMORY_MAX_DISTANCE
    return distance


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _build_client(persist_dir: str):
    """Build a private-network HTTP client when configured, otherwise local storage.

    For hosted deployments, point CHROMA_HOST at a private Chroma server and
    mount that server's data directory on persistent storage. Do not expose an
    unauthenticated Chroma server to the public internet.
    """
    raw_host = os.getenv("CHROMA_HOST", "").strip()
    if not raw_host:
        path = os.getenv("NEXUS_CHROMA_PATH", persist_dir)
        Path(path).expanduser().mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(Path(path).expanduser())), {
            "mode": "local-persistent",
            "target": str(Path(path).expanduser()),
            "durable": False,
            "description": "Local disk storage. It survives process restarts on this machine, "
            "but may be lost when a hosted app is rebuilt or moved.",
        }

    # Accept either a hostname, host:port, or a full http(s) URL.
    explicit_ssl = os.getenv("CHROMA_SSL")
    default_scheme = "https" if explicit_ssl and _env_bool("CHROMA_SSL", False) else "http"
    parsed = urlparse(raw_host if "://" in raw_host else f"{default_scheme}://{raw_host}")
    if not parsed.hostname:
        raise ValueError("CHROMA_HOST must be a hostname, host:port, or http(s) URL.")

    ssl_enabled = (
        _env_bool("CHROMA_SSL", parsed.scheme == "https")
        if explicit_ssl is not None
        else parsed.scheme == "https"
    )
    port = int(os.getenv("CHROMA_PORT") or parsed.port or (443 if ssl_enabled else 8000))
    auth_token = os.getenv("CHROMA_AUTH_TOKEN", "").strip()
    require_auth = _env_bool("CHROMA_REQUIRE_AUTH", False)
    if require_auth and not auth_token:
        raise ValueError("CHROMA_REQUIRE_AUTH is enabled, but CHROMA_AUTH_TOKEN is missing.")

    settings = Settings()
    if auth_token:
        settings = Settings(
            chroma_client_auth_provider="chromadb.auth.token_authn.TokenAuthClientProvider",
            chroma_client_auth_credentials=auth_token,
        )

    kwargs: Dict[str, Any] = {
        "host": parsed.hostname,
        "port": port,
        "ssl": ssl_enabled,
        "settings": settings,
    }
    tenant = os.getenv("CHROMA_TENANT", "").strip()
    database = os.getenv("CHROMA_DATABASE", "").strip()
    if tenant:
        kwargs["tenant"] = tenant
    if database:
        kwargs["database"] = database

    client = chromadb.HttpClient(**kwargs)
    return client, {
        "mode": "remote-server",
        "target": f"{parsed.hostname}:{port}",
        "durable": True,
        "description": "Connected to a remote Chroma server. Durability depends on that server's "
        "persistent storage and backup configuration.",
    }


class NexusMemoryStore:
    """Semantic archive for reviewer-approved reports."""

    def __init__(self, persist_dir: str = "data/chroma_db"):
        self.client, self.storage_info = _build_client(persist_dir)
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

    @property
    def storage_mode(self) -> str:
        return str(self.storage_info["mode"])

    def heartbeat(self) -> bool:
        """Return True when the configured Chroma service responds."""
        self.client.heartbeat()
        return True

    def save_memory(
        self, doc_id: str, document: str, metadata: Dict[str, Any]
    ) -> None:
        """Insert or replace a report in the vector archive."""
        if not doc_id or not document or not document.strip():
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
        """Return semantically close archived reports, with Chroma L2 distances."""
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

    def list_approved_memories(self) -> List[Dict[str, Any]]:
        """Return the approved archive for backup and offline calibration."""
        result = self.collection.get(
            where={"type": "approved_final_report"},
            include=["documents", "metadatas"],
        )
        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        records: List[Dict[str, Any]] = []
        for index, memory_id in enumerate(ids):
            records.append(
                {
                    "id": memory_id,
                    "document": documents[index] if index < len(documents) else "",
                    "metadata": metadatas[index] if index < len(metadatas) else {},
                }
            )
        return records

    def import_approved_memories(self, records: List[Dict[str, Any]]) -> int:
        """Import a JSON backup, accepting only reviewer-approved report records."""
        imported = 0
        for record in records:
            if not isinstance(record, dict):
                continue
            document = str(record.get("document") or "").strip()
            memory_id = str(record.get("id") or "").strip()
            metadata = record.get("metadata") or {}
            if (
                not memory_id
                or not document
                or not isinstance(metadata, dict)
                or metadata.get("type") != "approved_final_report"
            ):
                continue
            self.save_memory(memory_id, document, metadata)
            imported += 1
        return imported

    def seed_missing_approved_memories(self, records: List[Dict[str, Any]]) -> int:
        """Insert starter archive reports only when their IDs are not already approved.

        Existing approved reports are never overwritten by the starter snapshot.
        A legacy record with a matching ID but a non-approved type is replaced by
        the verified approved snapshot so it can participate in retrieval.
        """
        valid = [
            record
            for record in records
            if isinstance(record, dict)
            and str(record.get("id") or "").strip()
            and str(record.get("document") or "").strip()
            and isinstance(record.get("metadata"), dict)
            and record["metadata"].get("type") == "approved_final_report"
        ]
        if not valid:
            return 0

        ids = [str(record["id"]) for record in valid]
        existing = self.collection.get(ids=ids, include=["metadatas"])
        existing_ids = existing.get("ids") or []
        existing_metadatas = existing.get("metadatas") or []
        existing_types = {
            str(memory_id): (metadata or {}).get("type")
            for memory_id, metadata in zip(existing_ids, existing_metadatas)
        }
        missing_or_unapproved = [
            record
            for record in valid
            if existing_types.get(str(record["id"])) != "approved_final_report"
        ]
        return self.import_approved_memories(missing_or_unapproved)
