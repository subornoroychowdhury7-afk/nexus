import importlib
import math
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import chromadb
import httpx
from chromadb.api.client import Client as ChromaClient
from chromadb.config import DEFAULT_DATABASE, DEFAULT_TENANT, Settings


DEFAULT_APPROVED_MEMORY_MAX_DISTANCE = 1.0
COLLECTION_NAME = "nexus_execution_history"
DEFAULT_CHROMA_REQUEST_TIMEOUT_SECONDS = 15.0
MAX_CHROMA_REQUEST_TIMEOUT_SECONDS = 120.0


def get_chroma_request_timeout_seconds(raw_value: Optional[str] = None) -> float:
    """Return a bounded HTTP deadline for every remote Chroma request."""
    if raw_value is None:
        raw_value = os.getenv("CHROMA_REQUEST_TIMEOUT_SECONDS")
    if raw_value is None or not str(raw_value).strip():
        return DEFAULT_CHROMA_REQUEST_TIMEOUT_SECONDS
    try:
        timeout = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("CHROMA_REQUEST_TIMEOUT_SECONDS must be a number between 1 and 120.") from exc
    if not math.isfinite(timeout) or not 1.0 <= timeout <= MAX_CHROMA_REQUEST_TIMEOUT_SECONDS:
        raise ValueError("CHROMA_REQUEST_TIMEOUT_SECONDS must be between 1 and 120.")
    return timeout


_CHROMA_FASTAPI_MODULE = importlib.import_module("chromadb.api.fastapi")
_CHROMA_CLIENT_INIT_LOCK = threading.RLock()


def _create_remote_client(
    settings: Settings,
    tenant: str,
    database: str,
    *,
    timeout_seconds: Optional[float] = None,
    transport: Optional[httpx.BaseTransport] = None,
) -> ChromaClient:
    """Create a real Chroma client with a bounded HTTP transport.

    Chroma 1.5.9 hard-codes timeout=None inside FastAPI.__init__ and its
    SharedSystemClient only accepts the built-in FastAPI implementation path.
    Temporarily adapt the FastAPI module's HTTPX client factory while Chroma
    constructs its real client. The created sessions retain the timeout after
    the factory is restored. The lock prevents concurrent NEXUS initializations
    from seeing a partially replaced factory.
    """
    request_timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else get_chroma_request_timeout_seconds()
    )
    def bounded_httpx_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["timeout"] = httpx.Timeout(request_timeout)
        if transport is not None:
            kwargs["transport"] = transport
        return httpx.Client(*args, **kwargs)

    with _CHROMA_CLIENT_INIT_LOCK:
        # Capture the shared factory only after acquiring the lock. Otherwise,
        # a concurrent initializer can save another call's temporary factory
        # and restore that stale value after the first call has finished.
        original_httpx_module = _CHROMA_FASTAPI_MODULE.httpx
        _CHROMA_FASTAPI_MODULE.httpx = SimpleNamespace(Client=bounded_httpx_client)
        try:
            return ChromaClient(tenant=tenant, database=database, settings=settings)
        finally:
            _CHROMA_FASTAPI_MODULE.httpx = original_httpx_module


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
    """Build a bounded remote Chroma client or a local persistent development client.

    The remote client accepts a hostname, host:port, or a full HTTP(S) URL,
    including a reverse-proxy path prefix supported by Chroma's URL resolver.
    """
    raw_host = os.getenv("CHROMA_HOST", "").strip()
    if not raw_host:
        path = os.getenv("NEXUS_CHROMA_PATH") or persist_dir
        resolved_path = Path(path).expanduser()
        resolved_path.mkdir(parents=True, exist_ok=True)
        return chromadb.PersistentClient(path=str(resolved_path)), {
            "mode": "local-persistent",
            "target": str(resolved_path),
            "durable": False,
            "description": "Local disk storage. It survives process restarts on this machine, "
            "but may be lost when a hosted app is rebuilt or moved.",
        }

    explicit_ssl = os.getenv("CHROMA_SSL")
    explicit_ssl_set = explicit_ssl is not None and explicit_ssl.strip() != ""
    default_scheme = "https" if explicit_ssl_set and _env_bool("CHROMA_SSL", False) else "http"
    has_scheme = "://" in raw_host
    parsed = urlparse(raw_host if has_scheme else f"{default_scheme}://{raw_host}")
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("CHROMA_HOST must be a hostname, host:port, or full http(s) URL.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("CHROMA_HOST must not contain credentials, a query string, or a fragment.")

    ssl_enabled = _env_bool("CHROMA_SSL", parsed.scheme == "https") if explicit_ssl_set else parsed.scheme == "https"
    if has_scheme and ssl_enabled != (parsed.scheme == "https"):
        raise ValueError("CHROMA_SSL conflicts with the scheme in CHROMA_HOST.")
    host_argument = raw_host.rstrip("/") if has_scheme else parsed.hostname
    default_port = 443 if ssl_enabled else (80 if has_scheme else 8000)
    port = int(os.getenv("CHROMA_PORT") or parsed.port or default_port)

    auth_token = os.getenv("CHROMA_AUTH_TOKEN", "").strip()
    require_auth = _env_bool("CHROMA_REQUIRE_AUTH", False)
    if require_auth and not auth_token:
        raise ValueError("CHROMA_REQUIRE_AUTH is enabled, but CHROMA_AUTH_TOKEN is missing.")
    if auth_token and not ssl_enabled:
        raise ValueError(
            "CHROMA_AUTH_TOKEN requires TLS. Set CHROMA_SSL=true and use an https:// CHROMA_HOST."
        )

    settings = Settings(
        chroma_api_impl="chromadb.api.fastapi.FastAPI",
        chroma_server_host=host_argument,
        chroma_server_http_port=port,
        chroma_server_ssl_enabled=ssl_enabled,
    )
    if auth_token:
        settings.chroma_client_auth_provider = "chromadb.auth.token_authn.TokenAuthClientProvider"
        settings.chroma_client_auth_credentials = auth_token

    tenant = os.getenv("CHROMA_TENANT", "").strip() or DEFAULT_TENANT
    database = os.getenv("CHROMA_DATABASE", "").strip() or DEFAULT_DATABASE
    client = _create_remote_client(settings, tenant, database)
    return client, {
        "mode": "remote-server",
        "target": f"{parsed.hostname}:{port}",
        "durable": True,
        "request_timeout_seconds": get_chroma_request_timeout_seconds(),
        "description": "Connected to a remote Chroma server with bounded request timeouts. "
        "Durability depends on that server's persistent storage and backup configuration.",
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
        Any existing ID is left untouched, including legacy or non-approved records.
        Insert-only writes also protect a concurrent restore from being overwritten.
        """
        normalized_by_id: Dict[str, Dict[str, Any]] = {}
        for record in records:
            if not isinstance(record, dict):
                continue
            memory_id = str(record.get("id") or "").strip()
            document = str(record.get("document") or "").strip()
            metadata = record.get("metadata")
            if (
                not memory_id
                or not document
                or not isinstance(metadata, dict)
                or metadata.get("type") != "approved_final_report"
            ):
                continue
            normalized_by_id.setdefault(
                memory_id,
                {
                    "id": memory_id,
                    "document": document,
                    "metadata": {str(key): str(value) for key, value in metadata.items()},
                },
            )

        valid = list(normalized_by_id.values())
        if not valid:
            return 0

        ids = [record["id"] for record in valid]
        existing = self.collection.get(ids=ids, include=["metadatas"])
        existing_ids = set(str(memory_id) for memory_id in (existing.get("ids") or []))
        missing = [record for record in valid if record["id"] not in existing_ids]
        if not missing:
            return 0

        # Chroma add is insert-only: if a restore or another seeder wins the race
        # after the read above, this write cannot overwrite that existing record.
        self.collection.add(
            ids=[record["id"] for record in missing],
            documents=[record["document"] for record in missing],
            metadatas=[record["metadata"] for record in missing],
        )
        return len(missing)
