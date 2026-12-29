import os
import unittest
from unittest.mock import patch

from nexus.memory.vector_store import (
    DEFAULT_APPROVED_MEMORY_MAX_DISTANCE,
    NexusMemoryStore,
    get_approved_memory_max_distance,
)


class FakeCollection:
    def __init__(self):
        self.last_query = None

    def count(self):
        return 4

    def query(self, **kwargs):
        self.last_query = kwargs
        query_text = (kwargs.get("query_texts") or [""])[0].lower()

        if "plant disease" in query_text or "leaf images" in query_text:
            ids = ["plant-report", "electricity-report", "other-approved", "legacy-test"]
            documents = [
                "plant disease detection report",
                "electricity forecasting report",
                "distant approved report",
                "unrelated legacy note",
            ]
            distances = [0.55, 1.3025810718536377, 2.8, 0.1]
        else:
            ids = ["electricity-report", "plant-report", "other-approved", "legacy-test"]
            documents = [
                "electricity forecasting report",
                "plant disease detection report",
                "distant approved report",
                "unrelated legacy note",
            ]
            distances = [0.5934548377990723, 1.3025810718536377, 2.8, 0.1]

        metadatas = [
            {"type": "approved_final_report"},
            {"type": "approved_final_report"},
            {"type": "approved_final_report"},
            {"user_request": "old test"},
        ]
        if kwargs.get("where"):
            selected = [
                i for i, metadata in enumerate(metadatas)
                if metadata.get("type") == kwargs["where"].get("type")
            ]
        else:
            selected = list(range(len(ids)))
        return {
            "ids": [[ids[i] for i in selected]],
            "documents": [[documents[i] for i in selected]],
            "metadatas": [[metadatas[i] for i in selected]],
            "distances": [[distances[i] for i in selected]],
        }


class MemoryRetrievalTests(unittest.TestCase):
    def test_query_returns_only_close_approved_reports(self):
        store = NexusMemoryStore.__new__(NexusMemoryStore)
        store.collection = FakeCollection()

        results = store.query_memories(
            "electricity consumption forecasting",
            n_results=4,
            max_distance=1.5,
            approved_only=True,
        )

        assert [item["id"] for item in results] == ["electricity-report", "plant-report"]
        assert results[0]["distance"] == 0.5934548377990723
        assert store.collection.last_query["where"] == {"type": "approved_final_report"}
        assert store.collection.last_query["include"] == ["documents", "metadatas", "distances"]

    def test_query_can_return_ranked_approved_results_without_cutoff(self):
        store = NexusMemoryStore.__new__(NexusMemoryStore)
        store.collection = FakeCollection()

        results = store.query_memories(
            "image recognition",
            n_results=4,
            max_distance=None,
            approved_only=True,
        )

        assert [item["id"] for item in results] == [
            "electricity-report", "plant-report", "other-approved"
        ]
        assert results[-1]["distance"] == 2.8

    def test_default_cutoff_rejects_observed_unrelated_memory(self):
        store = NexusMemoryStore.__new__(NexusMemoryStore)
        store.collection = FakeCollection()

        with patch.dict(os.environ):
            os.environ.pop("NEXUS_MEMORY_MAX_DISTANCE", None)
            results = store.query_memories(
                "plant disease detection using leaf images",
                n_results=4,
                max_distance=get_approved_memory_max_distance(),
                approved_only=True,
            )

        assert [item["id"] for item in results] == ["plant-report"]
        assert results[0]["document"] == "plant disease detection report"

    def test_default_cutoff_keeps_related_electricity_memory(self):
        store = NexusMemoryStore.__new__(NexusMemoryStore)
        store.collection = FakeCollection()

        with patch.dict(os.environ):
            os.environ.pop("NEXUS_MEMORY_MAX_DISTANCE", None)
            results = store.query_memories(
                "electricity consumption forecasting",
                n_results=4,
                max_distance=get_approved_memory_max_distance(),
                approved_only=True,
            )

        assert [item["id"] for item in results] == ["electricity-report"]

    def test_memory_distance_override_is_validated(self):
        assert DEFAULT_APPROVED_MEMORY_MAX_DISTANCE == 1.0
        assert get_approved_memory_max_distance("0.8") == 0.8
        assert get_approved_memory_max_distance("not-a-number") == 1.0
        assert get_approved_memory_max_distance("-1") == 1.0
        assert get_approved_memory_max_distance("inf") == 1.0

        # Exercise the actual environment lookup used by the Streamlit app.
        with patch.dict(os.environ, {"NEXUS_MEMORY_MAX_DISTANCE": "0.8"}):
            assert get_approved_memory_max_distance() == 0.8
        with patch.dict(os.environ, {"NEXUS_MEMORY_MAX_DISTANCE": "invalid"}):
            assert get_approved_memory_max_distance() == 1.0

    def test_blank_query_returns_no_results(self):
        store = NexusMemoryStore.__new__(NexusMemoryStore)
        store.collection = FakeCollection()

        assert store.query_memories("   ") == []
        assert store.collection.last_query is None
