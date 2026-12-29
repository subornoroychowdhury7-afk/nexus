import unittest

from nexus.memory.vector_store import NexusMemoryStore


class FakeCollection:
    def __init__(self):
        self.last_query = None

    def count(self):
        return 4

    def query(self, **kwargs):
        self.last_query = kwargs
        ids = ["approved-1", "approved-2", "approved-3", "legacy-test"]
        documents = [
            "electricity forecasting report",
            "load forecasting methods",
            "distant approved report",
            "unrelated legacy note",
        ]
        metadatas = [
            {"type": "approved_final_report"},
            {"type": "approved_final_report"},
            {"type": "approved_final_report"},
            {"user_request": "old test"},
        ]
        distances = [0.42, 1.21, 2.8, 0.1]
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

        assert [item["id"] for item in results] == ["approved-1", "approved-2"]
        assert results[0]["distance"] == 0.42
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

        assert [item["id"] for item in results] == ["approved-1", "approved-2", "approved-3"]
        assert results[-1]["distance"] == 2.8


    def test_blank_query_returns_no_results(self):
        store = NexusMemoryStore.__new__(NexusMemoryStore)
        store.collection = FakeCollection()

        assert store.query_memories("   ") == []
        assert store.collection.last_query is None
