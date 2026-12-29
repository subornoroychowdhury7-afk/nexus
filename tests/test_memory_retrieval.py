from nexus.memory.vector_store import NexusMemoryStore


class FakeCollection:
    def __init__(self):
        self.last_query = None

    def count(self):
        return 3

    def query(self, **kwargs):
        self.last_query = kwargs
        return {
            "ids": [["approved-1", "approved-2", "old-record"]],
            "documents": [["electricity forecasting report", "load forecasting methods", "unrelated note"]],
            "metadatas": [[
                {"type": "approved_final_report"},
                {"type": "approved_final_report"},
                {"user_request": "old test"},
            ]],
            "distances": [[0.42, 1.21, 2.8]],
        }


def test_query_returns_only_close_approved_reports():
    store = NexusMemoryStore.__new__(NexusMemoryStore)
    store.collection = FakeCollection()

    results = store.query_memories(
        "electricity consumption forecasting",
        n_results=3,
        max_distance=1.5,
        approved_only=True,
    )

    assert [item["id"] for item in results] == ["approved-1", "approved-2"]
    assert results[0]["distance"] == 0.42
    assert store.collection.last_query["where"] == {"type": "approved_final_report"}
    assert store.collection.last_query["include"] == ["documents", "metadatas", "distances"]


def test_query_can_return_ranked_results_without_cutoff():
    store = NexusMemoryStore.__new__(NexusMemoryStore)
    store.collection = FakeCollection()

    results = store.query_memories(
        "image recognition",
        n_results=3,
        max_distance=None,
        approved_only=True,
    )

    assert len(results) == 3
    assert results[-1]["distance"] == 2.8


def test_blank_query_returns_no_results():
    store = NexusMemoryStore.__new__(NexusMemoryStore)
    store.collection = FakeCollection()

    assert store.query_memories("   ") == []
    assert store.collection.last_query is None
