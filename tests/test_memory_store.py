import importlib.metadata
import tempfile
import unittest

from nexus.memory.vector_store import NexusMemoryStore


class ChromaMemoryStoreTests(unittest.TestCase):
    def test_tokenizers_is_pinned_to_compatible_major_version(self):
        version = importlib.metadata.version("tokenizers")
        major = int(version.split(".", 1)[0])
        self.assertLess(
            major,
            1,
            msg=f"ChromaDB's current default ONNX embedder is incompatible with tokenizers {version}",
        )

    def test_upsert_and_semantic_query(self):
        # Use an isolated temporary database so CI does not touch developer data.
        with tempfile.TemporaryDirectory() as temp_dir:
            store = NexusMemoryStore(persist_dir=temp_dir)
            store.save_memory(
                doc_id="test-approved-report",
                document="Electricity load forecasting uses historical demand and calendar features.",
                metadata={"type": "test", "status": "approved"},
            )
            results = store.query_memories("electricity demand forecasting", n_results=1)

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["id"], "test-approved-report")
            self.assertIn("Electricity load forecasting", results[0]["document"])
            self.assertEqual(results[0]["metadata"]["status"], "approved")


if __name__ == "__main__":
    unittest.main()
