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
                metadata={
                    "type": "approved_final_report",
                    "status": "approved",
                },
            )
            results = store.query_memories("electricity demand forecasting", n_results=1)

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["id"], "test-approved-report")
            self.assertIn("Electricity load forecasting", results[0]["document"])
            self.assertEqual(results[0]["metadata"]["status"], "approved")
            self.assertIsInstance(results[0]["distance"], float)

    def test_unapproved_memories_are_excluded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = NexusMemoryStore(persist_dir=temp_dir)
            store.save_memory(
                doc_id="approved-electricity",
                document="Electricity demand forecasting uses load history and weather data.",
                metadata={"status": "approved", "type": "approved_final_report"},
            )
            store.save_memory(
                doc_id="draft-electricity",
                document="Electricity demand forecasting draft notes.",
                metadata={"status": "draft", "type": "draft"},
            )

            results = store.query_memories("electricity demand forecasting", n_results=5)
            result_ids = {item["id"] for item in results}

            self.assertIn("approved-electricity", result_ids)
            self.assertNotIn("draft-electricity", result_ids)

    def test_distance_cutoff_can_exclude_a_non_identical_match(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = NexusMemoryStore(persist_dir=temp_dir)
            store.save_memory(
                doc_id="approved-report",
                document="Electricity demand forecasting uses historical load, weather, and calendar features.",
                metadata={"status": "approved", "type": "approved_final_report"},
            )

            results = store.query_memories(
                "electricity consumption forecasting",
                n_results=3,
                max_distance=0.0,
            )
            self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
