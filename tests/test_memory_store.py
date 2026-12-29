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
            msg=f"ChromaDB's bundled ONNX embedder uses the pre-1.0 tokenizer API (found {version})",
        )

    def test_upsert_and_semantic_query(self):
        # Use an isolated temporary database so CI does not touch developer data.
        with tempfile.TemporaryDirectory() as temp_dir:
            store = NexusMemoryStore(persist_dir=temp_dir)
            store.save_memory(
                doc_id="test-approved-report",
                document="Electricity load forecasting uses historical demand and calendar features.",
                metadata={"type": "approved_final_report", "status": "approved"},
            )
            results = store.query_memories(
                "electricity demand forecasting",
                n_results=1,
                approved_only=True,
            )

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["id"], "test-approved-report")
            self.assertIn("Electricity load forecasting", results[0]["document"])
            self.assertEqual(results[0]["metadata"]["status"], "approved")

    def test_archive_backup_and_restore_only_imports_approved_reports(self):
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as target_dir:
            source = NexusMemoryStore(persist_dir=source_dir)
            source.save_memory(
                "approved-1",
                "A reviewed report about tomato leaf classification.",
                {"type": "approved_final_report", "task_id": "approved-1"},
            )
            source.save_memory(
                "not-approved",
                "A draft that must not be in the approved archive backup.",
                {"type": "draft", "task_id": "not-approved"},
            )

            backup = source.list_approved_memories()
            self.assertEqual([item["id"] for item in backup], ["approved-1"])

            target = NexusMemoryStore(persist_dir=target_dir)
            imported = target.import_approved_memories(
                backup
                + [
                    {
                        "id": "untrusted",
                        "document": "This record has the wrong type.",
                        "metadata": {"type": "draft"},
                    }
                ]
            )

            self.assertEqual(imported, 1)
            restored = target.list_approved_memories()
            self.assertEqual([item["id"] for item in restored], ["approved-1"])
            self.assertIn("tomato leaf classification", restored[0]["document"])

    def test_seed_adds_only_missing_or_nonapproved_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = NexusMemoryStore(persist_dir=temp_dir)
            store.save_memory(
                "already-approved",
                "The live approved document must remain unchanged.",
                {"type": "approved_final_report"},
            )
            store.save_memory(
                "legacy-id",
                "An old record with the same ID but not approved.",
                {"type": "legacy"},
            )

            imported = store.seed_missing_approved_memories(
                [
                    {
                        "id": "already-approved",
                        "document": "The starter snapshot must not overwrite this document.",
                        "metadata": {"type": "approved_final_report"},
                    },
                    {
                        "id": "legacy-id",
                        "document": "The verified approved report replaces the legacy record.",
                        "metadata": {"type": "approved_final_report"},
                    },
                    {
                        "id": "new-id",
                        "document": "A new starter approved report.",
                        "metadata": {"type": "approved_final_report"},
                    },
                ]
            )

            self.assertEqual(imported, 2)
            by_id = {item["id"]: item["document"] for item in store.list_approved_memories()}
            self.assertEqual(
                by_id["already-approved"],
                "The live approved document must remain unchanged.",
            )
            self.assertEqual(
                by_id["legacy-id"],
                "The verified approved report replaces the legacy record.",
            )
            self.assertEqual(by_id["new-id"], "A new starter approved report.")


if __name__ == "__main__":
    unittest.main()
