import importlib.metadata
import tempfile
from contextlib import contextmanager
import unittest
from unittest.mock import patch

from nexus.memory.vector_store import NexusMemoryStore
from nexus.workers.task_manager import NexusTaskManager


class ChromaMemoryStoreTests(unittest.TestCase):
    def setUp(self):
        # Ensure temporary directories choose local storage even when a developer
        # or CI runner has remote Chroma settings in its environment.
        self.env_patch = patch.dict(
            "os.environ",
            {"CHROMA_HOST": "", "NEXUS_CHROMA_PATH": ""},
        )
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    @contextmanager
    def temporary_store(self, persist_dir):
        """Close Chroma's file handles before the temporary directory is removed."""
        store = NexusMemoryStore(persist_dir=persist_dir)
        try:
            yield store
        finally:
            store.client.close()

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
            with self.temporary_store(temp_dir) as store:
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
            with self.temporary_store(source_dir) as source, self.temporary_store(target_dir) as target:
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

    def test_seed_adds_only_missing_ids_and_never_overwrites_existing_records(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.temporary_store(temp_dir) as store:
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
                            "id": " already-approved ",
                            "document": "The starter snapshot must not overwrite this document.",
                            "metadata": {"type": "approved_final_report"},
                        },
                        {
                            "id": "legacy-id",
                            "document": "A starter snapshot must not replace a legacy record.",
                            "metadata": {"type": "approved_final_report"},
                        },
                        {
                            "id": "new-id",
                            "document": "A new starter approved report.",
                            "metadata": {"type": "approved_final_report"},
                        },
                    ]
                )

                self.assertEqual(imported, 1)
                approved = {item["id"]: item["document"] for item in store.list_approved_memories()}
                self.assertEqual(
                    approved["already-approved"],
                    "The live approved document must remain unchanged.",
                )
                self.assertEqual(approved["new-id"], "A new starter approved report.")

                legacy = store.collection.get(ids=["legacy-id"], include=["documents", "metadatas"])
                self.assertEqual(
                    legacy["documents"][0],
                    "An old record with the same ID but not approved.",
                )
                self.assertEqual(legacy["metadatas"][0]["type"], "legacy")

    def test_insert_only_seed_does_not_overwrite_a_restore_that_wins_the_race(self):
        class RacingCollection:
            def __init__(self):
                self.records = {}

            def get(self, ids, include):
                # Simulate an administrator restore committing after the read but
                # immediately before the starter import attempts its insert.
                self.records["shared-id"] = {
                    "document": "The administrator-restored report wins.",
                    "metadata": {"type": "approved_final_report"},
                }
                return {"ids": [], "metadatas": []}

            def add(self, ids, documents, metadatas):
                for memory_id, document, metadata in zip(ids, documents, metadatas):
                    self.records.setdefault(
                        memory_id, {"document": document, "metadata": metadata}
                    )

        with tempfile.TemporaryDirectory() as temp_dir:
            with self.temporary_store(temp_dir) as store:
                racing = RacingCollection()
                store.collection = racing

                store.seed_missing_approved_memories(
                    [
                        {
                            "id": "shared-id",
                            "document": "The starter snapshot must not overwrite a concurrent restore.",
                            "metadata": {"type": "approved_final_report"},
                        }
                    ]
                )

                self.assertEqual(
                    racing.records["shared-id"]["document"],
                    "The administrator-restored report wins.",
                )


    class TaskOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.manager = NexusTaskManager()
        with self.manager._tasks_lock:
            self.manager._tasks.clear()

    def test_task_is_visible_only_to_its_owner(self):
        task_id = self.manager.create_task("private mission prompt", owner_id="session-a")
        self.assertIsNotNone(self.manager.get_task(task_id, owner_id="session-a"))
        self.assertIsNone(self.manager.get_task(task_id, owner_id="session-b"))
        self.assertEqual(
            [task["task_id"] for task in self.manager.list_tasks(owner_id="session-a")],
            [task_id],
        )
        self.assertEqual(self.manager.list_tasks(owner_id="session-b"), [])

    def test_unowned_legacy_task_is_not_exposed_to_a_session(self):
        with self.manager._tasks_lock:
            self.manager._tasks["legacy"] = {
                "task_id": "legacy",
                "user_request": "old task",
                "status": "SUCCESS",
            }
        self.assertIsNone(self.manager.get_task("legacy", owner_id="session-a"))
        self.assertEqual(self.manager.list_tasks(owner_id="session-a"), [])

    def test_owner_id_is_required_when_creating_tasks(self):
        with self.assertRaisesRegex(ValueError, "owner ID is required"):
            self.manager.create_task("mission")

    def test_unscoped_reads_and_writes_are_denied(self):
        task_id = self.manager.create_task("private mission prompt", owner_id="session-a")
        self.assertIsNone(self.manager.get_task(task_id))
        self.assertEqual(self.manager.list_tasks(), [])
        self.manager.update_task_status(task_id, "FAILED")
        self.assertEqual(self.manager.get_task(task_id, owner_id="session-a")["status"], "PENDING")

    def test_only_task_owner_can_update_status(self):
        task_id = self.manager.create_task("private mission prompt", owner_id="session-a")
        self.manager.update_task_status(task_id, "FAILED", owner_id="session-b")
        self.assertEqual(self.manager.get_task(task_id, owner_id="session-a")["status"], "PENDING")

        self.manager.update_task_status(task_id, "SUCCESS", owner_id="session-a")
        self.assertEqual(self.manager.get_task(task_id, owner_id="session-a")["status"], "SUCCESS")


if __name__ == "__main__":
    unittest.main()
