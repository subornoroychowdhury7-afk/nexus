import unittest

from nexus.workers.task_manager import NexusTaskManager


class TaskManagerTests(unittest.TestCase):
    def setUp(self):
        self.manager = NexusTaskManager()
        self.owner_id = "test-session-owner"
        with self.manager._tasks_lock:
            self.manager._tasks.clear()

    def test_create_task_stores_request_and_metadata(self):
        task_id = self.manager.create_task(
            "summarize a dataset",
            metadata={"model_name": "test-model"},
            owner_id=self.owner_id,
        )
        task = self.manager.get_task(task_id, owner_id=self.owner_id)
        self.assertIsNotNone(task)
        self.assertEqual(task["user_request"], "summarize a dataset")
        self.assertEqual(task["status"], "PENDING")
        self.assertEqual(task["metadata"]["model_name"], "test-model")
        self.assertEqual(task["owner_id"], self.owner_id)

    def test_update_task_status_stores_result(self):
        task_id = self.manager.create_task("test request", owner_id=self.owner_id)
        self.manager.update_task_status(
            task_id,
            "SUCCESS",
            result={"elapsed_seconds": 0.25},
            owner_id=self.owner_id,
        )
        task = self.manager.get_task(task_id, owner_id=self.owner_id)
        self.assertEqual(task["status"], "SUCCESS")
        self.assertEqual(task["result"]["elapsed_seconds"], 0.25)

    def test_list_tasks_returns_newest_first_for_owner(self):
        first = self.manager.create_task("first", owner_id=self.owner_id)
        second = self.manager.create_task("second", owner_id=self.owner_id)
        self.manager.create_task("another user's mission", owner_id="other-session")
        listed_ids = [
            task["task_id"]
            for task in self.manager.list_tasks(limit=2, owner_id=self.owner_id)
        ]
        self.assertEqual(listed_ids, [second, first])


if __name__ == "__main__":
    unittest.main()
