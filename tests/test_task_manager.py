import unittest

from nexus.workers.task_manager import NexusTaskManager


class TaskManagerTests(unittest.TestCase):
    def setUp(self):
        self.manager = NexusTaskManager()

    def test_create_task_stores_request_and_metadata(self):
        task_id = self.manager.create_task(
            "summarize a dataset", metadata={"model_name": "test-model"}
        )
        task = self.manager.get_task(task_id)
        self.assertIsNotNone(task)
        self.assertEqual(task["user_request"], "summarize a dataset")
        self.assertEqual(task["status"], "PENDING")
        self.assertEqual(task["metadata"]["model_name"], "test-model")

    def test_update_task_status_stores_result(self):
        task_id = self.manager.create_task("test request")
        self.manager.update_task_status(
            task_id, "SUCCESS", result={"elapsed_seconds": 0.25}
        )
        task = self.manager.get_task(task_id)
        self.assertEqual(task["status"], "SUCCESS")
        self.assertEqual(task["result"]["elapsed_seconds"], 0.25)

    def test_list_tasks_returns_newest_first(self):
        first = self.manager.create_task("first")
        second = self.manager.create_task("second")
        listed_ids = [task["task_id"] for task in self.manager.list_tasks(limit=2)]
        self.assertEqual(listed_ids, [second, first])


if __name__ == "__main__":
    unittest.main()
