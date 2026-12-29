import uuid
import threading
from typing import Dict, Any, Optional

class NexusTaskManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if not cls._instance:
                cls._instance = super(NexusTaskManager, cls).__new__(cls, *args, **kwargs)
                cls._instance._tasks = {}
        return cls._instance

    def create_task(self, user_request: str) -> str:
        task_id = f"task_{str(uuid.uuid4())[:8]}"
        self._tasks[task_id] = {
            "task_id": task_id,
            "user_request": user_request,
            "status": "PENDING",
            "result": None,
            "error": None
        }
        return task_id

    def update_task_status(self, task_id: str, status: str, result: Optional[Any] = None, error: Optional[str] = None):
        if task_id in self._tasks:
            self._tasks[task_id]["status"] = status
            if result is not None:
                self._tasks[task_id]["result"] = result
            if error is not None:
                self._tasks[task_id]["error"] = error

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        return self._tasks.get(task_id)
