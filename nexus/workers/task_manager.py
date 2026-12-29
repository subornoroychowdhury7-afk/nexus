import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class NexusTaskManager:
    """In-process task registry for the Streamlit demo.

    It is not a distributed queue; records disappear when the app process restarts.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._tasks = {}
                cls._instance._tasks_lock = threading.RLock()
        return cls._instance

    def create_task(
        self, user_request: str, metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        task_id = f"task_{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        with self._tasks_lock:
            self._tasks[task_id] = {
                "task_id": task_id,
                "user_request": user_request,
                "status": "PENDING",
                "result": None,
                "error": None,
                "metadata": metadata or {},
                "created_at": now,
                "updated_at": now,
            }
        return task_id

    def update_task_status(
        self,
        task_id: str,
        status: str,
        result: Optional[Any] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._tasks_lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task["status"] = status
            task["updated_at"] = datetime.now(timezone.utc).isoformat()
            if result is not None:
                task["result"] = result
            if error is not None:
                task["error"] = error

    def get_task(self, task_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not task_id:
            return None
        with self._tasks_lock:
            task = self._tasks.get(task_id)
            return dict(task) if task is not None else None

    def list_tasks(self, limit: int = 50):
        with self._tasks_lock:
            tasks = list(self._tasks.values())
        return list(reversed(tasks[-max(1, int(limit)):]))
