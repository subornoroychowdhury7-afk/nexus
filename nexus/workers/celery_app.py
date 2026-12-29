import os
from celery import Celery

# Initialize Celery using Environment-based Redis and PostgreSQL settings
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DATABASE_URL = os.getenv("DATABASE_URL", "db+postgresql://postgres:postgres@localhost:5432/nexus_tasks")

celery_app = Celery(
    "nexus_tasks",
    broker=REDIS_URL,
    backend=DATABASE_URL
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=300,
)

@celery_app.task(bind=True, max_retries=3)
def run_nexus_orchestration_task(self, user_request: str):
    """Production asynchronous Celery task to execute the LangGraph pipeline."""
    from NEXUS.nexus.graph.builder import compile_nexus_graph
    
    try:
        graph = compile_nexus_graph()
        initial_state = {
            "user_request": user_request,
            "messages": [],
            "execution_plan": [],
            "current_agent": "supervisor",
            "agent_outputs": {},
            "completed_agents": [],
            "pending_tasks": [],
            "task_status": {},
            "review_status": "pending",
            "human_feedback": None,
            "execution_log": [],
            "final_report": None
        }
        
        # Execute complete pipeline synchronously within Celery worker context
        final_state = graph.invoke(initial_state)
        return {
            "status": "SUCCESS",
            "final_report": final_state.get("final_report"),
            "execution_log": final_state.get("execution_log", [])
        }
    except Exception as exc:
        # Self retry with exponential backoff on transient failures
        raise self.retry(exc=exc, countdown=10)
