from typing import TypedDict, List, Dict, Any, Optional
from typing_extensions import Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class NexusState(TypedDict):
    user_request: str
    messages: Annotated[List[BaseMessage], add_messages]
    execution_plan: List[str]
    current_agent: str
    agent_outputs: Dict[str, Any]
    completed_agents: List[str]
    pending_tasks: List[str]
    task_status: Dict[str, str]
    review_status: str
    human_feedback: Optional[str]
    reviewer_feedback: Optional[str]
    revision_stage: Optional[str]
    revision_count: int
    execution_log: List[str]
    final_report: Optional[str]
    memory_context: Optional[str]
    retrieved_memories: List[Dict[str, Any]]
