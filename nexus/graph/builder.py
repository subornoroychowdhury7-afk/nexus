from langgraph.graph import END, START, StateGraph

try:
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

from nexus.graph.state import NexusState
from nexus.agents.supervisor import get_supervisor_node
from nexus.agents.researcher import get_researcher_node
from nexus.agents.analyst import get_analyst_node
from nexus.agents.reviewer import get_reviewer_node


def compile_nexus_graph(llm_model_name: str = "gemini-2.5-flash"):
    """Build NEXUS with an in-process reviewer checkpoint.

    InMemorySaver survives Streamlit reruns while the cached graph remains alive,
    but it is not durable across process restarts.
    """
    workflow = StateGraph(NexusState)
    workflow.add_node("supervisor", get_supervisor_node(llm_model_name))
    workflow.add_node("researcher", get_researcher_node(llm_model_name))
    workflow.add_node("analyst", get_analyst_node(llm_model_name))
    workflow.add_node("reviewer", get_reviewer_node(llm_model_name))

    workflow.add_edge(START, "supervisor")
    workflow.add_edge("researcher", "supervisor")
    workflow.add_edge("analyst", "supervisor")
    workflow.add_edge("reviewer", "supervisor")

    def route_from_supervisor(state: NexusState):
        destination = state.get("current_agent", "supervisor")
        if destination in {"researcher", "analyst", "reviewer"}:
            return destination
        if destination == "__end__":
            return END
        raise ValueError(f"Supervisor returned an invalid route: {destination}")

    workflow.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "reviewer": "reviewer",
            END: END,
        },
    )

    checkpointer = InMemorySaver()
    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["reviewer"],
    )
