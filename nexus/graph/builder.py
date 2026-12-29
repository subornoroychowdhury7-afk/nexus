from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

try:
    from nexus.graph.state import NexusState
    from nexus.agents.supervisor import get_supervisor_node
    from nexus.agents.researcher import get_researcher_node
    from nexus.agents.analyst import get_analyst_node
    from nexus.agents.reviewer import get_reviewer_node
except ModuleNotFoundError:
    from NEXUS.nexus.graph.state import NexusState
    from NEXUS.nexus.agents.supervisor import get_supervisor_node
    from NEXUS.nexus.agents.researcher import get_researcher_node
    from NEXUS.nexus.agents.analyst import get_analyst_node
    from NEXUS.nexus.agents.reviewer import get_reviewer_node

def compile_nexus_graph(llm_model_name: str = "gemini-3.5-flash-lite"):
    # Initialize worker and supervisor nodes
    supervisor_node = get_supervisor_node(llm_model_name)
    researcher_node = get_researcher_node(llm_model_name)
    analyst_node = get_analyst_node(llm_model_name)
    reviewer_node = get_reviewer_node(llm_model_name)

    # Instantiate StateGraph with schema
    workflow = StateGraph(NexusState)

    # Add processing nodes
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("reviewer", reviewer_node)

    # Define connections
    workflow.add_edge(START, "supervisor")
    workflow.add_edge("researcher", "supervisor")
    workflow.add_edge("analyst", "supervisor")
    workflow.add_edge("reviewer", "supervisor")

    # Configure dynamic conditional routing
    def router_condition(state):
        next_dest = state.get("current_agent", "supervisor")
        if next_dest in ["researcher", "analyst", "reviewer"]:
            return next_dest
        return END

    workflow.add_conditional_edges(
        "supervisor",
        router_condition,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "reviewer": "reviewer",
            "__end__": END
        }
    )

    # Initialize in-memory persistent checkpointer for workflow interruption
    checkpointer = MemorySaver()

    # Compile workflow with an interrupt BEFORE entering the reviewer node
    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["reviewer"]
    )
