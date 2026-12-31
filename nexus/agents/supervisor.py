from typing import List, Literal

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


class SupervisorDecision(BaseModel):
    reasoning: str = Field(description="Justification for the proposed workflow plan.")
    execution_plan: List[str] = Field(description="The current ordered list of subtasks.")
    next_agent: Literal["researcher", "analyst", "reviewer", "__end__"] = Field(
        description="Suggested next node. Runtime correction routing is deterministic."
    )


def select_next_route(
    review_status: str,
    completed_agents: list[str],
    revision_stage: str = "",
) -> tuple[str, str]:
    """Select a deterministic route, ensuring both specialists see review corrections.

    A rejected report always gets a full Researcher -> Analyst -> Reviewer pass.
    The revision_stage marker survives the two specialist nodes so the supervisor
    cannot accidentally skip the Analyst after a Researcher revision.
    """
    if review_status == "approved":
        return "__end__", ""

    if review_status == "needs_revision":
        return "researcher", "researcher"

    if revision_stage == "researcher":
        return "analyst", "analyst"

    if revision_stage == "analyst":
        return "reviewer", ""

    if "researcher" not in completed_agents:
        return "researcher", ""

    if "analyst" not in completed_agents:
        return "analyst", ""

    return "reviewer", ""


def get_supervisor_node(llm_model_name: str = "gemini-3.5-flash-lite"):
    llm = ChatGoogleGenerativeAI(model=llm_model_name, temperature=0.1)
    structured_llm = llm.with_structured_output(SupervisorDecision)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are the NEXUS Supervisor Agent and workflow planner. Available "
                "nodes: researcher (domain research), analyst (quantitative analysis), "
                "reviewer (quality review). Create a practical plan and explain the "
                "next work needed. Do not claim work was done unless it appears in the "
                "completed agents or outputs. The runtime enforces a deterministic "
                "revision sequence: after a rejection, both Researcher and Analyst "
                "must revisit the report with the review feedback before another "
                "Reviewer check. Do not suggest skipping either specialist. The "
                "workflow may end only after reviewer approval.",
            ),
            (
                "user",
                "Original request: {user_request}\n\n"
                "Completed agents: {completed_agents}\n"
                "Revision stage: {revision_stage}\n"
                "Revision count: {revision_count}\n"
                "Previous reviewer feedback: {reviewer_feedback}\n"
                "Pending tasks: {pending_tasks}\n"
                "Recent execution log: {execution_log}\n"
                "Review status: {review_status}\n"
                "Human guidance: {human_feedback}\n\n"
                "Return the current execution plan and a suggested next route.",
            ),
        ]
    )

    def supervisor_node(state):
        user_req = state.get("user_request", "")
        completed = state.get("completed_agents", [])
        pending = state.get("pending_tasks", [])
        logs = state.get("execution_log", [])
        review_status = state.get("review_status", "pending")
        human_feedback = state.get("human_feedback") or "None"
        reviewer_feedback = state.get("reviewer_feedback") or "No previous reviewer feedback."
        revision_stage = state.get("revision_stage") or ""
        revision_count = int(state.get("revision_count", 0) or 0)

        decision = (prompt | structured_llm).invoke(
            {
                "user_request": user_req,
                "completed_agents": completed,
                "pending_tasks": pending,
                "execution_log": logs[-6:],
                "review_status": review_status,
                "human_feedback": human_feedback,
                "reviewer_feedback": reviewer_feedback,
                "revision_stage": revision_stage or "none",
                "revision_count": revision_count,
            }
        )

        next_agent, next_revision_stage = select_next_route(
            review_status=review_status,
            completed_agents=completed,
            revision_stage=revision_stage,
        )
        if review_status == "needs_revision" and not revision_stage:
            revision_count += 1

        if review_status == "needs_revision":
            route_reason = (
                f"Starting revision cycle {revision_count}: send reviewer feedback "
                "to Researcher, then Analyst, before the next review."
            )
        elif revision_stage == "researcher":
            route_reason = "Researcher revision is complete; Analyst must integrate the updated briefing."
        elif revision_stage == "analyst":
            route_reason = "Both specialists have revised the report; return it to Reviewer."
        elif next_agent == "reviewer":
            route_reason = "Both specialist agents have completed their work; send it for quality review."
        elif next_agent == "__end__":
            route_reason = "Reviewer approved the report."
        else:
            route_reason = f"Run the next required specialist: {next_agent}."

        new_log = f"Supervisor chose route: {next_agent}. Reason: {route_reason}"
        return {
            "current_agent": next_agent,
            "execution_plan": decision.execution_plan,
            "pending_tasks": decision.execution_plan,
            "execution_log": logs + [new_log],
            "revision_stage": next_revision_stage,
            "revision_count": revision_count,
            "final_report": None if review_status == "needs_revision" else state.get("final_report"),
        }

    return supervisor_node
