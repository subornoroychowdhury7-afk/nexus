from typing import List, Literal

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


class SupervisorDecision(BaseModel):
    reasoning: str = Field(description="Justification for the routing selection.")
    execution_plan: List[str] = Field(description="The current ordered list of subtasks.")
    next_agent: Literal["researcher", "analyst", "reviewer", "__end__"] = Field(
        description="The next agent to execute, or __end__ only after reviewer approval."
    )


def get_supervisor_node(llm_model_name: str = "gemini-3.5-flash-lite"):
    llm = ChatGoogleGenerativeAI(model=llm_model_name, temperature=0.1)
    structured_llm = llm.with_structured_output(SupervisorDecision)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are the NEXUS Supervisor Agent and workflow router. Available "
                "nodes: researcher (domain research), analyst (quantitative analysis), "
                "reviewer (quality review). Create a practical plan and delegate one "
                "step at a time. Do not claim work was done unless it appears in the "
                "completed agents or outputs. The workflow must not end before the "
                "reviewer has approved the report. If review_status is needs_revision, "
                "use the review feedback and route to the specialist best suited to "
                "address the missing work, then send it for review again. If "
                "review_status is approved, choose __end__. Avoid repeating completed "
                "work without a reason.",
            ),
            (
                "user",
                "Original request: {user_request}\n\n"
                "Completed agents: {completed_agents}\n"
                "Pending tasks: {pending_tasks}\n"
                "Recent execution log: {execution_log}\n"
                "Review status: {review_status}\n"
                "Human/reviewer feedback: {human_feedback}\n\n"
                "Return the next routing decision and current execution plan.",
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

        decision = (prompt | structured_llm).invoke(
            {
                "user_request": user_req,
                "completed_agents": completed,
                "pending_tasks": pending,
                "execution_log": logs[-4:],
                "review_status": review_status,
                "human_feedback": human_feedback,
            }
        )

        # Keep the normal path deterministic: both specialist nodes run once
        # before quality review. If review requests changes, the LLM chooses
        # which specialist should revisit its work.
        if review_status == "approved":
            next_agent = "__end__"
        elif review_status == "needs_revision":
            if decision.next_agent in {"researcher", "analyst"}:
                next_agent = decision.next_agent
            else:
                next_agent = "analyst" if "analyst" in completed else "researcher"
        elif "researcher" not in completed:
            next_agent = "researcher"
        elif "analyst" not in completed:
            next_agent = "analyst"
        else:
            next_agent = "reviewer"

        new_log = f"Supervisor chose route: {next_agent}. Reason: {decision.reasoning}"
        return {
            "current_agent": next_agent,
            "execution_plan": decision.execution_plan,
            "pending_tasks": decision.execution_plan,
            "execution_log": logs + [new_log],
        }

    return supervisor_node
