from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


class ReviewerDecision(BaseModel):
    review_status: Literal["approved", "needs_revision"] = Field(
        description="Approve only if the report addresses the request and its claims are adequately supported."
    )
    feedback: str = Field(
        description="Actionable quality review notes, including missing evidence or requested corrections."
    )
    consolidated_report: str = Field(
        description="The final aggregated report. State limitations and do not invent sources or measurements."
    )


def get_reviewer_node(llm_model_name: str = "gemini-3.5-flash-lite"):
    llm = ChatGoogleGenerativeAI(model=llm_model_name, temperature=0.1)
    structured_llm = llm.with_structured_output(ReviewerDecision)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are the NEXUS Quality Assurance Reviewer Agent. Compare agent "
                "outputs with the original request. Check completeness, consistency, "
                "unsupported claims and limitations. Do not claim that a source was "
                "searched or a dataset analyzed unless the supplied outputs demonstrate "
                "it. Consider human guidance carefully. Approve only when the available "
                "evidence supports the report. If important work is missing, return "
                "needs_revision and explain precisely what is missing.",
            ),
            (
                "user",
                "Original request: {user_request}\n\n"
                "Researcher briefing:\n{researcher_out}\n\n"
                "Analyst findings:\n{analyst_out}\n\n"
                "Human review guidance:\n{human_feedback}\n\n"
                "Return a structured review decision and consolidated report.",
            ),
        ]
    )

    def reviewer_node(state):
        user_req = state.get("user_request", "")
        outputs = state.get("agent_outputs", {})
        logs = state.get("execution_log", [])
        completed = state.get("completed_agents", [])

        researcher_out = outputs.get("researcher", {}).get(
            "briefing", "No researcher output was supplied."
        )
        analyst_out = outputs.get("analyst", {}).get(
            "analysis", "No analyst output was supplied."
        )
        human_feedback = state.get("human_feedback") or "No additional human guidance."

        decision = (prompt | structured_llm).invoke(
            {
                "user_request": user_req,
                "researcher_out": researcher_out,
                "analyst_out": analyst_out,
                "human_feedback": human_feedback,
            }
        )

        new_log = (
            f"Reviewer completed quality review. Status: {decision.review_status}. "
            f"Feedback: {decision.feedback[:180]}"
        )
        return {
            "review_status": decision.review_status,
            "human_feedback": decision.feedback,
            "final_report": decision.consolidated_report,
            "completed_agents": completed + ["reviewer"],
            "execution_log": logs + [new_log],
            "current_agent": "supervisor",
        }

    return reviewer_node
