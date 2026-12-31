from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


def get_researcher_node(llm_model_name: str = "gemini-3.5-flash-lite"):
    llm = ChatGoogleGenerativeAI(model=llm_model_name, temperature=0.2)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are the NEXUS Researcher Agent. Your specialty is gathering "
                "context, summarizing supplied material, and identifying evidence "
                "gaps. No live web-search tool is connected yet, so do not claim to "
                "have searched the live web or cite sources you have not been given. "
                "Separate established background knowledge from uncertainty. "
                "Treat retrieved memories as contextual reference, not unquestionable "
                "truth. When previous reviewer feedback is supplied, treat every "
                "actionable item as a required correction: add the missing material "
                "explicitly to your briefing, rather than merely saying it was considered. "
                "Do not claim a correction or verification that you did not perform.",
            ),
            (
                "user",
                "User request: {user_request}\n\n"
                "Current execution plan: {execution_plan}\n\n"
                "Original human guidance: {human_feedback}\n\n"
                "Previous Reviewer feedback to address explicitly (if any):\n"
                "{reviewer_feedback}\n\n"
                "Revision cycle: {revision_count}\n\n"
                "Relevant approved memories (may be empty):\n{memory_context}\n\n"
                "Research task: prepare or revise a structured research briefing. "
                "On a revision, work through each reviewer comment and add the "
                "corresponding factual or methodological detail to the briefing. "
                "State assumptions and what requires external verification. "
                "Briefly identify any prior memory that materially informed the work.",
            ),
        ]
    )

    def researcher_node(state):
        user_req = state.get("user_request", "")
        plan = state.get("execution_plan", [])
        memory_context = state.get("memory_context") or "No relevant approved memories retrieved."
        human_feedback = state.get("human_feedback") or "No additional human guidance."
        reviewer_feedback = state.get("reviewer_feedback") or "No previous reviewer feedback; this is the initial briefing."
        revision_count = int(state.get("revision_count", 0) or 0)
        logs = state.get("execution_log", [])
        outputs = dict(state.get("agent_outputs", {}))
        completed = list(state.get("completed_agents", []))

        response = (prompt | llm).invoke(
            {
                "user_request": user_req,
                "execution_plan": plan,
                "memory_context": memory_context,
                "human_feedback": human_feedback,
                "reviewer_feedback": reviewer_feedback,
                "revision_count": revision_count,
            }
        )
        outputs["researcher"] = {"briefing": response.content}

        return {
            "agent_outputs": outputs,
            "completed_agents": completed + ["researcher"],
            "execution_log": logs + [
                "Researcher agent completed LLM-based synthesis with retrieved memory context and reviewer corrections."
                if revision_count
                else "Researcher agent completed LLM-based synthesis with retrieved memory context."
            ],
            "current_agent": "supervisor",
            "review_status": "pending",
        }

    return researcher_node
