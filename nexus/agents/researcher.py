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
                "Separate established background knowledge from uncertainty.",
            ),
            (
                "user",
                "User request: {user_request}\n\n"
                "Current execution plan: {execution_plan}\n\n"
                "Research task: prepare a structured research briefing. State "
                "important assumptions and what would require external verification.",
            ),
        ]
    )

    def researcher_node(state):
        user_req = state.get("user_request", "")
        plan = state.get("execution_plan", [])
        logs = state.get("execution_log", [])
        outputs = state.get("agent_outputs", {})
        completed = state.get("completed_agents", [])

        response = (prompt | llm).invoke(
            {"user_request": user_req, "execution_plan": plan}
        )
        outputs["researcher"] = {"briefing": response.content}

        return {
            "agent_outputs": outputs,
            "completed_agents": completed + ["researcher"],
            "execution_log": logs + [
                "Researcher agent completed LLM-based synthesis and updated agent outputs."
            ],
            "current_agent": "supervisor",
            "review_status": "pending",
        }

    return researcher_node
