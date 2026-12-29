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
                "You may receive retrieved memories from previously approved NEXUS "
                "reports. Treat them as contextual reference, not unquestionable truth; "
                "check relevance, avoid copying unsupported claims, and prefer the "
                "current user request when memories conflict with it.",
            ),
            (
                "user",
                "User request: {user_request}\n\n"
                "Current execution plan: {execution_plan}\n\n"
                "Relevant approved memories (may be empty):\n{memory_context}\n\n"
                "Research task: prepare a structured research briefing. State "
                "important assumptions and what would require external verification. "
                "Briefly identify any prior memory that materially informed the work.",
            ),
        ]
    )

    def researcher_node(state):
        user_req = state.get("user_request", "")
        plan = state.get("execution_plan", [])
        memory_context = state.get("memory_context") or "No relevant approved memories retrieved."
        logs = state.get("execution_log", [])
        outputs = state.get("agent_outputs", {})
        completed = state.get("completed_agents", [])

        response = (prompt | llm).invoke(
            {
                "user_request": user_req,
                "execution_plan": plan,
                "memory_context": memory_context,
            }
        )
        outputs["researcher"] = {"briefing": response.content}

        return {
            "agent_outputs": outputs,
            "completed_agents": completed + ["researcher"],
            "execution_log": logs + [
                "Researcher agent completed LLM-based synthesis with retrieved memory context."
            ],
            "current_agent": "supervisor",
            "review_status": "pending",
        }

    return researcher_node
