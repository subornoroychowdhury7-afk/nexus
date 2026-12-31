from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


def get_analyst_node(llm_model_name: str = "gemini-3.5-flash-lite"):
    llm = ChatGoogleGenerativeAI(model=llm_model_name, temperature=0.1)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are the NEXUS Analyst Agent. Your specialty is quantitative "
                "reasoning, statistical methods, and explaining analytical approaches. "
                "No dataset-execution tool or CSV upload has been connected yet. "
                "Do not claim to have computed statistics, trained a model, or inspected "
                "a file unless actual data and computed outputs are supplied. Treat "
                "retrieved memories as contextual reference, not experimental evidence. "
                "When previous reviewer feedback is supplied, incorporate every "
                "actionable correction directly into your analysis. Do not merely "
                "acknowledge the comments: write the missing baselines, leakage controls, "
                "validation strategy, metrics, or other requested content explicitly.",
            ),
            (
                "user",
                "User request: {user_request}\n\n"
                "Researcher output context (including any revised briefing):\n{research_context}\n\n"
                "Original human guidance: {human_feedback}\n\n"
                "Previous Reviewer feedback to address explicitly (if any):\n"
                "{reviewer_feedback}\n\n"
                "Revision cycle: {revision_count}\n\n"
                "Relevant approved memories (may be empty):\n{memory_context}\n\n"
                "Analysis task: explain the relevant quantitative analysis, identify "
                "data requirements, and distinguish proposed methods from computed results. "
                "Address each reviewer correction with concrete methodology. State when "
                "a prior memory materially informs your analysis.",
            ),
        ]
    )

    def analyst_node(state):
        user_req = state.get("user_request", "")
        outputs = dict(state.get("agent_outputs", {}))
        logs = state.get("execution_log", [])
        completed = list(state.get("completed_agents", []))

        research_context = outputs.get("researcher", {}).get(
            "briefing", "No prior researcher context available."
        )
        memory_context = state.get("memory_context") or "No relevant approved memories retrieved."
        human_feedback = state.get("human_feedback") or "No additional human guidance."
        reviewer_feedback = state.get("reviewer_feedback") or "No previous reviewer feedback; this is the initial analysis."
        revision_count = int(state.get("revision_count", 0) or 0)
        response = (prompt | llm).invoke(
            {
                "user_request": user_req,
                "research_context": research_context,
                "memory_context": memory_context,
                "human_feedback": human_feedback,
                "reviewer_feedback": reviewer_feedback,
                "revision_count": revision_count,
            }
        )
        outputs["analyst"] = {"analysis": response.content}

        return {
            "agent_outputs": outputs,
            "completed_agents": completed + ["analyst"],
            "execution_log": logs + [
                "Analyst agent completed LLM-based quantitative reasoning with reviewer corrections."
                if revision_count
                else "Analyst agent completed LLM-based quantitative reasoning with retrieved memory context."
            ],
            "current_agent": "supervisor",
            "review_status": "pending",
        }

    return analyst_node
