import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

def get_researcher_node(llm_model_name: str = 'gemini-3.5-flash-lite'):
    llm = ChatGoogleGenerativeAI(model=llm_model_name, temperature=0.2)
    
    prompt = ChatPromptTemplate.from_messages([
        ('system', "You are the NEXUS Researcher Agent. Your specialty is gathering context, summarizing documents, conducting mock/live searches, and consolidating findings.\nProvide exhaustive, structured, and informative reference responses."),
        ('user', "User Request: {user_request}\n\nCurrent Execution Plan: {execution_plan}\n\nResearch Task: Conduct deep research on this topic and output a polished research briefing:")
    ])
    
    def researcher_node(state):
        user_req = state.get("user_request", "")
        plan = state.get("execution_plan", [])
        logs = state.get("execution_log", [])
        outputs = state.get("agent_outputs", {})
        completed = state.get("completed_agents", [])
        
        # Invoke LLM for research synthesis
        chain = prompt | llm
        response = chain.invoke({
            "user_request": user_req,
            "execution_plan": plan
        })
        
        research_briefing = response.content
        outputs["researcher"] = {"briefing": research_briefing}
        
        new_log = "Researcher agent completed research synthesis and updated agent outputs."
        return {
            "agent_outputs": outputs,
            "completed_agents": completed + ["researcher"],
            "execution_log": logs + [new_log],
            "current_agent": "supervisor"
        }
        
    return researcher_node
