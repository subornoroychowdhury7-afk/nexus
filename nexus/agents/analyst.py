import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

def get_analyst_node(llm_model_name: str = 'gemini-3.5-flash-lite'):
    llm = ChatGoogleGenerativeAI(model=llm_model_name, temperature=0.1)
    
    prompt = ChatPromptTemplate.from_messages([
        ('system', "You are the NEXUS Analyst Agent. Your specialty is analyzing structured data, executing algorithmic/statistical processing, and explaining complex systems quantitatively."),
        ('user', "User Request: {user_request}\n\nResearcher Output Context: {research_context}\n\nAnalysis Task: Process the mathematical, quantitative, or scientific implications of this data and return your analytical findings:")
    ])
    
    def analyst_node(state):
        user_req = state.get("user_request", "")
        outputs = state.get("agent_outputs", {})
        logs = state.get("execution_log", [])
        completed = state.get("completed_agents", [])
        
        research_context = outputs.get("researcher", {}).get("briefing", "No prior researcher context available.")
        
        # Invoke analytical chain
        chain = prompt | llm
        response = chain.invoke({
            "user_request": user_req,
            "research_context": research_context
        })
        
        analysis_report = response.content
        outputs["analyst"] = {"analysis": analysis_report}
        
        new_log = "Analyst agent completed quantitative evaluation and updated agent outputs."
        return {
            "agent_outputs": outputs,
            "completed_agents": completed + ["analyst"],
            "execution_log": logs + [new_log],
            "current_agent": "supervisor"
        }
        
    return analyst_node
