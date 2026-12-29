import os
from typing import List, Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Define Pydantic schema for the Supervisor's structured decision
class SupervisorDecision(BaseModel):
    reasoning: str = Field(description="Justification for routing selection")
    execution_plan: List[str] = Field(description="Updated list of remaining subtasks")
    next_agent: Literal["researcher", "analyst", "reviewer", "__end__"] = Field(
        description="Select the next agent to route to, or '__end__' if everything is complete"
    )

def get_supervisor_node(llm_model_name: str = "gemini-3.5-flash-lite"):
    llm = ChatGoogleGenerativeAI(model=llm_model_name, temperature=0.1)
    structured_llm = llm.with_structured_output(SupervisorDecision)
    
    prompt = ChatPromptTemplate.from_messages([
        ('system', "You are the NEXUS Supervisor Agent, the principal orchestrator.\nYour mission is to analyze the original user request, trace overall execution status, maintain a progressive subtask roadmap, and delegate to the most appropriate next node.\n\nAvailable nodes:\n- 'researcher': Select for web search, domain-specific data scraping, context gather or reference work.\n- 'analyst': Select for CSV data processing, ML, statistics, model calculations or matplotlib chart plotting.\n- 'reviewer': Select to examine final agent responses or generated reports to approve or revisions.\n- '__end__': Select ONLY when all plans are thoroughly fulfilled and quality assurance has approved the final report.\n\nAlways output a structured response containing your reasoning, revised plan, and the next node name."),
        ('user', "Original Request: {user_request}\n\nExecution Status:\nCompleted Agents: {completed_agents}\nPending Tasks: {pending_tasks}\nLast Action Log: {execution_log}\n\nReview Status: {review_status}\n\nRouting Decision:")
    ])
    
    def supervisor_node(state):
        user_req = state.get("user_request", "")
        completed = state.get("completed_agents", [])
        pending = state.get("pending_tasks", [])
        logs = state.get("execution_log", [])
        rev_status = state.get("review_status", "pending")
        
        # Invoke the structured chain
        chain = prompt | structured_llm
        decision = chain.invoke({
            "user_request": user_req,
            "completed_agents": completed,
            "pending_tasks": pending,
            "execution_log": logs[-2:] if len(logs) > 1 else logs,
            "review_status": rev_status
        })
        
        # Update State parameters safely
        new_log = f"Supervisor chose route: {decision.next_agent}. Reason: {decision.reasoning}"
        return {
            "current_agent": decision.next_agent,
            "execution_plan": decision.execution_plan,
            "pending_tasks": decision.execution_plan,
            "execution_log": logs + [new_log]
        }
        
    return supervisor_node
