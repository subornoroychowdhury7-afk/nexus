import os
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

class ReviewerDecision(BaseModel):
    review_status: Literal["approved", "needs_revision"] = Field(
        description="Choose 'approved' if results meet quality thresholds, otherwise 'needs_revision'"
    )
    feedback: str = Field(description="Detailed, actionable review notes for the team or final system delivery summary")
    consolidated_report: str = Field(description="The final aggregated report ready for the user, combining findings")

def get_reviewer_node(llm_model_name: str = 'gemini-3.5-flash-lite'):
    llm = ChatGoogleGenerativeAI(model=llm_model_name, temperature=0.1)
    structured_llm = llm.with_structured_output(ReviewerDecision)
    
    prompt = ChatPromptTemplate.from_messages([
        ('system', "You are the NEXUS Quality Assurance Reviewer Agent. Your mission is to consolidate outputs from all active agents, compare results with the original user request, check for precision, and decide whether to sign off (approve) or send back for revisions."),
        ('user', "Original Request: {user_request}\n\nCompiled Outputs:\nResearcher briefing: {researcher_out}\n\nAnalyst data: {analyst_out}\n\nReview decision & consolidated report formatting:")
    ])
    
    def reviewer_node(state):
        user_req = state.get("user_request", "")
        outputs = state.get("agent_outputs", {})
        logs = state.get("execution_log", [])
        completed = state.get("completed_agents", [])
        
        researcher_out = outputs.get("researcher", {}).get("briefing", "No researcher data.")
        analyst_out = outputs.get("analyst", {}).get("analysis", "No analyst data.")
        
        chain = prompt | structured_llm
        decision = chain.invoke({
            "user_request": user_req,
            "researcher_out": researcher_out,
            "analyst_out": analyst_out
        })
        
        new_log = f"Reviewer completed evaluation. Status: {decision.review_status}. Feedback: {decision.feedback[:100]}..."
        
        return {
            "review_status": decision.review_status,
            "human_feedback": decision.feedback,
            "final_report": decision.consolidated_report,
            "completed_agents": completed + ["reviewer"],
            "execution_log": logs + [new_log],
            "current_agent": "supervisor"
        }
        
    return reviewer_node
