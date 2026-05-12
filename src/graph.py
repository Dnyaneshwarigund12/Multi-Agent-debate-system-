from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END
from src.agents import run_synthesizer, run_skeptic, run_judge

# Define the state for the graph
class AgentState(TypedDict):
    query: str
    retrieved_docs: list
    current_answer: str
    skeptic_critique: str
    revision_count: int
    max_revisions: int
    debate_history: str
    final_answer: str

def synthesizer_node(state: AgentState):
    """Generates or revises the answer."""
    query = state["query"]
    docs = state["retrieved_docs"]
    critique = state.get("skeptic_critique", "")
    history = state.get("debate_history", "")
    
    new_answer = run_synthesizer(query, docs, critique)
    
    new_history = history + f"\n\nSynthesizer:\n{new_answer}"
    
    return {
        "current_answer": new_answer,
        "debate_history": new_history
    }

def skeptic_node(state: AgentState):
    """Critiques the synthesizer's answer."""
    query = state["query"]
    docs = state["retrieved_docs"]
    answer = state["current_answer"]
    history = state.get("debate_history", "")
    
    critique = run_skeptic(query, docs, answer)
    
    new_history = history + f"\n\nSkeptic:\n{critique}"
    
    return {
        "skeptic_critique": critique,
        "debate_history": new_history,
        "revision_count": state["revision_count"] + 1
    }

def judge_node(state: AgentState):
    """Finalizes the response."""
    query = state["query"]
    history = state["debate_history"]
    
    final_ans = run_judge(query, history)
    
    return {
        "final_answer": final_ans
    }

def should_continue(state: AgentState):
    """Determines if the debate should continue or go to the judge."""
    critique = state["skeptic_critique"]
    
    if "EVALUATION: PERFECT" in critique:
        return "judge"
    
    if state["revision_count"] >= state["max_revisions"]:
        return "judge"
        
    return "synthesizer"

def create_debate_graph():
    """Builds and compiles the LangGraph workflow."""
    workflow = StateGraph(AgentState)
    
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.add_node("skeptic", skeptic_node)
    workflow.add_node("judge", judge_node)
    
    workflow.set_entry_point("synthesizer")
    
    workflow.add_edge("synthesizer", "skeptic")
    
    workflow.add_conditional_edges(
        "skeptic",
        should_continue,
        {
            "judge": "judge",
            "synthesizer": "synthesizer"
        }
    )
    
    workflow.add_edge("judge", END)
    
    return workflow.compile()
