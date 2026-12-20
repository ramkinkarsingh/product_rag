"""Wires the nodes into a bounded agentic RAG graph."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

import config
from agents import (
    finalise,
    generate,
    grade_context,
    human_review,
    input_guardrail,
    output_guardrail,
    research_agent,
    rerank_node,
)
from state import RAGState


def after_input(state: RAGState) -> str:
    return "allowed" if state["input_allowed"] else "blocked"


def after_grade(state: RAGState) -> str:
    if state["grade"] == "INSUFFICIENT" and state["attempts"] < config.MAX_RESEARCH_ROUNDS:
        return "retry"
    return "answer"


def after_output(state: RAGState) -> str:
    return "needs_review" if state["needs_review"] else "passed"


def build_graph():
    graph = StateGraph(RAGState)
    for name, function in [
        ("input_guardrail", input_guardrail),
        ("research_agent", research_agent),
        ("rerank", rerank_node),
        ("grade_context", grade_context),
        ("generate", generate),
        ("output_guardrail", output_guardrail),
        ("human_review", human_review),
        ("finalise", finalise),
    ]:
        graph.add_node(name, function)

    graph.add_edge(START, "input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail",
        after_input,
        {"allowed": "research_agent", "blocked": END},
    )
    graph.add_edge("research_agent", "rerank")
    graph.add_edge("rerank", "grade_context")
    graph.add_conditional_edges(
        "grade_context",
        after_grade,
        {"retry": "research_agent", "answer": "generate"},
    )
    graph.add_edge("generate", "output_guardrail")
    graph.add_conditional_edges(
        "output_guardrail",
        after_output,
        {"needs_review": "human_review", "passed": "finalise"},
    )
    graph.add_edge("human_review", END)
    graph.add_edge("finalise", END)

    return graph.compile(
        checkpointer=MemorySaver(),
        interrupt_before=["human_review"],
    )
