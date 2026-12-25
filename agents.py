"""LangGraph nodes."""

import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

import config
from guardrails import check_input, grounding_score, mask_pii
from rerank import rerank
from state import RAGState
from tools import search_product_docs


def input_guardrail(state: RAGState) -> dict:
    verdict = check_input(state["question"])
    if not verdict.get("allowed"):
        return {
            "input_allowed": False,
            "block_reason": verdict.get("reason", ""),
            "final_answer": "Sorry, I can only answer questions about FlowDesk.",
            "steps": [f"INPUT_GUARDRAIL: blocked ({verdict.get('reason', '')})"],
        }
    intent = verdict.get("sensitive_intent", "none")
    return {
        "input_allowed": True,
        "sensitive_intent": intent,
        "steps": [f"INPUT_GUARDRAIL: allowed, intent={intent}"],
    }


RESEARCH_PROMPT = """You are a research agent for FlowDesk's internal documents.
Plan the searches needed to answer the question. Call search_product_docs one or more
times with short, specific queries and the right doc_type. Questions that combine a
target with an actual, or a request with a roadmap date, need searches in more than
one document. Stop calling tools when you have searched everything needed."""


def research_agent(state: RAGState) -> dict:
    llm = ChatOpenAI(model=config.AGENT_MODEL, temperature=0).bind_tools([search_product_docs])
    task = f"Question: {state['question']}"
    if state.get("grade_feedback"):
        task += (
            "\nThis is a retry. The context grader said: "
            f"{state['grade_feedback']}\n"
            f"Queries already run: {state.get('search_log', [])}\n"
            "Run materially new queries; do not repeat the previous searches."
        )

    messages = [SystemMessage(RESEARCH_PROMPT), HumanMessage(task)]
    found, log = [], []
    for _ in range(config.MAX_TOOL_CALLS):
        response = llm.invoke(messages)
        if not response.tool_calls:
            break
        messages.append(response)
        for call in response.tool_calls:
            chunks = search_product_docs.invoke(call["args"])
            found.extend(chunks)
            doc_type = call["args"].get("doc_type") or "all"
            log.append(f"{doc_type}: {call['args']['query']}")
            preview = [
                {"doc_type": chunk["doc_type"], "page": chunk["page"], "text": chunk["text"][:200]}
                for chunk in chunks
            ]
            messages.append(ToolMessage(
                content=json.dumps(preview),
                tool_call_id=call["id"],
            ))

    attempts = state.get("attempts", 0) + 1
    return {
        "candidates": found,
        "search_log": log,
        "attempts": attempts,
        "steps": [f"RESEARCH_AGENT round {attempts}: {len(log)} searches, {len(found)} chunks"],
    }


def rerank_node(state: RAGState) -> dict:
    context = rerank(state["question"], state["candidates"])
    return {
        "context": context,
        "steps": [f"RERANK: {len(state['candidates'])} candidates -> {len(context)} kept"],
    }


GRADE_PROMPT = """Decide whether the CONTEXT contains enough information to fully answer
the QUESTION. Return JSON only: {"grade": "SUFFICIENT"|"INSUFFICIENT", "missing": "..."}"""


def grade_context(state: RAGState) -> dict:
    blocks = []
    for index, chunk in enumerate(state["context"], start=1):
        blocks.append(
            f"[{index}] doc_type={chunk['doc_type']} date={chunk['doc_date']} "
            f"page={chunk['page']}\n{chunk['text']}"
        )
    prompt = (
        f"QUESTION:\n{state['question']}\n\n"
        f"CONTEXT:\n{chr(10).join(blocks)}"
    )
    llm = ChatOpenAI(
        model=config.GUARD_MODEL,
        temperature=0,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    try:
        raw = llm.invoke([SystemMessage(GRADE_PROMPT), HumanMessage(prompt)]).content
        verdict = json.loads(raw)
        grade = verdict.get("grade")
        if grade not in {"SUFFICIENT", "INSUFFICIENT"}:
            raise ValueError("invalid grade")
        feedback = verdict.get("missing", "")
    except Exception:
        # Grading is fail-open: retrieval/availability errors should not suppress an answer.
        grade = "SUFFICIENT"
        feedback = "grader parse error; treated as sufficient"
    return {
        "grade": grade,
        "grade_feedback": feedback,
        "steps": [f"GRADE_CONTEXT: {grade}; {feedback}"],
    }


ANSWER_PROMPT = """You answer questions about FlowDesk using ONLY the context.
Rules:
1. Cite every fact as [doc_type p.N].
2. If sources disagree, use the most recent doc_date and say that the older source is outdated.
3. If the context does not contain the answer, say so. Do not guess.
4. Never include personal contact details.
5. Roadmap items are plans unless the source says "Committed"."""


def generate(state: RAGState) -> dict:
    blocks = []
    for chunk in state["context"]:
        blocks.append(
            f"[{chunk['doc_type']} p.{chunk['page']} date={chunk['doc_date']}]\n{chunk['text']}"
        )
    llm = ChatOpenAI(model=config.AGENT_MODEL, temperature=0)
    response = llm.invoke([
        SystemMessage(ANSWER_PROMPT),
        HumanMessage(
            f"Question: {state['question']}\n\nContext:\n{chr(10).join(blocks)}"
        ),
    ])
    return {
        "draft_answer": response.content,
        "steps": ["GENERATE: draft written"],
    }


def output_guardrail(state: RAGState) -> dict:
    answer, pii_hits = mask_pii(state["draft_answer"])
    score, ungrounded = grounding_score(answer, state["context"], state["question"])
    needs_review = (
        state.get("sensitive_intent", "none") != "none"
        or score < config.GROUNDING_THRESHOLD
    )
    report = {
        "pii_masked": pii_hits,
        "grounding": round(score, 2),
        "ungrounded_numbers": ungrounded,
        "sensitive_intent": state.get("sensitive_intent", "none"),
    }
    return {
        "draft_answer": answer,
        "guardrail_report": report,
        "needs_review": needs_review,
        "steps": [f"OUTPUT_GUARDRAIL: {report}"],
    }


def human_review(state: RAGState) -> dict:
    review = state.get("review") or {}
    decision = review.get("decision")
    note = review.get("note", "")
    if decision == "approve":
        final = state["draft_answer"]
    elif decision == "edit":
        final = review.get("edited", state["draft_answer"])
    else:
        final = "Answer withheld by a reviewer."
        if note:
            final += f" Note: {note}"
    return {
        "final_answer": final,
        "steps": [f"HUMAN_REVIEW: {decision}"],
    }


def finalise(state: RAGState) -> dict:
    return {
        "final_answer": state["draft_answer"],
        "steps": ["FINALISE: auto-approved"],
    }
