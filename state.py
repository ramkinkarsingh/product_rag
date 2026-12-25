"""State shared by every LangGraph node."""

import operator
from typing import Annotated, Any, TypedDict


class RAGState(TypedDict, total=False):
    question: str
    input_allowed: bool
    block_reason: str
    sensitive_intent: str
    candidates: Annotated[list[dict], operator.add]
    search_log: Annotated[list[str], operator.add]
    attempts: int
    context: list[dict]
    grade: str
    grade_feedback: str
    draft_answer: str
    guardrail_report: dict[str, Any]
    needs_review: bool
    review: dict[str, str]
    final_answer: str
    steps: Annotated[list[str], operator.add]

