"""FlowDesk RAG API — Vercel serverless entrypoint.

Run locally:  python main.py
API usage:    POST /ask  {"question": "What does the Growth plan cost?"}
"""

import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pipeline import build_graph

app = FastAPI(title="FlowDesk RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


class QuestionRequest(BaseModel):
    question: str
    auto_approve: bool = True


class AnswerResponse(BaseModel):
    answer: str
    steps: list[str]
    searches: list[str]
    needs_review: bool = False
    draft_answer: str = ""
    guardrail_report: dict = {}


@app.get("/")
def health():
    return {"status": "ok", "service": "FlowDesk RAG API"}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    try:
        graph = get_graph()
        thread_config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        initial = {
            "question": request.question,
            "attempts": 0,
            "candidates": [],
            "search_log": [],
            "steps": [],
        }

        graph.invoke(initial, thread_config)
        state = graph.get_state(thread_config)

        if state.next and "human_review" in state.next:
            values = state.values
            if request.auto_approve:
                graph.update_state(thread_config, {"review": {"decision": "approve", "note": "auto-approved via API"}})
                graph.invoke(None, thread_config)
                state = graph.get_state(thread_config)
            else:
                return AnswerResponse(
                    answer="",
                    steps=values.get("steps", []),
                    searches=values.get("search_log", []),
                    needs_review=True,
                    draft_answer=values.get("draft_answer", ""),
                    guardrail_report=values.get("guardrail_report", {}),
                )

        values = state.values
        return AnswerResponse(
            answer=values.get("final_answer", ""),
            steps=values.get("steps", []),
            searches=values.get("search_log", []),
        )
    except Exception as e:
        msg = str(e)
        if "401" in msg or "AuthenticationError" in msg or "Incorrect API key" in msg:
            raise HTTPException(status_code=503, detail="OpenAI API key is invalid or not set. Update OPENAI_API_KEY in Vercel environment variables.")
        raise HTTPException(status_code=500, detail=msg)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
