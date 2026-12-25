# Assignment 2: Agentic RAG with LangGraph

This folder implements the FlowDesk product assistant described in the assignment.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Set OPENAI_API_KEY in .env
python ingest.py
python main.py "What does the Growth plan cost?"
```

Do not commit `.env`, `.venv/`, or `chroma_db/`.

## Run

```bash
python main.py "Are we on track to hit the AI resolution rate target?"
python main.py --stream "What is the maximum refund..."
python main.py --auto-approve "Can we give a non-profit startup 70% off?"
```

Set `USE_RERANKER=False` in `config.py` for the reranker baseline run.

## Graph

The graph runs input guardrail -> research agent -> rerank -> context grader -> generate
-> output guardrail -> optional human review -> finalise/END. The context retry loop is
bounded by `MAX_RESEARCH_ROUNDS`.

