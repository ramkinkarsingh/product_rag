"""Every setting used by the application lives here."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "flowdesk_docs"

DOCUMENTS = {
    "01_FlowDesk_PRD_v3.0.pdf": {"doc_type": "prd", "doc_date": "2026-07-22"},
    "02_FlowDesk_Pricing_and_Packaging_2026.pdf": {"doc_type": "pricing", "doc_date": "2026-07-01"},
    "03_FlowDesk_Release_Notes_and_Roadmap.pdf": {"doc_type": "releases", "doc_date": "2026-10-02"},
    "04_Competitive_Analysis_Q1_2026.pdf": {"doc_type": "competitive", "doc_date": "2026-03-10"},
    "05_Customer_Insights_Q3_2026.pdf": {"doc_type": "insights", "doc_date": "2026-10-05"},
}
DOC_TYPES = sorted({metadata["doc_type"] for metadata in DOCUMENTS.values()})

AGENT_MODEL = "gpt-4o-mini"
GUARD_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
SEARCH_TOP_K = 8
RERANK_TOP_K = 6
MAX_TOOL_CALLS = 4
MAX_RESEARCH_ROUNDS = 2
GROUNDING_THRESHOLD = 0.9
USE_RERANKER = False

