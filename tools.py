"""Document search exposed to the research agent as a tool."""

from typing import Literal, Optional

from langchain_core.tools import tool

import config
from ingest import get_collection

_collection = get_collection()

DocType = Literal["prd", "pricing", "releases", "competitive", "insights"]


@tool
def search_product_docs(query: str, doc_type: Optional[DocType] = None) -> list[dict]:
    """Search FlowDesk's internal product documents.

    query: short, specific search text (rewrite the question; do not paste it).
    doc_type: prd for features/requirements/targets; pricing for plans/prices/discounts;
    releases for versions/dates/roadmap; competitive for competitors/win rates (dated
    March 2026 and may be outdated); insights for customers/metrics/interviews.
    Leave empty to search all documents.
    """
    where = None if doc_type is None else {"doc_type": doc_type}
    result = _collection.query(
        query_texts=[query],
        n_results=config.SEARCH_TOP_K,
        where=where,
    )
    chunks = []
    documents = result.get("documents") or [[]]
    metadatas = result.get("metadatas") or [[]]
    ids = result.get("ids") or [[]]
    distances = result.get("distances") or [[]]
    for chunk_id, text, metadata, distance in zip(
        ids[0], documents[0], metadatas[0], distances[0]
    ):
        chunks.append({
            "id": chunk_id,
            "text": text,
            "doc_type": metadata["doc_type"],
            "doc_date": metadata["doc_date"],
            "page": metadata["page"],
            "score": 1 - distance,
        })
    return chunks

