"""Cross-encoder reranking with a safe embedding-score fallback."""

import config

_model = None


def get_model():
    global _model
    if _model is None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for reranking; install requirements.txt"
            ) from exc
        _model = CrossEncoder(config.RERANK_MODEL)
    return _model


def dedupe(chunks: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for chunk in chunks:
        if chunk["id"] not in seen:
            seen.add(chunk["id"])
            unique.append(chunk)
    return unique


def rerank(question: str, chunks: list[dict], top_k: int = config.RERANK_TOP_K) -> list[dict]:
    chunks = dedupe(chunks)
    if not chunks:
        return []
    if not config.USE_RERANKER:
        return sorted(chunks, key=lambda chunk: chunk["score"], reverse=True)[:top_k]

    pairs = [(question, chunk["text"]) for chunk in chunks]
    scores = get_model().predict(pairs)
    ranked = []
    original_embedding_rank = {
        chunk["id"]: rank
        for rank, chunk in enumerate(sorted(chunks, key=lambda c: c["score"], reverse=True), start=1)
    }
    for chunk, score in zip(chunks, scores):
        item = dict(chunk)
        item["rerank_score"] = float(score)
        item["embedding_rank"] = original_embedding_rank[item["id"]]
        ranked.append(item)
    ranked.sort(key=lambda chunk: chunk["rerank_score"], reverse=True)
    for rerank_rank, chunk in enumerate(ranked[:top_k], start=1):
        chunk["rerank_rank"] = rerank_rank
    return ranked[:top_k]

