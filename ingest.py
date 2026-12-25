"""PDF -> chunks -> Chroma. Run once (or after changing the source PDFs)."""

import os
import shutil

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

import config


def split(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return [chunk.strip() for chunk in chunks if len(chunk.strip()) > 80]


def get_collection(reset: bool = False):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your_"):
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    # Vercel's /var/task is read-only; copy the pre-built index to writable /tmp once.
    chroma_src = str(config.CHROMA_DIR)
    tmp_path = "/tmp/chroma_db"
    if os.path.exists(chroma_src) and not os.path.exists(tmp_path):
        shutil.copytree(chroma_src, tmp_path)
    db_path = tmp_path if os.path.exists(tmp_path) else chroma_src
    client = chromadb.PersistentClient(path=db_path)
    if reset:
        # Drop old chunks so a re-ingest with new chunk settings leaves no stale entries.
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    embed = OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name=config.EMBED_MODEL,
    )
    return client.get_or_create_collection(
        config.COLLECTION,
        embedding_function=embed,
        metadata={"hnsw:space": "cosine"},
    )


def main() -> None:
    import pymupdf
    collection = get_collection(reset=True)
    ids, docs, metadatas = [], [], []
    for filename, metadata in config.DOCUMENTS.items():
        pdf = pymupdf.open(config.DATA_DIR / filename)
        for page_no, page in enumerate(pdf, start=1):
            for index, chunk in enumerate(split(page.get_text(), config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
                ids.append(f"{metadata['doc_type']}-p{page_no}-c{index}")
                docs.append(chunk)
                metadatas.append({**metadata, "source": filename, "page": page_no})
    collection.upsert(ids=ids, documents=docs, metadatas=metadatas)
    print(f"Indexed {len(ids)} chunks from {len(config.DOCUMENTS)} documents")


if __name__ == "__main__":
    main()

