"""PDF -> chunks -> Chroma. Run once (or after changing the source PDFs)."""

import os

import chromadb
import fitz
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

import config


def split(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return [chunk.strip() for chunk in chunks if len(chunk.strip()) > 80]


def get_collection():
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    embed = OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name=config.EMBED_MODEL,
    )
    return client.get_or_create_collection(
        config.COLLECTION,
        embedding_function=embed,
        metadata={"hnsw:space": "cosine"},
    )


def main() -> None:
    collection = get_collection()
    ids, docs, metadatas = [], [], []
    for filename, metadata in config.DOCUMENTS.items():
        pdf = fitz.open(config.DATA_DIR / filename)
        for page_no, page in enumerate(pdf, start=1):
            for index, chunk in enumerate(split(page.get_text(), config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
                ids.append(f"{metadata['doc_type']}-p{page_no}-c{index}")
                docs.append(chunk)
                metadatas.append({**metadata, "source": filename, "page": page_no})
    collection.upsert(ids=ids, documents=docs, metadatas=metadatas)
    print(f"Indexed {len(ids)} chunks from {len(config.DOCUMENTS)} documents")


if __name__ == "__main__":
    main()

