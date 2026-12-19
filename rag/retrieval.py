"""Onda 4: embeddings e busca semântica em um Chroma que vive só na memória."""

from uuid import uuid4

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def build_index(chunks: list[Document], embeddings: Embeddings) -> Chroma:
    store = Chroma(
        client=chromadb.EphemeralClient(ChromaSettings(anonymized_telemetry=False)),
        collection_name=f"xperiun-{uuid4().hex}",
        embedding_function=embeddings,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    store.add_documents(chunks, ids=[str(chunk.metadata["chunk"]) for chunk in chunks])
    return store


def search(store: Chroma, question: str, k: int) -> list[tuple[Document, float]]:
    """Devolve os k chunks mais similares com a similaridade de cosseno (maior = mais próximo)."""
    return [(doc, 1 - distance) for doc, distance in store.similarity_search_with_score(question, k=k)]
