"""测试替身与工厂：不依赖 PostgreSQL / 网络，保证单测可在 CI 与本地稳定运行。"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from langchain_core.documents import Document

from app.config import Settings
from app.pipeline import RagPipeline
from app.repositories.vector_repository import ReplaceOutcome


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "pg_host": "127.0.0.1",
        "pg_port": 5432,
        "pg_db": "rag_test",
        "pg_user": "rag",
        "pg_password": "rag_pwd",
        "collection_name": "kb_test",
        "openai_base_url": "http://embedding.local/v1",
        "openai_api_key": "test-key",
        "chat_model": "fake-chat",
        "embedding_model": "fake-embedding",
        "embedding_dims": 8,
        "rerank_enabled": False,
        "rerank_base_url": "http://rerank.local",
        "rerank_api_key": "",
        "rerank_model": "fake-rerank",
        "rewrite_enabled": False,
        "similarity_mode": "precise",
        "chunk_max_chars": 800,
        "chunk_mode": "char",
        "chunk_size": 500,
        "chunk_overlap": 80,
        "retrieve_top_n": 20,
        "rerank_top_k": 5,
        "max_context_chars": 6000,
        "api_key": "",
        "api_key_header": "X-API-Key",
        "max_ingest_chars": 200_000,
        "max_upload_bytes": 1_000_000,
        "max_request_bytes": 2_000_000,
        "max_question_chars": 2_000,
        "max_source_chars": 200,
        "max_chunks_per_ingest": 2_000,
        "chat_timeout_seconds": 30.0,
        "rerank_timeout_seconds": 30.0,
        "log_level": "INFO",
    }
    base.update(overrides)
    return Settings(**base)


def make_doc(
    text: str,
    *,
    source: str = "doc.md",
    chunk_index: int = 0,
    chunk_total: int = 5,
    rerank_score: float | None = None,
    distance: float | None = None,
) -> Document:
    metadata: dict[str, Any] = {
        "source": source,
        "chunk_index": chunk_index,
        "chunk_total": chunk_total,
        "chunk_mode": "char",
    }
    if rerank_score is not None:
        metadata["rerank_score"] = rerank_score
    if distance is not None:
        metadata["vector_distance"] = distance
    return Document(page_content=text, metadata=metadata)


class FakeEmbeddings:
    def __init__(self, dims: int = 8, *, fail: bool = False) -> None:
        self.dims = dims
        self.fail = fail
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("embedding service exploded: secret-token")
        return [[0.01 * (i + 1)] * self.dims for i in range(len(texts))]


class FakeChat:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> SimpleNamespace:
        self.calls.append(messages)
        content = self.responses.pop(0) if self.responses else "根据资料，结论如下[1]。"
        return SimpleNamespace(content=content)


class FakeStore:
    def __init__(self, hits: list[tuple[Document, float]] | None = None) -> None:
        self.hits = list(hits or [])
        self.queries: list[tuple[str, int]] = []

    def similarity_search_with_score(self, query: str, k: int) -> list[tuple[Document, float]]:
        self.queries.append((query, k))
        return self.hits[:k]


@dataclass
class FakeRepository:
    deleted: int = 0
    calls: list[dict[str, Any]] = field(default_factory=list)
    fail: Exception | None = None

    def replace_source(
        self,
        *,
        source: str,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict],
        embeddings: list[list[float]],
    ) -> ReplaceOutcome:
        if self.fail is not None:
            raise self.fail
        self.calls.append(
            {
                "source": source,
                "ids": list(ids),
                "texts": list(texts),
                "metadatas": list(metadatas),
                "embeddings": list(embeddings),
            }
        )
        return ReplaceOutcome(upserted=len(ids), deleted=self.deleted)


def build_pipeline(
    settings: Settings,
    *,
    hits: list[tuple[Document, float]] | None = None,
    responses: list[str] | None = None,
    repository: FakeRepository | None = None,
    embeddings: FakeEmbeddings | None = None,
) -> RagPipeline:
    return RagPipeline(
        settings,
        store=FakeStore(hits),
        repository=repository or FakeRepository(),
        embeddings=embeddings or FakeEmbeddings(),
        chat=FakeChat(responses),
        reranker=None,
        rewriter=None,
    )
