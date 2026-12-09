"""HTTP 层数据结构：请求校验 + 响应契约。

请求模型只做结构与格式校验（非空、枚举、类型）；与运行时配置相关的上限
（正文长度、来源长度等）由 service 层按 `Settings` 校验，避免配置改动后模型定义失效。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ChunkMode = Literal["char", "paragraph", "section"]
ChunkSize = Literal[100, 500, 1000]
SimilarityMode = Literal["precise", "broad"]


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, description="原始正文，允许含 HTML/Markdown，入库前会自动清洗")
    source: str = Field("manual", description="来源标识，用于溯源与引用展示；同一 source 重复入库会覆盖旧切片")
    chunkMode: ChunkMode | None = Field(None, description="切片方式：char / paragraph / section，默认取 CHUNK_MODE")
    chunkSize: ChunkSize | None = Field(None, description="按字数切片的块大小：100 / 500 / 1000")


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, description="用户问题")
    similarityMode: SimilarityMode | None = Field(None, description="相似度模式：precise(0.7) / broad(0.6)")


class CleanStats(BaseModel):
    raw_chars: int
    clean_chars: int
    dropped_lines: int
    deduped_lines: int


class IngestResult(BaseModel):
    source: str
    chunks: int
    skipped: bool
    reason: str | None = None
    chunkMode: str | None = None
    chunkSize: int | None = None
    ids: list[str] = Field(default_factory=list)
    replacedChunks: int = 0
    cleanStats: CleanStats | None = None


class Citation(BaseModel):
    index: int
    source: str | None = None
    chunkIndex: int | None = None
    vectorDistance: float | None = None
    rerankScore: float | None = None


class RewriteInfo(BaseModel):
    original: str
    rewrittenQuery: str
    keywords: list[str] = Field(default_factory=list)
    filters: list[dict] = Field(default_factory=list)
    unconfirmed: list[str] = Field(default_factory=list)
    reason: str = ""
    used: bool = False
    error: str | None = None


class AskResult(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    uncitedClaims: int = 0
    badReferences: list[int] = Field(default_factory=list)
    citationRetried: bool = False
    retrieved: int = 0
    reranked: bool = False
    similarityMode: str
    minScore: float
    droppedByScore: int = 0
    rewrite: RewriteInfo | None = None
    contextTruncated: bool = False
    contextDropped: int = 0


class HealthResult(BaseModel):
    status: Literal["ok", "degraded"]
    pgReady: bool
    embeddingReady: bool
    rerankReady: bool
    authEnabled: bool
    chatModel: str
    embeddingModel: str
    collection: str
    chunkMode: str
    chunkSize: int
    similarityMode: str


class DbStatusResult(BaseModel):
    connected: bool
    pgvectorVersion: str | None = None
    tableReady: bool
    chunks: int
