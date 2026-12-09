"""pgvector 向量库：连接、建表、健康检查。

用 LangChain 官方 `PGVector`，距离策略显式设为 EUCLIDEAN（L2）。
表由 PGVector 构造时自动创建（幂等）：
  langchain_pg_collection（集合元数据）/ langchain_pg_embedding（切片 + 向量）

注意：表结构依赖 langchain-postgres 的实现，`repositories/vector_repository.py`
直接复用了它暴露的 ORM 表对象；升级该依赖时需回归入库/检索测试。
"""
from __future__ import annotations

import logging

from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy
from sqlalchemy import create_engine, text

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_EMBEDDING_TABLE = "langchain_pg_embedding"


def build_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    settings = settings or get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        # Dashscope 等非 OpenAI 端点必须关闭 tiktoken 分词，否则会发 token 数组而不是原始字符串
        check_embedding_ctx_length=False,
        chunk_size=10,  # 单批条数，避免超出厂商批量上限
        request_timeout=settings.chat_timeout_seconds,
        max_retries=2,
    )


def build_store(settings: Settings | None = None) -> PGVector:
    settings = settings or get_settings()
    if not settings.pg_ready:
        raise RuntimeError("PostgreSQL 配置不完整，请检查 .env 中的 PG_HOST / PG_DB")
    return PGVector(
        embeddings=build_embeddings(settings),
        connection=settings.pg_dsn,
        embedding_length=settings.embedding_dims,
        collection_name=settings.collection_name,
        # 欧氏距离：检索按 L2 升序，距离越小越相近
        distance_strategy=DistanceStrategy.EUCLIDEAN,
        use_jsonb=True,
        create_extension=True,
    )


def ensure_ready(settings: Settings | None = None) -> dict:
    """连通性 + pgvector 扩展 + 现有切片数自检。

    只读查询；连接失败直接把异常抛给调用方（HTTP 层统一转 503，CLI 打印明确提示）。
    """
    settings = settings or get_settings()
    engine = create_engine(
        settings.pg_dsn,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
    )
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            version = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar()
            exists = conn.execute(text("SELECT to_regclass(:t)"), {"t": _EMBEDDING_TABLE}).scalar()
            count = (
                conn.execute(text(f"SELECT count(*) FROM {_EMBEDDING_TABLE}")).scalar()
                if exists
                else 0
            )
        logger.debug("数据库自检通过：pgvector=%s chunks=%s", version, count)
        return {
            "connected": True,
            "pgvectorVersion": version,
            "tableReady": bool(exists),
            "chunks": int(count or 0),
        }
    finally:
        engine.dispose()
