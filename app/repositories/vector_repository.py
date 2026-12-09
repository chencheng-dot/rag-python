"""向量库数据访问层（Mapper）。

为什么不用 `store.add_documents`：
- 它每次生成随机 UUID，同一来源重复入库会累积重复切片（本次修复的问题 ④）；
- 它无法把“按来源替换”和“写入”放进同一个事务。

这里直接操作 PGVector 的 ORM 表对象（不硬编码表名/列名），在 **单个事务** 内完成：
1. 对 `(collection, source)` 取 PostgreSQL 事务级 advisory lock，串行化同一来源的并发入库；
2. 查出该来源已存在的切片 ID；
3. 删除本次未覆盖的旧切片；
4. 按主键 UPSERT 新切片（同一份内容重复提交是幂等的）。

embedding 在事务外计算（见 pipeline），避免网络 IO 长时间占用数据库连接与行锁。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol, Sequence

from langchain_postgres import PGVector
from sqlalchemy import delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError

from app.errors import InvalidArgumentError, ServiceUnavailableError

logger = logging.getLogger(__name__)

# 单条 INSERT 的行数上限，避免超大语句撑爆参数/内存
_INSERT_BATCH_SIZE = 500


class VectorRepository(Protocol):
    """入库依赖的最小接口；测试里可用内存实现替换，不需要真实数据库。"""

    def replace_source(
        self,
        *,
        source: str,
        ids: Sequence[str],
        texts: Sequence[str],
        metadatas: Sequence[dict],
        embeddings: Sequence[Sequence[float]],
    ) -> "ReplaceOutcome": ...


@dataclass(frozen=True)
class ReplaceOutcome:
    upserted: int
    deleted: int


class PgVectorRepository:
    def __init__(self, store: PGVector) -> None:
        self._store = store

    def replace_source(
        self,
        *,
        source: str,
        ids: Sequence[str],
        texts: Sequence[str],
        metadatas: Sequence[dict],
        embeddings: Sequence[Sequence[float]],
    ) -> ReplaceOutcome:
        self._validate(source, ids, texts, metadatas, embeddings)

        embedding_store = self._store.EmbeddingStore
        collection_store = self._store.CollectionStore

        try:
            with self._store.session_maker() as session:
                with session.begin():
                    session.execute(
                        text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
                        {"lock_key": f"{self._store.collection_name}:ingest:{source}"},
                    )
                    collection_id = session.execute(
                        select(collection_store.uuid).where(
                            collection_store.name == self._store.collection_name
                        )
                    ).scalar_one_or_none()
                    if collection_id is None:
                        raise ServiceUnavailableError("知识库尚未初始化，请稍后重试")

                    existing = set(
                        session.execute(
                            select(embedding_store.id).where(
                                embedding_store.collection_id == collection_id,
                                embedding_store.cmetadata["source"].astext == source,
                            )
                        )
                        .scalars()
                        .all()
                    )
                    stale = sorted(existing.difference(ids))
                    if stale:
                        session.execute(
                            delete(embedding_store).where(embedding_store.id.in_(stale))
                        )

                    rows = [
                        {
                            "id": chunk_id,
                            "collection_id": collection_id,
                            "embedding": list(vector),
                            "document": chunk_text,
                            "cmetadata": metadata or {},
                        }
                        for chunk_id, chunk_text, metadata, vector in zip(
                            ids, texts, metadatas, embeddings, strict=True
                        )
                    ]
                    for start in range(0, len(rows), _INSERT_BATCH_SIZE):
                        batch = rows[start : start + _INSERT_BATCH_SIZE]
                        statement = pg_insert(embedding_store).values(batch)
                        statement = statement.on_conflict_do_update(
                            index_elements=[embedding_store.id],
                            set_={
                                "collection_id": statement.excluded.collection_id,
                                "embedding": statement.excluded.embedding,
                                "document": statement.excluded.document,
                                "cmetadata": statement.excluded.cmetadata,
                            },
                        )
                        session.execute(statement)
        except SQLAlchemyError as exc:
            # 原始异常只进日志（含 SQL 错误详情），对外返回统一 503 文案
            logger.exception("向量库写入失败：source=%s chunks=%d", source, len(ids))
            raise ServiceUnavailableError("知识库写入失败，请稍后重试") from exc

        logger.info(
            "向量库替换完成：source=%s upserted=%d deleted=%d", source, len(ids), len(stale)
        )
        return ReplaceOutcome(upserted=len(ids), deleted=len(stale))

    @staticmethod
    def _validate(
        source: str,
        ids: Sequence[str],
        texts: Sequence[str],
        metadatas: Sequence[dict],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if not ids:
            raise InvalidArgumentError("没有可写入的切片")
        if not (len(ids) == len(texts) == len(metadatas) == len(embeddings)):
            raise ValueError("ids/texts/metadatas/embeddings 长度不一致")
        for index, vector in enumerate(embeddings):
            if not vector:
                raise ValueError(f"第 {index + 1} 条切片 embedding 为空")
