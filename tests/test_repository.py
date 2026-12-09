"""数据访问层单测：输入一致性校验 + 返回值结构。

真正的 SQL 行为（事务回滚、advisory lock、UPSERT、旧切片清理）依赖 PostgreSQL，
放在集成测试里用 docker compose 起库验证；这里保证不依赖外部服务也能覆盖参数校验逻辑。
"""
from __future__ import annotations

import pytest

from app.errors import InvalidArgumentError
from app.repositories.vector_repository import PgVectorRepository, ReplaceOutcome


def test_validate_accepts_consistent_payload() -> None:
    PgVectorRepository._validate(
        "doc.md",
        ids=["id-1"],
        texts=["正文"],
        metadatas=[{"source": "doc.md"}],
        embeddings=[[0.1, 0.2]],
    )


def test_validate_rejects_empty_ids() -> None:
    with pytest.raises(InvalidArgumentError):
        PgVectorRepository._validate("doc.md", ids=[], texts=[], metadatas=[], embeddings=[])


def test_validate_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        PgVectorRepository._validate(
            "doc.md",
            ids=["id-1", "id-2"],
            texts=["正文"],
            metadatas=[{"source": "doc.md"}],
            embeddings=[[0.1]],
        )


def test_validate_rejects_empty_embedding() -> None:
    with pytest.raises(ValueError):
        PgVectorRepository._validate(
            "doc.md",
            ids=["id-1"],
            texts=["正文"],
            metadatas=[{"source": "doc.md"}],
            embeddings=[[]],
        )


def test_replace_outcome_is_immutable() -> None:
    outcome = ReplaceOutcome(upserted=3, deleted=1)

    assert (outcome.upserted, outcome.deleted) == (3, 1)
    with pytest.raises(Exception):
        outcome.upserted = 4  # type: ignore[misc]
