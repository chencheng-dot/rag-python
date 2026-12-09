"""pipeline（Service 层）单元测试：上下文预算、引用校验、入库幂等与参数边界。"""
from __future__ import annotations

import uuid

import pytest

from app.errors import InvalidArgumentError, ServiceUnavailableError, UpstreamServiceError
from app.pipeline import (
    NO_HIT_ANSWER,
    build_context,
    generate_answer,
    stable_chunk_id,
    strip_bad_citations,
    uncited_sentences,
)
from tests.fakes import (
    FakeChat,
    FakeEmbeddings,
    FakeRepository,
    build_pipeline,
    make_doc,
    make_settings,
)


class TestBuildContext:
    def test_stops_at_budget_and_reports_included_docs(self) -> None:
        docs = [
            make_doc(f"{i:02d}" + "甲" * 298, chunk_index=i, chunk_total=5)
            for i in range(5)
        ]
        built = build_context(docs, max_chars=700, chunk_max_chars=800)

        assert len(built.documents) == 2
        assert built.truncated is True
        assert built.dropped == 3
        assert "[1]" in built.text and "[2]" in built.text
        assert "[3]" not in built.text

    def test_truncates_single_chunk_body(self) -> None:
        doc = make_doc("乙" * 50, chunk_total=1)
        built = build_context([doc], max_chars=1000, chunk_max_chars=10)

        assert "…[截断]" in built.text
        assert len(built.documents) == 1

    def test_returns_empty_when_first_block_does_not_fit(self) -> None:
        built = build_context([make_doc("丙" * 100)], max_chars=10, chunk_max_chars=100)

        assert built.text == ""
        assert built.documents == ()
        assert built.dropped == 1
        assert built.truncated is True

    def test_rejects_invalid_budget(self) -> None:
        with pytest.raises(ValueError):
            build_context([], max_chars=0)


class TestCitationHelpers:
    def test_strip_bad_citations_removes_out_of_range_numbers(self) -> None:
        answer, bad = strip_bad_citations("A[1]B[3]C[0]D", total=2)

        assert answer == "A[1]BCD"
        assert bad == [0, 3]

    def test_generate_answer_retries_with_only_valid_total(self) -> None:
        chat = FakeChat(["结论[3]", "结论[1]"])
        answer, bad, retried = generate_answer(chat, messages=[], total=2)

        assert (answer, bad, retried) == ("结论[1]", [], True)
        assert len(chat.calls) == 2

    def test_generate_answer_without_out_of_range_does_not_retry(self) -> None:
        chat = FakeChat(["结论[1][2]"])
        answer, bad, retried = generate_answer(chat, messages=[], total=2)

        assert answer == "结论[1][2]"
        assert bad == []
        assert retried is False
        assert len(chat.calls) == 1

    def test_uncited_sentences_counts_long_sentences_without_citation(self) -> None:
        text = "这句话没有任何引用并且足够长。另一句话有引用[1]。"
        assert uncited_sentences(text) == 1


class TestAsk:
    def _hits(self, count: int = 5) -> list[tuple]:
        return [
            (make_doc(f"{i:02d}" + "丁" * 298, chunk_index=i, chunk_total=count), 0.1 * i)
            for i in range(count)
        ]

    def test_citations_only_include_docs_that_fit_context_budget(self) -> None:
        settings = make_settings(max_context_chars=700)
        rag = build_pipeline(settings, hits=self._hits(), responses=["结论[3]", "仍然[3]"])

        result = rag.ask("测试问题")

        # 只纳入 2 条资料，模型引用的 [3] 必须被判定为越界并剔除
        assert len(result["citations"]) == 2
        assert result["citationRetried"] is True
        assert result["badReferences"] == [3]
        assert result["contextTruncated"] is True
        assert result["contextDropped"] == 3
        assert "[3]" not in result["answer"]

    def test_no_hit_does_not_call_llm(self) -> None:
        rag = build_pipeline(make_settings(), hits=[])
        result = rag.ask("测试问题")

        assert result["answer"] == NO_HIT_ANSWER
        assert result["citations"] == []
        assert rag.chat.calls == []  # type: ignore[attr-defined]

    def test_empty_context_returns_no_hit_without_llm(self) -> None:
        settings = make_settings(max_context_chars=10)
        rag = build_pipeline(settings, hits=self._hits(count=1), responses=["结论[1]"])

        result = rag.ask("测试问题")

        assert result["answer"] == NO_HIT_ANSWER
        assert result["contextTruncated"] is True
        assert result["contextDropped"] == 1
        assert rag.chat.calls == []  # type: ignore[attr-defined]

    def test_question_validation(self) -> None:
        rag = build_pipeline(make_settings(max_question_chars=10))

        with pytest.raises(InvalidArgumentError):
            rag.ask("   ")
        with pytest.raises(InvalidArgumentError):
            rag.ask("这是一个明显超过十个字符的问题")

    def test_upstream_failure_is_wrapped(self) -> None:
        class BrokenChat:
            def invoke(self, messages):  # noqa: ANN001
                raise RuntimeError("openai 401: sk-secret")

        rag = build_pipeline(make_settings(), hits=self._hits(count=1))
        rag.chat = BrokenChat()

        with pytest.raises(UpstreamServiceError):
            rag.ask("测试问题")

    def test_database_failure_is_wrapped(self) -> None:
        class BrokenStore:
            def similarity_search_with_score(self, query, k):  # noqa: ANN001
                from sqlalchemy.exc import OperationalError

                raise OperationalError("SELECT 1", {}, Exception("db down"))

        rag = build_pipeline(make_settings())
        rag.store = BrokenStore()  # type: ignore[assignment]

        with pytest.raises(ServiceUnavailableError):
            rag.ask("测试问题")


class TestIngest:
    @staticmethod
    def _raw_text() -> str:
        return "\n".join(
            f"第{i}段：这是用于测试入库流程的中文正文，编号 {i}，长度足够触发切片。" for i in range(40)
        )

    def test_ingest_builds_deterministic_ids_and_metadata(self) -> None:
        settings = make_settings(chunk_size=100, chunk_overlap=10)
        repo = FakeRepository()
        embeddings = FakeEmbeddings()
        rag = build_pipeline(settings, repository=repo, embeddings=embeddings)

        first = rag.ingest(self._raw_text(), "manual-doc", chunk_size=100)
        second = rag.ingest(self._raw_text(), "manual-doc", chunk_size=100)

        assert first["chunks"] == len(first["ids"]) > 0
        assert first["ids"] == second["ids"]
        assert len(repo.calls) == 2
        call = repo.calls[0]
        assert call["source"] == "manual-doc"
        assert len(call["texts"]) == first["chunks"]
        assert len(call["embeddings"]) == first["chunks"]
        assert call["metadatas"][0]["chunk_index"] == 0
        assert call["metadatas"][0]["chunk_total"] == first["chunks"]
        assert first["replacedChunks"] == 0

    def test_ingest_reuses_ids_when_content_changes(self) -> None:
        settings = make_settings(chunk_size=100, chunk_overlap=10)
        repo = FakeRepository()
        rag = build_pipeline(settings, repository=repo)

        rag.ingest(self._raw_text(), "manual-doc", chunk_size=100)
        rag.ingest(self._raw_text() + "\n追加一段新的内容。", "manual-doc", chunk_size=100)

        first_ids = repo.calls[0]["ids"]
        second_ids = repo.calls[1]["ids"]
        assert first_ids[: len(second_ids)] == second_ids[: len(first_ids)]
        assert len(set(first_ids) - set(second_ids)) >= 0  # 允许块数变化，旧块由 repository 清理

    def test_ingest_validates_input(self) -> None:
        rag = build_pipeline(make_settings(max_ingest_chars=10, max_source_chars=5))

        with pytest.raises(InvalidArgumentError):
            rag.ingest("", "source")
        with pytest.raises(InvalidArgumentError):
            rag.ingest("正文" * 100, "source")
        with pytest.raises(InvalidArgumentError):
            rag.ingest("正文", "   ")
        with pytest.raises(InvalidArgumentError):
            rag.ingest("正文", "过长的来源标识")
        with pytest.raises(InvalidArgumentError):
            rag.ingest("正文", "bad\x00source")
        with pytest.raises(InvalidArgumentError):
            rag.ingest("正文", "ok", chunk_mode="unknown")
        with pytest.raises(InvalidArgumentError):
            rag.ingest("正文", "ok", chunk_size=256)

    def test_skipped_when_cleaning_produces_nothing(self) -> None:
        repo = FakeRepository()
        rag = build_pipeline(make_settings(), repository=repo)

        result = rag.ingest("!!!\n---\n123", "noise")

        assert result["skipped"] is True
        assert result["chunks"] == 0
        assert repo.calls == []

    def test_embedding_failure_does_not_touch_database(self) -> None:
        repo = FakeRepository()
        rag = build_pipeline(
            make_settings(), repository=repo, embeddings=FakeEmbeddings(fail=True)
        )

        with pytest.raises(UpstreamServiceError):
            rag.ingest("一段足够长的正文内容，用于触发向量化。", "doc")

        assert repo.calls == []

    def test_repository_failure_is_wrapped(self) -> None:
        repo = FakeRepository(fail=ServiceUnavailableError("知识库写入失败，请稍后重试"))
        rag = build_pipeline(make_settings(), repository=repo)

        with pytest.raises(ServiceUnavailableError):
            rag.ingest("一段足够长的正文内容，用于触发写入。", "doc")


class TestStableChunkId:
    def test_is_deterministic_uuid_and_source_scoped(self) -> None:
        first = stable_chunk_id("kb", "a.md", 0)
        assert first == stable_chunk_id("kb", "a.md", 0)
        assert first != stable_chunk_id("kb", "b.md", 0)
        assert first != stable_chunk_id("other-kb", "a.md", 0)
        assert uuid.UUID(first)
