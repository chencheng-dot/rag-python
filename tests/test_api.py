"""HTTP 层测试：鉴权、参数校验、上传限制、错误脱敏、请求 ID。

用 FastAPI TestClient + 内存假 pipeline，不触达数据库和模型服务。
"""
from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import get_settings
from app.errors import InvalidArgumentError, ServiceUnavailableError

_CLEAN_STATS = {
    "raw_chars": 10,
    "clean_chars": 10,
    "dropped_lines": 0,
    "deduped_lines": 0,
}


class FakePipeline:
    def __init__(self) -> None:
        self.ingest_calls: list[tuple[Any, ...]] = []
        self.ask_calls: list[tuple[Any, ...]] = []
        self.ingest_error: Exception | None = None
        self.ask_error: Exception | None = None

    def ingest(self, raw_text: str, source: str, chunk_mode=None, chunk_size=None) -> dict:  # noqa: ANN001
        if self.ingest_error is not None:
            raise self.ingest_error
        self.ingest_calls.append((raw_text, source, chunk_mode, chunk_size))
        return {
            "source": source,
            "chunks": 1,
            "skipped": False,
            "chunkMode": chunk_mode or "char",
            "chunkSize": chunk_size or 500,
            "ids": ["chunk-1"],
            "replacedChunks": 0,
            "cleanStats": _CLEAN_STATS,
        }

    def ask(self, question: str, similarity_mode=None) -> dict:  # noqa: ANN001
        if self.ask_error is not None:
            raise self.ask_error
        self.ask_calls.append((question, similarity_mode))
        return {
            "answer": "这是回答[1]。",
            "citations": [
                {
                    "index": 1,
                    "source": "doc.md",
                    "chunkIndex": 0,
                    "vectorDistance": 0.12,
                    "rerankScore": 0.9,
                }
            ],
            "uncitedClaims": 0,
            "badReferences": [],
            "citationRetried": False,
            "retrieved": 1,
            "reranked": True,
            "similarityMode": similarity_mode or "precise",
            "minScore": 0.7,
            "droppedByScore": 0,
            "rewrite": None,
            "contextTruncated": False,
            "contextDropped": 0,
        }


API_KEY = "test-secret-key"


@pytest.fixture
def make_client(monkeypatch: pytest.MonkeyPatch):
    def _make(
        *,
        env: dict[str, Any] | None = None,
        pipeline: FakePipeline | None = None,
        raise_server_exceptions: bool = True,
    ) -> tuple[TestClient, FakePipeline]:
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, str(value))
        get_settings.cache_clear()
        app = main.create_app()
        fake = pipeline or FakePipeline()
        app.dependency_overrides[main.get_pipeline] = lambda: fake
        return TestClient(app, raise_server_exceptions=raise_server_exceptions), fake

    return _make


def _auth() -> dict[str, str]:
    return {"X-API-Key": API_KEY}


class TestHealth:
    def test_health_is_public(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.get("/health")

        assert response.status_code == 200
        body = response.json()
        assert body["authEnabled"] is True
        assert body["collection"] == "kb_chunks" or body["collection"]


class TestAuth:
    def test_protected_routes_require_key(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.post("/ask", json={"question": "问题"})

        assert response.status_code == 401
        assert response.json()["code"] == "unauthorized"
        assert response.json()["requestId"]

    def test_wrong_key_is_rejected(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.post(
            "/ask", json={"question": "问题"}, headers={"X-API-Key": "wrong"}
        )

        assert response.status_code == 401

    def test_correct_key_allows_request(self, make_client) -> None:
        client, fake = make_client(env={"API_KEY": API_KEY})

        response = client.post("/ask", json={"question": "问题"}, headers=_auth())

        assert response.status_code == 200
        assert response.json()["answer"] == "这是回答[1]。"
        assert fake.ask_calls == [("问题", None)]

    def test_auth_can_be_disabled_for_local_dev(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": ""})

        response = client.post("/ask", json={"question": "问题"})

        assert response.status_code == 200


class TestValidation:
    def test_empty_question_returns_400_with_field_errors(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.post("/ask", json={"question": ""}, headers=_auth())

        assert response.status_code == 400
        body = response.json()
        assert body["code"] == "invalid_argument"
        assert body["errors"]
        assert "requestId" in body

    def test_unknown_field_is_rejected(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.post(
            "/ask", json={"question": "问题", "unexpected": 1}, headers=_auth()
        )

        assert response.status_code == 400

    def test_invalid_similarity_mode_is_rejected(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.post(
            "/ask", json={"question": "问题", "similarityMode": "fuzzy"}, headers=_auth()
        )

        assert response.status_code == 400

    def test_business_validation_error_keeps_message(self, make_client) -> None:
        fake = FakePipeline()
        fake.ingest_error = InvalidArgumentError("正文长度超过上限 200000 字符，请拆分后再入库")
        client, _ = make_client(env={"API_KEY": API_KEY}, pipeline=fake)

        response = client.post(
            "/ingest", json={"text": "正文", "source": "doc"}, headers=_auth()
        )

        assert response.status_code == 400
        assert "正文长度超过上限" in response.json()["detail"]


class TestUpload:
    def test_upload_txt_success(self, make_client) -> None:
        client, fake = make_client(env={"API_KEY": API_KEY})

        response = client.post(
            "/ingest/file",
            files={"file": ("说明.txt", "第一行\n第二行".encode("utf-8"))},
            headers=_auth(),
        )

        assert response.status_code == 200
        assert fake.ingest_calls[0][0] == "第一行\n第二行"
        assert fake.ingest_calls[0][1] == "说明.txt"

    def test_upload_rejects_unsupported_extension(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.post(
            "/ingest/file",
            files={"file": ("a.pdf", b"%PDF-1.4")},
            headers=_auth(),
        )

        assert response.status_code == 415
        assert response.json()["code"] == "unsupported_media_type"

    def test_upload_rejects_too_large_file(self, make_client) -> None:
        client, _ = make_client(
            env={"API_KEY": API_KEY, "MAX_UPLOAD_BYTES": 512, "MAX_REQUEST_BYTES": 1_000_000}
        )

        response = client.post(
            "/ingest/file",
            files={"file": ("big.txt", b"x" * 2048)},
            headers=_auth(),
        )

        assert response.status_code == 413
        assert response.json()["code"] == "payload_too_large"

    def test_upload_rejects_non_utf8(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.post(
            "/ingest/file",
            files={"file": ("gbk.txt", b"\xd6\xd0\xce\xc4")},
            headers=_auth(),
        )

        assert response.status_code == 400
        assert "UTF-8" in response.json()["detail"]

    def test_upload_rejects_empty_file(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.post(
            "/ingest/file", files={"file": ("empty.txt", b"")}, headers=_auth()
        )

        assert response.status_code == 400


class TestBodyLimit:
    def test_declared_content_length_over_limit_is_rejected(self, make_client) -> None:
        client, _ = make_client(
            env={
                "API_KEY": API_KEY,
                "MAX_UPLOAD_BYTES": 512,
                "MAX_REQUEST_BYTES": 1024,
            }
        )

        response = client.post(
            "/ask",
            content=b'{"question": "' + b"x" * 4096 + b'"}',
            headers={**_auth(), "Content-Type": "application/json"},
        )

        assert response.status_code == 413
        assert response.json()["code"] == "payload_too_large"


class TestErrorSanitization:
    def test_unhandled_exception_hides_internal_details(self, make_client) -> None:
        fake = FakePipeline()
        fake.ask_error = RuntimeError("db password=supersecret, SELECT * FROM users")
        client, _ = make_client(
            env={"API_KEY": API_KEY}, pipeline=fake, raise_server_exceptions=False
        )

        response = client.post("/ask", json={"question": "问题"}, headers=_auth())

        assert response.status_code == 500
        body = response.json()
        assert body["detail"] == "服务内部错误，请稍后重试"
        assert body["code"] == "internal_error"
        assert body["requestId"]
        assert "supersecret" not in response.text
        assert "SELECT" not in response.text
        assert "Traceback" not in response.text

    def test_service_unavailable_returns_503(self, make_client) -> None:
        fake = FakePipeline()
        fake.ask_error = ServiceUnavailableError("知识库检索失败，请稍后重试")
        client, _ = make_client(env={"API_KEY": API_KEY}, pipeline=fake)

        response = client.post("/ask", json={"question": "问题"}, headers=_auth())

        assert response.status_code == 503
        assert response.json()["code"] == "service_unavailable"

    def test_db_status_error_is_sanitized(self, make_client, monkeypatch) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        def boom() -> dict:
            raise RuntimeError("postgresql://rag:password@10.0.0.1/rag_db failed")

        monkeypatch.setattr(main, "ensure_ready", boom)
        response = client.get("/db/status", headers=_auth())

        assert response.status_code == 503
        assert "password" not in response.text
        assert "10.0.0.1" not in response.text

    def test_unknown_route_uses_json_error_shape(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.get("/no-such-route", headers=_auth())

        assert response.status_code == 404
        assert response.json()["code"] == "http_error"
        assert response.json()["requestId"]


class TestRequestId:
    def test_uses_incoming_request_id(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.get("/health", headers={"X-Request-ID": "gateway-abc-123"})

        assert response.headers["X-Request-ID"] == "gateway-abc-123"

    def test_generates_request_id_and_sanitizes_input(self, make_client) -> None:
        client, _ = make_client(env={"API_KEY": API_KEY})

        response = client.get("/health", headers={"X-Request-ID": "bad id<script>"})

        request_id = response.headers["X-Request-ID"]
        assert request_id
        assert "<" not in request_id
        assert " " not in request_id
