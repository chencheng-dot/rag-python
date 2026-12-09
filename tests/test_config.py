"""配置层测试：默认值、DSN 转义、非法配置在启动期快速失败。"""
from __future__ import annotations

import pytest

from app.config import Settings, get_settings
from tests.fakes import make_settings


class TestSettingsValidation:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"chunk_overlap": 500, "chunk_size": 500},
            {"chunk_size": 0},
            {"chunk_size": 300},
            {"chunk_size": 2000},
            {"rerank_top_k": 0},
            {"rerank_top_k": 6, "retrieve_top_n": 5},
            {"similarity_mode": "unknown"},
            {"chunk_mode": "unknown"},
            {"embedding_dims": 0},
            {"max_request_bytes": 100, "max_upload_bytes": 200},
            {"max_ingest_chars": 0},
            {"max_chunks_per_ingest": 0},
            {"chat_timeout_seconds": 0},
            {"api_key_header": "   "},
            {"pg_port": 70000},
        ],
    )
    def test_rejects_invalid_values(self, overrides: dict) -> None:
        with pytest.raises(ValueError, match="配置校验失败"):
            make_settings(**overrides)

    def test_pg_dsn_escapes_credentials(self) -> None:
        settings = make_settings(pg_user="user@corp", pg_password="p@ss:word/1")
        dsn = settings.pg_dsn

        assert "user%40corp" in dsn
        assert "p%40ss%3Aword%2F1" in dsn
        assert dsn.startswith("postgresql+psycopg://")

    def test_auth_enabled_only_when_key_present(self) -> None:
        assert make_settings().auth_enabled is False
        assert make_settings(api_key=" secret ").auth_enabled is True


class TestSettingsFromEnv:
    def test_reads_new_quota_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("API_KEY", "secret-key")
        monkeypatch.setenv("MAX_UPLOAD_BYTES", "2048")
        monkeypatch.setenv("MAX_REQUEST_BYTES", "4096")
        monkeypatch.setenv("MAX_INGEST_CHARS", "12345")
        monkeypatch.setenv("LOG_LEVEL", "debug")
        get_settings.cache_clear()

        settings = get_settings()

        assert settings.auth_enabled is True
        assert settings.api_key == "secret-key"
        assert settings.max_upload_bytes == 2048
        assert settings.max_request_bytes == 4096
        assert settings.max_ingest_chars == 12345
        assert settings.log_level == "DEBUG"

    def test_invalid_integer_env_fails_fast(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PG_PORT", "not-a-number")
        get_settings.cache_clear()

        with pytest.raises(ValueError, match="PG_PORT"):
            get_settings()

    def test_env_config_validation_fails_fast(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CHUNK_OVERLAP", "999")
        get_settings.cache_clear()

        with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
            get_settings()

    def test_settings_is_immutable(self) -> None:
        settings = make_settings()
        with pytest.raises(Exception):
            settings.chunk_size = 1  # type: ignore[misc]
