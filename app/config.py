"""集中读取并校验环境变量。

配置只在这里读取一次（`get_settings` 带 lru_cache），其他模块禁止直接读 `os.environ`，
避免同一配置在不同模块出现不一致的默认值。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import quote_plus

from dotenv import load_dotenv

load_dotenv()

# 相似度两档：精确 / 广泛；数值是重排分的门限（DashScope 为 0–1）
SIMILARITY_PRESETS = {"precise": 0.7, "broad": 0.6}
DEFAULT_SIMILARITY_MODE = "precise"

# 与 app.chunker / app.similarity 保持一致的枚举；config 不 import 业务模块，避免启动期依赖
CHUNK_MODES = ("char", "paragraph", "section")
CHUNK_SIZE_PRESETS = (100, 500, 1000)


def _str(name: str, default: str) -> str:
    raw = os.getenv(name)
    return default if raw is None else raw


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数，当前值：{raw!r}") from exc


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是数字，当前值：{raw!r}") from exc


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def similarity_threshold(mode: str) -> float:
    if mode not in SIMILARITY_PRESETS:
        raise ValueError(f"不支持的相似度模式：{mode}，可选 {list(SIMILARITY_PRESETS)}")
    return SIMILARITY_PRESETS[mode]


@dataclass(frozen=True)
class Settings:
    """不可变配置对象；构造时一次性校验，非法配置在启动阶段就失败。"""

    # PostgreSQL + pgvector
    pg_host: str
    pg_port: int
    pg_db: str
    pg_user: str
    pg_password: str
    collection_name: str

    # 文本模型 / 向量模型（OpenAI 兼容协议）
    openai_base_url: str
    openai_api_key: str
    chat_model: str
    embedding_model: str
    embedding_dims: int

    # 重排
    rerank_enabled: bool
    rerank_base_url: str
    rerank_api_key: str
    rerank_model: str

    # 查询改写（仅模糊问题触发，结果只用于 embedding）
    rewrite_enabled: bool

    # 生成约束：相似度模式（precise 0.7 / broad 0.6）与单块截断
    similarity_mode: str
    chunk_max_chars: int

    # 切片与检索
    chunk_mode: str
    chunk_size: int
    chunk_overlap: int
    retrieve_top_n: int
    rerank_top_k: int
    max_context_chars: int

    # 接口安全与资源配额（新增）
    api_key: str
    api_key_header: str
    max_ingest_chars: int
    max_upload_bytes: int
    max_request_bytes: int
    max_question_chars: int
    max_source_chars: int
    max_chunks_per_ingest: int

    # 超时兜底（秒）
    chat_timeout_seconds: float
    rerank_timeout_seconds: float
    log_level: str

    def __post_init__(self) -> None:
        """关键参数范围校验：宁可启动失败，也不要带病运行。"""
        errors: list[str] = []

        if not 1 <= self.pg_port <= 65535:
            errors.append("PG_PORT 必须在 1–65535 之间")
        if not self.pg_host.strip():
            errors.append("PG_HOST 不能为空")
        if not self.pg_db.strip():
            errors.append("PG_DB 不能为空")
        if not self.collection_name.strip():
            errors.append("PG_COLLECTION 不能为空")

        if self.embedding_dims <= 0:
            errors.append("EMBEDDING_DIMS 必须大于 0")
        if self.chunk_mode not in CHUNK_MODES:
            errors.append(f"CHUNK_MODE 只能是 {list(CHUNK_MODES)}")
        if self.chunk_size not in CHUNK_SIZE_PRESETS:
            errors.append(f"CHUNK_SIZE 只能是 {list(CHUNK_SIZE_PRESETS)}")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            errors.append("CHUNK_OVERLAP 必须满足 0 <= overlap < CHUNK_SIZE")
        if self.retrieve_top_n <= 0:
            errors.append("RETRIEVE_TOP_N 必须大于 0")
        if self.rerank_top_k <= 0:
            errors.append("RERANK_TOP_K 必须大于 0")
        if self.rerank_top_k > self.retrieve_top_n:
            errors.append("RERANK_TOP_K 不能大于 RETRIEVE_TOP_N")
        if self.chunk_max_chars <= 0:
            errors.append("CHUNK_MAX_CHARS 必须大于 0")
        if self.max_context_chars <= 0:
            errors.append("MAX_CONTEXT_CHARS 必须大于 0")
        if self.similarity_mode not in SIMILARITY_PRESETS:
            errors.append(f"SIMILARITY_MODE 只能是 {list(SIMILARITY_PRESETS)}")

        if self.max_ingest_chars <= 0:
            errors.append("MAX_INGEST_CHARS 必须大于 0")
        if self.max_upload_bytes <= 0:
            errors.append("MAX_UPLOAD_BYTES 必须大于 0")
        if self.max_request_bytes < self.max_upload_bytes:
            errors.append("MAX_REQUEST_BYTES 不能小于 MAX_UPLOAD_BYTES")
        if self.max_question_chars <= 0:
            errors.append("MAX_QUESTION_CHARS 必须大于 0")
        if self.max_source_chars <= 0:
            errors.append("MAX_SOURCE_CHARS 必须大于 0")
        if self.max_chunks_per_ingest <= 0:
            errors.append("MAX_CHUNKS_PER_INGEST 必须大于 0")
        if self.chat_timeout_seconds <= 0:
            errors.append("CHAT_TIMEOUT_SECONDS 必须大于 0")
        if self.rerank_timeout_seconds <= 0:
            errors.append("RERANK_TIMEOUT_SECONDS 必须大于 0")
        if not self.api_key_header.strip():
            errors.append("API_KEY_HEADER 不能为空")

        if errors:
            raise ValueError("配置校验失败：" + "；".join(errors))

    @property
    def pg_dsn(self) -> str:
        """SQLAlchemy + psycopg3 连接串；用户名/密码做 URL 转义，防止特殊字符破坏 DSN。"""
        user = quote_plus(self.pg_user)
        pwd = quote_plus(self.pg_password)
        return f"postgresql+psycopg://{user}:{pwd}@{self.pg_host}:{self.pg_port}/{self.pg_db}?connect_timeout=5"

    @property
    def pg_ready(self) -> bool:
        return bool(self.pg_host.strip() and self.pg_db.strip())

    @property
    def embedding_ready(self) -> bool:
        return bool(self.openai_api_key.strip() and self.embedding_model.strip())

    @property
    def rerank_ready(self) -> bool:
        return self.rerank_enabled and bool(self.rerank_api_key.strip())

    @property
    def auth_enabled(self) -> bool:
        """设置了 API_KEY 才开启鉴权；本地开发默认关闭，启动时会打印告警。"""
        return bool(self.api_key.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings(
        pg_host=os.getenv("PG_HOST", "127.0.0.1"),
        pg_port=_int("PG_PORT", 5432),
        pg_db=os.getenv("PG_DB", "rag_db"),
        pg_user=os.getenv("PG_USER", "rag"),
        pg_password=os.getenv("PG_PASSWORD", "rag_pwd"),
        collection_name=os.getenv("PG_COLLECTION", "kb_chunks"),
        openai_base_url=os.getenv(
            "OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        chat_model=os.getenv("CHAT_MODEL", "qwen-plus"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "qwen3.7-text-embedding-flash"),
        embedding_dims=_int("EMBEDDING_DIMS", 1024),
        rerank_enabled=_bool("RERANK_ENABLED", True),
        rerank_base_url=os.getenv("RERANK_BASE_URL", "https://dashscope.aliyuncs.com"),
        rerank_api_key=os.getenv("RERANK_API_KEY", "") or os.getenv("OPENAI_API_KEY", ""),
        rerank_model=os.getenv("RERANK_MODEL", "qwen3.7-text-rerank"),
        rewrite_enabled=_bool("REWRITE_ENABLED", True),
        similarity_mode=os.getenv("SIMILARITY_MODE", DEFAULT_SIMILARITY_MODE),
        chunk_max_chars=_int("CHUNK_MAX_CHARS", 800),
        chunk_mode=os.getenv("CHUNK_MODE", "char"),
        chunk_size=_int("CHUNK_SIZE", 500),
        chunk_overlap=_int("CHUNK_OVERLAP", 80),
        retrieve_top_n=_int("RETRIEVE_TOP_N", 20),
        rerank_top_k=_int("RERANK_TOP_K", 5),
        max_context_chars=_int("MAX_CONTEXT_CHARS", 6000),
        api_key=os.getenv("API_KEY", ""),
        api_key_header=os.getenv("API_KEY_HEADER", "X-API-Key"),
        max_ingest_chars=_int("MAX_INGEST_CHARS", 200_000),
        max_upload_bytes=_int("MAX_UPLOAD_BYTES", 1_000_000),
        max_request_bytes=_int("MAX_REQUEST_BYTES", 2_000_000),
        max_question_chars=_int("MAX_QUESTION_CHARS", 2_000),
        max_source_chars=_int("MAX_SOURCE_CHARS", 200),
        max_chunks_per_ingest=_int("MAX_CHUNKS_PER_INGEST", 2_000),
        chat_timeout_seconds=_float("CHAT_TIMEOUT_SECONDS", 60.0),
        rerank_timeout_seconds=_float("RERANK_TIMEOUT_SECONDS", 30.0),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
