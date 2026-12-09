"""日志初始化：统一格式，并给每条日志带上请求 ID，方便串联一次请求的全链路。

请求 ID 通过 contextvars 传递，异步/线程池内都能读到；未在请求上下文时显示为 "-"。
敏感信息约定：日志里禁止输出 API Key、数据库密码、完整用户正文与问题原文
（问题只记录长度与耗时，需要排查时用 DEBUG 级别另行开启）。
"""
from __future__ import annotations

import contextvars
import logging
import sys

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(request_id)s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def setup_logging(level: str = "INFO") -> None:
    """幂等初始化根日志（重复调用不会叠加 handler）。"""
    root = logging.getLogger()
    if getattr(root, "_rag_configured", False):
        root.setLevel(level)
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    handler.addFilter(RequestIdFilter())

    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    # 第三方库的 INFO 日志偏吵，保留 WARNING 即可
    for name in ("httpx", "httpcore", "urllib3", "asyncio"):
        logging.getLogger(name).setLevel(logging.WARNING)
    root._rag_configured = True  # type: ignore[attr-defined]
