"""统一业务异常。

设计约定：
- 业务异常（`AppError` 子类）携带可以直接返回给前端的 `message` 与稳定的 `code`；
- 系统异常（数据库、上游 HTTP、未知异常）一律在边界层转换为 `AppError`，
  原始异常只进日志，绝不拼进响应，避免泄露堆栈、SQL、内部地址或密钥。
"""
from __future__ import annotations


class AppError(Exception):
    """所有可预期错误的基类。`message` 必须是可以公开的中文提示。"""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, cause: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        # 内部排查线索：只写日志，不返回给调用方
        self.cause = cause


class InvalidArgumentError(AppError):
    status_code = 400
    code = "invalid_argument"


class UnauthorizedError(AppError):
    status_code = 401
    code = "unauthorized"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMediaTypeError(AppError):
    status_code = 415
    code = "unsupported_media_type"


class UpstreamServiceError(AppError):
    status_code = 502
    code = "upstream_unavailable"


class ServiceUnavailableError(AppError):
    status_code = 503
    code = "service_unavailable"
