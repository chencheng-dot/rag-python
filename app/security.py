"""接口入口的权限校验。

- API_KEY 留空 = 本地开发模式，不校验（启动日志会告警）；
- 设置后所有写接口/问答接口都要求请求头携带密钥，用常量时间比较避免时序侧信道；
- 校验失败只返回统一文案，不提示“密钥错误还是缺失”，减少枚举信息。
"""
from __future__ import annotations

import secrets

from fastapi import Request

from app.config import get_settings
from app.errors import UnauthorizedError


def require_api_key(request: Request) -> None:
    settings = get_settings()
    if not settings.auth_enabled:
        return

    provided = request.headers.get(settings.api_key_header, "")
    if not provided or not secrets.compare_digest(provided, settings.api_key):
        raise UnauthorizedError("缺少或无效的访问凭证")
