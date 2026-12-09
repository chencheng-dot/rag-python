"""pytest 公共配置：每个用例前后清空 Settings 缓存，避免环境变量串味。"""
from __future__ import annotations

import pytest

from app.config import get_settings


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
