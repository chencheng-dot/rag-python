"""FastAPI 入口（Controller 层）：路由、鉴权、参数校验、错误脱敏与请求上下文。

原则：
- 业务逻辑全部在 `app.pipeline` / `app.repositories`，这里只做 HTTP 适配；
- 任何异常都不把内部信息拼进响应，只返回稳定的 `detail` + `code` + `requestId`，
  内部原因（SQL、上游响应、堆栈）只写日志；
- 请求体大小在 ASGI 层兜底，文件上传在读取时再按字节数硬限制。
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import APIRouter, Depends, FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings, get_settings
from app.errors import (
    AppError,
    InvalidArgumentError,
    PayloadTooLargeError,
    ServiceUnavailableError,
    UnsupportedMediaTypeError,
)
from app.logging_config import request_id_var, setup_logging
from app.pipeline import RagPipeline
from app.schemas import (
    AskRequest,
    AskResult,
    ChunkMode,
    ChunkSize,
    DbStatusResult,
    HealthResult,
    IngestRequest,
    IngestResult,
)
from app.security import require_api_key
from app.store import ensure_ready

logger = logging.getLogger(__name__)

_ALLOWED_UPLOAD_SUFFIXES = (".txt", ".md", ".markdown")

_pipeline: RagPipeline | None = None


def get_pipeline() -> RagPipeline:
    """惰性构建（FastAPI 线程池内执行）；构造失败会由全局异常处理器转成 500 通用文案。"""
    global _pipeline
    if _pipeline is None:
        _pipeline = RagPipeline()
    return _pipeline


def reset_pipeline() -> None:
    """测试/运维重启用：释放已缓存的 pipeline。"""
    global _pipeline
    _pipeline = None


class _PayloadTooLarge(Exception):
    """ASGI 层读 body 超限的内部信号，不对外暴露。"""


class RequestContextMiddleware:
    """请求 ID + 访问日志 + 请求体字节上限（纯 ASGI，避免 BaseHTTPMiddleware 的边界问题）。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._request_id(scope)
        token = request_id_var.set(request_id)
        state = scope.setdefault("state", {})
        state["request_id"] = request_id

        settings = get_settings()
        started = time.perf_counter()
        status_code = 500
        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            declared = Headers(scope=scope).get("content-length")
            if declared and declared.isdigit() and int(declared) > settings.max_request_bytes:
                await self._send_error(
                    scope,
                    receive,
                    send,
                    request_id,
                    status_code=413,
                    code="payload_too_large",
                    detail=f"请求体超过上限 {settings.max_request_bytes} 字节",
                )
                status_code = 413
                return

            received = 0

            async def limited_receive() -> Message:
                nonlocal received
                message = await receive()
                if message["type"] == "http.request":
                    received += len(message.get("body", b""))
                    if received > settings.max_request_bytes:
                        raise _PayloadTooLarge
                return message

            try:
                await self.app(scope, limited_receive, send_wrapper)
            except _PayloadTooLarge:
                if response_started:
                    raise
                await self._send_error(
                    scope,
                    receive,
                    send,
                    request_id,
                    status_code=413,
                    code="payload_too_large",
                    detail=f"请求体超过上限 {settings.max_request_bytes} 字节",
                )
                status_code = 413
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "%s %s -> %s (%.1fms)",
                scope.get("method", "-"),
                scope.get("path", "-"),
                status_code,
                elapsed_ms,
            )
            request_id_var.reset(token)

    @staticmethod
    def _request_id(scope: Scope) -> str:
        """沿用上游（网关）传入的请求 ID，否则生成一个；限制长度与字符集，防日志注入。"""
        raw = Headers(scope=scope).get("x-request-id", "")
        cleaned = "".join(ch for ch in raw if ch.isalnum() or ch in "-_")[:64]
        return cleaned or uuid.uuid4().hex[:16]

    @staticmethod
    async def _send_error(
        scope: Scope,
        receive: Receive,
        send: Send,
        request_id: str,
        *,
        status_code: int,
        code: str,
        detail: str,
    ) -> None:
        response = JSONResponse(
            status_code=status_code,
            content={"detail": detail, "code": code, "requestId": request_id},
            headers={"X-Request-ID": request_id},
        )
        await response(scope, receive, send)


def _request_id_of(request: Request) -> str:
    return str(getattr(request.state, "request_id", "") or "-")


def _error_response(
    request: Request,
    status_code: int,
    code: str,
    detail: str,
    extra: dict | None = None,
) -> JSONResponse:
    payload: dict = {"detail": detail, "code": code, "requestId": _request_id_of(request)}
    if extra:
        payload.update(extra)
    return JSONResponse(status_code=status_code, content=payload)


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error(
                "业务异常：code=%s path=%s cause=%s",
                exc.code,
                request.url.path,
                exc.cause or exc.message,
            )
        else:
            logger.info("参数/权限校验未通过：code=%s path=%s", exc.code, request.url.path)
        return _error_response(request, exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        # 只保留字段位置、提示与类型；不返回 input/ctx，避免把请求原文回显进日志或响应
        errors = []
        for item in exc.errors():
            loc = ".".join(str(part) for part in item.get("loc", ()))
            errors.append(
                {
                    "field": loc,
                    "message": str(item.get("msg", "")),
                    "type": str(item.get("type", "")),
                }
            )
        return _error_response(
            request,
            status_code=400,
            code="invalid_argument",
            detail="请求参数不合法",
            extra={"errors": errors},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "请求处理失败"
        response = _error_response(request, exc.status_code, "http_error", detail)
        if exc.headers:
            response.headers.update(exc.headers)
        return response

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "未处理异常：method=%s path=%s", request.method, request.url.path
        )
        return _error_response(
            request,
            status_code=500,
            code="internal_error",
            detail="服务内部错误，请稍后重试",
        )


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    if not settings.auth_enabled:
        logger.warning(
            "API_KEY 未设置：/ingest、/ingest/file、/ask、/db/status 未开启鉴权，仅建议本地开发使用"
        )
    logger.info(
        "RAG 服务启动：collection=%s embedding_model=%s chat_model=%s",
        settings.collection_name,
        settings.embedding_model,
        settings.chat_model,
    )
    yield
    logger.info("RAG 服务停止")


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG（Python + LangChain + pgvector）",
        version="1.1.0",
        lifespan=_lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    _register_exception_handlers(app)

    # 所有涉及数据写入/模型调用/数据库信息的接口都需要鉴权（API_KEY 为空时放行并告警）
    protected = APIRouter(dependencies=[Depends(require_api_key)])

    @app.get("/health", response_model=HealthResult)
    def health() -> HealthResult:
        s: Settings = get_settings()
        return HealthResult(
            status="ok" if (s.pg_ready and s.embedding_ready) else "degraded",
            pgReady=s.pg_ready,
            embeddingReady=s.embedding_ready,
            rerankReady=s.rerank_ready,
            authEnabled=s.auth_enabled,
            chatModel=s.chat_model,
            embeddingModel=s.embedding_model,
            collection=s.collection_name,
            chunkMode=s.chunk_mode,
            chunkSize=s.chunk_size,
            similarityMode=s.similarity_mode,
        )

    @protected.get("/db/status", response_model=DbStatusResult)
    def db_status() -> DbStatusResult:
        try:
            return DbStatusResult(**ensure_ready())
        except Exception as exc:  # noqa: BLE001 —— 连接类异常类型不稳定，统一转 503
            logger.exception("数据库自检失败")
            raise ServiceUnavailableError("数据库暂时不可用，请稍后重试") from exc

    @protected.post("/ingest", response_model=IngestResult)
    def ingest(req: IngestRequest, rag: RagPipeline = Depends(get_pipeline)) -> IngestResult:
        return IngestResult.model_validate(
            rag.ingest(req.text, req.source, req.chunkMode, req.chunkSize)
        )

    @protected.post("/ingest/file", response_model=IngestResult)
    def ingest_file(
        file: UploadFile = File(...),
        source: str | None = Query(None, description="来源标识，默认用文件名"),
        chunkMode: ChunkMode | None = Query(None),
        chunkSize: ChunkSize | None = Query(None),
        rag: RagPipeline = Depends(get_pipeline),
    ) -> IngestResult:
        settings = get_settings()
        filename = (file.filename or "upload").strip()
        if not filename.lower().endswith(_ALLOWED_UPLOAD_SUFFIXES):
            raise UnsupportedMediaTypeError("仅支持 .txt / .md / .markdown 文本文件")

        # 多读 1 字节即可判断是否超限，避免把超大文件整体读进内存
        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise PayloadTooLargeError(
                f"上传文件超过上限 {settings.max_upload_bytes} 字节"
            )
        if not data:
            raise InvalidArgumentError("上传文件为空")
        try:
            raw = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidArgumentError("文件必须是 UTF-8 编码的纯文本") from exc

        return IngestResult.model_validate(
            rag.ingest(raw, source or filename, chunkMode, chunkSize)
        )

    @protected.post("/ask", response_model=AskResult)
    def ask(req: AskRequest, rag: RagPipeline = Depends(get_pipeline)) -> AskResult:
        return AskResult.model_validate(rag.ask(req.question, req.similarityMode))

    app.include_router(protected)
    return app


app = create_app()
