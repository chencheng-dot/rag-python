"""命令行入口：python -m app.cli <db-status|ingest|ask>

CLI 与 HTTP 接口复用同一套 service/repository，保证两条入口的校验、幂等入库语义一致。
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from app.config import get_settings
from app.errors import AppError
from app.logging_config import setup_logging
from app.pipeline import RagPipeline
from app.store import ensure_ready

logger = logging.getLogger(__name__)


def _print_json(data: dict) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="Python + pgvector RAG 命令行")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("db-status", help="检查数据库连通性、pgvector 扩展与切片数")
    p_ingest = sub.add_parser("ingest", help="清洗并入库一个文本文件（同 source 重复入库会覆盖）")
    p_ingest.add_argument("path")
    p_ingest.add_argument(
        "--source",
        default=None,
        help="来源标识，默认用文件名；同一 source 再次入库会替换旧切片",
    )
    p_ingest.add_argument(
        "--mode",
        choices=["char", "paragraph", "section"],
        default=None,
        help="切片方式，默认取 CHUNK_MODE",
    )
    p_ingest.add_argument(
        "--size",
        type=int,
        choices=[100, 500, 1000],
        default=None,
        help="按字数切片时的块大小，默认取 CHUNK_SIZE",
    )
    p_ask = sub.add_parser("ask", help="对知识库提问")
    p_ask.add_argument("question")
    p_ask.add_argument(
        "--similarity",
        choices=["precise", "broad"],
        default=None,
        help="相似度模式：precise 0.7 / broad 0.6，默认取 SIMILARITY_MODE",
    )

    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)

    try:
        if args.cmd == "db-status":
            _print_json(ensure_ready(settings))
            return 0

        if not settings.embedding_ready:
            print("缺少 OPENAI_API_KEY / EMBEDDING_MODEL，无法调用向量模型", file=sys.stderr)
            return 2

        rag = RagPipeline(settings)

        if args.cmd == "ingest":
            path = Path(args.path)
            if not path.is_file():
                print(f"文件不存在或不是普通文件：{path}", file=sys.stderr)
                return 2
            try:
                raw = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                print(f"文件不是 UTF-8 编码：{path}", file=sys.stderr)
                return 2
            _print_json(rag.ingest(raw, args.source or path.name, args.mode, args.size))
            return 0

        if args.cmd == "ask":
            _print_json(rag.ask(args.question, args.similarity))
            return 0
    except AppError as exc:
        logger.error("命令执行失败：code=%s message=%s", exc.code, exc.message)
        print(f"失败：{exc.message}", file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 —— CLI 边界：记录堆栈，只向终端输出通用提示
        logger.exception("命令执行出现未处理异常")
        print("失败：服务内部错误，请查看日志", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
