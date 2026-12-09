# 基于 pgvector 的 RAG 知识库问答服务

简体中文 | [English](README.en.md)

一个可以直接跑起来的最小可用 RAG 服务：文档清洗 → 切片 → 向量化入库 → 问题改写 → 欧氏距离检索 → 重排 → 带引用生成答案。全流程用 LangChain 官方组件拼装，向量库只要一个 Docker 容器（PostgreSQL + pgvector），不需要额外部署检索服务。

## 特性

- **数据清洗**：去 HTML/脚本标签、Markdown 图片、零宽与控制字符、页码行、纯符号行与重复行，保留段落边界
- **三种切片方式**：按字数（100 / 500 / 1000）、按段落、按章节，默认按字数 500
- **事务化幂等入库**：同一 `source` 重复入库会替换旧切片（确定性 ID + 事务内 UPSERT + 同来源 advisory lock），不会累积重复内容
- **引用编号与上下文一致**：参考资料超出 `MAX_CONTEXT_CHARS` 被截断时，只按实际进入提示词的资料编号做引用校验，不会把未展示的资料当成合法引用
- **欧氏距离检索**：pgvector 上的 L2 最近邻，返回的是距离不是相似度，接口字段直白叫 `vectorDistance`
- **真重排**：DashScope `text-rerank` 对候选做二次排序，内置 0.7 / 0.6 两档相似度门限
- **查询改写**：短问句或含指代的问题先补全再向量化，改写只影响 embedding，重排仍按原问题打分
- **带引用的生成**：强制 `[n]` 标注、越界编号自动剔除并重生成一次、统计无引用事实句
- **失败不装死**：重排失败降级为向量顺序、改写失败回退原问题，响应里如实标 `reranked` / `badReferences`
- **生产防护**：API Key 鉴权、请求体/上传文件/正文/问题长度上限、异常脱敏（不返回堆栈/SQL/密钥）、请求 ID 贯穿日志与响应
- **可测试**：内置 pytest 单测（无数据库、无网络依赖），覆盖入库幂等、上下文截断、鉴权与错误脱敏

## 链路

```text
入库：
  原文 → 校验(长度/来源/切片参数) → 清洗 → 切片(3 种方式) → embedding 向量化
       → 单事务：advisory lock → 删除同 source 旧切片 → 确定性 ID UPSERT

问答：
  问题 → 校验 → [模糊则改写] → embedding → pgvector L2 检索(top 20)
       → rerank 重排 → 相似度门限(0.7/0.6) → 按预算拼参考资料 → LLM 生成(引用校验只针对实际展示的资料)
```

## 技术栈

| 组件 | 选型 |
| --- | --- |
| 运行时 | Python 3.12 |
| Web | FastAPI + uvicorn |
| RAG 组件 | LangChain（langchain-core / langchain-openai / langchain-text-splitters / langchain-postgres） |
| 向量库 | PostgreSQL 16 + pgvector 0.8（Docker） |
| 模型 | 任意 OpenAI 兼容端点；默认阿里云 DashScope（`qwen-plus` + `qwen3.7-text-embedding-flash` + `qwen3.7-text-rerank`） |

## 快速开始

前置：Docker Desktop、Python 3.12。

```bash
# 1. 起数据库（会创建 rag_db 并启用 vector 扩展）
docker compose up -d

# 2. 装依赖
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

# 3. 配置
cp .env.example .env
# 编辑 .env，至少填写 OPENAI_API_KEY 与 RERANK_API_KEY

# 4. 入库一个文件（支持 .txt / .md）
python -m app.cli ingest samples/demo.md

# 5. 提问
python -m app.cli ask "知识库默认把正文切成多大的块？"

# 6. 起 HTTP 服务（默认 8000 端口）
uvicorn app.main:app --reload
```

服务起来后打开 <http://127.0.0.1:8000/docs> 可直接调试接口。

## 配置

全部通过 `.env` 或环境变量注入，`.env` 已加入 `.gitignore`，不要提交真实 Key。

### 数据库

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `PG_HOST` | `127.0.0.1` | 数据库地址 |
| `PG_PORT` | `5432` | 端口，与 `docker-compose.yml` 一致 |
| `PG_DB` | `rag_db` | 库名 |
| `PG_USER` / `PG_PASSWORD` | `rag` / `rag_pwd` | 账号口令 |
| `PG_COLLECTION` | `kb_chunks` | pgvector 集合名 |

### 模型

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OPENAI_BASE_URL` | DashScope 兼容模式 | OpenAI 兼容端点 |
| `OPENAI_API_KEY` | 空 | 必填 |
| `CHAT_MODEL` | `qwen-plus` | 生成模型 |
| `EMBEDDING_MODEL` | `qwen3.7-text-embedding-flash` | 向量模型 |
| `EMBEDDING_DIMS` | `1024` | 必须与向量模型输出维度一致，否则建表/检索报维度不匹配 |
| `RERANK_ENABLED` | `true` | 关闭后退化为纯向量排序 |
| `RERANK_BASE_URL` | `https://dashscope.aliyuncs.com` | 重排端点根地址 |
| `RERANK_API_KEY` | 空 | 不填则复用 `OPENAI_API_KEY` |
| `RERANK_MODEL` | `qwen3.7-text-rerank` | 重排模型 |

### 检索与生成

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHUNK_MODE` | `char` | 切片方式：`char` / `paragraph` / `section` |
| `CHUNK_SIZE` | `500` | 按字数切片的块大小，仅支持 100 / 500 / 1000 |
| `CHUNK_OVERLAP` | `80` | 相邻块重叠字数 |
| `RETRIEVE_TOP_N` | `20` | 向量召回的候选条数 |
| `RERANK_TOP_K` | `5` | 重排后进入提示词的条数 |
| `SIMILARITY_MODE` | `precise` | `precise`=0.7（精确）/ `broad`=0.6（广泛） |
| `REWRITE_ENABLED` | `true` | 是否对模糊问题做查询改写 |
| `CHUNK_MAX_CHARS` | `800` | 单块进入提示词的最大长度，超出截断并标记 |
| `MAX_CONTEXT_CHARS` | `6000` | 参考资料总预算；预算截断后引用校验只看实际展示的资料 |

### 接口安全与资源上限

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `API_KEY` | 空 | 留空 = 本地开发模式（启动日志告警）；生产必须设置 |
| `API_KEY_HEADER` | `X-API-Key` | 鉴权请求头名称 |
| `MAX_INGEST_CHARS` | `200000` | 单次入库正文最大字符数 |
| `MAX_UPLOAD_BYTES` | `1000000` | 上传文件最大字节数 |
| `MAX_REQUEST_BYTES` | `2000000` | HTTP 请求体上限（ASGI 层兜底），不能小于 `MAX_UPLOAD_BYTES` |
| `MAX_QUESTION_CHARS` | `2000` | 单次提问最大字符数 |
| `MAX_SOURCE_CHARS` | `200` | `source` 标识最大长度 |
| `MAX_CHUNKS_PER_INGEST` | `2000` | 单次入库最多切片数 |
| `CHAT_TIMEOUT_SECONDS` | `60` | 生成模型 / embedding 调用超时 |
| `RERANK_TIMEOUT_SECONDS` | `30` | 重排调用超时 |
| `LOG_LEVEL` | `INFO` | 日志级别 |

配置在启动时集中校验（端口范围、切片参数、超时、上限之间的大小关系等），非法配置会直接启动失败，避免带病运行。

## 切片与相似度

切片三种方式（`POST /ingest` 可用 `chunkMode` / `chunkSize` 单次覆盖）：

| 方式 | 边界 | 行为 |
| --- | --- | --- |
| `char` | 按字数 | 用递归分隔符切（中文标点优先），块大小 100 / 500 / 1000 |
| `paragraph` | 空行 | 一个段落一块；单段超长回退按字数切 |
| `section` | Markdown `#`~`######` | 一节一块；整节超长回退按段落、再回退按字数 |

相似度两档决定重排分门限，低于门限的候选直接丢弃；一条都不剩时**不调用 LLM**，直接回「知识库里没有找到相关内容」：

| 模式 | 门限 | 适用 |
| --- | --- | --- |
| `precise`（默认） | 0.7 | 要求答案紧扣资料 |
| `broad` | 0.6 | 允许较宽的相关资料参与 |

## API

| 方法 | 路径 | 鉴权 | 说明 |
| --- | --- | --- | --- |
| GET | `/health` | 公开 | 配置概览（模型、集合、默认切片与相似度） |
| GET | `/db/status` | 需要 | 数据库连通性、pgvector 版本、已有切片数 |
| POST | `/ingest` | 需要 | 提交正文入库，可指定切片方式；同 `source` 重复提交会覆盖 |
| POST | `/ingest/file` | 需要 | 上传 `.txt` / `.md` / `.markdown` 入库（UTF-8） |
| POST | `/ask` | 需要 | 提问，可指定相似度模式 |

设置了 `API_KEY` 后，除 `/health` 外的接口都要求请求头携带密钥；缺失或错误返回 `401`。请求成功时响应头会带 `X-Request-ID`（沿用上游传入值或自动生成），可与日志中的请求 ID 对齐排查。

### 错误响应

所有错误统一为下述结构，**不会返回堆栈、SQL、上游响应体或密钥**：

```json
{
  "detail": "请求参数不合法",
  "code": "invalid_argument",
  "requestId": "3f2a9c1b8d7e4f60",
  "errors": [{"field": "body.question", "message": "String should have at least 1 character", "type": "string_too_short"}]
}
```

常见 `code`：`invalid_argument`（400）、`unauthorized`（401）、`payload_too_large`（413）、`unsupported_media_type`（415）、`upstream_unavailable`（502，模型服务异常）、`service_unavailable`（503，数据库异常）、`internal_error`（500，未知异常，详情只进日志）。

### 入库

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"text":"知识库默认按 500 字切块。","source":"demo.md","chunkMode":"section"}'
```

```json
{
  "source": "demo.md",
  "chunks": 1,
  "chunkMode": "section",
  "chunkSize": 500,
  "skipped": false,
  "ids": ["b9b0e7a2-3f6d-5c1e-9a44-1e0c2a5f7d33"],
  "replacedChunks": 0,
  "cleanStats": {"raw_chars": 14, "clean_chars": 14, "dropped_lines": 0, "deduped_lines": 0}
}
```

`replacedChunks` 表示本次替换掉的同来源旧切片数；同一 `source` 再次提交相同内容属于幂等操作（`ids` 不变、不会新增行）。

### 提问

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"question":"知识库默认把正文切成多大的块？","similarityMode":"precise"}'
```

```json
{
  "answer": "知识库默认把正文按 500 字切块 [1]。",
  "citations": [
    {"index": 1, "source": "demo.md", "chunkIndex": 1, "vectorDistance": 0.9067, "rerankScore": 1.0}
  ],
  "retrieved": 2,
  "reranked": true,
  "similarityMode": "precise",
  "minScore": 0.7,
  "droppedByScore": 1,
  "rewrite": null,
  "uncitedClaims": 0,
  "badReferences": [],
  "citationRetried": false,
  "contextTruncated": false,
  "contextDropped": 0
}
```

字段含义：

- `citationRetried`：模型是否引用过不存在的编号、被纠正后重新生成
- `badReferences`：重生成后仍然越界、已被剔除的编号
- `uncitedClaims`：没有任何引用标记的事实句数量，偏高说明召回没给到答案
- `droppedByScore`：被相似度门限丢弃的候选数
- `rewrite`：改写结果（`used` 为 false 表示问题不模糊、未改写）
- `contextTruncated` / `contextDropped`：参考资料是否因 `MAX_CONTEXT_CHARS` 预算被截断、丢弃了几条；一旦截断，`citations` 与 `[n]` 只对应实际展示给模型的资料

## 命令行

```bash
python -m app.cli db-status
python -m app.cli ingest samples/demo.md --mode section --size 500
python -m app.cli ask "它默认切多大块？" --similarity broad
```

## 目录结构

```text
app/
├─ config.py             环境变量读取与启动期校验
├─ errors.py             统一业务异常（状态码 / code / 对外文案）
├─ logging_config.py     日志格式与请求 ID
├─ security.py           API Key 鉴权依赖
├─ schemas.py            请求/响应契约（Pydantic）
├─ cleaner.py            文本清洗
├─ chunker.py            三种切片方式
├─ store.py              embedding 与 pgvector 客户端
├─ rerank.py             DashScope 重排（失败降级）
├─ query_rewrite.py      查询改写（失败回退）
├─ pipeline.py           入库与问答主流程、上下文预算、引用校验（Service）
├─ repositories/
│  └─ vector_repository.py 事务化按来源替换入库（Mapper）
├─ main.py               FastAPI 接口、鉴权、限流/限额、错误脱敏（Controller）
└─ cli.py                命令行入口
tests/                   不依赖数据库/网络的单测
docker/
└─ init.sql              启用 vector 扩展
docker-compose.yml       pgvector 容器
```

## 测试

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

单测全部使用内存替身（fake store / chat / reranker / repository），不依赖 PostgreSQL 与模型服务；覆盖：

- 上下文预算截断后，引用校验与 `citations` 只使用实际展示的资料
- 越界引用剔除与重生成逻辑
- 入库参数边界、清洗空结果、embedding 失败不写库
- 确定性切片 ID（重复入库幂等）
- 入库事务 SQL 的输入一致性（真正的事务/UPSERT 行为需连库做集成测试）
- API 鉴权、参数校验、上传大小/编码限制、错误脱敏、请求 ID

需要真实数据库的集成测试（事务回滚、并发同 source 入库、`pgvector` 维度检查）建议在 `docker compose up -d` 后单独执行，不要放进无服务的 CI 单元测试阶段。

## 设计说明

- **距离不是相似度**：`similarity_search_with_score` 在 L2 下返回距离，越小越近，因此用 `vectorDistance` 命名，避免前端当成 0–1 相似度用
- **DashScope 兼容模式的坑**：`OpenAIEmbeddings` 必须设 `check_embedding_ctx_length=False`，否则会先 tiktoken 分词、把 token 数组发过去，接口直接 400
- **重排按原问题打分**：改写句只用于 embedding，防止改写漂移带偏排序
- **编号即出处**：参考资料按重排顺序从 1 连续编号，`citations[].index` 与文中 `[n]` 一一对应；编号只在**实际进入提示词**的资料上生效，预算截断后不会把未展示的资料算作合法引用
- **入库是「按来源替换」而不是「追加」**：切片 ID 由 `uuid5(collection, source, chunk_index)` 确定性生成，`PgVectorRepository.replace_source` 在单个事务里先删同来源旧行再 UPSERT，同一文档重复提交不会累积重复切片；同一来源的并发入库由 PG advisory lock 串行化
- **幂等不等于内容不变**：source 相同但内容变化时，旧切片会被替换，`ids` 可能变化，`replacedChunks` 会体现清理数量
- **事务边界**：embedding 在事务外完成（避免长事务占锁），删旧 + 写新在同一事务内，失败整体回滚，不会出现「删了旧的、新的没写上」
- **请求体限制放在 ASGI 层**：Starlette/FastAPI 默认不限制请求体大小，只在业务层判断 `len(text)` 挡不住超大文件上传；中间件按 `Content-Length` 与流式字节数双重兜底
- **上传路由用同步 def**：文件读取与入库都是阻塞调用，交给 FastAPI 线程池执行，避免堵住事件循环（`/ingest`、`/ask` 同理）
- **异常只暴露语义**：Controller 只抛 `AppError` 子类，响应统一 `detail` / `code` / `requestId`；堆栈、SQL、上游响应只进日志
- **惰性构建客户端**：缺少配置时服务仍能启动，`/health` 只报降级，不会因一个 Key 没填就起不来（鉴权同理：不配 `API_KEY` 只告警，适合本地）

## 常见问题

**启动即失败，提示配置不合法**：`Settings.__post_init__` 会集中校验，例如 `CHUNK_OVERLAP >= CHUNK_SIZE`、`RERANK_TOP_K > RETRIEVE_TOP_N`、`MAX_REQUEST_BYTES < MAX_UPLOAD_BYTES`、超时非正数等；按提示改 `.env`。

**返回 401**：设置了 `API_KEY` 但请求没带对应请求头（默认 `X-API-Key`）；本地开发可置空 `API_KEY` 关闭鉴权。

**返回 413**：请求体或上传文件超过 `MAX_REQUEST_BYTES` / `MAX_UPLOAD_BYTES`；调大上限前先评估内存与 embedding 成本。

**同一文档入库两次，切片数翻倍了吗**：不会。默认按 `source` 替换，`replacedChunks` 表示被清理的旧切片数；只有同一 `source` 下改了切片参数才会整体重建。

**启动报维度不匹配**：换了向量模型但表已存在。`EMBEDDING_DIMS` 必须与模型输出一致；换模型后需清空集合重新入库（不同模型的向量不可混用）。

**重排返回 403 / 404**：确认 `RERANK_MODEL` 在该账号下可用，DashScope 不同模型权限不一致；也可临时 `RERANK_ENABLED=false`。

**检索一直为空**：先看 `/db/status` 的 `chunks` 是否为 0；再检查 `OPENAI_API_KEY` 是否为空（空 Key 会导致向量化失败但服务不报错）。

**5432 端口被占用**：改 `docker-compose.yml` 的端口映射与 `.env` 的 `PG_PORT` 为同一值即可。

**按段落切结果和按字数一样**：检查清洗后的正文是否还有空行——空行是 `paragraph` 模式的唯一边界。

## 许可

[MIT](LICENSE)

