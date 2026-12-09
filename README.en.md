# pgvector-backed RAG Knowledge Base QA Service

English | [简体中文](README.md)

A minimal yet complete RAG service: clean → chunk → embed → rewrite → L2 retrieval → rerank → generate answers with citations. Built from official LangChain components; the vector store is a single Docker container (PostgreSQL + pgvector), no extra retrieval service to deploy.

## Features

- **Text cleaning**: strips HTML/script tags, Markdown images, zero-width and control characters, page-number lines, punctuation-only lines and duplicate lines, while keeping paragraph boundaries
- **Three chunking modes**: by character count (100 / 500 / 1000), by paragraph, by section — character mode with 500 chars is the default
- **Idempotent, transactional ingest**: re-ingesting the same `source` replaces its old chunks (deterministic IDs + in-transaction UPSERT + per-source advisory lock), so duplicates never accumulate
- **Citations match what the model saw**: when the reference context exceeds `MAX_CONTEXT_CHARS`, only the chunks actually placed in the prompt are numbered and citation-checked
- **Euclidean (L2) retrieval**: nearest neighbours on pgvector; the value returned is a distance, not a similarity, so the field is named `vectorDistance`
- **Real reranking**: DashScope `text-rerank` reorders candidates, with two similarity gates (0.7 / 0.6)
- **Query rewriting**: short or anaphoric questions are expanded before embedding; only the embedding input changes, reranking still scores the original question
- **Cited generation**: forces `[n]` markers, strips out-of-range numbers and regenerates once, counts uncited factual sentences
- **Honest degradation**: rerank failure falls back to vector order, rewrite failure falls back to the original question, and `reranked` / `badReferences` report the truth
- **Production guards**: API-key auth, request/upload/text/question size limits, sanitized errors (no stack traces, SQL or secrets), request ID across logs and responses
- **Testable**: pytest suite with no database or network dependency, covering idempotent ingest, context truncation, auth and error sanitization

## Pipeline

```text
Ingest:
  raw text → validate → clean → chunk (3 modes) → embed
           → one transaction: advisory lock → delete old chunks of the source → deterministic-ID UPSERT

Ask:
  question → validate → [rewrite if vague] → embed → pgvector L2 search (top 20)
           → rerank → similarity gate (0.7 / 0.6) → build context within budget → LLM answer (citation check over displayed chunks only)
```

## Stack

| Component | Choice |
| --- | --- |
| Runtime | Python 3.12 |
| Web | FastAPI + uvicorn |
| RAG | LangChain (langchain-core / langchain-openai / langchain-text-splitters / langchain-postgres) |
| Vector store | PostgreSQL 16 + pgvector 0.8 (Docker) |
| Models | Any OpenAI-compatible endpoint; defaults to Alibaba Cloud DashScope (`qwen-plus` + `qwen3.7-text-embedding-flash` + `qwen3.7-text-rerank`) |

## Quick start

Requirements: Docker Desktop and Python 3.12.

```bash
# 1. Start the database (creates rag_db and enables the vector extension)
docker compose up -d

# 2. Install dependencies
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt

# 3. Configure
cp .env.example .env
# edit .env and fill in at least OPENAI_API_KEY and RERANK_API_KEY

# 4. Ingest a file (.txt / .md)
python -m app.cli ingest samples/demo.md

# 5. Ask a question
python -m app.cli ask "How large is a chunk by default?"

# 6. Serve over HTTP (port 8000 by default)
uvicorn app.main:app --reload
```

Once running, open <http://127.0.0.1:8000/docs> for interactive API docs.

## Configuration

Everything comes from `.env` or environment variables. `.env` is git-ignored — never commit real keys.

### Database

| Variable | Default | Description |
| --- | --- | --- |
| `PG_HOST` | `127.0.0.1` | Database host |
| `PG_PORT` | `5432` | Port, must match `docker-compose.yml` |
| `PG_DB` | `rag_db` | Database name |
| `PG_USER` / `PG_PASSWORD` | `rag` / `rag_pwd` | Credentials |
| `PG_COLLECTION` | `kb_chunks` | pgvector collection name |

### Models

| Variable | Default | Description |
| --- | --- | --- |
| `OPENAI_BASE_URL` | DashScope compatible endpoint | Any OpenAI-compatible endpoint |
| `OPENAI_API_KEY` | empty | Required |
| `CHAT_MODEL` | `qwen-plus` | Generation model |
| `EMBEDDING_MODEL` | `qwen3.7-text-embedding-flash` | Embedding model |
| `EMBEDDING_DIMS` | `1024` | Must match the model output, otherwise table creation / search fails on dimension mismatch |
| `RERANK_ENABLED` | `true` | Disable to fall back to pure vector ordering |
| `RERANK_BASE_URL` | `https://dashscope.aliyuncs.com` | Rerank endpoint root |
| `RERANK_API_KEY` | empty | Falls back to `OPENAI_API_KEY` when empty |
| `RERANK_MODEL` | `qwen3.7-text-rerank` | Rerank model |

### Retrieval and generation

| Variable | Default | Description |
| --- | --- | --- |
| `CHUNK_MODE` | `char` | `char` / `paragraph` / `section` |
| `CHUNK_SIZE` | `500` | Chunk size for character mode; only 100 / 500 / 1000 |
| `CHUNK_OVERLAP` | `80` | Overlap between adjacent chunks |
| `RETRIEVE_TOP_N` | `20` | Number of candidates from vector search |
| `RERANK_TOP_K` | `5` | Number of chunks passed to the prompt |
| `SIMILARITY_MODE` | `precise` | `precise` = 0.7 / `broad` = 0.6 |
| `REWRITE_ENABLED` | `true` | Rewrite vague questions before embedding |
| `CHUNK_MAX_CHARS` | `800` | Max chunk length in the prompt; longer chunks are truncated and marked |
| `MAX_CONTEXT_CHARS` | `6000` | Total budget for the reference context; citation checks only cover chunks actually displayed |

### API security and resource limits

| Variable | Default | Description |
| --- | --- | --- |
| `API_KEY` | empty | Empty = local development mode (warning at startup); set it in production |
| `API_KEY_HEADER` | `X-API-Key` | Header used for authentication |
| `MAX_INGEST_CHARS` | `200000` | Max characters per ingest request |
| `MAX_UPLOAD_BYTES` | `1000000` | Max upload size in bytes |
| `MAX_REQUEST_BYTES` | `2000000` | HTTP body cap enforced at the ASGI layer; must be ≥ `MAX_UPLOAD_BYTES` |
| `MAX_QUESTION_CHARS` | `2000` | Max characters per question |
| `MAX_SOURCE_CHARS` | `200` | Max length of a `source` identifier |
| `MAX_CHUNKS_PER_INGEST` | `2000` | Max chunks produced by one ingest request |
| `CHAT_TIMEOUT_SECONDS` | `60` | Timeout for generation / embedding calls |
| `RERANK_TIMEOUT_SECONDS` | `30` | Timeout for rerank calls |
| `LOG_LEVEL` | `INFO` | Log level |

Configuration is validated at startup (port ranges, chunk parameters, timeouts, relationships between limits); invalid configuration makes the service fail fast instead of running degraded.

## Chunking and similarity

Three chunking modes (`chunkMode` / `chunkSize` can override per request on `POST /ingest`):

| Mode | Boundary | Behaviour |
| --- | --- | --- |
| `char` | Character count | Recursive splitter preferring Chinese punctuation; size 100 / 500 / 1000 |
| `paragraph` | Blank line | One paragraph per chunk; oversized paragraphs fall back to character mode |
| `section` | Markdown `#`–`######` | One section per chunk; oversized sections fall back to paragraphs, then characters |

The similarity mode sets the rerank-score gate. Candidates below it are dropped; if none survive, **the LLM is not called** and the service answers "no relevant content found":

| Mode | Gate | When to use |
| --- | --- | --- |
| `precise` (default) | 0.7 | Answers must stick tightly to the material |
| `broad` | 0.6 | Allow looser, still relevant material |

## API

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| GET | `/health` | public | Configuration overview (models, collection, default chunking and similarity) |
| GET | `/db/status` | required | DB connectivity, pgvector version, chunk count |
| POST | `/ingest` | required | Ingest raw text, optionally with a chunking mode; re-submitting the same `source` replaces it |
| POST | `/ingest/file` | required | Upload a `.txt` / `.md` / `.markdown` file (UTF-8) |
| POST | `/ask` | required | Ask a question, optionally with a similarity mode |

When `API_KEY` is set, every endpoint except `/health` requires the key header; a missing or wrong key returns `401`. Successful responses carry `X-Request-ID` (inherited or generated), which matches the request ID in logs.

### Error response

All errors share this shape and **never include stack traces, SQL, upstream bodies or secrets**:

```json
{
  "detail": "Invalid request parameters",
  "code": "invalid_argument",
  "requestId": "3f2a9c1b8d7e4f60",
  "errors": [{"field": "body.question", "message": "String should have at least 1 character", "type": "string_too_short"}]
}
```

Common `code` values: `invalid_argument` (400), `unauthorized` (401), `payload_too_large` (413), `unsupported_media_type` (415), `upstream_unavailable` (502, model service), `service_unavailable` (503, database), `internal_error` (500, details only in logs).

### Ingest

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"text":"Chunks are 500 characters by default.","source":"demo.md","chunkMode":"section"}'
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
  "cleanStats": {"raw_chars": 40, "clean_chars": 40, "dropped_lines": 0, "deduped_lines": 0}
}
```

`replacedChunks` is the number of old chunks removed for the same source; re-ingesting identical content is idempotent (`ids` stay the same and no rows are added).

### Ask

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"question":"How large is a chunk by default?","similarityMode":"precise"}'
```

```json
{
  "answer": "Chunks are 500 characters by default [1].",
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

Field reference:

- `citationRetried`: whether the model cited non-existent numbers and was regenerated after correction
- `badReferences`: out-of-range citation numbers that remain after regeneration (already stripped)
- `uncitedClaims`: factual sentences without any citation; a high number means retrieval missed the answer
- `droppedByScore`: candidates dropped by the similarity gate
- `rewrite`: rewrite result (`used: false` means the question was not vague and was left untouched)
- `contextTruncated` / `contextDropped`: whether the reference context was cut by `MAX_CONTEXT_CHARS` and how many chunks were dropped; once truncated, `citations` and `[n]` only refer to chunks actually shown to the model

## CLI

```bash
python -m app.cli db-status
python -m app.cli ingest samples/demo.md --mode section --size 500
python -m app.cli ask "How large is a chunk by default?" --similarity broad
```

## Layout

```text
app/
├─ config.py              environment loading and startup validation
├─ errors.py              application errors (status / code / public message)
├─ logging_config.py      log format and request ID
├─ security.py            API-key dependency
├─ schemas.py             request/response contracts (Pydantic)
├─ cleaner.py             text cleaning
├─ chunker.py             three chunking modes
├─ store.py               embeddings and pgvector client
├─ rerank.py              DashScope rerank (degrades on failure)
├─ query_rewrite.py       query rewriting (falls back on failure)
├─ pipeline.py            ingest / ask flow, context budget, citation checks (service)
├─ repositories/
│  └─ vector_repository.py transactional replace-by-source ingest (mapper)
├─ main.py                FastAPI endpoints, auth, limits, error sanitization (controller)
└─ cli.py                 command line entry
tests/                    unit tests without database or network
docker/
└─ init.sql               enables the vector extension
docker-compose.yml        pgvector container
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

All tests use in-memory doubles (fake store / chat / reranker / repository) and require neither PostgreSQL nor model services. They cover:

- citation validation and `citations` using only the chunks that actually fit the context budget
- stripping out-of-range citations and regenerating once
- ingest input boundaries, empty cleaned text, and no write on embedding failure
- deterministic chunk IDs (idempotent re-ingest)
- parameter consistency of the transactional ingest SQL (real transaction/UPSERT behaviour needs an integration test)
- API auth, parameter validation, upload size/encoding limits, error sanitization, request IDs

Integration tests that need a real database (transaction rollback, concurrent ingest of the same source, `pgvector` dimension checks) should run separately after `docker compose up -d`, not in the DB-less unit-test stage of CI.

## Design notes

- **A distance is not a similarity**: `similarity_search_with_score` returns a distance under L2 (smaller is closer), hence the `vectorDistance` name so clients don't mistake it for a 0–1 score
- **DashScope compatible-mode gotcha**: `OpenAIEmbeddings` must be created with `check_embedding_ctx_length=False`, otherwise it tokenizes with tiktoken and sends token arrays, which the endpoint rejects with 400
- **Rerank scores the original question**: the rewritten query is only used for embedding, so rewrite drift cannot skew the ranking
- **The number is the citation**: references are numbered 1..n in rerank order, and `citations[].index` matches the `[n]` markers in the answer; numbering only covers chunks actually placed in the prompt, so truncated chunks are never valid citations
- **Ingest replaces by source instead of appending**: chunk IDs are deterministic (`uuid5(collection, source, chunk_index)`), and `PgVectorRepository.replace_source` deletes the source's old rows and UPSERTs the new ones in a single transaction; concurrent ingests of the same source are serialized by a PostgreSQL advisory lock
- **Idempotent is not immutable**: if the same `source` changes content, old chunks are replaced, `ids` may change and `replacedChunks` reports the cleanup count
- **Transaction boundary**: embeddings are computed outside the transaction (no long locks), while delete + write share one transaction, so a failure rolls back completely and never loses the old data
- **Body limits live at the ASGI layer**: Starlette/FastAPI do not cap request bodies, and a business-layer `len(text)` check cannot stop huge uploads; the middleware checks both `Content-Length` and streamed bytes
- **File upload route is a sync `def`**: reading and ingesting are blocking, so they run in FastAPI's thread pool instead of blocking the event loop (same for `/ingest` and `/ask`)
- **Errors expose semantics only**: controllers raise `AppError` subclasses and responses use `detail` / `code` / `requestId`; stack traces, SQL and upstream bodies stay in logs
- **Lazy client construction**: the service starts even with incomplete configuration; `/health` just reports degradation instead of refusing to boot over a missing key (auth behaves likewise: no `API_KEY` only logs a warning, suitable for local use)

## FAQ

**Startup fails with invalid configuration**: `Settings.__post_init__` validates centrally, e.g. `CHUNK_OVERLAP >= CHUNK_SIZE`, `RERANK_TOP_K > RETRIEVE_TOP_N`, `MAX_REQUEST_BYTES < MAX_UPLOAD_BYTES`, non-positive timeouts. Fix `.env` accordingly.

**401 responses**: `API_KEY` is set but the request does not carry the header (default `X-API-Key`); leave `API_KEY` empty for local development.

**413 responses**: the body or upload exceeds `MAX_REQUEST_BYTES` / `MAX_UPLOAD_BYTES`; evaluate memory and embedding cost before raising them.

**Does ingesting the same document twice double the chunks?**: no. The default replaces by `source`; `replacedChunks` shows how many old chunks were removed. Only changing chunking parameters under the same `source` rebuilds it entirely.

**Dimension mismatch on startup**: you changed the embedding model but the table already exists. `EMBEDDING_DIMS` must match the model output; after switching models, clear the collection and re-ingest (vectors from different models are not comparable).

**Rerank returns 403 / 404**: check that `RERANK_MODEL` is available for your account — DashScope model permissions differ. You can also set `RERANK_ENABLED=false` temporarily.

**Retrieval always empty**: check `chunks` in `/db/status` first; then make sure `OPENAI_API_KEY` is not empty (an empty key makes embedding fail silently).

**Port 5432 already in use**: change the port mapping in `docker-compose.yml` and `PG_PORT` in `.env` to the same value.

**Paragraph mode behaves like character mode**: check whether the cleaned text still has blank lines — blank lines are the only boundary for `paragraph` mode.

## License

[MIT](LICENSE)
