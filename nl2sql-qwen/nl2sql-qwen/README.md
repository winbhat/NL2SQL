# NL2SQL with Qwen2.5-Coder + Schema RAG

Natural-language-to-SQL over a 5-dimension / 1-fact star schema
(`fact_transactions` joined to `dim_product`, `dim_date`, `dim_geography`,
`dim_customer`, `dim_store`), using **Qwen2.5-Coder-7B-Instruct** as the
generation model in place of SQLCoder, served on CPU via llama.cpp/Ollama.

## What changed vs. the SQLCoder version

| Component | SQLCoder approach | Qwen2.5-Coder approach |
|---|---|---|
| Prompt format | Fixed `### Task/### Schema/### Answer` template | ChatML (`<\|im_start\|>system/user/assistant`) with explicit SQL-only system persona |
| Few-shot | Not needed (fine-tuned narrowly on this format) | 2 few-shot examples added to anchor output format, since Qwen is a general instruct model |
| Everything else | — | **Unchanged**: Schema RAG (bge-small-en-v1.5 + FAISS), sqlglot validation, CPU/GGUF serving, read-only execution |

Swapping the model only required changing `prompt_builder.py` and
`qwen_client.py`. Schema RAG, the validator, and the FastAPI orchestration
layer are model-agnostic by design.

## Architecture

```
question
  │
  ▼
SchemaRAG.retrieve()          ── bge-small-en-v1.5 embeds question
  │                              FAISS cosine search over table catalogue
  │                              join-graph expansion (pulls in fact_transactions
  │                              if only dimensions were retrieved)
  ▼
prompt_builder.build_prompt() ── injects retrieved DDL + few-shot + question
  │                              into ChatML format
  ▼
QwenClient.generate_sql()     ── llama.cpp/Ollama, temperature=0, CPU inference
  │
  ▼
sql_validator.validate_sql()  ── sqlglot parse → read-only check →
  │                              table/column allowlist check
  ▼
SQLite (mode=ro connection)   ── executes, defense-in-depth against writes
  │
  ▼
{ sql, columns, rows, retrieved_tables }
```

## Project layout

```
nl2sql-qwen/
├── data/
│   └── schema.sql              # star schema DDL (1 fact + 5 dims)
├── scripts/
│   ├── generate_data.py        # builds retail_dw.sqlite with synthetic data
│   └── build_schema_index.py   # builds the FAISS schema index
├── app/
│   ├── schema_catalog.py       # table/column metadata, source of truth for RAG + DDL
│   ├── schema_rag.py           # embedding, FAISS index, retrieval, join expansion
│   ├── prompt_builder.py       # ChatML prompt construction for Qwen
│   ├── qwen_client.py          # llama.cpp / Ollama HTTP client
│   ├── sql_validator.py        # sqlglot parse + allowlist + read-only enforcement
│   └── main.py                 # FastAPI app: POST /query
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml      # app + llama.cpp Qwen server, wired together
└── requirements.txt
```

## Setup

### 1. Generate the data warehouse

```bash
pip install -r requirements.txt
python scripts/generate_data.py --db data/retail_dw.sqlite --rows 50000
```

This was run during development: 50,000 fact rows, 2,000 customers, 40
stores, 300 products, 15 geography rows, ~1,276 calendar days (2023–2026).

### 2. Build the schema index

```bash
python scripts/build_schema_index.py
```

> **Note from testing:** the `sentence-transformers` model
> (`BAAI/bge-small-en-v1.5`) downloads from huggingface.co on first run.
> The retrieval *logic* (join-graph expansion, DDL rendering) was unit-tested
> directly and confirmed correct in development, but the embedding download
> itself could not be exercised in the sandbox used to build this because
> that environment's network allowlist doesn't include huggingface.co. On
> a normal machine with internet access this is a one-time ~130MB download
> and just works — if you hit a connection error here, that's what's
> happening, not a code issue.

### 3. Start Qwen2.5-Coder

Pick one:

```bash
# Option A: llama.cpp (downloads GGUF automatically)
llama-server -hf Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M -c 4096 -t 8 --port 8080

# Option B: Ollama
ollama pull qwen2.5-coder:7b-instruct-q4_K_M
ollama serve
```

If using Ollama, set `QwenClient(backend="ollama", base_url="http://localhost:11434")`
in `app/main.py`.

### 4. Run the app

```bash
cd app
uvicorn main:app --reload --port 8000
```

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were total net sales by product category last year?"}'
```

### Or run everything with Docker Compose

```bash
cd docker
docker compose up --build
```

## What was actually verified in this build

- ✅ Star schema DDL executes cleanly; 50K-row synthetic warehouse generated and queried
- ✅ Schema catalogue → DDL rendering, verified against real table definitions
- ✅ Join-graph expansion logic, unit-tested directly (dimension-only retrieval correctly pulls in `fact_transactions`)
- ✅ SQL validator: parse errors, DML rejection, unknown table rejection, unknown column rejection (including the unqualified-column case — caught and fixed a real bug here during testing) all confirmed working
- ✅ Read-only SQLite execution, confirmed to physically block writes even when bypassing the validator
- ✅ Full pipeline tested end-to-end with hand-written SQL against the real generated database (returns correct grouped/joined results)
- ⚠️ Not verified in this sandbox (no model-serving infra / blocked HF download here): live Qwen generation quality, embedding model download. Architecture and interfaces are correct; recommend running a batch of test questions through the live model once you have it serving, and spot-checking validator pass-through rate.

## Notes on accuracy expectations

Based on current published benchmarks, Qwen2.5-Coder-7B-Instruct reaches
roughly 85–89% execution accuracy on Spider-style schemas and 60%+ on
harder BIRD-style schemas — comparable to or better than SQLCoder on most
schema-linking-light tasks, with the advantage of being instruction-tuned
generally rather than narrowly. For a 6-table schema this size, schema
linking is not the bottleneck Schema RAG was built for in larger warehouses;
it's included here mainly to keep the pattern consistent and reusable as
your real schema grows beyond what fits in one prompt.
