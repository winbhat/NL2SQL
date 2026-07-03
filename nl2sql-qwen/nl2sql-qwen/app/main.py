"""
main.py
-------
FastAPI application exposing POST /query : { "question": "..." } ->
{ sql, rows, columns, retrieved_tables }

End-to-end flow:
  question
    -> SchemaRAG.retrieve()        (top-k relevant tables + join edges)
    -> prompt_builder.build_prompt() (ChatML prompt for Qwen)
    -> QwenClient.generate_sql()   (CPU inference via llama.cpp/Ollama)
    -> sql_validator.validate_sql() (parse, read-only, allowlist checks)
    -> execute against SQLite      (read-only connection)
    -> return rows + the SQL itself (always show the SQL — never just
       the answer — so the user/analyst can verify it)

Run:
    uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from prompt_builder import build_prompt
from qwen_client import QwenClient
from schema_rag import SchemaRAG
from sql_validator import validate_sql

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "retail_dw.sqlite"
MAX_ROWS_RETURNED = 200

app = FastAPI(title="NL2SQL — Qwen2.5-Coder + Schema RAG")
rag = SchemaRAG(top_k=3)
qwen = QwenClient()  # defaults to llama.cpp server at localhost:8080


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    retrieved_tables: list[str]
    sql: str
    columns: list[str]
    rows: list[list]
    row_count: int
    truncated: bool


@app.on_event("startup")
def load_schema_index():
    # Fails loudly and early if the FAISS index hasn't been built yet —
    # better than a confusing error on the first real request.
    rag.load_index()


def _execute_readonly(sql: str) -> tuple[list[str], list[list]]:
    # URI mode=ro opens a connection that physically cannot write,
    # even if a query slipped past validate_sql() — defense in depth.
    uri = f"file:{DB_PATH}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = cursor.fetchmany(MAX_ROWS_RETURNED + 1)
        return columns, rows
    finally:
        conn.close()


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(400, "question must not be empty")

    tables = rag.retrieve(req.question)
    schema_ddl = rag.render_ddl_block(req.question)

    prompt = build_prompt(req.question, schema_ddl)
    raw_sql = qwen.generate_sql(prompt)

    result = validate_sql(raw_sql)
    if not result.is_valid:
        raise HTTPException(
            422,
            f"Generated SQL failed validation: {result.error}. Raw output: {raw_sql!r}",
        )

    try:
        columns, rows = _execute_readonly(result.cleaned_sql)
    except sqlite3.Error as e:
        raise HTTPException(500, f"SQL was valid but failed to execute: {e}")

    truncated = len(rows) > MAX_ROWS_RETURNED
    rows = rows[:MAX_ROWS_RETURNED]

    return QueryResponse(
        question=req.question,
        retrieved_tables=[t.name for t in tables],
        sql=result.cleaned_sql,
        columns=columns,
        rows=[list(r) for r in rows],
        row_count=len(rows),
        truncated=truncated,
    )


@app.get("/health")
def health():
    return {"status": "ok", "db_exists": DB_PATH.exists()}
