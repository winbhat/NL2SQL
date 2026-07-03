"""
sql_validator.py
----------------
Validates and lightly cleans SQL produced by Qwen before execution.

Three layers, in order — fail fast at the cheapest check:
1. Strip markdown fences / leading "SQL:" labels the model sometimes
   echoes despite instructions (instruct models do this more than
   SQLCoder did, since SQLCoder was fine-tuned hard on raw-SQL output).
2. Parse with sqlglot (dialect="sqlite"). A parse failure means
   malformed SQL -> reject before ever touching the database.
3. Semantic allowlist check: walk the parsed AST and ensure every
   table/column referenced exists in our catalogue. This catches
   hallucinated columns that are syntactically valid SQL but reference
   things that don't exist in the warehouse (a common Qwen failure mode
   on schemas it wasn't fine-tuned against, unlike SQLCoder).
4. Enforce read-only: reject anything that isn't a SELECT (no DML/DDL),
   since this is a natural-language analytics interface, not an admin tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from schema_catalog import ALL_TABLES

_ALLOWED_TABLES = {t.name for t in ALL_TABLES}
_ALLOWED_COLUMNS_BY_TABLE = {
    t.name: {c.name for c in t.columns} for t in ALL_TABLES
}


@dataclass
class ValidationResult:
    is_valid: bool
    cleaned_sql: str
    error: str | None = None


def _strip_wrapping(raw_sql: str) -> str:
    sql = raw_sql.strip()
    sql = re.sub(r"^```(sql)?", "", sql, flags=re.IGNORECASE).strip()
    sql = re.sub(r"```$", "", sql).strip()
    sql = re.sub(r"^SQL:\s*", "", sql, flags=re.IGNORECASE).strip()
    # Some instruct models continue with a trailing explanation after the
    # statement despite instructions; cut at the first statement terminator
    # if there's clearly trailing prose afterward.
    if ";" in sql:
        first_stmt, _, rest = sql.partition(";")
        if rest.strip() and not rest.strip().upper().startswith(("SELECT", "WITH")):
            sql = first_stmt + ";"
    return sql.strip()


def _is_read_only(parsed: exp.Expression) -> bool:
    return isinstance(parsed, (exp.Select, exp.Union)) or (
        isinstance(parsed, exp.With) and isinstance(parsed.this, (exp.Select, exp.Union))
    )


def _referenced_tables(parsed: exp.Expression) -> set[str]:
    return {t.name.lower() for t in parsed.find_all(exp.Table)}


def _referenced_columns_by_table(parsed: exp.Expression) -> dict[str, set[str]]:
    """Maps real table name -> set of column names referenced against it.

    - Qualified columns (f.quantity) are attributed via the alias map.
    - Unqualified columns (quantity) are attributed directly IF exactly one
      table is in scope for that SELECT (the common case for simple
      single-table questions) — there's no ambiguity to preserve there.
    - Unqualified columns in a multi-table query are skipped (genuinely
      ambiguous without resolving against live column sets per table,
      which we don't have without a real DB connection); those slip
      through this layer but will simply fail at execution time against
      the real SQLite database instead.
    """
    alias_to_table: dict[str, str] = {}
    for t in parsed.find_all(exp.Table):
        table_name = t.name.lower()
        alias = (t.alias or table_name).lower()
        alias_to_table[alias] = table_name

    single_table = next(iter(alias_to_table.values())) if len(alias_to_table) == 1 else None

    result: dict[str, set[str]] = {}
    for col in parsed.find_all(exp.Column):
        table_ref = (col.table or "").lower()
        if table_ref and table_ref in alias_to_table:
            real_table = alias_to_table[table_ref]
            result.setdefault(real_table, set()).add(col.name.lower())
        elif not table_ref and single_table:
            result.setdefault(single_table, set()).add(col.name.lower())
    return result


def validate_sql(raw_sql: str) -> ValidationResult:
    cleaned = _strip_wrapping(raw_sql)

    if not cleaned:
        return ValidationResult(False, cleaned, "Model returned empty SQL")

    try:
        parsed = sqlglot.parse_one(cleaned, dialect="sqlite")
    except Exception as e:  # sqlglot raises ParseError subclasses
        return ValidationResult(False, cleaned, f"SQL failed to parse: {e}")

    if not _is_read_only(parsed):
        return ValidationResult(False, cleaned, "Only SELECT statements are permitted")

    tables_used = _referenced_tables(parsed)
    unknown_tables = tables_used - _ALLOWED_TABLES
    if unknown_tables:
        return ValidationResult(
            False, cleaned, f"Query references unknown table(s): {sorted(unknown_tables)}"
        )

    cols_by_table = _referenced_columns_by_table(parsed)
    for table_name, cols in cols_by_table.items():
        allowed = _ALLOWED_COLUMNS_BY_TABLE.get(table_name, set())
        unknown_cols = {c for c in cols if c.lower() not in allowed}
        if unknown_cols:
            return ValidationResult(
                False, cleaned,
                f"Query references unknown column(s) {sorted(unknown_cols)} on table '{table_name}'"
            )

    # Re-render through sqlglot to normalize formatting/dialect quirks —
    # this also guards against subtly malformed-but-parseable edge cases.
    normalized_sql = parsed.sql(dialect="sqlite")
    return ValidationResult(True, normalized_sql, None)


if __name__ == "__main__":
    tests = [
        "SELECT * FROM fact_transactions;",  # valid, broad
        "```sql\nSELECT p.category, SUM(f.net_sales_amount) FROM fact_transactions f JOIN dim_product p ON f.product_key = p.product_key GROUP BY p.category;\n```",
        "DELETE FROM dim_customer;",  # must reject: not read-only
        "SELECT made_up_column FROM dim_product;",  # must reject: unknown column
        "SELECT * FROM not_a_real_table;",  # must reject: unknown table
    ]
    for sql in tests:
        result = validate_sql(sql)
        print(f"\nINPUT: {sql!r}\n -> valid={result.is_valid} error={result.error}")
        if result.is_valid:
            print(f" -> cleaned: {result.cleaned_sql}")
