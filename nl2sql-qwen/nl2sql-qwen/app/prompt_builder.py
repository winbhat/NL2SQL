"""
prompt_builder.py
------------------
Builds the final prompt sent to Qwen2.5-Coder-Instruct.

Qwen2.5-Coder uses the ChatML format:
    <|im_start|>system\n...<|im_end|>\n
    <|im_start|>user\n...<|im_end|>\n
    <|im_start|>assistant\n

Design choices specific to swapping SQLCoder -> Qwen2.5-Coder:
- SQLCoder was trained on a fixed instruction template ("### Task / ###
  Database Schema / ### Answer"); it expects schema-then-question with
  minimal extra instruction. Qwen2.5-Coder-Instruct is a general
  instruction-tuned chat model, so it benefits from (a) an explicit
  system role establishing the SQL-only persona, (b) a couple of
  few-shot examples to anchor output format (no markdown fences, no
  explanation), and (c) explicit dialect + "use only these tables"
  constraints since Qwen wasn't narrowly fine-tuned for SQL like
  SQLCoder was.
- We keep the schema block identical regardless of model — that part is
  produced by Schema RAG and is model-agnostic.
"""

from textwrap import dedent

SYSTEM_PROMPT = dedent("""\
    You are a precise SQL generator for a SQLite analytical data warehouse.
    Rules:
    - Output ONLY a single valid SQLite SELECT statement. No explanation, no markdown fences, no comments in the output.
    - Use ONLY the tables and columns provided in the schema below. Never invent columns or tables.
    - Always join fact_transactions to dimension tables using the documented foreign keys.
    - For revenue/sales amount questions, use net_sales_amount unless the user explicitly asks for cost or gross amount.
    - For "how many" questions about transactions/items, use SUM(quantity) or COUNT(*) as appropriate to the grain asked.
    - Prefer explicit JOIN ... ON syntax over implicit comma joins.
    - If the question is ambiguous about a time period, do not invent a date filter — only filter by date if the user specified one.
""")

FEW_SHOT_EXAMPLES = [
    {
        "schema_note": "fact_transactions, dim_product, dim_date",
        "question": "What was total net sales by product category in 2025?",
        "sql": (
            "SELECT p.category, SUM(f.net_sales_amount) AS total_sales\n"
            "FROM fact_transactions f\n"
            "JOIN dim_product p ON f.product_key = p.product_key\n"
            "JOIN dim_date d ON f.date_key = d.date_key\n"
            "WHERE d.year = 2025\n"
            "GROUP BY p.category\n"
            "ORDER BY total_sales DESC;"
        ),
    },
    {
        "schema_note": "fact_transactions, dim_customer, dim_store, dim_geography",
        "question": "List the top 5 customers by net sales in stores located in Luxembourg.",
        "sql": (
            "SELECT c.customer_name, SUM(f.net_sales_amount) AS total_sales\n"
            "FROM fact_transactions f\n"
            "JOIN dim_customer c ON f.customer_key = c.customer_key\n"
            "JOIN dim_store s ON f.store_key = s.store_key\n"
            "JOIN dim_geography g ON s.geography_key = g.geography_key\n"
            "WHERE g.country = 'Luxembourg'\n"
            "GROUP BY c.customer_name\n"
            "ORDER BY total_sales DESC\n"
            "LIMIT 5;"
        ),
    },
]


def _format_few_shot() -> str:
    blocks = []
    for ex in FEW_SHOT_EXAMPLES:
        blocks.append(f"Question: {ex['question']}\nSQL: {ex['sql']}")
    return "\n\n".join(blocks)


def build_prompt(question: str, schema_ddl: str) -> str:
    """Returns the full ChatML-formatted prompt string ready to send to
    the Qwen2.5-Coder-Instruct GGUF model via llama.cpp / Ollama."""
    user_content = dedent(f"""\
        ### Database Schema
        {schema_ddl}

        ### Examples
        {_format_few_shot()}

        ### Task
        Question: {question}
        SQL:""")

    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return prompt
