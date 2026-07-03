"""
schema_catalog.py
------------------
Hand-authored metadata catalogue for the star schema. This is the source
of truth for Schema RAG: each entry becomes one retrievable "chunk"
(embedded once at index time) and also the source for generating the
compact DDL block injected into the Qwen prompt at inference time.

Why chunk per-table (not per-column or per-database):
- Per-database is too coarse: a 6-table schema's full DDL is already
  small, but in real warehouses with 200+ tables you cannot fit
  everything in context, so retrieval must operate at table grain.
- Per-column is too fine: it loses join-key relationships and produces
  fragmented context (e.g. retrieving "discount_amount" without also
  surfacing "fact_transactions" and its FKs is useless to the model).
- Per-table is the sweet spot: one chunk = one retrievable unit that
  carries table purpose + full column list + FK relationships, which is
  exactly what the LLM needs to write a correct join.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ColumnSpec:
    name: str
    dtype: str
    description: str
    is_pk: bool = False
    fk_table: str | None = None
    fk_column: str | None = None


@dataclass
class TableSpec:
    name: str
    kind: str  # "fact" | "dimension"
    description: str
    columns: List[ColumnSpec] = field(default_factory=list)
    synonyms: List[str] = field(default_factory=list)  # business terms a user might type

    def to_ddl(self) -> str:
        """Render a compact CREATE TABLE block — this is what gets
        injected into the Qwen prompt, NOT the full schema.sql."""
        lines = [f"CREATE TABLE {self.name} ("]
        col_lines = []
        for c in self.columns:
            piece = f"  {c.name} {c.dtype}"
            if c.is_pk:
                piece += " PRIMARY KEY"
            if c.fk_table:
                piece += f" REFERENCES {c.fk_table}({c.fk_column})"
            col_lines.append(piece)
        lines.append(",\n".join(col_lines))
        lines.append(");")
        ddl = "\n".join(lines)
        comment = f"-- {self.description}"
        return f"{comment}\n{ddl}"

    def to_embedding_text(self) -> str:
        """Natural-language description used to build the embedding.
        This is deliberately richer than the DDL: it includes business
        synonyms so a query like 'how many units did we sell' retrieves
        fact_transactions even though the column is 'quantity'."""
        col_desc = "; ".join(f"{c.name} ({c.description})" for c in self.columns)
        syn = ", ".join(self.synonyms) if self.synonyms else ""
        return (
            f"Table {self.name} [{self.kind}]: {self.description}. "
            f"Columns: {col_desc}. Also known as / related terms: {syn}."
        )


# ---------------------------------------------------------------------------
# Catalogue definition — must match data/schema.sql exactly
# ---------------------------------------------------------------------------

dim_date = TableSpec(
    name="dim_date",
    kind="dimension",
    description="Calendar dimension, one row per calendar day, used for all time-based filtering and grouping",
    synonyms=["time", "calendar", "year", "month", "quarter", "fiscal year", "weekday", "period"],
    columns=[
        ColumnSpec("date_key", "INTEGER", "surrogate key, format YYYYMMDD", is_pk=True),
        ColumnSpec("full_date", "DATE", "actual calendar date"),
        ColumnSpec("day_of_week", "TEXT", "name of weekday e.g. Monday"),
        ColumnSpec("day_of_month", "INTEGER", "day number 1-31"),
        ColumnSpec("month_num", "INTEGER", "month number 1-12"),
        ColumnSpec("month_name", "TEXT", "month name e.g. January"),
        ColumnSpec("quarter", "INTEGER", "calendar quarter 1-4"),
        ColumnSpec("year", "INTEGER", "calendar year"),
        ColumnSpec("is_weekend", "INTEGER", "1 if Saturday/Sunday else 0"),
        ColumnSpec("is_holiday", "INTEGER", "1 if public holiday else 0"),
        ColumnSpec("fiscal_year", "INTEGER", "fiscal year, starts in April"),
    ],
)

dim_product = TableSpec(
    name="dim_product",
    kind="dimension",
    description="Product catalogue dimension describing each sellable SKU",
    synonyms=["item", "SKU", "merchandise", "category", "brand"],
    columns=[
        ColumnSpec("product_key", "INTEGER", "surrogate key", is_pk=True),
        ColumnSpec("product_sku", "TEXT", "business/natural key for the product"),
        ColumnSpec("product_name", "TEXT", "display name of the product"),
        ColumnSpec("category", "TEXT", "top-level category e.g. Electronics, Apparel"),
        ColumnSpec("sub_category", "TEXT", "sub-category e.g. Mobile Phones"),
        ColumnSpec("brand", "TEXT", "brand name"),
        ColumnSpec("unit_cost", "NUMERIC(10,2)", "cost to the business per unit"),
        ColumnSpec("unit_price", "NUMERIC(10,2)", "list/selling price per unit"),
        ColumnSpec("is_active", "INTEGER", "1 if currently sold, 0 if discontinued"),
    ],
)

dim_geography = TableSpec(
    name="dim_geography",
    kind="dimension",
    description="Geography dimension for country/region/city level analysis, linked from both store and transaction grain",
    synonyms=["location", "country", "region", "city", "market"],
    columns=[
        ColumnSpec("geography_key", "INTEGER", "surrogate key", is_pk=True),
        ColumnSpec("country", "TEXT", "country name"),
        ColumnSpec("region", "TEXT", "multi-country region grouping e.g. Benelux"),
        ColumnSpec("state_province", "TEXT", "state or province, nullable"),
        ColumnSpec("city", "TEXT", "city name"),
        ColumnSpec("postal_code", "TEXT", "postal code, nullable"),
    ],
)

dim_customer = TableSpec(
    name="dim_customer",
    kind="dimension",
    description="Customer dimension with segmentation and loyalty attributes",
    synonyms=["client", "buyer", "shopper", "loyalty", "segment"],
    columns=[
        ColumnSpec("customer_key", "INTEGER", "surrogate key", is_pk=True),
        ColumnSpec("customer_id", "TEXT", "business/natural key for the customer"),
        ColumnSpec("customer_name", "TEXT", "full name of the customer"),
        ColumnSpec("customer_segment", "TEXT", "Consumer, Corporate, or SMB"),
        ColumnSpec("loyalty_tier", "TEXT", "Bronze, Silver, Gold, or Platinum"),
        ColumnSpec("signup_date_key", "INTEGER", "date the customer first signed up",
                   fk_table="dim_date", fk_column="date_key"),
        ColumnSpec("is_active", "INTEGER", "1 if active, 0 if churned"),
    ],
)

dim_store = TableSpec(
    name="dim_store",
    kind="dimension",
    description="Physical or online store/channel dimension",
    synonyms=["shop", "outlet", "branch", "channel", "location of sale"],
    columns=[
        ColumnSpec("store_key", "INTEGER", "surrogate key", is_pk=True),
        ColumnSpec("store_code", "TEXT", "business/natural key for the store"),
        ColumnSpec("store_name", "TEXT", "display name of the store"),
        ColumnSpec("store_type", "TEXT", "Flagship, Outlet, Online, or Kiosk"),
        ColumnSpec("geography_key", "INTEGER", "location of the store",
                   fk_table="dim_geography", fk_column="geography_key"),
        ColumnSpec("opened_date_key", "INTEGER", "date the store opened",
                   fk_table="dim_date", fk_column="date_key"),
        ColumnSpec("square_footage", "INTEGER", "physical size of the store in sq ft"),
    ],
)

fact_transactions = TableSpec(
    name="fact_transactions",
    kind="fact",
    description=(
        "Central fact table at the grain of one row per line-item per sales transaction. "
        "Joins to all five dimensions: dim_date, dim_product, dim_customer, dim_store, dim_geography. "
        "Use this table for any question about sales, revenue, quantity sold, discounts, or transactions."
    ),
    synonyms=["sales", "revenue", "orders", "purchases", "basket", "line item", "transactions"],
    columns=[
        ColumnSpec("transaction_id", "INTEGER", "surrogate key for the transaction header", is_pk=True),
        ColumnSpec("transaction_line_id", "INTEGER", "line number within the basket"),
        ColumnSpec("date_key", "INTEGER", "when the transaction occurred",
                   fk_table="dim_date", fk_column="date_key"),
        ColumnSpec("product_key", "INTEGER", "product sold",
                   fk_table="dim_product", fk_column="product_key"),
        ColumnSpec("customer_key", "INTEGER", "customer who purchased",
                   fk_table="dim_customer", fk_column="customer_key"),
        ColumnSpec("store_key", "INTEGER", "store where the sale occurred",
                   fk_table="dim_store", fk_column="store_key"),
        ColumnSpec("geography_key", "INTEGER", "location of the sale",
                   fk_table="dim_geography", fk_column="geography_key"),
        ColumnSpec("quantity", "INTEGER", "units sold on this line"),
        ColumnSpec("unit_price", "NUMERIC(10,2)", "price per unit at time of sale"),
        ColumnSpec("discount_amount", "NUMERIC(10,2)", "discount applied to this line"),
        ColumnSpec("tax_amount", "NUMERIC(10,2)", "tax applied to this line"),
        ColumnSpec("net_sales_amount", "NUMERIC(12,2)", "final amount charged: (qty*price)-discount+tax. This is 'revenue'/'sales'."),
        ColumnSpec("cost_amount", "NUMERIC(12,2)", "cost of goods sold for this line"),
        ColumnSpec("payment_method", "TEXT", "Card, Cash, or Wallet"),
    ],
)

ALL_TABLES: List[TableSpec] = [
    fact_transactions, dim_date, dim_product, dim_geography, dim_customer, dim_store,
]

# Pre-computed join graph, used both for retrieval expansion (rule 2 below)
# and for a deterministic safety net in the prompt ("Valid joins" section).
JOIN_EDGES = [
    ("fact_transactions", "date_key", "dim_date", "date_key"),
    ("fact_transactions", "product_key", "dim_product", "product_key"),
    ("fact_transactions", "customer_key", "dim_customer", "customer_key"),
    ("fact_transactions", "store_key", "dim_store", "store_key"),
    ("fact_transactions", "geography_key", "dim_geography", "geography_key"),
    ("dim_store", "geography_key", "dim_geography", "geography_key"),
    ("dim_customer", "signup_date_key", "dim_date", "date_key"),
    ("dim_store", "opened_date_key", "dim_date", "date_key"),
]
