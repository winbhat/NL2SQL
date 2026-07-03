"""
generate_data.py
-----------------
Builds the star-schema SQLite database (schema.sql) and fills it with
synthetic but realistic data: 5 dimension tables + 1 fact table.

Run:
    python scripts/generate_data.py --db data/retail_dw.sqlite --rows 50000
"""

import argparse
import random
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

random.seed(42)

# ---------------------------------------------------------------------------
# Reference data pools
# ---------------------------------------------------------------------------
CATEGORIES = {
    "Electronics": ["Mobile Phones", "Laptops", "Audio", "Wearables"],
    "Apparel": ["Men", "Women", "Kids", "Footwear"],
    "Home & Living": ["Furniture", "Kitchenware", "Decor"],
    "Grocery": ["Beverages", "Snacks", "Fresh Produce"],
    "Beauty": ["Skincare", "Haircare", "Fragrance"],
}
BRANDS = ["Aurora", "Nimbus", "Vertex", "Northbridge", "Solace", "Marlowe", "Quanta", "Halcyon"]

COUNTRIES_REGIONS = {
    "Luxembourg": ["Luxembourg City", "Esch-sur-Alzette", "Differdange"],
    "Belgium": ["Brussels", "Antwerp", "Ghent"],
    "France": ["Paris", "Lyon", "Marseille"],
    "Germany": ["Berlin", "Munich", "Frankfurt"],
    "Netherlands": ["Amsterdam", "Rotterdam", "Utrecht"],
}
REGION_GROUP = {
    "Luxembourg": "Benelux", "Belgium": "Benelux", "Netherlands": "Benelux",
    "France": "Europe West", "Germany": "Europe West",
}

CUSTOMER_SEGMENTS = ["Consumer", "Corporate", "SMB"]
LOYALTY_TIERS = ["Bronze", "Silver", "Gold", "Platinum"]
STORE_TYPES = ["Flagship", "Outlet", "Online", "Kiosk"]
PAYMENT_METHODS = ["Card", "Cash", "Wallet"]

FIRST_NAMES = ["Liam", "Emma", "Noah", "Olivia", "Lucas", "Mia", "Hugo", "Sofia", "Felix", "Anna"]
LAST_NAMES = ["Schmidt", "Dubois", "Janssen", "Müller", "Rossi", "Garcia", "Kowalski", "Janssens"]


def date_range(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def build_schema(conn: sqlite3.Connection, schema_path: Path):
    conn.executescript(schema_path.read_text())


def populate_dim_date(conn, start: date, end: date):
    rows = []
    for d in date_range(start, end):
        date_key = int(d.strftime("%Y%m%d"))
        rows.append((
            date_key, d.isoformat(), d.strftime("%A"), d.day, d.month,
            d.strftime("%B"), (d.month - 1) // 3 + 1, d.year,
            1 if d.weekday() >= 5 else 0,
            1 if (d.month, d.day) in {(1, 1), (12, 25), (5, 1)} else 0,
            d.year if d.month >= 4 else d.year - 1,  # simple fiscal year (Apr start)
        ))
    conn.executemany(
        "INSERT INTO dim_date VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows
    )


def populate_dim_geography(conn):
    rows = []
    for country, cities in COUNTRIES_REGIONS.items():
        for city in cities:
            rows.append((country, REGION_GROUP[country], None, city, None))
    conn.executemany(
        "INSERT INTO dim_geography (country, region, state_province, city, postal_code) "
        "VALUES (?,?,?,?,?)", rows
    )


def populate_dim_product(conn, n_products=300):
    rows = []
    for i in range(n_products):
        category = random.choice(list(CATEGORIES.keys()))
        sub_category = random.choice(CATEGORIES[category])
        brand = random.choice(BRANDS)
        unit_cost = round(random.uniform(2, 400), 2)
        unit_price = round(unit_cost * random.uniform(1.3, 2.5), 2)
        rows.append((
            f"SKU-{i:05d}", f"{brand} {sub_category} {i}", category, sub_category,
            brand, unit_cost, unit_price, 1
        ))
    conn.executemany(
        "INSERT INTO dim_product (product_sku, product_name, category, sub_category, "
        "brand, unit_cost, unit_price, is_active) VALUES (?,?,?,?,?,?,?,?)", rows
    )


def populate_dim_customer(conn, n_customers, date_keys):
    rows = []
    for i in range(n_customers):
        fn, ln = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
        rows.append((
            f"CUST-{i:06d}", f"{fn} {ln}", random.choice(CUSTOMER_SEGMENTS),
            random.choice(LOYALTY_TIERS), random.choice(date_keys), 1
        ))
    conn.executemany(
        "INSERT INTO dim_customer (customer_id, customer_name, customer_segment, "
        "loyalty_tier, signup_date_key, is_active) VALUES (?,?,?,?,?,?)", rows
    )


def populate_dim_store(conn, n_stores, geography_keys, date_keys):
    rows = []
    for i in range(n_stores):
        rows.append((
            f"STR-{i:04d}", f"Store {i:04d}", random.choice(STORE_TYPES),
            random.choice(geography_keys), random.choice(date_keys),
            random.randint(50, 2000)
        ))
    conn.executemany(
        "INSERT INTO dim_store (store_code, store_name, store_type, geography_key, "
        "opened_date_key, square_footage) VALUES (?,?,?,?,?,?)", rows
    )


def populate_fact_transactions(conn, n_rows, date_keys, product_ids, customer_ids,
                                store_geo_pairs):
    rows = []
    txn_id = 1
    while len(rows) < n_rows:
        line_count = random.randint(1, 4)  # basket size
        date_key = random.choice(date_keys)
        customer_key = random.choice(customer_ids)
        store_key, geography_key = random.choice(store_geo_pairs)
        for line_no in range(1, line_count + 1):
            if len(rows) >= n_rows:
                break
            product_key, unit_price = random.choice(product_ids)
            qty = random.randint(1, 5)
            gross = round(qty * unit_price, 2)
            discount = round(gross * random.choice([0, 0, 0, 0.05, 0.10, 0.15]), 2)
            tax = round((gross - discount) * 0.17, 2)  # LU VAT-like rate
            net = round(gross - discount + tax, 2)
            cost = round(qty * unit_price * random.uniform(0.45, 0.65), 2)
            rows.append((
                line_no, date_key, product_key, customer_key, store_key, geography_key,
                qty, unit_price, discount, tax, net, cost,
                random.choice(PAYMENT_METHODS)
            ))
        txn_id += 1
    conn.executemany(
        "INSERT INTO fact_transactions (transaction_line_id, date_key, product_key, "
        "customer_key, store_key, geography_key, quantity, unit_price, discount_amount, "
        "tax_amount, net_sales_amount, cost_amount, payment_method) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/retail_dw.sqlite")
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--customers", type=int, default=2_000)
    parser.add_argument("--stores", type=int, default=40)
    args = parser.parse_args()

    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")

    schema_path = Path(__file__).resolve().parent.parent / "data" / "schema.sql"
    build_schema(conn, schema_path)

    print("Populating dim_date ...")
    start, end = date(2023, 1, 1), date(2026, 6, 29)
    populate_dim_date(conn, start, end)

    print("Populating dim_geography ...")
    populate_dim_geography(conn)

    print("Populating dim_product ...")
    populate_dim_product(conn)

    date_keys = [r[0] for r in conn.execute("SELECT date_key FROM dim_date")]

    print("Populating dim_customer ...")
    populate_dim_customer(conn, args.customers, date_keys)

    geography_keys = [r[0] for r in conn.execute("SELECT geography_key FROM dim_geography")]
    print("Populating dim_store ...")
    populate_dim_store(conn, args.stores, geography_keys, date_keys)

    product_ids = [(r[0], float(r[1])) for r in
                    conn.execute("SELECT product_key, unit_price FROM dim_product")]
    customer_ids = [r[0] for r in conn.execute("SELECT customer_key FROM dim_customer")]
    store_geo_pairs = [(r[0], r[1]) for r in
                        conn.execute("SELECT store_key, geography_key FROM dim_store")]

    print(f"Populating fact_transactions (~{args.rows} rows) ...")
    populate_fact_transactions(conn, args.rows, date_keys, product_ids,
                                customer_ids, store_geo_pairs)

    conn.commit()

    counts = {}
    for t in ["dim_date", "dim_product", "dim_geography", "dim_customer",
              "dim_store", "fact_transactions"]:
        counts[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    conn.close()

    print("\nDone. Row counts:")
    for t, c in counts.items():
        print(f"  {t:<20} {c:,}")
    print(f"\nDatabase written to {db_path.resolve()}")


if __name__ == "__main__":
    sys.exit(main())
