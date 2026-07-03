-- =====================================================================
-- Star Schema: Retail Sales Data Warehouse
-- Fact: fact_transactions
-- Dimensions: dim_product, dim_date, dim_geography, dim_customer, dim_store
-- =====================================================================

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------
-- DIM_DATE
-- ---------------------------------------------------------------------
CREATE TABLE dim_date (
    date_key            INTEGER PRIMARY KEY,      -- YYYYMMDD surrogate key
    full_date           DATE NOT NULL,
    day_of_week         TEXT NOT NULL,             -- 'Monday' ... 'Sunday'
    day_of_month        INTEGER NOT NULL,
    month_num           INTEGER NOT NULL,
    month_name          TEXT NOT NULL,
    quarter             INTEGER NOT NULL,
    year                INTEGER NOT NULL,
    is_weekend          INTEGER NOT NULL,          -- 0/1
    is_holiday          INTEGER NOT NULL DEFAULT 0,
    fiscal_year         INTEGER NOT NULL
);

-- ---------------------------------------------------------------------
-- DIM_PRODUCT
-- ---------------------------------------------------------------------
CREATE TABLE dim_product (
    product_key         INTEGER PRIMARY KEY AUTOINCREMENT,
    product_sku         TEXT NOT NULL UNIQUE,
    product_name        TEXT NOT NULL,
    category            TEXT NOT NULL,             -- e.g. Electronics
    sub_category        TEXT NOT NULL,             -- e.g. Mobile Phones
    brand                TEXT NOT NULL,
    unit_cost           NUMERIC(10,2) NOT NULL,
    unit_price           NUMERIC(10,2) NOT NULL,
    is_active           INTEGER NOT NULL DEFAULT 1
);

-- ---------------------------------------------------------------------
-- DIM_GEOGRAPHY
-- ---------------------------------------------------------------------
CREATE TABLE dim_geography (
    geography_key       INTEGER PRIMARY KEY AUTOINCREMENT,
    country              TEXT NOT NULL,
    region                TEXT NOT NULL,            -- e.g. 'Europe West'
    state_province       TEXT,
    city                  TEXT NOT NULL,
    postal_code           TEXT
);

-- ---------------------------------------------------------------------
-- DIM_CUSTOMER
-- ---------------------------------------------------------------------
CREATE TABLE dim_customer (
    customer_key         INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id           TEXT NOT NULL UNIQUE,     -- natural/business key
    customer_name         TEXT NOT NULL,
    customer_segment      TEXT NOT NULL,            -- 'Consumer','Corporate','SMB'
    loyalty_tier           TEXT NOT NULL,             -- 'Bronze','Silver','Gold','Platinum'
    signup_date_key        INTEGER REFERENCES dim_date(date_key),
    is_active               INTEGER NOT NULL DEFAULT 1
);

-- ---------------------------------------------------------------------
-- DIM_STORE
-- ---------------------------------------------------------------------
CREATE TABLE dim_store (
    store_key             INTEGER PRIMARY KEY AUTOINCREMENT,
    store_code             TEXT NOT NULL UNIQUE,
    store_name              TEXT NOT NULL,
    store_type               TEXT NOT NULL,          -- 'Flagship','Outlet','Online','Kiosk'
    geography_key            INTEGER NOT NULL REFERENCES dim_geography(geography_key),
    opened_date_key           INTEGER REFERENCES dim_date(date_key),
    square_footage             INTEGER
);

-- ---------------------------------------------------------------------
-- FACT_TRANSACTIONS  (grain: one row per line-item per transaction)
-- ---------------------------------------------------------------------
CREATE TABLE fact_transactions (
    transaction_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_line_id      INTEGER NOT NULL,       -- line number within the basket
    date_key                  INTEGER NOT NULL REFERENCES dim_date(date_key),
    product_key                INTEGER NOT NULL REFERENCES dim_product(product_key),
    customer_key                 INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    store_key                     INTEGER NOT NULL REFERENCES dim_store(store_key),
    geography_key                  INTEGER NOT NULL REFERENCES dim_geography(geography_key),
    quantity                        INTEGER NOT NULL,
    unit_price                       NUMERIC(10,2) NOT NULL,
    discount_amount                   NUMERIC(10,2) NOT NULL DEFAULT 0,
    tax_amount                          NUMERIC(10,2) NOT NULL DEFAULT 0,
    net_sales_amount                     NUMERIC(12,2) NOT NULL,   -- (qty*price) - discount + tax
    cost_amount                           NUMERIC(12,2) NOT NULL,
    payment_method                          TEXT NOT NULL          -- 'Card','Cash','Wallet'
);

CREATE INDEX idx_fact_date      ON fact_transactions(date_key);
CREATE INDEX idx_fact_product   ON fact_transactions(product_key);
CREATE INDEX idx_fact_customer  ON fact_transactions(customer_key);
CREATE INDEX idx_fact_store     ON fact_transactions(store_key);
CREATE INDEX idx_fact_geography ON fact_transactions(geography_key);
