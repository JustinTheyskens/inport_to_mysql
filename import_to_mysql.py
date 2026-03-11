"""
Stock Market Dataset Importer
-------------------------------
Loads the Kaggle stock-market-dataset (individual CSVs per ticker) into MySQL.

Expected folder layout:
  Project-3/
    symbols_valid_meta.csv      <- ticker metadata
    etfs/                       <- one CSV per ETF ticker
    stocks/                     <- one CSV per stock ticker

Target schema tables: asset_types, assets, daily_prices

Usage:
  1. Install dependencies:  pip install pandas mysql-connector-python tqdm
  2. Edit the CONFIG section below with your MySQL credentials.
  3. Run:  python import_to_mysql.py
"""

import os
import csv
import glob
import pandas as pd
import mysql.connector
from mysql.connector import Error
from tqdm import tqdm

# ─────────────────────────────────────────────
#  CONFIG  ← edit these values
# ─────────────────────────────────────────────
DB_HOST     = "localhost"
DB_PORT     = 3307          # default from compose.yaml; change to 3306 if using local MySQL
DB_NAME     = "ProductionStockDB"
DB_USER     = "stockuser"
DB_PASSWORD = "StrongPassword123"

# Path to your unzipped dataset folder (use forward slashes or raw string)
PROJECT_DIR = r"C:\Users\justi\Documents\Project-3"
# ─────────────────────────────────────────────

META_CSV    = os.path.join(PROJECT_DIR, "symbols_valid_meta.csv")
ETF_DIR     = os.path.join(PROJECT_DIR, "etfs")
STOCK_DIR   = os.path.join(PROJECT_DIR, "stocks")

CHUNK_SIZE  = 5000   # rows inserted per batch into daily_prices


def get_connection():
    return mysql.connector.connect(
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        allow_local_infile=True
    )


def ensure_asset_types(cursor):
    """Insert the two asset type rows (etf / equity) if they don't exist."""
    cursor.execute("""
        INSERT INTO asset_types (type_id, type_name)
        VALUES (1, 'equity'), (2, 'etf')
        ON DUPLICATE KEY UPDATE type_name = VALUES(type_name)
    """)
    print("✓ asset_types seeded (equity=1, etf=2)")


def load_metadata(meta_csv_path):
    """
    Read symbols_valid_meta.csv and return a dict:
      ticker -> {'full_name': ..., 'type_id': 1 or 2}

    The Kaggle metadata CSV typically has columns:
      Symbol, Security Name, ... (ETF column or similar)
    We detect the header automatically.
    """
    df = pd.read_csv(meta_csv_path, dtype=str).fillna("")

    # Normalise column names to lowercase/stripped
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Identify ticker column
    ticker_col = next((c for c in df.columns if c in ("symbol", "ticker")), df.columns[0])

    # Identify full-name column
    name_col = next(
        (c for c in df.columns if any(k in c for k in ("name", "security", "description"))),
        ticker_col
    )

    # Identify ETF flag column if present
    etf_col = next((c for c in df.columns if "etf" in c), None)

    meta = {}
    for _, row in df.iterrows():
        ticker = row[ticker_col].strip().upper()
        if not ticker:
            continue
        full_name = row[name_col].strip() or ticker
        if etf_col:
            is_etf = str(row[etf_col]).strip().upper() in ("Y", "YES", "TRUE", "1", "ETF")
        else:
            is_etf = False
        meta[ticker] = {"full_name": full_name, "type_id": 2 if is_etf else 1}

    print(f"✓ Loaded metadata for {len(meta)} tickers from {os.path.basename(meta_csv_path)}")
    return meta


def insert_assets(cursor, csv_files_by_ticker, metadata):
    """
    Build the assets table from the union of:
      - tickers found in CSV files (ground truth of what we actually have)
      - enriched with full_name / type_id from metadata where available
    Returns dict: ticker -> asset_id
    """
    # Determine type from folder path, assign explicit asset_id
    rows = []
    for asset_id, (ticker, (folder_type, _)) in enumerate(sorted(csv_files_by_ticker.items()), start=1):
        meta = metadata.get(ticker, {})
        full_name = meta.get("full_name", ticker)
        # folder_type overrides metadata for type_id (more reliable)
        type_id = 2 if folder_type == "etf" else 1
        rows.append((asset_id, ticker, full_name, type_id))

    # Insert in batches
    sql = """
        INSERT INTO assets (asset_id, ticker, stock_full_name, type_id)
        VALUES (%s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
            stock_full_name = VALUES(stock_full_name),
            type_id         = VALUES(type_id)
    """
    cursor.executemany(sql, rows)
    print(f"✓ Inserted / updated {len(rows)} rows in assets")

    # Fetch back ticker -> asset_id mapping
    cursor.execute("SELECT asset_id, ticker FROM assets")
    return {row[1]: row[0] for row in cursor.fetchall()}


def import_price_csv(cursor, filepath, asset_id):
    """
    Read one ticker CSV and batch-insert into daily_prices.
    Kaggle CSVs have header: Date,Open,High,Low,Close,Adj Close,Volume
    """
    try:
        df = pd.read_csv(filepath, dtype=str)
    except Exception as e:
        print(f"  ⚠ Could not read {filepath}: {e}")
        return 0

    # Normalise column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Map common variants
    col_map = {
        "date": "date", "trade_date": "date",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "adj_close": "adj_close", "adj_close_": "adj_close",
        "volume": "volume"
    }
    df.rename(columns=col_map, inplace=True)

    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"  ⚠ Skipping {os.path.basename(filepath)}: missing columns {missing}")
        return 0

    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]

    # Drop rows with nulls in key columns
    df = df[required + ["adj_close"]].replace("", pd.NA).dropna()
    if df.empty:
        return 0

    # Convert types
    try:
        df["date"]      = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["open"]      = pd.to_numeric(df["open"])
        df["high"]      = pd.to_numeric(df["high"])
        df["low"]       = pd.to_numeric(df["low"])
        df["close"]     = pd.to_numeric(df["close"])
        df["adj_close"] = pd.to_numeric(df["adj_close"])
        df["volume"]    = pd.to_numeric(df["volume"]).astype("int64")
    except Exception as e:
        print(f"  ⚠ Type conversion error in {os.path.basename(filepath)}: {e}")
        return 0

    sql = """
        INSERT IGNORE INTO daily_prices
            (asset_id, date, open, high, low, close, adj_close, volume)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """

    rows_inserted = 0
    records = [
        (asset_id, row.date, row.open, row.high, row.low, row.close, row.adj_close, row.volume)
        for row in df.itertuples(index=False)
    ]
    for i in range(0, len(records), CHUNK_SIZE):
        chunk = records[i:i + CHUNK_SIZE]
        cursor.executemany(sql, chunk)
        rows_inserted += len(chunk)

    return rows_inserted


def collect_csv_files():
    """
    Returns dict: ticker -> (folder_type, filepath)
    folder_type is 'etf' or 'stock'
    """
    files = {}
    for folder, ftype in [(ETF_DIR, "etf"), (STOCK_DIR, "stock")]:
        if not os.path.isdir(folder):
            print(f"  ⚠ Folder not found, skipping: {folder}")
            continue
        for fp in glob.glob(os.path.join(folder, "*.csv")):
            ticker = os.path.splitext(os.path.basename(fp))[0].upper()
            files[ticker] = (ftype, fp)
    return files


def main():
    print("\n=== Stock Market Importer ===\n")

    # Validate paths
    if not os.path.isfile(META_CSV):
        print(f"ERROR: Metadata file not found: {META_CSV}")
        return

    csv_files = collect_csv_files()
    if not csv_files:
        print("ERROR: No CSV files found in etfs/ or stocks/ directories.")
        return
    print(f"✓ Found {len(csv_files)} ticker CSV files  "
          f"({sum(1 for v in csv_files.values() if v[0]=='etf')} ETFs, "
          f"{sum(1 for v in csv_files.values() if v[0]=='stock')} stocks)")

    metadata = load_metadata(META_CSV)

    print(f"\nConnecting to MySQL at {DB_HOST}:{DB_PORT}/{DB_NAME} ...")
    try:
        conn = get_connection()
    except Error as e:
        print(f"ERROR: Could not connect to MySQL: {e}")
        return

    cursor = conn.cursor()

    # ── Step 1: seed asset_types ──────────────────────────────
    print("\n[1/3] Seeding asset_types ...")
    ensure_asset_types(cursor)
    conn.commit()

    # ── Step 2: populate assets ───────────────────────────────
    print("\n[2/3] Populating assets table ...")
    ticker_to_id = insert_assets(cursor, csv_files, metadata)
    conn.commit()

    # ── Step 3: import daily prices ───────────────────────────
    print(f"\n[3/3] Importing daily_prices ({len(csv_files)} files) ...")
    total_rows = 0
    errors = []

    for ticker, (ftype, filepath) in tqdm(csv_files.items(), unit="file"):
        asset_id = ticker_to_id.get(ticker)
        if asset_id is None:
            errors.append(f"No asset_id for ticker {ticker}")
            continue
        rows = import_price_csv(cursor, filepath, asset_id)
        total_rows += rows
        # Commit every 20 files to avoid huge transactions
        if total_rows % (CHUNK_SIZE * 20) == 0:
            conn.commit()

    conn.commit()
    cursor.close()
    conn.close()

    print(f"\n✓ Done! Inserted ~{total_rows:,} rows into daily_prices")
    if errors:
        print(f"\n⚠ {len(errors)} warnings:")
        for e in errors[:20]:
            print(f"  - {e}")
        if len(errors) > 20:
            print(f"  ... and {len(errors)-20} more")

    print("\nVerify with:")
    print("  SELECT COUNT(*) FROM assets;")
    print("  SELECT COUNT(*) FROM daily_prices;")
    print("  SELECT MIN(date), MAX(date) FROM daily_prices;")


if __name__ == "__main__":
    main()