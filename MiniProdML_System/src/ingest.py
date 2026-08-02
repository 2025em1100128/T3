"""
Simple batch/micro-batch data ingestion script (Deliverable A.4).

Simulates the daily arrival of new HR records from an upstream HRIS export:
`data/historical_seed.csv` stands in for "everything ingested so far", and
`data/incoming/*.csv` stands in for new daily drop files. Running this script
reads any not-yet-ingested file(s) from `data/incoming/`, appends them to the
training data table (`data/training_table.csv`), and logs what it did.

Usage:
    python src/ingest.py
"""
import os
import sys
from datetime import datetime

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORICAL_SEED = os.path.join(BASE_DIR, "data", "historical_seed.csv")
INCOMING_DIR = os.path.join(BASE_DIR, "data", "incoming")
TRAINING_TABLE = os.path.join(BASE_DIR, "data", "training_table.csv")
INGEST_LOG = os.path.join(BASE_DIR, "data", "ingest_log.csv")


def _load_ingested_files():
    if not os.path.exists(INGEST_LOG):
        return set()
    return set(pd.read_csv(INGEST_LOG)["file"].tolist())


def run_ingest():
    os.makedirs(INCOMING_DIR, exist_ok=True)

    if os.path.exists(TRAINING_TABLE):
        table = pd.read_csv(TRAINING_TABLE)
    else:
        table = pd.read_csv(HISTORICAL_SEED)
        table.to_csv(TRAINING_TABLE, index=False)
        print(f"[{datetime.now().isoformat(timespec='seconds')}] Seeded training table "
              f"from {os.path.basename(HISTORICAL_SEED)}: {len(table)} rows.")

    already_ingested = _load_ingested_files()
    incoming_files = sorted(f for f in os.listdir(INCOMING_DIR) if f.endswith(".csv"))
    new_files = [f for f in incoming_files if f not in already_ingested]

    if not new_files:
        print(f"[{datetime.now().isoformat(timespec='seconds')}] No new batch files to ingest.")
        return

    log_rows = []
    for fname in new_files:
        fpath = os.path.join(INCOMING_DIR, fname)
        batch = pd.read_csv(fpath)
        table = pd.concat([table, batch], ignore_index=True)
        log_rows.append({
            "file": fname,
            "rows_ingested": len(batch),
            "ingested_at": datetime.now().isoformat(timespec="seconds"),
        })
        print(f"[{datetime.now().isoformat(timespec='seconds')}] Ingested {fname}: "
              f"{len(batch)} rows. Training table now {len(table)} rows.")

    table.to_csv(TRAINING_TABLE, index=False)
    log_df = pd.DataFrame(log_rows)
    if os.path.exists(INGEST_LOG):
        log_df = pd.concat([pd.read_csv(INGEST_LOG), log_df], ignore_index=True)
    log_df.to_csv(INGEST_LOG, index=False)


if __name__ == "__main__":
    run_ingest()
    sys.exit(0)
