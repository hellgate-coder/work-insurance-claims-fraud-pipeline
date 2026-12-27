"""ETL and anomaly flagging for insurance claims.

Loads claims from three legacy formats (CSV, JSON, XML), validates them,
loads them into SQLite, and flags unusual claims with a robust z-score
on the log of the claim amount, computed within each claim type.
"""
import json
import sqlite3
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

REQUIRED = ["claim_id", "provider_id", "region", "claim_type", "amount"]


def load_csv(path):
    return pd.read_csv(path)


def load_json(path):
    with open(path, encoding="utf8") as f:
        return pd.DataFrame(json.load(f))


def load_xml(path):
    rows = []
    for el in ET.parse(path).getroot().findall("claim"):
        rows.append({child.tag: child.text for child in el})
    return pd.DataFrame(rows)


def load_all(raw_dir):
    raw_dir = Path(raw_dir)
    frames = [
        load_csv(raw_dir / "system_a_claims.csv"),
        load_json(raw_dir / "system_b_claims.json"),
        load_xml(raw_dir / "system_c_claims.xml"),
    ]
    df = pd.concat(frames, ignore_index=True)
    return df


def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df[REQUIRED].copy()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    bad = df["amount"].isna() | (df["amount"] <= 0)
    df = df[~bad].drop_duplicates(subset=["claim_id"])
    return df.reset_index(drop=True), int(bad.sum())


def flag_anomalies(df, threshold=3.5):
    """Robust z-score on log(amount), computed within each claim type."""
    out = df.copy()
    out["log_amount"] = np.log(out["amount"])
    grouped = out.groupby("claim_type")["log_amount"]
    median = grouped.transform("median")
    mad = grouped.transform(lambda s: np.median(np.abs(s - s.median()))) * 1.4826
    out["robust_z"] = (out["log_amount"] - median) / mad.replace(0, np.nan)
    out["flagged"] = out["robust_z"].abs() > threshold
    return out


def write_sqlite(df, db_path):
    with sqlite3.connect(db_path) as conn:
        df.to_sql("claims", conn, if_exists="replace", index=False)


def run(raw_dir="data/raw", db_path="data/claims.db", report_path="data/flagged_claims.csv"):
    raw = load_all(raw_dir)
    clean, rejected = validate(raw)
    scored = flag_anomalies(clean)
    write_sqlite(scored, db_path)
    flagged = scored[scored["flagged"]].sort_values("robust_z", ascending=False)
    flagged.to_csv(report_path, index=False)
    print(f"loaded {len(raw)} rows, rejected {rejected}, kept {len(clean)}")
    print(f"flagged {len(flagged)} claims ({len(flagged) / len(clean):.1%})")
    return scored, flagged


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    run(base / "data" / "raw", base / "data" / "claims.db", base / "data" / "flagged_claims.csv")
