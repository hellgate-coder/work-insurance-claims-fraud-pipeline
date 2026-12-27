"""Generate synthetic claim data in three legacy formats (CSV, JSON, XML).

The data is random and does not come from any real insurer.
"""
import json
import random
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

PROVIDERS = [f"P{i:03d}" for i in range(1, 21)]
REGIONS = ["North", "South", "East", "West"]
CLAIM_TYPES = ["medical", "dental", "vision", "pharmacy"]


def make_claims(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        amount = float(rng.lognormal(mean=6.5, sigma=0.6))
        provider = random.Random(seed + i).choice(PROVIDERS)
        # Plant a small number of suspicious claims: very large amounts from one provider group
        if rng.random() < 0.02:
            amount *= rng.uniform(4, 8)
        rows.append({
            "claim_id": f"C{i:06d}",
            "provider_id": provider,
            "region": random.Random(seed * 3 + i).choice(REGIONS),
            "claim_type": random.Random(seed * 7 + i).choice(CLAIM_TYPES),
            "amount": round(amount, 2),
        })
    return rows


def write_legacy_sources(rows, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    third = len(rows) // 3
    part_csv, part_json, part_xml = rows[:third], rows[third:2 * third], rows[2 * third:]

    with open(out_dir / "system_a_claims.csv", "w", encoding="utf8") as f:
        f.write("claim_id,provider_id,region,claim_type,amount\n")
        for r in part_csv:
            f.write(f"{r['claim_id']},{r['provider_id']},{r['region']},{r['claim_type']},{r['amount']}\n")

    with open(out_dir / "system_b_claims.json", "w", encoding="utf8") as f:
        json.dump(part_json, f, indent=2)

    root = ET.Element("claims")
    for r in part_xml:
        el = ET.SubElement(root, "claim")
        for k, v in r.items():
            ET.SubElement(el, k).text = str(v)
    ET.ElementTree(root).write(out_dir / "system_c_claims.xml", encoding="utf8")


if __name__ == "__main__":
    write_legacy_sources(make_claims(), Path(__file__).resolve().parents[1] / "data" / "raw")
    print("wrote synthetic sources to data/raw")
