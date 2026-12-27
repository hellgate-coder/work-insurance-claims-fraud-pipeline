import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from generate_sample_data import make_claims, write_legacy_sources  # noqa: E402
from pipeline import flag_anomalies, load_all, validate  # noqa: E402


@pytest.fixture
def raw_dir(tmp_path):
    write_legacy_sources(make_claims(n=300, seed=1), tmp_path)
    return tmp_path


def test_all_three_formats_load(raw_dir):
    df = load_all(raw_dir)
    assert len(df) == 300
    assert set(["claim_id", "amount", "claim_type"]).issubset(df.columns)


def test_validate_drops_bad_amounts_and_duplicates():
    df = pd.DataFrame({
        "claim_id": ["a", "a", "b", "c"],
        "provider_id": ["P1"] * 4,
        "region": ["North"] * 4,
        "claim_type": ["medical"] * 4,
        "amount": [100, 100, -5, "x"],
    })
    clean, rejected = validate(df)
    assert list(clean["claim_id"]) == ["a"]
    assert rejected == 2


def test_flagging_finds_planted_outlier():
    rows = [
        {"claim_id": f"c{i}", "provider_id": "P1", "region": "North",
         "claim_type": "medical", "amount": 500 + i} for i in range(50)
    ]
    rows.append({"claim_id": "big", "provider_id": "P2", "region": "North",
                 "claim_type": "medical", "amount": 50000})
    scored = flag_anomalies(pd.DataFrame(rows))
    assert bool(scored.loc[scored["claim_id"] == "big", "flagged"].iloc[0])
    assert scored["flagged"].sum() == 1
