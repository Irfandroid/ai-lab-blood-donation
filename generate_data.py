"""Create the synthetic donor table.

The real "Give Life" dataset is 748 rows from a Taiwan mobile blood drive.
This stand-in keeps the same four features and a comparable churn signal so the
repo can be cloned and trained with no download. Replace the CSV to use real data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def make(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    recency = rng.integers(0, 25, n)
    frequency = np.clip(rng.poisson(4.2, n), 0, 50)
    monetary = frequency * rng.integers(200, 320, n)
    time = recency + rng.integers(10, 80, n)
    logit = (
        0.9
        - 0.16 * recency
        + 0.30 * frequency
        - 0.006 * time
        + 0.0007 * monetary
        + rng.normal(0, 0.7, n)
    )
    donated = rng.random(n) < sigmoid(logit)
    return pd.DataFrame({
        "recency_months": recency,
        "frequency": frequency,
        "monetary_cc": monetary,
        "time_months": time,
        "donated_march_2007": donated.astype(int),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1200)
    parser.add_argument("--out", default="data/blood_donations.csv")
    args = parser.parse_args()
    frame = make(args.rows)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"wrote {len(frame)} rows to {path}; positive rate {frame.donated_march_2007.mean():.3f}")


if __name__ == "__main__":
    main()
