import json
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

with open(BASE_DIR / "artifacts/model_metadata.json") as f:
    metadata = json.load(f)

REFERENCE = pd.read_csv(
    BASE_DIR / "artifacts/reference_data.csv"
)

NUMERIC = metadata["numeric_features"]
CATEGORICAL = metadata["categorical_features"]

EPS = 1e-6


def calculate_psi(reference, current, bins=10):
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()

    if len(reference) == 0 or len(current) == 0:
        return np.nan

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(reference.quantile(quantiles).values)

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]

    ref_pct = np.maximum(ref_counts / len(reference), EPS)
    cur_pct = np.maximum(cur_counts / len(current), EPS)

    return float(np.sum(
        (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    ))


def calculate_kl(reference, current):
    ref = reference.fillna("MISSING").astype(str)
    cur = current.fillna("MISSING").astype(str)

    categories = sorted(set(ref.unique()) | set(cur.unique()))

    if not categories:
        return np.nan

    p = np.array([(ref == c).sum() for c in categories], dtype=float)
    q = np.array([(cur == c).sum() for c in categories], dtype=float)

    p = (p + EPS) / (p.sum() + EPS * len(categories))
    q = (q + EPS) / (q.sum() + EPS * len(categories))

    return float(np.sum(q * np.log(q / p)))


def detect_drift(current_df):
    results = []

    for col in NUMERIC:
        score = calculate_psi(REFERENCE[col], current_df[col])
        results.append({
            "feature": col,
            "method": "PSI",
            "drift_score": score
        })

    for col in CATEGORICAL:
        score = calculate_kl(REFERENCE[col], current_df[col])
        results.append({
            "feature": col,
            "method": "KL Divergence",
            "drift_score": score
        })

    result_df = pd.DataFrame(results)

    def status(row):
        if pd.isna(row["drift_score"]):
            return "Insufficient data"
        if row["method"] == "PSI":
            return (
                "High Drift" if row["drift_score"] >= 0.25
                else "Moderate Drift" if row["drift_score"] >= 0.10
                else "Low Drift"
            )
        return (
            "Review" if row["drift_score"] >= 0.10
            else "Low Divergence"
        )

    result_df["status"] = result_df.apply(status, axis=1)

    return result_df