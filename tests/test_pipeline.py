"""Unit tests for data audit, cleaning, pipeline construction, and PSI drift."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.mp200.clean import clean_data, split_features_target
from src.mp200.config import load_params
from src.mp200.inspect_data import detect_data_issues
from src.mp200.modeling import build_pipeline
from src.mp200.monitor import compute_psi


def _make_synthetic_df() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame(
        {
            "record_id": [f"R{i:05d}" for i in range(n)],
            "date": pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "nearby_shops": rng.integers(10, 100, size=n),
            "days_to_salary": rng.integers(0, 30, size=n),
            "footfall_index": rng.integers(15, 95, size=n),
            "distance_to_market_km": np.round(rng.uniform(0.2, 5.5, size=n), 2),
            "avg_ticket_rs": rng.uniform(1000, 4000, size=n),
            "other_atms_1km": rng.integers(0, 12, size=n),
            "atm_type": rng.choice(["mall", "standalone", "bank_branch"], size=n),
            "area": ["Market"] * 15 + ["Residential"] * 15 + ["Highway"] * 10,
        }
    )
    df["withdrawal_thousand_rs"] = 300.0 + 2.0 * df["nearby_shops"] + rng.normal(0, 5, size=n)
    df["cash_reloaded_next_day"] = df["withdrawal_thousand_rs"] + 1.0

    # Inject unit mixup on Market, 1 typo, and 2 duplicates
    df.loc[df["area"] == "Market", "avg_ticket_rs"] = df.loc[df["area"] == "Market", "avg_ticket_rs"] / 1000.0
    df.loc[0, "withdrawal_thousand_rs"] = df.loc[0, "withdrawal_thousand_rs"] * 10.0
    df_with_dups = pd.concat([df, df.iloc[[1, 2]]], ignore_index=True)

    holdout = df.drop(columns=["cash_reloaded_next_day", "withdrawal_thousand_rs"]).copy()
    return df_with_dups, holdout


def test_detect_and_clean_synthetic_data() -> None:
    params = load_params()
    train_df, holdout_df = _make_synthetic_df()

    issues = detect_data_issues(train_df=train_df, later_df=holdout_df, holdout_df=holdout_df)
    assert issues["duplicate_rows"] == {"present": True, "count": 2}
    assert issues["leaking_column"] == {"present": True, "column": "cash_reloaded_next_day"}
    assert issues["unit_mixup"]["present"] is True
    assert issues["unit_mixup"]["column"] == "avg_ticket_rs"
    assert issues["unit_mixup"]["group_value"] == "Market"
    assert issues["unit_mixup"]["factor"] == 0.001
    assert issues["target_typos"] == {"present": True, "count": 1}

    cleaned = clean_data(train_df, params, is_training=True)
    assert len(cleaned) == 40
    assert "cash_reloaded_next_day" not in cleaned.columns
    assert cleaned.loc[cleaned["area"] == "Market", "avg_ticket_rs"].min() > 100.0
    assert cleaned["withdrawal_thousand_rs"].max() < 1500.0


def test_pipeline_fit_and_psi() -> None:
    params = load_params()
    train_df, _ = _make_synthetic_df()
    cleaned = clean_data(train_df, params, is_training=True)
    X, y = split_features_target(cleaned, params, require_target=True)
    assert y is not None

    pipe = build_pipeline(params["training"]["candidates"][1], params)
    pipe.fit(X, y)
    preds = pipe.predict(X.head(5))
    assert len(preds) == 5

    ref = np.linspace(0, 100, 200)
    shifted = np.linspace(80, 180, 200)
    assert compute_psi(ref, ref, bins=10) < 0.01
    assert compute_psi(ref, shifted, bins=10) > 1.0
