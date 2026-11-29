"""Data cleaning and feature extraction for MP200."""

from __future__ import annotations

from typing import Any

import pandas as pd


def clean_data(df: pd.DataFrame, params: dict[str, Any], is_training: bool = True) -> pd.DataFrame:
    """Clean raw ATM withdrawal records based on configured rules.

    Steps:
    1. Drop leaking columns (e.g., cash_reloaded_next_day) if present.
    2. When is_training=True (messy train.csv):
       - Drop exact duplicate rows.
       - Rescale unit mix-up in avg_ticket_rs for Market rows (< 100 -> * 1000).
       - Fix 10x target typos above target_typo_threshold.
    """
    cleaned = df.copy()

    for leak_col in params["schema"].get("leaking_columns", []):
        if leak_col in cleaned.columns:
            cleaned = cleaned.drop(columns=[leak_col])

    if not is_training:
        return cleaned

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    cleaning_cfg = params["cleaning"]
    unit_col = cleaning_cfg["unit_mixup_column"]
    unit_area = cleaning_cfg["unit_mixup_area"]
    unit_mult = float(cleaning_cfg["unit_mixup_multiplier"])

    if unit_col in cleaned.columns and "area" in cleaned.columns:
        # Only rescale rows clearly recorded in thousand-rupee units (< 100).
        unit_mask = (cleaned["area"] == unit_area) & (cleaned[unit_col] < 100.0)
        cleaned.loc[unit_mask, unit_col] = cleaned.loc[unit_mask, unit_col] * unit_mult

    target_col = params["schema"]["target"]
    if target_col in cleaned.columns:
        typo_thresh = float(cleaning_cfg["target_typo_threshold"])
        typo_div = float(cleaning_cfg["target_typo_divisor"])
        typo_mask = cleaned[target_col] > typo_thresh
        cleaned.loc[typo_mask, target_col] = cleaned.loc[typo_mask, target_col] / typo_div

    return cleaned


def get_feature_columns(params: dict[str, Any]) -> list[str]:
    """Return ordered list of model input features."""
    return list(params["schema"]["numeric_features"]) + list(params["schema"]["categorical_features"])


def split_features_target(
    df: pd.DataFrame,
    params: dict[str, Any],
    require_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Extract model feature matrix X and optional target vector y."""
    feature_cols = get_feature_columns(params)
    X = df[feature_cols].copy()
    target_col = params["schema"]["target"]
    if require_target:
        y = df[target_col].copy()
        return X, y
    return X, None
