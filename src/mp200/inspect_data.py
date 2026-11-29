"""Automated audit of train.csv for the seven data quality issues."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.mp200.config import load_params


def _snap_unit_factor(ratio: float) -> float:
    """Snap an empirical median ratio to an exact standard unit conversion factor."""
    candidates = [1e-3, 1e-2, 1 / 60, 1 / 12, 0.1, 10.0, 12.0, 60.0, 100.0, 1000.0]
    best = min(candidates, key=lambda c: abs(np.log10(ratio) - np.log10(c)))
    return float(best)


def detect_data_issues(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame | None = None,
    holdout_df: pd.DataFrame | None = None,
    target_col: str = "withdrawal_thousand_rs",
    group_col: str = "area",
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> dict[str, Any]:
    """Inspect train_df for all seven MLOps data issues and return structured findings."""
    if numeric_features is None:
        numeric_features = [
            "nearby_shops",
            "days_to_salary",
            "footfall_index",
            "distance_to_market_km",
            "avg_ticket_rs",
            "other_atms_1km",
        ]
    if categorical_features is None:
        categorical_features = ["atm_type", "area"]

    # 1. Duplicate rows
    dup_count = int(train_df.duplicated().sum())
    duplicate_rows = {
        "present": dup_count > 0,
        "count": dup_count if dup_count > 0 else None,
    }

    # 2. Target typos (10x too large with an empty gap below them)
    sorted_target = np.sort(train_df[target_col].dropna().to_numpy())
    diffs = np.diff(sorted_target)
    median_target = float(np.median(sorted_target))
    gap_candidates = [
        i
        for i in range(len(diffs))
        if sorted_target[i] >= median_target
        and diffs[i] > 0.5 * median_target
        and sorted_target[i + 1] > 1.8 * sorted_target[i]
    ]
    if gap_candidates:
        gap_idx = gap_candidates[0]
        cutoff = float((sorted_target[gap_idx] + sorted_target[gap_idx + 1]) / 2.0)
        typo_count = int((train_df[target_col] > cutoff).sum())
        target_typos = {"present": True, "count": typo_count}
        cleaned_target = train_df[target_col].where(train_df[target_col] <= cutoff, train_df[target_col] / 10.0)
    else:
        target_typos = {"present": False, "count": None}
        cleaned_target = train_df[target_col]

    # 3. Leaking column (present in train, absent in holdout, high correlation with cleaned target)
    leaking_col = None
    if holdout_df is not None:
        extra_cols = [c for c in train_df.columns if c not in holdout_df.columns and c != target_col]
        best_corr = 0.0
        for col in extra_cols:
            if pd.api.types.is_numeric_dtype(train_df[col]):
                corr = float(abs(train_df[col].corr(cleaned_target)))
                if corr > 0.90 and corr > best_corr:
                    best_corr = corr
                    leaking_col = col
    leaking_column = {
        "present": leaking_col is not None,
        "column": leaking_col,
    }

    # 4. Unit mixup (one group value scaled by ~10/12/60/100/1000 in a numeric feature)
    unit_issue: dict[str, Any] = {
        "present": False,
        "column": None,
        "group_value": None,
        "factor": None,
    }
    if group_col in train_df.columns:
        for col in numeric_features:
            medians = train_df.groupby(group_col)[col].median()
            if len(medians) < 2:
                continue
            overall_ref = medians.median()
            for grp, val in medians.items():
                if val > 0 and overall_ref > 0:
                    ratio = float(val / overall_ref)
                    if ratio >= 5.0 or ratio <= 0.2:
                        other_median = float(medians.drop(index=grp).median())
                        exact_factor = _snap_unit_factor(float(val / other_median))
                        unit_issue = {
                            "present": True,
                            "column": col,
                            "group_value": str(grp),
                            "factor": exact_factor,
                        }
                        break
            if unit_issue["present"]:
                break

    # 5. Sentinel value (impossible/negative or suspiciously spiked repeated number)
    sentinel_issue: dict[str, Any] = {
        "present": False,
        "column": None,
        "value": None,
        "count": None,
    }
    known_sentinels = {-9999, -999, -99, -1, 999, 9999, 99999}
    for col in numeric_features:
        vc = train_df[col].value_counts()
        if vc.empty:
            continue
        for val, cnt in vc.items():
            if val in known_sentinels and cnt >= 5:
                sentinel_issue = {
                    "present": True,
                    "column": col,
                    "value": float(val) if not float(val).is_integer() else int(val),
                    "count": int(cnt),
                }
                break
        if sentinel_issue["present"]:
            break

    # 6. Stuck sensor (long consecutive run of identical values when sorted by date)
    stuck_issue: dict[str, Any] = {
        "present": False,
        "column": None,
        "start_date": None,
        "end_date": None,
    }
    if "date" in train_df.columns:
        sorted_df = train_df.sort_values(["date", "record_id"]).reset_index(drop=True)
        for col in numeric_features:
            s = sorted_df[col]
            run_ids = (s != s.shift()).cumsum()
            runs = sorted_df.groupby(run_ids).agg(
                n=(col, "size"),
                start_date=("date", "first"),
                end_date=("date", "last"),
            )
            longest = runs.sort_values("n", ascending=False).iloc[0]
            if int(longest["n"]) >= 15 and longest["start_date"] != longest["end_date"]:
                stuck_issue = {
                    "present": True,
                    "column": col,
                    "start_date": str(longest["start_date"]),
                    "end_date": str(longest["end_date"]),
                }
                break

    # 7. Spelling variants (unexpected/dirty levels in categorical columns)
    spelling_issue: dict[str, Any] = {
        "present": False,
        "column": None,
        "true_levels": None,
    }
    for col in categorical_features:
        train_levels = set(train_df[col].dropna().astype(str))
        if later_df is not None and col in later_df.columns:
            clean_levels = set(later_df[col].dropna().astype(str))
            if train_levels != clean_levels:
                spelling_issue = {
                    "present": True,
                    "column": col,
                    "true_levels": len(clean_levels),
                }
                break
        else:
            normalized = {val.strip().lower() for val in train_levels}
            if len(normalized) < len(train_levels):
                spelling_issue = {
                    "present": True,
                    "column": col,
                    "true_levels": len(normalized),
                }
                break

    return {
        "leaking_column": leaking_column,
        "unit_mixup": unit_issue,
        "sentinel_value": sentinel_issue,
        "duplicate_rows": duplicate_rows,
        "stuck_sensor": stuck_issue,
        "target_typos": target_typos,
        "spelling_variants": spelling_issue,
    }


def main() -> None:
    params = load_params()
    train_df = pd.read_csv(params["data"]["raw_train_path"])
    later_df = pd.read_csv(params["data"]["raw_later_path"])
    holdout_df = pd.read_csv(params["data"]["holdout_path"])

    issues = detect_data_issues(
        train_df=train_df,
        later_df=later_df,
        holdout_df=holdout_df,
        target_col=params["schema"]["target"],
        numeric_features=params["schema"]["numeric_features"],
        categorical_features=params["schema"]["categorical_features"],
    )
    print("=== MP200 Data Quality Audit ===")
    for name, details in issues.items():
        print(f"{name}: {details}")


if __name__ == "__main__":
    main()
