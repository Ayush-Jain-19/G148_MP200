"""Drift monitoring (PSI), subgroup MAE evaluation, and v2 retraining."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from src.mp200.clean import clean_data, split_features_target
from src.mp200.config import file_sha256, load_params
from src.mp200.modeling import build_pipeline


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute 10-bin Population Stability Index using reference quantiles."""
    edges = np.quantile(expected, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)

    expected_counts = np.histogram(expected, bins=edges)[0] / max(len(expected), 1)
    actual_counts = np.histogram(actual, bins=edges)[0] / max(len(actual), 1)

    eps = 1e-4
    expected_pct = np.where(expected_counts == 0, eps, expected_counts)
    actual_pct = np.where(actual_counts == 0, eps, actual_counts)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def run_monitoring_and_retrain(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate PSI drift, subgroup MAEs, retrain v2, and apply the promotion rule."""
    if params is None:
        params = load_params()

    raw_train_path = Path(params["data"]["raw_train_path"])
    raw_later_path = Path(params["data"]["raw_later_path"])
    data_sha256 = file_sha256(raw_train_path)

    train_clean = clean_data(pd.read_csv(raw_train_path), params, is_training=True)
    later_df = clean_data(pd.read_csv(raw_later_path), params, is_training=False)

    # 1. PSI across all numeric features
    bins = int(params["monitoring"]["psi_bins"])
    psi_scores: dict[str, float] = {}
    for col in params["schema"]["numeric_features"]:
        psi_val = compute_psi(
            train_clean[col].to_numpy(dtype=float),
            later_df[col].to_numpy(dtype=float),
            bins=bins,
        )
        psi_scores[col] = round(psi_val, 4)

    most_drifted_feature = max(psi_scores, key=lambda k: psi_scores[k])

    # Load v1 from MLflow registry (version 1)
    mlflow_cfg = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])
    model_name = mlflow_cfg["registered_model_name"]
    v1_model = mlflow.sklearn.load_model(f"models:/{model_name}/1")

    # 2. v1 MAE on later.csv per area group
    mae_by_group: dict[str, float] = {}
    for area_val, group_df in later_df.groupby("area"):
        Xg, yg = split_features_target(group_df, params, require_target=True)
        assert yg is not None
        mae_by_group[str(area_val)] = round(float(mean_absolute_error(yg, v1_model.predict(Xg))), 4)
    worst_served_group = max(mae_by_group, key=lambda k: mae_by_group[k])

    # 3. Sort later.csv by date and split 70% / 30%
    later_sorted = later_df.sort_values(["date", "record_id"]).reset_index(drop=True)
    split_idx = int(len(later_sorted) * float(params["monitoring"]["retrain_train_fraction"]))
    later_train = later_sorted.iloc[:split_idx]
    later_check = later_sorted.iloc[split_idx:]

    X_check, y_check = split_features_target(later_check, params, require_target=True)
    assert y_check is not None
    mae_v1_on_check = float(mean_absolute_error(y_check, v1_model.predict(X_check)))

    # Retrain v2 using the winning v1 candidate config on cleaned train + first 70% of later
    v1_summary_path = Path("reports/v1_summary.json")
    if v1_summary_path.exists():
        v1_summary = json.loads(v1_summary_path.read_text(encoding="utf-8"))
        candidate_cfg = v1_summary["best_candidate"]
    else:
        candidate_cfg = params["training"]["candidates"][1]

    combined_df = pd.concat([train_clean, later_train], ignore_index=True)
    X_comb, y_comb = split_features_target(combined_df, params, require_target=True)
    assert y_comb is not None

    v2_pipeline = build_pipeline(candidate_cfg, params)
    v2_pipeline.fit(X_comb, y_comb)
    mae_v2_on_check = float(mean_absolute_error(y_check, v2_pipeline.predict(X_check)))

    min_impr = float(params["monitoring"]["promotion_min_improvement"])
    relative_improvement = (mae_v1_on_check - mae_v2_on_check) / mae_v1_on_check
    decision = "promote" if relative_improvement >= min_impr else "keep"

    with mlflow.start_run(run_name=f"v2_retrain_{candidate_cfg['name']}") as run:
        mlflow.log_param("stage", "v2_retrain")
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("candidate_name", candidate_cfg["name"])
        mlflow.log_param("decision", decision)
        mlflow.log_metric("mae_v1_on_check", mae_v1_on_check)
        mlflow.log_metric("mae_v2_on_check", mae_v2_on_check)
        mlflow.log_metric("mae_later_overall", float(mean_absolute_error(later_df[params["schema"]["target"]], v1_model.predict(later_df[X_check.columns]))))
        mlflow.sklearn.log_model(v2_pipeline, artifact_path="model")
        v2_run_id = run.info.run_id

    v2_reg = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=model_name)
    client = MlflowClient()

    if decision == "promote":
        champion_version = str(v2_reg.version)
        client.set_registered_model_alias(
            name=model_name,
            alias=mlflow_cfg["champion_alias"],
            version=champion_version,
        )
        joblib.dump(v2_pipeline, Path(mlflow_cfg["model_artifact_path"]))
    else:
        champion_version = "1"

    summary = {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": round(mae_v1_on_check, 4),
        "mae_v2_on_check": round(mae_v2_on_check, 4),
        "relative_improvement": round(relative_improvement, 4),
        "decision": decision,
        "champion_version": int(champion_version),
        "v2_run_id": v2_run_id,
    }
    Path("reports/monitoring_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_monitoring_and_retrain()
