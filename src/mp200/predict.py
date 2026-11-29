"""Generate holdout predictions using the @champion model and populate findings.yaml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from src.mp200.clean import split_features_target
from src.mp200.config import load_params
from src.mp200.inspect_data import detect_data_issues


def generate_holdout_predictions(params: dict[str, Any] | None = None) -> Path:
    """Load @champion model from MLflow registry and save holdout_predictions.csv."""
    if params is None:
        params = load_params()

    mlflow_cfg = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    model_uri = f"models:/{mlflow_cfg['registered_model_name']}@{mlflow_cfg['champion_alias']}"
    champion_model = mlflow.sklearn.load_model(model_uri)

    holdout_df = pd.read_csv(params["data"]["holdout_path"])
    X_holdout, _ = split_features_target(holdout_df, params, require_target=False)
    preds = champion_model.predict(X_holdout)

    out_df = pd.DataFrame(
        {
            "record_id": holdout_df["record_id"],
            "prediction": [round(float(p), 4) for p in preds],
        }
    )
    out_path = Path(params["data"]["predictions_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved {len(out_df)} predictions to {out_path}")
    return out_path


def write_findings_yaml(params: dict[str, Any] | None = None) -> Path:
    """Assemble and save reports/findings.yaml from verified pipeline outputs."""
    if params is None:
        params = load_params()

    train_df = pd.read_csv(params["data"]["raw_train_path"])
    later_df = pd.read_csv(params["data"]["raw_later_path"])
    holdout_df = pd.read_csv(params["data"]["holdout_path"])

    data_issues = detect_data_issues(
        train_df=train_df,
        later_df=later_df,
        holdout_df=holdout_df,
        target_col=params["schema"]["target"],
        numeric_features=params["schema"]["numeric_features"],
        categorical_features=params["schema"]["categorical_features"],
    )

    v1_summary = json.loads(Path("reports/v1_summary.json").read_text(encoding="utf-8"))
    mon_summary = json.loads(Path("reports/monitoring_summary.json").read_text(encoding="utf-8"))

    findings = {
        "group_id": params["project"]["group_id"],
        "problem_id": params["project"]["problem_id"],
        "data_issues": data_issues,
        "tracking": {
            "experiment_name": v1_summary["experiment_name"],
            "best_run_id": v1_summary["best_run_id"],
            "registered_model_name": v1_summary["registered_model_name"],
            "champion_version": mon_summary["champion_version"],
        },
        "monitoring": {
            "psi": mon_summary["psi"],
            "most_drifted_feature": mon_summary["most_drifted_feature"],
            "mae_by_group": mon_summary["mae_by_group"],
            "worst_served_group": mon_summary["worst_served_group"],
            "mae_v1_on_check": mon_summary["mae_v1_on_check"],
            "mae_v2_on_check": mon_summary["mae_v2_on_check"],
            "decision": mon_summary["decision"],
        },
    }

    findings_path = Path(params["data"]["findings_path"])
    findings_path.parent.mkdir(parents=True, exist_ok=True)
    with findings_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)
    print(f"Wrote findings to {findings_path}")
    return findings_path


if __name__ == "__main__":
    p = load_params()
    generate_holdout_predictions(p)
    write_findings_yaml(p)
