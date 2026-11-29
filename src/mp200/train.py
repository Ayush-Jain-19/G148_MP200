"""Train v1 candidate models, track with MLflow, and register best v1 model."""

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
from sklearn.model_selection import cross_val_score

from src.mp200.clean import clean_data, split_features_target
from src.mp200.config import file_sha256, load_params
from src.mp200.modeling import build_pipeline


def run_training(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train all v1 candidates on cleaned train.csv and register the best as v1 @champion."""
    if params is None:
        params = load_params()

    raw_train_path = Path(params["data"]["raw_train_path"])
    cleaned_train_path = Path(params["data"]["cleaned_train_path"])
    cleaned_train_path.parent.mkdir(parents=True, exist_ok=True)

    data_sha256 = file_sha256(raw_train_path)
    raw_df = pd.read_csv(raw_train_path)
    cleaned_df = clean_data(raw_df, params, is_training=True)
    cleaned_df.to_csv(cleaned_train_path, index=False)

    X_train, y_train = split_features_target(cleaned_df, params, require_target=True)
    assert y_train is not None

    mlflow_cfg = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    cv_folds = int(params["training"]["cv_folds"])
    best_result: dict[str, Any] | None = None
    best_pipeline = None

    for candidate in params["training"]["candidates"]:
        pipe = build_pipeline(candidate, params)
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=cv_folds, scoring="neg_mean_absolute_error"
        )
        mae_cv = float(-np.mean(cv_scores))
        pipe.fit(X_train, y_train)
        mae_train = float(mean_absolute_error(y_train, pipe.predict(X_train)))

        with mlflow.start_run(run_name=f"v1_{candidate['name']}") as run:
            mlflow.log_param("stage", "v1_initial")
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("candidate_name", candidate["name"])
            mlflow.log_param("model_type", candidate["model_type"])
            for k, v in candidate.items():
                if k not in {"name", "model_type"}:
                    mlflow.log_param(k, v)
            mlflow.log_metric("mae_cv", mae_cv)
            mlflow.log_metric("mae_train", mae_train)
            mlflow.sklearn.log_model(pipe, artifact_path="model")

            run_id = run.info.run_id
            print(f"[v1] {candidate['name']}: mae_cv={mae_cv:.4f}, mae_train={mae_train:.4f}, run_id={run_id}")

        if best_result is None or mae_cv < best_result["mae_cv"]:
            best_result = {
                "run_id": run_id,
                "candidate": candidate,
                "mae_cv": mae_cv,
                "mae_train": mae_train,
            }
            best_pipeline = pipe

    assert best_result is not None and best_pipeline is not None

    model_name = mlflow_cfg["registered_model_name"]
    model_uri = f"runs:/{best_result['run_id']}/model"
    reg_version = mlflow.register_model(model_uri=model_uri, name=model_name)

    client = MlflowClient()
    client.set_registered_model_alias(
        name=model_name,
        alias=mlflow_cfg["champion_alias"],
        version=str(reg_version.version),
    )

    artifact_path = Path(mlflow_cfg["model_artifact_path"])
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, artifact_path)

    summary = {
        "experiment_name": mlflow_cfg["experiment_name"],
        "registered_model_name": model_name,
        "best_run_id": best_result["run_id"],
        "best_candidate": best_result["candidate"],
        "v1_version": str(reg_version.version),
        "mae_cv": round(best_result["mae_cv"], 4),
        "data_sha256": data_sha256,
    }
    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/v1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Registered v1 model '{model_name}' version={reg_version.version} as @{mlflow_cfg['champion_alias']}")
    return summary


if __name__ == "__main__":
    run_training()
