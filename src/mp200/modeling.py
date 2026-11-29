"""Shared scikit-learn pipeline builders for MP200."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


def build_pipeline(candidate: dict[str, Any], params: dict[str, Any]) -> Pipeline:
    """Construct a preprocessing + regression Pipeline from a candidate config."""
    num_cols = params["schema"]["numeric_features"]
    cat_cols = params["schema"]["categorical_features"]
    seed = int(params["training"]["random_state"])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model_type = candidate["model_type"]
    steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]

    if model_type == "ridge":
        reg = Ridge(alpha=float(candidate.get("alpha", 1.0)))
    elif model_type == "poly_ridge":
        degree = int(candidate.get("degree", 2))
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
        reg = Ridge(alpha=float(candidate.get("alpha", 5.0)))
    elif model_type == "random_forest":
        reg = RandomForestRegressor(
            n_estimators=int(candidate.get("n_estimators", 150)),
            max_depth=int(candidate.get("max_depth", 12)),
            random_state=seed,
            n_jobs=-1,
        )
    elif model_type == "gbr":
        reg = GradientBoostingRegressor(
            n_estimators=int(candidate.get("n_estimators", 200)),
            max_depth=int(candidate.get("max_depth", 4)),
            learning_rate=float(candidate.get("learning_rate", 0.05)),
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    steps.append(("regressor", reg))
    return Pipeline(steps=steps)
