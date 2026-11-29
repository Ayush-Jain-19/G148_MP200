"""API tests using FastAPI TestClient without relying on raw CSV files."""

from __future__ import annotations

import json
import logging

import numpy as np
from fastapi.testclient import TestClient

import app.main as app_main


class _DummyModel:
    def predict(self, df):
        return np.array([550.25 for _ in range(len(df))])


def _valid_payload() -> dict:
    return {
        "nearby_shops": 95,
        "days_to_salary": 12,
        "footfall_index": 64,
        "distance_to_market_km": 2.4,
        "avg_ticket_rs": 2800.0,
        "other_atms_1km": 5,
        "atm_type": "mall",
        "area": "Market",
    }


def test_health_endpoint() -> None:
    client = TestClient(app_main.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_valid_and_json_logging(monkeypatch, capsys) -> None:
    monkeypatch.setattr(app_main, "get_model", lambda: _DummyModel())
    # Ensure StreamHandler writes to current stdout captured by capsys
    for h in app_main.logger.handlers:
        if isinstance(h, logging.StreamHandler):
            h.setStream(__import__("sys").stdout)

    client = TestClient(app_main.app)
    resp = client.post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)

    captured = capsys.readouterr().out.strip().splitlines()
    assert any(json.loads(line).get("event") == "prediction" for line in captured)


def test_predict_rejects_nearby_shops_above_250() -> None:
    client = TestClient(app_main.app)
    payload = _valid_payload()
    payload["nearby_shops"] = 251
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_rejects_negative_distance_to_market() -> None:
    client = TestClient(app_main.app)
    payload = _valid_payload()
    payload["distance_to_market_km"] = -0.1
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
