# MP200 — ATM Cash Demand (Kochi)

SCSE3040 MLOps Mini Project for **Group G148** (`MP200`).

## Group Details

- **Group ID:** `G148`
- **Problem ID:** `MP200` — ATM Cash Demand (Kochi Cooperative Bank)
- **Faculty:** Ravi Pratap (Batch 45)
- **Members:**
  - `S24CSEU1761` — AdityaVerma
  - `S24CSEU1752` — ayushjain
  - `S24CSEU1745` — AbhishekRanjan
  - `S24CSEU1750` — AnshulTuran

## Project Overview

End-to-end MLOps pipeline predicting daily ATM cash withdrawals (`withdrawal_thousand_rs`) evaluated by Mean Absolute Error (MAE):

1. **Data Versioning & Auditing (`DVC`, `src/mp200/inspect_data.py`, `src/mp200/clean.py`):** DVC tracking for `train.csv` and `later.csv`; automated detection and remediation of data quality issues (leaking column, unit mix-ups, duplicate rows, target typos).
2. **Experiment Tracking & Model Registry (`MLflow`, `src/mp200/train.py`):** SQLite-backed tracking (`mlflow.db`) with `data_sha256` logging, multi-run comparison, and `@champion` alias registration.
3. **Drift Monitoring & Retraining (`src/mp200/monitor.py`):** 10-bin PSI drift analysis across numeric features, per-area error breakdown, temporal 70/30 retrain evaluation, and 15% MAE promotion rule.
4. **Prediction Service & Deployment (`app/main.py`, `Dockerfile`, `k8s/`, `.github/workflows/ci.yml`):** FastAPI service with Pydantic schema validation, structured JSON stdout logging, pytest + TestClient CI, Docker image `mp200-api:1.0`, and Kubernetes manifests (`mp200-api`, `mp200-svc`, 4 replicas).

## Quickstart

```bash
python -m venv .venv
# Activate venv, then:
pip install -r requirements.txt

# 1. Inspect data issues
python -m src.mp200.inspect_data

# 2. Train v1 models and register best as @champion
python -m src.mp200.train

# 3. Run drift monitoring, retrain v2, and generate holdout predictions
python -m src.mp200.monitor
python -m src.mp200.predict

# 4. Run tests
pytest -v

# 5. Start API server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
