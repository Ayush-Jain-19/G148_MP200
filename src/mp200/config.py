"""Configuration and file integrity helpers."""

import hashlib
from pathlib import Path
from typing import Any

import yaml


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load project configuration from params.yaml using yaml.safe_load."""
    path = Path(params_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file without altering its bytes."""
    path = Path(file_path)
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
