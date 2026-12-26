"""YAML configuration loader for models, suites, and perturbations."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_models_config(path: Path | None = None) -> dict[str, dict[str, Any]]:
    data = _load_yaml(path or (CONFIG_DIR / "models.yaml"))
    return data.get("models", {})


def load_suites_config(path: Path | None = None) -> dict[str, dict[str, Any]]:
    data = _load_yaml(path or (CONFIG_DIR / "suites.yaml"))
    return data.get("suites", {})


def load_perturbations_config(path: Path | None = None) -> dict[str, dict[str, Any]]:
    data = _load_yaml(path or (CONFIG_DIR / "perturbations.yaml"))
    return data.get("conditions", {})
