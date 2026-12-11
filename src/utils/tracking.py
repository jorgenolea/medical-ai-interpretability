"""MLflow tracking helper (reads SageMaker MLflow ARN from .env / environment only)."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


def get_git_commit_info() -> dict[str, str | bool]:
    """Return current git commit hash and whether the working tree has uncommitted changes."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": True}


def get_mlflow_tracking_uri() -> str | None:
    """Load `.env` if present and return `MLFLOW_TRACKING_URI` without logging or exposing it."""
    load_dotenv()
    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    return uri or None


@contextmanager
def mlflow_run_context(
    *,
    experiment_name: str,
    run_name: str,
    enabled: bool,
    params: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Context manager for an MLflow run, or a no-op draft context when `enabled=False`."""
    if not enabled:
        yield None
        return

    uri = get_mlflow_tracking_uri()
    if not uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI is not set in the environment or .env. "
            "Cannot run a logged MLflow run."
        )

    import mlflow  # Imported lazily so unit tests don't require an active tracking server

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    git_info = get_git_commit_info()

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "git_commit": str(git_info["git_commit"]),
                "git_dirty": str(git_info["git_dirty"]),
            }
        )
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        yield run


def log_metrics_and_artifacts(
    run: Any,
    metrics: dict[str, float | int],
    artifacts: list[Path | str] | None = None,
) -> None:
    """Log scalar metrics and artifact files if an active MLflow run is provided."""
    if run is None:
        return

    import mlflow

    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    for path in artifacts or []:
        mlflow.log_artifact(str(path))
