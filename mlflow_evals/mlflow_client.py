"""MLflow tracking and Gemini autolog initialization helpers."""

import mlflow
import mlflow.gemini

from mlflow_evals.config import MLflowSettings


def init_mlflow(settings: MLflowSettings, *, enable_autolog: bool = True) -> str:
    """Configure MLflow tracking URI, experiment, and optional Gemini autologging."""
    # Point MLflow to the configured backend, select the experiment, and enable Gemini tracing.
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    experiment = mlflow.set_experiment(settings.mlflow_experiment_name)
    if enable_autolog:
        mlflow.gemini.autolog(log_traces=True)
    return str(experiment.experiment_id)
