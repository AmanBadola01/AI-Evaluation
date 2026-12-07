"""Upload sample_data/eval_dataset.json into an MLflow GenAI EvaluationDataset.

Usage:
    python -m mlflow_evals.upload_dataset
    python -m mlflow_evals.upload_dataset --dataset my-dataset --file sample_data/eval_dataset.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from mlflow.exceptions import MlflowException
from mlflow.genai.datasets import EvaluationDataset, create_dataset, get_dataset

from mlflow_evals.config import DEFAULT_DATASET_PATH, get_settings
from mlflow_evals.mlflow_client import init_mlflow


def load_cases(dataset_path: Path) -> list[dict[str, Any]]:
    """Load and validate evaluation cases from JSON."""
    # Read the JSON dataset file, verify it is a list, and return dict copies.
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON array in {dataset_path}")
    return [dict(item) for item in raw]


def to_mlflow_records(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw dataset JSON objects into MLflow GenAI evaluation records."""
    # Map each case to MLflow inputs, expectations, and category/index tags.
    records: list[dict[str, Any]] = []
    for idx, case in enumerate(cases):
        context = case.get("context")
        records.append(
            {
                "inputs": {
                    "question": str(case["input"]),
                    "context": context,
                },
                "expectations": {
                    "expected_response": case.get("expected_output"),
                },
                "tags": {
                    "case_index": str(idx),
                    "category": "rag-qa" if context else "general",
                },
            }
        )
    return records


def get_or_create_dataset(
    *,
    dataset_name: str,
    experiment_id: str | None = None,
) -> EvaluationDataset:
    """Return an existing MLflow EvaluationDataset or create a new one."""
    # Look up the named MLflow dataset and create it if it does not yet exist.
    try:
        return cast(EvaluationDataset, get_dataset(name=dataset_name))
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return cast(
            EvaluationDataset,
            create_dataset(name=dataset_name, experiment_id=experiment_id),
        )


def upload_dataset(
    *,
    dataset_name: str,
    dataset_path: Path,
    experiment_id: str | None = None,
) -> int:
    """Register or update an MLflow EvaluationDataset from ``dataset_path``."""
    # Load JSON cases, format as MLflow records, merge idempotently, and return count.
    cases = load_cases(dataset_path)
    records = to_mlflow_records(cases)
    dataset = get_or_create_dataset(dataset_name=dataset_name, experiment_id=experiment_id)
    dataset.merge_records(records)
    return len(records)


def main() -> None:
    """CLI entrypoint for registering the evaluation dataset in MLflow."""
    # Parse dataset CLI options, initialize MLflow, upload records, and print the count.
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Upload evaluation JSON dataset to MLflow.")
    parser.add_argument(
        "--dataset",
        default=settings.mlflow_dataset_name,
        help="Target dataset name in MLflow.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the evaluation JSON file.",
    )
    args = parser.parse_args()

    experiment_id = init_mlflow(settings, enable_autolog=False)
    count = upload_dataset(
        dataset_name=args.dataset,
        dataset_path=args.file,
        experiment_id=experiment_id,
    )
    print(
        f"Uploaded {count} items to MLflow dataset '{args.dataset}' "
        f"({settings.mlflow_tracking_uri})."
    )


if __name__ == "__main__":
    main()
