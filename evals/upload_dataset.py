"""Upload sample_data/eval_dataset.json into a Langfuse Dataset idempotently.

Usage:
    python -m evals.upload_dataset
    python -m evals.upload_dataset --dataset my-dataset --file sample_data/eval_dataset.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from langfuse import Langfuse

from evals.config import DEFAULT_DATASET_PATH, get_settings
from evals.langfuse_client import init_langfuse


def build_item_id(dataset_name: str, index: int, case: dict[str, Any]) -> str:
    """Return a deterministic UUID so repeated uploads upsert instead of duplicating."""
    # Hash dataset name, index, and input into a stable UUID5 for idempotent upserts.
    key = json.dumps(
        {
            "dataset": dataset_name,
            "index": index,
            "input": case.get("input", ""),
        },
        sort_keys=True,
    )
    return str(uuid5(NAMESPACE_URL, key))


def load_cases(dataset_path: Path) -> list[dict[str, Any]]:
    """Load and validate evaluation cases from JSON."""
    # Read the JSON dataset file, ensure it is a list, and return dict copies.
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON array in {dataset_path}")
    return [dict(item) for item in raw]


def upload_dataset(
    *,
    langfuse: Langfuse,
    dataset_name: str,
    dataset_path: Path,
) -> int:
    """Create the target Langfuse dataset and upsert all cases from ``dataset_path``."""
    # Create the Langfuse dataset, upsert each JSON case as an item, and flush events.
    cases = load_cases(dataset_path)
    langfuse.create_dataset(
        name=dataset_name,
        description=f"Evaluation dataset imported from {dataset_path.name}",
        metadata={"source_file": dataset_path.name, "case_count": len(cases)},
    )

    for idx, case in enumerate(cases):
        context = case.get("context")
        metadata = {"case_index": idx, "context": context}
        langfuse.create_dataset_item(
            id=build_item_id(dataset_name, idx, case),
            dataset_name=dataset_name,
            input=case["input"],
            expected_output=case.get("expected_output"),
            metadata=metadata,
        )

    langfuse.flush()
    return len(cases)


def main() -> None:
    """CLI entrypoint for dataset upload."""
    # Parse dataset CLI args, initialize Langfuse, upload items, and print the count.
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Upload evaluation JSON dataset to Langfuse.")
    parser.add_argument(
        "--dataset",
        default=settings.langfuse_dataset_name,
        help="Target dataset name in Langfuse.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the evaluation JSON file.",
    )
    args = parser.parse_args()

    langfuse = init_langfuse(settings)
    count = upload_dataset(
        langfuse=langfuse,
        dataset_name=args.dataset,
        dataset_path=args.file,
    )
    print(
        f"Uploaded {count} items to Langfuse dataset '{args.dataset}' "
        f"({settings.langfuse_base_url})."
    )


if __name__ == "__main__":
    main()
