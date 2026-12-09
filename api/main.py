"""Thin FastAPI layer over the existing evaluation tracks and project dashboard."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from mlflow.tracking import MlflowClient

from api.schemas import RunRequest, UploadRequest
from evals.config import DEFAULT_DATASET_PATH, REPO_ROOT
from evals.config import get_settings as get_langfuse_settings
from evals.langfuse_client import init_langfuse
from evals.run_experiment import run_experiment as run_langfuse_experiment
from evals.upload_dataset import upload_dataset as upload_langfuse_dataset
from mlflow_evals.config import DEFAULT_MLFLOW_DB_PATH
from mlflow_evals.config import get_settings as get_mlflow_settings
from mlflow_evals.mlflow_client import init_mlflow
from mlflow_evals.run_experiment import run_experiment as run_mlflow_experiment
from mlflow_evals.upload_dataset import upload_dataset as upload_mlflow_dataset

FRONTEND_DIR = REPO_ROOT / "frontend"
SEED_TRACES_PATH = REPO_ROOT / "sample_data" / "seed_traces.json"
DEFAULT_MLFLOW_URI = f"sqlite:///{DEFAULT_MLFLOW_DB_PATH.as_posix()}"
DASHBOARD_DATASETS: dict[str, dict[str, Any]] = {
    "golden-eval": {
        "title": "Golden evaluation dataset",
        "description": "Prepared questions, expected responses, and source context.",
        "file": DEFAULT_DATASET_PATH,
        "kind": "evaluation",
    },
    "seed-traces": {
        "title": "Seed trace examples",
        "description": "Prepared example traces with model, usage, latency, and score fields.",
        "file": SEED_TRACES_PATH,
        "kind": "traces",
    },
}

app = FastAPI(title="AI Eval API", version="0.2.0")
app.mount("/dashboard-assets", StaticFiles(directory=str(FRONTEND_DIR)), name="dashboard-assets")


# Build a unique run name from a model prefix plus a UTC timestamp.
def _default_run_name(prefix: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{timestamp}"


# Point humans at the interactive API docs.
@app.get("/")
def root() -> dict[str, str]:
    """Point humans at the interactive API docs."""
    return {"message": "AI Eval API is running", "docs": "/docs", "dashboard": "/dashboard"}


# Serve the standalone project dashboard.
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    """Serve the standalone dataset and evaluation results page."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard page not found.")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


# Report API status and whether each tracking backend is reachable.
@app.get("/api/health")
def health() -> dict[str, object]:
    """Report API status and whether each tracking backend is reachable."""
    langfuse_settings = get_langfuse_settings()
    mlflow_settings = get_mlflow_settings()

    langfuse_reachable = False
    try:
        with urlopen(langfuse_settings.langfuse_base_url, timeout=5):
            langfuse_reachable = True
    except Exception:
        langfuse_reachable = False

    return {
        "api": "ok",
        "langfuse": {
            "base_url": langfuse_settings.langfuse_base_url,
            "reachable": langfuse_reachable,
        },
        "mlflow": {
            "tracking_uri": mlflow_settings.mlflow_tracking_uri,
            "experiment": mlflow_settings.mlflow_experiment_name,
        },
    }


# Run an experiment on the chosen track and return its summary.
@app.post("/api/eval/run")
def run_evaluation(body: RunRequest) -> dict[str, str]:
    """Run an experiment on the chosen track and return its summary.

    This can take a few minutes (one Gemini call per case with Free Tier
    pacing), so allow the HTTP request time to complete.
    """
    if body.track == "langfuse":
        if body.limit is not None:
            raise HTTPException(
                status_code=400,
                detail="limit is only supported on the mlflow track for now.",
            )
        langfuse_settings = get_langfuse_settings()
        model = body.model or langfuse_settings.gemini_default_model
        run_name = body.name or _default_run_name(model)
        try:
            summary = run_langfuse_experiment(
                dataset_name=langfuse_settings.langfuse_dataset_name,
                run_name=run_name,
                model=model,
                temperature=0.0,
                max_concurrency=1,
                min_interval_seconds=4.2,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"track": "langfuse", "run_name": run_name, "summary": summary}

    mlflow_settings = get_mlflow_settings()
    model = body.model or mlflow_settings.gemini_default_model
    run_name = body.name or _default_run_name(model)
    try:
        summary = run_mlflow_experiment(
            dataset_name=mlflow_settings.mlflow_dataset_name,
            run_name=run_name,
            model=model,
            temperature=0.0,
            max_concurrency=1,
            min_interval_seconds=4.2,
            limit=body.limit,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"track": "mlflow", "run_name": run_name, "summary": summary}


# Upload the local eval JSON file to the chosen track (idempotent).
@app.post("/api/eval/datasets/upload")
def upload_dataset(body: UploadRequest) -> dict[str, object]:
    """Upload the local eval JSON file to the chosen track (idempotent)."""
    if not DEFAULT_DATASET_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset file not found: {DEFAULT_DATASET_PATH}",
        )
    if body.track == "langfuse":
        langfuse_settings = get_langfuse_settings()
        langfuse = init_langfuse(langfuse_settings)
        count = upload_langfuse_dataset(
            langfuse=langfuse,
            dataset_name=langfuse_settings.langfuse_dataset_name,
            dataset_path=DEFAULT_DATASET_PATH,
        )
        return {
            "track": "langfuse",
            "dataset": langfuse_settings.langfuse_dataset_name,
            "items": count,
        }
    mlflow_settings = get_mlflow_settings()
    experiment_id = init_mlflow(mlflow_settings, enable_autolog=False)
    count = upload_mlflow_dataset(
        dataset_name=mlflow_settings.mlflow_dataset_name,
        dataset_path=DEFAULT_DATASET_PATH,
        experiment_id=experiment_id,
    )
    return {
        "track": "mlflow",
        "dataset": mlflow_settings.mlflow_dataset_name,
        "items": count,
    }


# Describe the local golden dataset file without needing a tracking backend.
@app.get("/api/eval/datasets")
def dataset_info() -> dict[str, object]:
    """Describe the local golden dataset file (no tracking backend needed)."""
    if not DEFAULT_DATASET_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset file not found: {DEFAULT_DATASET_PATH}",
        )
    cases = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        raise HTTPException(status_code=500, detail="Dataset JSON must be an array.")
    with_context = sum(1 for c in cases if isinstance(c, dict) and c.get("context"))
    return {
        "file": DEFAULT_DATASET_PATH.name,
        "total": len(cases),
        "with_context": with_context,
        "without_context": len(cases) - with_context,
    }


# Load and validate one of the prepared dashboard data files.
def _load_dashboard_records(dataset_id: str) -> list[dict[str, Any]]:
    dataset = DASHBOARD_DATASETS.get(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    dataset_path = Path(dataset["file"])
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset file not found: {dataset_path.name}")
    records = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise HTTPException(
            status_code=500, detail="Dataset file must contain an array of objects."
        )
    return records


# Summarize a prepared dataset for the dashboard cards.
def _dashboard_dataset_summary(dataset_id: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    dataset = DASHBOARD_DATASETS[dataset_id]
    kind = str(dataset["kind"])
    if kind == "evaluation":
        rag_count = sum(1 for record in records if record.get("context"))
        breakdown = {"RAG with context": rag_count, "General": len(records) - rag_count}
    else:
        status_counts: dict[str, int] = {}
        for record in records:
            status = str(record.get("status") or "unknown")
            status_counts[status] = status_counts.get(status, 0) + 1
        breakdown = status_counts

    return {
        "id": dataset_id,
        "title": dataset["title"],
        "description": dataset["description"],
        "file": Path(dataset["file"]).name,
        "kind": kind,
        "count": len(records),
        "breakdown": breakdown,
    }


# List the prepared datasets and their record counts.
@app.get("/api/dashboard/datasets")
def dashboard_datasets() -> dict[str, list[dict[str, Any]]]:
    """List prepared dataset names, counts, and simple breakdowns."""
    datasets = []
    for dataset_id in DASHBOARD_DATASETS:
        records = _load_dashboard_records(dataset_id)
        datasets.append(_dashboard_dataset_summary(dataset_id, records))
    return {"datasets": datasets}


# Return a page of records from a selected prepared dataset.
@app.get("/api/dashboard/datasets/{dataset_id}")
def dashboard_dataset_detail(
    dataset_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=8, ge=1, le=50),
) -> dict[str, Any]:
    """Return one page of records for the selected dataset."""
    records = _load_dashboard_records(dataset_id)
    summary = _dashboard_dataset_summary(dataset_id, records)
    kind = summary["kind"]
    if kind == "evaluation":
        page = [
            {
                "question": record.get("input"),
                "expected_output": record.get("expected_output"),
                "context": record.get("context"),
            }
            for record in records[offset : offset + limit]
        ]
    else:
        page = [
            {
                "trace_id": record.get("trace_id"),
                "timestamp": record.get("timestamp"),
                "model": record.get("model"),
                "question": (record.get("prompt") or {}).get("user")
                if isinstance(record.get("prompt"), dict)
                else None,
                "response": record.get("response"),
                "latency_ms": record.get("latency_ms"),
            }
            for record in records[offset : offset + limit]
        ]
    return {"dataset": summary, "offset": offset, "limit": limit, "records": page}


# Convert an MLflow run into the fields used by the dashboard.
def _dashboard_run_payload(run: Any) -> dict[str, Any]:
    run_info = run.info
    return {
        "run_id": run_info.run_id,
        "run_name": run_info.run_name,
        "status": run_info.status,
        "start_time": _format_mlflow_time(run_info.start_time),
        "end_time": _format_mlflow_time(run_info.end_time),
        "metrics": dict(run.data.metrics),
        "params": dict(run.data.params),
    }


# Format an MLflow millisecond timestamp as ISO 8601.
def _format_mlflow_time(timestamp_ms: int | None) -> str | None:
    if timestamp_ms is None:
        return None
    return datetime.fromtimestamp(timestamp_ms / 1000, UTC).isoformat()


# Return a read-only MLflow client and the configured experiment.
def _dashboard_mlflow_context() -> tuple[MlflowClient | None, str]:
    settings = get_mlflow_settings()
    if (
        settings.mlflow_tracking_uri == DEFAULT_MLFLOW_URI
        and not DEFAULT_MLFLOW_DB_PATH.exists()
    ):
        return None, settings.mlflow_experiment_name
    try:
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        experiment = client.get_experiment_by_name(settings.mlflow_experiment_name)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="MLflow tracking data is currently unavailable.",
        ) from exc
    if experiment is None:
        return None, settings.mlflow_experiment_name
    return client, experiment.experiment_id


# List recent MLflow runs and their aggregate metrics.
@app.get("/api/dashboard/runs")
def dashboard_runs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    """List recent evaluation runs from the configured MLflow experiment."""
    client, experiment_id = _dashboard_mlflow_context()
    if client is None:
        return {"experiment": get_mlflow_settings().mlflow_experiment_name, "count": 0, "runs": []}
    try:
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=limit,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="MLflow runs could not be loaded.",
        ) from exc
    return {
        "experiment": get_mlflow_settings().mlflow_experiment_name,
        "count": len(runs),
        "runs": [_dashboard_run_payload(run) for run in runs],
    }


# Read one MLflow run's metrics and parameters.
@app.get("/api/dashboard/runs/{run_id}")
def dashboard_run_detail(run_id: str) -> dict[str, Any]:
    """Return aggregate metrics and parameters for one MLflow run."""
    settings = get_mlflow_settings()
    try:
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        run = client.get_run(run_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail="MLflow run not found.") from exc
    return _dashboard_run_payload(run)


# Allowed values for the trace list filters below.
TRACE_LIST_STATUSES = ("OK", "ERROR", "IN_PROGRESS")
TRACE_LIST_SPAN_TYPES = (
    "LLM",
    "CHAT_MODEL",
    "CHAIN",
    "AGENT",
    "TOOL",
    "RETRIEVER",
    "RERANKER",
    "EMBEDDING",
    "EVALUATOR",
    "GUARDRAIL",
    "PARSER",
    "MEMORY",
    "TASK",
    "UNKNOWN",
)


# Read the plain name of an enum value without adding imports.
def _enum_name(value: Any) -> str:
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else str(value)


# Convert MLflow span payloads into JSON-safe values.
def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


# Clean free text before embedding it in an MLflow trace filter string.
def _clean_filter_text(value: str) -> str:
    cleaned = value.replace("'", "").replace('"', "").replace("\\", " ").strip()
    return " ".join(cleaned.split())


# Build an MLflow trace filter string from the dashboard query parameters.
def _trace_filter_string(
    *,
    search: str | None,
    status: str | None,
    min_latency_ms: int | None,
    span_type: str | None,
) -> str | None:
    clauses: list[str] = []
    if status is not None:
        clauses.append(f"trace.status = '{status}'")
    if search:
        cleaned = _clean_filter_text(search)
        if cleaned:
            clauses.append(f"trace.text LIKE '%{cleaned}%'")
    if min_latency_ms is not None:
        clauses.append(f"trace.execution_time_ms >= {min_latency_ms}")
    if span_type is not None:
        clauses.append(f"span.type = '{span_type}'")
    return " AND ".join(clauses) if clauses else None


# Pull token counts and cost from one span's attributes.
def _span_usage(span: Any, attributes: dict[str, Any]) -> dict[str, Any]:
    input_tokens: int | float | None = None
    output_tokens: int | float | None = None
    cost: int | float | None = None
    try:
        model_cost = span.llm_cost
    except Exception:
        model_cost = None
    if isinstance(model_cost, (int, float)):
        cost = model_cost
    for key, value in attributes.items():
        if isinstance(value, dict):
            nested = {str(item).lower(): data for item, data in value.items()}
            nested_in = nested.get("input_tokens")
            nested_out = nested.get("output_tokens")
            if input_tokens is None and isinstance(nested_in, (int, float)):
                input_tokens = nested_in
            if output_tokens is None and isinstance(nested_out, (int, float)):
                output_tokens = nested_out
            continue
        if not isinstance(value, (int, float)):
            continue
        lowered = str(key).lower()
        if "input" in lowered and "token" in lowered and input_tokens is None:
            input_tokens = value
        elif "output" in lowered and "token" in lowered and output_tokens is None:
            output_tokens = value
        elif "cost" in lowered and cost is None:
            cost = value
    total_tokens: int | float | None = None
    if isinstance(input_tokens, (int, float)) or isinstance(output_tokens, (int, float)):
        total_tokens = (input_tokens or 0) + (output_tokens or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost": cost,
    }


# Convert one MLflow span into the fields used by the dashboard.
def _trace_span_payload(span: Any) -> dict[str, Any]:
    attributes = dict(getattr(span, "attributes", None) or {})
    start_ns = getattr(span, "start_time_ns", None)
    end_ns = getattr(span, "end_time_ns", None)
    latency_ms: float | None = None
    if (
        isinstance(start_ns, (int, float))
        and isinstance(end_ns, (int, float))
        and end_ns >= start_ns
    ):
        latency_ms = round((end_ns - start_ns) / 1_000_000, 1)
    status = getattr(span, "status", None)
    status_code = getattr(status, "status_code", None) if status is not None else None
    try:
        model_name = span.model_name
    except Exception:
        model_name = None
    return {
        "span_id": getattr(span, "span_id", None),
        "parent_id": getattr(span, "parent_id", None),
        "name": getattr(span, "name", None),
        "span_type": str(getattr(span, "span_type", "") or "") or None,
        "model": model_name if isinstance(model_name, str) else None,
        "status": _enum_name(status_code) if status_code is not None else None,
        "latency_ms": latency_ms,
        "inputs": _jsonable(getattr(span, "inputs", None)),
        "outputs": _jsonable(getattr(span, "outputs", None)),
        "usage": _span_usage(span, attributes),
    }


# Convert one MLflow trace into the row fields used by the dashboard.
def _trace_summary_payload(trace: Any) -> dict[str, Any]:
    info = trace.info
    spans = list(getattr(trace.data, "spans", None) or [])
    root_span = next((span for span in spans if not getattr(span, "parent_id", None)), None)
    if root_span is None and spans:
        root_span = spans[0]
    trace_name = getattr(root_span, "name", None) if root_span is not None else None
    total_input: int | float = 0
    total_output: int | float = 0
    total_cost: int | float = 0
    seen_tokens = False
    seen_cost = False
    for span in spans:
        usage = _span_usage(span, dict(getattr(span, "attributes", None) or {}))
        if isinstance(usage["input_tokens"], (int, float)):
            total_input += usage["input_tokens"]
            seen_tokens = True
        if isinstance(usage["output_tokens"], (int, float)):
            total_output += usage["output_tokens"]
            seen_tokens = True
        if isinstance(usage["cost"], (int, float)):
            total_cost += usage["cost"]
            seen_cost = True
    execution_ms = getattr(info, "execution_duration", None)
    return {
        "trace_id": info.trace_id,
        "name": trace_name,
        "status": _enum_name(info.state),
        "request_time": _format_mlflow_time(info.request_time),
        "execution_time_ms": execution_ms if isinstance(execution_ms, (int, float)) else None,
        "span_count": len(spans),
        "request_preview": getattr(info, "request_preview", None),
        "response_preview": getattr(info, "response_preview", None),
        "input_tokens": total_input if seen_tokens else None,
        "output_tokens": total_output if seen_tokens else None,
        "total_tokens": (total_input + total_output) if seen_tokens else None,
        "cost": round(total_cost, 6) if seen_cost else None,
    }


# List MLflow traces with optional status, text, latency, and span filters.
@app.get("/api/dashboard/traces")
def dashboard_traces(
    search: str | None = Query(default=None, max_length=200),
    status: str | None = Query(default=None),
    min_latency_ms: int | None = Query(default=None, ge=0),
    span_type: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=50),
    page_token: str | None = Query(default=None),
) -> dict[str, Any]:
    """List recent traces from the configured MLflow experiment."""
    if status is not None and status not in TRACE_LIST_STATUSES:
        raise HTTPException(status_code=400, detail="Unknown trace status filter.")
    if span_type is not None and span_type not in TRACE_LIST_SPAN_TYPES:
        raise HTTPException(status_code=400, detail="Unknown span type filter.")
    client, experiment_id = _dashboard_mlflow_context()
    if client is None:
        return {
            "experiment": get_mlflow_settings().mlflow_experiment_name,
            "count": 0,
            "traces": [],
            "next_page_token": None,
        }
    try:
        result = client.search_traces(
            locations=[experiment_id],
            filter_string=_trace_filter_string(
                search=search,
                status=status,
                min_latency_ms=min_latency_ms,
                span_type=span_type,
            ),
            max_results=limit,
            order_by=["timestamp_ms DESC"],
            page_token=page_token,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="MLflow traces could not be loaded.",
        ) from exc
    traces = result.to_list()
    return {
        "experiment": get_mlflow_settings().mlflow_experiment_name,
        "count": len(traces),
        "traces": [_trace_summary_payload(trace) for trace in traces],
        "next_page_token": result.token,
    }


# Read one MLflow trace with its spans, timing, and usage.
@app.get("/api/dashboard/traces/{trace_id}")
def dashboard_trace_detail(trace_id: str) -> dict[str, Any]:
    """Return spans, timing, tokens, and cost for one MLflow trace."""
    settings = get_mlflow_settings()
    try:
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        trace = client.get_trace(trace_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail="MLflow trace not found.") from exc
    summary = _trace_summary_payload(trace)
    spans = [_trace_span_payload(span) for span in (trace.data.spans or [])]
    assessments = [_assessment_payload(item) for item in (trace.info.assessments or [])]
    summary["spans"] = spans
    summary["tags"] = dict(trace.info.tags or {})
    summary["metadata"] = dict(trace.info.trace_metadata or {})
    summary["assessments"] = assessments
    return summary


# Characters allowed in an MLflow run id embedded in a trace filter.
_RUN_ID_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)


# Convert one MLflow assessment into the fields used by the dashboard.
def _assessment_payload(assessment: Any) -> dict[str, Any]:
    return {
        "name": getattr(assessment, "name", None),
        "kind": type(assessment).__name__,
        "value": _jsonable(getattr(assessment, "value", None)),
        "rationale": getattr(assessment, "rationale", None),
    }


# List per-case inputs, outputs, and judge scores for one MLflow run.
@app.get("/api/dashboard/runs/{run_id}/cases")
def dashboard_run_cases(
    run_id: str,
    limit: int = Query(default=50, ge=1, le=100),
    page_token: str | None = Query(default=None),
) -> dict[str, Any]:
    """List per-case evaluation results for one MLflow run from its traces."""
    if not run_id or any(char not in _RUN_ID_CHARS for char in run_id):
        raise HTTPException(status_code=400, detail="Unknown MLflow run.")
    client, experiment_id = _dashboard_mlflow_context()
    if client is None:
        return {
            "run_id": run_id,
            "count": 0,
            "cases": [],
            "scorers": [],
            "next_page_token": None,
        }
    try:
        result = client.search_traces(
            locations=[experiment_id],
            filter_string=f"trace.run_id = '{run_id}'",
            max_results=limit,
            page_token=page_token,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="MLflow cases could not be loaded.",
        ) from exc
    cases: list[dict[str, Any]] = []
    scorer_names: list[str] = []
    for trace in result.to_list():
        spans = list(getattr(trace.data, "spans", None) or [])
        root_span = next(
            (span for span in spans if not getattr(span, "parent_id", None)), None
        )
        if root_span is None and spans:
            root_span = spans[0]
        assessments = [_assessment_payload(item) for item in (trace.info.assessments or [])]
        for item in assessments:
            if (
                item["kind"] == "Feedback"
                and isinstance(item["name"], str)
                and item["name"] not in scorer_names
            ):
                scorer_names.append(item["name"])
        expected = next(
            (
                item["value"]
                for item in assessments
                if item["kind"] == "Expectation"
                and item["name"] in ("expected_response", "expected_output")
            ),
            None,
        )
        summary = _trace_summary_payload(trace)
        cases.append(
            {
                "trace_id": summary["trace_id"],
                "name": summary["name"],
                "status": summary["status"],
                "latency_ms": summary["execution_time_ms"],
                "inputs": _jsonable(getattr(root_span, "inputs", None))
                if root_span is not None
                else None,
                "outputs": _jsonable(getattr(root_span, "outputs", None))
                if root_span is not None
                else None,
                "assessments": assessments,
                "expected": expected,
            }
        )
    return {
        "run_id": run_id,
        "count": len(cases),
        "cases": cases,
        "scorers": sorted(scorer_names),
        "next_page_token": result.token,
    }


# Compare two or three MLflow runs side by side.
@app.get("/api/dashboard/compare")
def dashboard_compare(
    run_ids: tuple[str, ...] | None = Query(default=None),
) -> dict[str, Any]:
    """Return metrics and parameters for two or three MLflow runs."""
    if run_ids is None or len(run_ids) < 2 or len(run_ids) > 3 or len(set(run_ids)) != len(run_ids):
        raise HTTPException(
            status_code=400, detail="Select two or three different runs to compare."
        )
    settings = get_mlflow_settings()
    try:
        client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        runs = [_dashboard_run_payload(client.get_run(run_id)) for run_id in run_ids]
    except Exception as exc:
        raise HTTPException(status_code=404, detail="MLflow run not found.") from exc
    metric_keys: list[str] = sorted({key for run in runs for key in run["metrics"]})
    param_keys: list[str] = sorted({key for run in runs for key in run["params"]})
    return {"runs": runs, "metric_keys": metric_keys, "param_keys": param_keys}


# Compute a percentile rank over sorted values with linear interpolation.
def _percentile(sorted_values: list[float], rank: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * rank
    lower_index = int(position)
    upper_index = lower_index if position == lower_index else lower_index + 1
    if lower_index == upper_index:
        return sorted_values[lower_index]
    weight = position - lower_index
    lower_value = sorted_values[lower_index]
    return lower_value + (sorted_values[upper_index] - lower_value) * weight


# Summarize trace latency percentiles for the dashboard overview card.
@app.get("/api/dashboard/latency")
def dashboard_latency(
    limit: int = Query(default=500, ge=1, le=1000),
) -> dict[str, Any]:
    """Return P50/P90/P95 latency across recent MLflow traces."""
    client, experiment_id = _dashboard_mlflow_context()
    if client is None:
        return {"count": 0, "p50": None, "p90": None, "p95": None, "unit": "ms"}
    try:
        result = client.search_traces(
            locations=[experiment_id],
            max_results=limit,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="MLflow latency could not be loaded.",
        ) from exc
    values: list[float] = []
    for trace in result.to_list():
        duration = trace.info.execution_duration
        if isinstance(duration, (int, float)):
            values.append(float(duration))
    values.sort()

    def _rounded(value: float | None) -> float | None:
        return round(value, 1) if value is not None else None

    return {
        "count": len(values),
        "p50": _rounded(_percentile(values, 0.5)),
        "p90": _rounded(_percentile(values, 0.9)),
        "p95": _rounded(_percentile(values, 0.95)),
        "unit": "ms",
    }
