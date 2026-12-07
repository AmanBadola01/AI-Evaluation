# AI Eval — Standalone Langfuse Evaluation Workspace

This repository evaluates test datasets (`sample_data/eval_dataset.json`) against Google Gemini and streams all traces, token usage, latency, and scores into a **self-hosted Langfuse** instance running in Docker.

## Project Layout

```text
.
├── .env                  # Local config (Gemini key + Langfuse Docker credentials)
├── .env.example          # Template environment file
├── docker-compose.yml    # Self-hosted Langfuse stack (web, worker, postgres, clickhouse, redis, minio)
├── pyproject.toml        # pytest, ruff, mypy config
├── requirements.txt      # Python dependencies
├── sample_data/
│   ├── eval_dataset.json # Golden evaluation dataset (RAG Q&A, classification, summarization)
│   └── seed_traces.json  # Preserved sample trace dataset
├── evals/
│   ├── config.py         # Typed Pydantic settings
│   ├── langfuse_client.py# Langfuse client initialization
│   ├── llm_task.py       # Gemini task instrumented with Langfuse generations
│   ├── evaluators.py     # Local deterministic evaluators (exact_match, non_empty)
│   ├── upload_dataset.py # CLI to upload eval_dataset.json to Langfuse
│   └── run_experiment.py # CLI to execute experiments against Langfuse datasets
└── tests/
    └── test_evals.py     # Unit tests (mocked Gemini & Langfuse)
```

## 1. Start Self-Hosted Langfuse (Docker)

1. Start Docker Desktop.
2. Boot the Langfuse stack:
   ```powershell
   docker compose up -d
   ```
3. Open **http://localhost:3100** and sign in with the bootstrapped credentials from `.env` (`admin@local.dev` / `admin1234`).
   - Your project (`AI Eval Datasets`) and API keys (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`) are auto-created on first boot.

## 2. Configure Your Gemini API Key

Edit `.env` and set your real `GEMINI_API_KEY`:

```env
GEMINI_API_KEY=your-real-gemini-api-key
```

## 3. Upload Dataset & Run Experiments

Activate the virtual environment and run:

```powershell
.\.venv\Scripts\Activate.ps1

# 1. Upload sample_data/eval_dataset.json to Langfuse (idempotent)
python -m evals.upload_dataset

# 2. Run an experiment with Gemini
python -m evals.run_experiment --name "gemini-3.5-flash-lite-baseline"

# 3. (Optional) Populate default-environment sample traces for Home/Tracing/Sessions/Users/Scores tabs
python -m evals.run_sample_traces
```

Open **http://localhost:3100 → Datasets → ai-eval-golden-dataset** to inspect traces, latency, tokens, and compare runs side by side.

## 4. Enable LLM-as-a-Judge in Langfuse UI

1. In Langfuse UI, go to **Project Settings → LLM Connections** and add your Gemini / OpenAI-compatible API key.
2. Go to **Evaluators** and attach managed or custom **LLM-as-a-Judge** evaluators (such as *Faithfulness / Hallucination* using `metadata.context`, or *Correctness* against `expected_output`).
3. Re-run `python -m evals.run_experiment` — Langfuse will automatically score every run in the background.

## 5. Instrumenting a Live AI Project Later

When you are ready to monitor another live AI application:
1. In **http://localhost:3100**, create a **new Project** (e.g., `live-rag-app`) to get its dedicated `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`.
2. In that live project, install `langfuse`, set `LANGFUSE_BASE_URL=http://localhost:3100` + the new keys, and wrap its LLM calls with `@observe()`.

## Verification Commands

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m mypy evals tests
```
