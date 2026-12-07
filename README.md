# AI Eval — Langfuse & MLflow Evaluation Workspace

Evaluate `sample_data/eval_dataset.json` against Google Gemini using either **self-hosted Langfuse** (Docker) or **MLflow GenAI** (local SQLite).

## 1. Initial Setup (Required for Both Frameworks)

1. Create `.env` from `.env.example` and set your real `GEMINI_API_KEY`:
   ```powershell
   Copy-Item .env.example .env
   ```
   ```env
   GEMINI_API_KEY=your-real-gemini-api-key
   ```

2. Create and activate the virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

---

## 2. Run with Langfuse (Self-Hosted Docker)

1. Start **Docker Desktop**, then boot the Langfuse stack:
   ```powershell
   docker compose up -d
   ```

2. Open **http://localhost:3100** in your browser.

3. Upload the dataset and run evaluations:
   ```powershell
   .\.venv\Scripts\Activate.ps1

   # 1. Upload sample_data/eval_dataset.json to Langfuse (idempotent)
   python -m evals.upload_dataset

   # 2. Run a full experiment with Gemini
   python -m evals.run_experiment --name "gemini-3.5-flash-lite-baseline"

   # 3. (Optional) Send 6 default-environment sample traces for dashboard tabs
   python -m evals.run_sample_traces
   ```

4. Inspect results at **http://localhost:3100 → Datasets → ai-eval-golden-dataset** (compare runs, latency, tokens, and scores; optionally attach **LLM-as-a-Judge** evaluators under **Project Settings → LLM Connections** and **Evaluators**).

5. Stop the Docker stack later when done:
   ```powershell
   docker compose down
   ```

---

## 3. Run with MLflow (Local SQLite — No Docker Needed)

1. Activate the virtual environment and register the same dataset in `mlflow.db`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   python -m mlflow_evals.upload_dataset
   ```

2. Run the MLflow GenAI evaluation:
   ```powershell
   # Quick pilot run (3 questions)
   python -m mlflow_evals.run_experiment --name "gemini-quick-test" --limit 3

   # Full dataset run (all 32 questions)
   python -m mlflow_evals.run_experiment --name "gemini-mlflow-baseline"

   # (Optional) Log 6 sample traces with user/session metadata and feedback
   python -m mlflow_evals.run_sample_traces
   ```

3. Start the MLflow UI and open **http://localhost:5000** (select the **`ai-eval-gemini`** experiment to inspect **Runs**, **Traces**, **Assessments**, and **Datasets**):
   ```powershell
   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
   ```
