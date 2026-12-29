# DataPulse

[![CI](https://github.com/abhichiu-dotcom/datapulse/actions/workflows/ci.yml/badge.svg)](https://github.com/abhichiu-dotcom/datapulse/actions/workflows/ci.yml)

Upload a dataset, clean it, test its patterns, train models, and see how far each result can be trusted.

**[Try the live demo](https://datapulse-jzss.onrender.com)** and choose *Take the guided demo*. It runs on a free server, so the first visit can take about a minute to wake up, and training takes two to three minutes. Uploads are erased when it sleeps, so please don't use private data.

**Built with** Python, FastAPI, scikit-learn, pandas, SciPy, statsmodels, SQLAlchemy, PostgreSQL, React, TypeScript, Tailwind CSS and Docker.

![Landing page](docs/landing.png)

Many analytics demos stop at a chart and an accuracy score. DataPulse is built around the question that comes next: *would this hold up?* It corrects for multiple testing, keeps preprocessing inside cross-validation, compares models with a test that suits overlapping folds, and measures its own prediction intervals on unseen data.

## Run it

**Docker (with PostgreSQL)**

```bash
cp .env.example .env      # then set POSTGRES_PASSWORD
docker compose up --build
```

Open http://localhost:8000 and choose **Take the guided demo**.

**Without Docker** (Python 3.12+, Node 22+; uses SQLite)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m uvicorn app.main:app --reload

# in a second terminal
cd frontend
npm ci
npm run dev                                          # http://localhost:5173
```

## What it does

| Area | Features |
|---|---|
| **Explorer** | CSV, TSV, JSON, JSON Lines and Excel. Type detection, statistics, quality score, suggested fixes, filters, sorting, derived columns. Every change is a version you can undo. |
| **Visualize** | Histogram, scatter, box, bar and time charts with splits. Correlation matrix. Ranked significance tests across all column pairs. |
| **ML Studio** | Linear and logistic regression, decision tree, random forest, gradient boosting, K-means, isolation forest. Feature suggestions, leakage warnings, hyperparameters, optional random search, random or time-ordered splits. |
| **Results** | Fold-by-fold scores, hold-out scores with bootstrap intervals, ROC, precision-recall, calibration, an interactive cut-off, permutation importance, partial dependence, tree rules. |
| **Predict** | Live what-if form with probabilities or a 90% range, warnings outside the training range, and a breakdown of what moved the prediction. |
| **Forecast** | Seasonal naive, Holt-Winters and a lag regression, chosen by rolling-origin backtests. |
| **AI Analyst** | Answers from computed results and shows its evidence. Works with Anthropic or any OpenAI-compatible API, or without either. |
| **Experiments** | Settings, seed, data version and data hash saved for every run, with side-by-side comparison. |

![Model results](docs/results.png)

| Which patterns hold up | Forecast with a tested range |
|---|---|
| ![Pattern tests](docs/patterns.png) | ![Forecast](docs/forecast.png) |

## Architecture

```mermaid
flowchart LR
  UI["React + TypeScript"] -->|REST, session cookie| API["FastAPI routes<br/>validation, ownership"]
  API --> S["Services<br/>ingest, profile, transform, eda"]
  API --> J["Job runner"] --> ML["ML engine<br/>scikit-learn, statsmodels"]
  API --> A["Analyst"] --> T["Read-only tools"] --> S
  A -.optional.-> LLM["LLM provider"]
  API --> DB[("PostgreSQL or SQLite<br/>metadata, metrics")]
  S --> FS[("Disk<br/>Parquet versions, models")]
  ML --> FS
```

```
backend/app/
  api/                 routes only: validate, check ownership, call a service
  services/
    ingest.py          untrusted file -> typed table
    profiling.py       statistics, quality score, recommendations
    transform.py       filters and cleaning (operations are data, nothing is eval'd)
    eda.py             associations, FDR correction, chart aggregation
    ml/                preprocess, registry, supervised, unsupervised, forecast
    analyst/           tools, built-in engine, LLM adapters
    jobs.py            background training and cancellation
backend/tests/         statistics, ML, API, analyst
frontend/src/          pages, components, typed API client
e2e/walkthrough.py     drives the guided demo in a real browser
```

### Choices worth explaining

- **Vite and React, not Next.js.** Everything after the landing page is an authenticated, interactive workspace, so server rendering adds a second server for little gain. FastAPI serves the build, which gives one origin, no CORS and one container.
- **Recharts plus custom SVG, not Plotly.** Much smaller to download. The heatmap, box plot, fold strips and dataset fingerprint are custom.
- **Small shadcn-style components on Radix primitives**, written here rather than generated, for accessible dialogs, sliders and tabs.
- **Parquet on disk, metadata in SQL.** Versions are immutable, so analysis can be cached by version and an experiment always points to the exact data it used.
- **A thread pool, not Celery.** One less service to run. `execute(experiment_id)` takes only an id and keeps its state in the database, so moving to a queue is a small change.

## How results are kept honest

1. **No leakage from preprocessing.** Imputation, scaling and encoding live inside the scikit-learn `Pipeline` and are refitted in every fold. A test multiplies hold-out values by 1,000 and checks that the fitted model doesn't change.
2. **The hold-out never picks the winner.** Cross-validation ranks the models. The hold-out score is reported next to it.
3. **Fair comparisons.** Models share folds and are compared with the Nadeau-Bengio corrected t-test, because folds share training rows and an ordinary t-test is overconfident.
4. **Multiple testing.** p-values from every pair of columns go through Benjamini-Hochberg. Effect size is shown beside significance.
5. **Intervals that are checked.** Regression ranges come from out-of-fold residuals (a conformal-style method). The app reports how often they contained the truth on the hold-out.
6. **Target leakage.** A feature that predicts the target almost perfectly by itself is flagged and left unselected.
7. **Grounded answers.** The LLM can only call read-only tools. Afterwards, every figure in its answer is matched against tool output, and any that can't be traced is flagged.

## Connect an AI model

The analyst works without one, using a rules engine that the interface labels as such. To use an LLM, set these on the **server**:

```bash
DATAPULSE_LLM_PROVIDER=anthropic          # or: openai
DATAPULSE_LLM_API_KEY=...
DATAPULSE_LLM_MODEL=claude-sonnet-5-6     # any model your provider offers that supports tool use
# DATAPULSE_LLM_BASE_URL=...              # for other OpenAI-compatible services
```

Keys never reach the browser. The provider receives the question and computed summaries, which can include column names, category labels and a few unusual values. The file itself isn't sent. If a call fails, the built-in engine answers and the interface says so.

## Security

Extension allow-list, size, row and column limits, and a zip-bomb check on workbooks. Uploads are parsed and rewritten, never stored or served as received. Each browser gets a private workspace through a random HttpOnly cookie that is stored hashed, and every lookup checks ownership. Model files are loaded only if their SHA-256 matches the database. CSV exports neutralise spreadsheet formulas.

## Tests

```bash
cd backend && pytest && ruff check .
cd frontend && npm test && npm run build
python e2e/walkthrough.py http://localhost:8000    # needs Playwright and a running app
```

Statistics are compared with independent SciPy, scikit-learn or hand calculations. CI also runs the API tests on PostgreSQL.

## Deploy

**Free demo on Render:** push this repository to GitHub, then in Render choose **New > Blueprint** and pick it. `render.yaml` sets everything up. The free instance sleeps when idle, takes about a minute to wake, forgets workspaces when it sleeps, and trains slowly (the demo peaks near 335 MB of its 512 MB).

**A deployment that keeps its data:**

The `Dockerfile` builds one self-contained image that works on any container host.

1. Push the repository to GitHub and create a web service from the `Dockerfile`.
2. Attach a **persistent disk at `/data`**. Datasets and models live there. The image runs as user 10001, which must be able to write to the disk.
3. Add PostgreSQL and set `DATAPULSE_DATABASE_URL` to its connection string. For a small demo you can skip this and use SQLite on the same disk.
4. Set `DATAPULSE_COOKIE_SECURE=true`.
5. Give it at least 1 GB (for the default 200,000-row limit) of memory and run **one instance**. The app reads `PORT` if the host sets it. The health check is `/api/health`.

On a public site, start with a low `DATAPULSE_MAX_UPLOAD_MB` and set a spending limit with your LLM provider, because the app has no per-user rate limit.

## Limits

- **No accounts.** A workspace belongs to one browser. Clearing cookies loses access to it.
- **One server.** Training runs in-process, one experiment at a time by default. A restart marks running jobs as failed.
- **In-memory analysis.** The default cap is 200,000 rows. On a 2-core machine, three models with 5-fold cross-validation on 100,000 rows and 11 columns took about 2.5 minutes, and the server peaked near 700 MB.
- **Old workspaces aren't cleaned up automatically.**
- **No schema migrations.** Tables are created on first start. Add Alembic before changing the schema of a live deployment.
- **Intervals assume new rows resemble the old ones.** They won't hold if the world changes.
- **Associations aren't causes**, and the quality score is a weighted heuristic whose parts are shown.

The sample datasets are synthetic. They come from `backend/app/services/demo.py` with fixed seeds.
