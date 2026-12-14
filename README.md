# Real-Time Urban Traffic Prediction and Congestion Detection

A Big Data analytics project built with **PySpark, Spark SQL, Spark MLlib and Spark Structured Streaming**.
It analyses historical hourly traffic on Interstate 94 (Minneapolis–Saint Paul), predicts traffic volume
and a congestion category for the **next hour**, and applies the trained models to a **simulated**
real-time stream created by replaying historical observations.

> **Honest scope.** All data are historical (UCI Metro Interstate Traffic Volume, 2012–2018). The
> streaming part is a replay, not live traffic. This is a production-oriented architecture demonstrated
> under free-tier constraints, not a production deployment. See [`docs/architecture.md`](docs/architecture.md).

**Current status: Phase 1 (repository skeleton, CI, Colab bootstrap).** No dataset processing or model
training has been implemented yet.

## Architecture at a glance

| Component | Role | Cost |
|---|---|---|
| GitHub | Code, docs, CI (GitHub Actions), dashboard data bundle | Free |
| Google Colab Free | All Spark work on real data (batch, training, streaming replay) | Free |
| DagsHub | DVC storage for data/models, hosted MLflow for experiments | Free (Individual plan) |
| Streamlit Community Cloud | Dashboard (reads a small pre-computed bundle, never runs Spark) | Free |
| Google Drive | Optional backup | Free |

Full details, data flow, limitations and the decision log: [`docs/architecture.md`](docs/architecture.md).

## Repository layout

```
traffic-intelligence/
├── .github/workflows/ci.yml       # CI: lint, Spark tests (Java 17), dashboard test without Spark, bundle check
├── config/config.yaml             # all reusable settings + profiles (local | colab | ci); no secrets
├── dashboard/                     # Streamlit app, deployable on its own
│   ├── app.py                     # entry point (placeholder until Phase 6)
│   ├── data_access.py             # reads the bundle manifest
│   ├── data/                      # dashboard bundle: the ONLY generated output committed (≤ 20 MiB)
│   └── requirements.txt           # dashboard-only dependencies (no Spark)
├── data/{raw,processed,streaming_input}/   # DVC-managed, not in Git
├── docs/architecture.md           # approved architecture
├── models/  outputs/  checkpoints/          # DVC-managed or local-only, not in Git
├── notebooks/00_colab_bootstrap.ipynb       # run at the start of every Colab session
├── requirements/
│   ├── base.txt                   # Spark runtime pins (pyspark, pandas, pyarrow, numpy, PyYAML)
│   ├── colab.txt                  # base + mlflow-skinny + dvc + dvc-s3
│   └── dev.txt                    # base + pytest + ruff + nbstripout (used by CI)
├── requirements.txt               # = requirements/colab.txt
├── scripts/
│   ├── colab_bootstrap.py         # Colab session setup and checks
│   └── check_dashboard_bundle.py  # bundle size/content rules (CI)
├── src/
│   ├── common/                    # config loader, logging, SparkSession factory, expected schema
│   ├── processing/quality.py      # timestamp quality checks (duplicates, missing hours, gaps)
│   └── ingestion/ analytics/ models/ streaming/ pipelines/   # filled in Phases 2–6
├── tests/                         # unit tests on synthetic data
├── pyproject.toml                 # pytest and ruff configuration only
└── .gitignore  .dvc/  .dvcignore
```

## Setup

### 1. Accounts (once, all free)

1. **GitHub**: create a private repository named `traffic-intelligence` and push this project:
   ```bash
   git init -b main
   git add .
   git commit -m "Phase 1: repository skeleton, CI, Colab bootstrap"
   git remote add origin https://github.com/<your-user>/traffic-intelligence.git
   git push -u origin main
   ```
   In your GitHub billing settings, keep the GitHub Actions budget (spending limit) at **$0** so usage
   beyond the free allowance is blocked rather than billed. Do not add a payment method.
2. **DagsHub**: sign in with GitHub and create a repository **connected to** your GitHub repository.
   Create an access token in your DagsHub user settings.
3. Edit `config/config.yaml` → `dagshub.repo_owner` (your DagsHub username; not a secret). Commit and push.
4. **Streamlit Community Cloud**: sign in with GitHub (deployment happens in Phase 6).

### 2. Colab secrets (once)

In Colab, open the key icon (**Secrets**) and add, with *Notebook access* enabled:

| Secret | Value |
|---|---|
| `DAGSHUB_USER` | DagsHub username |
| `DAGSHUB_TOKEN` | DagsHub access token |
| `GITHUB_TOKEN` | Only while the repo is private: a fine-grained token with read-only *Contents* access to this repository |

Never paste tokens into notebooks, `config.yaml` or any committed file.

### 3. Every Colab session

Open `notebooks/00_colab_bootstrap.ipynb` in Colab (*File → Open notebook → GitHub*), set `REPO` in cell 1
once, and run cells 1–2. The bootstrap:

1. checks the Python version (3.11–3.14 supported);
2. installs the exact pins of `requirements/colab.txt` (skipped when already installed);
3. asks for *Runtime → Restart session* if Colab had already imported another pandas/numpy/pyarrow version;
4. installs and selects **Java 17**;
5. prints a version report;
6. reads the DagsHub credentials, configures MLflow (process environment) and the DVC remote (`.dvc/config.local`, Git-ignored);
7. checks the token, repository access and MLflow (read-only);
8. runs a Spark smoke test (Parquet write/read on the VM disk).

Run `%run scripts/colab_bootstrap.py --write-test` **once** after the first setup to confirm writes: it logs one
MLflow run (on a private DagsHub repo this uses 1 of the free plan's 100 tracked runs) and pushes one tiny
probe file to DagsHub storage.

Other flags: `--no-connectivity`, `--skip-install`, `--no-java-install`, `--no-prompt`, `--skip-spark`.

### 4. Laptop (optional, light)

No Java or Spark is needed on the laptop. With Python 3.12 on Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r dashboard/requirements.txt          # preview the dashboard
streamlit run dashboard/app.py
pip install ruff==0.17.7 nbstripout==0.9.2           # lint + notebook hygiene
ruff check . ; ruff format --check .
nbstripout --install                                 # strips outputs automatically on commit
```

Spark tests run in GitHub Actions on every push.

## Continuous integration

`.github/workflows/ci.yml` runs two jobs on every push to `main` and on pull requests:

| Job | What it checks |
|---|---|
| `spark-tests` | Java 17 + Python 3.12; installs `requirements/dev.txt`; dry-run resolves `requirements/colab.txt`; `ruff check`, `ruff format --check`; `nbstripout --verify` (notebooks without outputs); `pytest` with local Spark on synthetic data |
| `dashboard` | Installs only `dashboard/requirements.txt` (exactly what Streamlit Cloud installs); runs the bundle check (≤ 20 MiB, allowed content); runs the app headlessly and asserts PySpark is absent |

## Tests

| File | Covers |
|---|---|
| `tests/test_quality.py` | Duplicate timestamps (counted, never dropped), single and multi-hour gaps, duplicates + gaps together, malformed/null timestamps kept and counted, non-hourly timestamps, empty input |
| `tests/test_spark_session.py` | Session settings (UTC, partitions), ANSI mode behaviour, DST-safe timestamp parsing, Java version checks |
| `tests/test_config.py` | Profiles, path safety, recorded methodology decisions, no credentials in config, bundle limit consistency |
| `tests/test_bootstrap.py` | Exact pins and PySpark constraints, secret lookup order, redaction, DagsHub URLs, DVC token kept out of tracked config |
| `tests/test_bundle_check.py` | Size limits, raw data/secrets/models rejected, credential keys in JSON |
| `tests/test_dashboard_isolation.py` | Dashboard never imports `src`/`pyspark`/`mlflow`/`dvc`; its requirements exclude the Spark stack |
| `tests/dashboard/test_dashboard_app.py` | Streamlit app renders with the simulation notice; dashboard environment has no PySpark |

## Implementation phases

- [x] **Phase 1** – Repository skeleton, dependency files, CI, Colab bootstrap, architecture documentation
- [ ] **Phase 2** – Official dataset download, schema verification, data-quality analysis, EDA
- [ ] **Phase 3** – Cleaning (one row per hour), feature engineering (t+1 target, past-only lags), Parquet, `dvc.yaml`
- [ ] **Phase 4** – Persistence and seasonal baselines, MLlib regressors, congestion labels and classifiers, MLflow
- [ ] **Phase 5** – Replay producer, Structured Streaming consumer, checkpointing, inference
- [ ] **Phase 6** – Dashboard bundle export and Streamlit dashboard
- [ ] **Phase 7** – End-to-end run from a clean clone, leakage audit, latency measurement
- [ ] **Phase 8** – Technical report

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Summary says **Restart needed** | Colab had imported another pandas/numpy/pyarrow. *Runtime → Restart session*, run cells 1–2 again. |
| `Java 17 not available` | The VM could not install OpenJDK 17. Re-run; if it persists, run `!apt-get install -y openjdk-17-jdk-headless` and re-run. |
| `PYTHON_VERSION_MISMATCH` | Spark workers used another Python. `build_spark()` sets `PYSPARK_PYTHON` automatically; always create sessions through it. |
| `DagsHub token: token rejected` | Wrong or expired token, or `DAGSHUB_USER` mismatch. Create a new token, update Colab Secrets. |
| `DagsHub repository: HTTP 404` | `dagshub.repo_owner`/`repo_name` in `config.yaml` do not match the DagsHub repository, or no access. |
| `MLflow (write)` fails but reads work | Possible client/server version mismatch. DagsHub documents MLflow 3.x support for clients ≥ 3.1: pin an older `mlflow-skinny` 3.x in `requirements/colab.txt`, re-run with `--write-test`, and record the change in `docs/architecture.md`. |
| pip prints dependency conflicts with Colab packages | Expected (Colab preinstalls many libraries). The version report shows what this project actually uses. |
| CI fails at `nbstripout --verify` | A notebook was saved with outputs. *Edit → Clear all outputs* in Colab (or `nbstripout notebooks/*.ipynb`) and commit again. |
| Streamlit app shows "sleeping" | Normal after 12 h without visitors; click to wake it before a demo. |

## Data source

Metro Interstate Traffic Volume, UCI Machine Learning Repository, dataset 492:
<https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume>. Check the licence and citation
requirements on that page before publishing derived data. The raw dataset is never committed to Git.

## Licence

Not yet chosen. Add a `LICENSE` file before making the repository public.
