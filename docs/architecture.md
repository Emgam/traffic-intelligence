# Architecture — Real-Time Urban Traffic Prediction and Congestion Detection

Status: **approved** (Phase 1). Facts about versions and free tiers were verified on **2026-12-14**;
re-check section 10 before relying on a service-specific feature in a later phase.

## 1. Purpose and positioning

A Big Data analytics application, built with PySpark, Spark SQL, Spark MLlib and Spark Structured Streaming, that:

1. processes historical hourly traffic observations (UCI dataset 492, I-94 westbound, 2012–2018);
2. predicts traffic volume for the **next hour (t+1)**;
3. predicts a **congestion category for t+1** from a transparent, volume-based proxy label;
4. replays historical observations as a **simulated** stream and applies the trained models to it;
5. presents results in a lightweight Streamlit dashboard.

This is a **production-oriented architecture demonstrated under free-tier constraints**, not a
production-deployed, continuously running system (see section 12).

## 2. Constraints that shaped the design

| Constraint | Consequence |
|---|---|
| Strict €0 budget, no credit card | Only free tiers: GitHub, Google Colab Free, DagsHub Individual, Streamlit Community Cloud, Google Drive (backup) |
| Limited laptop (Windows, i5 10th gen, little storage) | No Spark or Java on the laptop; heavy work runs in Colab, tests run in GitHub Actions |
| Colab sessions are temporary and limits are not guaranteed | Every stage is restartable and saves its outputs before it ends |
| Streamlit Cloud cannot reach Colab and cannot run Spark | The dashboard reads a small pre-computed bundle committed to Git |
| Dataset is small (~48k rows) | No Kafka, Kubernetes, Airflow or managed Spark; Spark runs in local mode |

## 3. Execution environments

| Place | Responsibilities | Never does |
|---|---|---|
| Laptop | Edit code, lint (ruff), preview the dashboard, write docs | Run Spark/Java, store data |
| GitHub | Source of truth for code, docs, CI, dashboard bundle | Store raw data, models, credentials |
| GitHub Actions | Spark unit tests on synthetic data (Java 17), lint, notebook-output check, bundle check, dashboard test without Spark | Contact DagsHub or use real data |
| Google Colab Free | All Spark work on real data: ingestion, cleaning, features, EDA, training, streaming replay, bundle export | Hold anything that must survive the session |
| DagsHub | DVC storage (S3-compatible remote), MLflow tracking server and UI | Run computation |
| Streamlit Community Cloud | Host the dashboard | Run Spark, read DagsHub at runtime |
| Google Drive | Optional backup archives | Serve as Spark input/output |

```mermaid
flowchart LR
    L[Laptop<br/>edit, lint, preview] -->|git push| G[GitHub<br/>code, CI, bundle]
    G -->|clone / pull| C[Colab Free<br/>Spark jobs, replay]
    C <-->|dvc push/pull, MLflow logging| D[DagsHub<br/>DVC storage, MLflow]
    C -->|commit dashboard bundle| G
    G -->|deploy| S[Streamlit Cloud<br/>dashboard, no Spark]
    C -.->|optional backup| B[Google Drive]
```

## 4. Data flow

```mermaid
flowchart TB
    subgraph Offline batch in Colab
      R[UCI CSV] --> I[Ingestion: explicit schema, checksum, raw copy]
      I --> Q[Cleaning: one row per hour, flags, holiday by date]
      Q --> F[Features: calendar of t+1, past-only lags, last-observed weather]
      F --> T[Training: chronological split, MLlib pipelines]
      T --> M[(models/ + thresholds + model card)]
    end
    subgraph Simulated stream in Colab
      P[Replay producer: 2018 test hours as JSON files] --> SS[Structured Streaming reader]
      SS --> V[Validation + quarantine]
      V --> FB[foreachBatch: history buffer + shared features]
      M --> INF[Inference: volume and congestion for t+1]
      FB --> INF --> O[(outputs/streaming/run_id)]
    end
    Q --> FB
    O --> X[Export: dashboard/data bundle]
    T --> X
    X --> DASH[Streamlit dashboard]
```

1. **Ingestion** reads the CSV with an explicit schema; malformed rows are captured, not dropped. The original file and a checksum are tracked by DVC.
2. **Cleaning** produces one row per hour (the real file is reported to contain several rows per hour, one per weather condition), flags impossible values, and spreads holiday labels over the whole date.
3. **Feature engineering** builds, for each hour *t*, the target *volume(t+1)* and features available at *t*: calendar of *t+1*, lags and rolling statistics up to *t* (time-based, gap-aware), weather observed at *t*.
4. **Training** uses chronological splits; encoders, scalers and congestion thresholds are fitted on training data only. Models are saved as MLlib `PipelineModel`s.
5. **Streaming replay** emits test-period hours as files (temp-file then rename), validates them, rebuilds features with the same code as batch, applies the saved models, and writes predictions.
6. **Export** writes a small bundle (< 20 MiB) for the dashboard.

## 5. Persistence model (Colab disk is wiped when a session ends)

| Artefact | Stored in | Saved when |
|---|---|---|
| Code, config, tests, docs | GitHub | every commit |
| Raw CSV + checksum | DVC → DagsHub | once (Phase 2) |
| Cleaned/feature Parquet, aggregates | DVC → DagsHub | end of each batch stage |
| Models, thresholds, model card | DVC → DagsHub | end of training |
| Parameters, metrics, plots | MLflow on DagsHub | during the run |
| Streaming outputs | DVC → DagsHub | end of each replay run |
| Dashboard bundle | GitHub (`dashboard/data/`) | after export |
| Streaming checkpoints | Colab local disk only | never persisted (deliberate) |
| Backup archive | Google Drive | optional |

Rules: Spark reads and writes only the VM's local disk (`/content`), never a mounted Drive folder.
Batch stages are declared in `dvc.yaml` (from Phase 3) so that `dvc pull` + `dvc repro`
recomputes only missing or changed stages after a disconnect. DVC holds the authoritative model
files; MLflow holds experiments. The model card records the MLflow run ID and each MLflow run
records the DVC data hash, so lineage can be followed in both directions.

## 6. Separation of batch, training and streaming

| Group | Entry point (planned) | Reads | Writes | Runs as |
|---|---|---|---|---|
| Batch | `python -m src.pipelines.batch` | raw CSV | clean, features, aggregates | DVC stages |
| Training | `python -m src.pipelines.train --task forecast\|congestion` | features | models, metrics, MLflow runs | DVC stages |
| Streaming replay | `python -m src.streaming.run_replay` | test hours, 168 h history seed, models | `outputs/streaming/<run_id>/` | notebook 03 (timing-dependent, not a DVC stage) |
| Export | `python -m src.pipelines.export_dashboard` | all of the above | `dashboard/data/` | final DVC stage |

Notebooks only orchestrate these entry points. Streaming never trains models.

## 7. Dashboard

* Self-contained folder `dashboard/` with its own `requirements.txt`. Community Cloud uses the
  dependency file next to the entry point in preference to the root `requirements.txt`, so
  PySpark is never installed there.
* Must not import `src`, `pyspark`, `mlflow` or `dvc` — enforced by `tests/test_dashboard_isolation.py`.
* Reads only `dashboard/data/`. The bundle is checked in CI by `scripts/check_dashboard_bundle.py`:
  ≤ 20 MiB total, ≤ 10 MiB per file, `.parquet`/`.json`/`.md` only, no raw data, models,
  checkpoints or credential-like keys.
* Permanent notice: data are historical; the "real-time" page replays recorded output of a
  simulated stream processed in Colab, not live traffic. Observed values and predictions are
  visually distinct.

## 8. Confirmed methodological decisions

| Decision | Rule |
|---|---|
| Prediction target | Volume and congestion category of hour **t+1**, using only information available at *t* |
| Weather | **Last observed** weather (hour *t*). Weather at *t+1* is not available at prediction time and is not used; it may appear only as an explicitly labelled "perfect forecast" ablation |
| Splits | Chronological. Provisional: train ≤ 2016-12-31, validation 2017, test 2018-01 → 2018-09 (confirmed after Phase 2) |
| Tuning | Manual loop on the chronological validation set; Spark's `CrossValidator`/`TrainValidationSplit` split randomly and are not used |
| Fitting | Encoders, scalers, thresholds fitted on training data only |
| Lags | Time-based (gap-aware), never "previous row" |
| Baselines | Persistence (*t*) and weekly seasonal (*t+1−168*) |
| Congestion | Volume-based proxy label (not ground truth); time-of-day thresholds with an absolute floor for "High", compared with global thresholds |
| Time zone | `date_time` is naive local time; Spark session time zone fixed to UTC so values are never shifted |

## 9. Versions (verified 2026-12-14)

| Component | Pin | Evidence |
|---|---|---|
| Python | 3.12 in CI and dashboard; 3.11–3.14 accepted in Colab | All three dependency files resolve for 3.11, 3.12, 3.13 and 3.14 (uv, manylinux x86_64) |
| Java | 17 (Temurin in CI, OpenJDK 17 via apt in Colab) | Spark 4.2.x supports Java 17/21/25 |
| PySpark | 4.2.1 | Requires Python ≥ 3.10; tests pass on Python 3.12 + Java 17 |
| pandas | 2.3.3 | PySpark 4.2 documentation requires ≥ 2.2.0 and < 3.0.0. PySpark's package metadata does **not** enforce the upper bound, so the pin prevents pandas 3.x |
| pyarrow | 22.0.0 | PySpark 4.2 requires ≥ 18 |
| numpy | 2.3.5 | PySpark MLlib requires ≥ 1.22; wheels for 3.11–3.14 |
| PyYAML | 6.0.3 | Configuration loading |
| mlflow-skinny | 3.18.1 | Client only. DagsHub announced MLflow 3.x support (client ≥ 3.1). The project only uses core tracking calls (params, metrics, artifacts); `--write-test` verifies this exact client against your repository |
| dvc / dvc-s3 | 3.67.1 / 3.3.0 | DagsHub's current docs configure storage as an S3-compatible remote |
| streamlit / plotly | 1.68.0 / 7.2.0 | Dashboard only |
| pytest / ruff / nbstripout | 9.2.0 / 0.17.7 / 0.9.2 | Development and CI |
| GitHub Actions | checkout@v7, setup-python@v7, setup-java@v6 | Latest major tags at time of writing |

Spark 4 enables ANSI SQL mode by default: `to_timestamp` raises on malformed input. The project uses
`try_to_timestamp` so malformed values become null and are counted (tested).

## 10. Free-tier facts relied upon (verified 2026-12-14; may change)

| Service | Fact | Design response |
|---|---|---|
| Colab Free | Limits are not published and vary; sessions run at most ~12 h (not guaranteed); idle runtimes are disconnected; VM disk is wiped | Short, restartable stages; save outputs at the end of each stage; bounded replay runs |
| DagsHub Individual | Private repos for non-commercial use, up to 2 collaborators, **100 tracked experiment runs in private repos**; plan page lists 20 GB (bullets) and 200 GB (table) of storage | Plan for 20 GB; log each hyperparameter search as one run with a results table, or make the repo public before heavy experimentation |
| Streamlit Community Cloud | Apps sleep after 12 h without traffic; published resource limits (Feb 2024) ~690 MB–2.7 GB memory; limits may change without notice | Small bundle loaded once with caching; open the app before a demo |
| GitHub Actions | Standard runners free for public repos; private repos on GitHub Free have a monthly included allowance | Keep the Actions budget at $0 so overage blocks instead of billing |
| Google Drive | 15 GB shared with Gmail/Photos | Backup only |

## 11. Security and credentials

* Credentials: `DAGSHUB_USER`, `DAGSHUB_TOKEN` (and `GITHUB_TOKEN` only while the repo is private) live in **Colab Secrets**.
* The bootstrap sets MLflow credentials as environment variables of the notebook process and writes DVC credentials only to `.dvc/config.local`, which is Git-ignored (DVC 3.67's own `.dvc/.gitignore` does not list it, so the root `.gitignore` does). The bootstrap refuses to write it if Git would not ignore it.
* Tokens are redacted from all error messages; the GitHub token is passed as a one-off HTTP header, never stored in `.git/config`.
* Notebooks are committed without outputs (`nbstripout --verify` in CI).
* DVC usage telemetry is disabled (`core.analytics = false`, `DVC_NO_ANALYTICS=1`).
* Before making the repository public: rotate the DagsHub token, check experiment visibility on DagsHub, and review Git history for secrets.

## 12. Limitations

**Technical**

* Colab availability is best-effort; a run can be interrupted. Mitigated by restartable stages.
* The public dashboard shows **recorded** streaming output, not a live stream.
* Spark runs in local mode on one VM. At this data size it is slower than pandas; the justification is architectural (one engine for batch, ML and streaming; shared feature code; scalable design), not performance.
* DagsHub's MLflow server version is not published; client/server compatibility is checked empirically.

**Methodological**

* Traffic **volume** is not congestion: on the flow–density curve, flow falls under heavy congestion, so low volume can mean an empty or a jammed road. Labels are a documented proxy.
* One sensor location: no spatial generalisation.
* Hourly granularity: congestion forms within minutes.
* Replay latency measures processing time only, not real sensing delays.

**Demonstrated here vs required in production**

| Aspect | This project | Production system |
|---|---|---|
| Ingestion | Historical data replayed from files | Live sensor feed through a message broker |
| Compute | On-demand Colab VM, Spark local mode | Always-on, autoscaling cluster |
| Scheduling | Notebooks run by hand | Orchestrator with retries and alerting |
| Serving | Predictions in Parquet; recorded playback | Low-latency service with SLAs |
| Monitoring | Offline metrics | Drift and data-quality alerts, on-call |

## 13. Fallbacks (switch only if a service fails or tightens limits)

| If this fails | Use | Effort |
|---|---|---|
| Colab | Kaggle Notebooks (free CPU), or the laptop with WSL2 if it has ≥ 8 GB RAM | Same bootstrap logic, different paths |
| DagsHub storage | Another DVC remote | Configuration only |
| DagsHub MLflow | MLflow local file store tracked with DVC, viewed with `mlflow ui` | Configuration only |
| 100-run cap | Make the repo public earlier, or log searches as single runs | None |
| Streamlit Cloud | Hugging Face Spaces (free CPU) or a static Plotly HTML report on GitHub Pages | Dashboard code unchanged |
| Actions allowance | Make the repo public, or run pytest in Colab | None |

## 14. Decision log

| # | Decision | Reason |
|---|---|---|
| D1 | Cloud-first: Colab for Spark, GitHub Actions for tests, laptop for editing only | Hardware limits, €0 budget |
| D2 | DVC on DagsHub for data/models; MLflow on DagsHub for experiments | One free platform for both; DVC is the single authoritative copy of models |
| D3 | `mlflow-skinny` instead of `mlflow` | Only the tracking client is needed; far fewer dependencies |
| D4 | Dashboard bundle committed to Git (≤ 20 MiB, CI-checked) | No runtime dependency on DagsHub or secrets in the dashboard |
| D5 | `foreachBatch` + history buffer for streaming lags | Reuses batch feature code (no train/serve skew); simple to test |
| D6 | Spark session time zone fixed to UTC | Prevents shifting of naive local timestamps |
| D7 | `try_to_timestamp` instead of `to_timestamp` | ANSI mode is on by default in Spark 4; malformed values must be counted, not crash the job |
| D8 | `PYSPARK_PYTHON` set to the driver's interpreter | Prevents `PYTHON_VERSION_MISMATCH` inside virtual environments (found in Phase 1 testing) |
| D9 | t+1 prediction targets and last-observed weather | Avoids target leakage and use of unavailable future information |

## 15. Phase status

| Phase | Scope | Status |
|---|---|---|
| 1 | Repository skeleton, CI, Colab bootstrap, documentation | Implemented; awaiting validation in Colab and on GitHub |
| 2 | Dataset ingestion and data-quality analysis | Not started |
| 3 | Cleaning, features, Parquet, `dvc.yaml` | Not started |
| 4 | Baselines, forecasting, congestion labels and classifiers | Not started |
| 5 | Replay producer and Structured Streaming inference | Not started |
| 6 | Dashboard bundle and Streamlit app | Placeholder app only |
| 7 | End-to-end tests, leakage audit, latency | Not started |
| 8 | Technical report | Not started |
