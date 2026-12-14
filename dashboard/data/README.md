# Dashboard data bundle

This folder is the only place where generated outputs are committed to Git.
It is written by the export stage (Phase 6) and checked in CI by
`scripts/check_dashboard_bundle.py`.

Allowed: small `.parquet` and `.json` files with aggregated data, predictions, metrics
and recorded streaming-replay results, plus a `manifest.json`.

Not allowed: the raw dataset, credentials, model files, Spark checkpoints or any
intermediate pipeline output. Limits: 20 MiB in total, 10 MiB per file.
