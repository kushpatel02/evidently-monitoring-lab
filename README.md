# Evidently AI Lab: Drift and Data Quality Monitoring for a Breast Cancer Classifier

A **model monitoring pipeline built with Evidently AI 0.7**. A breast-cancer classifier is "deployed," and each daily batch of production data is checked against a held-out **reference set**. The checks cover **data drift**, **prediction drift**, **data quality** and, once labels arrive, **model performance**. Explicit Evidently **tests** and a policy turn each report into a status of `OK`, `WARN` or `ALERT`. Twenty simulated days go into an Evidently **workspace** with a dashboard defined in code, and a **GitHub Actions** job runs the check every day.

Built for the MLOps course (Dr. Ramin Mohammadi, Northeastern University), based on the course's [Data Monitoring with Evidently AI lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/Data_Monitoring/Evidently_AI).

---

## Table of Contents
- [Changes from the Original Lab](#changes-from-the-original-lab)
- [How It Works](#how-it-works)
- [Production Scenarios](#production-scenarios)
- [Monitoring Policy](#monitoring-policy)
- [Results](#results)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [Running the Lab](#running-the-lab)
- [Viewing the Dashboard](#viewing-the-dashboard)
- [Evidently Cloud (optional)](#evidently-cloud-optional)
- [GitHub Actions](#github-actions)
- [Testing](#testing)
- [Design Notes](#design-notes)
- [Cleanup](#cleanup)
- [Troubleshooting](#troubleshooting)
- [Screenshots](#screenshots)

---

## Changes from the Original Lab

The original lab is one notebook. It splits the Adult census data by `education` category into "reference" and "production," runs a single `Report([DataDriftPreset()])`, and shows the result as `<Snapshot object>`. It also creates an Evidently Cloud workspace with a **hardcoded API token**, which it never uses. This version turns that into a **monitoring system for a deployed model**:

| # | Area | Original lab | This version | What it does |
|---|---|---|---|---|
| 1 | **Secrets** | Evidently Cloud API token pasted into the notebook (and committed to a public repo) | Key read from `EVIDENTLY_API_KEY`, `.env.example` template, plus a test (`test_no_secrets.py`) that fails if a token appears in the repo | Credentials never live in code. A committed key has to be treated as leaked and revoked. |
| 2 | **Workspace** | `CloudWorkspace(...)` created, then never used | Local `Workspace` by default (`evidently ui`), Evidently Cloud with `--cloud`. Every snapshot is added with its date | You can see results over time, and you don't need an account. |
| 3 | **Dataset** | Adult census via `fetch_openml` (needs network) | Wisconsin Breast Cancer, bundled with scikit-learn | Matches the earlier course labs and runs offline (CI included). |
| 4 | **Reference vs. production** | Split by `education` value, so the two sides have **no categories in common** and the `education` column drifts by construction | Stratified **train / reference / production pool** (50/25/25). The reference is never used for training | Drift and performance are measured the way they are in production. |
| 5 | **What is monitored** | Input data only | A trained model (`SimpleImputer` → `StandardScaler` → Random Forest). Its `prediction` and `prediction_proba` are monitored too | Shows the effect of drift on the model, not just on the data. |
| 6 | **Production data** | One fixed split | **4 scenarios** (healthy, scanner recalibration, referral change, pipeline bug), each with a `severity` from 0 to 1, and a **20-day timeline** | Each scenario stands for a real way models fail. |
| 7 | **Column mapping** | Numerical/categorical lists only | `DataDefinition` with `BinaryClassification` (target, labels, probabilities, `pos_label=1` = malignant) | Turns on Evidently's classification metrics (recall, precision, ROC AUC, …). |
| 8 | **Report contents** | `DataDriftPreset` (`DataSummaryPreset` imported but unused) | `DataDriftPreset` + `DataSummaryPreset` + `ClassificationPreset` + explicit check metrics | One HTML report shows drift, data quality and model quality together. |
| 9 | **Tests / gate** | None | **37 explicit tests**: critical (row count, missing values, 30 range checks, recall, precision, ROC AUC) or warning (drift share, prediction drift). Combined into `OK` / `WARN` / `ALERT` | Turns a report into a decision you can automate. The CLI exits with code 1 on `ALERT`. |
| 10 | **Before labels arrive** | — | `--no-labels` mode (34 tests). Prediction drift serves as the **label-free early warning** | Biopsy results come days later, so monitoring can't wait for them. |
| 11 | **Outputs** | Nothing saved | Per batch: `report.html`, `snapshot.json`, `result.json`; for the timeline: `summary.csv` | Results can be shared, compared and reloaded. |
| 12 | **Dashboard** | None | 9 panels defined in code (drift share, prediction drift, recall/precision/AUC, missing values, malignant rate, size features). The project is rebuilt on every run, so runs never pile up | The dashboard is reproducible and kept in version control. |
| 13 | **Versions** | `# !pip install evidently==0.7.0`; fails to import with **pandas 3** | `requirements.txt` with `evidently==0.7.23` and `pandas<3` (with the reason noted). Works around a `DataSummaryPreset(include_tests=False)` crash | Installs cleanly and keeps working. |
| 14 | **Code structure** | Notebook cells | `src/` package (data, model, scenarios, monitor, workspace, CLI), plus a walkthrough notebook that calls it | The same code runs from the notebook, the CLI, the tests and CI. |
| 15 | **Automation** | Manual | **GitHub Actions**: lint and tests on Python 3.11, 3.12 and 3.13; daily monitoring job at 07:00 UTC; manual runs with a chosen scenario; job summary table; reports uploaded as an artifact | Monitoring runs on a schedule, and a failed check shows up as a red job. |
| 16 | **Tests** | None | **41 pytest tests**: splits, scenarios, model, real Evidently runs for every scenario, status policy, CLI exit codes, workspace, secrets | Everything runs offline in ~30 s. |

---

## How It Works

```
              load_breast_cancer (569 rows, diagnosis 1 = malignant)
                                │  stratified split
          ┌─────────────────────┼─────────────────────────┐
          ▼                     ▼                         ▼
      train (284)         reference (142)          production pool (143)
          │                     │                         │  scenario(severity)
          ▼                     │                         ▼
   imputer → scaler → RF ──► score ──────────────► score daily batch (100 rows)
                                │                         │
                                └──────────┬──────────────┘
                                           ▼
                Evidently Report(current = batch, reference = reference set)
             checks with tests  +  DataDrift / DataSummary / Classification presets
                                           │
              ┌────────────────────────────┼───────────────────────────────┐
              ▼                            ▼                               ▼
   policy → OK / WARN / ALERT     reports/<batch>/report.html       workspace (dashboard)
   (exit code 1 on ALERT)         snapshot.json, result.json        `evidently ui`
```

---

## Production Scenarios

| Scenario | Real-world cause | What changes in the batch | What it teaches |
|---|---|---|---|
| `baseline` | Healthy traffic | Nothing | Healthy batches must **not** raise alerts |
| `scanner_recalibration` | New imaging device | Radius/perimeter × *k*, area × *k²* (up to *k* = 1.25) | Covariate drift. The model sends more benign cases to biopsy (precision drops) while recall stays at 1.0 |
| `population_shift` | Referral pattern changes | Malignant share 37% → 65%, each class unchanged | **Drift ≠ degradation**: many features drift, yet the model is still accurate |
| `data_quality` | Upstream join bug + legacy system writes `-1` for null | Up to 15% NaNs in 3 columns, 20% `-1` in `mean concavity` | The model's imputer hides the problem. Only data quality tests catch it |

The 20-day timeline: 4 healthy days → scanner drift rising over 5 days → 3 healthy days (device fixed) → 3 days of referral shift → 2 healthy days → pipeline bug getting worse over 3 days.

---

## Monitoring Policy

Defined in [`src/config.py`](src/config.py) and [`src/monitor.py`](src/monitor.py):

| Check | Evidently metric + test | Level |
|---|---|---|
| Batch volume | `RowCount ≥ 50` | 🚨 critical |
| Rows with missing values | `DatasetMissingValueCount` share `≤ 2%` | 🚨 critical |
| Valid ranges | `MinValue ≥ 0` for all 30 measurements | 🚨 critical |
| Malignant recall | `Recall ≥ 0.85` | 🚨 critical |
| Precision | `Precision ≥ 0.80` | 🚨 critical |
| Ranking quality | `RocAuc ≥ 0.95` | 🚨 critical |
| Feature drift | `DriftedColumnsCount` share `≤ 25%` | ⚠️ warning |
| Prediction drift | `ValueDrift(prediction_proba, method="ks")` p-value `≥ 0.05` | ⚠️ warning |

Any failed critical test → `ALERT`. Only failed warnings → `WARN`. Otherwise `OK`. The model uses a **0.4** decision threshold, because a missed cancer costs more than a false alarm.

---

## Results

`python -m src.run_monitoring simulate` (seed 42):

| Days | Scenario | Status | Why |
|---|---|---|---|
| 1–4 | baseline | ✅ OK ×4 | ≤10% columns drifted, recall 0.89–0.95, precision ≥ 0.97 |
| 5 | scanner (sev 0.2) | ✅ OK | Too small to detect yet |
| 6–7 | scanner (sev 0.4–0.6) | ⚠️ WARN | 27% of features drifted, precision drifting down (0.86) |
| 8–9 | scanner (sev 0.8–1.0) | 🚨 ALERT | Prediction drift p < 0.001, **precision 0.78 → 0.73** |
| 10–12 | baseline | ✅ OK ×3 | Back to normal |
| 13–15 | population shift | ⚠️ WARN ×3 | 33–63% of features drifted, **recall and precision still ≥ 0.91** |
| 16–17 | baseline | ✅ OK ×2 | |
| 18–20 | data quality | 🚨 ALERT ×3 | 22% → 48% of rows have gaps, `mean concavity` < 0. Drift only 7–13% |

**10 OK / 5 WARN / 5 ALERT.** Every healthy day passes, and every injected problem is caught. The drift warning comes up to **two days before** precision fails, and the data quality bug is caught even though the drift checks barely react.

---

## Project Structure

```
evidently-monitoring-lab/
├── .github/workflows/monitoring.yml   # tests (3.11/3.12/3.13) + daily monitoring job
├── notebooks/Lab1_drift_monitoring.ipynb   # walkthrough (executed, outputs included)
├── src/
│   ├── config.py          # paths, split sizes, policy thresholds
│   ├── data.py            # load + stratified split + batch sampling
│   ├── model.py           # train / save / score (imputer + scaler + RF)
│   ├── scenarios.py       # 4 production scenarios + 20-day timeline
│   ├── monitor.py         # Evidently report, tests, OK/WARN/ALERT policy, outputs
│   ├── workspace.py       # local / cloud workspace + dashboard panels
│   └── run_monitoring.py  # CLI: prepare | check | simulate
├── tests/                 # 41 pytest tests
├── assets/                # screenshots
├── requirements.txt       # runtime (pinned evidently, pandas<3)
├── requirements-dev.txt   # + pytest, ruff, jupyter, matplotlib
├── .env.example           # EVIDENTLY_API_KEY placeholder (cloud only)
└── ruff.toml, pytest.ini, LICENSE

Generated (git-ignored): artifacts/  reports/  workspace/
```

---

## Prerequisites

- Python **3.11–3.13**
- ~1 GB disk for the virtual environment. Each HTML report is ~5 MB, so the 20-day run writes ~130 MB to `reports/` and `workspace/`.
- Optional: an [Evidently Cloud](https://app.evidently.cloud) account for `--cloud`

---

## Setup

```bash
cd evidently-monitoring-lab
```

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements-dev.txt
```

---

## Running the Lab

**1. Train the model and save the reference data** (also runs automatically if missing):

```bash
python -m src.run_monitoring prepare
```

**2. Check a single batch.** It writes `reports/<scenario>_sev<n>/report.html` and exits with code 1 on `ALERT`:

```bash
python -m src.run_monitoring check --scenario data_quality
```

Other options: `--scenario {baseline,scanner_recalibration,population_shift,data_quality}`, `--severity 0.5`, `--no-labels`, `--fail-on warn`.

**3. Run the 20-day timeline.** It fills the workspace and writes `reports/summary.csv`:

```bash
python -m src.run_monitoring simulate
```

**4. Or work through the notebook:**

```bash
jupyter notebook notebooks/Lab1_drift_monitoring.ipynb
```

---

## Viewing the Dashboard

```bash
evidently ui --workspace workspace --port 8000
```

Open http://localhost:8000 → **Breast Cancer Classifier - Production Monitoring**. The **Dashboard** tab shows the trends. The **Reports** tab lists the 20 daily snapshots with tags; click **View** to open one.

---

## Evidently Cloud (optional)

```bash
export EVIDENTLY_API_KEY="<your key from app.evidently.cloud>"
```

```bash
python -m src.run_monitoring simulate --cloud --org-id <your-org-id>
```

The key is only read from the environment. Never paste it into the notebook or commit it. `tests/test_no_secrets.py` fails the build if a token shows up in the repo.

---

## GitHub Actions

[`.github/workflows/monitoring.yml`](.github/workflows/monitoring.yml):

- **`test`** runs on every push and PR, with Python 3.11, 3.12 and 3.13: `ruff check`, `ruff format --check`, `pytest`.
- **`monitor`** runs on pushes to `main`, **daily at 07:00 UTC**, and manually. It runs `check` on one batch and writes a metrics table to the job summary. It uploads `reports/` (HTML + JSON) as an artifact. The job **fails on `ALERT`**, which is what makes it a gate.
- To try a problem: **Actions → Tests + scheduled drift monitoring → Run workflow**, then choose e.g. `data_quality`. The job turns red, and the summary lists the failed tests.

No secrets are needed: everything runs on the local workspace.

---

## Testing

```bash
pytest -v
```

```bash
ruff check . && ruff format --check .
```

| File | What it covers |
|---|---|
| `test_data_and_model.py` | Split sizes, no overlap, stratification, no duplicate rows, imputer handles NaN, decision threshold, reference metrics pass the policy |
| `test_scenarios.py` | Each scenario does exactly what it claims (e.g. lengths × k, areas × k²), severity 0 = healthy, timeline is valid |
| `test_monitor.py` | **Real Evidently runs**: baseline → OK, scanner → ALERT on precision, population shift → WARN only, data quality → ALERT; no-labels mode; saved files; status policy table |
| `test_cli.py` | Exit codes (`--fail-on`), bad input, simulate fills a workspace with no duplicate project, `--cloud` refuses to run without a key |
| `test_no_secrets.py` | No hardcoded Evidently tokens anywhere in the repo |

---

## Design Notes

- **Sampling without replacement.** The first version bootstrapped batches (sampled with replacement) from the 143-row pool. Healthy days then showed **up to 57% of features "drifted"**. Duplicated rows break the i.i.d. assumption of the K-S test, and the shared quirks of the small pool are amplified across correlated features. A random subset of an i.i.d. sample is itself i.i.d., so sampling **without** replacement brings false alarms back to the nominal ~5% per column (healthy batches now max out at 17%, below the 25% limit).
- **Thresholds and batch size.** A batch has only ~37 malignant cases, so one missed cancer moves recall by ~3 points. The recall limit (0.85) leaves room for that noise (healthy batches never drop below 0.88). A real system would use larger windows.
- **Why prediction drift is a warning, not an alert.** In the population shift it fires even though the model is fine. Drift says "look at this." Labels say whether the model is actually broken.
- **`include_tests=False` at the Report level.** This removes Evidently's automatic tests, so only the explicit policy decides the status. (It also avoids a `KeyError` that `DataSummaryPreset(include_tests=False)` raises on binary columns in 0.7.23.)

---

## Cleanup

```bash
rm -rf artifacts reports workspace
```

```bash
deactivate && rm -rf .venv
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ImportError: cannot import name 'infer_dtype_from_object'` | You have pandas 3. Run `pip install "pandas<3"` (pinned in `requirements.txt`) |
| `KeyError` inside `DataSummaryPreset` | Don't pass `include_tests=False` to the preset in evidently 0.7.23. Set it on the `Report` instead |
| Dashboard is empty | Run `simulate` first. Make sure `evidently ui --workspace` points to the same `workspace/` folder |
| Port 8000 already in use | `evidently ui --workspace workspace --port 8001` |
| `--cloud needs an API key` | `export EVIDENTLY_API_KEY=...` (see `.env.example`) |
| `check` exits with code 1 | That's the gate working: the batch is `ALERT`. Open the `report.html` path it prints |
| Lots of `RuntimeWarning`s | They come from scipy on small batches and are harmless. The CLI hides them |

---

## Screenshots

_To be added: put the images in `assets/`._

**Evidently dashboard: 20 days of monitoring**
<!-- ![Dashboard](assets/dashboard.png) -->

**Report: data drift for the scanner recalibration**
<!-- ![Drift report](assets/drift_report.png) -->

**Report: failed tests for the data quality bug**
<!-- ![Tests](assets/tests_failed.png) -->

**CLI: 20-day simulation output**
<!-- ![CLI](assets/cli_simulate.png) -->

**GitHub Actions: monitoring job summary**
<!-- ![Actions](assets/actions_summary.png) -->

**Unit tests passing**
<!-- ![pytest](assets/pytest.png) -->
