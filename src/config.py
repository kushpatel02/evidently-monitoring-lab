"""Central settings: paths, split sizes and the monitoring policy thresholds."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"  # trained model + reference/production data
REPORTS_DIR = ROOT / "reports"  # HTML + JSON reports, one folder per batch
WORKSPACE_DIR = ROOT / "workspace"  # local Evidently UI workspace

RANDOM_STATE = 42

# 569 rows → train 50% / reference 25% / production pool 25%.
# The reference set is never used for training, so its metrics are honest.
TRAIN_SHARE = 0.50
REFERENCE_SHARE = 0.25

BATCH_SIZE = 100  # rows per simulated production batch ("one day"), drawn from the 143-row pool

TARGET = "diagnosis"  # 1 = malignant, 0 = benign (sklearn's labels are inverted)
PREDICTION = "prediction"
PREDICTION_PROBA = "prediction_proba"  # P(malignant)

# Features grouped by what a scanner recalibration would affect.
LENGTH_FEATURES = [col for n in ("radius", "perimeter") for col in (f"mean {n}", f"{n} error", f"worst {n}")]
AREA_FEATURES = ["mean area", "area error", "worst area"]  # scale with length squared

PROJECT_NAME = "Breast Cancer Classifier - Production Monitoring"

# ---- Monitoring policy ---------------------------------------------------
# CRITICAL tests -> batch status ALERT (exit code 1).
# WARNING tests  -> batch status WARN (exit code 0 unless --fail-on warn).
DECISION_THRESHOLD = 0.4  # P(malignant) cut-off; below 0.5 on purpose: a missed cancer costs more than a false alarm
MAX_MISSING_SHARE = 0.02  # critical: share of rows with at least one empty value
# Critical. A batch has only ~37 malignant cases, so one missed case moves recall by ~3 points;
# the limits leave room for that noise (healthy batches: recall >= 0.88, precision >= 0.91).
MIN_MALIGNANT_RECALL = 0.85
MIN_PRECISION = 0.80  # critical: below this, too many benign patients are sent to biopsy
MIN_ROC_AUC = 0.95  # critical
MAX_DRIFTED_SHARE = 0.25  # warning: share of the 30 feature columns that drifted
DRIFT_THRESHOLD = 0.05  # per-column p-value / distance threshold (Evidently default)
