"""Build the Evidently monitoring report for one production batch and turn its test results into OK / WARN / ALERT."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.core.report import Snapshot
from evidently.metrics import (
    DatasetMissingValueCount,
    DriftedColumnsCount,
    MeanValue,
    MinValue,
    Precision,
    Recall,
    RocAuc,
    RowCount,
    ValueDrift,
)
from evidently.presets import ClassificationPreset, DataDriftPreset, DataSummaryPreset
from evidently.tests import gte, lte

from src import config
from src.data import feature_names

STATUS_OK, STATUS_WARN, STATUS_ALERT = "OK", "WARN", "ALERT"
_RANK = {STATUS_OK: 0, STATUS_WARN: 1, STATUS_ALERT: 2}


def data_definition(with_labels: bool = True) -> DataDefinition:
    """Tell Evidently what each column is, instead of letting it guess."""
    classification = None
    if with_labels:  # Evidently's classification metrics need the true label
        classification = [
            BinaryClassification(
                target=config.TARGET,
                prediction_labels=config.PREDICTION,
                prediction_probas=config.PREDICTION_PROBA,
                pos_label=1,
            )
        ]
    return DataDefinition(
        numerical_columns=feature_names() + [config.PREDICTION_PROBA],
        categorical_columns=[config.PREDICTION] + ([config.TARGET] if with_labels else []),
        classification=classification,
    )


def to_dataset(df: pd.DataFrame, with_labels: bool = True) -> Dataset:
    cols = feature_names() + [config.PREDICTION, config.PREDICTION_PROBA] + ([config.TARGET] if with_labels else [])
    return Dataset.from_pandas(df[cols], data_definition=data_definition(with_labels))


def build_report(with_labels: bool = True) -> Report:
    """Monitoring checks with explicit pass/fail tests, followed by the exploratory presets.

    Each check is critical (status ALERT) or a warning (status WARN). The report is built with
    `include_tests=False`, which turns off Evidently's automatic tests, so only the explicit tests below
    (our policy) decide the status. The presets add the charts and tables a person needs to investigate.
    """
    features = feature_names()
    checks = [
        # Data quality: these break things, so they're critical
        RowCount(tests=[gte(config.BATCH_SIZE // 2)]),
        DatasetMissingValueCount(share_tests=[lte(config.MAX_MISSING_SHARE)]),
        *[MinValue(column=c, tests=[gte(0)]) for c in features],  # all 30 measurements are non-negative
        # Drift is a warning: it means "look at this", not "the model is broken"
        DriftedColumnsCount(
            columns=features,
            share_tests=[lte(config.MAX_DRIFTED_SHARE, is_critical=False)],
        ),
        # Prediction drift: K-S p-value of P(malignant) vs reference; below 0.05 means "drifted"
        ValueDrift(
            column=config.PREDICTION_PROBA,
            method="ks",
            tests=[gte(config.DRIFT_THRESHOLD, is_critical=False)],
        ),
    ]
    # Tracked for the dashboard (no tests): predicted vs actual malignant rate
    checks.append(MeanValue(column=config.PREDICTION))
    if with_labels:  # labels usually arrive later (biopsy results); check performance when they do
        checks += [
            Recall(tests=[gte(config.MIN_MALIGNANT_RECALL)]),
            Precision(tests=[gte(config.MIN_PRECISION)]),
            RocAuc(tests=[gte(config.MIN_ROC_AUC)]),
            MeanValue(column=config.TARGET),
        ]
    # Note: DataSummaryPreset(include_tests=False) crashes in evidently 0.7.23 (KeyError on binary
    # columns), so tests are switched off at the Report level instead.
    presets = [DataDriftPreset(columns=features), DataSummaryPreset()]
    if with_labels:
        presets.append(ClassificationPreset())
    return Report(checks + presets, include_tests=False)


@dataclass
class TestOutcome:
    name: str
    status: str  # SUCCESS / FAIL / WARNING / ERROR, as Evidently reports it
    critical: bool
    description: str


@dataclass
class BatchResult:
    batch_name: str
    status: str
    n_rows: int
    drifted_share: float
    prediction_drift_score: float
    missing_share: float
    malignant_recall: float | None
    precision: float | None
    roc_auc: float | None
    failed: list[TestOutcome] = field(default_factory=list)
    n_tests: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _metric_value(snapshot_dict: dict, metric_type: str, column: str | None = None):
    for m in snapshot_dict["metrics"]:
        cfg = m["config"]
        if cfg["type"] == f"evidently:metric_v2:{metric_type}" and (column is None or cfg.get("column") == column):
            return m["value"]
    return None


def _is_critical(test: dict) -> bool:
    return bool((test.get("test_config") or {}).get("is_critical", True))


def _status(test: dict) -> str:
    s = test["status"]
    return getattr(s, "value", s)


def evaluate(snapshot: Snapshot, batch_name: str) -> BatchResult:
    """Turn the snapshot's test results into one batch status, following the policy above."""
    d = snapshot.dict()
    failed: list[TestOutcome] = []
    status = STATUS_OK
    for t in d["tests"]:
        st = _status(t)
        if st == "SUCCESS":
            continue
        critical = _is_critical(t) and st in ("FAIL", "ERROR")
        failed.append(TestOutcome(t["name"], st, critical, t["description"]))
        level = STATUS_ALERT if critical else STATUS_WARN
        status = max(status, level, key=_RANK.__getitem__)

    drifted = _metric_value(d, "DriftedColumnsCount") or {}
    missing = _metric_value(d, "DatasetMissingValueCount") or {}
    recall = _metric_value(d, "Recall")
    precision = _metric_value(d, "Precision")
    roc_auc = _metric_value(d, "RocAuc")
    return BatchResult(
        batch_name=batch_name,
        status=status,
        n_rows=int(_metric_value(d, "RowCount") or 0),
        drifted_share=round(float(drifted.get("share", 0.0)), 4),
        prediction_drift_score=round(float(_metric_value(d, "ValueDrift", config.PREDICTION_PROBA) or 0.0), 6),
        missing_share=round(float(missing.get("share", 0.0)), 4),
        malignant_recall=None if recall is None else round(float(recall), 4),
        precision=None if precision is None else round(float(precision), 4),
        roc_auc=None if roc_auc is None else round(float(roc_auc), 4),
        failed=failed,
        n_tests=len(d["tests"]),
    )


def run_batch(
    batch: pd.DataFrame,
    reference: pd.DataFrame,
    batch_name: str,
    with_labels: bool = True,
    timestamp: datetime | None = None,
    tags: list[str] | None = None,
) -> tuple[Snapshot, BatchResult]:
    report = build_report(with_labels)
    snapshot = report.run(
        to_dataset(batch, with_labels),
        to_dataset(reference, with_labels),
        timestamp=timestamp,
        tags=tags or [],
        metadata={"batch": batch_name},
        name=batch_name,
    )
    return snapshot, evaluate(snapshot, batch_name)


def save_outputs(snapshot: Snapshot, result: BatchResult, out_dir: Path) -> Path:
    """Write report.html (for people), snapshot.json (for tools) and result.json (the status)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_dir / "report.html"))
    snapshot.save_json(str(out_dir / "snapshot.json"))
    (out_dir / "result.json").write_text(json.dumps(result.to_dict(), indent=2))
    return out_dir
