"""Evidently workspace: local by default (view with `evidently ui`), or Evidently Cloud with `--cloud`.

The API key is read from the EVIDENTLY_API_KEY environment variable. It is never written into code or notebooks.
"""

from __future__ import annotations

import os
from pathlib import Path

from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import counter_panel, line_plot_panel, text_panel
from evidently.ui.workspace import CloudWorkspace, Workspace

from src import config


def get_workspace(cloud: bool = False, path: Path = config.WORKSPACE_DIR):
    if cloud:
        if not os.environ.get("EVIDENTLY_API_KEY"):
            raise RuntimeError(
                "--cloud needs an API key: export EVIDENTLY_API_KEY=... (see .env.example). "
                "Never paste the key into code or notebooks."
            )
        return CloudWorkspace(url=os.environ.get("EVIDENTLY_URL", "https://app.evidently.cloud"))
    path.mkdir(parents=True, exist_ok=True)
    return Workspace(str(path))


def fresh_project(ws, name: str = config.PROJECT_NAME, org_id: str | None = None):
    """Delete any project with this name, then create it again, so re-running the simulation doesn't stack old runs."""
    for p in ws.search_project(name, org_id=org_id):
        ws.delete_project(p.id)
    project = ws.create_project(
        name,
        description="Daily drift, data quality and performance checks for the breast cancer classifier.",
        org_id=org_id,
    )
    add_dashboard(project)
    return project


def _m(metric: str, legend: str, **labels: str) -> PanelMetric:
    return PanelMetric(metric=f"evidently:metric_v2:{metric}", legend=legend, metric_labels=labels)


def add_dashboard(project) -> None:
    d = project.dashboard
    d.add_panel(
        text_panel(
            title="Breast cancer classifier: production monitoring",
            description="Each point is one daily batch compared with the reference set.",
        )
    )
    d.add_panel(
        counter_panel(
            title="Patients scored",
            values=[_m("RowCount", "rows")],
            aggregation="sum",
            size="half",
        )
    )
    d.add_panel(
        counter_panel(
            title="Share of drifted features (latest batch)",
            values=[_m("DriftedColumnsCount", "share", value_type="share")],
            aggregation="last",
            size="half",
        )
    )
    d.add_panel(
        line_plot_panel(
            title="Share of drifted features",
            description=f"WARN above {config.MAX_DRIFTED_SHARE:.0%}",
            values=[_m("DriftedColumnsCount", "drifted share", value_type="share")],
            size="half",
        )
    )
    d.add_panel(
        line_plot_panel(
            title="Prediction drift (K-S p-value of P(malignant))",
            description=f"Drift when below {config.DRIFT_THRESHOLD}",
            values=[_m("ValueDrift", "p-value", column=config.PREDICTION_PROBA)],
            size="half",
        )
    )
    d.add_panel(
        line_plot_panel(
            title="Model quality (once labels arrive)",
            description=(
                f"ALERT if recall < {config.MIN_MALIGNANT_RECALL}, precision < {config.MIN_PRECISION}"
                f" or ROC AUC < {config.MIN_ROC_AUC}"
            ),
            values=[_m("Recall", "malignant recall"), _m("Precision", "precision"), _m("RocAuc", "ROC AUC")],
            size="half",
        )
    )
    d.add_panel(
        line_plot_panel(
            title="Rows with missing values",
            description=f"ALERT above {config.MAX_MISSING_SHARE:.0%}",
            values=[_m("DatasetMissingValueCount", "share of rows", value_type="share")],
            size="half",
        )
    )
    d.add_panel(
        line_plot_panel(
            title="Predicted vs actual malignant rate",
            values=[
                _m("MeanValue", "predicted", column=config.PREDICTION),
                _m("MeanValue", "actual", column=config.TARGET),
            ],
            size="half",
        )
    )
    d.add_panel(
        line_plot_panel(
            title="Size features: drift p-value",
            description="Size measurements (the ones a scanner recalibration would change)",
            values=[_m("ValueDrift", col, column=col) for col in ("mean radius", "mean area", "worst perimeter")],
            size="half",
        )
    )
