"""Command-line entry point.

python -m src.run_monitoring prepare                     # train the model, save the reference data
python -m src.run_monitoring check --scenario baseline   # check one batch; exit code 1 on ALERT
python -m src.run_monitoring simulate                    # 20 daily batches -> reports/ + dashboard
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src import config
from src.data import load_data, split_data
from src.model import add_predictions, load_artifacts, prepare_artifacts
from src.monitor import STATUS_ALERT, STATUS_OK, STATUS_WARN, BatchResult, run_batch, save_outputs
from src.scenarios import SCENARIOS, TIMELINE, make_batch

warnings.filterwarnings("ignore")  # Evidently/scipy emit noisy runtime warnings on small batches

ICON = {STATUS_OK: "✅", STATUS_WARN: "⚠️ ", STATUS_ALERT: "🚨"}


def _rel(path: Path) -> str:
    """Show paths relative to the project root, so logs and notebooks don't contain home folders."""
    try:
        return str(path.resolve().relative_to(config.ROOT))
    except ValueError:
        return str(path)


def ensure_artifacts(artifacts: Path, retrain: bool = False):
    if retrain or not (artifacts / "model.joblib").exists():
        print(f"Training model and saving reference data to {_rel(artifacts)}/ ...")
        prepare_artifacts(split_data(load_data()), artifacts)
    return load_artifacts(artifacts)


def print_result(r: BatchResult) -> None:
    perf = (
        ""
        if r.malignant_recall is None
        else (f"  recall={r.malignant_recall:.2f}  precision={r.precision:.2f}  auc={r.roc_auc:.3f}")
    )
    print(
        f"{ICON[r.status]} {r.status:<5} {r.batch_name:<34} drifted={r.drifted_share:>5.0%}  "
        f"pred-drift p={r.prediction_drift_score:<8.3g} missing={r.missing_share:>4.0%}{perf}"
    )
    for f in r.failed:
        level = "CRITICAL" if f.critical else "warning"
        print(f"      - [{level}] {f.name}")


def exit_code(statuses: list[str], fail_on: str) -> int:
    failing = {STATUS_ALERT} if fail_on == "alert" else {STATUS_ALERT, STATUS_WARN}
    return 1 if any(s in failing for s in statuses) else 0


def cmd_prepare(args) -> int:
    ensure_artifacts(args.artifacts, retrain=True)
    print((args.artifacts / "reference_metrics.json").read_text())
    return 0


def cmd_check(args) -> int:
    model, reference, pool = ensure_artifacts(args.artifacts)
    rng = np.random.default_rng(args.seed)
    batch = add_predictions(model, make_batch(args.scenario, pool, rng, args.severity))
    name = f"{args.scenario}_sev{args.severity:g}"
    snapshot, result = run_batch(batch, reference, name, with_labels=not args.no_labels)
    out = save_outputs(snapshot, result, args.reports / name)
    print_result(result)
    print(f"\nReport: {_rel(out / 'report.html')}")
    return exit_code([result.status], args.fail_on)


def cmd_simulate(args) -> int:
    from src.workspace import fresh_project, get_workspace

    model, reference, pool = ensure_artifacts(args.artifacts)
    ws = get_workspace(cloud=args.cloud, path=args.workspace)
    project = fresh_project(ws, org_id=args.org_id)
    rng = np.random.default_rng(args.seed)
    start = datetime.now().replace(hour=6, minute=0, second=0, microsecond=0) - timedelta(days=len(TIMELINE) - 1)

    rows = []
    for day, (scenario, severity) in enumerate(TIMELINE, start=1):
        batch = add_predictions(model, make_batch(scenario, pool, rng, severity))
        name = f"day_{day:02d}_{scenario}"
        snapshot, result = run_batch(
            batch, reference, name, timestamp=start + timedelta(days=day - 1), tags=[scenario, f"severity={severity}"]
        )
        save_outputs(snapshot, result, args.reports / name)
        ws.add_run(project.id, snapshot, include_data=False)
        print_result(result)
        rows.append(
            {"day": day, "scenario": scenario, "severity": severity, **result.to_dict(), "failed": len(result.failed)}
        )

    args.reports.mkdir(parents=True, exist_ok=True)
    with open(args.reports / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    counts = {s: sum(r["status"] == s for r in rows) for s in (STATUS_OK, STATUS_WARN, STATUS_ALERT)}
    print(f"\n{len(rows)} batches: {counts}. Reports + summary.csv in {_rel(args.reports)}/")
    if args.cloud:
        print("Uploaded to Evidently Cloud - open https://app.evidently.cloud to see the dashboard.")
    else:
        print(
            f"Dashboard: evidently ui --workspace {_rel(args.workspace)} --port 8000   (then open http://localhost:8000)"
        )
    return 0  # the simulation is a demo; it always succeeds even though some days alert


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evidently drift monitoring for the breast cancer classifier")
    p.add_argument("--artifacts", type=Path, default=config.ARTIFACTS_DIR)
    p.add_argument("--reports", type=Path, default=config.REPORTS_DIR)
    p.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="train the model and save reference data").set_defaults(fn=cmd_prepare)

    c = sub.add_parser("check", help="monitor one production batch")
    c.add_argument("--scenario", choices=list(SCENARIOS), default="baseline")
    c.add_argument("--severity", type=float, default=1.0, help="0 = no effect, 1 = full effect")
    c.add_argument("--no-labels", action="store_true", help="labels not available yet: skip performance checks")
    c.add_argument("--fail-on", choices=["alert", "warn"], default="alert")
    c.set_defaults(fn=cmd_check)

    s = sub.add_parser("simulate", help="run the 20-day timeline into an Evidently workspace")
    s.add_argument("--workspace", type=Path, default=config.WORKSPACE_DIR)
    s.add_argument("--cloud", action="store_true", help="send to Evidently Cloud (needs EVIDENTLY_API_KEY)")
    s.add_argument("--org-id", default=None, help="Evidently Cloud organization id (cloud only)")
    s.set_defaults(fn=cmd_simulate)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "check" and not 0 <= args.severity <= 1:
        print("--severity must be between 0 and 1", file=sys.stderr)
        return 2
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
