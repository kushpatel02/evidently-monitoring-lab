import pytest

from src import run_monitoring
from src.run_monitoring import exit_code, main


def _args(artifacts_dir, tmp_path):
    return ["--artifacts", str(artifacts_dir), "--reports", str(tmp_path / "reports")]


@pytest.mark.parametrize(
    "statuses, fail_on, code",
    [(["OK"], "alert", 0), (["WARN"], "alert", 0), (["WARN"], "warn", 1), (["OK", "ALERT"], "alert", 1)],
)
def test_exit_code(statuses, fail_on, code):
    assert exit_code(statuses, fail_on) == code


def test_check_healthy_batch_exits_0(artifacts_dir, tmp_path):
    assert main(_args(artifacts_dir, tmp_path) + ["check", "--scenario", "baseline"]) == 0
    assert (tmp_path / "reports" / "baseline_sev1" / "report.html").exists()


def test_check_data_quality_exits_1(artifacts_dir, tmp_path):
    assert main(_args(artifacts_dir, tmp_path) + ["check", "--scenario", "data_quality"]) == 1


def test_fail_on_warn_turns_drift_into_failure(artifacts_dir, tmp_path):
    base = _args(artifacts_dir, tmp_path) + ["check", "--scenario", "population_shift"]
    assert main(base) == 0
    assert main(base + ["--fail-on", "warn"]) == 1


def test_bad_severity_is_rejected(artifacts_dir, tmp_path):
    assert main(_args(artifacts_dir, tmp_path) + ["check", "--severity", "2"]) == 2


def test_simulate_fills_a_local_workspace_without_duplicates(artifacts_dir, tmp_path, monkeypatch):
    from evidently.ui.workspace import Workspace

    from src import config

    monkeypatch.setattr(run_monitoring, "TIMELINE", [("baseline", 0.0), ("data_quality", 1.0)])
    ws_dir = tmp_path / "ws"
    argv = _args(artifacts_dir, tmp_path) + ["simulate", "--workspace", str(ws_dir)]
    assert main(argv) == 0
    assert main(argv) == 0  # run twice: the project is replaced, not duplicated

    ws = Workspace(str(ws_dir))
    projects = ws.search_project(config.PROJECT_NAME)
    assert len(projects) == 1
    assert len(ws.list_runs(projects[0].id)) == 2
    assert len(projects[0].dashboard.model().panels) == 9
    summary = (tmp_path / "reports" / "summary.csv").read_text().splitlines()
    assert len(summary) == 3 and "ALERT" in summary[2]


def test_cloud_requires_api_key(artifacts_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("EVIDENTLY_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="EVIDENTLY_API_KEY"):
        main(_args(artifacts_dir, tmp_path) + ["simulate", "--cloud"])
