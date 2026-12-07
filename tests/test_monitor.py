"""Run real Evidently reports on each scenario and check the policy's verdict."""

import json

import pytest

from src.monitor import STATUS_ALERT, STATUS_OK, STATUS_WARN, evaluate, run_batch, save_outputs


@pytest.fixture(scope="module")
def results(model_and_reference, scored_batch):
    _, reference, _ = model_and_reference
    out = {}
    for name in ("baseline", "scanner_recalibration", "population_shift", "data_quality"):
        out[name] = run_batch(scored_batch(name), reference, name)
    return out


def _failed(result, critical=None):
    return [f.name for f in result.failed if critical is None or f.critical == critical]


def test_healthy_batch_is_ok(results):
    _, r = results["baseline"]
    assert r.status == STATUS_OK, _failed(r)
    assert r.n_tests == 37  # rows + missing + 30 min-values + 2 drift + recall/precision/auc


def test_scanner_recalibration_hurts_precision_and_drifts(results):
    _, r = results["scanner_recalibration"]
    assert r.status == STATUS_ALERT
    assert r.precision < 0.80 and r.malignant_recall >= 0.95  # many false positives, no missed cancers
    assert any("Precision" in n for n in _failed(r, critical=True))
    assert any("prediction_proba" in n for n in _failed(r, critical=False))


def test_population_shift_is_drift_without_degradation(results):
    """Drift alone is a warning: the labels show the model is still fine."""
    _, r = results["population_shift"]
    assert r.status == STATUS_WARN
    assert r.drifted_share > 0.25
    assert _failed(r, critical=True) == []


def test_data_quality_bug_is_critical(results):
    _, r = results["data_quality"]
    assert r.status == STATUS_ALERT
    names = _failed(r, critical=True)
    assert any("missing values" in n for n in names)
    assert any("mean concavity" in n for n in names)
    assert r.missing_share > 0.02


def test_without_labels_performance_checks_are_skipped(model_and_reference, scored_batch):
    _, reference = model_and_reference[:2]
    batch = scored_batch("baseline").drop(columns=["diagnosis"])
    _, r = run_batch(batch, reference, "no_labels", with_labels=False)
    assert r.malignant_recall is None and r.precision is None and r.roc_auc is None
    assert r.n_tests == 34  # the 3 performance tests are dropped


def test_save_outputs_writes_html_and_json(results, tmp_path):
    snapshot, r = results["data_quality"]
    out = save_outputs(snapshot, r, tmp_path / "batch")
    assert (out / "report.html").stat().st_size > 100_000
    saved = json.loads((out / "result.json").read_text())
    assert saved["status"] == STATUS_ALERT
    assert "metrics" in json.loads((out / "snapshot.json").read_text())


class _FakeSnapshot:
    def __init__(self, tests):
        self._d = {"metrics": [], "tests": tests}

    def dict(self):
        return self._d


def _t(status, critical=True):
    return {"name": "t", "status": status, "description": "", "test_config": {"is_critical": critical}}


@pytest.mark.parametrize(
    "tests, expected",
    [
        ([_t("SUCCESS"), _t("SUCCESS")], STATUS_OK),
        ([_t("SUCCESS"), _t("WARNING", critical=False)], STATUS_WARN),
        ([_t("WARNING", critical=False), _t("FAIL")], STATUS_ALERT),
        ([_t("ERROR")], STATUS_ALERT),
        ([_t("FAIL", critical=False)], STATUS_WARN),
    ],
)
def test_status_policy(tests, expected):
    assert evaluate(_FakeSnapshot(tests), "x").status == expected
