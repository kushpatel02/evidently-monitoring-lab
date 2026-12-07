import json

import numpy as np
import pandas as pd

from src import config
from src.data import feature_names, load_data, sample_batch
from src.model import add_predictions, build_model


def test_target_is_malignant_positive():
    df = load_data()
    assert set(df[config.TARGET].unique()) == {0, 1}
    assert df[config.TARGET].sum() == 212  # 212 malignant, 357 benign in the WDBC data


def test_split_sizes_and_no_overlap(splits):
    total = len(splits.train) + len(splits.reference) + len(splits.production_pool)
    assert total == 569
    assert len(splits.train) == 284
    feats = feature_names()
    seen = pd.concat([splits.train, splits.reference, splits.production_pool])[feats]
    assert not seen.duplicated().any(), "a row ended up in more than one split"


def test_split_is_stratified(splits):
    rates = [s[config.TARGET].mean() for s in (splits.train, splits.reference, splits.production_pool)]
    assert max(rates) - min(rates) < 0.02


def test_sample_batch_has_no_duplicates(splits, rng):
    batch = sample_batch(splits.production_pool, rng)
    assert len(batch) == config.BATCH_SIZE
    assert not batch.duplicated().any()


def test_sample_batch_caps_at_pool_size(splits, rng):
    assert len(sample_batch(splits.production_pool, rng, size=10_000)) == len(splits.production_pool)


def test_model_handles_missing_values(splits):
    model = build_model().fit(splits.train[feature_names()], splits.train[config.TARGET])
    df = splits.reference.copy()
    df.loc[:10, "worst concavity"] = np.nan
    scored = add_predictions(model, df)
    assert scored[config.PREDICTION_PROBA].between(0, 1).all()


def test_predictions_follow_decision_threshold(model_and_reference):
    model, reference, _ = model_and_reference
    scored = add_predictions(model, reference, threshold=0.9)
    assert ((scored[config.PREDICTION_PROBA] >= 0.9) == (scored[config.PREDICTION] == 1)).all()


def test_reference_metrics_pass_the_policy(artifacts_dir):
    m = json.loads((artifacts_dir / "reference_metrics.json").read_text())
    assert m["malignant_recall"] >= config.MIN_MALIGNANT_RECALL
    assert m["roc_auc"] >= config.MIN_ROC_AUC
    for name in ("model.joblib", "reference.csv", "production_pool.csv"):
        assert (artifacts_dir / name).exists()
