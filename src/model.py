"""Train, save, load and score the classifier being monitored."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.data import Splits, feature_names


def build_model() -> Pipeline:
    # The imputer keeps the service answering when upstream data has gaps.
    # Monitoring (not the model) is what should flag those gaps.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RandomForestClassifier(n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1),
    )


def train(train_df: pd.DataFrame) -> Pipeline:
    model = build_model()
    model.fit(train_df[feature_names()], train_df[config.TARGET])
    return model


def add_predictions(model: Pipeline, df: pd.DataFrame, threshold: float = config.DECISION_THRESHOLD) -> pd.DataFrame:
    """Return a copy with `prediction_proba` (P(malignant)) and `prediction` columns, like a scoring service log."""
    out = df.copy()
    out[config.PREDICTION_PROBA] = model.predict_proba(out[feature_names()])[:, 1]
    out[config.PREDICTION] = (out[config.PREDICTION_PROBA] >= threshold).astype(int)
    return out


def prepare_artifacts(splits: Splits, out_dir: Path = config.ARTIFACTS_DIR) -> tuple[Pipeline, pd.DataFrame]:
    """Train on the train split, score the reference split and save both (plus the pool) to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = train(splits.train)
    reference = add_predictions(model, splits.reference)
    joblib.dump(model, out_dir / "model.joblib")
    reference.to_csv(out_dir / "reference.csv", index=False)
    splits.production_pool.to_csv(out_dir / "production_pool.csv", index=False)
    metrics = {
        "reference_rows": len(reference),
        "malignant_recall": round(float(recall_score(reference[config.TARGET], reference[config.PREDICTION])), 4),
        "roc_auc": round(float(roc_auc_score(reference[config.TARGET], reference[config.PREDICTION_PROBA])), 4),
    }
    (out_dir / "reference_metrics.json").write_text(json.dumps(metrics, indent=2))
    return model, reference


def load_artifacts(out_dir: Path = config.ARTIFACTS_DIR) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    model = joblib.load(out_dir / "model.joblib")
    reference = pd.read_csv(out_dir / "reference.csv")
    pool = pd.read_csv(out_dir / "production_pool.csv")
    return model, reference, pool
