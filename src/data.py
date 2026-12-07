"""Load the Wisconsin Breast Cancer data and split it into train / reference / production pool."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src import config


def feature_names() -> list[str]:
    return list(load_breast_cancer().feature_names)


def load_data() -> pd.DataFrame:
    """Features + `diagnosis` (1 = malignant). Bundled with scikit-learn, so no download is needed."""
    raw = load_breast_cancer(as_frame=True)
    df = raw.data.copy()
    df[config.TARGET] = (raw.target == 0).astype(int)  # sklearn: 0 = malignant
    return df


@dataclass
class Splits:
    train: pd.DataFrame
    reference: pd.DataFrame
    production_pool: pd.DataFrame


def split_data(df: pd.DataFrame, random_state: int = config.RANDOM_STATE) -> Splits:
    """Stratified three-way split so every part keeps the ~37% malignant rate."""
    train, rest = train_test_split(
        df, train_size=config.TRAIN_SHARE, stratify=df[config.TARGET], random_state=random_state
    )
    ref_share_of_rest = config.REFERENCE_SHARE / (1 - config.TRAIN_SHARE)
    reference, pool = train_test_split(
        rest, train_size=ref_share_of_rest, stratify=rest[config.TARGET], random_state=random_state
    )
    return Splits(train.reset_index(drop=True), reference.reset_index(drop=True), pool.reset_index(drop=True))


def sample_batch(
    pool: pd.DataFrame,
    rng: np.random.Generator,
    size: int = config.BATCH_SIZE,
    weights: np.ndarray | None = None,
) -> pd.DataFrame:
    """Draw one production batch from the pool, **without replacement**.

    A random subset of an i.i.d. sample is still i.i.d., so drift tests on healthy batches keep their
    nominal ~5% false-positive rate. Bootstrapping instead (with replacement) from this small pool
    duplicates rows and makes healthy batches look drifted.
    """
    size = min(size, len(pool))
    p = None if weights is None else weights / weights.sum()
    idx = rng.choice(len(pool), size=size, replace=False, p=p)
    return pool.iloc[idx].reset_index(drop=True).copy()
