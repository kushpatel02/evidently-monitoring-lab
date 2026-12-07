"""Production scenarios: each turns a clean batch into what a specific real-world problem would look like.

Every scenario takes a `severity` in [0, 1] so a problem can build up gradually over several days.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from src import config
from src.data import feature_names, sample_batch

ScenarioFn = Callable[[pd.DataFrame, np.random.Generator, float], pd.DataFrame]


def baseline(pool: pd.DataFrame, rng: np.random.Generator, severity: float = 0.0) -> pd.DataFrame:
    """Healthy traffic: same distribution as the reference data."""
    return sample_batch(pool, rng)


def scanner_recalibration(pool: pd.DataFrame, rng: np.random.Generator, severity: float = 1.0) -> pd.DataFrame:
    """Covariate drift: a new imaging device reports sizes up to 25% larger.

    Lengths scale by k and areas by k^2, the way a real calibration change would. Tumours look
    bigger, so the model flags more benign cases as malignant.
    """
    batch = sample_batch(pool, rng)
    k = 1 + 0.25 * severity
    batch[config.LENGTH_FEATURES] *= k
    batch[config.AREA_FEATURES] *= k**2
    return batch


def population_shift(pool: pd.DataFrame, rng: np.random.Generator, severity: float = 1.0) -> pd.DataFrame:
    """Prior (label) shift: a referral change raises the malignant share from ~37% up to 65% of a batch.

    Each class looks exactly as before, so the model still works. The features drift only because the mix
    changed. This shows that drift alone doesn't mean the model got worse.
    """
    is_mal = pool[config.TARGET].to_numpy() == 1
    base_rate = is_mal.mean()
    rate = base_rate + (0.65 - base_rate) * severity
    n_mal = min(int(is_mal.sum()), round(config.BATCH_SIZE * rate))
    n_ben = min(int((~is_mal).sum()), round(n_mal * (1 - rate) / rate))  # keep `rate` even when capped
    mal = rng.choice(np.flatnonzero(is_mal), size=n_mal, replace=False)
    ben = rng.choice(np.flatnonzero(~is_mal), size=n_ben, replace=False)
    idx = rng.permutation(np.concatenate([mal, ben]))
    return pool.iloc[idx].reset_index(drop=True).copy()


def data_quality(pool: pd.DataFrame, rng: np.random.Generator, severity: float = 1.0) -> pd.DataFrame:
    """Pipeline bug: an upstream join drops values, and a legacy system writes -1 instead of null.

    The model's imputer hides the gaps, so the service keeps working, which is exactly why monitoring
    has to catch them.
    """
    batch = sample_batch(pool, rng)
    n = len(batch)
    for col in ("worst concavity", "mean compactness", "worst smoothness"):
        rows = rng.random(n) < 0.15 * severity
        batch.loc[rows, col] = np.nan
    sentinel = rng.random(n) < 0.20 * severity
    batch.loc[sentinel, "mean concavity"] = -1.0
    return batch


SCENARIOS: dict[str, ScenarioFn] = {
    "baseline": baseline,
    "scanner_recalibration": scanner_recalibration,
    "population_shift": population_shift,
    "data_quality": data_quality,
}

# A 20-day production story for the dashboard: (scenario, severity) per day.
TIMELINE: list[tuple[str, float]] = (
    [("baseline", 0.0)] * 4
    + [("scanner_recalibration", s) for s in (0.2, 0.4, 0.6, 0.8, 1.0)]
    + [("baseline", 0.0)] * 3  # device recalibrated back
    + [("population_shift", s) for s in (0.75, 1.0, 1.0)]
    + [("baseline", 0.0)] * 2
    + [("data_quality", s) for s in (0.4, 0.7, 1.0)]
)


def make_batch(name: str, pool: pd.DataFrame, rng: np.random.Generator, severity: float = 1.0) -> pd.DataFrame:
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario {name!r}. Choose from: {', '.join(SCENARIOS)}")
    batch = SCENARIOS[name](pool, rng, severity)
    return batch[feature_names() + [config.TARGET]]
