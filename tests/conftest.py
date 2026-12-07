import warnings

import numpy as np
import pytest

from src.data import load_data, split_data
from src.model import add_predictions, prepare_artifacts

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def splits():
    return split_data(load_data())


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory, splits):
    out = tmp_path_factory.mktemp("artifacts")
    prepare_artifacts(splits, out)
    return out


@pytest.fixture(scope="session")
def model_and_reference(artifacts_dir):
    from src.model import load_artifacts

    model, reference, pool = load_artifacts(artifacts_dir)
    return model, reference, pool


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture(scope="session")
def scored_batch(model_and_reference):
    """Score a scenario batch with the trained model."""
    from src.scenarios import make_batch

    model, _, pool = model_and_reference

    def _make(name, severity=1.0, seed=0):
        return add_predictions(model, make_batch(name, pool, np.random.default_rng(seed), severity))

    return _make
