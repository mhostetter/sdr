import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _seed_random():
    """
    Seeds the global random state, which SciPy's `rvs()` uses, so the empirical distributions are repeatable.
    """
    np.random.seed(0)  # noqa: NPY002
