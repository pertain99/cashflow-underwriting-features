import pytest

from cashflow.features import build_features
from cashflow.simulate import SimConfig, simulate


@pytest.fixture(scope="session")
def small():
    """A small simulated portfolio shared by all tests."""
    t = simulate(SimConfig(n_requests=1500, seed=11))
    t["features"] = build_features(t["requests"], t["transactions"], t["accounts"])
    return t
