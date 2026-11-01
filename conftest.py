import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))          # lets the tests run without `pip install -e .`

TOY = ROOT / "tests" / "data" / "toy_instance.xml"


@pytest.fixture(scope="session")
def toy_path() -> str:
    return str(TOY)


@pytest.fixture(scope="session")
def toy_instance(toy_path):
    from dpbaor import Instance
    return Instance(toy_path)


@pytest.fixture(scope="session")
def tiny_budget() -> dict:
    """Search budget small enough for a smoke test (the paper configuration is far larger)."""
    return dict(N=12, T_max=4, roles=(3, 3, 3, 3), T0=30.0, Tmin=5.0, alpha=0.7, per_temp=50, sa_max_iters=2000)
