import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cstr import is_stable, load_config, rhs, simulate, steady_state  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    cfg = load_config()
    u = np.array([cfg.nominal.F_V, cfg.nominal.Q_K])
    guess = np.array([2.1, 1.1, 1.0, 0.5, 114.0, 113.0])
    return cfg, u, steady_state(u, cfg.reactor, guess)


def test_steady_state_matches_literature(setup):
    cfg, _, x_ss = setup
    n = cfg.nominal
    assert x_ss[0] == pytest.approx(n.cA_ss, abs=0.01)
    assert x_ss[1] == pytest.approx(n.cB_ss, abs=0.01)
    assert x_ss[4] == pytest.approx(n.T_ss, abs=0.1)
    assert x_ss[5] == pytest.approx(n.TK_ss, abs=0.1)


def test_steady_state_is_stable(setup):
    cfg, u, x_ss = setup
    assert is_stable(x_ss, u, cfg.reactor)


def test_open_loop_converges_from_5pct_deviation(setup):
    cfg, u, x_ss = setup
    res = simulate(x_ss * 1.05, u, cfg.reactor, cfg.sim)
    assert np.max(np.abs(res.x[-1] - x_ss)) < 1e-3


def test_mass_balance_on_A(setup):
    """Kararlı durumda cA0 = cA + cB + cC + 2·cD (A atomu korunumu)."""
    cfg, _, x_ss = setup
    cA, cB, cC, cD = x_ss[:4]
    assert cA + cB + cC + 2 * cD == pytest.approx(cfg.reactor.cA0, rel=1e-8)


def test_rhs_zero_at_steady_state(setup):
    cfg, u, x_ss = setup
    assert np.max(np.abs(rhs(0.0, x_ss, u, cfg.reactor))) < 1e-8
