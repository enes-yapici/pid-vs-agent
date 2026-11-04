import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cstr import (  # noqa: E402
    load_config, map_fv_qk, map_fv_T, rhs, specific_energy, steady_state,
    steady_state_at_T, steady_states_for_inputs,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def x_nom(cfg):
    n = cfg.nominal
    u = np.array([n.F_V, n.Q_K])
    return steady_state(u, cfg.reactor, np.array([2.1, 1.1, 1.0, 0.5, 114.0, 113.0]))


@pytest.fixture(scope="module")
def T_scan(cfg):
    ms = cfg.steady_map
    return np.linspace(ms.T_scan_min, ms.T_scan_max, ms.T_scan_n)


def test_analytic_matches_nominal(cfg, x_nom):
    """Nominal T'de analitik çözüm, fsolve kararlı durumunu ve nominal Q̇K'yı vermeli."""
    x, Q = steady_state_at_T(cfg.nominal.F_V, x_nom[4], cfg.reactor)
    np.testing.assert_allclose(x, x_nom, atol=1e-6)
    assert Q == pytest.approx(cfg.nominal.Q_K, abs=1e-3)


def test_rhs_zero_on_grid(cfg):
    p, lim = cfg.reactor, cfg.limits
    FV, TT = np.meshgrid(np.linspace(lim.F_V_min, lim.F_V_max, 9), np.linspace(100, 140, 9))
    x, Q = steady_state_at_T(FV, TT, p)
    for idx in np.ndindex(FV.shape):
        f = rhs(0.0, x[idx], np.array([FV[idx], Q[idx]]), p)
        assert np.max(np.abs(f)) < 1e-6


def test_reachable_mask_matches_limits(cfg):
    lim = cfg.limits
    M = map_fv_T(np.linspace(3, 35, 7), np.linspace(100, 140, 7), cfg.reactor, lim)
    expected = (M.Q_K >= lim.Q_K_min) & (M.Q_K <= lim.Q_K_max)
    np.testing.assert_array_equal(M.reachable, expected)
    assert M.reachable.any() and (~M.reachable).any()


def test_specific_energy_nominal(cfg, x_nom):
    p, n = cfg.reactor, cfg.nominal
    E = specific_energy(n.Q_K, n.F_V, x_nom[1], p)
    assert E == pytest.approx(1113.5 / (14.19 * 10.0 * x_nom[1]), rel=1e-9)


def test_nominal_inputs_unique_steady_state(cfg, x_nom, T_scan):
    n = cfg.nominal
    sols = steady_states_for_inputs(n.F_V, n.Q_K, cfg.reactor, T_scan)
    assert len(sols) == 1
    np.testing.assert_allclose(sols[0], x_nom, atol=1e-6)


def test_fv_qk_map_nominal_cell(cfg, x_nom, T_scan):
    n = cfg.nominal
    QM = map_fv_qk([n.F_V], [n.Q_K], cfg.reactor, T_scan)
    assert QM.n_ss[0, 0] == 1 and QM.n_stable[0, 0] == 1
    assert QM.cB_stable[0, 0] == pytest.approx(x_nom[1], abs=1e-6)
