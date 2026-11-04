import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cstr import (  # noqa: E402
    EnergyModel, evaluate, grid_check, load_config, preheat_duty, solve_energy_opt, steady_state,
)


@pytest.fixture(scope="module")
def ctx():
    cfg = load_config()
    n, p = cfg.nominal, cfg.reactor
    x = steady_state(np.array([n.F_V, n.Q_K]), p, np.array([2.1, 1.1, 1.0, 0.5, 114.0, 113.0]))
    P_ref = cfg.energy_opt.production_factor * evaluate(n.F_V, x[4], p).P
    T_bounds = (cfg.steady_map.T_min, cfg.steady_map.T_max)

    def solve(m, em):
        return solve_energy_opt(m, p, cfg.limits, T_bounds, P_ref, energy=em)

    results = {
        (eps, m): solve(m, EnergyModel(cfg.energy.T_amb, eps))
        for eps in cfg.energy_opt.epsilons for m in cfg.energy_opt.margins
    }
    return cfg, x, P_ref, T_bounds, solve, results


def test_preheat_duty_formula(ctx):
    cfg, x, *_ = ctx
    p, n = cfg.reactor, cfg.nominal
    em = EnergyModel(T_amb=20.0, epsilon=0.5)
    expected = n.F_V * p.VR * p.rho * p.Cp * (p.T0 - 20.0) * 0.5
    assert float(preheat_duty(n.F_V, p, em)) == pytest.approx(expected, rel=1e-12)
    pt = evaluate(n.F_V, x[4], p, em)
    assert pt.E == pytest.approx((expected + abs(n.Q_K)) / pt.P, rel=1e-6)
    assert pt.E_pre == pytest.approx(em.preheat_weight(p) / x[1], rel=1e-9)  # Q_pre/P = w/cB


def test_full_recovery_equals_phase_1c(ctx):
    """ε = 1 ve include_preheat=False, Aşama 1c optimumunu vermeli."""
    cfg, _, _, _, solve, _ = ctx
    for m in cfg.energy_opt.margins:
        r1c = solve(m, None)
        for em in (EnergyModel(cfg.energy.T_amb, 1.0), EnergyModel(include_preheat=False)):
            r = solve(m, em)
            assert r.point.E == pytest.approx(r1c.point.E, abs=1e-7)
            assert r.point.F_V == pytest.approx(r1c.point.F_V, abs=1e-4)
            assert r.point.T == pytest.approx(r1c.point.T, abs=1e-4)


def test_feasible_and_not_worse_than_grid(ctx):
    cfg, _, P_ref, T_bounds, _, results = ctx
    lim = cfg.limits
    for (eps, m), r in results.items():
        pt = r.point
        assert r.success
        assert pt.P >= P_ref * (1 - 1e-6)
        assert -9000 <= pt.Q_K <= -m + 1e-3
        gc = grid_check(m, cfg.reactor, lim, T_bounds, P_ref, n=301,
                        energy=EnergyModel(cfg.energy.T_amb, eps))
        assert pt.E <= gc.E + 1e-9
        assert gc.E - pt.E <= 2e-3 * pt.E


def test_monotone_in_margin_and_epsilon(ctx):
    cfg, *_, results = ctx
    eps_list, m_list = sorted(cfg.energy_opt.epsilons), sorted(cfg.energy_opt.margins)
    for eps in eps_list:
        E = [results[(eps, m)].point.E for m in m_list]
        assert all(b >= a - 1e-9 for a, b in zip(E, E[1:]))
    for m in m_list:
        E = [results[(eps, m)].point.E for eps in eps_list]
        assert all(b <= a + 1e-9 for a, b in zip(E, E[1:]))


def test_preheat_moves_optimum_off_fv_upper_bound(ctx):
    """Ön ısıtma dahilken (ε < 1) optimum F/V üst sınırında değil."""
    cfg, *_, results = ctx
    for r in results.values():
        assert "F/V = F/V_max" not in r.active
        assert r.point.F_V < cfg.limits.F_V_max - 1.0
