import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cstr import (  # noqa: E402
    curve_check, evaluate, grid_check, load_config, solve_energy_opt, steady_state,
)


@pytest.fixture(scope="module")
def ctx():
    cfg = load_config()
    n, p = cfg.nominal, cfg.reactor
    x = steady_state(np.array([n.F_V, n.Q_K]), p, np.array([2.1, 1.1, 1.0, 0.5, 114.0, 113.0]))
    P_ref = cfg.energy_opt.production_factor * evaluate(n.F_V, x[4], p).P
    T_bounds = (cfg.steady_map.T_min, cfg.steady_map.T_max)
    results = {m: solve_energy_opt(m, p, cfg.limits, T_bounds, P_ref) for m in cfg.energy_opt.margins}
    return cfg, P_ref, T_bounds, results


def test_all_solved_and_feasible(ctx):
    cfg, P_ref, _, results = ctx
    lim = cfg.limits
    for m, r in results.items():
        pt = r.point
        assert r.success
        assert pt.P >= P_ref * (1 - 1e-6)
        assert pt.Q_K <= -m + 1e-3
        assert pt.Q_K >= lim.Q_K_min
        assert lim.F_V_min - 1e-9 <= pt.F_V <= lim.F_V_max + 1e-9


def test_matches_curve_brute_force(ctx):
    cfg, P_ref, T_bounds, results = ctx
    for m, r in results.items():
        cc = curve_check(m, cfg.reactor, cfg.limits, T_bounds, P_ref)
        assert r.point.E == pytest.approx(cc.E, rel=1e-5, abs=1e-7)
        assert r.point.F_V == pytest.approx(cc.F_V, abs=1e-3)
        assert r.point.T == pytest.approx(cc.T, abs=1e-3)


def test_not_worse_than_grid(ctx):
    cfg, P_ref, T_bounds, results = ctx
    for m, r in results.items():
        gc = grid_check(m, cfg.reactor, cfg.limits, T_bounds, P_ref, n=201)
        assert r.point.E <= gc.E + 1e-9


def test_energy_nondecreasing_in_margin(ctx):
    _, _, _, results = ctx
    E = [results[m].point.E for m in sorted(results)]
    assert all(b >= a - 1e-9 for a, b in zip(E, E[1:]))


def test_margin_constraint_active(ctx):
    _, _, _, results = ctx
    for m, r in results.items():
        assert r.point.Q_K == pytest.approx(-m, abs=1e-3)
        assert "Q̇K ≤ −pay" in r.active


def test_zero_margin_tie_break(ctx):
    _, _, _, results = ctx
    r0 = results[0.0]
    assert r0.tie_break and r0.point.E == pytest.approx(0.0, abs=1e-6)
