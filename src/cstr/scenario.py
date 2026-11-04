"""Aşama 2 senaryosu: çalışma noktaları ve ortak yardımcılar."""
from __future__ import annotations

import numpy as np

from .closed_loop import OperatingPointSpec
from .disturbances import DisturbanceProfile, generate
from .energy_opt import EnergyModel, evaluate, solve_energy_opt
from .params import Config
from .simulate import steady_state


def scenario_energy(cfg: Config) -> EnergyModel:
    return EnergyModel(T_amb=cfg.energy.T_amb, epsilon=cfg.control.scenario_epsilon)


def nominal_point(cfg: Config) -> OperatingPointSpec:
    n, p = cfg.nominal, cfg.reactor
    x = steady_state(np.array([n.F_V, n.Q_K]), p, np.array([n.cA_ss, n.cB_ss, 1.0, 0.5, n.T_ss, n.TK_ss]))
    return OperatingPointSpec.from_FV_T("nominal", None, n.F_V, x[4], p)


def P_nom(cfg: Config) -> float:
    op = nominal_point(cfg)
    return evaluate(op.F_V, op.T_sp, cfg.reactor).P


def operating_points(cfg: Config, include_extra: bool = False) -> list[OperatingPointSpec]:
    """Nominal + Aşama 1d optimumları (ε = scenario_epsilon, pay ∈ eval_margins [+ extra_eval_margins])."""
    p, lim, ms, eo = cfg.reactor, cfg.limits, cfg.steady_map, cfg.energy_opt
    em = scenario_energy(cfg)
    P_ref = eo.production_factor * P_nom(cfg)
    pts = [nominal_point(cfg)]
    margins = cfg.control.eval_margins + (cfg.control.extra_eval_margins if include_extra else ())
    for m in margins:
        r = solve_energy_opt(m, p, lim, (ms.T_min, ms.T_max), P_ref, eo.n_starts, eo.active_tol, energy=em)
        if not r.success:
            raise RuntimeError(f"pay {m} için Aşama 1d optimumu bulunamadı")
        pts.append(OperatingPointSpec.from_FV_T(f"pay_{m:g}", m, r.point.F_V, r.point.T, p))
    return pts


def effective_margin(op: OperatingPointSpec) -> float:
    """Kararlı durumda üst sınıra (Q_K = 0) uzaklık: −Q_K0."""
    return -op.Q_K0


def on_bound(op: OperatingPointSpec, cfg: Config, tol: float = 1.0) -> bool:
    """Kararlı durum Q_K, girdi sınırlarından birinde mi (|fark| < tol kJ/sa)? Örn. pay = 0 optimumu."""
    lim = cfg.limits
    return abs(op.Q_K0 - lim.Q_K_max) < tol or abs(op.Q_K0 - lim.Q_K_min) < tol


def profiles(cfg: Config, seeds, disturbance_class: str = "normal",
             channels: tuple[str, ...] | None = None) -> list[DisturbanceProfile]:
    ctl = cfg.control
    N = int(round(ctl.duration / ctl.Ts))
    return [generate(s, N, ctl.Ts, cfg.disturbances, cfg.reactor, ctl.noise_sigma, disturbance_class, channels)
            for s in seeds]
