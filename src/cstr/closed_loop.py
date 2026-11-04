"""Örneklemeli (ZOH) benzetim: sabit adımlı RK4, toplu (seed boyutunda vektörize).

Her örnekleme aralığında Q_K, T0, cA0 sabittir; aralık içinde dt_int adımlı RK4 integrasyonu yapılır.
Kontrolcü, k. örnek anında ölçülen y = T + gürültü ile çağrılır.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .disturbances import DisturbanceProfile, stack
from .energy_opt import EnergyModel, evaluate
from .model import rhs_batch
from .params import Limits, ReactorParams
from .pid import DiscretePID, PIDParams


@dataclass(frozen=True)
class OperatingPointSpec:
    name: str
    margin: float | None     # Aşama 1d payı (nominal için None)
    F_V: float
    T_sp: float
    x0: np.ndarray           # kararlı durum (6,)
    Q_K0: float              # kararlı durum Q_K

    @classmethod
    def from_FV_T(cls, name, margin, F_V, T, p: ReactorParams, energy: EnergyModel | None = None):
        pt = evaluate(F_V, T, p, energy)
        return cls(name, margin, pt.F_V, pt.T, pt.x.copy(), pt.Q_K)


@dataclass
class SimBatch:
    t: np.ndarray        # (N+1,) sa, örnek anları
    x: np.ndarray        # (n, N+1, 6) örnek anlarındaki gerçek durumlar
    u: np.ndarray        # (n, N) uygulanan Q_K
    v: np.ndarray        # (n, N) doyumsuz istek (açık çevrimde = u)
    y: np.ndarray        # (n, N) ölçülen T
    u_lo: np.ndarray     # (n, N)
    u_hi: float
    T0: np.ndarray       # (n, N)
    cA0: np.ndarray      # (n, N)
    kappa: np.ndarray    # (n, N)
    seeds: list
    op: OperatingPointSpec
    faults: list = None          # profil başına arıza bilgisi ({} = arıza yok)
    F_V_t: np.ndarray | None = None    # (n, N) zamanla değişen F/V (denetleyicili koşular); None -> op.F_V sabit
    T_sp_t: np.ndarray | None = None   # (n, N) zamanla değişen T_sp; None -> op.T_sp sabit
    extras: list | None = None         # koşu başına ek metrikler (denetleyici sayaçları vb.)


def rk4_step(x, h, F_V, Q_K, T0, cA0, p):
    f = lambda z: rhs_batch(z, F_V, Q_K, T0, cA0, p)  # noqa: E731
    k1 = f(x)
    k2 = f(x + 0.5 * h * k1)
    k3 = f(x + 0.5 * h * k2)
    k4 = f(x + h * k3)
    return x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


Controller = Callable[[int, np.ndarray, np.ndarray, float], tuple]
# Dönüş: (u, v) — F/V ve T_sp sabit (op değerleri) — ya da (u, v, F_V, T_sp) — örnek başına (n,) diziler.


def simulate_sampled(op: OperatingPointSpec, profiles: list[DisturbanceProfile], controller: Controller,
                     p: ReactorParams, limits: Limits, Ts: float, dt_int: float) -> SimBatch:
    n, N = len(profiles), profiles[0].n
    d = stack(profiles)
    n_sub = int(round(Ts / dt_int))
    h = Ts / n_sub
    x = np.tile(op.x0, (n, 1))
    X = np.empty((n, N + 1, 6))
    X[:, 0] = x
    U, V, Y = (np.empty((n, N)) for _ in range(3))
    FV_t = TS_t = None
    u_lo_all = d["kappa"] * limits.Q_K_min
    for k in range(N):
        y = x[:, 4] + d["noise"][:, k]
        if getattr(controller, "wants_state", False):
            out = controller(k, y, u_lo_all[:, k], limits.Q_K_max, x)
        else:
            out = controller(k, y, u_lo_all[:, k], limits.Q_K_max)
        if len(out) == 2:
            (u, v), F_V = out, op.F_V
        else:
            u, v, F_V, T_sp = out
            if FV_t is None:
                FV_t, TS_t = np.empty((n, N)), np.empty((n, N))
            FV_t[:, k], TS_t[:, k] = F_V, T_sp
        U[:, k], V[:, k], Y[:, k] = u, v, y
        for _ in range(n_sub):
            x = rk4_step(x, h, F_V, u, d["T0"][:, k], d["cA0"][:, k], p)
        X[:, k + 1] = x
    return SimBatch(np.arange(N + 1) * Ts, X, U, V, Y, u_lo_all, limits.Q_K_max,
                    d["T0"], d["cA0"], d["kappa"], [pr.seed for pr in profiles], op,
                    [pr.fault for pr in profiles], FV_t, TS_t)


def run_pid(op: OperatingPointSpec, pid_params: PIDParams, profiles: list[DisturbanceProfile],
            p: ReactorParams, limits: Limits, dt_int: float) -> SimBatch:
    pid = DiscretePID(pid_params, n=len(profiles))
    pid.reset(op.T_sp, op.T_sp + np.array([pr.noise[0] for pr in profiles]), op.Q_K0)

    def controller(k, y, lo, hi):
        return pid.step(op.T_sp, y, lo, hi)

    return simulate_sampled(op, profiles, controller, p, limits, pid_params.Ts, dt_int)


def run_open_loop(op: OperatingPointSpec, u_seq: np.ndarray, profiles: list[DisturbanceProfile],
                  p: ReactorParams, limits: Limits, Ts: float, dt_int: float) -> SimBatch:
    """Önceden belirlenmiş Q_K dizisiyle (N,) açık çevrim (ör. basamak testi). Sınırlar uygulanmaz."""
    u_seq = np.asarray(u_seq, float)

    def controller(k, y, lo, hi):
        u = np.full(len(y), u_seq[k])
        return u, u

    return simulate_sampled(op, profiles, controller, p, limits, Ts, dt_int)
