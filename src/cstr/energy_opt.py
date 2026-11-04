"""Kısıtlı enerji optimizasyonu (Aşama 1c).

    min_{F/V, T}   E = |Q_K| / P              [kJ/mol B]
    s.t.           P = F/V·VR·cB ≥ P_ref      [mol B/sa]
                   Q_K ≤ −pay                 (en az 'pay' kadar soğutma)
                   Q_K ≥ Q_K_min              (girdi alt sınırı)
                   F/V ∈ [F/V_min, F/V_max],  T ∈ [T_min, T_max]

Kararlı durum ve Q_K, (F/V, T) için analitik olarak hesaplanır (steady_state_at_T).
Uygun bölgede Q_K ≤ 0 olduğundan amaç −Q_K/P olarak türevlenebilir biçimde yazılır.

pay = 0 için E* = 0 olur ve optimum tek değildir (Q_K = 0 eğrisinin uygun kısmı).
Bu durumda eşitlik, Q_K = 0 üzerinde en yüksek P'yi seçerek bozulur (sözlük sıralı).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, minimize

from .params import Limits, ReactorParams
from .steady_map import steady_state_at_T

ACTIVE_LABELS = {
    "P": "P ≥ P_ref",
    "margin": "Q̇K ≤ −pay",
    "Qmin": "Q̇K ≥ Q̇K_min",
    "FV_min": "F/V = F/V_min",
    "FV_max": "F/V = F/V_max",
    "T_min": "T = T_min",
    "T_max": "T = T_max",
}


def production_rate(F_V, cB, p: ReactorParams):
    """P = F/V · VR · cB  [mol B/sa]."""
    return np.asarray(F_V) * p.VR * np.asarray(cB)


@dataclass
class OperatingPoint:
    F_V: float
    T: float
    x: np.ndarray          # [cA, cB, cC, cD, T, TK]
    Q_K: float
    P: float
    E: float
    conversion: float      # 1 − cA/cA0
    yield_B: float         # cB/cA0
    selectivity: float     # cB/(cA0 − cA)


def evaluate(F_V: float, T: float, p: ReactorParams) -> OperatingPoint:
    x, Q = steady_state_at_T(F_V, T, p)
    Q = float(Q)
    cA, cB = x[0], x[1]
    P = float(production_rate(F_V, cB, p))
    return OperatingPoint(
        F_V=float(F_V), T=float(T), x=x, Q_K=Q, P=P, E=abs(Q) / P,
        conversion=1.0 - cA / p.cA0, yield_B=cB / p.cA0, selectivity=cB / (p.cA0 - cA),
    )


@dataclass
class EnergyOptResult:
    margin: float
    point: OperatingPoint
    active: list[str]
    success: bool
    message: str
    tie_break: bool = False            # pay = 0 eşitlik bozma uygulandı mı
    constraint_values: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Box:
    FV_lo: float
    FV_hi: float
    T_lo: float
    T_hi: float

    def to_phys(self, z):
        return (self.FV_lo + z[0] * (self.FV_hi - self.FV_lo),
                self.T_lo + z[1] * (self.T_hi - self.T_lo))

    def to_z(self, F_V, T):
        return np.array([(F_V - self.FV_lo) / (self.FV_hi - self.FV_lo),
                         (T - self.T_lo) / (self.T_hi - self.T_lo)])


Q_SCALE = 1000.0   # kJ/sa, kısıt ölçekleme


def _constraints(box, margin, P_ref, limits, p):
    def g_P(z):
        F_V, T = box.to_phys(z)
        x, _ = steady_state_at_T(F_V, T, p)
        return float(production_rate(F_V, x[1], p)) / P_ref - 1.0

    def g_margin(z):
        F_V, T = box.to_phys(z)
        return (-margin - float(steady_state_at_T(F_V, T, p)[1])) / Q_SCALE

    def g_Qmin(z):
        F_V, T = box.to_phys(z)
        return (float(steady_state_at_T(F_V, T, p)[1]) - limits.Q_K_min) / Q_SCALE

    return {"P": g_P, "margin": g_margin, "Qmin": g_Qmin}


def _starts(box, margin, P_ref, limits, p, n_starts, key):
    """Kaba ızgarada uygun noktalardan en iyi n_starts tanesi (z uzayında)."""
    z = np.linspace(0.0, 1.0, 41)
    Z0, Z1 = np.meshgrid(z, z)
    FV, TT = box.to_phys((Z0, Z1))
    x, Q = steady_state_at_T(FV, TT, p)
    P = production_rate(FV, x[..., 1], p)
    feas = (P >= P_ref) & (Q <= -margin) & (Q >= limits.Q_K_min)
    if not feas.any():
        # uygun nokta yoksa en az ihlal edenlerden başla
        viol = np.maximum(0, P_ref - P) / P_ref + np.maximum(0, Q + margin) / Q_SCALE
        order = np.argsort(viol, axis=None)
    else:
        score = np.where(feas, key(Q, P), np.inf)
        order = np.argsort(score, axis=None)
    idx = [np.unravel_index(k, FV.shape) for k in order[:n_starts]]
    return [np.array([Z0[i], Z1[i]]) for i in idx]


FEAS_TOL = 1e-6   # ölçeklenmiş kısıt ihlali toleransı (Q_K için 1e-3 kJ/sa)


def _run(obj, cons_list, starts):
    """Çoklu başlangıçlı SLSQP. Sonlu fark gradyanlarıyla SLSQP optimumda sık sık
    'Positive directional derivative for linesearch' ile durur; bu yüzden kabul ölçütü
    res.success değil, kısıt sağlanabilirliğidir (doğruluk curve_check ile ayrıca doğrulanır)."""
    best = None
    for z0 in starts:
        res = minimize(obj, z0, method="SLSQP", bounds=[(0, 1), (0, 1)],
                       constraints=cons_list, options={"ftol": 1e-10, "maxiter": 500})
        ok = np.all(np.isfinite(res.x)) \
            and all(c["fun"](res.x) >= -FEAS_TOL for c in cons_list if c["type"] == "ineq") \
            and all(abs(c["fun"](res.x)) <= FEAS_TOL for c in cons_list if c["type"] == "eq")
        if ok and (best is None or res.fun < best.fun - 1e-12):
            best = res
    return best


def solve_energy_opt(
    margin: float,
    p: ReactorParams,
    limits: Limits,
    T_bounds: tuple[float, float],
    P_ref: float,
    n_starts: int = 6,
    active_tol: float = 1e-6,
) -> EnergyOptResult:
    box = _Box(limits.F_V_min, limits.F_V_max, *T_bounds)
    g = _constraints(box, margin, P_ref, limits, p)
    cons = [{"type": "ineq", "fun": f} for f in g.values()]

    def energy(z):
        F_V, T = box.to_phys(z)
        x, Q = steady_state_at_T(F_V, T, p)
        return -float(Q) / float(production_rate(F_V, x[1], p))

    starts = _starts(box, margin, P_ref, limits, p, n_starts, key=lambda Q, P: -Q / P)
    best = _run(energy, cons, starts)
    tie_break = False

    if best is not None and best.fun < 1e-9:
        # E* = 0: optimum tek değil -> Q_K = −pay üzerinde en yüksek P
        tie_break = True
        cons_tb = [c for k, c in zip(g, cons) if k != "margin"] + [{"type": "eq", "fun": g["margin"]}]

        def neg_P(z):
            F_V, T = box.to_phys(z)
            x, _ = steady_state_at_T(F_V, T, p)
            return -float(production_rate(F_V, x[1], p)) / P_ref

        starts_tb = [best.x] + _starts(box, margin, P_ref, limits, p, n_starts,
                                       key=lambda Q, P: np.abs(Q + margin) / Q_SCALE - P / P_ref * 1e-3)
        best_tb = _run(neg_P, cons_tb, starts_tb)
        if best_tb is not None:
            best = best_tb

    if best is None:
        nan = float("nan")
        empty = OperatingPoint(nan, nan, np.full(6, nan), nan, nan, nan, nan, nan, nan)
        return EnergyOptResult(margin, empty, [], False, "uygun çözüm bulunamadı")

    F_V, T = box.to_phys(best.x)
    pt = evaluate(F_V, T, p)
    gv = {k: f(best.x) for k, f in g.items()}
    active = [ACTIVE_LABELS[k] for k, v in gv.items() if abs(v) <= active_tol * 10]
    z = best.x
    for k, cond in (("FV_min", z[0] <= active_tol), ("FV_max", z[0] >= 1 - active_tol),
                    ("T_min", z[1] <= active_tol), ("T_max", z[1] >= 1 - active_tol)):
        if cond:
            active.append(ACTIVE_LABELS[k])
    return EnergyOptResult(margin, pt, active, True, str(best.message), tie_break, gv)


# ---------------------------------------------------------------------------
# Bağımsız doğrulama yöntemleri
# ---------------------------------------------------------------------------
def curve_check(margin, p, limits, T_bounds, P_ref, n=2001):
    """Q_K = −pay eğrisi boyunca 1B kaba kuvvet: Q_K(T) monoton olduğundan her F/V için
    T kökü brentq ile bulunur; uygun noktalar içinde en yüksek P (-> en düşük E = pay/P)."""
    best = None
    for fv in np.linspace(limits.F_V_min, limits.F_V_max, n):
        f = lambda T: float(steady_state_at_T(fv, T, p)[1]) + margin  # noqa: E731
        lo, hi = T_bounds
        if f(lo) * f(hi) > 0:
            continue
        T = brentq(f, lo, hi, xtol=1e-12)
        pt = evaluate(fv, T, p)
        if pt.P >= P_ref and pt.Q_K >= limits.Q_K_min and (best is None or pt.P > best.P):
            best = pt
    return best


def grid_check(margin, p, limits, T_bounds, P_ref, n=401):
    """2B kaba kuvvet: (F/V, T) ızgarasında uygun noktalar arasında en düşük E."""
    FV, TT = np.meshgrid(np.linspace(limits.F_V_min, limits.F_V_max, n), np.linspace(*T_bounds, n))
    x, Q = steady_state_at_T(FV, TT, p)
    P = production_rate(FV, x[..., 1], p)
    feas = (P >= P_ref) & (Q <= -margin) & (Q >= limits.Q_K_min)
    E = np.where(feas, np.abs(Q) / P, np.inf)
    k = np.unravel_index(np.argmin(E), E.shape)
    return evaluate(FV[k], TT[k], p)
