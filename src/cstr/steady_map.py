"""Kararlı durum haritaları.

Ana harita (F/V, T)
    T sabit tutulduğunda kararlı durum analitik olarak çözülür:
      - A denkliği cA için ikinci derece denklem verir; cB, cC, cD doğrudan bulunur.
      - Reaktör enerji denkliği gereken duvar ısısını (q_wall) verir -> TK = T + q_wall/(kw·AR).
      - Ceket denkliği kararlı durumda Q_K = q_wall verir.
    Q_K'nin [limits] dışında kaldığı noktalar ulaşılamaz olarak işaretlenir.

İkincil harita (F/V, Q_K)
    Verilen girdilerdeki tüm kararlı durumlar, Q_K(T; F/V) = Q_K denkleminin T'ye göre
    kökleridir. Bu yüzden T ekseni taranarak çokluluk kesin olarak belirlenir ve her
    kökün kararlılığı özdeğerlerle incelenir.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .model import rate_constants
from .params import Limits, ReactorParams
from .simulate import is_stable


# ---------------------------------------------------------------------------
# Analitik kararlı durum (T sabit)
# ---------------------------------------------------------------------------
def steady_state_at_T(F_V, T, p: ReactorParams) -> tuple[np.ndarray, np.ndarray]:
    """(F/V, T) için kararlı durum. Diziler yayınlanır (broadcast).

    Dönüş: x (..., 6) = [cA, cB, cC, cD, T, TK] ve gereken Q_K (...) [kJ/sa].
    """
    F_V, T = np.broadcast_arrays(np.asarray(F_V, float), np.asarray(T, float))
    k1, k2, k3 = rate_constants(T, p)

    # k3·cA² + (F/V + k1)·cA − F/V·cA0 = 0 -> pozitif kök (sayısal kararlı biçim)
    b = F_V + k1
    cA = 2.0 * F_V * p.cA0 / (b + np.sqrt(b**2 + 4.0 * k3 * F_V * p.cA0))
    cB = k1 * cA / (F_V + k2)
    r1, r2, r3 = k1 * cA, k2 * cB, k3 * cA**2
    cC = r2 / F_V
    cD = 0.5 * r3 / F_V

    heat = r1 * p.dH_AB + r2 * p.dH_BC + r3 * p.dH_AD          # kJ/(L·sa)
    q_wall = p.VR * heat - p.rho * p.Cp * p.VR * F_V * (p.T0 - T)  # kJ/sa
    TK = T + q_wall / (p.kw * p.AR)

    x = np.stack([cA, cB, cC, cD, T, TK], axis=-1)
    return x, q_wall


def specific_energy(Q_K, F_V, cB, p: ReactorParams):
    """|Q_K| / (F/V · VR · cB)  [kJ/mol B] — üretilen mol B başına ceket ısı yükü."""
    return np.abs(Q_K) / (F_V * p.VR * cB)


# ---------------------------------------------------------------------------
# Ana harita
# ---------------------------------------------------------------------------
@dataclass
class FVTMap:
    F_V: np.ndarray          # (nF,)
    T: np.ndarray            # (nT,)
    x: np.ndarray            # (nT, nF, 6)
    Q_K: np.ndarray          # (nT, nF)
    energy: np.ndarray       # (nT, nF)  kJ/mol B
    selectivity: np.ndarray  # cB / (cA0 − cA)
    yield_B: np.ndarray      # cB / cA0
    reachable: np.ndarray    # bool, Q_K sınırlar içinde
    stable: np.ndarray       # bool, sabit girdide yerel kararlılık

    def _argbest(self, field: np.ndarray, maximize: bool) -> tuple[int, int]:
        z = np.where(self.reachable, field, -np.inf if maximize else np.inf)
        flat = np.argmax(z) if maximize else np.argmin(z)
        return np.unravel_index(flat, z.shape)

    def argmax_cB(self) -> tuple[int, int]:
        return self._argbest(self.x[..., 1], maximize=True)

    def argmin_energy(self) -> tuple[int, int]:
        return self._argbest(self.energy, maximize=False)

    def point(self, idx: tuple[int, int]) -> dict[str, float]:
        i, j = idx
        cA, cB, cC, cD, T, TK = self.x[i, j]
        return dict(F_V=self.F_V[j], T=T, cA=cA, cB=cB, cC=cC, cD=cD, TK=TK,
                    Q_K=self.Q_K[i, j], energy=self.energy[i, j],
                    selectivity=self.selectivity[i, j], stable=bool(self.stable[i, j]))


def map_fv_T(F_V_grid, T_grid, p: ReactorParams, limits: Limits) -> FVTMap:
    F_V_grid, T_grid = np.asarray(F_V_grid, float), np.asarray(T_grid, float)
    FV, TT = np.meshgrid(F_V_grid, T_grid)
    x, Q = steady_state_at_T(FV, TT, p)
    cA, cB = x[..., 0], x[..., 1]

    reachable = (Q >= limits.Q_K_min) & (Q <= limits.Q_K_max)
    stable = np.empty(FV.shape, bool)
    for idx in np.ndindex(FV.shape):
        stable[idx] = is_stable(x[idx], np.array([FV[idx], Q[idx]]), p)

    return FVTMap(
        F_V=F_V_grid, T=T_grid, x=x, Q_K=Q,
        energy=specific_energy(Q, FV, cB, p),
        selectivity=cB / (p.cA0 - cA),
        yield_B=cB / p.cA0,
        reachable=reachable, stable=stable,
    )


# ---------------------------------------------------------------------------
# İkincil harita: verilen (F/V, Q_K) için tüm kararlı durumlar
# ---------------------------------------------------------------------------
def _roots_on_curve(F_V: float, Q_K: float, T_scan: np.ndarray, q_curve: np.ndarray,
                    p: ReactorParams) -> list[np.ndarray]:
    g = q_curve - Q_K
    roots: list[float] = list(T_scan[g == 0.0])
    for i in np.where(g[:-1] * g[1:] < 0)[0]:
        roots.append(brentq(lambda T: steady_state_at_T(F_V, T, p)[1] - Q_K,
                            T_scan[i], T_scan[i + 1], xtol=1e-10))
    return [steady_state_at_T(F_V, T, p)[0] for T in sorted(roots)]


def steady_states_for_inputs(F_V: float, Q_K: float, p: ReactorParams,
                             T_scan: np.ndarray) -> list[np.ndarray]:
    """Sabit girdilerde T_scan aralığındaki tüm kararlı durumlar (T'ye göre sıralı)."""
    _, q_curve = steady_state_at_T(F_V, T_scan, p)
    return _roots_on_curve(F_V, Q_K, T_scan, q_curve, p)


@dataclass
class FVQKMap:
    F_V: np.ndarray          # (nF,)
    Q_K: np.ndarray          # (nQ,)
    n_ss: np.ndarray         # (nQ, nF) kararlı durum sayısı
    n_stable: np.ndarray     # (nQ, nF) kararlı (stable) olanların sayısı
    cB_stable: np.ndarray    # (nQ, nF) kararlı dallardaki en yüksek cB (yoksa NaN)
    T_stable: np.ndarray     # (nQ, nF) o dalın T'si
    rows: np.ndarray         # uzun format: F_V, Q_K, idx, cA, cB, cC, cD, T, TK, stable


def map_fv_qk(F_V_grid, Q_K_grid, p: ReactorParams, T_scan: np.ndarray) -> FVQKMap:
    F_V_grid, Q_K_grid = np.asarray(F_V_grid, float), np.asarray(Q_K_grid, float)
    shape = (len(Q_K_grid), len(F_V_grid))
    n_ss = np.zeros(shape, int)
    n_stable = np.zeros(shape, int)
    cB_st = np.full(shape, np.nan)
    T_st = np.full(shape, np.nan)
    rows = []

    for j, fv in enumerate(F_V_grid):
        _, q_curve = steady_state_at_T(fv, T_scan, p)
        for i, qk in enumerate(Q_K_grid):
            sols = _roots_on_curve(fv, qk, T_scan, q_curve, p)
            n_ss[i, j] = len(sols)
            for k, xs in enumerate(sols):
                st = is_stable(xs, np.array([fv, qk]), p)
                rows.append([fv, qk, k, *xs, float(st)])
                if st:
                    n_stable[i, j] += 1
                    if np.isnan(cB_st[i, j]) or xs[1] > cB_st[i, j]:
                        cB_st[i, j], T_st[i, j] = xs[1], xs[4]

    return FVQKMap(F_V=F_V_grid, Q_K=Q_K_grid, n_ss=n_ss, n_stable=n_stable,
                   cB_stable=cB_st, T_stable=T_st, rows=np.array(rows))
