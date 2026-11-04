"""Van de Vusse ceketli CSTR modeli (Klatt & Engell, 1998).

Durum vektörü  x = [cA, cB, cC, cD, T, TK]   (mol/L ×4, °C ×2)
Girdi vektörü  u = [F/V, Q_K]                (1/sa, kJ/sa)

Reaksiyonlar:  A -k1-> B -k2-> C ,  2A -k3-> D
r3 = k3·cA² A'nın tüketim hızıdır (Engell-Klatt konvansiyonu); D, r3/2 hızıyla oluşur.
cC ve cD, cA, cB, T ve TK denklemlerini etkilemez (sadece izleme amaçlı).
"""
from __future__ import annotations

import numpy as np

from .params import ReactorParams

STATE_NAMES = ("cA", "cB", "cC", "cD", "T", "TK")
INPUT_NAMES = ("F_V", "Q_K")
CORE_IDX = (0, 1, 4, 5)  # literatürdeki 4 temel durum: cA, cB, T, TK


def rate_constants(T: float, p: ReactorParams) -> tuple[float, float, float]:
    TK_abs = T + 273.15
    k1 = p.k10 * np.exp(p.E1 / TK_abs)
    k2 = p.k20 * np.exp(p.E2 / TK_abs)
    k3 = p.k30 * np.exp(p.E3 / TK_abs)
    return k1, k2, k3


def rhs_batch(x: np.ndarray, F_V, Q_K, T0, cA0, p: ReactorParams) -> np.ndarray:
    """Toplu (vektörize) sağ taraf. x: (..., 6); F_V, Q_K, T0, cA0 skaler ya da (...,).

    T0 ve cA0 açıkça verilir (bozucu girdileri); p.T0 / p.cA0 nominal değerlerdir.
    """
    x = np.asarray(x, float)
    cA, cB, cC, cD, T, TK = np.moveaxis(x, -1, 0)
    k1, k2, k3 = rate_constants(T, p)

    r1 = k1 * cA
    r2 = k2 * cB
    r3 = k3 * cA**2

    dcA = F_V * (cA0 - cA) - r1 - r3
    dcB = -F_V * cB + r1 - r2
    dcC = -F_V * cC + r2
    dcD = -F_V * cD + 0.5 * r3

    q_wall = p.kw * p.AR * (TK - T)  # kJ/sa, cekette reaktöre geçen ısı
    dT = (
        F_V * (T0 - T)
        - (r1 * p.dH_AB + r2 * p.dH_BC + r3 * p.dH_AD) / (p.rho * p.Cp)
        + q_wall / (p.rho * p.Cp * p.VR)
    )
    dTK = (Q_K - q_wall) / (p.mK * p.CPK)

    return np.stack([dcA, dcB, dcC, dcD, dT, dTK], axis=-1)


def rhs(t: float, x: np.ndarray, u: np.ndarray, p: ReactorParams) -> np.ndarray:
    """solve_ivp uyumlu sağ taraf; nominal besleme (p.T0, p.cA0) ile rhs_batch."""
    return rhs_batch(x, u[0], u[1], p.T0, p.cA0, p)
