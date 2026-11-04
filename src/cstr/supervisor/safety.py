"""Güvenlik katmanı: her öneri (kural ya da LLM) buradan geçer. Güvenlik her zaman önce gelir.

Sıra:
  1. Mutlak sınırlar: F/V ∈ [F_V_min, F_V_max], T_sp ∈ [T_sp_min, T_sp_max]            -> "bounds"
  2. Pay koruması (HER ZAMAN): ölçülen T0'da tahmini pay_°C ≥ margin_guard_C ve Q̇K ≥ Q̇K_min
  3. Üretim koruması (koşullu): P̂ ≥ P_nom; bir güvenlik tetikleyicisi aktifken askıya alınır
     ("production_waived" olarak kayda geçer)
  4. Öneri korumaları sağlamıyorsa izdüşüm: korumaları sağlayan ızgara noktalarından öneriye en yakın olan
     (normalize uzaklık). Üretim + pay birlikte sağlanamıyorsa yalnız pay ("production_infeasible");
     pay da sağlanamıyorsa en büyük paylı nokta ("margin_infeasible").
Değişim hızı limitleri burada değil, Ramp'ta uygulanır (hedef -> uygulanan değer).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..params import SafetyLayerSettings
from .predictor import Predictor


@dataclass
class SafetyResult:
    F_V: float
    T_sp: float
    status: str                      # accepted | clipped | projected
    reasons: list = field(default_factory=list)
    production_waived: bool = False
    predicted: dict = field(default_factory=dict)


class SafetyLayer:
    def __init__(self, predictor: Predictor, sl: SafetyLayerSettings):
        self.pr, self.sl = predictor, sl
        self._dFV = sl.F_V_max - sl.F_V_min
        self._dT = sl.T_sp_max - sl.T_sp_min

    def _checks(self, pred, P_nom):
        m_ok = (pred.margin_C >= self.sl.margin_guard_C) & (pred.Q_K >= self.pr.limits.Q_K_min)
        p_ok = pred.P >= P_nom - 1e-9
        return m_ok, p_ok

    def evaluate(self, F_V: float, T_sp: float, T0_est: float, safety_active: bool) -> SafetyResult:
        sl, P_nom = self.sl, self.pr.P_nom
        reasons = []
        F_c = float(np.clip(F_V, sl.F_V_min, sl.F_V_max))
        T_c = float(np.clip(T_sp, sl.T_sp_min, sl.T_sp_max))
        if (F_c, T_c) != (float(F_V), float(T_sp)):
            reasons.append("bounds")
        pred = self.pr.predict(F_c, T_c, T0_est)
        m_ok, p_ok = (bool(v) for v in self._checks(pred, P_nom))
        prod_needed = sl.production_guard and not safety_active

        if m_ok and (p_ok or not prod_needed):
            waived = sl.production_guard and not p_ok
            if waived:
                reasons.append("production_waived")
            return SafetyResult(F_c, T_c, "clipped" if reasons and reasons != ["production_waived"] else "accepted",
                                reasons, waived, self._pdict(pred))

        # izdüşüm
        if not m_ok:
            reasons.append("margin_guard")
        if prod_needed and not p_ok:
            reasons.append("production_guard")
        G = self.pr.predict_grid(T0_est)
        gm, gp = self._checks(G, P_nom)
        dist = ((G.F_V - F_c) / self._dFV) ** 2 + ((G.T_sp - T_c) / self._dT) ** 2
        mask = gm & gp if prod_needed else gm
        if not mask.any() and prod_needed:
            reasons.append("production_infeasible")
            mask = gm
        if mask.any():
            i = np.unravel_index(np.argmin(np.where(mask, dist, np.inf)), dist.shape)
        else:
            reasons.append("margin_infeasible")
            i = np.unravel_index(np.argmax(G.margin_C), dist.shape)
        F_p, T_p = float(G.F_V[i]), float(G.T_sp[i])
        pred_p = self.pr.predict(F_p, T_p, T0_est)
        waived = sl.production_guard and bool(pred_p.P < P_nom - 1e-9)
        if waived:
            reasons.append("production_waived")
        return SafetyResult(F_p, T_p, "projected", reasons, waived, self._pdict(pred_p))

    @staticmethod
    def _pdict(pred) -> dict:
        f = lambda a: round(float(np.asarray(a)), 4)  # noqa: E731
        return dict(Q_K_hat=f(pred.Q_K), margin_C_hat=f(pred.margin_C), P_hat=f(pred.P), E_hat=f(pred.E))


class Ramp:
    """Hedefe değişim hızı limitiyle yaklaşan uygulanan değerler (toplu)."""

    def __init__(self, F_V0, T_sp0, n: int, rate_F_V: float, rate_T_sp: float, Ts: float):
        self.F_V = np.full(n, float(F_V0))
        self.T_sp = np.full(n, float(T_sp0))
        self.F_V_tgt = self.F_V.copy()
        self.T_sp_tgt = self.T_sp.copy()
        self.dF, self.dT = rate_F_V * Ts, rate_T_sp * Ts

    def step(self):
        self.F_V += np.clip(self.F_V_tgt - self.F_V, -self.dF, self.dF)
        self.T_sp += np.clip(self.T_sp_tgt - self.T_sp, -self.dT, self.dT)
        return self.F_V.copy(), self.T_sp.copy()
