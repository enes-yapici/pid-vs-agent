"""Model tabanlı kararlı durum tahmincisi (yazılım sensörü) ve °C-pay rayı.

Tahminler yalnızca gözlenebilir büyüklükler ve nominal cA0 ile yapılır (cA0, κ kullanılmaz):
  steady_state_at_T(F/V, T) nominal T0'da Q̇K_nom ve cB'yi verir. Reaktör enerji denkleminde T0 yalnızca
  F/V·(T0 − T) teriminde göründüğünden:
      Q̇K(T0) = Q̇K_nom − ρ·Cp·VR·F/V·(T0 − T0_nom)   ⇒   pay_°C(T0) = pay_°C,nom + (T0 − T0_nom)
  yani °C cinsinden pay, besleme sıcaklığıyla 1:1 kayar (testle doğrulanır).
  P̂ = F/V·VR·cB (T0'dan bağımsız),  Ê = (Q_pre(T0) + |Q̇K(T0)|) / P̂.

Ray: nominal T0'da pay_°C ≥ c, P ≥ P_nom, Q̇K ≥ Q̇K_min ve güvenlik katmanı sınırları içinde Ê'yi en küçük
yapan (F/V, T) noktası, c ∈ [rail_c_min, rail_c_max]. Aşama 1d rayı kJ/sa payıyla kurulmuştu; Aşama 2,
güvenliği °C payının belirlediğini gösterdi — bu ray onu kullanır.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..energy_opt import EnergyModel
from ..params import Limits, ReactorParams, SafetyLayerSettings, SupervisorSettings
from ..steady_map import steady_state_at_T


@dataclass
class Prediction:
    F_V: np.ndarray
    T_sp: np.ndarray
    Q_K: np.ndarray
    margin_C: np.ndarray
    P: np.ndarray
    E: np.ndarray


class Predictor:
    def __init__(self, p: ReactorParams, energy: EnergyModel, P_nom: float, limits: Limits,
                 sl: SafetyLayerSettings, sv: SupervisorSettings):
        self.p, self.energy, self.P_nom, self.limits, self.sl, self.sv = p, energy, P_nom, limits, sl, sv
        self.k = p.rho * p.Cp * p.VR                                    # kJ/(sa·°C) per (1/sa)
        self.w_pre = p.rho * p.Cp * (1.0 - energy.epsilon) if energy.include_preheat else 0.0
        # izdüşüm / ray ızgarası (nominal T0)
        fv = np.arange(sl.F_V_min, sl.F_V_max + 1e-9, sl.grid_dF_V)
        ts = np.arange(sl.T_sp_min, sl.T_sp_max + 1e-9, sl.grid_dT_sp)
        self.G_FV, self.G_T = np.meshgrid(fv, ts)
        x, Q = steady_state_at_T(self.G_FV, self.G_T, p)
        self.G_Qnom, self.G_cB = Q, x[..., 1]
        self.G_P = self.G_FV * p.VR * self.G_cB
        self.G_mnom = -Q / (self.k * self.G_FV)
        self._build_rail()

    # --- tahmin -------------------------------------------------------------------------
    def _from_nominal(self, F_V, T, Qnom, cB, T0) -> Prediction:
        dT0 = np.asarray(T0, float) - self.p.T0
        Q = Qnom - self.k * F_V * dT0
        P = F_V * self.p.VR * cB
        Q_pre = F_V * self.p.VR * self.w_pre * (np.asarray(T0, float) - self.energy.T_amb)
        return Prediction(F_V, T, Q, -Q / (self.k * F_V), P, (Q_pre + np.abs(Q)) / P)

    def predict(self, F_V, T_sp, T0) -> Prediction:
        F_V, T_sp = np.broadcast_arrays(np.asarray(F_V, float), np.asarray(T_sp, float))
        x, Qnom = steady_state_at_T(F_V, T_sp, self.p)
        return self._from_nominal(F_V, T_sp, Qnom, x[..., 1], T0)

    def predict_grid(self, T0) -> Prediction:
        return self._from_nominal(self.G_FV, self.G_T, self.G_Qnom, self.G_cB, T0)

    # --- ray ---------------------------------------------------------------------------
    def _build_rail(self):
        sv = self.sv
        cs = np.arange(sv.rail_c_min, sv.rail_c_max + 1e-9, sv.rail_c_step)
        pred = self.predict_grid(self.p.T0)
        rows = []
        for c in cs:
            ok = (self.G_mnom >= c) & (self.G_P >= self.P_nom) & (self.G_Qnom >= self.limits.Q_K_min)
            if not ok.any():
                continue
            i = np.unravel_index(np.argmin(np.where(ok, pred.E, np.inf)), ok.shape)
            rows.append((c, self.G_FV[i], self.G_T[i]))
        self.rail = np.array(rows)          # (m, 3): c (nominal T0'da pay_°C alt sınırı), F/V, T

    def rail_point(self, c: float) -> tuple[float, float, float]:
        """c'ye en yakın (ondan küçük olmayan) ray noktası; aralık dışı -> uç nokta."""
        cs = self.rail[:, 0]
        j = int(np.searchsorted(cs, c - 1e-9))
        j = min(max(j, 0), len(cs) - 1)
        return tuple(self.rail[j])

    def candidates(self, T0: float) -> list[dict]:
        """Raydan eşit aralıklı n_candidates nokta, ölçülen T0'da tahminleriyle."""
        idx = np.unique(np.linspace(0, len(self.rail) - 1, self.sv.n_candidates).round().astype(int))
        R = self.rail[idx]
        pr = self.predict(R[:, 1], R[:, 2], T0)
        out = []
        for j in range(len(R)):
            out.append(dict(F_V=round(float(R[j, 1]), 3), T_sp=round(float(R[j, 2]), 3),
                            Q_K_hat=round(float(pr.Q_K[j]), 1), margin_C_hat=round(float(pr.margin_C[j]), 3),
                            P_hat=round(float(pr.P[j]), 2), E_hat=round(float(pr.E[j]), 3),
                            production_ok=bool(pr.P[j] >= self.P_nom - 1e-9),
                            margin_ok=bool(pr.margin_C[j] >= self.sl.margin_guard_C)))
        return out
