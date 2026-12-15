"""Kural tabanlı denetleyici (API'siz). LLM ajanıyla aynı gözlemi kullanır.

Kural: ölçülen T0'da hedef pay_°C = target_C (+ boost_C, güvenlik tetikleyicisi aktifse).
pay_°C(T0) = pay_°C,nom + (T0 − T0_nom) olduğundan raydan c* = hedef − (T0 − T0_nom) noktası seçilir.
Mevcut hedefin tahmini payı hedef ± hyst_C bandının içindeyse ve güvenlik tetikleyicisi yoksa beklenir.
Arıza tepkisi (ör. ön ısıtıcı arızasında T0 düşüşü) aynı kuraldan çıkar: c* büyür; ray yetmezse güvenlik
katmanı F/V'yi ve T_sp'yi kısar (üretim koruması askıya alınabilir).
"""
from __future__ import annotations

from .base import Decision, Observation, Supervisor
from .predictor import Predictor


class RuleSupervisor(Supervisor):
    name = "rule"

    def __init__(self, predictor: Predictor, target_C: float, hyst_C: float, boost_C: float):
        self.pr, self.target_C, self.hyst_C, self.boost_C = predictor, target_C, hyst_C, boost_C

    def config(self) -> dict:
        return {"name": self.name, "target_C": self.target_C, "hyst_C": self.hyst_C, "boost_C": self.boost_C}

    def default_target(self, obs: Observation) -> float:
        """Kuralın kendi hedef payı (güvenlik tetikleyicisinde boost'lu)."""
        return self.target_C + (self.boost_C if obs.safety_active else 0.0)

    def decide(self, obs: Observation) -> Decision | None:
        return self.decide_target(obs, self.default_target(obs))

    def decide_target(self, obs: Observation, target: float) -> Decision | None:
        """Verilen hedef payla kural kararı (hibritte hedef pay danışmandan gelir; bant ve ray mantığı aynı)."""
        T0 = obs.trends["short"]["T0_mean"]
        cur = obs.current_prediction["margin_C_hat"]
        if not obs.safety_active and abs(cur - target) <= self.hyst_C:
            return None
        c_star = target - (T0 - self.pr.p.T0)
        c, F_V, T_sp = self.pr.rail_point(c_star)
        why = (f"tahmini pay {cur:.2f} °C, hedef {target:.2f} °C"
               + (" (güvenlik tetikleyicisi: " + ", ".join(obs.triggers) + ")" if obs.safety_active else "")
               + f"; ray c = {c:.1f} °C (nominal T0) seçildi")
        return Decision(F_V=float(F_V), T_sp=float(T_sp), rationale=why, meta={"rail_c": float(c),
                                                                               "c_star": float(c_star)})
