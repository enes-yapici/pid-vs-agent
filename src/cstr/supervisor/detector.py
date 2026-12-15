"""Arıza belirtisi dedektörü (Aşama 3c). Plan: docs/plan_hibrit.md §1.

Girdi YALNIZCA runner'ın izleme sinyalleridir (ölçülen T0, PID doyumu, sapma, gözlenen/tahmini pay). Arıza türü,
başlangıç zamanı, κ, cA0 ve tohum dedektöre girmez; yer gerçeği yalnız çevrim dışı metriklerde kullanılır
(`detection_metrics`).

Sinyaller (sig sözlüğündeki tohum başına diziler):
  S1 T0_drop           : T0_short − T0_long < −det_T0_drop_C                (ön ısıtıcı: ani 3–5 °C düşüş)
  S2 T0_below_envelope : T0_short < T0_nom − (T0_envelope + det_T0_below_env_C)   (normal sınıfta imkânsız)
  S3 sat_lo            : sat_lo_short > det_sat_lo_frac                      (soğutma kaybı)
  S4 sat_hi_persist    : sat_hi_mid > det_sat_hi_frac                        (zayıf; yalnız S5/S6 ile)
  S5 err_persist       : |e_mid| > det_err_C                                 (zayıf; yalnız S4/S6 ile)
  S6 margin_mismatch   : |margin_obs_mid − margin_pred| > det_mismatch_C     (zayıf; yalnız S4/S5 ile)
Kalıcılık: her sinyal ardışık det_persist_n örnek sağlanınca "kalıcı" olur.
Alarm  = P1 ∨ P2 ∨ P3 ∨ (P4 ∧ P5) ∨ (P6 ∧ (P4 ∨ P5)).
Kirli (çıkış için)  = alarmla AYNI birleşim kuralı, kalıcılıksız ve eşikler × det_exit_frac (daha sıkı; S2 için zarf
sınırı). Zayıf bir sinyal (ör. S6) tek başına alarm üretmediği gibi tek başına çıkışı da engellemez.
"""
from __future__ import annotations

import numpy as np

SIGNALS = ("T0_drop", "T0_below_envelope", "sat_lo", "sat_hi_persist", "err_persist", "margin_mismatch")


class FaultDetector:
    def __init__(self, hs, T0_nom: float, T0_envelope: float):
        self.hs, self.T0_nom, self.env = hs, float(T0_nom), float(T0_envelope)
        self.count: dict[str, np.ndarray] = {}

    def attach(self, n: int):
        self.count = {s: np.zeros(n, int) for s in SIGNALS}

    def raw(self, sig: dict, scale: float = 1.0) -> dict[str, np.ndarray]:
        """Anlık sinyal koşulları; scale < 1 çıkış (temizlik) denetimi için eşikleri sıkılaştırır."""
        hs = self.hs
        drop = sig["T0_short"] - sig["T0_long"]
        below = self.T0_nom - (self.env + (hs.det_T0_below_env_C if scale >= 1.0 else 0.0))
        return {
            "T0_drop": drop < -hs.det_T0_drop_C * scale,
            "T0_below_envelope": sig["T0_short"] < below,
            "sat_lo": sig["sat_lo_short"] > hs.det_sat_lo_frac * scale,
            "sat_hi_persist": sig["sat_hi_mid"] > hs.det_sat_hi_frac * scale,
            "err_persist": np.abs(sig["e_mid"]) > hs.det_err_C * scale,
            "margin_mismatch": np.abs(sig["margin_obs_mid"] - sig["margin_pred"]) > hs.det_mismatch_C * scale,
        }

    @staticmethod
    def combine(P: dict[str, np.ndarray]) -> np.ndarray:
        weak_pair = P["sat_hi_persist"] & P["err_persist"]
        mism = P["margin_mismatch"] & (P["sat_hi_persist"] | P["err_persist"])
        return P["T0_drop"] | P["T0_below_envelope"] | P["sat_lo"] | weak_pair | mism

    def update(self, sig: dict) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        """Bir örnek ilerlet. Dönüş: (alarm, kalıcı sinyaller, kirli)."""
        R = self.raw(sig)
        for s in SIGNALS:
            self.count[s] = np.where(R[s], self.count[s] + 1, 0)
        P = {s: self.count[s] >= self.hs.det_persist_n for s in SIGNALS}
        dirty = self.combine(self.raw(sig, scale=self.hs.det_exit_frac))
        return self.combine(P), P, dirty


def detection_metrics(alarm_on_k: list[int], fault: dict, Ts: float, max_delay_min: float = 5.0) -> dict:
    """ÇEVRİM DIŞI: alarm başlangıç örnekleri ile yer gerçeği (profile.fault: type, t_start, t_end) karşılaştırması.

    tespit: arıza başlangıcından sonra (ve bitişinden önce) ilk alarm; gecikme dakika cinsinden.
    yanlış alarm: arıza penceresi [t_start, t_end + 30 dk] dışında başlayan alarmlar.
    """
    t_on = [k * Ts for k in alarm_on_k]
    out = dict(n_alarms=len(t_on), detected=None, delay_min=None, detected_in_time=None, n_false_alarms=len(t_on))
    if not fault:
        return out
    ts, te = float(fault["t_start"]), float(fault["t_end"])
    inside = [t for t in t_on if ts <= t <= te]
    late_ok = [t for t in t_on if ts <= t <= te + 0.5]
    out["n_false_alarms"] = len(t_on) - len(late_ok)
    out["detected"] = bool(inside)
    if inside:
        d = (min(inside) - ts) * 60.0
        out["delay_min"] = d
        out["detected_in_time"] = d <= max_delay_min
    else:
        out["detected_in_time"] = False
    return out
