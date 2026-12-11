"""Denetleyici arayüzü: Observation -> Decision | None.

Gözlem YALNIZCA ölçülebilir/gözlenebilir büyüklükler içerir: ölçülen T, TK, T0 (gürültülü), uygulanan Q̇K,
F/V ve T_sp, PID doyum bayrakları, trendler ve model tabanlı tahminler (nominal cA0 ile).
cA0, κ ve konsantrasyonlar (cA, cB, …) gözleme GİRMEZ (testle doğrulanır). Zaman ve tohum bilgisi
denetleyiciye verilen sözlükte yer almaz (yalnız kayıt başlığında tutulur).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

FORBIDDEN_KEYS = ("cA0", "kappa", "κ", "cA", "cB", "cC", "cD", "seed", "fault")


@dataclass
class Observation:
    # anlık ölçümler / uygulanan değerler
    T: float                 # °C, ölçülen reaktör sıcaklığı
    TK: float                # °C, ölçülen ceket sıcaklığı
    T0: float                # °C, ölçülen besleme sıcaklığı
    Q_K: float               # kJ/sa, son uygulanan ceket ısı yükü
    F_V: float               # 1/sa, uygulanan
    T_sp: float              # °C, uygulanan (rampalı)
    F_V_target: float        # 1/sa, rampanın hedefi
    T_sp_target: float       # °C
    margin_C: float          # °C, gözlenen pay = −ort_kısa(Q̇K) / (ρ·Cp·VR·F/V)
    # PID durumu
    sat_hi_now: bool
    sat_lo_now: bool
    sat_hi_frac_short: float
    sat_lo_frac_short: float
    sat_hi_frac_mid: float
    sat_lo_frac_mid: float
    # trendler: {"short"|"mid"|"long": {e_mean, e_slope_per_min, e_min, e_max, margin_mean, margin_slope_per_min,
    #            margin_min, T0_mean, T0_slope_per_min, T0_min, T0_max}}
    trends: dict
    # tetikleyiciler
    triggers: list
    safety_active: bool
    minutes_since_last_decision: float
    # model tabanlı tahminler (nominal cA0, ölçülen T0'ın kısa pencere ortalaması)
    current_prediction: dict
    candidates: list = field(default_factory=list)
    limits: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decision:
    F_V: float
    T_sp: float
    rationale: str = ""
    meta: dict = field(default_factory=dict)   # örn. kural durumu, LLM kullanım bilgisi
    hold: bool = False   # True: mevcut hedefleri koru (None ile aynı etki), ama gerekçe/meta kayda geçsin


class Supervisor:
    """Taban sınıf. decide() None dönerse mevcut hedefler korunur (güvenlik katmanı yine denetler)."""
    name = "base"

    def decide(self, obs: Observation) -> Decision | None:   # pragma: no cover - arayüz
        raise NotImplementedError

    def decide_batch(self, obs_list: list[Observation]) -> list[Decision | None]:
        return [self.decide(o) for o in obs_list]

    def config(self) -> dict:
        return {"name": self.name}


class HoldSupervisor(Supervisor):
    """Hiçbir öneri yapmaz; yalnızca güvenlik katmanının etkisini izole etmek için."""
    name = "hold"

    def decide(self, obs):
        return None
