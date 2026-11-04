"""Tohumlu bozucu ve ölçüm gürültüsü üreteci (Aşama 2).

Her tohum için np.random.SeedSequence(seed) yedi bağımsız akışa bölünür:
  0: T0   1: cA0   2: κ normal   3: T ölçüm gürültüsü   4: arıza olayı
  5: TK ölçüm gürültüsü   6: T0 ölçüm gürültüsü   (Aşama 3: denetleyici ölçümleri; PID'i etkilemez)
Yeni kanal eklenirken yeni bir spawn indeksi kullanılır; mevcut indeksler asla yeniden sıralanmaz.
Her kanal her zaman tam olarak üretilir, sonra maskelenir. Bu yüzden aynı tohum, kanal seçimi ne olursa
olsun her kanalda aynı gerçekleşmeyi verir (tek kanal tanısı ile tam senaryo birebir karşılaştırılabilir).

Sınıflar:
  "none"   : bozucu yok (yalnızca ölçüm gürültüsü)
  "normal" : T0 sapması = clip(OU + göreli basamak seviyesi, ±T0_envelope);
             cA0 (OU + basamak, yeni seviye ~ U(−amp, amp)); κ normal olayları ~ U(kappa_normal_min, max)
  "fault"  : normal + koşu başına tam bir arıza olayı, türü eşit olasılıkla:
               "cooling_loss": κ ~ U(fault_cool_kappa_min, max), süre ~ U(fault_cool_dur_min, max)
               "preheater"   : T0'da ani düşüş ~ U(fault_pre_drop_min, max) °C, süre ~ U(fault_pre_dur_min, max)
             (ön ısıtıcı düşüşü zarf sınırının dışında, normal T0'a eklenir)
Kanal adları (channels ile alt küme seçilebilir): T0_ou, T0_step, cA0_ou, cA0_step, kappa_normal, fault
T0_ou ve T0_step birlikte zarfla kırpılır; yalnız biri açıksa o bileşen tek başına kırpılır.

Profiller örnekleme aralıklarında parça parça sabittir (ZOH): değer k, [k·Ts, (k+1)·Ts) aralığına aittir.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .params import DisturbanceSettings, ReactorParams

CHANNELS = ("T0_ou", "T0_step", "cA0_ou", "cA0_step", "kappa_normal", "fault")
CLASSES = {
    "none": (),
    "normal": ("T0_ou", "T0_step", "cA0_ou", "cA0_step", "kappa_normal"),
    "fault": CHANNELS,
}
FAULT_TYPES = ("cooling_loss", "preheater")


@dataclass
class DisturbanceProfile:
    seed: int | None
    Ts: float
    T0: np.ndarray       # (N,)  °C
    cA0: np.ndarray      # (N,)  mol/L
    kappa: np.ndarray    # (N,)  [–], alt sınır = κ·Q_K_min
    noise: np.ndarray    # (N,)  °C, k. örnekteki ölçüm gürültüsü
    channels: tuple[str, ...] = ()
    fault: dict = field(default_factory=dict)   # arıza sınıfında: type, t_start, t_end, value
    noise_TK: np.ndarray | None = None   # (N,) °C, TK ölçüm gürültüsü (denetleyici)
    noise_T0: np.ndarray | None = None   # (N,) °C, T0 ölçüm gürültüsü (denetleyici)

    @property
    def n(self) -> int:
        return len(self.T0)


def _ou(rng, n, dt, sigma, tau):
    """Ornstein-Uhlenbeck, tam ayrıklaştırma, x0 = 0, durağan std = sigma."""
    a = np.exp(-dt / tau)
    xi = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = 0.0
    s = sigma * np.sqrt(1.0 - a * a)
    for k in range(1, n):
        x[k] = a * x[k - 1] + s * xi[k]
    return x


def _event_times(rng, rate, horizon):
    """Poisson süreci olay zamanları (üstel ara süreler)."""
    times, t = [], 0.0
    if rate <= 0:
        return times
    while True:
        t += rng.exponential(1.0 / rate)
        if t >= horizon:
            return times
        times.append(t)


def _level_steps(rng, n, dt, rate, amp):
    """Olay anlarında yeni seviye ~ U(−amp, amp); başlangıç seviyesi 0 (birikimsiz)."""
    x = np.zeros(n)
    for t in _event_times(rng, rate, n * dt):
        x[int(t / dt):] = rng.uniform(-amp, amp)
    return x


def _relative_steps(rng, n, dt, rate, amp, bound):
    """Olay anlarında yeni = eski + U(−amp, amp), seviye ±bound içinde kırpılır; başlangıç 0."""
    x = np.zeros(n)
    level = 0.0
    for t in _event_times(rng, rate, n * dt):
        level = float(np.clip(level + rng.uniform(-amp, amp), -bound, bound))
        x[int(t / dt):] = level
    return x


def _kappa_events(rng, n, dt, rate, dur_min, dur_max, k_min, k_max):
    k = np.ones(n)
    for t in _event_times(rng, rate, n * dt):
        dur = rng.uniform(dur_min, dur_max)
        val = rng.uniform(k_min, k_max)
        i0, i1 = int(t / dt), min(n, int((t + dur) / dt) + 1)
        k[i0:i1] = np.minimum(k[i0:i1], val)
    return k


def _fault_event(rng, n, dt, ds: DisturbanceSettings):
    """Tam bir arıza olayı. Tüm rastgele sayılar türden bağımsız sırayla çekilir (akış kararlılığı)."""
    ftype = FAULT_TYPES[int(rng.integers(len(FAULT_TYPES)))]
    t0 = rng.uniform(ds.fault_t_min, ds.fault_t_max)
    cool_dur = rng.uniform(ds.fault_cool_dur_min, ds.fault_cool_dur_max)
    cool_k = rng.uniform(ds.fault_cool_kappa_min, ds.fault_cool_kappa_max)
    pre_dur = rng.uniform(ds.fault_pre_dur_min, ds.fault_pre_dur_max)
    pre_drop = rng.uniform(ds.fault_pre_drop_min, ds.fault_pre_drop_max)
    kappa, dT0 = np.ones(n), np.zeros(n)
    dur = cool_dur if ftype == "cooling_loss" else pre_dur
    i0, i1 = int(t0 / dt), min(n, int((t0 + dur) / dt))
    if ftype == "cooling_loss":
        kappa[i0:i1] = cool_k
        value = cool_k
    else:
        dT0[i0:i1] = -pre_drop
        value = pre_drop
    info = dict(type=ftype, t_start=i0 * dt, t_end=i1 * dt, value=value)
    return kappa, dT0, info


def generate(seed: int, n: int, Ts: float, ds: DisturbanceSettings, p: ReactorParams,
             noise_sigma: float, disturbance_class: str = "normal",
             channels: tuple[str, ...] | None = None, sigma_TK: float | None = None,
             sigma_T0: float | None = None) -> DisturbanceProfile:
    """disturbance_class ∈ {"none", "normal", "fault"}; channels verilirse sınıf yerine o alt küme kullanılır."""
    active = tuple(CLASSES[disturbance_class] if channels is None else channels)
    unknown = set(active) - set(CHANNELS)
    if unknown:
        raise ValueError(f"bilinmeyen kanal(lar): {sorted(unknown)}")
    r_T0, r_cA0, r_kn, r_noise, r_f, r_nTK, r_nT0 = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(7))

    # Tüm kanallar her zaman üretilir (akış tüketimi sabit), sonra maskelenir.
    T0_ou = _ou(r_T0, n, Ts, ds.T0_ou_sigma, ds.T0_ou_tau)
    T0_st = _relative_steps(r_T0, n, Ts, ds.T0_step_rate, ds.T0_step_amp, ds.T0_envelope)
    cA0_ou = _ou(r_cA0, n, Ts, ds.cA0_ou_sigma, ds.cA0_ou_tau)
    cA0_st = _level_steps(r_cA0, n, Ts, ds.cA0_step_rate, ds.cA0_step_amp)
    k_norm = _kappa_events(r_kn, n, Ts, ds.kappa_rate, ds.kappa_dur_min, ds.kappa_dur_max,
                           ds.kappa_normal_min, ds.kappa_normal_max)
    noise = noise_sigma * r_noise.standard_normal(n)
    k_fault, dT0_fault, f_info = _fault_event(r_f, n, Ts, ds)
    noise_TK = (noise_sigma if sigma_TK is None else sigma_TK) * r_nTK.standard_normal(n)
    noise_T0 = (noise_sigma if sigma_T0 is None else sigma_T0) * r_nT0.standard_normal(n)

    on = lambda c: 1.0 if c in active else 0.0  # noqa: E731
    dT0 = np.clip(on("T0_ou") * T0_ou + on("T0_step") * T0_st, -ds.T0_envelope, ds.T0_envelope)
    T0 = p.T0 + dT0 + on("fault") * dT0_fault
    cA0 = p.cA0 * (1.0 + on("cA0_ou") * cA0_ou + on("cA0_step") * cA0_st)
    kappa = np.ones(n)
    if "kappa_normal" in active:
        kappa = np.minimum(kappa, k_norm)
    if "fault" in active:
        kappa = np.minimum(kappa, k_fault)
    return DisturbanceProfile(seed, Ts, T0, cA0, kappa, noise, active, f_info if "fault" in active else {},
                              noise_TK, noise_T0)


def quiet(n: int, Ts: float, p: ReactorParams) -> DisturbanceProfile:
    """Bozucusuz, gürültüsüz profil."""
    return DisturbanceProfile(None, Ts, np.full(n, p.T0), np.full(n, p.cA0), np.ones(n), np.zeros(n),
                              noise_TK=np.zeros(n), noise_T0=np.zeros(n))


def stack(profiles: list[DisturbanceProfile]) -> dict[str, np.ndarray]:
    return {k: np.stack([getattr(pr, k) for pr in profiles]) for k in ("T0", "cA0", "kappa", "noise")}
