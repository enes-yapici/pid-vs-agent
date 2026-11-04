"""Ayrık PID (Aşama 2) — toplu (vektörize) çalışır.

İdeal (paralel) form, konum biçimi:
    u = Kc·e + I + D,   e = r − y
    D: ölçüm üzerinden türev, birinci derece filtre (Td/N), geri fark ayrıklaştırması:
       D_k = ad·D_{k−1} − bd·(y_k − y_{k−1}),  ad = Td/(Td + N·Ts),  bd = Kc·Td·N/(Td + N·Ts)
    Doyum: u = clip(v, u_lo, u_hi)   (sınırlar zamanla değişebilir)
    Anti-windup (geri hesaplama):  I_{k+1} = I_k + Kc·Ts/Ti·e + Ts/Tt·(u − v)
Başlangıç (sarsıntısız): I_0 = u_0 − Kc·(r − y_0), D_0 = 0.
Tüm zamanlar saat [sa] cinsindendir.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PIDParams:
    Kc: float          # (kJ/sa)/°C
    Ti: float          # sa
    Td: float          # sa (0 -> PI)
    N: float
    Ts: float          # sa
    Tt: float | None = None   # sa, anti-windup izleme sabiti (None -> varsayılan)

    @property
    def Tt_eff(self) -> float:
        Tt = self.Tt if self.Tt is not None else (np.sqrt(self.Ti * self.Td) if self.Td > 0 else self.Ti)
        return max(Tt, self.Ts)   # Ts/Tt ≤ 1: ayrık izleme kararlı kalsın

    def to_json(self, path, **extra) -> None:
        with open(path, "w") as f:
            json.dump({**asdict(self), **extra}, f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path) -> "PIDParams":
        with open(path) as f:
            d = json.load(f)
        return cls(**{k: d[k] for k in ("Kc", "Ti", "Td", "N", "Ts", "Tt")})


class DiscretePID:
    def __init__(self, params: PIDParams, n: int = 1):
        self.p = params
        self.n = n
        Td, N, Ts = params.Td, params.N, params.Ts
        self._ad = Td / (Td + N * Ts) if Td > 0 else 0.0
        self._bd = params.Kc * Td * N / (Td + N * Ts) if Td > 0 else 0.0
        self._bi = params.Kc * Ts / params.Ti
        self._ar = Ts / params.Tt_eff
        self.I = np.zeros(n)
        self.D = np.zeros(n)
        self.y_prev = np.zeros(n)

    def reset(self, r, y0, u0) -> None:
        r, y0, u0 = (np.broadcast_to(np.asarray(v, float), (self.n,)).copy() for v in (r, y0, u0))
        self.I = u0 - self.p.Kc * (r - y0)
        self.D = np.zeros(self.n)
        self.y_prev = y0

    def step(self, r, y, u_lo, u_hi) -> tuple[np.ndarray, np.ndarray]:
        """Bir örnekleme adımı. Dönüş: (u uygulanan, v doyumsuz istek)."""
        y = np.asarray(y, float)
        e = r - y
        self.D = self._ad * self.D - self._bd * (y - self.y_prev)
        v = self.p.Kc * e + self.I + self.D
        u = np.clip(v, u_lo, u_hi)
        self.I = self.I + self._bi * e + self._ar * (u - v)
        self.y_prev = y
        return u, v
