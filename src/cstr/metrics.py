"""Kapalı döngü koşu metrikleri (Aşama 2).

Zaman integralleri: durumlar örnek anlarında trapez kuralıyla; Q_K, T0, cA0 aralık içinde sabit (ZOH).
  E        = (∫Q_pre dt + ∫|Q_K| dt) / ∫P dt              [kJ/mol B],  Q_pre gerçek T0(t) ile
  P        = F/V·VR·cB                                    [mol B/sa]
  verim    = ∫F·cB dt / ∫F·cA0 dt = ∫cB / ∫cA0            (F sabit)
  dönüşüm  = 1 − ∫cA / ∫cA0
  sapma    = gerçek (gürültüsüz) T − T_sp: IAE [°C·sa], ort.|e|, RMSE, maks.|e|
  doyum    = doyumsuz istek v sınır dışındaysa o aralık doymuş sayılır; üst (v > 0) ve alt (v < κ·Q_K_min) ayrı
Başarı (sınıfa göre):
  normal / none : maks.|e| ≤ max_abs_err  VE  üst + alt doyum ≤ max_sat_frac
  fault         : maks.|e| ≤ fault_max_abs_err  (doyum ayrıca raporlanır)
"""
from __future__ import annotations

import numpy as np

from .closed_loop import SimBatch
from .energy_opt import EnergyModel
from .params import ReactorParams, SafetySettings


def _trapz_intervals(z, Ts):
    """(n, N+1) örnek anı değerleri -> (n,) ∫ dt (trapez)."""
    return Ts * (0.5 * (z[:, :-1] + z[:, 1:])).sum(axis=1)


def run_metrics(sim: SimBatch, p: ReactorParams, energy: EnergyModel, P_nom: float,
                safety: SafetySettings, disturbance_class: str = "normal") -> list[dict]:
    Ts = sim.t[1] - sim.t[0]
    H = sim.t[-1]
    op = sim.op
    x = sim.x
    cA, cB, T = x[..., 0], x[..., 1], x[..., 4]

    P = op.F_V * p.VR * cB                                        # (n, N+1)
    int_P = _trapz_intervals(P, Ts)
    w = energy.preheat_weight(p) / (p.T0 - energy.T_amb) if energy.include_preheat else 0.0
    Q_pre = op.F_V * p.VR * w * (sim.T0 - energy.T_amb)           # (n, N): ρCp(1−ε)·F·(T0(t) − T_amb)
    int_Qpre = Ts * Q_pre.sum(axis=1)
    int_QK = Ts * np.abs(sim.u).sum(axis=1)
    int_cA0 = Ts * sim.cA0.sum(axis=1)

    e = T - op.T_sp
    abs_e = np.abs(e)
    IAE = _trapz_intervals(abs_e, Ts)
    sat_hi = (sim.v > sim.u_hi).mean(axis=1)
    sat_lo = (sim.v < sim.u_lo).mean(axis=1)

    out = []
    for i in range(x.shape[0]):
        m = dict(
            point=op.name, margin=op.margin, seed=sim.seeds[i], F_V=op.F_V, T_sp=op.T_sp,
            E=(int_Qpre[i] + int_QK[i]) / int_P[i],
            E_jacket=int_QK[i] / int_P[i], E_pre=int_Qpre[i] / int_P[i],
            P_mean=int_P[i] / H, mol_B=int_P[i],
            P_below_nom_frac=float((P[i] < P_nom).mean()),
            yield_B=_trapz_intervals(cB[i:i + 1], Ts)[0] / int_cA0[i],
            conversion=1.0 - _trapz_intervals(cA[i:i + 1], Ts)[0] / int_cA0[i],
            IAE=IAE[i], mean_abs_err=IAE[i] / H,
            RMSE=float(np.sqrt(np.mean(e[i] ** 2))), max_abs_err=float(abs_e[i].max()),
            sat_hi_frac=float(sat_hi[i]), sat_lo_frac=float(sat_lo[i]),
            sat_total_frac=float(sat_hi[i] + sat_lo[i]),
            QK_mean=float(sim.u[i].mean()), QK_min=float(sim.u[i].min()), QK_max=float(sim.u[i].max()),
            finite=bool(np.all(np.isfinite(x[i]))),
            disturbance_class=disturbance_class,
        )
        fault = (sim.faults[i] if sim.faults else None) or {}
        m.update(fault_type=fault.get("type", ""), fault_value=fault.get("value", np.nan),
                 fault_t_start=fault.get("t_start", np.nan), fault_t_end=fault.get("t_end", np.nan))
        if disturbance_class == "fault":
            m["success"] = bool(m["finite"] and m["max_abs_err"] <= safety.fault_max_abs_err)
        else:
            m["success"] = bool(m["finite"] and m["max_abs_err"] <= safety.max_abs_err
                                and m["sat_total_frac"] <= safety.max_sat_frac)
        out.append(m)
    return out


def tuning_cost(metrics: list[dict], lam: float) -> float:
    """J = ortalama_tohum( ort.|e| + λ · toplam doyum oranı ); kararsız/NaN -> inf."""
    if not all(m["finite"] for m in metrics):
        return float("inf")
    return float(np.mean([m["mean_abs_err"] + lam * m["sat_total_frac"] for m in metrics]))
