"""Kural tabanlı denetleyici ayarı (yalnız eğitim tohumları) ve koruma eşiği varyantları."""
from __future__ import annotations

import dataclasses

import numpy as np

from ..metrics import run_metrics
from ..params import Config
from .predictor import Predictor
from .rule_based import RuleSupervisor
from .runner import run_supervised
from .safety import SafetyLayer


def with_guard(cfg: Config, guard_C: float) -> Config:
    """margin_guard_C'yi değiştirir; 'pay düşük' güvenlik tetikleyicisi de aynı eşiği izler."""
    return dataclasses.replace(
        cfg, safety_layer=dataclasses.replace(cfg.safety_layer, margin_guard_C=guard_C),
        supervisor=dataclasses.replace(cfg.supervisor, trig_margin_C=guard_C))


def build_layers(cfg: Config, energy, P_nom):
    pr = Predictor(cfg.reactor, energy, P_nom, cfg.limits, cfg.safety_layer, cfg.supervisor)
    return pr, SafetyLayer(pr, cfg.safety_layer)


def _agg(M, P_nom):
    g = lambda k: np.array([m[k] for m in M], float)  # noqa: E731
    return dict(success_rate=float(g("success").mean()), E_mean=float(g("E").mean()),
                P_mean=float(g("P_mean").mean()), P_runs_below_nom=int((g("P_mean") < P_nom).sum()),
                max_err_max=float(g("max_abs_err").max()), sat_hi=float(g("sat_hi_frac").mean()),
                sat_lo=float(g("sat_lo_frac").mean()), decisions=float(g("n_decisions").mean()),
                overrides=float(g("n_safety_override").mean()), waived=float(g("n_production_waived").mean()),
                n_T_sp_changes=float(g("n_T_sp_changes").mean()), n_F_V_changes=float(g("n_F_V_changes").mean()),
                TV_T_sp=float(g("TV_T_sp").mean()), TV_F_V=float(g("TV_F_V").mean()))


def tune_rules(cfg: Config, pid, op, profs, energy, P_nom, targets, hysts, boost_C):
    """Seçim: başarı ≥ min_success_rate VE ort. P ≥ P_nom olanlar arasında en düşük ort. E
    (eşitlikte yüksek başarı, sonra az hedef değişikliği). Uygun aday yoksa en yüksek başarı."""
    pr, sl = build_layers(cfg, energy, P_nom)
    rows = []
    for tc in targets:
        for hy in hysts:
            sim = run_supervised(op, pid, profs, cfg, RuleSupervisor(pr, tc, hy, boost_C), pr, sl, "normal")
            rows.append(dict(target_C=tc, hyst_C=hy, **_agg(run_metrics(sim, cfg.reactor, energy, P_nom,
                                                                        cfg.safety, "normal"), P_nom)))
    feas = [r for r in rows if r["success_rate"] >= cfg.safety.min_success_rate and r["P_mean"] >= P_nom]
    key = lambda r: (round(r["E_mean"], 6), -r["success_rate"], r["n_T_sp_changes"] + r["n_F_V_changes"])  # noqa
    best = min(feas, key=key) if feas else max(rows, key=lambda r: (r["success_rate"], -r["E_mean"]))
    return rows, best, bool(feas)
