"""Denetleyicili kapalı döngü: Denetleyici -> Güvenlik katmanı -> Rampa -> PID (Aşama 2) -> Reaktör.

Her örnekleme adımı k (Ts = PID örnekleme süresi):
  1. Ölçümler: T (PID'in gördüğü), TK ve T0 (denetleyici; ayrı gürültü akışları)
  2. k ≥ kısa pencere ise tetikleyiciler; periyodik (period) ya da olay (cooldown sonrası) kararı gereken
     tohumlar için Observation -> supervisor.decide_batch -> SafetyLayer.evaluate -> rampa hedefleri
     (öneri yoksa güvenlik katmanı mevcut hedefi yine denetler: "hold" ya da "safety_override")
  3. Rampa (değişim hızı limitleri) -> uygulanan F/V ve T_sp
  4. PID adımı (r = uygulanan T_sp) -> Q̇K
supervisor=None: denetleyici ve güvenlik katmanı yok; doğrudan Aşama 2 run_pid (sabit PID referansı).

İsteğe bağlı denetleyici kancaları (Aşama 3c hibrit için; yoksa eski kod yolu birebir aynı kalır):
  attach(n, Ts)            koşu başında, tohum sayısı ve örnekleme süresiyle (koşu başı durum)
  monitor(k, sig) -> bool[n]  her örnekte (k ≥ kısa pencere), YALNIZCA ölçülebilir izleme sinyalleriyle (pencere
                           istatistikleri + ham ölçümler T/TK/T0 ve önceki örnekte uygulanan Q̇K, F/V); True olan
                           tohumlarda bekleme süresinden bağımsız "forced" karar alınır
  uses_index = True        decide_batch(obs_list, idx=...) ile parti içi konumlar verilir (tohum DEĞİL; LLM'e gitmez)
  run_extras(i) -> dict    koşu sonu ek sayaçlar (sim.extras'a eklenir)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..closed_loop import OperatingPointSpec, SimBatch, run_pid, simulate_sampled
from ..disturbances import DisturbanceProfile
from ..params import Config
from ..pid import DiscretePID, PIDParams
from .base import Observation, Supervisor
from .logging import RunLogger
from .predictor import Predictor
from .safety import Ramp, SafetyLayer

TRIGGERS = ("margin_low", "sat_long", "err_large", "T0_jump")


def _slope_per_min(y, Ts):
    n = len(y)
    if n < 3:
        return 0.0
    t = np.arange(n) * Ts * 60.0
    return float(np.polyfit(t, y, 1)[0])


def run_supervised(op0: OperatingPointSpec, pid_params: PIDParams, profiles: list[DisturbanceProfile],
                   cfg: Config, supervisor: Supervisor | None, predictor: Predictor | None = None,
                   safety: SafetyLayer | None = None, disturbance_class: str = "normal",
                   log_dir: str | Path | None = None, header_extra: dict | None = None,
                   compress_logs: bool = False) -> SimBatch:
    p, lim, ctl = cfg.reactor, cfg.limits, cfg.control
    if supervisor is None:
        return run_pid(op0, pid_params, profiles, p, lim, ctl.dt_int)

    sv, sl = cfg.supervisor, cfg.safety_layer
    Ts = pid_params.Ts
    n, N = len(profiles), profiles[0].n
    ns = max(1, int(round(sv.win_short / Ts)))
    wins = {"short": ns, "mid": int(round(sv.win_mid / Ts)), "long": int(round(sv.win_long / Ts))}
    period_n = int(round(sv.period / Ts))
    cool_n = int(round(sv.cooldown / Ts))
    Kq = p.rho * p.Cp * p.VR

    nTK = np.stack([pr.noise_TK for pr in profiles])
    nT0 = np.stack([pr.noise_T0 for pr in profiles])
    T0_true = np.stack([pr.T0 for pr in profiles])

    Ym, TKm, T0m, U, V, LO = (np.zeros((n, N)) for _ in range(6))
    FVa, TSa = np.zeros((n, N)), np.zeros((n, N))
    safe_act = np.zeros((n, N), bool)
    ramp = Ramp(op0.F_V, op0.T_sp, n, sl.rate_F_V, sl.rate_T_sp, Ts)
    pid = DiscretePID(pid_params, n=n)
    pid.reset(op0.T_sp, op0.T_sp + np.array([pr.noise[0] for pr in profiles]), op0.Q_K0)
    last_dec = np.zeros(n, int)
    loggers = [RunLogger(dict(seed=pr.seed, disturbance_class=disturbance_class, supervisor=supervisor.config(),
                              pid=dict(Kc=pid_params.Kc, Ti=pid_params.Ti, Td=pid_params.Td, Ts=pid_params.Ts),
                              start=dict(F_V=op0.F_V, T_sp=op0.T_sp), **(header_extra or {})))
               for pr in profiles]
    cnt = [dict(n_decisions=0, n_periodic=0, n_event=0, n_hold=0, n_accepted=0, n_clipped=0, n_projected=0,
                n_safety_override=0, n_production_waived=0, n_T_sp_changes=0, n_F_V_changes=0) for _ in range(n)]
    monitor = getattr(supervisor, "monitor", None)
    uses_index = bool(getattr(supervisor, "uses_index", False))
    if hasattr(supervisor, "attach"):
        supervisor.attach(n, Ts)
    if monitor is not None:
        for c in cnt:
            c["n_forced"] = 0
        n_mid, n_long = wins["mid"], wins["long"]

    def signals(k):
        """İzleme sinyalleri (yalnız ölçülebilir: ölçülen T0/T, uygulanan Q̇K/F/V/T_sp, PID doyumu, model tahmini)."""
        s_s, s_m, s_l = slice(k - ns, k), slice(max(0, k - n_mid), k), slice(max(0, k - n_long), k)
        T0s = T0m[:, s_s].mean(axis=1)
        return dict(T0_short=T0s, T0_long=T0m[:, s_l].mean(axis=1),
                    sat_lo_short=(V[:, s_s] < LO[:, s_s]).mean(axis=1),
                    sat_hi_mid=(V[:, s_m] > lim.Q_K_max).mean(axis=1),
                    e_mid=(Ym[:, s_m] - TSa[:, s_m]).mean(axis=1),
                    margin_obs_mid=(-U[:, s_m] / (Kq * FVa[:, s_m])).mean(axis=1),
                    margin_pred=np.asarray(predictor.predict(ramp.F_V, ramp.T_sp, T0s).margin_C, float),
                    # ham örnek değerleri (gözlemci/EKF için): bu örnekteki ölçümler ve [k−1, k] aralığında uygulanan girdiler
                    T_meas=Ym[:, k].copy(), TK_meas=TKm[:, k].copy(), T0_meas=T0m[:, k].copy(),
                    Q_K_prev=U[:, k - 1].copy(), F_V_prev=FVa[:, k - 1].copy())

    def detect(k):
        sl_ = slice(k - ns, k)
        margin = -U[:, sl_].mean(axis=1) / (Kq * ramp.F_V)
        sat = ((V[:, sl_] > lim.Q_K_max) | (V[:, sl_] < LO[:, sl_])).mean(axis=1)
        err = np.abs((Ym[:, sl_] - TSa[:, sl_]).mean(axis=1))
        jump = np.zeros(n)
        if k >= 2 * ns:
            jump = np.abs(T0m[:, k - ns:k].mean(axis=1) - T0m[:, k - 2 * ns:k - ns].mean(axis=1))
        return {"margin_low": margin < sv.trig_margin_C, "sat_long": sat > sv.trig_sat_frac,
                "err_large": err > sv.trig_err, "T0_jump": jump > sv.trig_T0_jump}

    def observe(i, k, trig, safety_active):
        tr = {}
        for name, nw in wins.items():
            s_ = slice(max(0, k - nw), k)
            e = Ym[i, s_] - TSa[i, s_]
            mg = -U[i, s_] / (Kq * FVa[i, s_])
            t0 = T0m[i, s_]
            tr[name] = dict(e_mean=float(e.mean()), e_slope_per_min=_slope_per_min(e, Ts), e_min=float(e.min()),
                            e_max=float(e.max()), margin_mean=float(mg.mean()),
                            margin_slope_per_min=_slope_per_min(mg, Ts), margin_min=float(mg.min()),
                            T0_mean=float(t0.mean()), T0_slope_per_min=_slope_per_min(t0, Ts),
                            T0_min=float(t0.min()), T0_max=float(t0.max()))
        T0_est = tr["short"]["T0_mean"]
        cur = predictor.predict(ramp.F_V_tgt[i], ramp.T_sp_tgt[i], T0_est)
        s_s, s_m = slice(k - ns, k), slice(max(0, k - wins["mid"]), k)
        hi_w, lo_w = V[i] > lim.Q_K_max, V[i] < LO[i]
        return Observation(
            T=float(Ym[i, k]), TK=float(TKm[i, k]), T0=float(T0m[i, k]), Q_K=float(U[i, k - 1]),
            F_V=float(ramp.F_V[i]), T_sp=float(ramp.T_sp[i]), F_V_target=float(ramp.F_V_tgt[i]),
            T_sp_target=float(ramp.T_sp_tgt[i]), margin_C=tr["short"]["margin_mean"],
            sat_hi_now=bool(hi_w[k - 1]), sat_lo_now=bool(lo_w[k - 1]),
            sat_hi_frac_short=float(hi_w[s_s].mean()), sat_lo_frac_short=float(lo_w[s_s].mean()),
            sat_hi_frac_mid=float(hi_w[s_m].mean()), sat_lo_frac_mid=float(lo_w[s_m].mean()),
            trends=tr, triggers=[t for t in TRIGGERS if trig[t][i]], safety_active=bool(safety_active[i]),
            minutes_since_last_decision=float((k - last_dec[i]) * Ts * 60.0),
            current_prediction=safety._pdict(cur), candidates=predictor.candidates(T0_est),
            limits=dict(F_V_min=sl.F_V_min, F_V_max=sl.F_V_max, T_sp_min=sl.T_sp_min, T_sp_max=sl.T_sp_max,
                        rate_T_sp_per_min=sl.rate_T_sp / 60.0, rate_F_V_per_min=sl.rate_F_V / 60.0,
                        margin_guard_C=sl.margin_guard_C, P_nom=predictor.P_nom, T0_nominal=p.T0,
                        production_guard_waivable=True)), T0_est

    def controller(k, y, lo, hi, x):
        Ym[:, k] = y
        TKm[:, k] = x[:, 5] + nTK[:, k]
        T0m[:, k] = T0_true[:, k] + nT0[:, k]
        LO[:, k] = lo
        if k >= ns:
            trig = detect(k)
            sact = trig["margin_low"] | trig["sat_long"]
            safe_act[:, k] = sact
            any_ev = np.any(np.stack([trig[t] for t in TRIGGERS]), axis=0)
            periodic = (k % period_n == 0)
            forced = np.zeros(n, bool) if monitor is None else np.asarray(monitor(k, signals(k)), bool)
            due = np.where(periodic | (any_ev & (k - last_dec >= cool_n)) | forced)[0]
            if len(due):
                obs_T0 = [observe(i, k, trig, sact) for i in due]
                obs_list = [o for o, _ in obs_T0]
                decisions = (supervisor.decide_batch(obs_list, idx=[int(i) for i in due]) if uses_index
                             else supervisor.decide_batch(obs_list))
                for i, (obs, T0_est), d in zip(due, obs_T0, decisions):
                    holding = d is None or d.hold
                    prop = (float(ramp.F_V_tgt[i]), float(ramp.T_sp_tgt[i])) if holding else (d.F_V, d.T_sp)
                    res = safety.evaluate(prop[0], prop[1], T0_est, obs.safety_active)
                    changed = (abs(res.F_V - ramp.F_V_tgt[i]) > 1e-9) or (abs(res.T_sp - ramp.T_sp_tgt[i]) > 1e-9)
                    if holding:
                        status = "safety_override" if changed else "hold"
                    else:
                        status = res.status
                    c = cnt[i]
                    c["n_F_V_changes"] += int(abs(res.F_V - ramp.F_V_tgt[i]) > 1e-9)
                    c["n_T_sp_changes"] += int(abs(res.T_sp - ramp.T_sp_tgt[i]) > 1e-9)
                    ramp.F_V_tgt[i], ramp.T_sp_tgt[i] = res.F_V, res.T_sp
                    kind = "periodic" if periodic else ("forced" if forced[i] else "event")
                    c["n_decisions"] += 1
                    c[f"n_{kind}"] += 1
                    c[f"n_{status}"] += 1
                    c["n_production_waived"] += int(res.production_waived)
                    last_dec[i] = k
                    loggers[i].log_decision(
                        k=int(k), t_min=round(k * Ts * 60.0, 2), kind=kind,
                        triggers=obs.triggers, safety_active=obs.safety_active, observation=obs.to_dict(),
                        proposal=None if holding else dict(F_V=d.F_V, T_sp=d.T_sp),
                        rationale=None if d is None else d.rationale, meta=None if d is None else d.meta,
                        safety=dict(status=status, reasons=res.reasons, production_waived=res.production_waived,
                                    predicted=res.predicted),
                        target=dict(F_V=res.F_V, T_sp=res.T_sp))
        F_V, T_sp = ramp.step()
        u, v = pid.step(T_sp, y, lo, hi)
        U[:, k], V[:, k], FVa[:, k], TSa[:, k] = u, v, F_V, T_sp
        return u, v, F_V, T_sp

    controller.wants_state = True
    sim = simulate_sampled(op0, profiles, controller, p, lim, Ts, ctl.dt_int)

    T = sim.x[:, :, 4]
    out_win = ((T < sl.T_window_min) | (T > sl.T_window_max)).mean(axis=1)
    extras = []
    for i in range(n):
        ex = dict(cnt[i], safety_active_frac=float(safe_act[i, ns:].mean()), T_outside_window_frac=float(out_win[i]),
                  supervisor=supervisor.name)
        if hasattr(supervisor, "run_extras"):
            ex.update(supervisor.run_extras(i))
        extras.append(ex)
        if log_dir is not None:
            loggers[i].write(Path(log_dir) / f"{profiles[i].seed}.jsonl{'.gz' if compress_logs else ''}", summary=ex)
    sim.extras = extras
    return sim
