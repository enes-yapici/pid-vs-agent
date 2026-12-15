"""Ekonomik MPC — hedef (F/V, T_sp) seçen üst katman (Aşama 4). Plan: docs/plan_mpc.md.

Kural/LLM/hibrit ile aynı yerde: denetleyici -> güvenlik katmanı -> rampa -> aynı PID -> reaktör; aynı karar anları.
Karar: tek hamle (ufuk boyunca sabit hedef). Her aday için PID + rampa + reaktör kapalı çevrimi ufuk boyunca toplu
simüle edilir (DiscretePID ve Ramp sınıfları, rk4_step/rhs_batch; nominal cA0, κ = 1 kabulü, gürültüsüz).
Amaç  J = (Σ(Q_pre + |Q̇K|)·Ts + τ·(Q_pre + |Q̇K|)_kd) / (ΣP·Ts + τ·P_kd)  [kJ/mol B]
      + sat_weight·(doyumlu adım oranı) + err_weight·max(0, maks|T − T_sp| − e_max) + hareket cezası.
Kararlı durum kısıtları (sert; güvenlik katmanıyla aynı tanım, kestirilen T0'da): pay ≥ margin_guard_C, Q̇K ≥ Q̇K_min,
P ≥ P_nom (güvenlik tetikleyicisi aktifken askıda). Hiçbir aday sağlamazsa en büyük paylı adaylar arasından seçilir.
Kestirim kolları:
  "nom" : T, TK = son ölçüm; T0 = kısa pencere ortalaması; cA, cB = (uygulanan F/V, ölçülen T)'de nominal kararlı durum
  "ekf" : EKF (estimator.py) her örnekte runner'ın izleme kancasıyla ilerler; MPC başlangıç durumu ve T0 kestirimi oradan
MPC hiçbir zaman zorunlu karar istemez (karar anları kuralla aynı mekanizma).
"""
from __future__ import annotations

import numpy as np

from ..closed_loop import rk4_step
from ..pid import DiscretePID
from ..steady_map import steady_state_at_T
from .base import Decision, Observation, Supervisor
from .estimator import EKF
from .safety import Ramp


class ClosedLoopPredictor:
    """Aday hedefler için PID + rampa + nominal reaktör kapalı çevrim öngörüsü (toplu)."""

    def __init__(self, cfg, predictor, pid_params):
        self.cfg, self.pr, self.pid_params = cfg, predictor, pid_params
        self.p, self.lim, self.sl, self.ms = cfg.reactor, cfg.limits, cfg.safety_layer, cfg.mpc
        self.Ts = pid_params.Ts
        self.n_steps = int(round(self.ms.horizon_min / 60.0 / self.Ts))

    def run(self, x0, u0, y0, F_V0, T_sp0, T0, cand_FV, cand_T, return_traj: bool = False) -> dict:
        p, ms, sl = self.p, self.ms, self.sl
        cand_FV, cand_T = np.asarray(cand_FV, float), np.asarray(cand_T, float)
        m = len(cand_FV)
        pid = DiscretePID(self.pid_params, n=m)
        pid.reset(np.full(m, float(T_sp0)), np.full(m, float(y0)), np.full(m, float(u0)))
        ramp = Ramp(F_V0, T_sp0, m, sl.rate_F_V, sl.rate_T_sp, self.Ts)
        ramp.F_V_tgt[:], ramp.T_sp_tgt[:] = cand_FV, cand_T
        x = np.tile(np.asarray(x0, float), (m, 1))
        h = self.Ts / ms.n_sub
        num, den, n_sat, err = np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m)
        w_pre = self.pr.w_pre * p.VR * (float(T0) - self.pr.energy.T_amb)
        traj = [] if return_traj else None
        for _ in range(self.n_steps):
            F_V, T_sp = ramp.step()
            y = x[:, 4]
            u, v = pid.step(T_sp, y, self.lim.Q_K_min, self.lim.Q_K_max)
            num += F_V * w_pre + np.abs(u)
            den += F_V * p.VR * x[:, 1]
            n_sat += v > self.lim.Q_K_max
            err = np.maximum(err, np.abs(y - T_sp))
            if traj is not None:
                traj.append(np.stack([y, u, F_V, T_sp], axis=1))
            for _ in range(ms.n_sub):
                x = rk4_step(x, h, F_V, u, float(T0), p.cA0, p)
        ss = self.pr.predict(cand_FV, cand_T, float(T0))
        tau = ms.terminal_h
        J_E = (num * self.Ts + tau * ss.E * ss.P) / (den * self.Ts + tau * ss.P)
        out = dict(J_E=J_E, sat_frac=n_sat / self.n_steps, max_err=err, x_end=x)
        if traj is not None:
            out["traj"] = np.stack(traj, axis=1)          # (m, n_steps, 4): T, Q̇K, F/V, T_sp (örnek başında)
        return out


class EconomicMPC(Supervisor):
    uses_index = True

    def __init__(self, cfg, predictor, pid_params, estimator: str = "nom", name: str | None = None):
        if estimator not in ("nom", "ekf"):
            raise ValueError(estimator)
        self.cfg, self.pr, self.estimator = cfg, predictor, estimator
        self.name = name or f"mpc_{estimator}"
        self.sl, self.ms, self.lim, self.p = cfg.safety_layer, cfg.mpc, cfg.limits, cfg.reactor
        self.clp = ClosedLoopPredictor(cfg, predictor, pid_params)
        self.Ts = pid_params.Ts
        ms, sl = self.ms, self.sl
        fv = np.arange(sl.F_V_min, sl.F_V_max + 1e-9, ms.grid_dF_V)
        ts = np.arange(sl.T_sp_min, sl.T_sp_max + 1e-9, ms.grid_dT_sp)
        G = np.array(np.meshgrid(fv, ts)).reshape(2, -1).T
        rail = predictor.rail[:, 1:3]
        self.base_cands = np.unique(np.round(np.vstack([G, rail]), 6), axis=0)
        self.rng_FV, self.rng_T = sl.F_V_max - sl.F_V_min, sl.T_sp_max - sl.T_sp_min
        self.ekf = None

    def config(self) -> dict:
        ms = {k: getattr(self.ms, k) for k in self.ms.__dataclass_fields__}
        return {"name": self.name, "estimator": self.estimator, "mpc": ms}

    # --- gözlemci --------------------------------------------------------------------------
    def attach(self, n: int, Ts: float):
        self.n = n
        if self.estimator == "ekf":
            sv, ctl = self.cfg.supervisor, self.cfg.control
            self.ekf = EKF(self.p, self.ms, Ts, ctl.noise_sigma, sv.meas_sigma_TK, sv.meas_sigma_T0,
                           n_sub=max(1, int(round(Ts / ctl.dt_int))))

    def monitor(self, k: int, sig: dict) -> np.ndarray:
        if self.ekf is not None:
            y = np.stack([sig["T_meas"], sig["TK_meas"], sig["T0_meas"]], axis=1)
            if self.ekf.z is None:
                x, _ = steady_state_at_T(sig["F_V_prev"], sig["T_meas"], self.p)
                self.ekf.init(np.stack([x[:, 0], x[:, 1], sig["T_meas"], sig["TK_meas"], sig["T0_meas"]], axis=1))
            else:
                self.ekf.step(y, sig["F_V_prev"], sig["Q_K_prev"])
        return np.zeros(len(sig["T_meas"]), bool)

    def state_estimate(self, obs: Observation, i: int) -> tuple[np.ndarray, float]:
        """Başlangıç durumu x0 (6) ve T0 kestirimi."""
        if self.estimator == "ekf":
            z = self.ekf.z[i]
            return np.array([z[0], z[1], 0.0, 0.0, z[2], z[3]]), float(z[4])
        x, _ = steady_state_at_T(obs.F_V, obs.T, self.p)
        x = np.array(x, float)
        x[4], x[5] = obs.T, obs.TK
        return x, float(obs.trends["short"]["T0_mean"])

    # --- karar -----------------------------------------------------------------------------
    def _ss_feasible(self, C, T0, safety_active):
        pred = self.pr.predict(C[:, 0], C[:, 1], T0)
        ok = (pred.margin_C >= self.sl.margin_guard_C) & (pred.Q_K >= self.lim.Q_K_min)
        if self.sl.production_guard and not safety_active:
            ok &= pred.P >= self.pr.P_nom - 1e-9
        return ok, pred

    def _evaluate(self, C, x0, obs, T0):
        r = self.clp.run(x0, obs.Q_K, obs.T, obs.F_V, obs.T_sp, T0, C[:, 0], C[:, 1])
        ms = self.ms
        move = ms.move_weight * (np.abs(C[:, 0] - obs.F_V_target) / self.rng_FV
                                 + np.abs(C[:, 1] - obs.T_sp_target) / self.rng_T)
        pen = ms.sat_weight * r["sat_frac"] + ms.err_weight * np.maximum(0.0, r["max_err"] - ms.e_max_C)
        return r["J_E"] + pen + move, r

    def _decide(self, obs: Observation, i: int) -> Decision:
        x0, T0 = self.state_estimate(obs, i)
        ms, sl = self.ms, self.sl
        cur = np.array([[obs.F_V_target, obs.T_sp_target]])
        C = np.vstack([self.base_cands, cur])
        ok, pred = self._ss_feasible(C, T0, obs.safety_active)
        fallback = not ok.any()
        if fallback:                                   # hiçbir aday kararlı durum kısıtlarını sağlamıyor
            ok = pred.margin_C >= np.sort(pred.margin_C)[-10]
        Cf = C[ok]
        J, r = self._evaluate(Cf, x0, obs, T0)
        b = int(np.argmin(J))
        # en iyinin çevresinde ince ızgara
        fv = np.arange(-ms.refine_span_F_V, ms.refine_span_F_V + 1e-9, ms.refine_dF_V) + Cf[b, 0]
        ts = np.arange(-ms.refine_span_T_sp, ms.refine_span_T_sp + 1e-9, ms.refine_dT_sp) + Cf[b, 1]
        R = np.array(np.meshgrid(fv, ts)).reshape(2, -1).T
        R = R[(R[:, 0] >= sl.F_V_min - 1e-9) & (R[:, 0] <= sl.F_V_max + 1e-9)
              & (R[:, 1] >= sl.T_sp_min - 1e-9) & (R[:, 1] <= sl.T_sp_max + 1e-9)]
        if not fallback:
            okR, _ = self._ss_feasible(R, T0, obs.safety_active)
            R = R[okR]
        if len(R):
            JR, rR = self._evaluate(R, x0, obs, T0)
            br = int(np.argmin(JR))
            if JR[br] < J[b]:
                best, J_best, sat, err, JE = R[br], JR[br], rR["sat_frac"][br], rR["max_err"][br], rR["J_E"][br]
            else:
                best, J_best, sat, err, JE = Cf[b], J[b], r["sat_frac"][b], r["max_err"][b], r["J_E"][b]
        else:
            best, J_best, sat, err, JE = Cf[b], J[b], r["sat_frac"][b], r["max_err"][b], r["J_E"][b]
        # mevcut hedef (hareket cezası yok); kararlı durum kısıtını sağlamıyorsa korunamaz
        cur_ok = bool(ok[-1]) and not fallback
        J_cur = float(J[np.where(np.all(Cf == cur[0], axis=1))[0][0]]) if cur_ok else np.inf
        meta = {"mpc": dict(estimator=self.estimator, T0_hat=round(T0, 3), cA_hat=round(float(x0[0]), 4),
                            cB_hat=round(float(x0[1]), 4), n_cand=int(len(Cf) + len(R)), fallback=bool(fallback),
                            J_best=round(float(J_best), 4), J_cur=None if not np.isfinite(J_cur) else round(J_cur, 4),
                            E_pred=round(float(JE), 4), sat_frac_pred=round(float(sat), 4),
                            max_err_pred=round(float(err), 4))}
        if J_best >= J_cur - ms.hold_eps:
            return Decision(F_V=obs.F_V_target, T_sp=obs.T_sp_target, hold=True, meta=meta,
                            rationale=f"MPC: mevcut hedef (J {J_cur:.3f}; en iyi aday {J_best:.3f})")
        return Decision(F_V=float(best[0]), T_sp=float(best[1]), meta=meta,
                        rationale=(f"MPC ({self.estimator}): J {J_best:.3f} (mevcut "
                                   f"{'—' if not np.isfinite(J_cur) else f'{J_cur:.3f}'}); öngörülen doyum "
                                   f"%{100 * sat:.1f}, maks|e| {err:.2f} °C; T0 kestirimi {T0:.2f} °C"
                                   + (" [geri dönüş: kararlı durum kısıtı sağlanamadı]" if fallback else "")))

    def decide_batch(self, obs_list: list[Observation], idx: list[int] | None = None) -> list[Decision]:
        if idx is None:
            raise ValueError("EconomicMPC parti içi konumlara (idx) ihtiyaç duyar")
        return [self._decide(o, i) for o, i in zip(obs_list, idx)]

    def decide(self, obs: Observation):  # pragma: no cover
        raise NotImplementedError("EconomicMPC yalnız runner üzerinden (decide_batch, idx) kullanılır")


def build_mpc(cfg, predictor, pid_params, estimator: str = "nom") -> EconomicMPC:
    return EconomicMPC(cfg, predictor, pid_params, estimator)
