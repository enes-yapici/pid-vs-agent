"""Basamak testiyle model tanılama ve SIMC ayarı (Aşama 2).

FOPDT:  y = y0 + K·Δu·(1 − e^{−t'/τ}),                                t' = t − t_step − θ > 0
SOPDT:  y = y0 + K·Δu·(1 − (τ1·e^{−t'/τ1} − τ2·e^{−t'/τ2}) / (τ1 − τ2)),  τ1 ≥ τ2
SIMC (Skogestad 2003), θ_eff = θ + Ts/2 (ZOH örnekleme gecikmesi):
  FOPDT -> PI :  Kc = τ / (K·(τc + θ)),   τI = min(τ, 4(τc + θ))
  SOPDT -> PID (seri):  Kc' = τ1 / (K·(τc + θ)),  τI' = min(τ1, 4(τc + θ)),  τD' = τ2
  seri -> ideal:  Kc = Kc'(1 + τD'/τI'),  Ti = τI' + τD',  Td = τI'·τD'/(τI' + τD')
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from .closed_loop import OperatingPointSpec, run_open_loop
from .disturbances import generate
from .params import DisturbanceSettings, Limits, ReactorParams
from .pid import PIDParams


@dataclass
class StepData:
    t: np.ndarray        # (N+1,) sa
    y: np.ndarray        # (N,) ölçülen T (örnek anlarında)
    y_true: np.ndarray   # (N+1,) gerçek T
    t_step: float
    du: float
    y0: float


@dataclass
class FOPDT:
    K: float
    tau: float
    theta: float
    y0: float
    rmse: float

    def response(self, t, t_step, du):
        tt = np.maximum(np.asarray(t) - t_step - self.theta, 0.0)
        return self.y0 + self.K * du * (1.0 - np.exp(-tt / self.tau))


@dataclass
class SOPDT:
    K: float
    tau1: float
    tau2: float
    theta: float
    y0: float
    rmse: float

    def response(self, t, t_step, du):
        return _sopdt(np.asarray(t), t_step, du, self.K, self.tau1, self.tau2, self.theta, self.y0)


def _sopdt(t, t_step, du, K, t1, t2, th, y0):
    tt = np.maximum(t - t_step - th, 0.0)
    if abs(t1 - t2) < 1e-9 * max(t1, 1e-12):
        t2 = t1 * (1 - 1e-6)
    shape = 1.0 - (t1 * np.exp(-tt / t1) - t2 * np.exp(-tt / t2)) / (t1 - t2)
    return y0 + K * du * shape


def step_test(op: OperatingPointSpec, du: float, p: ReactorParams, limits: Limits, Ts: float,
              dt_int: float, duration: float, noise_seed: int, noise_sigma: float,
              ds: DisturbanceSettings, n_pre: int = 6) -> StepData:
    """Bozucusuz, gürültülü açık çevrim basamak testi. Basamak n_pre örnek sonra uygulanır."""
    N = int(round(duration / Ts))
    prof = generate(noise_seed, N, Ts, ds, p, noise_sigma, disturbance_class="none")
    u_seq = np.full(N, op.Q_K0)
    u_seq[n_pre:] += du
    sim = run_open_loop(op, u_seq, [prof], p, limits, Ts, dt_int)
    return StepData(sim.t, sim.y[0], sim.x[0, :, 4], n_pre * Ts, du, op.T_sp)


def _as_list(sd):
    return [sd] if isinstance(sd, StepData) else list(sd)


def _joint_fit(data: list[StepData], shape_fn, q0_shared, lb_shared, ub_shared):
    """Ortak (K, zaman sabitleri, θ) + her test için ayrı y0 ile en küçük kareler."""
    n_sh = len(q0_shared)
    y0s = [float(np.mean(sd.y[: max(1, int(round(sd.t_step / (sd.t[1] - sd.t[0]))))])) for sd in data]

    def res(q):
        sh, y0 = q[:n_sh], q[n_sh:]
        return np.concatenate([shape_fn(sd, sh, y0[i]) - sd.y for i, sd in enumerate(data)])

    r = least_squares(res, np.r_[q0_shared, y0s],
                      bounds=(np.r_[lb_shared, [-np.inf] * len(data)], np.r_[ub_shared, [np.inf] * len(data)]))
    return r


def _gain_guess(data):
    return float(np.mean([(np.mean(sd.y[-10:]) - np.mean(sd.y[:5])) / sd.du for sd in data]))


def fit_fopdt(sd) -> FOPDT:
    """Bir ya da birden çok basamak testine ortak FOPDT uydurur."""
    data = _as_list(sd)
    t_end = data[0].t[-2] - data[0].t_step

    def shape(d, q, y0):
        K, tau, th = q
        return FOPDT(K, tau, th, y0, 0).response(d.t[:-1], d.t_step, d.du)

    best = None
    for th0 in (0.0, t_end / 40, t_end / 15):
        r = _joint_fit(data, shape, [_gain_guess(data), t_end / 5, th0],
                       [-np.inf, 1e-5, 0.0], [np.inf, 10 * t_end, t_end / 2])
        if best is None or r.cost < best.cost:
            best = r
    K, tau, th = best.x[:3]
    return FOPDT(K, tau, th, float(np.mean(best.x[3:])), float(np.sqrt(np.mean(best.fun ** 2))))


def fit_sopdt(sd) -> SOPDT:
    """Bir ya da birden çok basamak testine ortak SOPDT uydurur (τ2 = r·τ1, 0 < r ≤ 1)."""
    data = _as_list(sd)
    t_end = data[0].t[-2] - data[0].t_step

    def shape(d, q, y0):
        K, t1, r21, th = q
        return _sopdt(d.t[:-1], d.t_step, d.du, K, t1, r21 * t1, th, y0)

    best = None
    for frac in (0.1, 0.3, 0.6):
        for th0 in (0.0, t_end / 40):
            r = _joint_fit(data, shape, [_gain_guess(data), t_end / 5, frac, th0],
                           [-np.inf, 1e-5, 1e-3, 0.0], [np.inf, 10 * t_end, 1.0, t_end / 2])
            if best is None or r.cost < best.cost:
                best = r
    K, t1, r21, th = best.x[:4]
    return SOPDT(K, t1, r21 * t1, th, float(np.mean(best.x[4:])), float(np.sqrt(np.mean(best.fun ** 2))))


def step_tests_for_point(op: OperatingPointSpec, p: ReactorParams, limits: Limits, Ts: float, dt_int: float,
                         duration: float, step: float, seeds, noise_sigma: float,
                         ds: DisturbanceSettings) -> list[StepData]:
    """Q_K sınırlarının izin verdiği her yönde (±step), her tohum için bir basamak testi."""
    out = []
    for du in (-step, +step):
        if not (limits.Q_K_min <= op.Q_K0 + du <= limits.Q_K_max):
            continue
        for sd_seed in seeds:
            out.append(step_test(op, du, p, limits, Ts, dt_int, duration, sd_seed, noise_sigma, ds))
    return out


def simc_pid(model: SOPDT | FOPDT, tc: float, Ts: float, N: float) -> PIDParams:
    theta = model.theta + Ts / 2.0
    if isinstance(model, SOPDT):
        Kc_s = model.tau1 / (model.K * (tc + theta))
        tI_s = min(model.tau1, 4.0 * (tc + theta))
        tD_s = model.tau2
        return PIDParams(Kc=Kc_s * (1 + tD_s / tI_s), Ti=tI_s + tD_s, Td=tI_s * tD_s / (tI_s + tD_s), N=N, Ts=Ts)
    Kc = model.tau / (model.K * (tc + theta))
    return PIDParams(Kc=Kc, Ti=min(model.tau, 4.0 * (tc + theta)), Td=0.0, N=N, Ts=Ts)


def effective_theta(model: SOPDT | FOPDT, Ts: float) -> float:
    return model.theta + Ts / 2.0


def model_dict(m) -> dict:
    return asdict(m)
