import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cstr import load_config, rhs  # noqa: E402
from cstr.closed_loop import SimBatch, run_open_loop, run_pid  # noqa: E402
from cstr.disturbances import CLASSES, FAULT_TYPES, generate, quiet  # noqa: E402
from cstr.energy_opt import EnergyModel  # noqa: E402
from cstr.identification import FOPDT, StepData, fit_fopdt, simc_pid  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.pid import DiscretePID, PIDParams  # noqa: E402
from cstr.scenario import nominal_point, on_bound, operating_points  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def nom(cfg):
    return nominal_point(cfg)


def _pi(cfg, Kc=800.0, Ti=323 / 3600):
    return PIDParams(Kc=Kc, Ti=Ti, Td=0.0, N=cfg.control.deriv_N, Ts=cfg.control.Ts)


# --- PID ---------------------------------------------------------------------
def test_pid_bumpless_start(cfg):
    pid = DiscretePID(_pi(cfg), n=3)
    pid.reset(r=114.0, y0=114.0, u0=-1113.5)
    u, v = pid.step(114.0, np.full(3, 114.0), -9000.0, 0.0)
    np.testing.assert_allclose(u, -1113.5)


def test_pid_antiwindup_limits_integrator(cfg):
    """Uzun doyumda integratör sınırlı kalır; geri hesaplama olmadan (Tt→∞) sınırsız büyür."""
    pp = _pi(cfg)
    pid_aw = DiscretePID(pp)
    pid_no = DiscretePID(PIDParams(pp.Kc, pp.Ti, 0.0, pp.N, pp.Ts, Tt=1e9))
    for pid in (pid_aw, pid_no):
        pid.reset(114.0, 114.0, -100.0)
        for _ in range(500):                     # sürekli +2 °C hata -> üst sınırda (0) doyum
            u, v = pid.step(116.0, np.array([114.0]), -9000.0, 0.0)
        assert u[0] == 0.0
    assert abs(pid_aw.I[0]) < 3 * pp.Kc * 2.0    # sınır yakınında
    # windup: anti-windup yokken I her adımda Kc·Ts/Ti·e büyür -> 500 adımda ≈ 31·Kc
    assert pid_no.I[0] == pytest.approx(-100.0 + 500 * pp.Kc * pp.Ts / pp.Ti * 2.0, rel=1e-6)   # I0 = u0 (r = y0)
    assert pid_no.I[0] > 20 * pp.Kc


def test_pid_antiwindup_recovery_overshoot(cfg, nom):
    """Doyumdan çıkışta aşım, anti-windup ile belirgin şekilde küçük."""
    p, lim, ctl = cfg.reactor, cfg.limits, cfg.control
    N = int(round(1.0 / ctl.Ts))
    prof = quiet(N, ctl.Ts, p)
    prof.T0 = prof.T0.copy()
    prof.T0[: N // 3] -= 6.0                      # 20 dk boyunca büyük besleme düşüşü -> üst sınırda doyum
    pp = simc_pid(FOPDT(2.8e-3, 323 / 3600, 43 / 3600, 0, 0), 2 * 48 / 3600, ctl.Ts, ctl.deriv_N)
    res = {}
    for tag, P_ in (("aw", pp), ("no", PIDParams(pp.Kc, pp.Ti, 0.0, pp.N, pp.Ts, Tt=1e9))):
        sim = run_pid(nom, P_, [prof], p, lim, ctl.dt_int)
        res[tag] = (sim.x[0, N // 3:, 4] - nom.T_sp).max()
    assert res["aw"] < 0.5 * res["no"]


# --- Benzetim ------------------------------------------------------------------
def test_rk4_matches_lsoda(cfg, nom):
    p, lim, ctl = cfg.reactor, cfg.limits, cfg.control
    N = 60
    u = np.full(N, nom.Q_K0)
    u[5:] -= 300.0
    sim = run_open_loop(nom, u, [quiet(N, ctl.Ts, p)], p, lim, ctl.Ts, ctl.dt_int)
    x = nom.x0.copy()
    for k in range(N):
        x = solve_ivp(lambda t, z: rhs(t, z, np.array([nom.F_V, u[k]]), p), (0, ctl.Ts), x,
                      method="LSODA", rtol=1e-10, atol=1e-12).y[:, -1]
    np.testing.assert_allclose(sim.x[0, -1], x, atol=1e-6)


def test_closed_loop_quiet_stays_at_steady_state(cfg, nom):
    p, lim, ctl = cfg.reactor, cfg.limits, cfg.control
    N = int(round(0.5 / ctl.Ts))
    sim = run_pid(nom, _pi(cfg), [quiet(N, ctl.Ts, p)], p, lim, ctl.dt_int)
    assert np.max(np.abs(sim.x[0, :, 4] - nom.T_sp)) < 1e-6
    assert np.max(np.abs(sim.u[0] - nom.Q_K0)) < 1e-3


# --- Tanılama ------------------------------------------------------------------
def test_fopdt_fit_recovers_synthetic(cfg):
    Ts = cfg.control.Ts
    true = FOPDT(K=2.8e-3, tau=320 / 3600, theta=40 / 3600, y0=114.0, rmse=0)
    t = np.arange(181) * Ts
    rng = np.random.default_rng(0)
    data = []
    for du in (-500.0, 500.0):
        y = true.response(t[:-1], 6 * Ts, du) + 0.05 * rng.standard_normal(180)
        data.append(StepData(t, y, y, 6 * Ts, du, 114.0))
    f = fit_fopdt(data)
    assert f.K == pytest.approx(true.K, rel=0.03)
    assert f.tau == pytest.approx(true.tau, rel=0.08)
    assert f.theta == pytest.approx(true.theta, abs=12 / 3600)


# --- Bozucular -----------------------------------------------------------------
def test_seed_reproducible_and_disjoint(cfg):
    p, ctl, ds = cfg.reactor, cfg.control, cfg.disturbances
    a = generate(2000, 500, ctl.Ts, ds, p, ctl.noise_sigma, "fault")
    b = generate(2000, 500, ctl.Ts, ds, p, ctl.noise_sigma, "fault")
    for k in ("T0", "cA0", "kappa", "noise"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    assert a.fault == b.fault
    assert not set(cfg.seeds.train) & set(cfg.seeds.test)
    assert set(cfg.identification.seeds) <= set(cfg.seeds.train)


def test_channel_masking_keeps_realizations(cfg):
    """Bir kanalı kapatmak diğer kanalların gerçekleşmesini değiştirmez."""
    p, ctl, ds = cfg.reactor, cfg.control, cfg.disturbances
    full = generate(1003, 1440, ctl.Ts, ds, p, ctl.noise_sigma, "normal")
    only_cA0 = generate(1003, 1440, ctl.Ts, ds, p, ctl.noise_sigma, channels=("cA0_ou", "cA0_step"))
    np.testing.assert_array_equal(full.cA0, only_cA0.cA0)
    np.testing.assert_array_equal(full.noise, only_cA0.noise)
    assert np.all(only_cA0.T0 == p.T0) and np.all(only_cA0.kappa == 1.0)


def test_normal_class_envelope_and_kappa(cfg):
    p, ctl, ds = cfg.reactor, cfg.control, cfg.disturbances
    for s in cfg.seeds.train:
        pr = generate(s, 1440, ctl.Ts, ds, p, ctl.noise_sigma, "normal")
        assert np.max(np.abs(pr.T0 - p.T0)) <= ds.T0_envelope + 1e-12
        assert pr.kappa.min() >= ds.kappa_normal_min - 1e-12
        assert pr.fault == {}


def test_fault_class_exactly_one_event(cfg):
    p, ctl, ds = cfg.reactor, cfg.control, cfg.disturbances
    types = set()
    for s in range(3000, 3040):
        nrm = generate(s, 1440, ctl.Ts, ds, p, ctl.noise_sigma, "normal")
        flt = generate(s, 1440, ctl.Ts, ds, p, ctl.noise_sigma, "fault")
        f = flt.fault
        types.add(f["type"])
        assert f["type"] in FAULT_TYPES
        assert ds.fault_t_min <= f["t_start"] + ctl.Ts and f["t_end"] <= ctl.duration
        win = (np.arange(1440) * ctl.Ts >= f["t_start"]) & (np.arange(1440) * ctl.Ts < f["t_end"])
        if f["type"] == "cooling_loss":
            assert np.allclose(flt.kappa[win], np.minimum(nrm.kappa[win], f["value"]))
            np.testing.assert_array_equal(flt.T0, nrm.T0)
        else:
            assert ds.fault_pre_drop_min <= f["value"] <= ds.fault_pre_drop_max
            np.testing.assert_allclose(nrm.T0[win] - flt.T0[win], f["value"])
            np.testing.assert_array_equal(flt.T0[~win], nrm.T0[~win])
    assert types == set(FAULT_TYPES)


# --- Metrikler -----------------------------------------------------------------
def test_metrics_on_synthetic_series(cfg, nom):
    p = cfg.reactor
    N, Ts = 4, 0.25
    x = np.tile(nom.x0, (1, N + 1, 1))
    x[0, :, 4] = nom.T_sp + np.array([0.0, 1.0, -2.0, 0.0, 0.5])
    v = np.array([[-500.0, 10.0, -9500.0, -500.0]])
    u = np.clip(v, -9000.0, 0.0)
    sim = SimBatch(t=np.arange(N + 1) * Ts, x=x, u=u, v=v, y=x[:, :-1, 4], u_lo=np.full((1, N), -9000.0),
                   u_hi=0.0, T0=np.full((1, N), p.T0), cA0=np.full((1, N), p.cA0), kappa=np.ones((1, N)),
                   seeds=[0], op=nom, faults=[{}])
    em = EnergyModel(20.0, 0.8)
    m = run_metrics(sim, p, em, 100.0, cfg.safety)[0]
    assert m["max_abs_err"] == pytest.approx(2.0)
    assert m["IAE"] == pytest.approx(Ts * (0.5 + 1.5 + 1.0 + 0.25))
    assert m["sat_hi_frac"] == pytest.approx(0.25) and m["sat_lo_frac"] == pytest.approx(0.25)
    P = nom.F_V * p.VR * nom.x0[1]
    Q_pre = nom.F_V * p.VR * p.rho * p.Cp * (p.T0 - 20.0) * 0.2
    assert m["E"] == pytest.approx((Q_pre + np.abs(u).mean()) / P, rel=1e-9)
    assert not m["success"]


def test_on_bound_detects_zero_margin(cfg):
    pts = {op.name: op for op in operating_points(cfg)}
    assert on_bound(pts["pay_0"], cfg)
    assert not any(on_bound(op, cfg) for n, op in pts.items() if n != "pay_0")
