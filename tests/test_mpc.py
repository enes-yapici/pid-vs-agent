"""Aşama 4 — ekonomik MPC ve EKF. LLM çağrısı yok. Koşular kısa tutulur (1–2 tohum, ≤ 3 sa)."""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cstr import load_config  # noqa: E402
from cstr.disturbances import generate  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, scenario_energy  # noqa: E402
from cstr.supervisor import (EKF, FORBIDDEN_KEYS, ClosedLoopPredictor, Decision, RuleSupervisor,  # noqa: E402
                             Supervisor, build, build_mpc, read_log, run_supervised)

ROOT = Path(__file__).resolve().parents[1]
SIG_KEYS = {"T0_short", "T0_long", "sat_lo_short", "sat_hi_mid", "e_mid", "margin_obs_mid", "margin_pred",
            "T_meas", "TK_meas", "T0_meas", "Q_K_prev", "F_V_prev"}


@pytest.fixture(scope="module")
def ctx():
    cfg = load_config()
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    rule = RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    return cfg, em, Pn, pr, sl, pid, nominal_point(cfg), rule


def _profiles(cfg, seeds, cls="normal", hours=2.0):
    ctl, sv = cfg.control, cfg.supervisor
    N = int(round(hours / ctl.Ts))
    return [generate(s, N, ctl.Ts, cfg.disturbances, cfg.reactor, ctl.noise_sigma, cls,
                     sigma_TK=sv.meas_sigma_TK, sigma_T0=sv.meas_sigma_T0) for s in seeds]


class _Probe(Supervisor):
    """Kuralı sarar; izleme sinyallerini kaydeder ve (istenirse) bir EKF'yi her örnekte ilerletir."""
    name = "probe"
    uses_index = False

    def __init__(self, inner, ekf=None, perturb=None):
        self.inner, self.ekf, self.perturb, self.rec = inner, ekf, perturb, []

    def attach(self, n, Ts):
        self.rec = []

    def monitor(self, k, sig):
        from cstr.steady_map import steady_state_at_T
        self.rec.append((k, {s: v.copy() for s, v in sig.items()}))
        if self.ekf is not None:
            if self.ekf.z is None:
                x, _ = steady_state_at_T(sig["F_V_prev"], sig["T_meas"], self.ekf.p)
                z0 = np.stack([x[:, 0], x[:, 1], sig["T_meas"], sig["TK_meas"], sig["T0_meas"]], axis=1)
                if self.perturb is not None:
                    z0 = z0 + self.perturb
                self.ekf.init(z0)
                self.zs = [(k, self.ekf.z.copy())]
            else:
                y = np.stack([sig["T_meas"], sig["TK_meas"], sig["T0_meas"]], axis=1)
                self.zs.append((k, self.ekf.step(y, sig["F_V_prev"], sig["Q_K_prev"]).copy()))
        return np.zeros(len(sig["T_meas"]), bool)

    def decide_batch(self, obs_list):
        return self.inner.decide_batch(obs_list)

    def config(self):
        return {"name": self.name}


def _ekf(cfg, pid):
    sv, ctl = cfg.supervisor, cfg.control
    return EKF(cfg.reactor, cfg.mpc, pid.Ts, ctl.noise_sigma, sv.meas_sigma_TK, sv.meas_sigma_T0,
               n_sub=int(round(pid.Ts / ctl.dt_int)))


# --- yapı ve kıyaslanabilirlik ------------------------------------------------------------------
def test_config_and_monitor_signals_are_measurable(ctx):
    cfg, _, _, pr, sl, pid, op, rule = ctx
    assert cfg.mpc.horizon_min > 0 and cfg.mpc.n_sub >= 1
    probe = _Probe(rule)
    run_supervised(op, pid, _profiles(cfg, [1000], "fault", hours=1.0), cfg, probe, pr, sl, "fault")
    keys = set(probe.rec[0][1])
    assert keys == SIG_KEYS and not keys & set(FORBIDDEN_KEYS)
    k, sig = probe.rec[5]
    assert sig["T_meas"].shape == (1,) and np.isfinite(sig["Q_K_prev"]).all()


def test_mpc_never_forces_and_keeps_safety_definition(ctx, tmp_path):
    cfg, em, Pn, pr, sl, pid, op, _ = ctx
    sim = run_supervised(op, pid, _profiles(cfg, [1001], "normal", hours=2.0), cfg, build_mpc(cfg, pr, pid, "nom"),
                         pr, sl, log_dir=tmp_path)
    ex = sim.extras[0]
    assert ex["n_forced"] == 0
    # nom kolu güvenlik katmanıyla aynı T0 ve aynı pay tanımını kullanır -> izdüşüm yok (geri dönüş hariç)
    dec = read_log(tmp_path / "1001.jsonl")["decisions"]
    for d in dec:
        if d["safety"]["status"] == "projected":
            assert d["meta"]["mpc"]["fallback"]
    assert all(d["safety"]["predicted"]["margin_C_hat"] >= cfg.safety_layer.margin_guard_C - 1e-6 for d in dec)
    assert {d["meta"]["mpc"]["estimator"] for d in dec} == {"nom"}


# --- EKF -------------------------------------------------------------------------------------------
def test_ekf_tracks_T0_step_and_states(ctx):
    """Ön ısıtıcı benzeri T0 düşüşünde (tohum 1002, arıza) EKF'nin T0 kestirimi gerçeği izler; T ve TK hatası küçük."""
    cfg, _, _, pr, sl, pid, op, rule = ctx
    profs = _profiles(cfg, [1002], "fault", hours=3.0)
    probe = _Probe(rule, ekf=_ekf(cfg, pid))
    sim = run_supervised(op, pid, profs, cfg, probe, pr, sl, "fault")
    ks = np.array([k for k, _ in probe.zs])
    Z = np.stack([z[0] for _, z in probe.zs])
    T0_true, X = sim.T0[0, ks], sim.x[0, ks]
    late = ks * cfg.control.Ts > 0.25
    assert np.abs(Z[late, 4] - T0_true[late]).mean() < 0.15
    f = profs[0].fault
    k0 = int(round(f["t_start"] / cfg.control.Ts))
    after = (ks > k0 + 12) & (ks < k0 + 120)                 # düşüşten 2 dk sonra -> 20 dk
    assert np.abs(Z[after, 4] - T0_true[after]).max() < 0.6
    assert np.abs(Z[late, 2] - X[late, 4]).mean() < 0.1 and np.abs(Z[late, 3] - X[late, 5]).mean() < 0.15
    assert np.all(np.linalg.eigvalsh(probe.ekf.P) > -1e-9)   # kovaryans PSD


def test_ekf_converges_from_wrong_concentrations(ctx):
    """Bozucusuz koşuda (nominal cA0) yanlış başlatılmış cA, cB kestirimleri gerçeğe yakınsar."""
    cfg, _, _, pr, sl, pid, op, rule = ctx
    profs = _profiles(cfg, [1003], "none", hours=2.0)
    probe = _Probe(rule, ekf=_ekf(cfg, pid), perturb=np.array([[0.3, -0.15, 0.0, 0.0, 0.0]]))
    sim = run_supervised(op, pid, profs, cfg, probe, pr, sl, "none")
    ks = np.array([k for k, _ in probe.zs])
    Z = np.stack([z[0] for _, z in probe.zs])
    X = sim.x[0, ks]
    e0 = np.abs(Z[0, :2] - X[0, :2])
    late = ks * cfg.control.Ts > 1.0
    eL = np.abs(Z[late, :2] - X[late, :2]).mean(axis=0)
    assert np.all(eL < 0.25 * e0) and eL[1] < 0.02


# --- öngörü ----------------------------------------------------------------------------------------
class _StepOnce(Supervisor):
    """İlk kararda verilen hedefe geçer, sonra hep korur; karar anındaki gözlemi ve gerçek durumu saklar."""
    name = "step_once"

    def __init__(self, target):
        self.target, self.first = target, None

    def decide_batch(self, obs_list):
        if self.first is None:
            self.first = obs_list[0]
            return [Decision(F_V=self.target[0], T_sp=self.target[1])]
        return [None]


def test_closed_loop_predictor_matches_simulation(ctx):
    """Bozucusuz koşuda, gerçek durumdan başlatılan öngörü, aynı hedef değişiminin kapalı çevrim yörüngesine yakın."""
    cfg, _, _, pr, sl, pid, op, _ = ctx
    cfg2 = dataclasses.replace(cfg, supervisor=dataclasses.replace(cfg.supervisor, period=1.0))  # 1 sa'te bir karar
    target = (16.0, 115.2)
    sup = _StepOnce(target)
    profs = _profiles(cfg, [1004], "none", hours=1.2)
    sim = run_supervised(op, pid, profs, cfg2, sup, pr, sl, "none")
    k0 = int(np.argmax(np.abs(sim.T_sp_t[0] - sim.T_sp_t[0, 0]) > 1e-9))          # rampanın başladığı örnek
    obs = sup.first
    applied = (sim.F_V_t[0, -1], sim.T_sp_t[0, -1])        # güvenlik katmanının onayladığı (gerekirse izdüşümlü) hedef
    assert np.hypot(applied[0] - obs.F_V, applied[1] - obs.T_sp) > 0.3       # gerçekten bir hedef değişimi var
    clp = ClosedLoopPredictor(cfg, pr, pid)
    r = clp.run(sim.x[0, k0], obs.Q_K, sim.x[0, k0, 4], obs.F_V, obs.T_sp, cfg.reactor.T0, [applied[0]], [applied[1]],
                return_traj=True)
    T_pred = r["traj"][0, :, 0]
    n = min(len(T_pred), sim.x.shape[1] - k0 - 1)
    T_true = sim.x[0, k0:k0 + n, 4]
    assert np.abs(T_pred[:n] - T_true).max() < 0.25
    np.testing.assert_allclose(r["traj"][0, :n, 2], sim.F_V_t[0, k0:k0 + n], atol=1e-9)   # rampa birebir
    np.testing.assert_allclose(r["traj"][0, :n, 3], sim.T_sp_t[0, k0:k0 + n], atol=1e-9)


def test_mpc_settles_near_energy_optimal_guarded_point(ctx, tmp_path):
    """Bozucusuz işletmede MPC, koruma eşiğindeki enerji-optimal ray noktasına yakın bir hedefe yerleşir."""
    cfg, em, Pn, pr, sl, pid, op, _ = ctx
    sim = run_supervised(op, pid, _profiles(cfg, [1005], "none", hours=3.0), cfg, build_mpc(cfg, pr, pid, "nom"),
                         pr, sl, "none", log_dir=tmp_path)
    F, T = sim.F_V_t[0, -1], sim.T_sp_t[0, -1]
    pred = pr.predict(F, T, cfg.reactor.T0)
    g = cfg.safety_layer.margin_guard_C
    _, Fr, Tr = pr.rail_point(g)
    rail = pr.predict(Fr, Tr, cfg.reactor.T0)
    assert g - 1e-6 <= float(pred.margin_C) <= g + 0.5
    assert float(pred.E) <= float(rail.E) + 0.3
    assert float(pred.P) >= Pn - 1e-6
    dec = read_log(tmp_path / "1005.jsonl")["decisions"]
    assert any(d["proposal"] is None for d in dec[3:])        # yerleşince hold


def test_mpc_ekf_runs_and_logs_estimates(ctx, tmp_path):
    cfg, em, Pn, pr, sl, pid, op, _ = ctx
    sim = run_supervised(op, pid, _profiles(cfg, [1002], "fault", hours=2.0), cfg, build_mpc(cfg, pr, pid, "ekf"),
                         pr, sl, "fault", log_dir=tmp_path)
    M = run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, "fault")
    assert M[0]["success"]
    dec = read_log(tmp_path / "1002.jsonl")["decisions"]
    m = [d["meta"]["mpc"] for d in dec]
    assert {x["estimator"] for x in m} == {"ekf"}
    # EKF'nin T0 kestirimi gerçek T0'ı izler (2 dk'lık ölçüm ortalaması arıza basamağında ~2,5 °C geride kalabilir)
    T0_true = sim.T0[0, [d["k"] for d in dec]]
    T0h = np.array([x["T0_hat"] for x in m])
    assert np.median(np.abs(T0h - T0_true)) < 0.15 and np.abs(T0h - T0_true).max() < 0.8
    assert np.all(np.isfinite([x["cB_hat"] for x in m]))
