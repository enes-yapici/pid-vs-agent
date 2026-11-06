import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cstr import load_config, steady_state  # noqa: E402
from cstr.closed_loop import run_pid  # noqa: E402
from cstr.disturbances import generate  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, scenario_energy  # noqa: E402
from cstr.stats import paired_bootstrap, wilson  # noqa: E402
from cstr.supervisor import (FORBIDDEN_KEYS, HoldSupervisor, Ramp, ResponseCache, RuleSupervisor,  # noqa: E402
                             RunLogger, build, read_log, run_supervised)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ctx():
    cfg = load_config()
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams(Kc=804.6, Ti=322.8 / 3600, Td=0.0, N=10.0, Ts=cfg.control.Ts)
    return cfg, em, Pn, pr, sl, pid, nominal_point(cfg)


def _profiles(cfg, seeds, cls="normal", hours=1.0):
    ctl, sv = cfg.control, cfg.supervisor
    N = int(round(hours / ctl.Ts))
    return [generate(s, N, ctl.Ts, cfg.disturbances, cfg.reactor, ctl.noise_sigma, cls,
                     sigma_TK=sv.meas_sigma_TK, sigma_T0=sv.meas_sigma_T0) for s in seeds]


# --- tahminci ------------------------------------------------------------------------------
def test_margin_shifts_one_to_one_with_T0(ctx):
    cfg, _, _, pr, *_ = ctx
    p = cfg.reactor
    for d in (-2.0, 1.5):
        a = pr.predict(15.0, 114.5, p.T0)
        b = pr.predict(15.0, 114.5, p.T0 + d)
        assert float(b.margin_C - a.margin_C) == pytest.approx(d, abs=1e-9)
        # bağımsız kontrol: T0'ı değiştirilmiş modelde fsolve ile kararlı durum
        p2 = dataclasses.replace(p, T0=p.T0 + d)
        x = steady_state(np.array([15.0, float(b.Q_K)]), p2, np.array([2.2, 1.1, 1.1, 0.4, 114.5, 113.5]))
        assert x[4] == pytest.approx(114.5, abs=1e-6)


def test_rail_properties(ctx):
    cfg, _, Pn, pr, *_ = ctx
    R = pr.rail
    pred = pr.predict(R[:, 1], R[:, 2], cfg.reactor.T0)
    assert np.all(pred.margin_C >= R[:, 0] - 1e-9)
    assert np.all(pred.P >= Pn - 1e-9)
    assert np.all(np.diff(pred.E) >= -1e-9)          # daha büyük pay -> E azalmaz


# --- güvenlik katmanı ----------------------------------------------------------------------
def test_bounds_and_margin_guard(ctx):
    cfg, _, Pn, pr, sl, *_ = ctx
    s = cfg.safety_layer
    r = sl.evaluate(30.0, 125.0, cfg.reactor.T0, safety_active=False)
    assert s.F_V_min <= r.F_V <= s.F_V_max and s.T_sp_min <= r.T_sp <= s.T_sp_max
    assert "bounds" in r.reasons
    r = sl.evaluate(18.0, 116.6, cfg.reactor.T0, safety_active=False)   # pay ≈ 0 -> koruma
    assert r.status == "projected" and "margin_guard" in r.reasons
    assert r.predicted["margin_C_hat"] >= s.margin_guard_C - 1e-9
    assert r.predicted["P_hat"] >= Pn - 1e-9


def test_production_guard_conditional(ctx):
    cfg, _, Pn, pr, sl, *_ = ctx
    F, T = 9.0, 114.0                                   # bol pay, düşük üretim
    assert float(pr.predict(F, T, cfg.reactor.T0).P) < Pn
    r = sl.evaluate(F, T, cfg.reactor.T0, safety_active=False)
    assert r.status == "projected" and "production_guard" in r.reasons and not r.production_waived
    assert r.predicted["P_hat"] >= Pn - 1e-9
    r = sl.evaluate(F, T, cfg.reactor.T0, safety_active=True)
    assert r.status == "accepted" and r.production_waived and "production_waived" in r.reasons
    assert (r.F_V, r.T_sp) == (F, T)


def test_ramp_rate_limits():
    rp = Ramp(14.0, 114.0, 2, rate_F_V=30.0, rate_T_sp=12.0, Ts=10 / 3600)
    rp.F_V_tgt[:] = 20.0
    rp.T_sp_tgt[:] = 110.0
    F, T = rp.step()
    assert F[0] == pytest.approx(14.0 + 30.0 * 10 / 3600)
    assert T[0] == pytest.approx(114.0 - 12.0 * 10 / 3600)


# --- döngü ve regresyon ---------------------------------------------------------------------
def test_none_is_phase2_pid(ctx):
    cfg, _, _, pr, sl, pid, op = ctx
    profs = _profiles(cfg, [1000, 1001])
    a = run_pid(op, pid, profs, cfg.reactor, cfg.limits, cfg.control.dt_int)
    b = run_supervised(op, pid, profs, cfg, None)
    np.testing.assert_array_equal(a.x, b.x)


def test_hold_without_override_equals_pid(ctx, tmp_path):
    """Güvenlik katmanı müdahale etmediği tohumlarda 'hold' = sabit PID (bit düzeyinde)."""
    cfg, em, Pn, pr, sl, pid, op = ctx
    profs = _profiles(cfg, list(range(1000, 1006)))
    a = run_pid(op, pid, profs, cfg.reactor, cfg.limits, cfg.control.dt_int)
    b = run_supervised(op, pid, profs, cfg, HoldSupervisor(), pr, sl, log_dir=tmp_path)
    clean = [i for i, ex in enumerate(b.extras) if ex["n_safety_override"] == 0]
    assert clean, "en az bir tohumda müdahale olmamalı"
    for i in clean:
        np.testing.assert_array_equal(a.x[i], b.x[i])
    Ma = run_metrics(a, cfg.reactor, em, Pn, cfg.safety)
    Mb = run_metrics(b, cfg.reactor, em, Pn, cfg.safety)
    for i in clean:      # zamanla değişen F/V metrik yolu, sabit yolla aynı sonucu vermeli
        for k in ("E", "P_mean", "yield_B", "conversion", "IAE", "max_abs_err", "sat_total_frac"):
            assert Mb[i][k] == pytest.approx(Ma[i][k], rel=1e-12, abs=1e-12)


def test_observation_has_no_hidden_variables(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op = ctx
    profs = _profiles(cfg, [1002], "fault", hours=1.0)
    run_supervised(op, pid, profs, cfg, RuleSupervisor(pr, 1.5, 0.2, 0.5), pr, sl, "fault", log_dir=tmp_path)
    log = read_log(tmp_path / "1002.jsonl")
    assert log["decisions"]

    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys(v)
    for d in log["decisions"]:
        ks = set(keys(d["observation"]))
        assert not ks & set(FORBIDDEN_KEYS), ks & set(FORBIDDEN_KEYS)
        assert not any(k.startswith("t_") or k == "t" for k in ks)


def test_rule_deterministic_and_logged(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op = ctx
    profs = _profiles(cfg, [1003, 1004])
    rs = RuleSupervisor(pr, 1.5, 0.2, 0.5)
    a = run_supervised(op, pid, profs, cfg, rs, pr, sl, log_dir=tmp_path / "a")
    b = run_supervised(op, pid, profs, cfg, rs, pr, sl, log_dir=tmp_path / "b")
    np.testing.assert_array_equal(a.F_V_t, b.F_V_t)
    np.testing.assert_array_equal(a.T_sp_t, b.T_sp_t)
    log = read_log(tmp_path / "a" / "1003.jsonl")
    assert log["header"]["supervisor"]["name"] == "rule" and log["summary"]["n_decisions"] == len(log["decisions"])
    s = cfg.safety_layer
    assert a.F_V_t.min() >= s.F_V_min - 1e-9 and a.F_V_t.max() <= s.F_V_max + 1e-9
    dF = np.abs(np.diff(a.F_V_t, axis=1)).max()
    assert dF <= s.rate_F_V * cfg.control.Ts + 1e-9


def test_logger_and_response_cache(tmp_path):
    lg = RunLogger(dict(seed=1))
    lg.log_decision(k=6, value=np.float64(1.5), flag=np.bool_(True))
    lg.write(tmp_path / "x.jsonl", summary=dict(n=1))
    r = read_log(tmp_path / "x.jsonl")
    assert r["decisions"][0]["value"] == 1.5 and r["summary"]["n"] == 1
    req = dict(model="m", messages=[{"role": "user", "content": "a"}])
    c = ResponseCache(tmp_path / "cache.jsonl", "record")
    assert c.get(req) is None
    c.put(req, {"text": "ok"})
    c2 = ResponseCache(tmp_path / "cache.jsonl", "replay")
    assert c2.get(req) == {"text": "ok"}
    assert c2.get(dict(req, model="n")) is None


def test_stats_helpers():
    lo, hi = wilson(29, 30)
    assert lo == pytest.approx(0.8333, abs=1e-3) and hi == pytest.approx(0.9941, abs=1e-3)
    m, lo, hi = paired_bootstrap([1.0] * 10)
    assert m == lo == hi == 1.0


# --- tohum kümeleri ve seçilen eşik ---------------------------------------------------------
def test_seed_sets_disjoint():
    cfg = load_config()
    S = cfg.seeds.sets()
    cfg.seeds.assert_disjoint()
    names = list(S)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(S[a]) & set(S[b]), (a, b)
    assert (S["train"][0], S["val"][0], S["test"][0], S["final_test"][0]) == (1000, 3000, 2000, 4000)
    assert (len(S["train"]), len(S["val"]), len(S["test"]), len(S["final_test"])) == (10, 100, 30, 30)
    assert set(cfg.identification.seeds) <= set(S["train"])
    bad = dataclasses.replace(cfg.seeds, val_start=1005)
    with pytest.raises(AssertionError):
        bad.assert_disjoint()


def test_config_guard_matches_validation_selection():
    import json
    sel = ROOT / "results" / "supervisor" / "guard_selection" / "selection.json"
    if not sel.exists():
        pytest.skip("guard seçimi henüz çalıştırılmadı")
    cfg = load_config()
    d = json.loads(sel.read_text())
    assert cfg.safety_layer.margin_guard_C == d["margin_guard_C"] == cfg.supervisor.trig_margin_C
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    assert rp["margin_guard_C"] == d["margin_guard_C"]
    assert (rp["target_C"], rp["hyst_C"]) == (d["rule"]["target_C"], d["rule"]["hyst_C"])
