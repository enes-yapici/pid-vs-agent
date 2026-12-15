"""Aşama 3c-1 — hibrit denetleyici altyapısı. Sahte danışmanla; hiçbir test API ya da `claude` CLI çağırmaz.

Eğitim tohumları 1000–1009'un arıza türleri (config'teki akışlardan): 1000 soğutma kaybı, 1001–1003 ön ısıtıcı,
1004 soğutma kaybı, 1005–1006 ön ısıtıcı, 1007 soğutma kaybı, 1008 ön ısıtıcı, 1009 soğutma kaybı.
"""
import csv
import dataclasses
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cstr import load_config  # noqa: E402
from cstr.disturbances import generate  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.supervisor import (FORBIDDEN_KEYS, SIGNALS, CallableBackend, FaultDetector, LLMUnavailable,  # noqa: E402
                             ResponseCache, RuleSupervisor, build, build_hybrid, build_llm, detection_metrics,
                             read_log, run_supervised)
from cstr.supervisor.hybrid import ADVICE_SCHEMA, build_hybrid_system_prompt, validate_advice  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREHEATER = [1001, 1002, 1003, 1005]


@pytest.fixture(scope="module")
def ctx():
    cfg = load_config()
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    rule = RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    return cfg, em, Pn, pr, sl, pid, nominal_point(cfg), rule


def _profiles(cfg, seeds, cls="normal", hours=3.0):
    ctl, sv = cfg.control, cfg.supervisor
    N = int(round(hours / ctl.Ts))
    return [generate(s, N, ctl.Ts, cfg.disturbances, cfg.reactor, ctl.noise_sigma, cls,
                     sigma_TK=sv.meas_sigma_TK, sigma_T0=sv.meas_sigma_T0) for s in seeds]


def _payload(user):
    return json.loads(user[user.index("{"):user.rindex("}") + 1])


def _hybrid(ctx, fn, cfg=None, **kw):
    c, _, _, pr, _, _, op, rule = ctx
    cfg = cfg or c
    kw.setdefault("cache_mode", "off")
    sup = build_hybrid(cfg, pr, op, rule, "llm", root=ROOT, backend=CallableBackend(fn), **kw)
    sup.advisor.retry_wait_s = 0.0
    return sup


def _keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v)


# --- tohumlar ve geriye uyumluluk -------------------------------------------------------------
def test_hybrid_seed_sets():
    cfg = load_config()
    S = cfg.seeds.sets()
    cfg.seeds.assert_disjoint()
    assert S["hybrid_calib"] == tuple(range(5000, 5060)) and S["hybrid_test"] == tuple(range(6000, 6060))
    used = set().union(*(set(S[k]) for k in ("train", "val", "test", "final_test")))
    assert not used & (set(S["hybrid_calib"]) | set(S["hybrid_test"]))
    with pytest.raises(AssertionError):
        dataclasses.replace(cfg.seeds, hybrid_test_start=5030).assert_disjoint()


def test_3b_cache_still_replays(ctx):
    """3b önbellek anahtarları değişmedi: pilot koşusu (train 1000, normal) commit'li önbellekten birebir oynar."""
    cfg, em, Pn, pr, sl, pid, op, _ = ctx

    def dead(*a):
        raise AssertionError("arka uç çağrılmamalı")
    sup = build_llm(cfg, pr, op, ROOT, backend=CallableBackend(dead), cache_mode="replay")
    sup.backend.describe = lambda: {"backend": "claude_cli", "model": cfg.llm.model, "effort": cfg.llm.effort}
    sim = run_supervised(op, pid, profiles(cfg, [1000], "normal"), cfg, sup, pr, sl, "normal")
    E = run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, "normal")[0]["E"]
    ref = next(r for r in csv.DictReader(open(ROOT / "results/supervisor/llm_pilot_train/runs.csv"))
               if r["supervisor"] == "llm" and r["disturbance_class"] == "normal" and r["seed"] == "1000")
    assert sup.stats["errors"] == 0 and sup.stats["cache_hits"] > 0
    assert E == float(ref["E"])


def test_never_alarming_hybrid_equals_rule(ctx):
    """Dedektör hiç alarm vermezse hibrit (ve runner izleme kancası) kuralla bit düzeyinde aynı."""
    cfg, _, _, pr, sl, pid, op, rule = ctx
    inf = dict(det_T0_drop_C=1e9, det_T0_below_env_C=1e9, det_sat_lo_frac=2.0, det_sat_hi_frac=2.0, det_err_C=1e9,
               det_mismatch_C=1e9)
    cfg2 = dataclasses.replace(cfg, hybrid=dataclasses.replace(cfg.hybrid, **inf))
    for cls, seeds in (("normal", [1000, 1001]), ("fault", [1002, 1004])):
        profs = _profiles(cfg, seeds, cls)
        a = run_supervised(op, pid, profs, cfg, rule, pr, sl, cls)
        b = run_supervised(op, pid, profs, cfg2, _hybrid(ctx, lambda *x: pytest.fail("çağrılmamalı"), cfg2), pr, sl,
                           cls)
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.T_sp_t, b.T_sp_t)
        assert all(e["n_alarm_events"] == 0 and e["n_forced"] == 0 for e in b.extras)
        assert all("n_forced" not in e for e in a.extras)       # kancasız denetleyicide eski sayaçlar


# --- dedektör ---------------------------------------------------------------------------------
def _sig(n=1, **over):
    base = dict(T0_short=104.9, T0_long=104.9, sat_lo_short=0.0, sat_hi_mid=0.0, e_mid=0.0, margin_obs_mid=2.0,
                margin_pred=2.0)
    base.update(over)
    return {k: np.full(n, float(v)) for k, v in base.items()}


def test_detector_persistence_combination_and_exit(ctx):
    cfg = ctx[0]
    hs = cfg.hybrid
    d = FaultDetector(hs, cfg.reactor.T0, cfg.disturbances.T0_envelope)
    d.attach(1)
    for _ in range(50):                                   # sakin: alarm yok, kirli değil
        a, P, dirty = d.update(_sig())
        assert not a[0] and not dirty[0]
    a, _, _ = d.update(_sig(T0_short=100.0))              # tek örneklik sıçrama: alarm yok
    assert not a[0]
    d.update(_sig())
    for j in range(hs.det_persist_n):                     # ön ısıtıcı benzeri 3 °C düşüş: tam det_persist_n'de alarm
        a, P, _ = d.update(_sig(T0_short=101.9))
        assert a[0] == (j == hs.det_persist_n - 1)
    assert P["T0_drop"][0]
    d.attach(1)
    for _ in range(hs.det_persist_n):                     # normal basamak (1 °C): alarm yok
        a, _, _ = d.update(_sig(T0_short=103.9))
    assert not a[0]
    d.attach(1)
    hi, err = hs.det_sat_hi_frac + 0.2, hs.det_err_C + 0.3     # eşiklere göreli (config'ten)
    for _ in range(hs.det_persist_n):                     # zayıf sinyal tek başına alarm üretmez ...
        a, _, _ = d.update(_sig(sat_hi_mid=hi))
    assert not a[0]
    d.attach(1)
    for _ in range(hs.det_persist_n):                     # ... ama S4 ∧ S5 üretir
        a, _, _ = d.update(_sig(sat_hi_mid=hi, e_mid=-err))
    assert a[0]
    d.attach(1)
    for _ in range(hs.det_persist_n):                     # zarf altı (S2) ve alt doyum (S3)
        low = cfg.reactor.T0 - cfg.disturbances.T0_envelope - hs.det_T0_below_env_C - 0.3
        a, P, _ = d.update(_sig(T0_short=low, T0_long=low))
    assert a[0] and P["T0_below_envelope"][0]
    d.attach(1)
    for _ in range(hs.det_persist_n):
        a, P, _ = d.update(_sig(sat_lo_short=hs.det_sat_lo_frac + 0.2))
    assert a[0] and P["sat_lo"][0]
    # çıkış histerezisi: giriş eşiğinin altında ama det_exit_frac × eşiğin üstünde -> alarm yok, yine de kirli
    d.attach(1)
    _, _, dirty = d.update(_sig(T0_short=104.9 - 0.75 * hs.det_T0_drop_C))
    assert dirty[0]


def test_detection_metrics_offline():
    f = dict(type="preheater", t_start=1.0, t_end=1.5)
    Ts = 1 / 360
    m = detection_metrics([int(0.5 / Ts), int(1.02 / Ts)], f, Ts)
    assert m["detected"] and m["delay_min"] == pytest.approx(1.2, abs=0.2) and m["detected_in_time"]
    assert m["n_false_alarms"] == 1
    assert not detection_metrics([], f, Ts)["detected"]
    assert detection_metrics([10, 20], {}, Ts)["n_false_alarms"] == 2


# --- durum makinesi ve P1 ------------------------------------------------------------------------
def test_state_machine_and_P1_call_policy(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op, _ = ctx
    reasons = []

    def fn(system, user, schema):
        reasons.append(_payload(user)["detector"]["call_reason"])
        return dict(action="set", margin_C=3.0, rationale="test")
    sup = _hybrid(ctx, fn)
    profs = _profiles(cfg, PREHEATER, "fault", hours=4.0)
    sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, "fault", log_dir=tmp_path)
    period_n = int(round(cfg.supervisor.period / cfg.control.Ts))
    n_llm = 0
    for s, ex, p in zip(PREHEATER, sim.extras, profs):
        m = detection_metrics(ex["alarm_on_k"], p.fault, cfg.control.Ts)
        assert m["detected"] and m["delay_min"] <= 5.0, (s, m)
        assert ex["alarm_off_k"] and ex["alarm_off_k"][0] > ex["alarm_on_k"][0]     # olay biter -> SOĞUMA
        log = read_log(tmp_path / f"{s}.jsonl")
        calls = [d for d in log["decisions"] if d["meta"] and "llm" in d["meta"]]
        n_llm += len(calls)
        assert calls and calls[0]["meta"]["hybrid"]["call_reason"] == "entry"
        assert calls[0]["k"] == ex["alarm_on_k"][0]                              # girişte hemen
        for d in calls:
            h = d["meta"]["hybrid"]
            assert h["state"] == "aktif"
            assert h["call_reason"] != "periodic" or d["k"] % period_n == 0
        on, off = ex["alarm_on_k"][0], ex["alarm_off_k"][0]
        assert all(on <= d["k"] <= off for d in calls)                           # yalnız AKTİF iken
        assert ex["n_advice_calls"] == len(calls) and ex["n_forced"] >= 1
        assert log["decisions"][-1]["meta"]["hybrid"]["state"] == "kapalı"       # sonunda kurala dönüş
    assert n_llm == len(reasons) and reasons.count("entry") == len(PREHEATER)
    # aynı tohumların normal koşusunda alarm ve çağrı yok (yer tutucu eşiklerle)
    reasons.clear()
    sim_n = run_supervised(op, pid, _profiles(cfg, PREHEATER, "normal", hours=4.0), cfg, _hybrid(ctx, fn), pr, sl)
    assert not reasons and all(e["n_alarm_events"] == 0 for e in sim_n.extras)


def test_cooldown_ramps_back_to_rule_target(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op, _ = ctx
    sup = _hybrid(ctx, lambda *a: dict(action="set", margin_C=4.0, rationale="büyük pay"))
    run_supervised(op, pid, _profiles(cfg, [1002], "fault", hours=4.0), cfg, sup, pr, sl, "fault", log_dir=tmp_path)
    dec = read_log(tmp_path / "1002.jsonl")["decisions"]
    cool = [d["meta"]["hybrid"]["target_C"] for d in dec if d["meta"]["hybrid"]["state"] == "soğuma"]
    assert len(cool) >= 3 and all(b <= a + 1e-9 for a, b in zip(cool, cool[1:]))      # monoton iniş
    steps = np.diff([d["k"] for d in dec if d["meta"]["hybrid"]["state"] == "soğuma"])
    assert steps.max() * cfg.control.Ts * 60 <= cfg.hybrid.cool_step_min + 1e-6
    assert not any("llm" in (d["meta"] or {}) for d in dec if d["meta"]["hybrid"]["state"] == "soğuma")


# --- A1 ------------------------------------------------------------------------------------------
def test_A1_validation_clipping_and_step_limit(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op, _ = ctx
    assert validate_advice({"action": "set", "margin_C": 2.5, "rationale": ""})[1] is None
    for bad in ({"action": "set", "margin_C": "3"}, {"action": "set", "margin_C": float("nan")}, {"action": "x"}, None):
        assert validate_advice(bad)[1] is not None
    assert validate_advice({"action": "hold", "margin_C": None})[1] is None
    seq = iter([10.0] + [0.0] * 100)                      # önce aralık dışı yukarı, sonra aşağı
    sup = _hybrid(ctx, lambda *a: dict(action="set", margin_C=next(seq), rationale="uç"))
    sim = run_supervised(op, pid, _profiles(cfg, [1001], "fault", hours=4.0), cfg, sup, pr, sl, "fault",
                         log_dir=tmp_path)
    lo, hi, step = cfg.safety_layer.margin_guard_C, cfg.safety_layer.margin_guard_C + cfg.hybrid.advice_span_C, \
        cfg.hybrid.advice_max_step_C
    tg = [d["meta"]["hybrid"]["target_C"] for d in read_log(tmp_path / "1001.jsonl")["decisions"]
          if d["meta"]["hybrid"]["state"] == "aktif" and "llm" in d["meta"]]
    assert tg[0] == pytest.approx(hi)                     # 10 -> üst sınır
    assert tg[1] == pytest.approx(hi - step)              # 0 -> alt sınıra kırpılır ama adım sınırı
    assert all(lo - 1e-9 <= t <= hi + 1e-9 for t in tg)
    ex = sim.extras[0]
    assert ex["n_advice_clipped"] >= 2 and ex["n_advice_step_limited"] >= 1


def test_safety_layer_still_binds(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op, _ = ctx
    sup = _hybrid(ctx, lambda *a: dict(action="set", margin_C=2.0, rationale="en agresif"))
    seeds = [1001, 1003]
    run_supervised(op, pid, _profiles(cfg, seeds, "fault", hours=4.0), cfg, sup, pr, sl, "fault", log_dir=tmp_path)
    g = cfg.safety_layer.margin_guard_C
    for s in seeds:
        for d in read_log(tmp_path / f"{s}.jsonl")["decisions"]:
            assert d["safety"]["predicted"]["margin_C_hat"] >= g - 1e-6 or "margin_infeasible" in d["safety"]["reasons"]


# --- sızıntı ------------------------------------------------------------------------------------
def test_advisor_messages_and_prompt_leak_nothing(ctx):
    cfg, _, _, pr, sl, pid, op, _ = ctx
    seen = []

    def fn(system, user, schema):
        seen.append((system, user))
        return dict(action="hold", margin_C=None, rationale="")
    profs = _profiles(cfg, [1002, 1004], "fault", hours=4.0)
    run_supervised(op, pid, profs, cfg, _hybrid(ctx, fn), pr, sl, "fault")
    assert seen
    allowed_det = {"signals", "seen_signals", "alarm_minutes", "previous_advice_C", "rule_default_C", "allowed_C",
                   "max_step_C", "call_reason"}
    for system, user in seen:
        o = _payload(user)
        ks = set(_keys(o))
        assert not ks & set(FORBIDDEN_KEYS), ks & set(FORBIDDEN_KEYS)
        assert not any(k.startswith("t_") or k in ("t", "k", "time", "limits", "type", "value") for k in ks)
        assert set(o["detector"]) == allowed_det and set(o["detector"]["signals"]) <= set(SIGNALS)
        for s in (1002, 1004):
            assert str(s) not in user
    system = build_hybrid_system_prompt(cfg, pr, op)
    for s in [x for v in cfg.seeds.sets().values() for x in v]:
        assert not re.search(rf"\b{s}\b", system), s
    for w in ("seed", "tohum", "kappa", "κ", "cA0", "preheater", "cooling_loss", "t_start"):
        assert w not in system, w
    assert ADVICE_SCHEMA["required"] == ["action", "margin_C", "rationale"]


# --- Kontrol-B, önbellek, hatalar ---------------------------------------------------------------
def test_control_b_fixed_target_without_llm(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op, rule = ctx
    sup = build_hybrid(cfg, pr, op, rule, "fixed")
    sim = run_supervised(op, pid, _profiles(cfg, [1003], "fault", hours=4.0), cfg, sup, pr, sl, "fault",
                         log_dir=tmp_path)
    c = cfg.safety_layer.margin_guard_C + cfg.hybrid.control_b_delta_C
    dec = read_log(tmp_path / "1003.jsonl")["decisions"]
    act = [d for d in dec if d["meta"]["hybrid"]["state"] == "aktif"]
    assert act and all(d["meta"]["hybrid"]["target_C"] == pytest.approx(c) for d in act)
    assert not any("llm" in d["meta"] for d in dec)
    assert sup.name == "control_b" and sim.extras[0]["n_advice_calls"] >= 1


def test_hybrid_cache_record_then_replay(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op, _ = ctx
    cpath = tmp_path / "h.jsonl.gz"

    def fn(system, user, schema):
        sig = _payload(user)["detector"]["signals"]
        return dict(action="set", margin_C=3.5 if "T0_drop" in sig else 2.5, rationale="r")
    profs = _profiles(cfg, [1001, 1005], "fault", hours=4.0)
    rec = _hybrid(ctx, fn, cache_mode="record")
    rec.advisor.cache = ResponseCache(cpath, "record")
    a = run_supervised(op, pid, profs, cfg, rec, pr, sl, "fault")
    rep = _hybrid(ctx, lambda *x: pytest.fail("replay'de arka uç çağrılmamalı"), cache_mode="replay")
    rep.advisor.cache = ResponseCache(cpath, "replay")
    b = run_supervised(op, pid, profs, cfg, rep, pr, sl, "fault")
    np.testing.assert_array_equal(a.x, b.x)
    assert rep.advisor.stats["cache_hits"] == rec.advisor.backend.calls > 0


def test_llm_errors_keep_previous_advice_then_abort(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op, rule = ctx
    profs = _profiles(cfg, [1002], "fault", hours=4.0)
    sup = _hybrid(ctx, lambda *a: 1 / 0)
    sup.advisor.max_retries, sup.advisor.max_consecutive_errors = 0, 10 ** 6
    sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, "fault", log_dir=tmp_path)
    ex = sim.extras[0]
    assert ex["n_advice_calls"] >= 1 and ex["n_advice_errors"] == ex["n_advice_calls"]
    # hep hata -> öneri yok -> her kararda (AKTİF dahil) kuralın kendi hedefi (zorunlu kararlar yörüngeyi kuraldan
    # farklılaştırabilir; bu yüzden bit düzeyinde değil, hedef düzeyinde karşılaştırılır)
    ok_targets = {rule.target_C, rule.target_C + rule.boost_C}
    dec = read_log(tmp_path / "1002.jsonl")["decisions"]
    assert any(d["meta"]["hybrid"]["state"] == "aktif" for d in dec)
    assert all(any(abs(d["meta"]["hybrid"]["target_C"] - t) < 1e-9 for t in ok_targets) for d in dec)
    assert all(d["meta"]["llm"]["error"] for d in dec if "llm" in d["meta"])
    sup2 = _hybrid(ctx, lambda *a: 1 / 0)
    sup2.advisor.max_retries, sup2.advisor.max_consecutive_errors = 0, 2
    with pytest.raises(LLMUnavailable):
        run_supervised(op, pid, profs, cfg, sup2, pr, sl, "fault")
