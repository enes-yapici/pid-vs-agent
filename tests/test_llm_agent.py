"""Aşama 3b — LLM denetleyici altyapısı. Sahte arka uçla; hiçbir test API ya da `claude` CLI çağırmaz."""
import json
import re
import subprocess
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
from cstr.supervisor import (FORBIDDEN_KEYS, CallableBackend, ClaudeCLIBackend, HoldSupervisor,  # noqa: E402
                             LLMSupervisor, LLMUnavailable, ResponseCache, RuleSupervisor, build,
                             build_system_prompt, read_log, run_supervised, user_message)
from cstr.supervisor.llm_agent import _clean_env, extract_json, validate_action  # noqa: E402
from cstr.supervisor.llm_prompt import RESPONSE_SCHEMA, observation_payload  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ctx():
    cfg = load_config()
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams(Kc=804.6, Ti=322.8 / 3600, Td=0.0, N=10.0, Ts=cfg.control.Ts)
    op = nominal_point(cfg)
    return cfg, em, Pn, pr, sl, pid, op


def _profiles(cfg, seeds, cls="normal", hours=1.0):
    ctl, sv = cfg.control, cfg.supervisor
    N = int(round(hours / ctl.Ts))
    return [generate(s, N, ctl.Ts, cfg.disturbances, cfg.reactor, ctl.noise_sigma, cls,
                     sigma_TK=sv.meas_sigma_TK, sigma_T0=sv.meas_sigma_T0) for s in seeds]


def _llm(backend, system="sistem", **kw):
    kw.setdefault("concurrency", 2)
    kw.setdefault("retry_wait_s", 0.0)
    return LLMSupervisor(backend, system, **kw)


def _rule_from_payload(pr, rp):
    """Kural mantığını YALNIZCA LLM'e giden metinden yeniden kuran sahte arka uç."""
    target_C, hyst_C, boost_C = rp

    def fn(system, user, schema):
        obs = json.loads(user[user.index("{"):user.rindex("}") + 1])
        T0 = obs["trends"]["short"]["T0_mean"]
        target = target_C + (boost_C if obs["safety_active"] else 0.0)
        cur = obs["current_prediction"]["margin_C_hat"]
        if not obs["safety_active"] and abs(cur - target) <= hyst_C:
            return dict(action="hold", F_V=obs["F_V_target"], T_sp=obs["T_sp_target"], rationale="bant içinde")
        _, F_V, T_sp = pr.rail_point(target - (T0 - pr.p.T0))
        return dict(action="set", F_V=float(F_V), T_sp=float(T_sp), rationale="ray")
    return fn


def _keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v)


# --- sızıntı --------------------------------------------------------------------------------
def test_prompt_and_messages_leak_nothing(ctx, tmp_path):
    """Kullanıcı mesajları yasak alan, zaman ya da tohum içermez; sistem promptu tohum/zaman bilgisi içermez."""
    cfg, _, _, pr, sl, pid, op = ctx
    seen = []

    def fn(system, user, schema):
        seen.append(user)
        o = json.loads(user[user.index("{"):user.rindex("}") + 1])
        return dict(action="hold", F_V=o["F_V_target"], T_sp=o["T_sp_target"], rationale="x")
    system = build_system_prompt(cfg, pr, op, (ROOT / cfg.llm.memory_path).read_text(encoding="utf-8"))
    profs = _profiles(cfg, [1002], "fault")
    run_supervised(op, pid, profs, cfg, _llm(CallableBackend(fn), system), pr, sl, "fault", log_dir=tmp_path)
    assert seen
    for u in seen:
        o = json.loads(u[u.index("{"):u.rindex("}") + 1])
        ks = set(_keys(o))
        assert not ks & set(FORBIDDEN_KEYS), ks & set(FORBIDDEN_KEYS)
        assert not any(k.startswith("t_") or k in ("t", "k", "time", "limits") for k in ks)
        assert "1002" not in u
    all_seeds = [s for v in cfg.seeds.sets().values() for s in v]
    for s in all_seeds:
        assert not re.search(rf"\b{s}\b", system.replace("1000–1009", "")), s
    for w in ("seed", "tohum", "kappa", "κ", "cA0", "fault_t", "duration"):
        assert w not in system.lower(), w


def test_user_message_deterministic_and_rounded(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op = ctx
    profs = _profiles(cfg, [1000], hours=0.5)
    seen = []

    def fn(system, user, schema):
        seen.append(user)
        return dict(action="hold", F_V=0.0, T_sp=0.0, rationale="")
    run_supervised(op, pid, profs, cfg, _llm(CallableBackend(fn)), pr, sl)
    seen2 = []
    run_supervised(op, pid, profs, cfg, _llm(CallableBackend(lambda s, u, sc: (seen2.append(u),
                                                                              dict(action="hold", F_V=0, T_sp=0,
                                                                                   rationale=""))[1])), pr, sl)
    assert seen == seen2
    nums = re.findall(r"-?\d+\.\d+", seen[0])
    assert nums and max(len(n.split(".")[1]) for n in nums) <= 3


# --- ayrıştırma ------------------------------------------------------------------------------
def test_validate_and_extract():
    ok, err = validate_action({"action": "set", "F_V": 15, "T_sp": 114.5, "rationale": "r"})
    assert err is None and ok["F_V"] == 15.0
    for bad in ({"action": "go", "F_V": 1, "T_sp": 1}, {"action": "set", "F_V": float("nan"), "T_sp": 1},
                {"action": "set", "F_V": "15", "T_sp": 1}, {"action": "set", "F_V": True, "T_sp": 1}, [1, 2], None):
        assert validate_action(bad)[1] is not None
    assert validate_action({"action": "hold", "F_V": None, "T_sp": None})[1] is None
    assert extract_json('ön metin ```json\n{"action": "hold"}\n``` son') == {"action": "hold"}
    assert extract_json('Karar: {"action": "set", "F_V": 1} tamam') == {"action": "set", "F_V": 1}
    assert extract_json("JSON yok") is None


def test_claude_cli_command_is_isolated():
    be = ClaudeCLIBackend("claude-opus-5-5", "low")
    cmd = be.command("SİSTEM", RESPONSE_SCHEMA)
    for flag in ("-p", "--safe-mode", "--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"):
        assert flag in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--system-prompt") + 1] == "SİSTEM"
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == RESPONSE_SCHEMA
    assert cmd[cmd.index("--model") + 1] == "claude-opus-5-5" and cmd[cmd.index("--effort") + 1] == "low"
    wd = Path(be.workdir)
    assert wd.is_dir() and not any(wd.iterdir()) and ROOT not in wd.resolve().parents


def test_clean_env_drops_parent_session(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "x")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
    monkeypatch.setenv("HOME_TEST_VAR", "kalır")
    env = _clean_env()
    assert "CLAUDECODE" not in env and "CLAUDE_CODE_SESSION_ID" not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "tok" and env["HOME_TEST_VAR"] == "kalır"


def test_claude_cli_parse_and_errors(monkeypatch):
    out = {"type": "result", "subtype": "success", "is_error": False, "result": "tamam",
           "structured_output": {"action": "set", "F_V": 16.0, "T_sp": 115.0, "rationale": "r"},
           "total_cost_usd": 0.01, "usage": {"input_tokens": 10, "output_tokens": 5},
           "modelUsage": {"claude-opus-5-5": {}}}
    r = ClaudeCLIBackend.parse_output(json.dumps(out))
    assert r["ok"] and r["data"]["T_sp"] == 115.0 and r["model"] == "claude-opus-5-5"
    # structured_output yoksa metinden
    r = ClaudeCLIBackend.parse_output(json.dumps(dict(out, structured_output=None,
                                                      result='{"action":"hold","F_V":1,"T_sp":2,"rationale":""}')))
    assert r["ok"] and r["data"]["action"] == "hold"
    assert not ClaudeCLIBackend.parse_output(json.dumps(dict(out, is_error=True)))["ok"]
    assert not ClaudeCLIBackend.parse_output("çöp")["ok"]

    calls = []

    def fake_run(cmd, **kw):
        calls.append(kw)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out), stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    be = ClaudeCLIBackend("m", timeout_s=1)
    assert "zaman aşımı" in be.complete("s", "u", RESPONSE_SCHEMA)["error"]
    r = be.complete("s", "kullanıcı", RESPONSE_SCHEMA)
    assert r["ok"] and calls[-1]["input"] == "kullanıcı" and calls[-1]["cwd"] == be.workdir
    assert "CLAUDECODE" not in calls[-1]["env"]


# --- denetleyici davranışı -----------------------------------------------------------------------
def test_errors_hold_then_abort(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op = ctx
    profs = _profiles(cfg, [1000], hours=0.5)
    n = {"c": 0}

    def flaky(system, user, schema):
        n["c"] += 1
        if n["c"] % 2 == 0:
            raise RuntimeError("geçici")
        return {"action": "maybe"}                       # şemaya uymayan yanıt
    sup = _llm(CallableBackend(flaky), max_retries=0, max_consecutive_errors=10 ** 6)
    sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, log_dir=tmp_path)
    hold = run_supervised(op, pid, profs, cfg, HoldSupervisor(), pr, sl)
    np.testing.assert_array_equal(sim.x, hold.x)           # hatalar -> mevcut hedef korunur
    log = read_log(tmp_path / "1000.jsonl")
    assert log["decisions"] and all(d["meta"]["llm"]["error"] for d in log["decisions"])
    assert sup.stats["errors"] == len(log["decisions"])

    always_fail = _llm(CallableBackend(lambda *a: 1 / 0), max_retries=1, max_consecutive_errors=3)
    with pytest.raises(LLMUnavailable):
        run_supervised(op, pid, profs, cfg, always_fail, pr, sl)
    assert always_fail.backend.calls == 3 * 2              # her karar: 1 deneme + 1 ek deneme


def test_llm_replicating_rule_matches_rule(ctx, tmp_path):
    """Gözlem metni kural kararı için yeterli: metinden kural mantığını kuran sahte LLM, kuralla aynı sonucu verir."""
    cfg, em, Pn, pr, sl, pid, op = ctx
    rp = (1.0, 0.5, 0.5)
    for cls, seeds in (("normal", [1000, 1001]), ("fault", [1002])):
        profs = _profiles(cfg, seeds, cls, hours=2.0)
        a = run_supervised(op, pid, profs, cfg, RuleSupervisor(pr, *rp), pr, sl, cls)
        llm = _llm(CallableBackend(_rule_from_payload(pr, rp)))
        b = run_supervised(op, pid, profs, cfg, llm, pr, sl, cls, log_dir=tmp_path / cls, compress_logs=True)
        np.testing.assert_allclose(b.F_V_t, a.F_V_t, atol=1e-9)
        np.testing.assert_allclose(b.T_sp_t, a.T_sp_t, atol=1e-9)
        Ma, Mb = run_metrics(a, cfg.reactor, em, Pn, cfg.safety, cls), run_metrics(b, cfg.reactor, em, Pn, cfg.safety,
                                                                                    cls)
        for x, y in zip(Ma, Mb):
            assert y["E"] == pytest.approx(x["E"], rel=1e-9) and y["success"] == x["success"]
        assert (tmp_path / cls / f"{seeds[0]}.jsonl.gz").exists()
        log = read_log(tmp_path / cls / f"{seeds[0]}.jsonl.gz")
        assert log["header"]["supervisor"]["name"] == "llm"
        assert {d["meta"]["llm"]["action"] for d in log["decisions"]} <= {"hold", "set"}


def test_aggressive_llm_is_contained_by_safety_layer(ctx, tmp_path):
    """Her adımda en uç (pay ≈ 0) noktayı isteyen LLM bile pay korumasını aşamaz."""
    cfg, _, _, pr, sl, pid, op = ctx
    s = cfg.safety_layer
    sup = _llm(CallableBackend(lambda *a: dict(action="set", F_V=99.0, T_sp=130.0, rationale="uç")))
    profs = _profiles(cfg, [1003, 1004], "fault", hours=2.0)
    sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, "fault", log_dir=tmp_path)
    assert sim.F_V_t.max() <= s.F_V_max + 1e-9 and sim.T_sp_t.max() <= s.T_sp_max + 1e-9
    for seed in (1003, 1004):
        for d in read_log(tmp_path / f"{seed}.jsonl")["decisions"]:
            assert d["safety"]["status"] in ("clipped", "projected")
            assert d["safety"]["predicted"]["margin_C_hat"] >= s.margin_guard_C - 1e-6 \
                or "margin_infeasible" in d["safety"]["reasons"]


def test_cache_record_then_replay(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op = ctx
    rp = (1.0, 0.5, 0.5)
    profs = _profiles(cfg, [1005], "fault", hours=1.5)
    cpath = tmp_path / "cache.jsonl.gz"
    be = CallableBackend(_rule_from_payload(pr, rp))
    a = run_supervised(op, pid, profs, cfg, _llm(be, cache=ResponseCache(cpath, "record")), pr, sl, "fault")
    n_calls = be.calls
    assert n_calls > 0 and cpath.exists()
    dead = CallableBackend(lambda *x: pytest.fail("replay modunda arka uç çağrılmamalı"))
    rep = _llm(dead, cache=ResponseCache(cpath, "replay"))
    b = run_supervised(op, pid, profs, cfg, rep, pr, sl, "fault")
    np.testing.assert_array_equal(a.x, b.x)
    assert rep.stats["cache_hits"] == n_calls and rep.stats["calls"] == 0
    # farklı sistem promptu -> farklı anahtar -> replay'de önbellek ıskası (hata = hold)
    other = _llm(dead, system="başka", cache=ResponseCache(cpath, "replay"), max_consecutive_errors=10 ** 6)
    run_supervised(op, pid, profs, cfg, other, pr, sl, "fault")
    assert other.stats["cache_hits"] == 0 and other.stats["errors"] > 0


def test_hold_decision_logs_rationale(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op = ctx
    profs = _profiles(cfg, [1000], hours=0.5)
    sup = _llm(CallableBackend(lambda *a: dict(action="hold", F_V=0.0, T_sp=0.0, rationale="bekle")))
    sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, log_dir=tmp_path)
    hold = run_supervised(op, pid, profs, cfg, HoldSupervisor(), pr, sl)
    np.testing.assert_array_equal(sim.x, hold.x)
    log = read_log(tmp_path / "1000.jsonl")
    assert all(d["proposal"] is None and d["rationale"] == "bekle" for d in log["decisions"])
    assert log["summary"]["n_hold"] + log["summary"]["n_safety_override"] == log["summary"]["n_decisions"]


def test_observation_payload_excludes_limits(ctx, tmp_path):
    cfg, _, _, pr, sl, pid, op = ctx
    profs = _profiles(cfg, [1001], hours=0.5)
    got = []

    def fn(system, user, schema):
        got.append(json.loads(user[user.index("{"):user.rindex("}") + 1]))
        return dict(action="hold", F_V=0, T_sp=0, rationale="")
    run_supervised(op, pid, profs, cfg, _llm(CallableBackend(fn)), pr, sl)
    assert got and "limits" not in got[0] and "candidates" in got[0] and "trends" in got[0]


def test_config_has_llm_section():
    cfg = load_config()
    assert cfg.llm.backend == "claude_cli" and cfg.llm.cache_path.endswith(".jsonl.gz")
    assert cfg.llm.cache_mode in ("record", "replay", "off")


def test_max_calls_cap_stops_run(ctx):
    cfg, _, _, pr, sl, pid, op = ctx
    profs = _profiles(cfg, [1000], hours=1.0)
    be = CallableBackend(lambda *a: dict(action="hold", F_V=0, T_sp=0, rationale=""))
    sup = _llm(be, max_calls=3, concurrency=1)
    with pytest.raises(LLMUnavailable):
        run_supervised(op, pid, profs, cfg, sup, pr, sl)
    assert be.calls == 3
