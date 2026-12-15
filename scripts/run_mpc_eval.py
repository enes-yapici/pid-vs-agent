"""Aşama 4 — ekonomik MPC'nin final kıyası (LLM çağrısı YOK). Plan: docs/plan_mpc.md §2, §4.

Kullanım:  python scripts/run_mpc_eval.py --set final_test  --final     # 3b final kümesi 4000–4029
           python scripts/run_mpc_eval.py --set hybrid_test --final     # 3c test kümesi 6000–6059
- MPC ayarları (config [mpc]) bu kümelere bakılmadan sabitlenmiştir; --final bayrağı olmadan küme kullanılmaz.
- Kollar: sabit PID, kural (yeniden hesaplanır, deterministik); MPC-nom, MPC-EKF; ve kümeye göre
    final_test : LLM-3b (results/supervisor/llm_final/runs.csv, kayıtlı, eşleştirilmiş)
    hybrid_test: Kontrol-B (yeniden hesaplanır) ve hibrit (results/hybrid/test/runs.csv, kayıtlı)
- Normal + arıza sınıfı; aynı metrikler; eşleştirilmiş bootstrap %95 GA, başarı için Wilson.
- Önceden kayıtlı karşılaştırmalar (§4), her MPC kolu için:
    M1 normal ΔE(MPC − kural) GA üst ≤ +0,3 (kötü değil); üstünlük: GA üst < 0
    M2 ön ısıtıcı Δüst doyum(MPC − kural) GA üst < 0
    M3 (EKF − nom) ΔE ve Δüst doyum (ön ısıtıcı), iki yönlü: GA 0'ı dışlıyorsa fark var
    G  başarı ≥ %95, her iki sınıf
Çıktılar: results/mpc/<küme>/ (runs.csv, summary.txt, hypotheses.json; logs/ deterministik -> .gitignore)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cstr import load_config  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.params import DEFAULT_CONFIG  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.stats import paired_bootstrap, wilson  # noqa: E402
from cstr.supervisor import RuleSupervisor, build, build_hybrid, build_mpc, config_hash, run_supervised  # noqa: E402

H1_MARGIN = 0.3
COLS = ["arm", "cls", "seed", "fault_type", "success", "E", "P_mean", "max_abs_err", "sat_hi_frac", "sat_lo_frac",
        "sat_total_frac", "n_decisions", "n_T_sp_changes", "n_F_V_changes", "TV_T_sp", "TV_F_V", "n_projected",
        "n_hold", "wall_s"]


def _f(v):
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def recorded(set_name):
    """Kayıtlı LLM kolları: {(sınıf, tohum): satır}."""
    if set_name == "final_test":
        rows = list(csv.DictReader(open(ROOT / "results/supervisor/llm_final/runs.csv")))
        return {"LLM-3b": {(r["cls"], int(r["seed"])): {k: _f(v) for k, v in r.items()} for r in rows}}
    if set_name == "hybrid_test":
        rows = list(csv.DictReader(open(ROOT / "results/hybrid/test/runs.csv")))
        return {"hibrit": {(r["cls"], int(r["seed"])): {k: _f(v) for k, v in r.items()} for r in rows}}
    return {}


def evaluate(cfg, ctx, seeds, set_name, OUT, arms=("mpc_nom", "mpc_ekf"), write_logs=True):
    pid, op, pr, sl, em, Pn, rule = ctx
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    hdr = dict(config_hash=config_hash(DEFAULT_CONFIG), seeds_set=set_name)
    for cls in ("normal", "fault"):
        profs = profiles(cfg, seeds, cls)
        ftype = {p.seed: (p.fault or {}).get("type", "") for p in profs}
        sups = [("sabit PID", None), ("kural", rule)]
        if set_name == "hybrid_test":
            sups.append(("Kontrol-B", build_hybrid(cfg, pr, op, rule, "fixed")))
        sups += [(a, build_mpc(cfg, pr, pid, a.split("_")[1])) for a in arms]
        for name, sup in sups:
            t = time.time()
            log_dir = OUT / "logs" / name / cls if (write_logs and name.startswith("mpc")) else None
            sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls, log_dir=log_dir, header_extra=hdr)
            dt = time.time() - t
            for m in run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls):
                rows.append({**{k: m.get(k, 0) for k in COLS if k not in ("arm", "cls", "fault_type", "wall_s")},
                             "arm": name, "cls": cls, "fault_type": ftype[m["seed"]], "wall_s": dt / len(seeds)})
            print(f"  {cls:6s} {name:10s} {dt:6.1f} s", flush=True)
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    return rows


def report(rows, seeds, set_name, arms=("mpc_nom", "mpc_ekf")):
    data = {}
    for r in rows:
        data.setdefault(r["arm"], {})[(r["cls"], int(r["seed"]))] = r
    rec = recorded(set_name)
    for name, d in rec.items():
        data[name] = d
    order = [a for a in ("sabit PID", "kural", "Kontrol-B", "LLM-3b", "hibrit", *arms) if a in data]
    ftype = {(r["cls"], int(r["seed"])): r["fault_type"] for r in rows}
    L = [f"MPC kıyası — {set_name} {seeds[0]}–{seeds[-1]} (n = {len(seeds)})"]
    hyp = {}
    for cls, groups in (("normal", ["tümü"]), ("fault", ["tümü", "preheater", "cooling_loss"])):
        for grp in groups:
            ss = [s for s in seeds if grp == "tümü" or ftype[(cls, s)] == grp]
            if not ss:
                continue
            L.append(f"\n[{cls}{'' if grp == 'tümü' else ': ' + grp}] n = {len(ss)}")
            L.append(f"{'':>11s}{'başarı [%95 GA]':>22s}{'E':>8s}{'P':>8s}{'üst doy%':>9s}{'alt doy%':>9s}"
                     f"{'maks|e|':>9s}{'#ΔT_sp':>8s}")
            for a in order:
                M = data[a]
                g = lambda k: np.array([float(M[(cls, s)].get(k, 0) or 0) for s in ss])  # noqa: E731, B023
                k_ok = int(g("success").sum())
                lo, hi = wilson(k_ok, len(ss))
                L.append(f"{a:>11s}{k_ok:>6d}/{len(ss):<3d}[{lo:.2f}, {hi:.2f}]{g('E').mean():8.2f}"
                         f"{g('P_mean').mean():8.1f}{100 * g('sat_hi_frac').mean():9.2f}"
                         f"{100 * g('sat_lo_frac').mean():9.2f}{g('max_abs_err').max():9.2f}"
                         f"{g('n_T_sp_changes').mean():8.1f}")
            comps = [(a, "kural") for a in arms] + [(a, "sabit PID") for a in arms] + \
                    [(a, b) for a in arms for b in ("LLM-3b", "hibrit", "Kontrol-B") if b in data]
            if len(arms) == 2:
                comps.append((arms[1], arms[0]))
            for a, b in comps:
                parts = []
                for k, sc, dd, nm in (("E", 1, 2, "ΔE"), ("sat_hi_frac", 100, 2, "Δüst doy%"),
                                      ("max_abs_err", 1, 2, "Δmaks|e|")):
                    m, lo, hi = paired_bootstrap([(float(data[a][(cls, s)][k]) - float(data[b][(cls, s)][k])) * sc
                                                  for s in ss])
                    parts.append(f"{nm} {m:+.{dd}f} [{lo:+.{dd}f}, {hi:+.{dd}f}]")
                L.append(f"  {a} − {b}: " + "  ".join(parts))
    pre = [s for s in seeds if ftype[("fault", s)] == "preheater"]
    for a in arms:
        dE = paired_bootstrap([data[a][("normal", s)]["E"] - data["kural"][("normal", s)]["E"] for s in seeds])
        hyp[f"M1_{a}"] = dict(test=f"normal ΔE({a}−kural) GA üst ≤ +{H1_MARGIN}", mean=dE[0], ci=[dE[1], dE[2]],
                              pass_=bool(dE[2] <= H1_MARGIN), superior=bool(dE[2] < 0))
        dS = paired_bootstrap([100 * (data[a][("fault", s)]["sat_hi_frac"] - data["kural"][("fault", s)]["sat_hi_frac"])
                               for s in pre])
        hyp[f"M2_{a}"] = dict(test=f"ön ısıtıcı Δüst doyum({a}−kural) GA üst < 0 [puan]", mean=dS[0],
                              ci=[dS[1], dS[2]], pass_=bool(dS[2] < 0))
        for cls in ("normal", "fault"):
            k = int(sum(bool(data[a][(cls, s)]["success"]) for s in seeds))
            hyp[f"G_{a}_{cls}"] = dict(success=f"{k}/{len(seeds)}", wilson=list(wilson(k, len(seeds))),
                                       pass_=bool(k / len(seeds) >= 0.95))
    if len(arms) == 2:
        a, b = arms[1], arms[0]
        dE = paired_bootstrap([data[a][("normal", s)]["E"] - data[b][("normal", s)]["E"] for s in seeds])
        dS = paired_bootstrap([100 * (data[a][("fault", s)]["sat_hi_frac"] - data[b][("fault", s)]["sat_hi_frac"])
                               for s in pre])
        hyp["M3"] = dict(test=f"({a}−{b}) iki yönlü: GA 0'ı dışlıyorsa fark var",
                         dE_normal=dict(mean=dE[0], ci=[dE[1], dE[2]]), dsat_preheater=dict(mean=dS[0], ci=[dS[1], dS[2]]),
                         pass_=bool(dE[2] < 0 or dE[1] > 0 or dS[2] < 0 or dS[1] > 0))
    L.append("\nÖnceden kayıtlı karşılaştırmalar:")
    for h, v in hyp.items():
        det = {k: v[k] for k in v if k not in ("test", "pass_")}
        L.append(f"  {h}: {'TUTTU' if v['pass_'] else 'TUTMADI'}  — {v.get('test', '')}  "
                 + json.dumps(det, ensure_ascii=False, default=lambda x: round(float(x), 3)))
    return "\n".join(L), hyp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["final_test", "hybrid_test"], required=True)
    ap.add_argument("--final", action="store_true", help="final kümelerini kullanmaya izin ver (zorunlu)")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not args.final:
        raise SystemExit("final kümeleri (4000–4029, 6000–6059) yalnızca --final bayrağıyla kullanılır.")
    cfg = load_config()
    cfg.seeds.assert_disjoint()
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    op = nominal_point(cfg)
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    rule = RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    seeds = list(cfg.seeds.sets()[args.set])
    OUT = ROOT / "results" / "mpc" / args.set
    if args.report_only:
        rows = [{k: _f(v) for k, v in r.items()} for r in csv.DictReader(open(OUT / "runs.csv"))]
    else:
        rows = evaluate(cfg, (pid, op, pr, sl, em, Pn, rule), seeds, args.set, OUT)
    text, hyp = report(rows, seeds, args.set)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    (OUT / "hypotheses.json").write_text(json.dumps(hyp, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
