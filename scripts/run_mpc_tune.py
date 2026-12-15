"""Aşama 4-2 — ekonomik MPC ön ayarı (LLM çağrısı YOK). Plan: docs/plan_mpc.md §5.

Kullanım:  python scripts/run_mpc_tune.py [--write-config] [--workers 6]
Tohumlar: train (1000–1009) + hybrid_calib (5000–5059), normal + arıza. Final kümeleri (4000–4029, 6000–6059)
KULLANILMAZ (assert ile denetlenir).
Izgara (MPC-nom; 4-1'deki sık hedef değişikliğine karşı iki kaldıraç):
    move_weight ∈ {0,05; 0,2; 0,5} [kJ/mol B / tam aralık],  hold_eps ∈ {0,02; 0,1} [kJ/mol B]
Seçim kuralı (önceden sabit; sonuçlara bakılıp DEĞİŞTİRİLMEZ):
    1. her iki sınıfta başarı ≥ %95
    2. en düşük normal sınıf ortalama E (projenin amacı)
    3. en iyi E'ye 0,05 kJ/mol B yakın olanlar arasında en düşük ön ısıtıcı üst doyumu
    4. ona da 0,05 puan yakın olanlar arasında en az T_sp değişikliği
EKF kolu aynı MPC ayarlarını kullanır (M3 adil olsun); seçilen ayarla bir kez, yalnız bilgi amaçlı koşulur.
Çıktılar: results/mpc/tuning/ (grid.csv, runs.csv, selection.json, summary.txt). --write-config ile config [mpc]'ye
yazılır ve DONDURULUR.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cstr import load_config  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.params import DEFAULT_CONFIG  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.stats import wilson  # noqa: E402
from cstr.supervisor import RuleSupervisor, build, build_mpc, run_supervised  # noqa: E402

OUT = ROOT / "results" / "mpc" / "tuning"
GRID = dict(move_weight=[0.05, 0.2, 0.5], hold_eps=[0.02, 0.1])
E_TIE, SAT_TIE_PP, MIN_SUCCESS = 0.05, 0.05, 0.95


def seeds_of(cfg):
    s = list(cfg.seeds.train) + list(cfg.seeds.hybrid_calib)
    assert not set(s) & (set(cfg.seeds.final_test) | set(cfg.seeds.hybrid_test))
    return s


def job(args):
    arm, params, cls = args
    cfg = load_config()
    cfg = dataclasses.replace(cfg, mpc=dataclasses.replace(cfg.mpc, **params))
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    op = nominal_point(cfg)
    seeds = seeds_of(cfg)
    profs = profiles(cfg, seeds, cls)
    if arm == "rule":
        rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
        sup = RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    else:
        sup = build_mpc(cfg, pr, pid, arm.split("_")[1])
    sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls)
    out = []
    for m, p in zip(run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls), profs):
        out.append(dict(arm=arm, **params, cls=cls, seed=m["seed"], fault_type=(p.fault or {}).get("type", ""),
                        success=bool(m["success"]), E=m["E"], P=m["P_mean"], sat_hi=m["sat_hi_frac"],
                        max_e=m["max_abs_err"], n_T_sp_changes=m.get("n_T_sp_changes", 0),
                        TV_F_V=m.get("TV_F_V", 0), n_projected=m.get("n_projected", 0)))
    return out


def summarize(rows, arm, params):
    R = [r for r in rows if r["arm"] == arm and all(r[k] == v for k, v in params.items())]
    g = lambda cls, k, ft=None: np.array([float(r[k]) for r in R  # noqa: E731
                                          if r["cls"] == cls and (ft is None or r["fault_type"] == ft)])
    s_n, s_f = g("normal", "success"), g("fault", "success")
    return dict(arm=arm, **params, n=len(s_n), succ_normal=int(s_n.sum()), succ_fault=int(s_f.sum()),
                succ_normal_lo=wilson(int(s_n.sum()), len(s_n))[0], E_normal=g("normal", "E").mean(),
                E_fault=g("fault", "E").mean(), P_normal=g("normal", "P").mean(),
                sat_pre_pct=100 * g("fault", "sat_hi", "preheater").mean(),
                maxe_pre=g("fault", "max_e", "preheater").max(), dTsp_normal=g("normal", "n_T_sp_changes").mean(),
                TVFV_normal=g("normal", "TV_F_V").mean(), proj_normal=g("normal", "n_projected").mean())


def select(S):
    feas = [s for s in S if s["succ_normal"] / s["n"] >= MIN_SUCCESS and s["succ_fault"] / s["n"] >= MIN_SUCCESS]
    if not feas:
        return None, feas
    e_best = min(s["E_normal"] for s in feas)
    c1 = [s for s in feas if s["E_normal"] <= e_best + E_TIE]
    sat_best = min(s["sat_pre_pct"] for s in c1)
    c2 = [s for s in c1 if s["sat_pre_pct"] <= sat_best + SAT_TIE_PP]
    return min(c2, key=lambda s: s["dTsp_normal"]), feas


def write_config(sel: dict):
    p = Path(DEFAULT_CONFIG)
    s = p.read_text()
    start = s.index("[mpc]")
    head, sec = s[:start], s[start:]
    for k, v in sel.items():
        sec, n = re.subn(rf"^({re.escape(k)}\s*=\s*)([^\s#]+)", lambda m: m.group(1) + f"{float(v):g}", sec,
                         count=1, flags=re.M)
        if n != 1:
            raise RuntimeError(k)
    old = "# Ayarlar final kümelerine (4000–4029, 6000–6059) bakılmadan sabitlenir; ön ayar yalnız train + hybrid_calib üzerinde."
    new = ("# 4-2'de train + hybrid_calib üzerinde AYARLANDI (scripts/run_mpc_tune.py -> results/mpc/tuning/selection.json)\n"
           "# ve DONDURULDU; final kümeleri (4000–4029, 6000–6059) öncesi değiştirilmez.")
    head = head.replace(old, new)
    p.write_text(head + sec)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    combos = [dict(zip(GRID, c)) for c in itertools.product(*GRID.values())]
    jobs = [("mpc_nom", c, cls) for c in combos for cls in ("normal", "fault")] + \
           [("rule", {}, cls) for cls in ("normal", "fault")]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for out in ex.map(job, jobs):
            rows += out
            print(f"bitti: {out[0]['arm']} {({k: out[0][k] for k in GRID if k in out[0]})} {out[0]['cls']}", flush=True)
    S = [summarize(rows, "mpc_nom", c) for c in combos]
    best, feas = select(S)
    L = [f"MPC ön ayarı — train + hybrid_calib (n = {S[0]['n']}), normal + arıza; final kümeleri kullanılmadı",
         f"{'move_w':>7s}{'hold':>6s}{'başarı n/a':>12s}{'E norm':>8s}{'E arz':>8s}{'P norm':>8s}{'önıs doy%':>10s}"
         f"{'önıs maks|e|':>13s}{'#ΔT_sp':>8s}{'TV F/V':>8s}{'izdüşüm':>8s}"]
    rule = [r for r in rows if r["arm"] == "rule"]
    rg = lambda cls, k, ft=None: np.array([float(r[k]) for r in rule if r["cls"] == cls  # noqa: E731
                                           and (ft is None or r["fault_type"] == ft)])
    for s in S:
        L.append(f"{s['move_weight']:7.2f}{s['hold_eps']:6.2f}{s['succ_normal']:>6d}/{s['succ_fault']:<5d}"
                 f"{s['E_normal']:8.2f}{s['E_fault']:8.2f}{s['P_normal']:8.1f}{s['sat_pre_pct']:10.2f}"
                 f"{s['maxe_pre']:13.2f}{s['dTsp_normal']:8.1f}{s['TVFV_normal']:8.1f}{s['proj_normal']:8.1f}")
    L.append(f"{'kural':>13s}{int(rg('normal', 'success').sum()):>6d}/{int(rg('fault', 'success').sum()):<5d}"
             f"{rg('normal', 'E').mean():8.2f}{rg('fault', 'E').mean():8.2f}{rg('normal', 'P').mean():8.1f}"
             f"{100 * rg('fault', 'sat_hi', 'preheater').mean():10.2f}{rg('fault', 'max_e', 'preheater').max():13.2f}"
             f"{rg('normal', 'n_T_sp_changes').mean():8.1f}{rg('normal', 'TV_F_V').mean():8.1f}"
             f"{rg('normal', 'n_projected').mean():8.1f}")
    if best is None:
        L.append("KISITI SAĞLAYAN AYAR YOK — dondurma yapılmadı.")
    else:
        sel = {k: best[k] for k in GRID}
        L.append(f"SEÇİLEN: {sel}  (kural: başarı ≥ %{100 * MIN_SUCCESS:g} -> en düşük normal E (±{E_TIE}) -> "
                 f"en düşük ön ısıtıcı doyumu (±{SAT_TIE_PP} puan) -> en az T_sp değişikliği)")
        # EKF kolu, seçilen ayarla (bilgi amaçlı)
        with ProcessPoolExecutor(max_workers=2) as ex:
            for out in ex.map(job, [("mpc_ekf", sel, "normal"), ("mpc_ekf", sel, "fault")]):
                rows += out
        se = summarize(rows, "mpc_ekf", sel)
        L.append(f"{'EKF':>13s}{se['succ_normal']:>6d}/{se['succ_fault']:<5d}{se['E_normal']:8.2f}{se['E_fault']:8.2f}"
                 f"{se['P_normal']:8.1f}{se['sat_pre_pct']:10.2f}{se['maxe_pre']:13.2f}{se['dTsp_normal']:8.1f}"
                 f"{se['TVFV_normal']:8.1f}{se['proj_normal']:8.1f}   (seçilen ayarla, bilgi amaçlı)")
        (OUT / "selection.json").write_text(json.dumps(dict(
            selection=sel, grid=GRID, rule=dict(min_success=MIN_SUCCESS, E_tie=E_TIE, sat_tie_pp=SAT_TIE_PP),
            summary=S, ekf=se, seeds=seeds_of(load_config())), indent=1, default=float), encoding="utf-8")
        if args.write_config:
            write_config(sel)
            L.append(f"config [mpc] güncellendi ve donduruldu: {sel}")
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(S[0]))
        w.writeheader()
        w.writerows(S)
    text = "\n".join(L)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
