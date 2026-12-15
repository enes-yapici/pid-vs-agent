"""Aşama 3c-2 — dedektör ve Kontrol-B kalibrasyonu (LLM çağrısı YOK). Plan: docs/plan_hibrit.md §1.3, §5.

Kullanım:  python scripts/run_hybrid_calibrate.py [--write-config]
Tohumlar: train (1000–1009) + hybrid_calib (5000–5059), normal + arıza. hybrid_test (6000–6059) KULLANILMAZ.
Güvenlik ayarları, PID, değişim hızları ve metrikler Aşama 3b ile aynı (sonuçlar 3b ile kıyaslanabilir kalsın).

A) Dedektör eşikleri (çevrim dışı ızgara):
   Hibrit, ilk alarma kadar kuralla bit düzeyinde aynıdır (test: test_never_alarming_hybrid_equals_rule). Bu yüzden
   kural koşularında her örnekteki izleme sinyalleri BİR KEZ kaydedilir; her eşik bileşimi için alarm zaman serisi
   çevrim dışı hesaplanır ve yer gerçeğiyle (profile.fault; yalnız burada) karşılaştırılır.
   Metrikler:
     normal sınıf : alarm veren koşu oranı (fa_runs), koşu başına alarm başlangıcı (fa_events)
     arıza sınıfı : arıza öncesi yanlış alarm; ön ısıtıcıda arıza başlangıcından sonraki 5 dk içinde alarm (det_pre);
                    "işletmeyi etkileyen" soğutma kaybında (kural koşusunda arıza penceresinde alt doyum ya da
                    |e| > 0,5 °C) arıza penceresinde alarm (det_cool_rel)
   Seçim kuralı: kısıtlar fa_runs ≤ 0,10, fa_events ≤ 0,15 (normal) ve det_pre ≥ 0,95; sağlayanlar arasında sözlük
   sırasıyla: en az toplam yanlış alarm (normal + arıza öncesi), en yüksek det_pre (plan §1.2: "öncelik kaçırmamak"),
   en yüksek det_cool_rel, sonra EN TUTUCU bileşim (kalıcılık ve eşiklerin ızgara sıra toplamı en büyük; görülmemiş
   tohumlarda yanlış alarm riskini azaltır), en son en kısa ortalama ön ısıtıcı gecikmesi.
   Not (2026-12-14; yalnız kalibrasyon kümesine bakılarak, hybrid_test'e bakılmadan; bu son düzeltmedir):
     1. sürüm: gecikme tutuculuktan önce -> çok sayıda eşitlikte ızgara sırası en duyarlı zayıf eşikleri ve en kısa
        kalıcılığı seçti (~30 s kazanç için daha yüksek yanlış alarm riski).
     2. sürüm: tutuculuk tespitten önce -> kısıt sınırına itti (det_pre 0,971; bir ön ısıtıcıda 30 dk gecikme).
     3. sürüm (bu): planın kendi önceliği — önce yanlış alarm, sonra tespit, sonra tutuculuk.
B) Kontrol-B Δc (kapalı çevrim, seçilen dedektörle): Δc ∈ {0,5; 1,0; 1,5; 2,0; 2,5; 3,0} °C.
   Seçim kuralı (önceden sabit): ön ısıtıcı arızasında ortalama üst doyumu en küçük Δc; en iyiye 0,1 puan
   yakın olanlar arasında en küçük Δc (daha az enerji). Kontrol-B böylece H3 için en güçlü LLM'siz rakip olur.
C) LLM danışman aralığı: advice_span_C = max(2,0; Δc* + 1,0) — en iyi sabit pay, LLM aralığının içinde ve en az
   1 °C yukarı pay kalır (aynı güvenlik ayarları içinde).
Çıktılar: results/hybrid/calibration/ (detector_grid.csv, detector_feasible_top.csv, controlb.csv, selection.json,
summary.txt). --write-config ile seçilen değerler config [hybrid] bölümüne yazılır (test öncesi dondurma).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cstr import load_config  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.params import DEFAULT_CONFIG  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.supervisor import (FaultDetector, RuleSupervisor, Supervisor, build, build_hybrid,  # noqa: E402
                             detection_metrics, run_supervised)

OUT = ROOT / "results" / "hybrid" / "calibration"
GRID = dict(det_T0_drop_C=[1.5, 2.0, 2.5], det_T0_below_env_C=[0.0, 0.3, 0.6], det_sat_lo_frac=[0.02, 0.05, 0.1],
            det_sat_hi_frac=[0.1, 0.2, 0.3], det_err_C=[0.3, 0.5, 0.7], det_mismatch_C=[0.6, 0.8, 1.0],
            det_persist_n=[3, 6, 9])
DELTAS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
FA_RUNS_MAX, FA_EVENTS_MAX, DET_PRE_MIN, MAX_DELAY_MIN = 0.10, 0.15, 0.95, 5.0
SAT_TIE_PP = 0.1


class _Recorder(Supervisor):
    """Kural + izleme sinyali kaydı; hiçbir zaman zorunlu karar istemez (yörünge = kural)."""
    name = "rule_rec"

    def __init__(self, rule):
        self.rule = rule

    def attach(self, n, Ts):
        self.k, self.sig = [], []

    def monitor(self, k, sig):
        self.k.append(k)
        self.sig.append({s: v.copy() for s, v in sig.items()})
        return np.zeros(len(sig["T0_short"]), bool)

    def decide_batch(self, obs_list):
        return self.rule.decide_batch(obs_list)

    def config(self):
        return self.rule.config()


def record(cfg, ctx, seeds, cls):
    pid, op, pr, sl, em, Pn, rule = ctx
    profs = profiles(cfg, seeds, cls)
    rec = _Recorder(rule)
    sim = run_supervised(op, pid, profs, cfg, rec, pr, sl, cls)
    S = {s: np.stack([d[s] for d in rec.sig], axis=1) for s in rec.sig[0]}       # (n, K)
    return dict(profs=profs, sim=sim, sig=S, k=np.array(rec.k))


def run_lengths(cond):
    rl = np.zeros(cond.shape, np.int32)
    cur = np.zeros(cond.shape[0], np.int32)
    for j in range(cond.shape[1]):
        cur = np.where(cond[:, j], cur + 1, 0)
        rl[:, j] = cur
    return rl


def rising(a):
    return (a[:, 1:] & ~a[:, :-1]).sum(axis=1) + a[:, 0]


def relevant_cooling(rec, cfg):
    """Kural koşusunda arıza penceresinde alt doyum ya da |e| > 0,5 °C görülen soğutma kaybı olayları."""
    sim, Ts = rec["sim"], cfg.control.Ts
    out = []
    for i, p in enumerate(rec["profs"]):
        f = p.fault
        if not f or f["type"] != "cooling_loss":
            out.append(False)
            continue
        k0, k1 = int(round(f["t_start"] / Ts)), int(round(f["t_end"] / Ts))
        e = np.abs(sim.x[i, k0:k1, 4] - sim.T_sp_t[i, k0:k1])
        lo = (sim.v[i, k0:k1] < sim.u_lo[i, k0:k1]).any()
        out.append(bool(lo or (e > 0.5).any()))
    return np.array(out)


def grid_eval(cfg, recN, recF):
    T0n, env = cfg.reactor.T0, cfg.disturbances.T0_envelope
    Ts = cfg.control.Ts
    kN, kF = recN["k"], recF["k"]
    # yer gerçeği (YALNIZ burada)
    fF = [p.fault for p in recF["profs"]]
    pre = np.array([f["type"] == "preheater" for f in fF])
    cool_rel = relevant_cooling(recF, cfg)
    t_s = np.array([f["t_start"] for f in fF])
    t_e = np.array([f["t_end"] for f in fF])
    tF = kF * Ts
    win5 = (tF[None, :] >= t_s[:, None]) & (tF[None, :] <= t_s[:, None] + MAX_DELAY_MIN / 60)
    winf = (tF[None, :] >= t_s[:, None]) & (tF[None, :] <= t_e[:, None])
    before = tF[None, :] < t_s[:, None]

    def conds(S, name, th):
        if name == "det_T0_drop_C":
            return (S["T0_short"] - S["T0_long"]) < -th
        if name == "det_T0_below_env_C":
            return S["T0_short"] < T0n - (env + th)
        if name == "det_sat_lo_frac":
            return S["sat_lo_short"] > th
        if name == "det_sat_hi_frac":
            return S["sat_hi_mid"] > th
        if name == "det_err_C":
            return np.abs(S["e_mid"]) > th
        return np.abs(S["margin_obs_mid"] - S["margin_pred"]) > th

    sig_names = [n for n in GRID if n != "det_persist_n"]
    RL = {}
    for tag, rec in (("N", recN), ("F", recF)):
        for name in sig_names:
            for th in GRID[name]:
                RL[(tag, name, th)] = run_lengths(conds(rec["sig"], name, th))
    rows = []
    for combo in itertools.product(*[GRID[n] for n in sig_names], GRID["det_persist_n"]):
        par = dict(zip(sig_names + ["det_persist_n"], combo))
        p = par["det_persist_n"]
        res = {}
        for tag in ("N", "F"):
            P = [RL[(tag, n, par[n])] >= p for n in sig_names]
            P1, P2, P3, P4, P5, P6 = P
            res[tag] = P1 | P2 | P3 | (P4 & P5) | (P6 & (P4 | P5))
        aN, aF = res["N"], res["F"]
        fa_runs = float(aN.any(axis=1).mean())
        fa_events = float(rising(aN).mean())
        pre_fa = float(rising(aF & before).mean())
        det5 = (aF & win5).any(axis=1)
        det_pre = float(det5[pre].mean()) if pre.any() else np.nan
        first = np.where((aF & winf).any(axis=1), np.argmax(aF & winf, axis=1), -1)
        delays = [(tF[first[i]] - t_s[i]) * 60 for i in np.where(pre & (first >= 0))[0]]
        det_cool = float((aF & winf).any(axis=1)[cool_rel].mean()) if cool_rel.any() else np.nan
        rows.append(dict(**par, fa_runs=fa_runs, fa_events=fa_events, prefault_fa=pre_fa, det_pre=det_pre,
                         delay_pre_mean_min=float(np.mean(delays)) if delays else np.nan,
                         delay_pre_max_min=float(np.max(delays)) if delays else np.nan, det_cool_rel=det_cool))
    meta = dict(n_normal=len(recN["profs"]), n_fault=len(fF), n_preheater=int(pre.sum()),
                n_cooling=int((~pre).sum()), n_cooling_relevant=int(cool_rel.sum()))
    return rows, meta


def select_detector(rows):
    feas = [r for r in rows if r["fa_runs"] <= FA_RUNS_MAX and r["fa_events"] <= FA_EVENTS_MAX
            and r["det_pre"] >= DET_PRE_MIN]
    def conservative(r):     # ızgara sıra toplamı: büyük eşik ve uzun kalıcılık = daha tutucu
        return sum(GRID[k].index(r[k]) for k in GRID)
    key = lambda r: (r["fa_events"] + r["prefault_fa"], -r["det_pre"],  # noqa: E731
                     -np.nan_to_num(r["det_cool_rel"]), -conservative(r),
                     np.nan_to_num(r["delay_pre_mean_min"], nan=99))
    feas.sort(key=key)
    return feas


def closed_loop(cfg, ctx, seeds, deltas):
    pid, op, pr, sl, em, Pn, rule = ctx
    rows = []
    for cls in ("normal", "fault"):
        profs = profiles(cfg, seeds, cls)
        ft = [p.fault.get("type", "") if p.fault else "" for p in profs]
        arms = [("fixed_pid", None), ("rule", rule)]
        for dc in deltas:
            c2 = dataclasses.replace(cfg, hybrid=dataclasses.replace(cfg.hybrid, control_b_delta_C=dc))
            arms.append((f"control_b_{dc:g}", build_hybrid(c2, pr, op, rule, "fixed")))
        for name, sup in arms:
            sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls)
            M = run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls)
            for m, f, p in zip(M, ft, profs):
                r = dict(arm=name, cls=cls, seed=m["seed"], fault_type=f, success=bool(m["success"]), E=m["E"],
                         P=m["P_mean"], sat_hi=m["sat_hi_frac"], sat_lo=m["sat_lo_frac"], max_e=m["max_abs_err"],
                         n_T_sp_changes=m.get("n_T_sp_changes", 0), TV_F_V=m.get("TV_F_V", 0))
                if name.startswith("control_b"):
                    r.update(n_alarm_events=m["n_alarm_events"], active_min=m["active_min"])
                    dm = detection_metrics(m["alarm_on_k"], p.fault, cfg.control.Ts)
                    r.update(detected=dm["detected"], delay_min=dm["delay_min"])
                rows.append(r)
    return rows


def summarize_cl(rows):
    out = []
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    for arm in arms:
        for cls, grp in (("normal", None), ("fault", None), ("fault", "preheater"), ("fault", "cooling_loss")):
            R = [r for r in rows if r["arm"] == arm and r["cls"] == cls and (grp is None or r["fault_type"] == grp)]
            if not R:
                continue
            g = lambda k: np.array([float(r[k]) for r in R])  # noqa: E731
            d = dict(arm=arm, cls=cls, group=grp or "tümü", n=len(R), success=int(g("success").sum()),
                     E=g("E").mean(), P=g("P").mean(), sat_hi_pct=100 * g("sat_hi").mean(),
                     sat_lo_pct=100 * g("sat_lo").mean(), max_e_max=g("max_e").max(), max_e_mean=g("max_e").mean(),
                     n_T_sp_changes=g("n_T_sp_changes").mean())
            if arm.startswith("control_b"):
                d.update(alarms_per_run=g("n_alarm_events").mean(), active_min=g("active_min").mean())
            out.append(d)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def write_config(sel: dict):
    p = DEFAULT_CONFIG
    s = Path(p).read_text()
    start = s.index("[hybrid]")
    head, sec = s[:start], s[start:]
    for k, v in sel.items():
        sec, n = re.subn(rf"^({re.escape(k)}\s*=\s*)([^\s#]+)", lambda m: m.group(1) + repr_toml(v), sec, count=1,
                         flags=re.M)
        if n != 1:
            raise RuntimeError(f"config'te {k} bulunamadı")
    sec = sec.replace("# DİKKAT: det_* eşikleri ve control_b_delta_C YER TUTUCU — 3c-2'de hybrid_calib (+ train) "
                      "üzerinde, LLM'siz kalibre\n# edilip test öncesi dondurulacak.",
                      "# det_*, control_b_delta_C ve advice_span_C 3c-2'de KALİBRE EDİLDİ (train + hybrid_calib, LLM'siz;\n"
                      "# scripts/run_hybrid_calibrate.py, results/hybrid/calibration/selection.json). hybrid_test öncesi "
                      "DONDURULDU.")
    Path(p).write_text(head + sec)


def repr_toml(v):
    return str(int(v)) if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else f"{float(v):g}" \
        if not float(v).is_integer() else f"{float(v):.1f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-config", action="store_true", help="seçilen değerleri config [hybrid]'e yaz")
    args = ap.parse_args()
    cfg = load_config()
    cfg.seeds.assert_disjoint()
    seeds = list(cfg.seeds.train) + list(cfg.seeds.hybrid_calib)
    assert not set(seeds) & set(cfg.seeds.hybrid_test)
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    op = nominal_point(cfg)
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    rule = RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    ctx = (pid, op, pr, sl, em, Pn, rule)
    OUT.mkdir(parents=True, exist_ok=True)

    # A) dedektör
    recN, recF = record(cfg, ctx, seeds, "normal"), record(cfg, ctx, seeds, "fault")
    rows, meta = grid_eval(cfg, recN, recF)
    write_csv(OUT / "detector_grid.csv", rows)
    feas = select_detector(rows)
    L = [f"Kalibrasyon tohumları: train {seeds[0]}–{seeds[9]} + hybrid_calib {seeds[10]}–{seeds[-1]} "
         f"(n = {len(seeds)}); {json.dumps(meta, ensure_ascii=False)}",
         f"A) Dedektör ızgarası: {len(rows)} bileşim; kısıtları sağlayan: {len(feas)} "
         f"(fa_runs ≤ {FA_RUNS_MAX}, fa_events ≤ {FA_EVENTS_MAX}, det_pre ≥ {DET_PRE_MIN} @ {MAX_DELAY_MIN:g} dk)"]
    cur = {k: getattr(cfg.hybrid, k) for k in GRID}
    cur_row = next(r for r in rows if all(r[k] == cur[k] for k in GRID))
    L.append("  yer tutucu eşikler: " + ", ".join(f"{k}={cur_row[k]}" for k in
             ("fa_runs", "fa_events", "prefault_fa", "det_pre", "delay_pre_mean_min", "det_cool_rel")))
    if not feas:
        L.append("  KISITLARI SAĞLAYAN BİLEŞİM YOK — dondurma yapılmadı; plan §7 risk 1: durup yeniden planlanmalı.")
        (OUT / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        return 1
    write_csv(OUT / "detector_feasible_top.csv", feas[:30])
    best = feas[0]
    det_sel = {k: best[k] for k in GRID}
    L.append("  SEÇİLEN: " + ", ".join(f"{k}={v}" for k, v in det_sel.items()))
    L.append("  " + ", ".join(f"{k}={best[k]:.3f}" for k in ("fa_runs", "fa_events", "prefault_fa", "det_pre",
                                                              "delay_pre_mean_min", "delay_pre_max_min",
                                                              "det_cool_rel")))
    # duyarlılık: seçilenle aynı nicelikte (yanlış alarm, tespit) kaç bileşim var
    same = [r for r in feas if (r["fa_events"] + r["prefault_fa"], r["det_pre"])
            == (best["fa_events"] + best["prefault_fa"], best["det_pre"])]
    L.append(f"  aynı yanlış alarm ve tespit oranını veren uygun bileşim sayısı: {len(same)}")

    # B) Kontrol-B Δc (seçilen dedektörle, kapalı çevrim)
    cfg_d = dataclasses.replace(cfg, hybrid=dataclasses.replace(cfg.hybrid, **det_sel))
    cl = closed_loop(cfg_d, ctx, seeds, DELTAS)
    write_csv(OUT / "controlb_runs.csv", cl)
    S = summarize_cl(cl)
    write_csv(OUT / "controlb.csv", S)
    pre = {s["arm"]: s for s in S if s["group"] == "preheater"}
    cand = [(dc, pre[f"control_b_{dc:g}"]["sat_hi_pct"]) for dc in DELTAS]
    best_sat = min(v for _, v in cand)
    dc_star = min(dc for dc, v in cand if v <= best_sat + SAT_TIE_PP)
    span = max(2.0, dc_star + 1.0)
    L.append(f"B) Kontrol-B (kapalı çevrim, seçilen dedektör): Δc* = {dc_star:g} °C "
             f"(ön ısıtıcıda en düşük üst doyum %{best_sat:.2f}; ±{SAT_TIE_PP} puan içinde en küçük Δc)")
    L.append(f"C) LLM danışman aralığı: advice_span_C = {span:g} -> [{cfg.safety_layer.margin_guard_C:g}; "
             f"{cfg.safety_layer.margin_guard_C + span:g}] °C")
    L.append("")
    L.append(f"{'kol':<16s}{'sınıf/grup':<24s}{'n':>4s}{'başarı':>8s}{'E':>8s}{'P':>8s}{'üst doy%':>9s}{'alt doy%':>9s}"
             f"{'maks|e|':>8s}{'#ΔT_sp':>7s}{'alarm':>7s}{'aktif dk':>9s}")
    for s in S:
        L.append(f"{s['arm']:<16s}{s['cls'] + '/' + s['group']:<24s}{s['n']:>4d}{s['success']:>5d}/{s['n']:<2d}"
                 f"{s['E']:8.2f}{s['P']:8.1f}{s['sat_hi_pct']:9.2f}{s['sat_lo_pct']:9.2f}{s['max_e_max']:8.2f}"
                 f"{s['n_T_sp_changes']:7.1f}{s.get('alarms_per_run', float('nan')):7.2f}"
                 f"{s.get('active_min', float('nan')):9.1f}")
    sel = {**det_sel, "control_b_delta_C": dc_star, "advice_span_C": span}
    (OUT / "selection.json").write_text(json.dumps(dict(
        selection=sel, seeds=dict(train=list(cfg.seeds.train), hybrid_calib=list(cfg.seeds.hybrid_calib)),
        rules=dict(fa_runs_max=FA_RUNS_MAX, fa_events_max=FA_EVENTS_MAX, det_pre_min=DET_PRE_MIN,
                   max_delay_min=MAX_DELAY_MIN, sat_tie_pp=SAT_TIE_PP, grid=GRID, deltas=DELTAS),
        detector_metrics=best, meta=meta, n_feasible=len(feas)), indent=1, default=float), encoding="utf-8")
    text = "\n".join(L)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.write_config:
        write_config(sel)
        print(f"config [hybrid] güncellendi: {sel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
