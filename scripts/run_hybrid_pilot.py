"""Aşama 3c-3 — hibrit LLM danışman pilotu (train + hybrid_calib alt kümesi). Plan: docs/plan_hibrit.md §8.

Kullanım:  python scripts/run_hybrid_pilot.py --llm-max-calls 150
           python scripts/run_hybrid_pilot.py --report-only
- Pilot tohumları: train ve hybrid_calib'in ÖN ISITICI arızalı tohumları (6 train + ilk 8 hybrid_calib = 14). Arıza
  türü yalnız tohum SEÇİMİNDE, çevrim dışı kullanılır (LLM yalnız alarmda çağrıldığı için bütçe oraya yönelir);
  hibrite/dedektöre/LLM'e girmez. hybrid_test (6000–6059) KULLANILMAZ.
- Kollar: kural, Kontrol-B (LLM'siz) ve hibrit (LLM danışman, claude -p); arıza + normal sınıf, aynı tohumlar.
  Yapılandırma: config [hybrid] (3c-2'de dondurulmuş dedektör, Δc*), [llm] (Opus 5.5, effort low), hafıza yok.
- Hibrit koşuları 3 tohumluk gruplarla, önce arıza sonra normal; çağrı tavanında durur (LLMUnavailable), progress.json'a
  yazar; yeniden çalıştırınca biten birimler atlanır, yarım kalanlar önbellekten oynatılır.
Çıktılar: results/hybrid/pilot/ (runs.csv, progress.json, summary.txt, logs/hybrid/<sınıf>/<tohum>.jsonl.gz)
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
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
from cstr.stats import paired_bootstrap, wilson  # noqa: E402
from cstr.supervisor import (LLMUnavailable, RuleSupervisor, build, build_hybrid, config_hash,  # noqa: E402
                             detection_metrics, llm_log_stats, read_log, run_supervised)

N_CALIB_PRE = 8
KEEP = ["cls", "seed", "fault_type", "success", "E", "P_mean", "max_abs_err", "sat_hi_frac", "sat_lo_frac",
        "sat_total_frac", "n_decisions", "n_forced", "n_T_sp_changes", "TV_F_V", "n_alarm_events", "active_min",
        "n_advice_calls", "n_advice_errors", "n_advice_hold", "n_advice_clipped", "n_advice_step_limited",
        "n_cap_skips", "llm_calls", "llm_cache_hits", "llm_errors", "llm_latency_mean_s", "llm_latency_p95_s",
        "llm_cost_usd", "llm_in_tokens", "llm_cache_read_tokens", "llm_out_tokens", "alarm_on_k"]


def pilot_seeds(cfg) -> list[int]:
    tr = list(cfg.seeds.train)
    ca = list(cfg.seeds.hybrid_calib)
    ft = lambda ss: [p.seed for p in profiles(cfg, ss, "fault") if p.fault["type"] == "preheater"]  # noqa: E731
    return ft(tr) + ft(ca)[:N_CALIB_PRE]


def load_runs(path):
    if not path.exists():
        return {}
    return {(r["cls"], int(r["seed"])): r for r in csv.DictReader(open(path))}


def append_runs(path, rows):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEEP, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def run_pilot(cfg, ctx, seeds, OUT, make_sup, chunk=3, header_extra=None):
    pid, op, pr, sl, em, Pn, rule = ctx
    OUT.mkdir(parents=True, exist_ok=True)
    pfile = OUT / "progress.json"
    prog = json.loads(pfile.read_text()) if pfile.exists() else dict(done=[], sessions=[])
    done = {(c, s) for c, s in prog["done"]} | set(load_runs(OUT / "runs.csv"))
    sup = make_sup()
    stopped, reason = None, "tüm birimler bitti"
    units = [("fault", tuple(seeds[i:i + chunk])) for i in range(0, len(seeds), chunk)] + \
            [("normal", tuple(seeds[i:i + chunk])) for i in range(0, len(seeds), chunk)]
    for cls, grp in units:
        todo = [s for s in grp if (cls, s) not in done]
        if not todo:
            continue
        log_dir = OUT / "logs" / "hybrid" / cls
        profs = profiles(cfg, todo, cls)
        try:
            sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls, log_dir=log_dir,
                                 header_extra=header_extra or {}, compress_logs=True)
        except LLMUnavailable as e:
            stopped, reason = [cls, todo], str(e)
            break
        M = run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls)
        for m, p in zip(M, profs):
            m["cls"] = cls
            m.update(llm_log_stats(log_dir / f"{m['seed']}.jsonl.gz"))
        append_runs(OUT / "runs.csv", M)
        done |= {(cls, s) for s in todo}
        prog["done"] = sorted([list(x) for x in done])
        pfile.write_text(json.dumps(prog, indent=1))
        print(f"bitti: {cls} {todo}  (bu çalıştırmada arka uç çağrısı {sup.advisor._backend_calls})", flush=True)
    sess = dict(max_calls=sup.advisor.max_calls, backend_calls=sup.advisor._backend_calls, stopped_in=stopped,
                reason=reason, n_done=len(done))
    prog["sessions"].append(sess)
    prog["done"] = sorted([list(x) for x in done])
    prog["next"] = stopped
    pfile.write_text(json.dumps(prog, indent=1))
    print(f"durum: {reason}; arka uç çağrısı {sup.advisor._backend_calls}; yarım kalan birim: {stopped}")
    return sess


def _f(v):
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def report(cfg, ctx, seeds, OUT) -> str:
    pid, op, pr, sl, em, Pn, rule = ctx
    runs = load_runs(OUT / "runs.csv")
    L = [f"Hibrit pilotu — tohumlar (ön ısıtıcı arızalı, train + hybrid_calib): {seeds}",
         "biten hibrit birimleri: " + ", ".join(f"{c} {sum(1 for (cc, _) in runs if cc == c)}/{len(seeds)}"
                                                 for c in ("fault", "normal"))]
    for cls in ("fault", "normal"):
        ss = sorted(s for (c, s) in runs if c == cls)
        if not ss:
            continue
        profs = profiles(cfg, ss, cls)
        base = {}
        for name, sup in (("kural", rule), ("Kontrol-B", build_hybrid(cfg, pr, op, rule, "fixed"))):
            sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls)
            base[name] = {m["seed"]: m for m in run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls)}
        hyb = {s: {k: _f(v) for k, v in runs[(cls, s)].items()} for s in ss}
        arms = (("kural", base["kural"]), ("Kontrol-B", base["Kontrol-B"]), ("hibrit", hyb))
        L.append(f"\n[{cls}] n = {len(ss)}")
        L.append(f"{'':>10s}{'başarı [%95 GA]':>22s}{'E':>8s}{'P':>8s}{'üst doy%':>9s}{'maks|e|':>9s}{'ort|e|max':>10s}"
                 f"{'#ΔT_sp':>8s}")
        for name, M in arms:
            g = lambda k: np.array([float(M[s][k]) for s in ss])  # noqa: E731, B023
            k_ok = int(g("success").sum())
            lo, hi = wilson(k_ok, len(ss))
            L.append(f"{name:>10s}{k_ok:>6d}/{len(ss):<3d}[{lo:.2f}, {hi:.2f}]{g('E').mean():8.2f}{g('P_mean').mean():8.1f}"
                     f"{100 * g('sat_hi_frac').mean():9.2f}{g('max_abs_err').max():9.2f}{g('max_abs_err').mean():10.2f}"
                     f"{g('n_T_sp_changes').mean():8.1f}")
        for a, b in (("hibrit", "kural"), ("hibrit", "Kontrol-B"), ("Kontrol-B", "kural")):
            A, B = dict(arms)[a], dict(arms)[b]
            parts = []
            for k, sc, d, nm in (("E", 1, 2, "ΔE"), ("sat_hi_frac", 100, 2, "Δüst doy%"), ("max_abs_err", 1, 2, "Δmaks|e|")):
                m, lo, hi = paired_bootstrap([(float(A[s][k]) - float(B[s][k])) * sc for s in ss])
                parts.append(f"{nm} {m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]")
            L.append(f"  {a} − {b}: " + "  ".join(parts))
        g = lambda k: np.array([float(hyb[s][k]) for s in ss])  # noqa: E731
        L.append(f"  hibrit: alarm/koşu {g('n_alarm_events').mean():.2f}, AKTİF {g('active_min').mean():.1f} dk/koşu, "
                 f"danışman çağrısı/koşu {g('n_advice_calls').mean():.1f} (gerçek LLM {g('llm_calls').mean():.1f}, "
                 f"önbellek {g('llm_cache_hits').mean():.1f}), hata {int(g('n_advice_errors').sum())}, "
                 f"kırpma {int(g('n_advice_clipped').sum())}, adım sınırı {int(g('n_advice_step_limited').sum())}, "
                 f"gecikme ort {np.nanmean(g('llm_latency_mean_s')):.1f} s")
        if cls == "fault":
            dl = [detection_metrics(json.loads(hyb[s]["alarm_on_k"]) if isinstance(hyb[s]["alarm_on_k"], str)
                                    and hyb[s]["alarm_on_k"].startswith("[") else [], p.fault, cfg.control.Ts)
                  for s, p in zip(ss, profs)]
            L.append(f"  tespit (çevrim dışı): {sum(bool(d['detected']) for d in dl)}/{len(dl)}, gecikme ort "
                     f"{np.mean([d['delay_min'] for d in dl if d['delay_min'] is not None]):.1f} dk")
            # öneri dağılımı
            reasons, acts, margins = collections.Counter(), collections.Counter(), []
            for s in ss:
                for d in read_log(OUT / "logs" / "hybrid" / cls / f"{s}.jsonl.gz")["decisions"]:
                    h = (d.get("meta") or {}).get("hybrid", {})
                    if "call_reason" in h:
                        reasons[h["call_reason"]] += 1
                        acts[h.get("advice_action")] += 1
                        if h.get("advice_raw_C") is not None and h.get("advice_action") == "set":
                            margins.append(h["advice_raw_C"])
            L.append(f"  çağrı nedenleri {dict(reasons)}; yanıt {dict(acts)}")
            if margins:
                q = np.percentile(margins, [0, 25, 50, 75, 100])
                L.append(f"  önerilen pay (set) n={len(margins)}: min {q[0]:.2f}, Ç1 {q[1]:.2f}, medyan {q[2]:.2f}, "
                         f"Ç3 {q[3]:.2f}, maks {q[4]:.2f} °C; dağılım "
                         + str(dict(sorted(collections.Counter(round(m, 1) for m in margins).items()))))
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-max-calls", type=int, default=None)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    cfg.seeds.assert_disjoint()
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    op = nominal_point(cfg)
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    rule = RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    ctx = (pid, op, pr, sl, em, Pn, rule)
    seeds = pilot_seeds(cfg)
    assert not set(seeds) & set(cfg.seeds.hybrid_test)
    OUT = ROOT / "results" / "hybrid" / "pilot"
    if not args.report_only:
        if args.llm_max_calls is None:
            raise SystemExit("--llm-max-calls zorunlu (plan kullanımı sınırlı)")
        hdr = dict(config_hash=config_hash(DEFAULT_CONFIG), seeds_set="hybrid_pilot")
        run_pilot(cfg, ctx, seeds, OUT,
                  lambda: build_hybrid(cfg, pr, op, rule, "llm", root=ROOT, max_calls=args.llm_max_calls),
                  header_extra=hdr)
    if (OUT / "runs.csv").exists():
        text = report(cfg, ctx, seeds, OUT)
        (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
