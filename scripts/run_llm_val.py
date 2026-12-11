"""Aşama 3b — LLM denetleyicinin doğrulama (val) koşuları: parçalı, çağrı bütçeli ve kaldığı yerden sürer.

Kullanım:  python scripts/run_llm_val.py --llm-max-calls 200 [--chunk 3]
           python scripts/run_llm_val.py --report-only
- Yapılandırma sabit (hafıza açık, effort low; val'e bakılmadan seçildi). Kapsam: ilk `[llm] val_n_seeds` val tohumu
  (3000–3029). Bu bir seçim değil, final öncesi bağımsız kontroldür (karar 2026-12-12, plan kullanım bütçesi).
- Yalnız normal sınıf: başarı ölçütü (≥ %95) normal sınıfta tanımlı.
- Tohumlar --chunk'lık gruplar hâlinde koşulur; biten her tohum hemen runs.csv'ye ve .jsonl.gz loguna yazılır.
- Çağrı tavanı dolunca (LLMUnavailable) durur ve progress.json'a kaldığı yeri yazar. Yeniden çalıştırınca biten
  tohumlar atlanır; yarım kalan gruptaki tohumlar yanıt önbelleğinden kesildiği yere kadar birebir tekrar oynatılır,
  sonra yeni çağrılarla sürer (önbellek kaydı için `cache_mode = "record"`).
- Sabit PID (none) ve kural, aynı (biten) tohumlarda eşleştirilmiş referans olarak her raporda yeniden hesaplanır.
Çıktılar: results/supervisor/llm_val/<config>/ (runs.csv, progress.json, logs/llm/normal/, summary.txt)
"""
from __future__ import annotations

import argparse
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
from cstr.supervisor import (LLMUnavailable, RuleSupervisor, build, build_llm, config_hash,  # noqa: E402
                             llm_log_stats, run_supervised)

CLS = "normal"
CONFIGS = {"mem_on": dict(use_memory=True)}      # tek, sabit yapılandırma (hafıza açık/kapalı kıyası yapılmaz)
KEEP = ["seed", "success", "E", "P_mean", "yield_B", "max_abs_err", "sat_hi_frac", "sat_lo_frac", "sat_total_frac",
        "n_decisions", "n_T_sp_changes", "n_F_V_changes", "TV_T_sp", "TV_F_V", "n_safety_override",
        "n_production_waived", "llm_calls", "llm_cache_hits", "llm_errors", "llm_hold", "llm_set",
        "llm_latency_mean_s", "llm_latency_p95_s", "llm_cost_usd", "llm_in_tokens", "llm_cache_read_tokens",
        "llm_out_tokens"]


def load_runs(path):
    if not path.exists():
        return {}
    return {int(r["seed"]): r for r in csv.DictReader(open(path))}


def append_runs(path, rows):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEEP, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def report(cfg, OUT, done_seeds, pid, op, pr, sl, em, Pn, progress) -> str:
    p, sf = cfg.reactor, cfg.safety
    runs = load_runs(OUT / "runs.csv")
    seeds = sorted(s for s in done_seeds if s in runs)
    L = [f"LLM val koşuları ({OUT.name}), normal sınıf — biten tohum: {len(seeds)}/{progress['n_total']}"]
    if not seeds:
        return "\n".join(L + ["(henüz biten tohum yok)"])
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    profs = profiles(cfg, seeds, CLS)
    base = {}
    for name, sup in (("none", None), ("rule", RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"]))):
        sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, CLS)
        base[name] = {m["seed"]: m for m in run_metrics(sim, p, em, Pn, sf, CLS)}
    llm = {s: {k: (v == "True" if v in ("True", "False") else float(v)) for k, v in runs[s].items()} for s in seeds}
    L.append(f"{'':>6s}{'başarı [%95 GA]':>22s}{'E':>8s}{'P':>8s}{'maks|e|':>9s}{'doyum':>8s}{'#ΔT_sp':>8s}{'TV F/V':>8s}")
    for name, M in (("none", base["none"]), ("rule", base["rule"]), ("llm", llm)):
        g = lambda k: np.array([float(M[s][k]) for s in seeds])  # noqa: E731
        k_ok = int(g("success").sum())
        lo, hi = wilson(k_ok, len(seeds))
        L.append(f"{name:>6s}{k_ok:>6d}/{len(seeds):<3d}[{lo:.2f}, {hi:.2f}]{g('E').mean():8.2f}{g('P_mean').mean():8.1f}"
                 f"{g('max_abs_err').max():9.2f}{100 * g('sat_total_frac').mean():7.2f}%"
                 f"{g('n_T_sp_changes').mean() if name != 'none' else 0:8.1f}{g('TV_F_V').mean() if name != 'none' else 0:8.1f}")
    for a, b in (("llm", "none"), ("llm", "rule"), ("rule", "none")):
        A = llm if a == "llm" else base[a]
        d = [float(A[s]["E"]) - float(base[b][s]["E"]) for s in seeds]
        m, lo, hi = paired_bootstrap(d)
        dP = [float(A[s]["P_mean"]) - float(base[b][s]["P_mean"]) for s in seeds]
        mp, lop, hip = paired_bootstrap(dP)
        L.append(f"  {a} − {b}: ΔE {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  ΔP {mp:+.1f} [{lop:+.1f}, {hip:+.1f}]")
    g = lambda k: np.array([float(llm[s][k]) for s in seeds])  # noqa: E731
    L.append(f"  LLM: çağrı/tohum {g('llm_calls').mean():.1f} (önbellek {g('llm_cache_hits').mean():.1f}), hata "
             f"{int(g('llm_errors').sum())}, gecikme ort {np.nanmean(g('llm_latency_mean_s')):.1f} s, nominal maliyet "
             f"{g('llm_cost_usd').sum():.2f} $ toplam")
    fails = [s for s in seeds if not llm[s]["success"]]
    if fails:
        L.append("  LLM başarısız tohumlar: " + ", ".join(
            f"{s} (maks|e| {llm[s]['max_abs_err']:.2f}, doyum %{100 * llm[s]['sat_total_frac']:.2f})" for s in fails))
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), default="mem_on")
    ap.add_argument("--llm-max-calls", type=int, default=None, help="bu çalıştırmadaki arka uç çağrı tavanı")
    ap.add_argument("--chunk", type=int, default=3)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    cfg.seeds.assert_disjoint()
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    op = nominal_point(cfg)
    seeds_all = cfg.seeds.sets()["val"][:cfg.llm.val_n_seeds]
    OUT = ROOT / "results" / "supervisor" / "llm_val" / args.config
    LOGS = OUT / "logs" / "llm" / CLS
    OUT.mkdir(parents=True, exist_ok=True)
    pfile = OUT / "progress.json"
    progress = json.loads(pfile.read_text()) if pfile.exists() else dict(done=[], sessions=[])
    progress["n_total"] = len(seeds_all)

    if not args.report_only:
        if args.llm_max_calls is None:
            raise SystemExit("--llm-max-calls zorunlu (plan kullanımı sınırlı)")
        sup = build_llm(cfg, pr, op, ROOT, max_calls=args.llm_max_calls, **CONFIGS[args.config])
        done = set(progress["done"]) | set(load_runs(OUT / "runs.csv"))
        todo = [s for s in seeds_all if s not in done]
        stopped, reason = None, "tüm tohumlar bitti"
        hdr = dict(config_hash=config_hash(DEFAULT_CONFIG), seeds_set="val", val_config=args.config)
        for i in range(0, len(todo), args.chunk):
            grp = todo[i:i + args.chunk]
            try:
                sim = run_supervised(op, pid, profiles(cfg, grp, CLS), cfg, sup, pr, sl, CLS, log_dir=LOGS,
                                     header_extra=hdr, compress_logs=True)
            except LLMUnavailable as e:
                stopped, reason = grp, str(e)
                break
            M = run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, CLS)
            for m in M:
                m.update(llm_log_stats(LOGS / f"{m['seed']}.jsonl.gz"))
            append_runs(OUT / "runs.csv", M)
            progress["done"] = sorted(set(progress["done"]) | set(grp))
            pfile.write_text(json.dumps(progress, indent=1))
            print(f"bitti: {grp}  (bu çalıştırmada arka uç çağrısı {sup._backend_calls})", flush=True)
        progress["sessions"].append(dict(max_calls=args.llm_max_calls, backend_calls=sup._backend_calls,
                                         stopped_in=stopped, reason=reason, n_done=len(progress["done"])))
        progress["next_seed"] = (stopped[0] if stopped else None)
        pfile.write_text(json.dumps(progress, indent=1))
        print(f"durum: {reason}; arka uç çağrısı {sup._backend_calls}; yarım kalan grup: {stopped}")

    text = report(cfg, OUT, progress["done"], pid, op, pr, sl, em, Pn, progress)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
