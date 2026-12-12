"""Aşama 3b — FİNAL kıyas: final_test tohumları (4000–4029), sabit PID, kural ve LLM; normal + arıza sınıfı.

Kullanım:  python scripts/run_llm_final.py --final --llm-max-calls 200 [--chunk 3]
           python scripts/run_llm_final.py --final --report-only
- final_test kümesi yalnızca bu son kıyasta, sabit yapılandırmayla (hafıza açık, effort low) kullanılır; --final
  bayrağı zorunludur. Sonuçlara bakılarak hiçbir ayar/seçim yapılmaz.
- İş birimi (sınıf, 3 tohumluk grup); her grup için önce normal, sonra arıza sınıfı koşulur (aynı tohumun arıza
  öncesi gözlemleri normal koşuyla aynıdır; yanıt önbelleği paylaşılır — kullanıcı kararı).
- Çağrı tavanı dolunca (LLMUnavailable) durur, progress.json'a kaldığı yeri yazar. Yeniden çalıştırınca biten
  birimler atlanır; yarım kalan birim yanıt önbelleğinden kesildiği yere kadar birebir tekrar oynatılır.
- Sabit PID (none) ve kural deterministiktir; her raporda biten LLM birimlerinin tohumlarında yeniden hesaplanır.
Çıktılar: results/supervisor/llm_final/ (runs.csv, progress.json, summary.txt, logs/llm/<sınıf>/<tohum>.jsonl.gz)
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
from cstr.disturbances import FAULT_TYPES  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.params import DEFAULT_CONFIG  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.stats import paired_bootstrap, wilson  # noqa: E402
from cstr.supervisor import (LLMUnavailable, RuleSupervisor, build, build_llm, config_hash,  # noqa: E402
                             llm_log_stats, run_supervised)

CLASSES = ("normal", "fault")
FT_LABEL = {"cooling_loss": "soğutma kaybı", "preheater": "ön ısıtıcı"}
KEEP = ["cls", "seed", "fault_type", "success", "E", "P_mean", "yield_B", "max_abs_err", "sat_hi_frac", "sat_lo_frac",
        "sat_total_frac", "n_decisions", "n_T_sp_changes", "n_F_V_changes", "TV_T_sp", "TV_F_V", "n_safety_override",
        "n_production_waived", "llm_calls", "llm_cache_hits", "llm_errors", "llm_hold", "llm_set",
        "llm_latency_mean_s", "llm_latency_p95_s", "llm_cost_usd", "llm_in_tokens", "llm_cache_read_tokens",
        "llm_out_tokens"]


def units(seeds, chunk):
    """[(sınıf, grup), ...]: her grup için önce normal, sonra arıza."""
    out = []
    for i in range(0, len(seeds), chunk):
        g = tuple(seeds[i:i + chunk])
        out += [(c, g) for c in CLASSES]
    return out


def load_runs(path) -> dict:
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


def _f(v):
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def report(cfg, OUT, seeds_all, ctx) -> str:
    pid, op, pr, sl, em, Pn = ctx
    p, sf = cfg.reactor, cfg.safety
    runs = load_runs(OUT / "runs.csv")
    L = [f"FİNAL kıyas ({OUT.name}) — biten LLM birimleri: "
         + ", ".join(f"{c} {sum(1 for (cc, _) in runs if cc == c)}/{len(seeds_all)}" for c in CLASSES)]
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    for cls in CLASSES:
        seeds = sorted(s for (c, s) in runs if c == cls)
        if not seeds:
            continue
        profs = profiles(cfg, seeds, cls)
        base = {}
        for name, sup in (("none", None), ("rule", RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"]))):
            sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls)
            base[name] = {m["seed"]: m for m in run_metrics(sim, p, em, Pn, sf, cls)}
        llm = {s: {k: _f(v) for k, v in runs[(cls, s)].items()} for s in seeds}
        groups = [("tümü", seeds)]
        if cls == "fault":
            groups += [(ft, [s for s in seeds if base["none"][s]["fault_type"] == ft]) for ft in FAULT_TYPES]
        for grp, ss in groups:
            if not ss:
                continue
            lbl = cls if grp == "tümü" else f"arıza: {FT_LABEL.get(grp, grp)}"
            L.append(f"\n[{lbl}] n = {len(ss)}")
            L.append(f"{'':>6s}{'başarı [%95 GA]':>22s}{'E':>8s}{'P':>8s}{'maks|e|':>9s}{'üst doy':>9s}{'alt doy':>9s}"
                     f"{'#ΔT_sp':>8s}{'TV F/V':>8s}")
            for name, M in (("none", base["none"]), ("rule", base["rule"]), ("llm", llm)):
                g = lambda k: np.array([float(M[s][k]) for s in ss])  # noqa: E731, B023
                k_ok = int(g("success").sum())
                lo, hi = wilson(k_ok, len(ss))
                mv = name != "none"
                L.append(f"{name:>6s}{k_ok:>6d}/{len(ss):<3d}[{lo:.2f}, {hi:.2f}]{g('E').mean():8.2f}"
                         f"{g('P_mean').mean():8.1f}{g('max_abs_err').max():9.2f}{100 * g('sat_hi_frac').mean():8.2f}%"
                         f"{100 * g('sat_lo_frac').mean():8.2f}%{g('n_T_sp_changes').mean() if mv else 0:8.1f}"
                         f"{g('TV_F_V').mean() if mv else 0:8.1f}")
            for a, b in (("llm", "none"), ("rule", "none"), ("llm", "rule")):
                A = llm if a == "llm" else base[a]
                B = base[b]
                parts = []
                for k, sc, d in (("E", 1, 2), ("P_mean", 1, 1), ("max_abs_err", 1, 2), ("sat_total_frac", 100, 2)):
                    m, lo, hi = paired_bootstrap([(float(A[s][k]) - float(B[s][k])) * sc for s in ss])
                    nm = {"E": "ΔE", "P_mean": "ΔP", "max_abs_err": "Δmaks|e|", "sat_total_frac": "Δdoyum%"}[k]
                    parts.append(f"{nm} {m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]")
                L.append(f"  {a} − {b}: " + "  ".join(parts))
        g = lambda k: np.array([float(llm[s][k]) for s in seeds])  # noqa: E731
        L.append(f"  LLM ({cls}): gerçek çağrı/tohum {g('llm_calls').mean():.1f}, önbellekten {g('llm_cache_hits').mean():.1f}, "
                 f"hata {int(g('llm_errors').sum())}, gecikme ort {np.nanmean(g('llm_latency_mean_s')):.1f} s")
        fails = [(n, s) for n, M in (("none", base["none"]), ("rule", base["rule"]), ("llm", llm)) for s in seeds
                 if not M[s]["success"]]
        if fails:
            L.append("  başarısız: " + ", ".join(f"{n}:{s}" for n, s in fails))
    return "\n".join(L)


def run_final(cfg, seeds_all, OUT, make_sup, chunk, ctx, header_extra) -> dict:
    """Biten birimleri atlayarak sırayla koşar; LLMUnavailable'da durur. Dönüş: oturum kaydı."""
    pid, op, pr, sl, em, Pn = ctx
    OUT.mkdir(parents=True, exist_ok=True)
    pfile = OUT / "progress.json"
    progress = json.loads(pfile.read_text()) if pfile.exists() else dict(done=[], sessions=[])
    progress["n_seeds"] = len(seeds_all)
    done = {(c, s) for c, s in progress["done"]} | set(load_runs(OUT / "runs.csv"))
    sup = make_sup()
    stopped, reason = None, "tüm birimler bitti"
    for cls, grp in units(seeds_all, chunk):
        todo = [s for s in grp if (cls, s) not in done]
        if not todo:
            continue
        log_dir = OUT / "logs" / "llm" / cls
        try:
            sim = run_supervised(op, pid, profiles(cfg, todo, cls), cfg, sup, pr, sl, cls, log_dir=log_dir,
                                 header_extra=header_extra, compress_logs=True)
        except LLMUnavailable as e:
            stopped, reason = (cls, todo), str(e)
            break
        M = run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls)
        for m in M:
            m["cls"] = cls
            m.update(llm_log_stats(log_dir / f"{m['seed']}.jsonl.gz"))
        append_runs(OUT / "runs.csv", M)
        done |= {(cls, s) for s in todo}
        progress["done"] = sorted([list(x) for x in done])
        pfile.write_text(json.dumps(progress, indent=1))
        print(f"bitti: {cls} {todo}  (bu çalıştırmada arka uç çağrısı {sup._backend_calls})", flush=True)
    sess = dict(max_calls=sup.max_calls, backend_calls=sup._backend_calls,
                stopped_in=None if stopped is None else [stopped[0], list(stopped[1])], reason=reason,
                n_done=len(done))
    progress["sessions"].append(sess)
    progress["next"] = sess["stopped_in"]
    progress["done"] = sorted([list(x) for x in done])
    pfile.write_text(json.dumps(progress, indent=1))
    print(f"durum: {reason}; arka uç çağrısı {sup._backend_calls}; yarım kalan birim: {sess['stopped_in']}")
    return sess


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="final_test tohumlarını kullanmaya izin ver (zorunlu)")
    ap.add_argument("--llm-max-calls", type=int, default=None, help="bu çalıştırmadaki arka uç çağrı tavanı")
    ap.add_argument("--chunk", type=int, default=3)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not args.final:
        raise SystemExit("final_test tohumları yalnızca --final bayrağıyla (son kıyasta) kullanılır.")

    cfg = load_config()
    cfg.seeds.assert_disjoint()
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    op = nominal_point(cfg)
    ctx = (pid, op, pr, sl, em, Pn)
    seeds_all = cfg.seeds.sets()["final_test"]
    OUT = ROOT / "results" / "supervisor" / "llm_final"

    if not args.report_only:
        if args.llm_max_calls is None:
            raise SystemExit("--llm-max-calls zorunlu (plan kullanımı sınırlı)")
        hdr = dict(config_hash=config_hash(DEFAULT_CONFIG), seeds_set="final_test")
        run_final(cfg, seeds_all, OUT, lambda: build_llm(cfg, pr, op, ROOT, max_calls=args.llm_max_calls),
                  args.chunk, ctx, hdr)
    if (OUT / "runs.csv").exists():
        text = report(cfg, OUT, seeds_all, ctx)
        (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
