"""Aşama 3 — denetleyicilerin TEST tohumlarıyla kıyası (normal + arıza sınıfları).

Kullanım:  python scripts/run_supervisor_eval.py [--supervisors none hold rule] [--seeds test|train|val|final_test]
           [--tag ad] [--final] [--subset tohum ...] [--classes normal fault]
  test       : geliştirme testi (2000–2029; Aşama 2–3a'da görüldü)
  final_test : FİNAL kıyas (4000–4029) — yalnız --final bayrağıyla, son kıyasta bir kez
  none : sabit PID (nominal; denetleyici ve güvenlik katmanı yok) — referans
  hold : sabit hedef + güvenlik katmanı (katmanın tek başına etkisini ayırmak için tanı)
  rule : kural tabanlı denetleyici (results/supervisor/rule_params.json)
  llm  : LLM denetleyici (Aşama 3b; config [llm]; loglar .jsonl.gz, önbellek results/llm/cache/)
  --subset: seçilen kümenin alt kümesi (ör. pilot: --seeds train --subset 1000 1001)
Kıyas: ilk denetleyiciye göre aynı tohumlarda eşleştirilmiş farklar (bootstrap %95 GA), başarı için Wilson GA.
Çıktılar: results/supervisor/<tag>/ (runs.csv, summary.csv, paired.csv, logs/, grafikler)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from cstr.supervisor import (HoldSupervisor, RuleSupervisor, build, build_llm, config_hash, read_log,  # noqa: E402
                             run_supervised)

FT_LABEL = {"cooling_loss": "soğutma kaybı", "preheater": "ön ısıtıcı"}
METRICS = ["E", "P_mean", "yield_B", "conversion", "max_abs_err", "mean_abs_err", "max_abs_err_ref",
           "sat_hi_frac", "sat_lo_frac", "sat_total_frac", "T_outside_window_frac"]


def make_supervisor(name, cfg, pr, op, args=None):
    if name == "none":
        return None
    if name == "hold":
        return HoldSupervisor()
    if name == "rule":
        rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
        return RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    if name == "llm":
        return build_llm(cfg, pr, op, ROOT, cache_path=getattr(args, "llm_cache", None),
                         max_calls=getattr(args, "llm_max_calls", None))
    raise ValueError(name)


def llm_run_stats(log_path) -> dict:
    """LLM koşusunun çağrı/hata/gecikme/token özetleri (karar loglarından)."""
    L = [d["meta"]["llm"] for d in read_log(log_path)["decisions"] if d.get("meta") and "llm" in d["meta"]]
    lat = np.array([m["latency_s"] for m in L if not m["from_cache"] and m["latency_s"] is not None], float)
    u = lambda k: sum(int((m.get("usage") or {}).get(k) or 0) for m in L if not m["from_cache"])  # noqa: E731
    return dict(llm_calls=sum(not m["from_cache"] for m in L), llm_cache_hits=sum(m["from_cache"] for m in L),
                llm_errors=sum(m["error"] is not None for m in L),
                llm_hold=sum(m.get("action") == "hold" for m in L), llm_set=sum(m.get("action") == "set" for m in L),
                llm_latency_mean_s=float(lat.mean()) if len(lat) else np.nan,
                llm_latency_p95_s=float(np.percentile(lat, 95)) if len(lat) else np.nan,
                llm_cost_usd=float(sum(m.get("cost_usd") or 0.0 for m in L if not m["from_cache"])),
                llm_in_tokens=u("input_tokens"), llm_cache_read_tokens=u("cache_read_input_tokens"),
                llm_out_tokens=u("output_tokens"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--supervisors", nargs="+", default=["none", "hold", "rule"])
    ap.add_argument("--seeds", choices=["test", "train", "val", "final_test"], default="test")
    ap.add_argument("--final", action="store_true", help="final test tohumlarını kullanmaya izin ver")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--subset", nargs="+", type=int, default=None, help="kümenin alt kümesi (pilot)")
    ap.add_argument("--classes", nargs="+", choices=["normal", "fault"], default=["normal", "fault"])
    ap.add_argument("--llm-cache", default=None, help="LLM yanıt önbelleği yolu (kökten göreli; ör. tekrar koşusu için "
                                                     "yeni dosya = önbelleksiz, yanıtlar yine kaydedilir)")
    ap.add_argument("--llm-max-calls", type=int, default=None, help="LLM arka uç çağrı tavanı; dolunca koşu durur")
    args = ap.parse_args()

    cfg = load_config()
    p, sf = cfg.reactor, cfg.safety
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    op = nominal_point(cfg)
    cfg.seeds.assert_disjoint()
    if args.seeds == "final_test" and not args.final:
        raise SystemExit("final_test tohumları yalnızca --final bayrağıyla (son kıyasta bir kez) kullanılır.")
    seeds = cfg.seeds.sets()[args.seeds]
    if args.subset:
        bad = sorted(set(args.subset) - set(seeds))
        if bad:
            raise SystemExit(f"--subset {bad} '{args.seeds}' kümesinde değil")
        seeds = sorted(args.subset)
    tag = args.tag or f"eval_{args.seeds}"
    OUT = ROOT / "results" / "supervisor" / tag
    OUT.mkdir(parents=True, exist_ok=True)
    chash = config_hash(DEFAULT_CONFIG)

    runs, sims = [], {}
    for name in args.supervisors:
        sup = make_supervisor(name, cfg, pr, op, args)
        for cls in args.classes:
            profs = profiles(cfg, seeds, cls)
            is_llm = name == "llm"
            log_dir = None if sup is None else OUT / "logs" / name / cls
            sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls, log_dir=log_dir,
                                 header_extra=dict(config_hash=chash, seeds_set=args.seeds), compress_logs=is_llm)
            M = run_metrics(sim, p, em, Pn, sf, cls)
            for m in M:
                m["supervisor"] = name
                if is_llm:
                    m.update(llm_run_stats(log_dir / f"{m['seed']}.jsonl.gz"))
                m.setdefault("max_abs_err_ref", m["max_abs_err"])
                m.setdefault("mean_abs_err_ref", m["mean_abs_err"])
                if "T_outside_window_frac" not in m:
                    T = sim.x[sim.seeds.index(m["seed"]), :, 4]
                    m["T_outside_window_frac"] = float(((T < cfg.safety_layer.T_window_min)
                                                        | (T > cfg.safety_layer.T_window_max)).mean())
            runs += M
            sims[(name, cls)] = sim

    keys = sorted({k for r in runs for k in r})
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(runs)

    # --- özet ---
    def sel(name, cls, grp="tümü"):
        R = [r for r in runs if r["supervisor"] == name and r["disturbance_class"] == cls]
        return R if grp == "tümü" else [r for r in R if r["fault_type"] == grp]

    summ = []
    for name in args.supervisors:
        for cls, grps in [(c, g) for c, g in (("normal", ["tümü"]), ("fault", ["tümü", *FAULT_TYPES]))
                          if c in args.classes]:
            for grp in grps:
                R = sel(name, cls, grp)
                if not R:
                    continue
                g = lambda k: np.array([r.get(k, np.nan) for r in R], float)  # noqa: E731
                e_thr = sf.fault_max_abs_err if cls == "fault" else sf.max_abs_err
                f_e = g("max_abs_err") > e_thr
                f_s = (g("sat_total_frac") > sf.max_sat_frac) if cls == "normal" else np.zeros(len(R), bool)
                k_ok = int(g("success").sum())
                lo, hi = wilson(k_ok, len(R))
                row = dict(supervisor=name, cls=cls, group=grp, n=len(R), success_rate=k_ok / len(R),
                           success_lo=lo, success_hi=hi, fail_err_only=int((f_e & ~f_s).sum()),
                           fail_sat_only=int((~f_e & f_s).sum()), fail_both=int((f_e & f_s).sum()),
                           P_runs_below_nom=int((g("P_mean") < Pn).sum()))
                for k in METRICS:
                    row[f"{k}_mean"] = float(np.nanmean(g(k)))
                row["max_abs_err_max"] = float(np.nanmax(g("max_abs_err")))
                row["max_abs_err_ref_max"] = float(np.nanmax(g("max_abs_err_ref")))
                for k in ("n_decisions", "n_event", "n_safety_override", "n_production_waived", "n_projected",
                          "safety_active_frac"):
                    row[k] = float(np.nanmean(g(k))) if name != "none" else 0.0
                for k in ("n_T_sp_changes", "n_F_V_changes", "TV_T_sp", "TV_F_V"):
                    row[k] = float(np.nanmean(g(k)))
                summ.append(row)

    paired = []
    base = args.supervisors[0]
    for name in args.supervisors[1:]:
        for cls, grps in [(c, g) for c, g in (("normal", ["tümü"]), ("fault", ["tümü", *FAULT_TYPES]))
                          if c in args.classes]:
            for grp in grps:
                A = {r["seed"]: r for r in sel(base, cls, grp)}
                B = {r["seed"]: r for r in sel(name, cls, grp)}
                common = sorted(set(A) & set(B))
                for k in ["E", "P_mean", "yield_B", "max_abs_err", "max_abs_err_ref", "sat_hi_frac", "sat_lo_frac",
                          "sat_total_frac", "success"]:
                    d = [float(B[s][k]) - float(A[s][k]) for s in common]
                    m, lo, hi = paired_bootstrap(d)
                    paired.append(dict(supervisor=name, vs=base, cls=cls, group=grp, metric=k, n=len(common),
                                       diff_mean=m, ci_lo=lo, ci_hi=hi))
    for name_, data in (("summary.csv", summ), ("paired.csv", paired)):
        if not data:                      # tek denetleyici: eşleştirilmiş fark yok
            continue
        with open(OUT / name_, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    # --- grafikler ---
    sups = args.supervisors
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    colors = plt.cm.tab10(np.arange(len(sups)))
    groups = [("normal", "tümü", "normal"), ("fault", "cooling_loss", "arıza: soğutma k."),
              ("fault", "preheater", "arıza: ön ısıtıcı")]
    has = {(s["supervisor"], s["cls"], s["group"]) for s in summ}
    groups = [gr for gr in groups if all((nm, gr[0], gr[1]) in has for nm in args.supervisors)]
    gs_ = lambda nm, c, g: next(s for s in summ if s["supervisor"] == nm and s["cls"] == c and s["group"] == g)  # noqa
    xs = np.arange(len(groups))
    wbar = 0.8 / len(sups)
    for ax, (key, ylabel) in zip(axes.flat, [("success_rate", "başarı oranı"), ("E_mean", "E [kJ/mol B]"),
                                             ("P_mean_mean", "P [mol B/sa]"), ("max_abs_err_max", "maks.|e| [°C]"),
                                             ("sat_hi_frac_mean", "üst doyum [oran]"),
                                             ("sat_lo_frac_mean", "alt doyum [oran]")]):
        for j, nm in enumerate(sups):
            vals = [gs_(nm, c, g)[key] for c, g, _ in groups]
            yerr = None
            if key == "success_rate":
                yerr = np.array([[gs_(nm, c, g)["success_rate"] - gs_(nm, c, g)["success_lo"] for c, g, _ in groups],
                                 [gs_(nm, c, g)["success_hi"] - gs_(nm, c, g)["success_rate"] for c, g, _ in groups]])
            ax.bar(xs + (j - (len(sups) - 1) / 2) * wbar, vals, wbar, yerr=yerr, capsize=3, color=colors[j], label=nm)
        if key == "P_mean_mean":
            ax.axhline(Pn, color="k", ls=":", lw=1, label="P_nom")
            ax.set_ylim(Pn * 0.9, None)
        if key == "E_mean":
            ax.set_ylim(min(gs_(nm, c, g)[key] for nm in sups for c, g, _ in groups) * 0.95, None)
        ax.set_xticks(xs, [lbl for _, _, lbl in groups])
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, axis="y")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Denetleyici kıyası — {args.seeds} tohumları (n = {len(seeds)}), ε = {cfg.control.scenario_epsilon:g}")
    fig.savefig(OUT / "comparison.png", dpi=140)
    plt.close(fig)

    s0 = seeds[0]
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True, constrained_layout=True)
    cls0 = args.classes[0]
    for nm in sups:
        sim = sims[(nm, cls0)]
        tm = sim.t * 60
        i = sim.seeds.index(s0)
        axes[0].plot(tm, sim.x[i, :, 4], lw=1, label=nm)
        axes[1].step(tm[:-1], sim.u[i], where="post", lw=0.8, label=nm)
        fv = sim.F_V_t[i] if sim.F_V_t is not None else np.full(len(tm) - 1, sim.op.F_V)
        ts = sim.T_sp_t[i] if sim.T_sp_t is not None else np.full(len(tm) - 1, sim.op.T_sp)
        axes[2].step(tm[:-1], fv, where="post", label=nm)
        axes[0].step(tm[:-1], ts, where="post", ls="--", lw=0.8, color=axes[0].lines[-1].get_color())
    sim = sims[(sups[0], cls0)]
    axes[3].plot(sim.t[:-1] * 60, sim.T0[0] - p.T0, label="T0 − T0_nom")
    axes[0].set_ylabel("T (düz), T_sp (kesikli) [°C]")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_ylabel("Q̇K [kJ/sa]")
    axes[2].set_ylabel("F/V [1/sa]")
    axes[3].set_ylabel("[°C]")
    axes[3].set_xlabel("t [dk]")
    for ax in axes:
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Örnek koşu — {dict(normal='normal sınıf', fault='arıza sınıfı')[cls0]}, tohum {s0}")
    fig.savefig(OUT / "example_timeseries.png", dpi=140)
    plt.close(fig)

    # --- konsol ---
    W = 168
    print("=" * W)
    print(f"Tohumlar: {args.seeds} {seeds[0]}–{seeds[-1]} (n = {len(seeds)});  P_nom = {Pn:.2f};  "
          f"normal: maks.|e| ≤ {sf.max_abs_err} °C ve doyum ≤ %{sf.max_sat_frac*100:g};  arıza: maks.|e| ≤ "
          f"{sf.fault_max_abs_err} °C")
    print(f"{'denetleyici':>11s}  {'sınıf/grup':<22s}{'n':>4s}{'başarı [%95 GA]':>19s}{'e/d/2':>8s}{'E':>8s}{'P':>7s}"
          f"{'P<Pn':>5s}{'verim':>7s}{'maks|e|':>8s}{'maks|e|ref':>11s}{'üst doy':>8s}{'alt doy':>8s}{'pencere':>8s}"
          f"{'karar':>6s}{'ödün':>5s}{'override':>9s}{'#ΔT_sp':>7s}{'#ΔF/V':>6s}{'TV T_sp':>8s}{'TV F/V':>7s}")
    for s in summ:
        lbl = s["cls"] if s["group"] == "tümü" else f"arıza: {FT_LABEL[s['group']]}"
        print(f"{s["supervisor"]:>11s}  {lbl:<22s}{s['n']:4d}{s['success_rate']:6.0%} [{s['success_lo']:.2f},"
              f"{s['success_hi']:.2f}]{s['fail_err_only']:>3d}/{s['fail_sat_only']}/{s['fail_both']}"
              f"{s['E_mean']:8.2f}{s['P_mean_mean']:7.1f}{s['P_runs_below_nom']:5d}{s['yield_B_mean']:7.4f}"
              f"{s['max_abs_err_max']:8.2f}{s['max_abs_err_ref_max']:11.2f}{100*s['sat_hi_frac_mean']:7.2f}%"
              f"{100*s['sat_lo_frac_mean']:7.2f}%{100*s['T_outside_window_frac_mean']:7.2f}%{s['n_decisions']:6.1f}"
              f"{s['n_production_waived']:5.1f}{s['n_safety_override']:9.1f}{s['n_T_sp_changes']:7.1f}"
              f"{s['n_F_V_changes']:6.1f}{s['TV_T_sp']:8.1f}{s['TV_F_V']:7.1f}")
    print("  #ΔT_sp/#ΔF/V: koşu başına hedef değişikliği sayısı; TV: uygulanan değerin toplam mutlak değişimi "
          "[°C], [1/sa]")
    print("-" * W)
    print(f"Eşleştirilmiş farklar (denetleyici − {base}), ortalama [%95 bootstrap GA]")
    for name in args.supervisors[1:]:
        for cls, grp in (("normal", "tümü"), ("fault", "tümü"), ("fault", "cooling_loss"), ("fault", "preheater")):
            items = {r["metric"]: r for r in paired if r["supervisor"] == name and r["cls"] == cls and r["group"] == grp}
            if not items:
                continue
            lbl = cls if grp == "tümü" else f"arıza: {FT_LABEL[grp]}"
            fmt = lambda k, sc=1.0, d=2: (f"{items[k]['diff_mean']*sc:+.{d}f} [{items[k]['ci_lo']*sc:+.{d}f},"  # noqa
                                          f"{items[k]['ci_hi']*sc:+.{d}f}]")
            print(f"  {name:>6s} | {lbl:<20s} ΔE {fmt('E')}  ΔP {fmt('P_mean', d=1)}  Δmaks|e| {fmt('max_abs_err')}"
                  f"  Δdoyum(üst+alt) %{fmt('sat_total_frac', 100, 2)}  Δbaşarı {fmt('success', 100, 0)} puan")
    if "llm" in args.supervisors:
        print("-" * W)
        print("LLM çağrıları (koşu başına ortalama; önbellekten gelenler gecikme/maliyete girmez)")
        for cls in args.classes:
            R = [r for r in runs if r["supervisor"] == "llm" and r["disturbance_class"] == cls]
            g = lambda k: float(np.nanmean([r[k] for r in R]))  # noqa: E731
            print(f"  {cls:<7s} çağrı {g('llm_calls'):6.1f}  önbellek {g('llm_cache_hits'):5.1f}  hata "
                  f"{g('llm_errors'):4.1f}  hold/set {g('llm_hold'):5.1f}/{g('llm_set'):5.1f}  gecikme ort/p95 "
                  f"{g('llm_latency_mean_s'):5.1f}/{g('llm_latency_p95_s'):5.1f} s  token girdi/önbellek/çıktı "
                  f"{g('llm_in_tokens'):.0f}/{g('llm_cache_read_tokens'):.0f}/{g('llm_out_tokens'):.0f}  "
                  f"nominal maliyet {g('llm_cost_usd'):.2f} $")
    print("=" * W)
    print(f"Çıktılar: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
