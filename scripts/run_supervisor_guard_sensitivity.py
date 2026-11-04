"""Aşama 3a — koruma eşiği (margin_guard_C) duyarlılığı.

Her eşik g ∈ rules.guard_sensitivity için ('pay düşük' tetikleyicisi de g'yi izler):
  1. Kural ayarı YALNIZCA eğitim tohumlarında (normal sınıf), hedef ızgarası her eşiğin altına iner
  2. TEST tohumlarında hold + kural (seçilen parametreler), normal ve arıza sınıfları
Sabit PID (none) eşikten bağımsızdır, bir kez koşulur. Güvenliğin nerede bozulduğu: başarı oranı (Wilson GA),
başarısızlık nedeni (maks.|e| / doyum) ve üst/alt doyum, eşiğe karşı.
Çıktılar: results/supervisor/guard_sensitivity/
"""
from __future__ import annotations

import csv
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
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.stats import paired_bootstrap, wilson  # noqa: E402
from cstr.supervisor import HoldSupervisor, RuleSupervisor, run_supervised  # noqa: E402
from cstr.supervisor.tuning import build_layers, tune_rules, with_guard  # noqa: E402

OUT = ROOT / "results" / "supervisor" / "guard_sensitivity"
GROUPS = [("normal", "tümü"), ("fault", "cooling_loss"), ("fault", "preheater")]
GL = {("normal", "tümü"): "normal", ("fault", "cooling_loss"): "arıza: soğutma kaybı",
      ("fault", "preheater"): "arıza: ön ısıtıcı"}


def summarize(M, cls, sf, Pn):
    g = lambda k: np.array([m[k] for m in M], float)  # noqa: E731
    e_thr = sf.fault_max_abs_err if cls == "fault" else sf.max_abs_err
    f_e = g("max_abs_err") > e_thr
    f_s = (g("sat_total_frac") > sf.max_sat_frac) if cls == "normal" else np.zeros(len(M), bool)
    k = int(g("success").sum())
    lo, hi = wilson(k, len(M))
    return dict(n=len(M), success_rate=k / len(M), success_lo=lo, success_hi=hi,
                fail_err_only=int((f_e & ~f_s).sum()), fail_sat_only=int((~f_e & f_s).sum()),
                fail_both=int((f_e & f_s).sum()), E=float(g("E").mean()), P=float(g("P_mean").mean()),
                P_runs_below_nom=int((g("P_mean") < Pn).sum()), max_err_max=float(g("max_abs_err").max()),
                sat_hi=float(g("sat_hi_frac").mean()), sat_lo=float(g("sat_lo_frac").mean()),
                decisions=float(np.mean([m.get("n_decisions", 0) for m in M])),
                n_T_sp_changes=float(g("n_T_sp_changes").mean()), n_F_V_changes=float(g("n_F_V_changes").mean()),
                TV_T_sp=float(g("TV_T_sp").mean()), TV_F_V=float(g("TV_F_V").mean()),
                waived=float(np.mean([m.get("n_production_waived", 0) for m in M])))


def main() -> int:
    cfg0 = load_config()
    p, sf, rl = cfg0.reactor, cfg0.safety, cfg0.rules
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    em, Pn = scenario_energy(cfg0), P_nom(cfg0)
    op = nominal_point(cfg0)
    train, test = cfg0.seeds.train, cfg0.seeds.test
    assert not set(train) & set(test)
    OUT.mkdir(parents=True, exist_ok=True)
    prof_train = profiles(cfg0, train, "normal")
    prof_test = {cls: profiles(cfg0, test, cls) for cls in ("normal", "fault")}

    def split(M, cls, grp):
        return M if grp == "tümü" else [m for m in M if m["fault_type"] == grp]

    runs = {}
    for cls in ("normal", "fault"):
        runs[("none", None, cls)] = run_metrics(run_supervised(op, pid, prof_test[cls], cfg0, None), p, em, Pn,
                                                sf, cls)
    tune_rows, chosen = [], {}
    for g in rl.guard_sensitivity:
        cfg = with_guard(cfg0, g)
        rows, best, feas = tune_rules(cfg, pid, op, prof_train, em, Pn, rl.target_C, rl.hyst_C, rl.boost_C)
        tune_rows += [dict(guard_C=g, selected=(r is best), feasible=feas, **r) for r in rows]
        chosen[g] = best
        pr, sl = build_layers(cfg, em, Pn)
        for name, sup in (("hold", HoldSupervisor()), ("rule", RuleSupervisor(pr, best["target_C"], best["hyst_C"],
                                                                              rl.boost_C))):
            for cls in ("normal", "fault"):
                sim = run_supervised(op, pid, prof_test[cls], cfg, sup, pr, sl, cls)
                runs[(name, g, cls)] = run_metrics(sim, p, em, Pn, cfg.safety, cls)

    summ = []
    for (name, g, cls), M in runs.items():
        for c2, grp in GROUPS:
            if c2 != cls:
                continue
            S = split(M, cls, grp)
            row = dict(supervisor=name, guard_C=g, cls=cls, group=grp, **summarize(S, cls, sf, Pn))
            if name != "none":
                base = {m["seed"]: m for m in split(runs[("none", None, cls)], cls, grp)}
                d = [m["E"] - base[m["seed"]]["E"] for m in S]
                row["dE"], row["dE_lo"], row["dE_hi"] = paired_bootstrap(d)
            summ.append(row)
    for fname, data in (("tuning.csv", tune_rows), ("summary.csv", summ)):
        keys = sorted({k for r in data for k in r}, key=lambda k: list(data[0]).index(k) if k in data[0] else 999)
        with open(OUT / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(data)

    # --- grafik ---
    G = list(rl.guard_sensitivity)
    get = lambda nm, g, c, grp: next(s for s in summ if s["supervisor"] == nm and s["guard_C"] == g  # noqa: E731
                                     and s["cls"] == c and s["group"] == grp)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    for ax, (c, grp) in zip(axes[0], GROUPS):
        for nm, mk in (("rule", "o-"), ("hold", "s--")):
            sr = np.array([get(nm, g, c, grp)["success_rate"] for g in G])
            lo = np.array([get(nm, g, c, grp)["success_lo"] for g in G])
            hi = np.array([get(nm, g, c, grp)["success_hi"] for g in G])
            ax.errorbar(G, sr, yerr=[sr - lo, hi - sr], fmt=mk, capsize=3, label=nm)
        ax.axhline(get("none", None, c, grp)["success_rate"], color="k", ls=":", label="sabit PID")
        ax.axhline(sf.min_success_rate, color="r", ls=":", lw=0.8, label="%95")
        ax.set_title(f"Başarı — {GL[(c, grp)]}")
        ax.set_xlabel("margin_guard_C [°C]")
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax = axes[1, 0]
    for nm, mk in (("rule", "o-"), ("hold", "s--")):
        ax.errorbar(G, [get(nm, g, "normal", "tümü")["E"] for g in G],
                    yerr=None, fmt=mk, label=nm)
    ax.axhline(get("none", None, "normal", "tümü")["E"], color="k", ls=":", label="sabit PID")
    ax.set_title("E — normal [kJ/mol B]")
    ax.set_xlabel("margin_guard_C [°C]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for (c, grp), col in zip(GROUPS, ("tab:blue", "tab:orange", "tab:green")):
        ax.plot(G, [100 * get("rule", g, c, grp)["sat_hi"] for g in G], "o-", color=col, label=f"üst — {GL[(c, grp)]}")
        ax.plot(G, [100 * get("rule", g, c, grp)["sat_lo"] for g in G], "v--", color=col, label=f"alt — {GL[(c, grp)]}")
    ax.axhline(100 * sf.max_sat_frac, color="r", ls=":", lw=0.8)
    ax.set_title("Kural: doyum süresi [%]")
    ax.set_xlabel("margin_guard_C [°C]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax = axes[1, 2]
    ax.plot(G, [get("rule", g, "normal", "tümü")["P"] for g in G], "o-", label="kural, normal")
    ax.plot(G, [get("rule", g, "fault", "preheater")["P"] for g in G], "^-", label="kural, ön ısıtıcı")
    ax.axhline(Pn, color="k", ls=":", label="P_nom")
    ax.set_title("Ortalama üretim P [mol B/sa]")
    ax.set_xlabel("margin_guard_C [°C]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle(f"Koruma eşiği duyarlılığı — test tohumları {test[0]}–{test[-1]} (n = {len(test)}); "
                 "kural her eşikte eğitim tohumlarıyla yeniden ayarlandı")
    fig.savefig(OUT / "guard_sensitivity.png", dpi=140)
    plt.close(fig)

    # --- konsol ---
    W = 150
    print("=" * W)
    print("Kural ayarı (eğitim, normal):  " + "   ".join(
        f"eşik {g}: hedef {chosen[g]['target_C']}, hyst {chosen[g]['hyst_C']} "
        f"(eğitim başarı {chosen[g]['success_rate']:.0%}, E {chosen[g]['E_mean']:.2f})" for g in G))
    print("-" * W)
    print(f"{'denet.':>6s}{'eşik':>6s}  {'grup':<22s}{'başarı [%95 GA]':>18s}{'e/d/2':>8s}{'E':>8s}{'ΔE [%95 GA]':>22s}"
          f"{'P':>7s}{'P<Pn':>5s}{'maks|e|':>8s}{'üst doy':>8s}{'alt doy':>8s}{'karar':>6s}{'#ΔT_sp':>7s}"
          f"{'#ΔF/V':>6s}{'TV T_sp':>8s}{'TV F/V':>7s}{'ödün':>5s}")
    order = [("none", None)] + [(nm, g) for g in G for nm in ("hold", "rule")]
    for nm, g in order:
        for c, grp in GROUPS:
            s = get(nm, g, c, grp)
            de = "" if nm == "none" else f"{s['dE']:+.2f} [{s['dE_lo']:+.2f},{s['dE_hi']:+.2f}]"
            flag = "  ✗" if s["success_rate"] < sf.min_success_rate else ""
            print(f"{nm:>6s}{'' if g is None else f'{g:.1f}':>6s}  {GL[(c, grp)]:<22s}{s['success_rate']:5.0%} "
                  f"[{s['success_lo']:.2f},{s['success_hi']:.2f}]{s['fail_err_only']:>4d}/{s['fail_sat_only']}/"
                  f"{s['fail_both']}{s['E']:8.2f}{de:>22s}{s['P']:7.1f}{s['P_runs_below_nom']:5d}"
                  f"{s['max_err_max']:8.2f}{100*s['sat_hi']:7.2f}%{100*s['sat_lo']:7.2f}%{s['decisions']:6.1f}"
                  f"{s['n_T_sp_changes']:7.1f}{s['n_F_V_changes']:6.1f}{s['TV_T_sp']:8.1f}{s['TV_F_V']:7.1f}"
                  f"{s['waived']:5.1f}{flag}")
    print("=" * W)
    print(f"Çıktılar: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
