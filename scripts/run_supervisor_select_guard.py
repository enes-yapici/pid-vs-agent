"""Aşama 3a — koruma eşiğinin (margin_guard_C) DOĞRULAMA tohumlarıyla seçimi.

  1. Her eşik g ∈ rules.guard_sensitivity için kural parametreleri YALNIZCA eğitim tohumlarında ayarlanır
     ('pay düşük' tetikleyicisi de g'yi izler).
  2. Ayarlı kural, DOĞRULAMA tohumlarında (seeds.val, n = 100) normal ve arıza sınıfında koşulur.
  3. Seçim: normal sınıfta doğrulama başarısı ≥ min_success_rate olan EN AGRESİF (en küçük) eşik.
  4. Seçilen eşik config'e (safety_layer.margin_guard_C ve supervisor.trig_margin_C) yazılır ve
     results/supervisor/rule_params.json o eşiğin eğitim ayarıyla güncellenir. Aşama 3b aynı eşiği kullanır.
Test kümelerine (geliştirme testi 2000–2029, final test 4000–4029) dokunulmaz.
Çıktılar: results/supervisor/guard_selection/
"""
from __future__ import annotations

import csv
import json
import re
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
from cstr.supervisor import RuleSupervisor, run_supervised  # noqa: E402
from cstr.supervisor.tuning import build_layers, tune_rules, with_guard  # noqa: E402

OUT = ROOT / "results" / "supervisor" / "guard_selection"
FT_LABEL = {"cooling_loss": "soğutma kaybı", "preheater": "ön ısıtıcı"}


def summarize(M, base, cls, sf, Pn):
    g = lambda k, X=M: np.array([m[k] for m in X], float)  # noqa: E731
    e_thr = sf.fault_max_abs_err if cls == "fault" else sf.max_abs_err
    f_e = g("max_abs_err") > e_thr
    f_s = (g("sat_total_frac") > sf.max_sat_frac) if cls == "normal" else np.zeros(len(M), bool)
    k = int(g("success").sum())
    lo, hi = wilson(k, len(M))
    out = dict(n=len(M), n_success=k, success_rate=k / len(M), success_lo=lo, success_hi=hi,
               fail_err_only=int((f_e & ~f_s).sum()), fail_sat_only=int((~f_e & f_s).sum()),
               fail_both=int((f_e & f_s).sum()), E=float(g("E").mean()), P=float(g("P_mean").mean()),
               max_err_max=float(g("max_abs_err").max()), sat_hi=float(g("sat_hi_frac").mean()),
               sat_lo=float(g("sat_lo_frac").mean()), n_T_sp_changes=float(g("n_T_sp_changes").mean()),
               n_F_V_changes=float(g("n_F_V_changes").mean()))
    if base is not None:
        B = {m["seed"]: m for m in base}
        out["dE"], out["dE_lo"], out["dE_hi"] = paired_bootstrap([m["E"] - B[m["seed"]]["E"] for m in M])
    return out


def set_guard_in_config(path: Path, g: float) -> None:
    s = path.read_text()
    s2, n1 = re.subn(r"^(margin_guard_C\s*=\s*)[0-9.]+", lambda m: f"{m.group(1)}{g}", s, flags=re.M)
    s2, n2 = re.subn(r"^(trig_margin_C\s*=\s*)[0-9.]+", lambda m: f"{m.group(1)}{g}", s2, flags=re.M)
    if (n1, n2) != (1, 1):
        raise RuntimeError("config'te margin_guard_C / trig_margin_C bulunamadı")
    path.write_text(s2)


def main() -> int:
    cfg0 = load_config()
    cfg0.seeds.assert_disjoint()
    p, sf, rl = cfg0.reactor, cfg0.safety, cfg0.rules
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    em, Pn = scenario_energy(cfg0), P_nom(cfg0)
    op = nominal_point(cfg0)
    train, val = cfg0.seeds.train, cfg0.seeds.val
    OUT.mkdir(parents=True, exist_ok=True)
    prof_train = profiles(cfg0, train, "normal")
    prof_val = {cls: profiles(cfg0, val, cls) for cls in ("normal", "fault")}

    base = {cls: run_metrics(run_supervised(op, pid, prof_val[cls], cfg0, None), p, em, Pn, sf, cls)
            for cls in ("normal", "fault")}
    rows = [dict(supervisor="none", guard_C=None, cls=c, group="tümü", **summarize(base[c], None, c, sf, Pn))
            for c in ("normal", "fault")]
    tuned = {}
    for g in sorted(rl.guard_sensitivity):
        cfg = with_guard(cfg0, g)
        _, best, feas = tune_rules(cfg, pid, op, prof_train, em, Pn, rl.target_C, rl.hyst_C, rl.boost_C)
        tuned[g] = (best, feas)
        pr, sl = build_layers(cfg, em, Pn)
        sup = RuleSupervisor(pr, best["target_C"], best["hyst_C"], rl.boost_C)
        for cls in ("normal", "fault"):
            M = run_metrics(run_supervised(op, pid, prof_val[cls], cfg, sup, pr, sl, cls), p, em, Pn, cfg.safety, cls)
            for grp in (["tümü"] if cls == "normal" else ["tümü", *FAULT_TYPES]):
                S = M if grp == "tümü" else [m for m in M if m["fault_type"] == grp]
                Bs = base[cls] if grp == "tümü" else [m for m in base[cls] if m["fault_type"] == grp]
                rows.append(dict(supervisor="rule", guard_C=g, cls=cls, group=grp, target_C=best["target_C"],
                                 hyst_C=best["hyst_C"], **summarize(S, Bs, cls, sf, Pn)))

    rn = {r["guard_C"]: r for r in rows if r["supervisor"] == "rule" and r["cls"] == "normal"}
    ok = [g for g in sorted(rn) if rn[g]["success_rate"] >= sf.min_success_rate]
    if ok:
        g_sel, note = ok[0], "doğrulama başarısı ≥ %g olan en küçük eşik" % sf.min_success_rate
    else:
        g_sel = max(rn, key=lambda g: (rn[g]["success_rate"], g))
        note = "⚠ hiçbir eşik ölçütü sağlamadı — en yüksek doğrulama başarısı"
    best, feas = tuned[g_sel]

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    sel = dict(margin_guard_C=g_sel, rule=dict(target_C=best["target_C"], hyst_C=best["hyst_C"], boost_C=rl.boost_C),
               rule_note=note, val_seeds=[val[0], val[-1]], n_val=len(val), train_seeds=list(train),
               validation_normal=rn[g_sel], criterion=f"normal success ≥ {sf.min_success_rate} on validation")
    json.dump(sel, open(OUT / "selection.json", "w"), indent=2, ensure_ascii=False)
    json.dump(dict(target_C=best["target_C"], hyst_C=best["hyst_C"], boost_C=rl.boost_C, feasible=feas,
                   margin_guard_C=g_sel, selection="tuned on train seeds at the guard chosen on validation seeds "
                   "(scripts/run_supervisor_select_guard.py)", train_seeds=list(train), train_metrics=best),
              open(ROOT / "results" / "supervisor" / "rule_params.json", "w"), indent=2, ensure_ascii=False)
    set_guard_in_config(DEFAULT_CONFIG, g_sel)

    # --- grafik ---
    G = sorted(rn)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    sr = np.array([rn[g]["success_rate"] for g in G])
    lo = np.array([rn[g]["success_lo"] for g in G])
    hi = np.array([rn[g]["success_hi"] for g in G])
    axes[0].errorbar(G, sr, yerr=[np.clip(sr - lo, 0, None), np.clip(hi - sr, 0, None)], fmt="o-", capsize=4, label="kural (normal)")
    axes[0].axhline(rows[0]["success_rate"], color="k", ls=":", label="sabit PID")
    axes[0].axhline(sf.min_success_rate, color="r", ls="--", lw=1, label="%95 eşiği")
    axes[0].axvline(g_sel, color="g", lw=1, label=f"seçilen: {g_sel}")
    axes[0].set_title(f"Doğrulama başarısı (n = {len(val)}, Wilson %95 GA)")
    axes[1].errorbar(G, [rn[g]["dE"] for g in G], yerr=[[max(0.0, rn[g]["dE"] - rn[g]["dE_lo"]) for g in G],
                                                        [max(0.0, rn[g]["dE_hi"] - rn[g]["dE"]) for g in G]],
                     fmt="o-", capsize=4)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].axvline(g_sel, color="g", lw=1)
    axes[1].set_title("ΔE (kural − sabit PID), normal [kJ/mol B]")
    for ft, mk in zip(FAULT_TYPES, ("s-", "^-")):
        r = {x["guard_C"]: x for x in rows if x["supervisor"] == "rule" and x["group"] == ft}
        axes[2].plot(G, [100 * r[g]["sat_hi"] for g in G], mk, label=f"üst doyum — {FT_LABEL[ft]}")
        axes[2].plot(G, [100 * r[g]["sat_lo"] for g in G], mk.replace("-", "--"), label=f"alt doyum — {FT_LABEL[ft]}")
    axes[2].plot(G, [100 * rn[g]["sat_hi"] for g in G], "o-", label="üst doyum — normal")
    axes[2].set_title("Doyum süresi [%]")
    for ax in axes:
        ax.set_xlabel("margin_guard_C [°C]")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.suptitle("Koruma eşiği seçimi — kural eğitimde ayarlandı, eşik doğrulamada seçildi")
    fig.savefig(OUT / "guard_selection.png", dpi=140)
    plt.close(fig)

    # --- konsol ---
    W = 140
    print("=" * W)
    print(f"Eğitim {train[0]}–{train[-1]} (n = {len(train)}) | doğrulama {val[0]}–{val[-1]} (n = {len(val)})  "
          f"| ölçüt: normal başarı ≥ %{sf.min_success_rate*100:g}")
    print(f"{'denet.':>6s}{'eşik':>6s}{'hedef':>6s}  {'grup':<22s}{'başarı':>8s}{'[%95 GA]':>14s}{'e/d/2':>9s}{'E':>8s}"
          f"{'ΔE [%95 GA]':>23s}{'P':>7s}{'maks|e|':>8s}{'üst doy':>8s}{'alt doy':>8s}{'#ΔT_sp':>7s}{'#ΔF/V':>6s}")
    for r in rows:
        lbl = r["cls"] if r["group"] == "tümü" else f"arıza: {FT_LABEL[r['group']]}"
        de = f"{r['dE']:+.2f} [{r['dE_lo']:+.2f},{r['dE_hi']:+.2f}]" if "dE" in r else ""
        mark = "  ◀ seçilen" if r["guard_C"] == g_sel and r["cls"] == "normal" else ""
        print(f"{r['supervisor']:>6s}{'' if r['guard_C'] is None else r['guard_C']:>6}"
              f"{'' if 'target_C' not in r else r['target_C']:>6}  {lbl:<22s}{r['n_success']:>4d}/{r['n']:<3d}"
              f"[{r['success_lo']:.2f},{r['success_hi']:.2f}]{r['fail_err_only']:>5d}/{r['fail_sat_only']}/"
              f"{r['fail_both']}{r['E']:8.2f}{de:>23s}{r['P']:7.1f}{r['max_err_max']:8.2f}{100*r['sat_hi']:7.2f}%"
              f"{100*r['sat_lo']:7.2f}%{r['n_T_sp_changes']:7.1f}{r['n_F_V_changes']:6.1f}{mark}")
    print("-" * W)
    print(f"Seçilen margin_guard_C = {g_sel} °C ({note}); kural: hedef {best['target_C']} °C, hyst {best['hyst_C']} °C")
    print(f"Config güncellendi: {DEFAULT_CONFIG.name} (margin_guard_C, trig_margin_C = {g_sel}); rule_params.json yazıldı")
    print("=" * W)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
