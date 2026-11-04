"""Aşama 2b — tek PID ayarı: SIMC + τc/θ seçimi, YALNIZCA eğitim tohumlarıyla (minimax).

Adaylar: {SIMC-PI (FOPDT), SIMC-PID (SOPDT)} × tc_ratios; tasarım modeli nominal noktada (design_model.json).
Her aday tüm çalışma noktalarında eğitim tohumlarıyla, "normal" bozucu sınıfında koşulur:
    J_nokta = ortalama_tohum( ort.|e| + λ · (üst + alt doyum oranı) )
Seçim — göreli minimax:  R_nokta(aday) = J_nokta(aday) / min_adaylar J_nokta ;  seçilen = argmin max_nokta R.
Böylece en küçük paylı (zaten doyan) nokta tek başına seçimi belirleyemez; her nokta, o noktada ulaşılabilen
en iyi ayara göre kayıpla temsil edilir. Kararlı durumda Q̇K'nın tam sınırda olduğu noktalar (ör. pay = 0)
minimax'a girmez (J'leri raporlanır). Sonuç: results/pid/pid_params.json
"""
from __future__ import annotations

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
from cstr.closed_loop import run_pid  # noqa: E402
from cstr.identification import FOPDT, SOPDT, effective_theta, simc_pid  # noqa: E402
from cstr.metrics import run_metrics, tuning_cost  # noqa: E402
from cstr.scenario import P_nom, on_bound, operating_points, profiles, scenario_energy  # noqa: E402

OUT_DIR = ROOT / "results" / "pid"
S = 3600.0


def main() -> int:
    cfg = load_config()
    p, ctl, lim = cfg.reactor, cfg.control, cfg.limits
    dm_path = OUT_DIR / "design_model.json"
    if not dm_path.exists():
        print(f"Önce scripts/run_pid_identify.py çalıştırılmalı ({dm_path} yok)")
        return 2
    dm = json.loads(dm_path.read_text())
    models = {"PI": FOPDT(**dm["FOPDT"]), "PID": SOPDT(**dm["SOPDT"])}

    train = cfg.seeds.train
    assert not set(train) & set(cfg.seeds.test)
    profs = profiles(cfg, train, "normal")
    pts = operating_points(cfg)
    in_minimax = [op.name for op in pts if not on_bound(op, cfg)]
    excluded = [op.name for op in pts if on_bound(op, cfg)]
    em, Pn = scenario_energy(cfg), P_nom(cfg)

    rows, cand = [], []
    for fam, mdl in models.items():
        th = effective_theta(mdl, ctl.Ts)
        for r in ctl.tc_ratios:
            pp = simc_pid(mdl, r * th, ctl.Ts, ctl.deriv_N)
            J = {}
            for op in pts:
                M = run_metrics(run_pid(op, pp, profs, p, lim, ctl.dt_int), p, em, Pn, cfg.safety)
                J[op.name] = tuning_cost(M, ctl.tuning_lambda)
                rows.append(dict(family=fam, ratio=r, tc_s=r * th * S, Kc=pp.Kc, Ti_s=pp.Ti * S, Td_s=pp.Td * S,
                                 point=op.name, J=J[op.name],
                                 mean_abs_err=np.mean([m["mean_abs_err"] for m in M]),
                                 max_abs_err=np.max([m["max_abs_err"] for m in M]),
                                 sat_hi=np.mean([m["sat_hi_frac"] for m in M]),
                                 sat_lo=np.mean([m["sat_lo_frac"] for m in M]),
                                 success_rate=np.mean([m["success"] for m in M])))
            cand.append(dict(family=fam, ratio=r, params=pp, theta=th, J=J))

    J_best = {n: min(c["J"][n] for c in cand) for n in in_minimax}
    for c in cand:
        c["R"] = {n: c["J"][n] / J_best[n] for n in in_minimax}
        c["worst_pt"] = max(in_minimax, key=c["R"].get)
        c["worst"] = c["R"][c["worst_pt"]]
    best = min(cand, key=lambda c: c["worst"])
    pp = best["params"]
    pp.to_json(OUT_DIR / "pid_params.json", family=best["family"], design_point="nominal",
               tc_over_theta=best["ratio"], tc=best["ratio"] * best["theta"], theta_eff=best["theta"],
               selection="relative minimax max_point J/J_best_point (on-bound points excluded), normal class, "
                         "train seeds only",
               minimax_points=in_minimax, excluded_points=excluded, disturbance_class="normal",
               train_seeds=list(train),
               worst_relative_J=best["worst"], worst_point=best["worst_pt"], tuning_lambda=ctl.tuning_lambda,
               units="Kc: (kJ/sa)/°C, zamanlar: sa")

    with open(OUT_DIR / "tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # --- Grafik ---
    fig, axes = plt.subplots(1, len(models), figsize=(7.5 * len(models), 5.5), constrained_layout=True,
                             sharey=True)
    for ax, fam in zip(axes, models):
        cs = [c for c in cand if c["family"] == fam]
        ratios = [c["ratio"] for c in cs]
        for op in pts:
            ax.plot(ratios, [c["J"][op.name] for c in cs], "o-", ms=4, lw=1, label=op.name)
        if best["family"] == fam:
            ax.plot(best["ratio"], best["J"][best["worst_pt"]], "r*", ms=16,
                    label=f"seçilen (göreli minimax, en kötü: {best['worst_pt']})")
        ax.set_yscale("log")
        ax.set_xlabel("τc / θ_eff")
        ax.set_title(f"SIMC-{fam} ({'FOPDT' if fam == 'PI' else 'SOPDT'} tasarım modeli)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel(f"J = ort.|e| + {ctl.tuning_lambda:g}·doyum  [°C]  (eğitim tohumları)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Tek PID ayarı — minimax seçim (yalnızca eğitim tohumları)")
    fig.savefig(OUT_DIR / "tuning.png", dpi=150)
    plt.close(fig)

    # --- Özet ---
    names = [op.name for op in pts]
    print("=" * (34 + 10 * len(names)))
    print(f"Eğitim tohumları: {list(train)}   sınıf: normal   λ = {ctl.tuning_lambda:g} °C   "
          f"J = ort.|e| + λ·(üst+alt doyum)")
    print(f"Minimax noktaları: {in_minimax}   hariç (kararlı durumda sınırda): {excluded}")
    print(f"{'aday':>10s}{'Kc':>9s}{'Ti[s]':>7s}{'Td[s]':>7s}" + "".join(f"{n:>10s}" for n in names) + f"{'max J/J*':>9s}")
    for c in cand:
        q = c["params"]
        mark = " ◀" if c is best else ""
        print(f"{c['family']:>4s} r={c['ratio']:<3g}{q.Kc:9.0f}{q.Ti*S:7.1f}{q.Td*S:7.1f}"
              + "".join(f"{c['J'][n]:10.3f}" for n in names) + f"{c['worst']:9.3f} ({c['worst_pt']}){mark}")
    print("-" * (34 + 10 * len(names)))
    print(f"Seçilen: SIMC-{best['family']}, τc/θ = {best['ratio']:g} (τc = {best['ratio']*best['theta']*S:.1f} s), "
          f"Kc = {pp.Kc:.1f} (kJ/sa)/°C, Ti = {pp.Ti*S:.1f} s, Td = {pp.Td*S:.1f} s, Tt = {pp.Tt_eff*S:.1f} s")
    print(f"  göreli minimax: en kötü nokta {best['worst_pt']}, J/J_en_iyi = {best['worst']:.3f}")
    edge = best["ratio"] in (min(ctl.tc_ratios), max(ctl.tc_ratios))
    if edge:
        print("  ⚠ Seçilen oran ızgaranın ucunda — tc_ratios genişletilmeli.")
    print(f"Çıktılar: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
