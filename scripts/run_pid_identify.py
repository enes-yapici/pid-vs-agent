"""Aşama 2a — basamak testiyle model tanılama (tüm çalışma noktaları, yalnızca eğitim tohumları).

Her noktada Q̇K'ya ±step basamakları (sınırların izin verdiği yönler) × identification.seeds gürültü tohumu;
FOPDT ve SOPDT ortak uydurma. Kazançlar noktalar arasında karşılaştırılır; nominal modeller ayar için kaydedilir.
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
from cstr.identification import fit_fopdt, fit_sopdt, model_dict, step_tests_for_point  # noqa: E402
from cstr.scenario import effective_margin, operating_points  # noqa: E402

OUT_DIR = ROOT / "results" / "pid"
S = 3600.0   # sa -> s


def main() -> int:
    cfg = load_config()
    p, ctl, lim, idn = cfg.reactor, cfg.control, cfg.limits, cfg.identification
    assert set(idn.seeds) <= set(cfg.seeds.train), "tanılama tohumları eğitim kümesinden olmalı"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, fits = [], {}
    for op in operating_points(cfg):
        data = step_tests_for_point(op, p, lim, ctl.Ts, ctl.dt_int, idn.duration, idn.step, idn.seeds,
                                    ctl.noise_sigma, cfg.disturbances)
        fo, so = fit_fopdt(data), fit_sopdt(data)
        dirs = sorted({int(np.sign(d.du)) for d in data})
        fits[op.name] = (op, data, fo, so)
        rows.append(dict(point=op.name, margin=op.margin, eff_margin=effective_margin(op), F_V=op.F_V,
                         T_sp=op.T_sp, Q_K0=op.Q_K0, n_tests=len(data),
                         directions="/".join("+" if d > 0 else "−" for d in dirs),
                         fo_K=fo.K, fo_tau_s=fo.tau * S, fo_theta_s=fo.theta * S, fo_rmse=fo.rmse,
                         so_K=so.K, so_tau1_s=so.tau1 * S, so_tau2_s=so.tau2 * S, so_theta_s=so.theta * S,
                         so_rmse=so.rmse))

    with open(OUT_DIR / "identification.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    _, _, fo_n, so_n = fits["nominal"]
    with open(OUT_DIR / "design_model.json", "w") as f:
        json.dump({"point": "nominal", "FOPDT": model_dict(fo_n), "SOPDT": model_dict(so_n),
                   "units": "K: °C/(kJ/sa), zamanlar: sa", "identification_seeds": list(idn.seeds),
                   "step_kJ_h": idn.step}, f, indent=2, ensure_ascii=False)

    # --- Grafikler ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    op, data, fo, so = fits["nominal"]
    ax = axes[0]
    for d in data:
        tt = (d.t[:-1] - d.t_step) * 60
        ax.plot(tt, d.y - d.y0, ".", ms=2.5, alpha=0.35, color="tab:red" if d.du > 0 else "tab:blue")
    for du, col in ((idn.step, "tab:red"), (-idn.step, "tab:blue")):
        tf = np.linspace(data[0].t_step, data[0].t[-1], 500)
        ax.plot((tf - data[0].t_step) * 60, fo.response(tf, data[0].t_step, du) - fo.y0, "--", color=col, lw=1.6,
                label=f"FOPDT (Δu={du:+g})")
        ax.plot((tf - data[0].t_step) * 60, so.response(tf, data[0].t_step, du) - so.y0, "-", color=col, lw=1.6,
                label=f"SOPDT (Δu={du:+g})")
    ax.set_xlabel("basamaktan sonra t [dk]")
    ax.set_ylabel("T − T_sp [°C]")
    ax.set_title(f"Nominal nokta basamak testleri ({len(data)} test, σ = {ctl.noise_sigma} °C)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    names = [r["point"] for r in rows]
    K_n = rows[0]["fo_K"]
    xs = np.arange(len(rows))
    ax.bar(xs - 0.2, [r["fo_K"] / K_n for r in rows], 0.4, label="K / K_nom (FOPDT)")
    ax2 = ax.twinx()
    ax2.plot(xs, [r["fo_tau_s"] for r in rows], "o-", color="tab:green", label="τ (FOPDT) [s]")
    ax2.plot(xs, [r["fo_theta_s"] for r in rows], "s-", color="tab:purple", label="θ (FOPDT) [s]")
    ax2.plot(xs, [r["so_tau2_s"] for r in rows], "^:", color="tab:orange", label="τ2 (SOPDT) [s]")
    ax.set_xticks(xs, [f"{n}\n(−Q̇K0={r['eff_margin']:.0f})" for n, r in zip(names, rows)], fontsize=7)
    ax.set_ylabel("K / K_nom")
    ax.set_ylim(0, 1.4)
    ax2.set_ylabel("zaman [s]")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax.set_title("Çalışma noktaları arasında model parametreleri")
    fig.savefig(OUT_DIR / "identification.png", dpi=150)
    plt.close(fig)

    # --- Özet ---
    print("=" * 112)
    print(f"Basamak testi: Δu = ±{idn.step:g} kJ/sa, {idn.duration*60:.0f} dk, gürültü tohumları {list(idn.seeds)} (eğitim)")
    print(f"{'nokta':>10s}{'−Q̇K0':>8s}{'yön':>5s}{'K·1e3':>8s}{'K/Knom':>8s}{'τ[s]':>8s}{'θ[s]':>7s}"
          f"{'rmse':>7s} |{'K·1e3':>8s}{'τ1[s]':>8s}{'τ2[s]':>7s}{'θ[s]':>7s}{'rmse':>7s}")
    for r in rows:
        print(f"{r['point']:>10s}{r['eff_margin']:8.0f}{r['directions']:>5s}{r['fo_K']*1e3:8.3f}{r['fo_K']/K_n:8.3f}"
              f"{r['fo_tau_s']:8.1f}{r['fo_theta_s']:7.1f}{r['fo_rmse']:7.3f} |{r['so_K']*1e3:8.3f}"
              f"{r['so_tau1_s']:8.1f}{r['so_tau2_s']:7.1f}{r['so_theta_s']:7.1f}{r['so_rmse']:7.3f}")
    Ks = np.array([r["fo_K"] for r in rows])
    print(f"Kazanç aralığı (FOPDT): {Ks.min()*1e3:.3f}–{Ks.max()*1e3:.3f} e-3 °C/(kJ/sa)  "
          f"(maks/min = {Ks.max()/Ks.min():.3f})")
    print("=" * 112)
    print(f"Çıktılar: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
