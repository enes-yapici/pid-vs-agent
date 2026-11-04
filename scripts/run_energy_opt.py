"""Aşama 1c — kısıtlı enerji optimizasyonu.

min |Q̇K| / P   s.t.  P = F/V·VR·cB ≥ P_ref,  Q̇K ≤ −pay,  Q̇K ≥ Q̇K_min,  (F/V, T) sınırlar içinde
Her pay için SLSQP çözümü, 1B eğri (Q̇K = −pay) ve 2B ızgara kaba kuvvet kontrolüyle doğrulanır.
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

from cstr import (  # noqa: E402
    curve_check, evaluate, grid_check, load_config, production_rate, solve_energy_opt,
    steady_state, steady_state_at_T,
)

OUT_DIR = ROOT / "results" / "energy_opt"
COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]


def save_csv(nominal, results, path: Path) -> None:
    cols = ["case", "margin", "F_V", "T", "cA", "cB", "cC", "cD", "TK", "Q_K", "P_molB_h",
            "E_kJ_per_molB", "conversion", "yield_B", "selectivity",
            "d_conversion_vs_nom", "d_yield_vs_nom", "active_constraints", "tie_break"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)

        def row(case, margin, pt, active, tb):
            w.writerow([case, margin, *(f"{v:.8g}" for v in
                        (pt.F_V, pt.T, *pt.x[:4], pt.x[5], pt.Q_K, pt.P, pt.E,
                         pt.conversion, pt.yield_B, pt.selectivity,
                         pt.conversion - nominal.conversion, pt.yield_B - nominal.yield_B)),
                        "; ".join(active), int(tb)])

        row("nominal", "", nominal, [], False)
        for r in results:
            row(f"opt_pay_{r.margin:g}", r.margin, r.point, r.active, r.tie_break)


def plot_map(p, lim, ms, P_ref, nominal, results, path: Path) -> None:
    FV, TT = np.meshgrid(np.linspace(lim.F_V_min, lim.F_V_max, 241), np.linspace(ms.T_min, ms.T_max, 241))
    x, Q = steady_state_at_T(FV, TT, p)
    P = production_rate(FV, x[..., 1], p)
    reach = (Q >= lim.Q_K_min) & (Q <= lim.Q_K_max)
    E = np.ma.masked_where(~reach, np.abs(Q) / P)
    vmax = float(np.percentile(E.compressed(), 98))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), constrained_layout=True)
    zooms = [None, (24.0, lim.F_V_max + 0.6, 110.5, 117.5)]
    for ax, zoom in zip(axes, zooms):
        cf = ax.contourf(FV, TT, E, levels=np.linspace(0, vmax, 25), cmap="YlOrRd", extend="max")
        ax.contourf(FV, TT, (~reach).astype(float), levels=[0.5, 1.5], colors=["#d9d9d9"], hatches=["///"])
        cP = ax.contour(FV, TT, P, levels=[P_ref], colors="tab:blue", linewidths=1.6, linestyles="--")
        ax.clabel(cP, fmt={P_ref: f"P = P_ref ({P_ref:.1f})"}, fontsize=8)
        for r, col in zip(results, COLORS):
            ax.contour(FV, TT, Q, levels=[-r.margin - 1e-9 if r.margin == 0 else -r.margin],
                       colors=[col], linewidths=1.1)
            ax.plot(r.point.F_V, r.point.T, "o", color=col, mec="k", ms=10, clip_on=False, zorder=5,
                    label=f"pay {r.margin:g}: E*={r.point.E:.2f}")
        ax.plot(nominal.F_V, nominal.T, "kX", ms=11, zorder=5, label=f"nominal: E={nominal.E:.2f}")
        ax.axvline(lim.F_V_max, color="k", lw=1.2, ls=":")
        ax.set_xlabel("F/V [1/sa]")
        ax.set_ylabel("T [°C]")
        if zoom:
            ax.set_xlim(zoom[0], zoom[1])
            ax.set_ylim(zoom[2], zoom[3])
            ax.set_title("Yakınlaştırma — optimumlar F/V üst sınırında")
        else:
            ax.set_title("Özgül enerji haritası + optimumlar")
    fig.colorbar(cf, ax=axes, label="|Q̇K| / P  [kJ/mol B]")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Kısıtlı enerji optimumu — renkli çizgiler: Q̇K = −pay; kesikli mavi: P = P_ref; "
                 "noktalı: F/V üst sınırı")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_margin(sweep, results, nominal, path: Path) -> None:
    m = np.array([r.margin for r in sweep])
    E = np.array([r.point.E for r in sweep])
    P = np.array([r.point.P for r in sweep])
    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    ax.plot(m, E, "-", color="tab:red", lw=2, label="E*(pay)")
    for r, col in zip(results, COLORS):
        ax.plot(r.margin, r.point.E, "o", color=col, mec="k", ms=9, zorder=5)
        ax.annotate(f"{r.point.E:.2f}", (r.margin, r.point.E), textcoords="offset points",
                    xytext=(6, -12), fontsize=8)
    ax.axhline(nominal.E, color="k", ls="--", lw=1, label=f"nominal işletme ({nominal.E:.2f})")
    ax.set_xlabel("Soğutma payı [kJ/sa]   (Q̇K ≤ −pay)")
    ax.set_ylabel("Ürün başına enerji E* [kJ/mol B]", color="tab:red")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(m, P, ":", color="tab:blue", lw=1.6, label="optimumda P")
    ax2.set_ylabel("Üretim hızı P [mol B/sa]", color="tab:blue")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax.set_title("Soğutma payı vs ürün başına enerji")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    p, nom, lim, ms, eo = cfg.reactor, cfg.nominal, cfg.limits, cfg.steady_map, cfg.energy_opt
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    T_bounds = (ms.T_min, ms.T_max)

    x_nom = steady_state(np.array([nom.F_V, nom.Q_K]), p,
                         np.array([nom.cA_ss, nom.cB_ss, 1.0, 0.5, nom.T_ss, nom.TK_ss]))
    nominal = evaluate(nom.F_V, x_nom[4], p)
    P_ref = eo.production_factor * nominal.P

    solve = lambda m: solve_energy_opt(m, p, lim, T_bounds, P_ref, eo.n_starts, eo.active_tol)  # noqa: E731
    results = [solve(m) for m in eo.margins]
    sweep = [solve(m) for m in np.linspace(0.0, 1.5 * max(eo.margins), 31)]

    save_csv(nominal, results, OUT_DIR / "energy_opt_points.csv")
    plot_map(p, lim, ms, P_ref, nominal, results, OUT_DIR / "energy_opt_map.png")
    plot_margin(sweep, results, nominal, OUT_DIR / "margin_vs_energy.png")

    # --- Özet ---
    print("=" * 100)
    print(f"Amaç: min |Q̇K|/P   Kısıtlar: P ≥ {P_ref:.2f} mol B/sa (= {eo.production_factor:g}·P_nom), "
          f"Q̇K ≤ −pay, Q̇K ≥ {lim.Q_K_min:.0f}")
    print(f"Karar değişkenleri: F/V ∈ [{lim.F_V_min}, {lim.F_V_max}] 1/sa, T ∈ [{ms.T_min}, {ms.T_max}] °C")
    print("-" * 100)
    print(f"{'durum':>12s}{'F/V':>8s}{'T':>9s}{'Q̇K':>10s}{'P':>9s}{'E':>9s}"
          f"{'dönüşüm':>10s}{'Δdön.':>8s}{'verim':>8s}{'Δverim':>8s}{'seç.':>7s}")

    def line(name, pt):
        print(f"{name:>12s}{pt.F_V:8.3f}{pt.T:9.3f}{pt.Q_K:10.2f}{pt.P:9.2f}{pt.E:9.4f}"
              f"{pt.conversion:10.4f}{pt.conversion - nominal.conversion:+8.4f}"
              f"{pt.yield_B:8.4f}{pt.yield_B - nominal.yield_B:+8.4f}{pt.selectivity:7.3f}")

    line("nominal", nominal)
    for r in results:
        line(f"pay {r.margin:g}", r.point)
    print("  (Q̇K kJ/sa, P mol B/sa, E kJ/mol B; Δ = optimum − nominal)")

    print("-" * 100)
    print("Aktif kısıtlar / sınırlar ve doğrulama")
    all_ok = True
    for r in results:
        cc = curve_check(r.margin, p, lim, T_bounds, P_ref)
        gc = grid_check(r.margin, p, lim, T_bounds, P_ref)
        ok_c = cc is not None and abs(cc.E - r.point.E) <= 1e-5 * max(1.0, cc.E) + 1e-7
        ok_g = gc.E >= r.point.E - 1e-7
        all_ok &= r.success and ok_c and ok_g
        tb = "  [pay=0: E*=0, optimum tek değil -> Q̇K=0 üzerinde maks. P seçildi]" if r.tie_break else ""
        print(f"  pay {r.margin:>6g}: {', '.join(r.active) or '—'}{tb}")
        if "F/V = F/V_max" in r.active:
            print(f"      ⚠ F/V ÜST SINIRI AKTİF ({lim.F_V_max} 1/sa): optimum, debiyi sınıra kadar artırmak "
                  f"istiyor; sınır gevşetilirse E* daha da düşer.")
        if "P ≥ P_ref" not in r.active:
            print(f"      Üretim kısıtı aktif değil: P = {r.point.P:.1f} = {r.point.P / P_ref:.2f}·P_ref")
        print(f"      doğrulama: 1B eğri E={cc.E:.6f} [{'OK' if ok_c else 'HATA'}], "
              f"2B ızgara E={gc.E:.6f} ≥ E* [{'OK' if ok_g else 'HATA'}]  (SLSQP: {r.message})")
    print("=" * 100)
    print(f"Çıktılar: {OUT_DIR}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
