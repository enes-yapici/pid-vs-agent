"""Aşama 1d — besleme ön ısıtması dahil kısıtlı enerji optimizasyonu.

E = (Q_pre + |Q̇K|) / P,   Q_pre = F·ρ·Cp·(T0 − T_amb)·(1 − ε),   P = F/V·VR·cB
min E  s.t.  P ≥ P_ref,  Q̇K ≤ −pay,  Q̇K ≥ Q̇K_min,  (F/V, T) sınırlar içinde
Her (ε, pay) için SLSQP; 2B ızgara (801×801) ve — pay kısıtı aktifse — 1B eğri kontrolü.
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
    EnergyModel, curve_check, evaluate, grid_check, load_config, production_rate,
    solve_energy_opt, steady_state, steady_state_at_T, total_energy,
)

OUT_DIR = ROOT / "results" / "energy_opt_preheat"
M_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
EPS_COLORS = ["#c0392b", "#2471a3", "#239b56", "#7d3c98"]
ZOOM = (12.0, 22.0, 112.0, 118.0)   # F/V min, max, T min, max


def save_csv(rows, path: Path) -> None:
    cols = ["epsilon", "case", "margin", "F_V", "T", "cA", "cB", "cC", "cD", "TK", "Q_K", "Q_pre",
            "P_molB_h", "E_kJ_per_molB", "E_jacket", "E_preheat", "conversion", "yield_B",
            "selectivity", "d_conversion_vs_nom", "d_yield_vs_nom", "d_E_vs_nom",
            "active_constraints"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for eps, case, margin, pt, nom, active in rows:
            w.writerow([eps, case, margin, *(f"{v:.8g}" for v in (
                pt.F_V, pt.T, *pt.x[:4], pt.x[5], pt.Q_K, pt.Q_pre, pt.P, pt.E, pt.E_jacket,
                pt.E_pre, pt.conversion, pt.yield_B, pt.selectivity,
                pt.conversion - nom.conversion, pt.yield_B - nom.yield_B, pt.E - nom.E)),
                "; ".join(active)])


def plot_maps(p, lim, ms, P_ref, sets, path: Path) -> None:
    FV, TT = np.meshgrid(np.linspace(lim.F_V_min, lim.F_V_max, 321), np.linspace(ms.T_min, ms.T_max, 321))
    x, Q = steady_state_at_T(FV, TT, p)
    P = production_rate(FV, x[..., 1], p)
    reach = (Q >= lim.Q_K_min) & (Q <= lim.Q_K_max)

    n = len(sets)
    fig, axes = plt.subplots(2, n, figsize=(6.2 * n, 11), constrained_layout=True, squeeze=False)
    for col, (em, nominal, results) in enumerate(sets):
        E = np.ma.masked_where(~reach, total_energy(FV, Q, x[..., 1], p, em))
        best = min(r.point.E for r in results)
        for row in range(2):
            ax = axes[row, col]
            if row == 0:
                levels = np.linspace(best, float(np.percentile(E.compressed(), 95)), 25)
            else:
                zmask = (FV >= ZOOM[0]) & (FV <= ZOOM[1]) & (TT >= ZOOM[2]) & (TT <= ZOOM[3]) & reach
                levels = np.linspace(best, float(np.percentile(E.data[zmask], 90)), 25)
            cf = ax.contourf(FV, TT, E, levels=levels, cmap="YlOrRd", extend="max")
            ax.contourf(FV, TT, (~reach).astype(float), levels=[0.5, 1.5], colors=["#d9d9d9"],
                        hatches=["///"])
            cP = ax.contour(FV, TT, P, levels=[P_ref], colors="tab:blue", linewidths=1.5, linestyles="--")
            if row == 0:
                ax.clabel(cP, fmt={P_ref: "P = P_ref"}, fontsize=8)
            for r, c in zip(results, M_COLORS):
                ax.contour(FV, TT, Q, levels=[-r.margin - 1e-9], colors=[c], linewidths=1.0)
                ax.plot(r.point.F_V, r.point.T, "o", color=c, mec="k", ms=9, zorder=5, clip_on=False,
                        label=f"pay {r.margin:g}: E*={r.point.E:.1f}")
            ax.plot(nominal.F_V, nominal.T, "kX", ms=10, zorder=5, label=f"nominal: E={nominal.E:.1f}")
            ax.set_xlabel("F/V [1/sa]")
            ax.set_ylabel("T [°C]")
            if row == 1:
                ax.set_xlim(ZOOM[0], ZOOM[1])
                ax.set_ylim(ZOOM[2], ZOOM[3])
                ax.set_title(f"ε = {em.epsilon:g} — yakınlaştırma")
            else:
                ax.set_title(f"ε = {em.epsilon:g}")
                ax.legend(loc="upper right", fontsize=7)
            fig.colorbar(cf, ax=ax, label="E = (Q_pre + |Q̇K|)/P  [kJ/mol B]")
    fig.suptitle(f"Ön ısıtma dahil enerji haritası (T_ortam = {sets[0][0].T_amb:g} °C) — "
                 "renkli çizgiler: Q̇K = −pay; kesikli mavi: P = P_ref")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_margin(sets, sweeps, path: Path) -> None:
    n = len(sets)
    fig = plt.figure(figsize=(6 * n, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, n)
    for col, ((em, nominal, results), sweep) in enumerate(zip(sets, sweeps)):
        ax = fig.add_subplot(gs[0, col])
        c = EPS_COLORS[col % len(EPS_COLORS)]
        ax.plot([r.margin for r in sweep], [r.point.E for r in sweep], "-", color=c, lw=2, label="E*(pay)")
        for r, mc in zip(results, M_COLORS):
            ax.plot(r.margin, r.point.E, "o", color=mc, mec="k", ms=8, zorder=5)
            ax.annotate(f"{r.point.E:.1f}", (r.margin, r.point.E), textcoords="offset points",
                        xytext=(5, -12), fontsize=8)
        ax.axhline(nominal.E, color="k", ls="--", lw=1, label=f"nominal ({nominal.E:.1f})")
        ax.set_title(f"ε = {em.epsilon:g}")
        ax.set_xlabel("Soğutma payı [kJ/sa]")
        ax.set_ylabel("E* [kJ/mol B]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="center right")

    ax = fig.add_subplot(gs[1, :])
    labels, Ej, Ep = [], [], []
    for em, nominal, results in sets:
        for name, pt in [("nom.", nominal)] + [(f"{r.margin:g}", r.point) for r in results]:
            labels.append(f"ε={em.epsilon:g}\n{name}")
            Ej.append(pt.E_jacket)
            Ep.append(pt.E_pre)
    xs = np.arange(len(labels))
    ax.bar(xs, Ep, color="#e59866", label="ön ısıtma  Q_pre/P")
    ax.bar(xs, Ej, bottom=Ep, color="#2e86c1", label="ceket  |Q̇K|/P")
    for xi, a, b in zip(xs, Ep, Ej):
        ax.text(xi, a + b, f"{a + b:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xs, labels, fontsize=7)
    ax.set_ylabel("E [kJ/mol B]")
    ax.set_title("Enerji bileşenleri — nominal ve optimumlar (pay, kJ/sa)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Soğutma payı vs ürün başına enerji (ön ısıtma dahil)")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    p, nom, lim, ms, eo, en = (cfg.reactor, cfg.nominal, cfg.limits, cfg.steady_map,
                               cfg.energy_opt, cfg.energy)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    T_bounds = (ms.T_min, ms.T_max)

    x_nom = steady_state(np.array([nom.F_V, nom.Q_K]), p,
                         np.array([nom.cA_ss, nom.cB_ss, 1.0, 0.5, nom.T_ss, nom.TK_ss]))
    P_ref = eo.production_factor * evaluate(nom.F_V, x_nom[4], p).P

    sets, sweeps, rows = [], [], []
    for eps in eo.epsilons:
        em = EnergyModel(T_amb=en.T_amb, epsilon=eps)
        nominal = evaluate(nom.F_V, x_nom[4], p, em)
        solve = lambda m, em=em: solve_energy_opt(  # noqa: E731
            m, p, lim, T_bounds, P_ref, eo.n_starts, eo.active_tol, energy=em)
        results = [solve(m) for m in eo.margins]
        sets.append((em, nominal, results))
        sweeps.append([solve(m) for m in np.linspace(0.0, 1.5 * max(eo.margins), 16)])
        rows.append((eps, "nominal", "", nominal, nominal, []))
        rows += [(eps, f"opt_pay_{r.margin:g}", r.margin, r.point, nominal, r.active) for r in results]

    save_csv(rows, OUT_DIR / "energy_opt_preheat_points.csv")
    plot_maps(p, lim, ms, P_ref, sets, OUT_DIR / "energy_map_preheat.png")
    plot_margin(sets, sweeps, OUT_DIR / "margin_vs_energy_preheat.png")

    # --- Özet ---
    W = 118
    print("=" * W)
    print(f"Metrik: E = (Q_pre + |Q̇K|)/P,  Q_pre = F·ρ·Cp·(T0 − T_ortam)·(1 − ε),  T_ortam = {en.T_amb:g} °C, "
          f"T0 = {p.T0} °C")
    print(f"Kısıtlar: P ≥ {P_ref:.2f} mol B/sa, Q̇K ≤ −pay, Q̇K ≥ {lim.Q_K_min:.0f};  "
          f"F/V ∈ [{lim.F_V_min}, {lim.F_V_max}], T ∈ [{ms.T_min}, {ms.T_max}]")
    all_ok = True
    for em, nominal, results in sets:
        print("-" * W)
        print(f"ε = {em.epsilon:g}   (w = ρ·Cp·ΔT·(1−ε) = {em.preheat_weight(p):.2f} kJ/L)")
        print(f"{'durum':>10s}{'F/V':>8s}{'T':>9s}{'Q̇K':>9s}{'P':>8s}{'E':>9s}{'E_ceket':>9s}{'E_ön':>9s}"
              f"{'ΔE':>8s}{'dönüşüm':>9s}{'Δdön.':>8s}{'verim':>8s}{'Δverim':>8s}{'seç.':>7s}")

        def line(name, pt, nominal=nominal):
            print(f"{name:>10s}{pt.F_V:8.3f}{pt.T:9.3f}{pt.Q_K:9.1f}{pt.P:8.1f}{pt.E:9.3f}"
                  f"{pt.E_jacket:9.3f}{pt.E_pre:9.3f}{pt.E - nominal.E:+8.2f}"
                  f"{pt.conversion:9.4f}{pt.conversion - nominal.conversion:+8.4f}"
                  f"{pt.yield_B:8.4f}{pt.yield_B - nominal.yield_B:+8.4f}{pt.selectivity:7.3f}")

        line("nominal", nominal)
        for r in results:
            line(f"pay {r.margin:g}", r.point)
        print("  Aktif kısıtlar / sınırlar ve doğrulama:")
        for r in results:
            gc = grid_check(r.margin, p, lim, T_bounds, P_ref, n=801, energy=em)
            ok_g = r.point.E <= gc.E + 1e-9 and (gc.E - r.point.E) <= 1e-3 * r.point.E
            msg = f"2B ızgara E={gc.E:.4f} [{'OK' if ok_g else 'HATA'}]"
            ok_c = True
            if "Q̇K ≤ −pay" in r.active:
                cc = curve_check(r.margin, p, lim, T_bounds, P_ref, energy=em)
                ok_c = cc is not None and abs(cc.E - r.point.E) <= 1e-5 * cc.E
                msg += f", 1B eğri E={cc.E:.4f} [{'OK' if ok_c else 'HATA'}]"
            all_ok &= r.success and ok_g and ok_c
            print(f"    pay {r.margin:>6g}: {', '.join(r.active) or '— (iç nokta)'}   | {msg}")
            if "F/V = F/V_max" in r.active:
                print(f"      ⚠ F/V ÜST SINIRI AKTİF ({lim.F_V_max} 1/sa)")
            if "P ≥ P_ref" not in r.active:
                print(f"      Üretim kısıtı aktif değil: P = {r.point.P / P_ref:.2f}·P_ref")
        fv_max = [r.margin for r in results if "F/V = F/V_max" in r.active]
        print(f"  F/V üst sınırı: {'AKTİF (pay ' + ', '.join(f'{m:g}' for m in fv_max) + ')' if fv_max else 'hiçbir payda aktif değil'}")
    print("=" * W)
    print(f"Çıktılar: {OUT_DIR}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
