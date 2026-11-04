"""Aşama 1b — kararlı durum haritaları.

Ana:      (F/V, T) ızgarası -> kararlı durum + gereken Q_K, ulaşılabilirlik, enerji haritası
İkincil:  (F/V, Q_K) ızgarası -> kararlı durum sayısı (çokluluk) ve kararlılık
Kesitler: nominal Q_K'da cB(F/V) ve nominal F/V'de cB(Q_K)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cstr import (  # noqa: E402
    STATE_NAMES, FVTMap, is_stable, load_config, map_fv_qk, map_fv_T,
    steady_state, steady_states_for_inputs,
)

OUT_DIR = ROOT / "results" / "steady_state_map"


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def save_fv_T_csv(M: FVTMap, path: Path) -> None:
    FV, _ = np.meshgrid(M.F_V, M.T)
    cols = [FV, *(M.x[..., k] for k in range(6)), M.Q_K, M.energy,
            M.selectivity, M.yield_B, M.reachable.astype(int), M.stable.astype(int)]
    data = np.column_stack([c.ravel() for c in cols])
    header = ",".join(("F_V",) + STATE_NAMES +
                      ("Q_K", "energy_kJ_per_molB", "selectivity", "yield_B", "reachable", "stable"))
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.8g")


def save_fv_qk_csv(rows: np.ndarray, path: Path) -> None:
    header = ",".join(("F_V", "Q_K", "ss_index") + STATE_NAMES + ("stable",))
    np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.8g")


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------
def _decorate(ax, M: FVTMap, lim, marks: dict) -> None:
    ax.contourf(M.F_V, M.T, (~M.reachable).astype(float), levels=[0.5, 1.5],
                colors=["#d9d9d9"], hatches=["///"])
    cs = ax.contour(M.F_V, M.T, M.Q_K, levels=[lim.Q_K_min, lim.Q_K_max],
                    colors="k", linewidths=0.9)
    ax.clabel(cs, fmt={lim.Q_K_min: f"Q̇K={lim.Q_K_min:.0f}", lim.Q_K_max: "Q̇K=0"}, fontsize=7)
    if not M.stable.all():
        ax.contour(M.F_V, M.T, M.stable.astype(float), levels=[0.5],
                   colors="red", linestyles="--", linewidths=1.0)
    for label, (fv, T, style) in marks.items():
        ax.plot(fv, T, style, ms=9, mec="k", label=label)
    ax.set_xlabel("F/V [1/sa]")
    ax.set_ylabel("T [°C]")


def plot_fv_T(M: FVTMap, lim, marks: dict, path: Path) -> None:
    panels = [
        (M.x[..., 1], "cB [mol/L]", "viridis"),
        (M.Q_K, "Q̇K [kJ/sa]", "coolwarm"),
        (M.x[..., 5], "TK [°C]", "magma"),
        (M.x[..., 0], "cA [mol/L]", "viridis"),
        (M.selectivity, "Seçicilik cB/(cA0−cA) [–]", "cividis"),
        (M.yield_B, "Verim cB/cA0 [–]", "cividis"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)
    for ax, (Z, label, cmap) in zip(axes.flat, panels):
        cf = ax.contourf(M.F_V, M.T, np.ma.masked_where(~M.reachable, Z), levels=20, cmap=cmap)
        fig.colorbar(cf, ax=ax, label=label)
        _decorate(ax, M, lim, marks)
        ax.set_title(label)
    axes[0, 0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Kararlı durum haritası (F/V, T) — taralı alan: Q̇K sınır dışı (ulaşılamaz)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_energy(M: FVTMap, lim, marks: dict, path: Path) -> None:
    E = np.ma.masked_where(~M.reachable, M.energy)
    vmax = float(np.percentile(E.compressed(), 98))
    fig, ax = plt.subplots(figsize=(8.5, 6.5), constrained_layout=True)
    cf = ax.contourf(M.F_V, M.T, E, levels=np.linspace(0, vmax, 25), cmap="YlOrRd", extend="max")
    fig.colorbar(cf, ax=ax, label="|Q̇K| / (F/V·VR·cB)  [kJ/mol B]")
    ax.contour(M.F_V, M.T, E, levels=np.linspace(0, vmax, 9)[1:], colors="k",
               linewidths=0.4, alpha=0.5)
    _decorate(ax, M, lim, marks)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Özgül enerji haritası — üretilen mol B başına ceket ısı yükü")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fv_qk(QM, nom, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    n_max = max(int(QM.n_ss.max()), 1)
    cf = axes[0].pcolormesh(QM.F_V, QM.Q_K, QM.n_ss, cmap="Set2", vmin=-0.5, vmax=n_max + 0.5,
                            shading="nearest")
    fig.colorbar(cf, ax=axes[0], ticks=range(n_max + 1), label="kararlı durum sayısı")
    axes[0].set_title("Çokluluk (0 = kararlı durum T tarama aralığı dışında)")
    unstable_any = QM.n_ss - QM.n_stable
    cf = axes[1].pcolormesh(QM.F_V, QM.Q_K, unstable_any, cmap="Reds",
                            vmin=0, vmax=max(1, unstable_any.max()), shading="nearest")
    fig.colorbar(cf, ax=axes[1], label="kararsız kararlı durum sayısı")
    axes[1].set_title("Kararlılık")
    cf = axes[2].contourf(QM.F_V, QM.Q_K, QM.cB_stable, levels=20, cmap="viridis")
    fig.colorbar(cf, ax=axes[2], label="cB [mol/L]")
    axes[2].set_title("cB (kararlı dal)")
    for ax in axes:
        ax.plot(nom.F_V, nom.Q_K, "kx", ms=9, mew=2)
        ax.set_xlabel("F/V [1/sa]")
        ax.set_ylabel("Q̇K [kJ/sa]")
    fig.suptitle("İkincil harita (F/V, Q̇K) — çokluluk ve kararlılık (× nominal)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def slice_data(p, T_scan, F_V_vals, Q_K_vals):
    pts = []
    for fv, qk in zip(F_V_vals, Q_K_vals):
        for xs in steady_states_for_inputs(fv, qk, p, T_scan):
            pts.append((fv, qk, xs[1], xs[4], is_stable(xs, np.array([fv, qk]), p)))
    return np.array(pts)


def plot_slices(s_fv, s_qk, nom, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col", constrained_layout=True)
    for col, (S, xcol, xlabel, xnom) in enumerate([
        (s_fv, 0, "F/V [1/sa]", nom.F_V),
        (s_qk, 1, "Q̇K [kJ/sa]", nom.Q_K),
    ]):
        for row, (ycol, ylabel) in enumerate([(2, "cB [mol/L]"), (3, "T [°C]")]):
            ax = axes[row, col]
            st = S[:, 4].astype(bool)
            ax.plot(S[st, xcol], S[st, ycol], "-", lw=1.8, label="kararlı")
            if (~st).any():
                ax.plot(S[~st, xcol], S[~st, ycol], "r.", ms=3, label="kararsız")
            ax.axvline(xnom, color="gray", ls="--", lw=1, label="nominal")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
        axes[1, col].set_xlabel(xlabel)
    axes[0, 0].set_title(f"Q̇K = {nom.Q_K} kJ/sa sabit")
    axes[0, 1].set_title(f"F/V = {nom.F_V} 1/sa sabit")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Kararlı durum kesitleri")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> int:
    cfg = load_config()
    p, nom, lim, ms = cfg.reactor, cfg.nominal, cfg.limits, cfg.steady_map
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    F_V_grid = np.linspace(lim.F_V_min, lim.F_V_max, ms.F_V_n)
    T_grid = np.linspace(ms.T_min, ms.T_max, ms.T_n)
    Q_K_grid = np.linspace(lim.Q_K_min, lim.Q_K_max, ms.Q_K_n)
    T_scan = np.linspace(ms.T_scan_min, ms.T_scan_max, ms.T_scan_n)
    u_nom = np.array([nom.F_V, nom.Q_K])
    x_nom = steady_state(u_nom, p, np.array([nom.cA_ss, nom.cB_ss, 1.0, 0.5, nom.T_ss, nom.TK_ss]))

    # --- Ana harita ---
    M = map_fv_T(F_V_grid, T_grid, p, lim)
    i_cb, i_e = M.argmax_cB(), M.argmin_energy()
    P_cb, P_e = M.point(i_cb), M.point(i_e)
    marks = {
        "nominal": (nom.F_V, x_nom[4], "kX"),
        f"maks. cB ({P_cb['cB']:.3f})": (P_cb["F_V"], P_cb["T"], "w*"),
        f"min. enerji ({P_e['energy']:.2f} kJ/mol)": (P_e["F_V"], P_e["T"], "gD"),
    }
    save_fv_T_csv(M, OUT_DIR / "fv_T_map.csv")
    plot_fv_T(M, lim, marks, OUT_DIR / "fv_T_map.png")
    plot_energy(M, lim, marks, OUT_DIR / "energy_map.png")

    # --- İkincil harita ---
    QM = map_fv_qk(F_V_grid, Q_K_grid, p, T_scan)
    save_fv_qk_csv(QM.rows, OUT_DIR / "fv_QK_map.csv")
    plot_fv_qk(QM, nom, OUT_DIR / "fv_QK_map.png")

    # --- Kesitler ---
    fv_fine = np.linspace(lim.F_V_min, lim.F_V_max, 400)
    qk_fine = np.linspace(lim.Q_K_min, lim.Q_K_max, 400)
    s_fv = slice_data(p, T_scan, fv_fine, np.full_like(fv_fine, nom.Q_K))
    s_qk = slice_data(p, T_scan, np.full_like(qk_fine, nom.F_V), qk_fine)
    plot_slices(s_fv, s_qk, nom, OUT_DIR / "slices.png")

    # --- Özet ---
    E_nom = abs(nom.Q_K) / (nom.F_V * p.VR * x_nom[1])
    print("=" * 78)
    print(f"Ana harita (F/V, T): {ms.F_V_n}×{ms.T_n} nokta, F/V {lim.F_V_min}–{lim.F_V_max} 1/sa, "
          f"T {ms.T_min}–{ms.T_max} °C")
    print(f"  Ulaşılabilir (Q̇K ∈ [{lim.Q_K_min:.0f}, {lim.Q_K_max:.0f}]): "
          f"{M.reachable.sum()}/{M.reachable.size} (%{100*M.reachable.mean():.1f})")
    print(f"  Kararsız nokta sayısı: {(~M.stable).sum()}")
    hdr = f"  {'':16s}{'F/V':>7s}{'T':>8s}{'cA':>8s}{'cB':>8s}{'TK':>8s}{'Q̇K':>9s}{'E':>8s}{'seç.':>7s}"
    print(hdr)
    def row(name, d):
        print(f"  {name:16s}{d['F_V']:7.2f}{d['T']:8.2f}{d['cA']:8.4f}{d['cB']:8.4f}"
              f"{d['TK']:8.2f}{d['Q_K']:9.1f}{d['energy']:8.3f}{d['selectivity']:7.3f}")
    row("nominal", dict(F_V=nom.F_V, T=x_nom[4], cA=x_nom[0], cB=x_nom[1], TK=x_nom[5],
                        Q_K=nom.Q_K, energy=E_nom, selectivity=x_nom[1] / (p.cA0 - x_nom[0])))
    row("maks. cB", P_cb)
    row("min. enerji", P_e)
    print("  (E = |Q̇K|/(F/V·VR·cB) kJ/mol B)")
    print("-" * 78)
    print(f"İkincil harita (F/V, Q̇K): {ms.F_V_n}×{ms.Q_K_n} nokta, T taraması "
          f"{ms.T_scan_min}–{ms.T_scan_max} °C")
    vals, cnts = np.unique(QM.n_ss, return_counts=True)
    print("  Kararlı durum sayısı dağılımı: " + ", ".join(f"{v} SS: {c}" for v, c in zip(vals, cnts)))
    if (QM.n_ss == 0).any():
        print(f"  (0 SS = kararlı durumun T'si {ms.T_scan_min}–{ms.T_scan_max} °C dışında; "
              f"F/V ≤ {QM.F_V[np.where(QM.n_ss == 0)[1]].max():.2f} ve yoğun soğutma bölgesi)")
    print(f"  Kararsız kararlı durum içeren nokta: {(QM.n_ss > QM.n_stable).sum()}")
    k = int(np.argmax(s_fv[:, 2]))
    print(f"  Kesit (Q̇K={nom.Q_K}): cB maks. = {s_fv[k, 2]:.4f} @ F/V = {s_fv[k, 0]:.2f} 1/sa, "
          f"T = {s_fv[k, 3]:.2f} °C  -> dcB/d(F/V) bu noktada işaret değiştirir")
    print("=" * 78)
    print(f"Çıktılar: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
