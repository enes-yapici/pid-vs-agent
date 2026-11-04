"""Nominal girdilerle açık çevrim deneyleri.

Deney 1 (ana):   kararlı durumdan +%5 sapmalı başlangıç -> nominal kararlı duruma dönüş doğrulanır.
Deney 2 (uzak):  cA=cA0, cB=cC=cD=0, T=TK=T0 başlangıcı -> hangi kararlı duruma gittiği raporlanır.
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
    INPUT_NAMES, STATE_NAMES, SimResult, find_all_steady_states, is_stable,
    load_config, simulate, steady_state,
)

OUT_DIR = ROOT / "results" / "open_loop"
UNITS = {"cA": "mol/L", "cB": "mol/L", "cC": "mol/L", "cD": "mol/L", "T": "°C", "TK": "°C"}


def save_csv(res: SimResult, path: Path) -> None:
    data = np.column_stack([res.t, res.x, res.u])
    header = ",".join(("t_h",) + STATE_NAMES + INPUT_NAMES)
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.8g")


def plot(res: SimResult, x_ss: np.ndarray, title: str, path: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True)
    t_min = res.t * 60.0
    for i, (ax, name) in enumerate(zip(axes.flat, STATE_NAMES)):
        ax.plot(t_min, res.x[:, i], lw=1.8, label="simülasyon")
        ax.axhline(x_ss[i], ls="--", lw=1, color="gray", label="kararlı durum")
        ax.set_ylabel(f"{name} [{UNITS[name]}]")
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("t [dk]")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt_state(x: np.ndarray) -> str:
    return "  ".join(f"{n}={v:8.4f}" for n, v in zip(STATE_NAMES, x))


def main() -> int:
    cfg = load_config()
    p, nom, s = cfg.reactor, cfg.nominal, cfg.sim
    u_nom = np.array([nom.F_V, nom.Q_K])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Analitik kararlı durum(lar) ---
    guess = np.array([nom.cA_ss, nom.cB_ss, 1.0, 0.5, nom.T_ss, nom.TK_ss])
    x_ss = steady_state(u_nom, p, guess)
    all_ss = find_all_steady_states(u_nom, p)

    print("=" * 78)
    print(f"Nominal girdiler: F/V = {nom.F_V} 1/sa, Q_K = {nom.Q_K} kJ/sa, T0 = {p.T0} °C")
    print(f"Nominal kararlı durum (fsolve): {fmt_state(x_ss)}")
    print(f"Bulunan tüm kararlı durumlar ({len(all_ss)}):")
    for k, xs in enumerate(all_ss, 1):
        tag = "kararlı" if is_stable(xs, u_nom, p) else "KARARSIZ"
        print(f"  SS{k} [{tag:8s}] {fmt_state(xs)}")

    # --- Deney 1: +%5 sapma ---
    x0_main = x_ss * (1.0 + s.initial_deviation)
    res_main = simulate(x0_main, u_nom, p, s)
    save_csv(res_main, OUT_DIR / "open_loop_nominal.csv")
    plot(res_main, x_ss, f"Açık çevrim — nominal girdi, +%{s.initial_deviation*100:.0f} sapmalı başlangıç",
         OUT_DIR / "open_loop_nominal.png")

    # --- Deney 2: uzak başlangıç ---
    x0_far = np.array([p.cA0, 0.0, 0.0, 0.0, p.T0, p.T0])
    res_far = simulate(x0_far, u_nom, p, s)
    save_csv(res_far, OUT_DIR / "open_loop_far_start.csv")
    plot(res_far, x_ss, "Açık çevrim — nominal girdi, uzak başlangıç (cA=cA0, T=TK=T0)",
         OUT_DIR / "open_loop_far_start.png")

    # --- Doğrulama ---
    tol = s.tolerance
    xf = res_main.x[-1]
    checks = [
        ("cA (sim) ≈ literatür", xf[0], nom.cA_ss, tol),
        ("cB (sim) ≈ literatür", xf[1], nom.cB_ss, tol),
        ("T  (sim) ≈ literatür", xf[4], nom.T_ss, 0.1),
        ("TK (sim) ≈ literatür", xf[5], nom.TK_ss, 0.1),
    ]
    print("-" * 78)
    print("Deney 1 — +%5 sapmalı başlangıç")
    print(f"  x0      : {fmt_state(x0_main)}")
    print(f"  x(t_end): {fmt_state(xf)}")
    print(f"  |x(t_end) - x_ss|_max = {np.max(np.abs(xf - x_ss)):.2e}")
    ok_all = True
    for label, val, ref, tl in checks:
        ok = abs(val - ref) < tl
        ok_all &= ok
        print(f"  [{'OK ' if ok else 'HATA'}] {label}: {val:.4f} vs {ref} (±{tl})")

    print("-" * 78)
    print("Deney 2 — uzak başlangıç")
    xf_far = res_far.x[-1]
    print(f"  x0      : {fmt_state(x0_far)}")
    print(f"  x(t_end): {fmt_state(xf_far)}")
    dists = [np.max(np.abs(xf_far - xs)) for xs in all_ss]
    k = int(np.argmin(dists))
    same = np.allclose(all_ss[k], x_ss, atol=1e-4)
    print(f"  -> SS{k+1}'e yakınsadı (maks. fark {dists[k]:.2e})"
          f"{' = nominal kararlı durum' if same else ' (nominalden FARKLI)'}")
    print("=" * 78)
    print(f"Çıktılar: {OUT_DIR}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
