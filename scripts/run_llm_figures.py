"""Aşama 3b — final kıyas grafikleri (LLM çağrısı YOK; yalnız mevcut sonuçlardan).

Kullanım:  python scripts/run_llm_figures.py
Girdi : results/supervisor/llm_final/runs.csv (LLM koşuları). Sabit PID ve kural deterministik olduğu için aynı
        final tohumlarında yeniden hesaplanır (run_llm_final.py raporuyla aynı yol).
Çıktı : results/supervisor/llm_final/figures/
          energy_diff.png      sabit PID'e göre ΔE, %95 bootstrap GA (normal, soğutma kaybı, ön ısıtıcı)
          fault_sat_err.png    arıza sınıfı: koşu başına üst doyum ve maks.|e| (noktalar + ortalama)
          preheater_tradeoff.png  ön ısıtıcı arızası: E ile üst doyum arasındaki takas (koşu başına)
          final_table.csv      grafiklerdeki sayıların tablo görünümü
Renk (her grafikte aynı): sabit PID gri (referans), kural mavi, LLM turuncu; ayrıca işaret şekli farklı.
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
from cstr.metrics import run_metrics  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.stats import paired_bootstrap  # noqa: E402
from cstr.supervisor import RuleSupervisor, build, run_supervised  # noqa: E402

FIN = ROOT / "results" / "supervisor" / "llm_final"
OUT = FIN / "figures"
CTRL = [("none", "Sabit PID", "#8c8c8c", "s"), ("rule", "Kural", "#257de0", "o"), ("llm", "LLM ajanı", "#f47230", "D")]
COL = {k: c for k, _, c, _ in CTRL}
LBL = {k: l for k, l, _, _ in CTRL}
MRK = {k: m for k, _, _, m in CTRL}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight"})


def load():
    cfg = load_config()
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    op = nominal_point(cfg)
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    rows = list(csv.DictReader(open(FIN / "runs.csv")))
    data = {}
    for cls in ("normal", "fault"):
        llm = {int(r["seed"]): r for r in rows if r["cls"] == cls}
        seeds = sorted(llm)
        profs = profiles(cfg, seeds, cls)
        base = {}
        for name, sup in (("none", None), ("rule", RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"]))):
            sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls)
            base[name] = {m["seed"]: m for m in run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls)}
        for s in seeds:
            for k in ("none", "rule"):
                m = base[k][s]
                data[(cls, k, s)] = dict(E=m["E"], sat_hi=m["sat_hi_frac"], max_e=m["max_abs_err"],
                                         success=bool(m["success"]), ft=m["fault_type"])
            r = llm[s]
            data[(cls, "llm", s)] = dict(E=float(r["E"]), sat_hi=float(r["sat_hi_frac"]),
                                         max_e=float(r["max_abs_err"]), success=r["success"] == "True",
                                         ft=base["none"][s]["fault_type"])
    return data


def seeds_of(data, cls, ft=None):
    ss = sorted({s for (c, k, s) in data if c == cls and k == "none"})
    return [s for s in ss if ft is None or data[(cls, "none", s)]["ft"] == ft]


GROUPS = [("normal", None, "Normal işletme"), ("fault", "cooling_loss", "Arıza: soğutma kaybı"),
          ("fault", "preheater", "Arıza: ön ısıtıcı")]


def fig_energy(data, table):
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ys = np.arange(len(GROUPS))[::-1] * 1.0
    off = {"rule": 0.14, "llm": -0.14}
    for (cls, ft, title), y in zip(GROUPS, ys):
        ss = seeds_of(data, cls, ft)
        for k in ("rule", "llm"):
            d = [data[(cls, k, s)]["E"] - data[(cls, "none", s)]["E"] for s in ss]
            m, lo, hi = paired_bootstrap(d)
            yy = y + off[k]
            ax.plot([lo, hi], [yy, yy], color=COL[k], lw=2, solid_capstyle="round")
            ax.plot(m, yy, MRK[k], color=COL[k], ms=8, mec="white", mew=1.5)
            ax.text(hi + 0.08, yy, f"{m:+.2f}  [{lo:+.2f}; {hi:+.2f}]", va="center", fontsize=8.5, color=INK2)
            table.append(dict(figure="energy_diff", group=title, controller=LBL[k], n=len(ss), dE_mean=round(m, 3),
                              ci_lo=round(lo, 3), ci_hi=round(hi, 3)))
    ax.axvline(0, color=INK, lw=1)
    ax.text(0.02, ys[0] + 0.5, "sabit PID (= 0)", fontsize=8.5, color=INK2, va="bottom")
    ax.set_yticks(ys, [f"{t}\n(n = {len(seeds_of(data, c, f))})" for c, f, t in GROUPS])
    ax.set_xlabel("ΔE, sabit PID'e göre [kJ/mol B]   (← daha az enerji)")
    ax.set_xlim(-3.0, 3.2)
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.75)
    ax.grid(axis="y", visible=False)
    h = [plt.Line2D([], [], marker=MRK[k], color=COL[k], lw=2, ms=7, label=LBL[k]) for k in ("rule", "llm")]
    ax.legend(handles=h, loc="lower left", ncols=2, fontsize=9)
    ax.set_title("Enerji: sabit PID'e göre fark, eşleştirilmiş, %95 bootstrap GA\nfinal_test 4000–4029",
                 fontsize=10.5, loc="left", color=INK)
    fig.savefig(OUT / "energy_diff.png")
    plt.close(fig)


def _strip(ax, data, cls, ft, key, scale, table, metric):
    ss = seeds_of(data, cls, ft)
    rng = np.random.default_rng(0)
    for i, (k, lbl, c, mk) in enumerate(CTRL):
        v = np.array([data[(cls, k, s)][key] for s in ss]) * scale
        x = i + rng.uniform(-0.17, 0.17, len(v))
        ax.scatter(x, v, s=22, color=c, marker=mk, alpha=0.55, edgecolors="white", linewidths=0.6, zorder=2)
        ax.plot([i - 0.28, i + 0.28], [v.mean(), v.mean()], color=INK, lw=2, zorder=3, solid_capstyle="round")
        ax.text(i + 0.31, v.mean(), f"{v.mean():.2f}", va="center", fontsize=8.5, color=INK)
        table.append(dict(figure=metric, group=ft, controller=lbl, n=len(ss), mean=round(float(v.mean()), 4),
                          max=round(float(v.max()), 4)))
    ax.set_xticks(range(len(CTRL)), [l for _, l, _, _ in CTRL])
    ax.set_xlim(-0.5, len(CTRL) - 0.2)
    ax.grid(axis="x", visible=False)


def fig_fault(data, table):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), sharex=True)
    fts = [("preheater", "Ön ısıtıcı arızası"), ("cooling_loss", "Soğutma kaybı")]
    for j, (ft, t) in enumerate(fts):
        n = len(seeds_of(data, "fault", ft))
        a0, a1 = axes[0, j], axes[1, j]
        _strip(a0, data, "fault", ft, "sat_hi", 100, table, "sat_hi_pct")
        a0.set_title(f"{t} (n = {n})", fontsize=10.5, loc="left", color=INK)
        _strip(a1, data, "fault", ft, "max_e", 1, table, "max_abs_err")
    axes[0, 0].set_ylabel("Üst doyum [koşu süresinin %'si]\n(Q̇K = 0, PID ısıtamıyor)")
    axes[1, 0].set_ylabel("maks.|T − T_sp| [°C]")
    for a in axes[0]:
        a.set_ylim(bottom=-0.5)
    for a in axes[1]:
        a.set_ylim(bottom=0)
    fig.suptitle("Arıza sınıfı: koşu başına doyum ve en büyük sapma (nokta = bir koşu, çizgi = ortalama)\n"
                 "final_test 4000–4029; arıza başarı ölçütü maks.|e| ≤ 5 °C — üç denetleyici de 30/30",
                 fontsize=10.5, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fault_sat_err.png")
    plt.close(fig)


LABEL_AT = {"none": (25.0, 51.2), "rule": (7.0, 46.7), "llm": (7.0, 52.0)}   # boş bölgeler (veri koordinatı)


def fig_tradeoff(data, table):
    ss = seeds_of(data, "fault", "preheater")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for k, lbl, c, mk in CTRL:
        x = np.array([data[("fault", k, s)]["sat_hi"] for s in ss]) * 100
        y = np.array([data[("fault", k, s)]["E"] for s in ss])
        ax.scatter(x, y, s=34, color=c, marker=mk, alpha=0.75, edgecolors="white", linewidths=0.8, label=lbl, zorder=2)
        ax.scatter(x.mean(), y.mean(), s=150, color=c, marker=mk, edgecolors=INK, linewidths=1.4, zorder=3)
        ax.annotate(f"{lbl}\nort. doyum %{x.mean():.1f}, E {y.mean():.2f}", (x.mean(), y.mean()),
                    xytext=LABEL_AT[k], textcoords="data", fontsize=8.5, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=8))
        table.append(dict(figure="preheater_tradeoff", group="preheater", controller=lbl, n=len(ss),
                          sat_hi_pct_mean=round(float(x.mean()), 3), E_mean=round(float(y.mean()), 3)))
    ax.set_xlabel("Üst doyum [koşu süresinin %'si]   (← daha güvenli)")
    ax.set_ylabel("E [kJ/mol B]   (↓ daha az enerji)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"Ön ısıtıcı arızası: enerji ile güvenlik marjı arasındaki takas (n = {len(ss)})\n"
                 "küçük işaret = bir koşu, büyük işaret = ortalama", fontsize=10.5, loc="left", color=INK)
    fig.savefig(OUT / "preheater_tradeoff.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    table = []
    fig_energy(data, table)
    fig_fault(data, table)
    fig_tradeoff(data, table)
    keys = sorted({k for r in table for k in r}, key=lambda k: ["figure", "group", "controller", "n"].index(k)
                  if k in ("figure", "group", "controller", "n") else 9)
    with open(OUT / "final_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    print(f"Grafikler: {OUT}")
    for r in table:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
