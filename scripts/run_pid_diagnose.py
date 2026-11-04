"""Aşama 2 — bozucu kanal tanısı: başarısızlıklar hangi kanaldan geliyor? (yalnızca eğitim tohumları)

Her bozucu kanalı tek başına (ve sınıflar topluca) tüm çalışma noktalarında koşulur. Normal satırlar normal
ölçütle (maks.|e| ≤ 1 °C ve doyum ≤ %1), arıza satırları arıza ölçütüyle (maks.|e| ≤ 5 °C) değerlendirilir;
arıza satırları olay türüne göre ayrılır (her tür, o türü çeken eğitim tohumlarından oluşur). Aynı tohum her kanalda
aynı gerçekleşmeyi verir (bkz. disturbances.py), bu yüzden satırlar doğrudan karşılaştırılabilir.
Referans kontrolcü: nominal FOPDT tasarım modelinden SIMC-PI, τc = θ_eff (SIMC varsayılanı) — minimax ayarından
bağımsızdır. Ölçüm gürültüsü (σ) her satırda açıktır.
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
from cstr.disturbances import CLASSES  # noqa: E402
from cstr.identification import FOPDT, effective_theta, simc_pid  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.scenario import P_nom, effective_margin, operating_points, profiles, scenario_energy  # noqa: E402

OUT_DIR = ROOT / "results" / "pid" / "diagnosis"
S = 3600.0

CASES = [   # (etiket, kanallar, sınıf ölçütü)
    ("yalnız gürültü", (), "normal"),
    ("T0 OU", ("T0_ou",), "normal"),
    ("T0 basamak", ("T0_step",), "normal"),
    ("T0 OU+basamak", ("T0_ou", "T0_step"), "normal"),
    ("cA0 OU+basamak", ("cA0_ou", "cA0_step"), "normal"),
    ("κ normal", ("kappa_normal",), "normal"),
    ("NORMAL sınıf", CLASSES["normal"], "normal"),
    ("ARIZA: soğutma kaybı", CLASSES["fault"], "fault:cooling_loss"),
    ("ARIZA: ön ısıtıcı", CLASSES["fault"], "fault:preheater"),
]


def main() -> int:
    cfg = load_config()
    p, ctl, lim, sf, ds = cfg.reactor, cfg.control, cfg.limits, cfg.safety, cfg.disturbances
    dm = json.loads((ROOT / "results" / "pid" / "design_model.json").read_text())
    fo = FOPDT(**dm["FOPDT"])
    th = effective_theta(fo, ctl.Ts)
    pid = simc_pid(fo, th, ctl.Ts, ctl.deriv_N)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    seeds = cfg.seeds.train
    pts = operating_points(cfg)
    em, Pn = scenario_energy(cfg), P_nom(cfg)

    rows, env = [], []
    all_profs = {}
    for label, chans, crit in CASES:
        key = (chans, crit.split(":")[0])
        if key not in all_profs:
            all_profs[key] = profiles(cfg, seeds, channels=chans)
        profs = all_profs[key]
        cls = crit.split(":")[0]
        if ":" in crit:
            profs = [pr for pr in profs if pr.fault.get("type") == crit.split(":")[1]]
        if not profs:
            continue
        T0o = np.concatenate([pr.T0 - p.T0 for pr in profs])
        cAo = np.concatenate([pr.cA0 / p.cA0 - 1 for pr in profs])
        kap = np.concatenate([pr.kappa for pr in profs])
        env.append(dict(case=label, n_seeds=len(profs), T0_min=T0o.min(), T0_max=T0o.max(), cA0_min=cAo.min(), cA0_max=cAo.max(),
                        kappa_min=kap.min(), kappa_lt1_frac=float((kap < 1).mean())))
        for op in pts:
            sim = run_pid(op, pid, profs, p, lim, ctl.dt_int)
            M = run_metrics(sim, p, em, Pn, sf, cls)
            e_thr = sf.fault_max_abs_err if cls == "fault" else sf.max_abs_err
            f_e = np.array([m["max_abs_err"] > e_thr for m in M])
            f_s = np.array([m["sat_total_frac"] > sf.max_sat_frac for m in M]) if cls != "fault" \
                else np.zeros(len(M), bool)
            rows.append(dict(
                case=label, criterion=cls, n_seeds=len(profs), point=op.name, eff_margin=effective_margin(op),
                success_rate=float(np.mean([m["success"] for m in M])),
                fail_err_only=int((f_e & ~f_s).sum()), fail_sat_only=int((~f_e & f_s).sum()),
                fail_both=int((f_e & f_s).sum()),
                sat_hi_mean=float(np.mean([m["sat_hi_frac"] for m in M])),
                sat_lo_mean=float(np.mean([m["sat_lo_frac"] for m in M])),
                sat_hi_max=float(np.max([m["sat_hi_frac"] for m in M])),
                sat_lo_max=float(np.max([m["sat_lo_frac"] for m in M])),
                max_err_mean=float(np.mean([m["max_abs_err"] for m in M])),
                max_err_max=float(np.max([m["max_abs_err"] for m in M])),
                v_min_rel=float((sim.v - op.Q_K0).min()), v_max_rel=float((sim.v - op.Q_K0).max()),
            ))

    for name, data in (("diagnosis.csv", rows), ("disturbance_envelope.csv", env)):
        with open(OUT_DIR / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    # --- Isı haritaları ---
    cases = [c for c, _, _ in CASES if any(r["case"] == c for r in rows)]
    names = [op.name for op in pts]
    grid = lambda key: np.array([[next(r[key] for r in rows if r["case"] == c and r["point"] == n)  # noqa: E731
                                  for n in names] for c in cases])
    panels = [("success_rate", "Başarı oranı", "RdYlGn", 0, 1, "{:.0%}"),
              ("sat_hi_mean", "Üst sınır doyum (ort.)", "Reds", 0, 0.1, "{:.1%}"),
              ("sat_lo_mean", "Alt sınır doyum (ort.)", "Blues", 0, 0.1, "{:.1%}"),
              ("max_err_max", "maks.|e| (tohumlar arası maks.) [°C]", "Purples", 0, 3, "{:.2f}")]
    fig, axes = plt.subplots(1, 4, figsize=(24, 6.5), constrained_layout=True)
    xl = [f"{n}\n({effective_margin(op):.0f})" for n, op in zip(names, pts)]
    for ax, (key, title, cmap, vmin, vmax, fmt) in zip(axes, panels):
        Z = grid(key)
        im = ax.imshow(Z, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(names)), xl, fontsize=7)
        ax.set_yticks(range(len(cases)), cases, fontsize=8)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"Kanal tanısı — SIMC-PI τc=θ (Kc={pid.Kc:.0f}, Ti={pid.Ti*S:.0f} s), eğitim tohumları "
                 f"{seeds[0]}–{seeds[-1]}; sütun altı: −Q̇K0 [kJ/sa]; normal: maks.|e| ≤ {sf.max_abs_err} °C ve "
                 f"doyum ≤ %{sf.max_sat_frac*100:g}; arıza: maks.|e| ≤ {sf.fault_max_abs_err} °C")
    fig.savefig(OUT_DIR / "diagnosis.png", dpi=140)
    plt.close(fig)

    # --- Özet ---
    W = 22 + 11 * len(names)
    print("=" * W)
    print(f"Referans PI: SIMC τc = θ_eff = {th*S:.1f} s -> Kc = {pid.Kc:.0f} (kJ/sa)/°C, Ti = {pid.Ti*S:.0f} s;  "
          f"eğitim tohumları {list(seeds)}")
    print("Bozucu zarfı (eğitim tohumları, 4 sa):")
    for e in env:
        print(f"  {e['case']:>20s} (n={e['n_seeds']:2d}): T0 {e['T0_min']:+.2f}…{e['T0_max']:+.2f} °C,  cA0 {100*e['cA0_min']:+.1f}…"
              f"{100*e['cA0_max']:+.1f} %,  κ_min {e['kappa_min']:.2f} (κ<1 süresi %{100*e['kappa_lt1_frac']:.0f})")
    for key, title, fmt in [("success_rate", "BAŞARI ORANI", "{:>11.0%}"),
                            ("sat_hi_mean", "ÜST SINIR DOYUM (ort.)", "{:>11.2%}"),
                            ("sat_lo_mean", "ALT SINIR DOYUM (ort.)", "{:>11.2%}"),
                            ("max_err_max", "maks.|e| (tohumlar arası maks.) [°C]", "{:>11.2f}")]:
        print("-" * W)
        print(title)
        print(f"{'':>22s}" + "".join(f"{n:>11s}" for n in names))
        print(f"{'(−Q̇K0)':>22s}" + "".join(f"{effective_margin(op):>11.0f}" for op in pts))
        for c in cases:
            print(f"{c:>22s}" + "".join(fmt.format(next(r[key] for r in rows if r['case'] == c and r['point'] == n))
                                        for n in names))
    print("-" * W)
    print("BAŞARISIZLIK NEDENİ (yalnız maks.|e| / yalnız doyum / ikisi; arıza satırlarında doyum ölçüt değil)")
    print(f"{'':>22s}" + "".join(f"{n:>11s}" for n in names))
    for c in cases:
        cells = []
        for n in names:
            r = next(r for r in rows if r["case"] == c and r["point"] == n)
            cells.append(f"{r['fail_err_only']}/{r['fail_sat_only']}/{r['fail_both']}")
        print(f"{c:>22s}" + "".join(f"{x:>11s}" for x in cells))
    print("=" * W)
    print(f"Çıktılar: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
