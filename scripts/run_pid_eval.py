"""Aşama 2c — tek PID'in TEST tohumlarıyla değerlendirilmesi ve güvenli payın belirlenmesi.

PID: results/pid/pid_params.json (eğitim tohumlarıyla seçildi, burada değiştirilmez).
Noktalar: nominal + Aşama 1d optimumları (ε = scenario_epsilon) pay ∈ eval_margins + extra_eval_margins.
Sınıflar:
  normal : başarı = maks.|e| ≤ max_abs_err VE (üst + alt) doyum ≤ max_sat_frac
           güvenli pay = test başarı oranı ≥ min_success_rate
  fault  : başarı = maks.|e| ≤ fault_max_abs_err; olay türüne göre ayrı raporlanır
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
from cstr.disturbances import FAULT_TYPES  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, effective_margin, operating_points, profiles, scenario_energy  # noqa: E402

PID_DIR = ROOT / "results" / "pid"
OUT_DIR = PID_DIR / "eval"
S = 3600.0
FT_LABEL = {"cooling_loss": "soğutma kaybı", "preheater": "ön ısıtıcı"}


def summarize(M, sf, cls):
    e_thr = sf.fault_max_abs_err if cls == "fault" else sf.max_abs_err
    f_e = np.array([m["max_abs_err"] > e_thr for m in M])
    f_s = np.array([m["sat_total_frac"] > sf.max_sat_frac for m in M]) if cls != "fault" else np.zeros(len(M), bool)
    g = lambda k: np.array([m[k] for m in M])  # noqa: E731
    return dict(n=len(M), success_rate=float(np.mean(g("success"))),
                fail_err_only=int((f_e & ~f_s).sum()), fail_sat_only=int((~f_e & f_s).sum()),
                fail_both=int((f_e & f_s).sum()),
                sat_hi_mean=float(g("sat_hi_frac").mean()), sat_lo_mean=float(g("sat_lo_frac").mean()),
                max_err_mean=float(g("max_abs_err").mean()), max_err_max=float(g("max_abs_err").max()),
                mean_abs_err=float(g("mean_abs_err").mean()),
                E_mean=float(g("E").mean()), E_std=float(g("E").std(ddof=1)) if len(M) > 1 else 0.0,
                E_jacket_mean=float(g("E_jacket").mean()), E_pre_mean=float(g("E_pre").mean()),
                P_mean=float(g("P_mean").mean()), P_below_nom_frac=float(g("P_below_nom_frac").mean()),
                yield_B=float(g("yield_B").mean()), conversion=float(g("conversion").mean()))


def main() -> int:
    cfg = load_config()
    p, ctl, lim, sf = cfg.reactor, cfg.control, cfg.limits, cfg.safety
    pp_path = PID_DIR / "pid_params.json"
    if not pp_path.exists():
        print(f"Önce scripts/run_pid_tune.py çalıştırılmalı ({pp_path} yok)")
        return 2
    pid = PIDParams.from_json(pp_path)
    meta = json.loads(pp_path.read_text())
    test = cfg.seeds.test
    assert not set(test) & set(cfg.seeds.train), "test ve eğitim tohumları kesişmemeli"
    assert not set(test) & set(cfg.identification.seeds)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pts = operating_points(cfg, include_extra=True)
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    prof = {cls: profiles(cfg, test, cls) for cls in ("normal", "fault")}

    runs, summ, example = [], [], {}
    for op in pts:
        for cls in ("normal", "fault"):
            sim = run_pid(op, pid, prof[cls], p, lim, ctl.dt_int)
            M = run_metrics(sim, p, em, Pn, sf, cls)
            runs += M
            groups = [("tümü", M)] if cls == "normal" else \
                [("tümü", M)] + [(ft, [m for m in M if m["fault_type"] == ft]) for ft in FAULT_TYPES]
            for gname, GM in groups:
                if GM:
                    summ.append(dict(point=op.name, margin=op.margin, eff_margin=effective_margin(op), F_V=op.F_V,
                                     T_sp=op.T_sp, cls=cls, group=gname, **summarize(GM, sf, cls)))
            if op.name in ("nominal",) or cls == "normal":
                example[(op.name, cls)] = sim

    for name, data in (("runs.csv", runs), ("summary.csv", summ)):
        with open(OUT_DIR / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    get = lambda pt, cls, grp="tümü": next(s for s in summ if s["point"] == pt and s["cls"] == cls  # noqa: E731
                                          and s["group"] == grp)
    names = [op.name for op in pts]
    effm = [effective_margin(op) for op in pts]
    safe = [op.name for op in pts if get(op.name, "normal")["success_rate"] >= sf.min_success_rate]

    # --- Grafikler ---
    order = np.argsort(effm)
    xm = np.array(effm)[order]
    nm = [names[i] for i in order]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(xm, [get(n, "normal")["success_rate"] for n in nm], "o-", lw=2, label="normal")
    for ft, mk in zip(FAULT_TYPES, ("s--", "^--")):
        ax.plot(xm, [get(n, "fault", ft)["success_rate"] for n in nm], mk, label=f"arıza: {FT_LABEL[ft]}")
    ax.axhline(sf.min_success_rate, color="k", ls=":", lw=1, label=f"güvenli eşik %{sf.min_success_rate*100:g}")
    ax.set_xlabel("−Q̇K0 (kararlı durumda üst sınıra uzaklık) [kJ/sa]")
    ax.set_ylabel("başarı oranı (test)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Başarı oranı vs pay")
    for x, n in zip(xm, nm):
        ax.annotate(n.replace("pay_", ""), (x, get(n, "normal")["success_rate"]), textcoords="offset points",
                    xytext=(0, 6), fontsize=7, ha="center")

    ax = axes[0, 1]
    w_ = 70
    fe = [get(n, "normal")["fail_err_only"] for n in nm]
    fs = [get(n, "normal")["fail_sat_only"] for n in nm]
    fb = [get(n, "normal")["fail_both"] for n in nm]
    ax.bar(xm, fs, w_, label="yalnız doyum", color="#e67e22")
    ax.bar(xm, fe, w_, bottom=fs, label="yalnız maks.|e|", color="#8e44ad")
    ax.bar(xm, fb, w_, bottom=np.add(fs, fe), label="ikisi", color="#c0392b")
    ax.set_xlabel("−Q̇K0 [kJ/sa]")
    ax.set_ylabel(f"başarısız koşu sayısı (/{len(test)})")
    ax.set_title("Normal sınıf — başarısızlık nedeni")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    ax.plot(xm, [100 * get(n, "normal")["sat_hi_mean"] for n in nm], "o-", color="tab:red", label="üst (normal)")
    ax.plot(xm, [100 * get(n, "normal")["sat_lo_mean"] for n in nm], "o-", color="tab:blue", label="alt (normal)")
    for ft, mk in zip(FAULT_TYPES, ("s--", "^--")):
        ax.plot(xm, [100 * get(n, "fault", ft)["sat_hi_mean"] for n in nm], mk, color="tab:red", alpha=0.5,
                label=f"üst (arıza: {FT_LABEL[ft]})")
        ax.plot(xm, [100 * get(n, "fault", ft)["sat_lo_mean"] for n in nm], mk, color="tab:blue", alpha=0.5,
                label=f"alt (arıza: {FT_LABEL[ft]})")
    ax.axhline(100 * sf.max_sat_frac, color="k", ls=":", lw=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("−Q̇K0 [kJ/sa]")
    ax.set_ylabel("ortalama doyum süresi [%]")
    ax.set_title("Q̇K doyumu (üst ve alt ayrı)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1, 1]
    Em = [get(n, "normal")["E_mean"] for n in nm]
    Es = [get(n, "normal")["E_std"] for n in nm]
    ax.errorbar(xm, Em, yerr=Es, fmt="o-", capsize=3, label="normal (ort. ± std)")
    ax.plot(xm, [get(n, "fault")["E_mean"] for n in nm], "s--", label="arıza (ort.)")
    for x, n in zip(xm, nm):
        if n in safe:
            ax.plot(x, get(n, "normal")["E_mean"], "*", color="gold", mec="k", ms=15, zorder=5)
    ax.set_xlabel("−Q̇K0 [kJ/sa]")
    ax.set_ylabel(f"E [kJ/mol B]  (ε = {ctl.scenario_epsilon:g})")
    ax.set_title("Ortalama enerji (★ = güvenli)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle(f"PID değerlendirmesi — SIMC-{meta['family']} τc/θ = {meta['tc_over_theta']:g} "
                 f"(Kc = {pid.Kc:.0f}, Ti = {pid.Ti*S:.0f} s); test tohumları {test[0]}–{test[-1]} (n = {len(test)})")
    fig.savefig(OUT_DIR / "eval_summary.png", dpi=140)
    plt.close(fig)

    # örnek zaman serileri (ilk test tohumu)
    show = ["nominal"] + ([safe[0]] if safe and safe[0] != "nominal" else []) + ["pay_500"]
    show = list(dict.fromkeys(n for n in show if n in names))
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, constrained_layout=True)
    for n in show:
        sim = example[(n, "normal")]
        tm = sim.t * 60
        axes[0].plot(tm, sim.x[0, :, 4] - sim.op.T_sp, lw=1, label=n)
        axes[1].step(tm[:-1], sim.u[0], where="post", lw=1, label=n)
    sim = example[(show[0], "normal")]
    axes[0].axhspan(-sf.max_abs_err, sf.max_abs_err, color="green", alpha=0.08)
    axes[0].set_ylabel("T − T_sp [°C]")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].plot(sim.t[:-1] * 60, sim.u_lo[0], "k:", lw=0.8, label="alt sınır κ·Q̇K_min")
    axes[1].set_ylim(min(-4000, sim.u.min() * 1.1), 300)
    axes[1].set_ylabel("Q̇K [kJ/sa]")
    axes[2].plot(sim.t[:-1] * 60, sim.T0[0] - p.T0, label="T0 − T0_nom [°C]")
    axes[2].plot(sim.t[:-1] * 60, 100 * (sim.cA0[0] / p.cA0 - 1), label="cA0 sapması [%]")
    axes[2].plot(sim.t[:-1] * 60, 10 * (sim.kappa[0] - 1), label="10·(κ − 1)")
    axes[2].set_xlabel("t [dk]")
    for ax in axes:
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Örnek koşu — normal sınıf, test tohumu {test[0]}")
    fig.savefig(OUT_DIR / "example_timeseries.png", dpi=140)
    plt.close(fig)

    # --- Özet ---
    W = 128
    print("=" * W)
    print(f"PID: SIMC-{meta['family']}, τc/θ = {meta['tc_over_theta']:g}, Kc = {pid.Kc:.1f} (kJ/sa)/°C, "
          f"Ti = {pid.Ti*S:.1f} s (eğitimde seçildi: {meta['selection']})")
    print(f"Test tohumları: {test[0]}–{test[-1]} (n = {len(test)});  ε = {ctl.scenario_epsilon:g};  "
          f"normal başarı: maks.|e| ≤ {sf.max_abs_err} °C ve doyum ≤ %{sf.max_sat_frac*100:g};  "
          f"arıza başarı: maks.|e| ≤ {sf.fault_max_abs_err} °C")
    print("-" * W)
    print("NORMAL SINIF")
    print(f"{'nokta':>10s}{'−Q̇K0':>7s}{'F/V':>7s}{'T_sp':>8s}{'başarı':>8s}{'neden e/d/2':>12s}{'üst doy.':>9s}"
          f"{'alt doy.':>9s}{'maks|e|':>8s}{'(maks)':>7s}{'E ort':>8s}{'±std':>6s}{'P ort':>7s}{'P<Pnom':>7s}"
          f"{'verim':>7s}{'dönüşüm':>8s}")
    for i in order:
        n = names[i]
        s = get(n, "normal")
        flag = " ★ güvenli" if n in safe else ""
        print(f"{n:>10s}{effm[i]:7.0f}{pts[i].F_V:7.2f}{pts[i].T_sp:8.2f}{s['success_rate']:8.0%}"
              f"{s['fail_err_only']:>5d}/{s['fail_sat_only']:d}/{s['fail_both']:d}".ljust(0)
              + f"{100*s['sat_hi_mean']:8.2f}%{100*s['sat_lo_mean']:8.2f}%{s['max_err_mean']:8.2f}{s['max_err_max']:7.2f}"
              f"{s['E_mean']:8.2f}{s['E_std']:6.2f}{s['P_mean']:7.1f}{100*s['P_below_nom_frac']:6.1f}%"
              f"{s['yield_B']:7.4f}{s['conversion']:8.4f}{flag}")
    print("  neden e/d/2 = başarısız koşu sayısı: yalnız maks.|e| / yalnız doyum / ikisi")
    print("-" * W)
    print("ARIZA SINIFI (başarı = maks.|e| ≤ %g °C; doyum yalnızca rapor)" % sf.fault_max_abs_err)
    print(f"{'nokta':>10s}{'−Q̇K0':>7s}" + "".join(
        f"{FT_LABEL[ft] + ' (n)':>18s}{'başarı':>8s}{'maks|e|':>8s}{'üst':>7s}{'alt':>7s}" for ft in FAULT_TYPES)
        + f"{'E ort':>8s}")
    for i in order:
        n = names[i]
        cells = ""
        for ft in FAULT_TYPES:
            s = get(n, "fault", ft)
            cells += (f"{s['n']:>18d}{s['success_rate']:8.0%}{s['max_err_max']:8.2f}"
                      f"{100*s['sat_hi_mean']:6.1f}%{100*s['sat_lo_mean']:6.1f}%")
        print(f"{n:>10s}{effm[i]:7.0f}{cells}{get(n, 'fault')['E_mean']:8.2f}")
    print("-" * W)
    if safe:
        smin = min(safe, key=lambda n: effm[names.index(n)])
        print(f"Güvenli (normal sınıf başarı ≥ %{sf.min_success_rate*100:g}): {safe}")
        print(f"  en küçük güvenli pay: {smin} (−Q̇K0 = {effm[names.index(smin)]:.0f} kJ/sa), "
              f"E = {get(smin, 'normal')['E_mean']:.2f} kJ/mol B  (nominal: {get('nominal', 'normal')['E_mean']:.2f})")
    else:
        print(f"Hiçbir nokta normal sınıfta %{sf.min_success_rate*100:g} başarıya ulaşmadı.")
    print("=" * W)
    print(f"Çıktılar: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
