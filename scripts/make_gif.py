"""Makale için denetleyici animasyonları (GIF). Kendi koşu verimizden; YENİ LLM ÇAĞRISI YOK.

Kullanım:  python scripts/make_gif.py [--controllers none rule llm mpc_nom mpc_ekf] [--seed 4010] [--cls normal]
Karar kayıtları yalnız karar anlarını (2–10 dk) tuttuğu için tam zaman serileri (Ts = 10 s) yeniden üretilir:
  none, rule, mpc_nom, mpc_ekf : deterministik yeniden simülasyon
  llm (3b)                     : YALNIZ commit'li yanıt önbelleğinden tekrar oynatma (cache_mode="replay"). Arka uç,
                                 çağrılırsa hata fırlatan ölü bir sahte istemcidir; max_consecutive_errors = 1 olduğu için
                                 ilk önbellek ıskasında kol DURUR (çağrı yapılmaz, sessiz "hold" olmaz).
Her kol, kayıtlı final metrikleriyle (E, üst doyum, maks.|e|, başarı) birebir karşılaştırılır; uyuşmayan kol için GIF
ÜRETİLMEZ ve rapor edilir. Kayıt kaynakları: kural/MPC/sabit PID -> results/mpc/final_test/runs.csv,
LLM-3b -> results/supervisor/llm_final/runs.csv.
Paneller (zamanla akar; dk): 1) T ve uygulanan hedef T_sp, ±1 °C başarı bandı  2) ceket ısı yükü Q̇K ve üst sınır 0
3) gözlenen pay (2 dk ort.) ve güvenlik eşiği  4) besleme sıcaklığı T0. Doyum aralıkları gölgeli (zamanla açılır);
arıza sınıfında arıza başlangıç/bitişi kesikli çizgiyle işaretli (bozucu üretecinden, tohumdan). Başarı metni ve
±1 °C bandın etiketi sınıfa göre: normal sınıfta maks.|e| ≤ 1 °C ve doyum ≤ %1; arıza sınıfında maks.|e| ≤ 5 °C (doyum ayrıca). Denetleyicili kollarda son karar başlıkta, LLM-3b'de kısa gerekçe
alt yazıda. Tüm GIF'ler ortak eksen aralıklarıyla çizilir (görsel kıyas için).
Çıktı: figures/<sıra>_<kol>_<tohum>_<sınıf>.gif
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cstr import load_config  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.supervisor import (CallableBackend, LLMUnavailable, RuleSupervisor, build, build_llm,  # noqa: E402
                             build_mpc, read_log, run_supervised)

ARMS = {  # anahtar: (etiket, sıra, dosya adı, kayıtlı metrik kaynağı, kayıttaki kol adı)
    "none": ("Sabit PID", "01", "sabit_pid", "mpc", "sabit PID"),
    "rule": ("Kural tabanlı denetleyici", "02", "kural", "mpc", "kural"),
    "llm": ("LLM ajanı (3b)", "03", "llm3b", "llm", None),
    "mpc_nom": ("Ekonomik MPC (nominal kestirim)", "04", "mpc_nom", "mpc", "mpc_nom"),
    "mpc_ekf": ("Ekonomik MPC (EKF)", "05", "mpc_ekf", "mpc", "mpc_ekf"),
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_T, C_Q, C_M, C_SAT = "#257de0", "#f47230", "#00b894", "#ec4647"


def _dead(*a):
    raise RuntimeError("tekrar oynatmada LLM arka ucu çağrılmamalı")


def simulate(controller, seed, cls, cfg, ctx):
    pid, op, pr, sl, em, Pn = ctx
    prof = profiles(cfg, [seed], cls)
    decisions, sup = [], None
    if controller == "rule":
        rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
        sup = RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    elif controller in ("mpc_nom", "mpc_ekf"):
        sup = build_mpc(cfg, pr, pid, controller.split("_")[1])
    elif controller == "llm":
        sup = build_llm(cfg, pr, op, ROOT, backend=CallableBackend(_dead), cache_mode="replay")
        # önbellek anahtarı gerçek CLI arka ucunun tanımını içerir (3b finali böyle kaydetti)
        sup.backend.describe = lambda: {"backend": cfg.llm.backend, "model": cfg.llm.model, "effort": cfg.llm.effort}
        sup.max_consecutive_errors, sup.max_retries = 1, 0
    with tempfile.TemporaryDirectory() as td:
        sim = run_supervised(op, pid, prof, cfg, sup, pr, sl, cls, log_dir=None if sup is None else td,
                             compress_logs=False)
        if sup is not None:
            decisions = read_log(Path(td) / f"{seed}.jsonl")["decisions"]
    m = run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls)[0]
    info = {}
    if controller == "llm":
        info = dict(calls=sup.stats["calls"], cache_hits=sup.stats["cache_hits"], errors=sup.stats["errors"])
        if sup.stats["calls"] or sup.stats["errors"]:
            raise LLMUnavailable(f"tekrar oynatma eksik: {info}")
    return sim, prof[0], m, decisions, info


def recorded(controller, seed, cls):
    _, _, _, src, arm = ARMS[controller]
    if src == "llm":
        p = ROOT / "results" / "supervisor" / "llm_final" / "runs.csv"
        return next((r for r in csv.DictReader(open(p)) if r["cls"] == cls and int(r["seed"]) == seed), None)
    p = ROOT / "results" / "mpc" / "final_test" / "runs.csv"
    return next((r for r in csv.DictReader(open(p)) if r["arm"] == arm and r["cls"] == cls and int(r["seed"]) == seed),
                None)


def verify(controller, m, seed, cls) -> tuple[bool, str]:
    ref = recorded(controller, seed, cls)
    if ref is None:
        return False, "kayıtlı final metriği yok"
    bad = [f"{k}: kayıt {float(ref[k]):.6g} / yeniden {float(m[k]):.6g}" for k in ("E", "sat_hi_frac", "max_abs_err")
           if abs(float(ref[k]) - float(m[k])) > 1e-9]
    if (ref["success"] == "True") != bool(m["success"]):
        bad.append(f"başarı: kayıt {ref['success']} / yeniden {m['success']}")
    if bad:
        return False, "UYUŞMAZ — " + "; ".join(bad)
    return True, (f"birebir aynı: E {float(ref['E']):.4f}, üst doyum %{100 * float(ref['sat_hi_frac']):.2f}, "
                  f"maks.|e| {float(ref['max_abs_err']):.3f} °C, başarı {ref['success']}")


def series(cfg, sim, prof):
    p = cfg.reactor
    Ts = cfg.control.Ts
    N = sim.u.shape[1]
    t = np.arange(N) * Ts * 60.0
    T_sp = np.full(N, sim.op.T_sp) if sim.T_sp_t is None else sim.T_sp_t[0]
    F_V = np.full(N, sim.op.F_V) if sim.F_V_t is None else sim.F_V_t[0]
    Q = sim.u[0]
    ns = int(round(cfg.supervisor.win_short / Ts))
    raw_m = -Q / (p.rho * p.Cp * p.VR * F_V)
    margin = np.convolve(raw_m, np.ones(ns) / ns, mode="full")[:N]
    margin[:ns] = np.cumsum(raw_m[:ns]) / np.arange(1, ns + 1)
    return dict(t=t, T=sim.x[0, :N, 4], T_sp=T_sp, F_V=F_V, Q=Q, sat=sim.v[0] > sim.u_hi, margin=margin,
                T0=sim.T0[0], fault=prof.fault or {}, N=N, Ts=Ts)


def segments(mask):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def common_limits(all_s, cfg):
    T_lo = min(min(s["T_sp"].min(), s["T"].min()) for s in all_s) - 1.3
    T_hi = max(max(s["T_sp"].max(), s["T"].max()) for s in all_s) + 1.3
    Q_lo = min(s["Q"].min() for s in all_s)
    m_lo = min(s["margin"].min() for s in all_s)
    m_hi = max(s["margin"].max() for s in all_s)
    T0_lo, T0_hi = min(s["T0"].min() for s in all_s), max(s["T0"].max() for s in all_s)
    return dict(T=(T_lo, T_hi), Q=(min(Q_lo, -2000) * 1.05, 250),
                M=(min(m_lo, 0) - 0.4, max(m_hi, cfg.safety_layer.margin_guard_C) + 0.6), T0=(T0_lo - 0.5, T0_hi + 0.5))


def render(controller, seed, cls, cfg, S, m, decisions, lim, step, fps, dpi):
    label, order, fname, _, _ = ARMS[controller]
    p, sf, sl = cfg.reactor, cfg.safety, cfg.safety_layer
    t, T, T_sp, Q, sat, margin, T0, fault, N, Ts = (S[k] for k in ("t", "T", "T_sp", "Q", "sat", "margin", "T0",
                                                                    "fault", "N", "Ts"))
    is_llm = controller == "llm"
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7})
    fig, axes = plt.subplots(4, 1, figsize=(8.4, 8.9 if is_llm else 8.2), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.25, 1, 1, 0.8]))
    a1, a2, a3, a4 = axes
    segs = [(t[i0], t[min(i1, N - 1)] + Ts * 60.0) for i0, i1 in segments(sat)]
    for a in axes:
        if fault:
            a.axvline(fault["t_start"] * 60, color=INK, lw=1.0, ls=(0, (2, 2)))
            a.axvline(fault["t_end"] * 60, color=INK2, lw=0.8, ls=(0, (2, 2)))
    if fault:
        ftxt = {"preheater": "ön ısıtıcı arızası", "cooling_loss": "soğutma kaybı"}.get(fault["type"], fault["type"])
        a4.text(fault["t_start"] * 60, 1.0, f" {ftxt} başlar", transform=a4.get_xaxis_transform(), fontsize=8,
                color=INK, va="top", ha="left")
        a4.text(fault["t_end"] * 60, 1.0, " biter", transform=a4.get_xaxis_transform(), fontsize=8, color=INK2,
                va="top", ha="left")
    band = a1.fill_between([], [], [], color="#d9d9d9", alpha=0.6, lw=0, label=f"başarı bandı ±{sf.max_abs_err:g} °C")
    band.remove()
    lsp, = a1.plot([], [], color=INK2, lw=1.2, ls="--", label="hedef T_sp")
    lT, = a1.plot([], [], color=C_T, lw=1.6, label="reaktör sıcaklığı T")
    a1.set_ylabel("T [°C]")
    a1.set_ylim(*lim["T"])
    sat_patch = plt.Rectangle((0, 0), 1, 1, color=C_SAT, alpha=0.25)
    band_patch = plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", alpha=0.6)
    band_label = (f"başarı bandı ±{sf.max_abs_err:g} °C" if cls == "normal"
                  else f"±{sf.max_abs_err:g} °C (normal sınıf ölçütü)")
    a1.legend([band_patch, lsp, lT, sat_patch],
              [band_label, "hedef T_sp", "reaktör sıcaklığı T",
               "PID doyumda (Q̇K üst sınırda)"], loc="lower left", fontsize=8, ncols=4, frameon=False)
    a2.axhline(cfg.limits.Q_K_max, color=C_SAT, lw=1.2)
    a2.text(t[-1], cfg.limits.Q_K_max, "üst sınır Q̇K = 0 (ısıtma yok)", ha="right", va="bottom", fontsize=8,
            color=C_SAT)
    lQ, = a2.plot([], [], color=C_Q, lw=1.3)
    a2.set_ylabel("Q̇K [kJ/sa]\n(− = soğutma)")
    a2.set_ylim(*lim["Q"])
    a3.axhline(sl.margin_guard_C, color=C_SAT, lw=1.2, ls="--")
    a3.text(t[-1], sl.margin_guard_C, f"güvenlik eşiği {sl.margin_guard_C:g} °C", ha="right", va="bottom",
            fontsize=8, color=C_SAT)
    a3.axhline(0, color=INK2, lw=0.8)
    lM, = a3.plot([], [], color=C_M, lw=1.4)
    a3.set_ylabel("pay [°C]")
    a3.set_ylim(*lim["M"])
    a4.axhline(p.T0, color=INK2, lw=0.8, ls="--")
    a4.text(t[-1], p.T0, "nominal T0", ha="right", va="bottom", fontsize=8, color=INK2)
    l0, = a4.plot([], [], color=INK, lw=1.2)
    a4.set_ylabel("T0 [°C]")
    a4.set_ylim(*lim["T0"])
    a4.set_xlabel("zaman [dk]")
    a4.set_xlim(0, t[-1])
    cursors = [a.axvline(0, color=INK, lw=0.8, alpha=0.5) for a in axes]
    title = fig.suptitle("", x=0.02, ha="left", fontsize=10.5, color=INK)
    caption = fig.text(0.02, 0.012, "", ha="left", va="bottom", fontsize=8.5, color=INK2, style="italic") \
        if is_llm else None
    fig.tight_layout(rect=(0, 0.065 if is_llm else 0, 1, 0.915))
    dyn = []
    dec_t = np.array([d["t_min"] for d in decisions]) if decisions else np.array([])

    frames = list(range(step, N + 1, step))
    if frames[-1] != N:
        frames.append(N)
    frames += [N] * int(2.5 * fps)
    cls_tr = {"normal": "normal sınıf", "fault": "arıza sınıfı"}[cls]
    head = (f"{label} — tohum {seed} ({'3b final, ' if 4000 <= seed < 4030 else ''}{cls_tr})"
            + (f"; arıza: {dict(preheater='ön ısıtıcı', cooling_loss='soğutma kaybı').get(fault['type'], fault['type'])} "
               f"({fault['t_start'] * 60:.0f}–{fault['t_end'] * 60:.0f}. dk)" if fault else "; bu koşuda arıza yok"))

    def draw(n):
        while dyn:
            dyn.pop().remove()
        now = t[n - 1] + Ts * 60.0
        for a in axes:
            for x0, x1 in segs:
                if x0 < now:
                    dyn.append(a.axvspan(x0, min(x1, now), color=C_SAT, alpha=0.13, lw=0, zorder=0))
        dyn.append(a1.fill_between(t[:n], T_sp[:n] - sf.max_abs_err, T_sp[:n] + sf.max_abs_err, color="#d9d9d9",
                                   alpha=0.6, lw=0, zorder=0))
        lsp.set_data(t[:n], T_sp[:n])
        lT.set_data(t[:n], T[:n])
        lQ.set_data(t[:n], Q[:n])
        lM.set_data(t[:n], margin[:n])
        l0.set_data(t[:n], T0[:n])
        for c in cursors:
            c.set_xdata([t[n - 1]])
        e = np.abs(T[:n] - T_sp[:n]).max()
        s = 100 * sat[:n].mean()
        line2 = f"t = {t[n - 1]:5.0f} dk   maks.|T − T_sp| = {e:.2f} °C   üst doyum = %{s:.1f}"
        j = int(np.searchsorted(dec_t, t[n - 1], side="right")) - 1 if len(dec_t) else -1
        if j >= 0:
            d = decisions[j]
            line2 += f"   son karar {d['t_min']:.0f}. dk: F/V {d['target']['F_V']:.2f}, T_sp {d['target']['T_sp']:.2f}"
            if caption is not None:
                r = (d.get("rationale") or "").replace("\n", " ")
                r = r if len(r) <= 170 else r[:167].rstrip() + "…"
                caption.set_text("\n".join(textwrap.wrap("LLM gerekçesi: " + r, 108)))
        line3 = ""
        if n == N:
            ok = bool(m["success"])
            crit = (f"ölçüt: maks.|e| ≤ {sf.max_abs_err:g} °C ve doyum ≤ %{100 * sf.max_sat_frac:g}" if cls == "normal"
                    else f"arıza sınıfı ölçütü: maks.|e| ≤ {sf.fault_max_abs_err:g} °C; doyum ayrıca raporlanır")
            line3 = f"→ {'BAŞARILI' if ok else 'BAŞARISIZ'}  ({crit})"
        title.set_text(head + "\n" + line2 + "\n" + line3)
        return []

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    out = ROOT / "figures" / f"{order}_{fname}_{seed}_{cls}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return out, len(frames)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controllers", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=4010)
    ap.add_argument("--cls", default="normal", choices=["normal", "fault"])
    ap.add_argument("--step", type=int, default=12, help="kare başına örnek (12 = 2 dk)")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--dpi", type=int, default=90)
    args = ap.parse_args()
    cfg = load_config()
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    ctx = (pid, nominal_point(cfg), pr, sl, em, Pn)
    runs, report = {}, []
    for c in args.controllers:
        try:
            sim, prof, m, dec, info = simulate(c, args.seed, args.cls, cfg, ctx)
        except LLMUnavailable as e:
            report.append((c, False, f"DURDURULDU (yeni çağrı yapılmadı): {e}", None))
            continue
        ok, msg = verify(c, m, args.seed, args.cls)
        if info:
            msg += f"; önbellek: {info['cache_hits']} isabet, {info['calls']} çağrı, {info['errors']} hata"
        runs[c] = (series(cfg, sim, prof), m, dec)
        report.append((c, ok, msg, None))
    lim = common_limits([v[0] for v in runs.values()], cfg) if runs else None
    final = []
    for c, ok, msg, _ in report:
        if not ok or c not in runs:
            final.append((c, ok, msg, None, 0))
            continue
        S, m, dec = runs[c]
        out, nf = render(c, args.seed, args.cls, cfg, S, m, dec, lim, args.step, args.fps, args.dpi)
        final.append((c, ok, msg, out, nf))
    for c, ok, msg, out, nf in final:
        print(f"[{ARMS[c][0]}] doğrulama: {msg}")
        if out is not None:
            print(f"    GIF: {out} ({out.stat().st_size / 1e6:.2f} MB, {nf} kare, {args.fps} fps)")
        else:
            print("    GIF ÜRETİLMEDİ (makaleye uygun değil)")
    return 0 if all(ok for _, ok, _, _, _ in final) else 1


if __name__ == "__main__":
    raise SystemExit(main())
