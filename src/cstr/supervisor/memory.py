"""LLM hafızası (Aşama 3b): eğitim tohumlarındaki kural koşularından deterministik özet notlar.

Yalnızca eğitim (train) tohumları kullanılır. LLM kullanılmaz: aynı girdiler aynı metni verir (hash'i log
başlığına yazılır). Her kural kararı için "durum -> uygulanan hedef -> sonraki ufuk (10 dk) sonucu" çıkarılır:
  durum   : uygulanan hedefin ölçülen T0'daki tahmini payı (m_hat), orta pencere T0 eğimi
  sonuç   : ufuk içinde üst/alt doyum oranı, maks.|T − T_sp|, en küçük gözlenen pay
ve (m_hat, T0 eğimi) kutularına göre tablolaştırılır.
"""
from __future__ import annotations

import numpy as np

M_BINS = (2.0, 2.2, 2.5, 3.0, 3.5, np.inf)             # °C, tahmini pay kutuları (koruma eşiği 2,0'dan başlar)
SLOPE_EDGES = (-0.03, 0.03)                       # °C/dk, orta pencere T0 eğimi: düşüyor / sabit / yükseliyor
SLOPE_LABELS = ("T0 düşüyor", "T0 sabit", "T0 yükseliyor")


def decision_outcomes(sim, logs: list[dict], p, lim, horizon_h: float) -> list[dict]:
    """sim: run_supervised çıktısı; logs: aynı sırada read_log sonuçları."""
    Ts = float(sim.t[1] - sim.t[0])
    H = max(1, int(round(horizon_h / Ts)))
    Kq = p.rho * p.Cp * p.VR
    rows = []
    for i, log in enumerate(logs):
        u, v, lo = sim.u[i], sim.v[i], sim.u_lo[i]
        e = sim.x[i, :-1, 4] - sim.T_sp_t[i]
        mg = -u / (Kq * sim.F_V_t[i])
        N = len(u)
        for d in log["decisions"]:
            k = d["k"]
            s = slice(k, min(N, k + H))
            if s.stop - s.start < H // 2:
                continue
            obs = d["observation"]
            rows.append(dict(
                seed=log["header"]["seed"], k=k,
                m_hat=float(d["safety"]["predicted"]["margin_C_hat"]),
                T0_slope=float(obs["trends"]["mid"]["T0_slope_per_min"]),
                safety_active=bool(obs["safety_active"]),
                sat_hi=float((v[s] > lim.Q_K_max).mean()), sat_lo=float((v[s] < lo[s]).mean()),
                max_abs_e=float(np.abs(e[s]).max()), min_margin=float(mg[s].min()),
                mean_margin=float(mg[s].mean())))
    return rows


def _slope_bin(x):
    return 0 if x < SLOPE_EDGES[0] else (2 if x > SLOPE_EDGES[1] else 1)


def outcome_table(rows: list[dict]) -> list[dict]:
    out = []
    for j in range(len(M_BINS) - 1):
        lo, hi = M_BINS[j], M_BINS[j + 1]
        for b, lbl in enumerate(SLOPE_LABELS):
            R = [r for r in rows if lo - 1e-6 <= r["m_hat"] < hi and _slope_bin(r["T0_slope"]) == b]
            if not R:
                continue
            g = lambda k: np.array([r[k] for r in R])  # noqa: E731
            out.append(dict(m_lo=lo, m_hi=hi, slope=lbl, n=len(R),
                            p_sat_hi=float((g("sat_hi") > 0).mean()), sat_hi_mean=float(g("sat_hi").mean()),
                            p_sat_lo=float((g("sat_lo") > 0).mean()),
                            p_err_05=float((g("max_abs_e") > 0.5).mean()),
                            mean_margin=float(g("mean_margin").mean()),
                            min_margin_p10=float(np.percentile(g("min_margin"), 10))))
    return out


def render_memory(tables: dict[str, list[dict]], ref: dict[str, dict], rule_desc: str, horizon_min: float) -> str:
    """tables: sınıf -> outcome_table; ref: denetleyici adı -> sınıf -> özet metrikler."""
    L = [f"Kaynak: eğitim senaryoları (normal ve arıza sınıfı); {rule_desc}.", "",
         "Referans sonuçlar (eğitim senaryoları, koşu ortalamaları):", "",
         "| denetleyici | sınıf | başarı | E [kJ/mol B] | P [mol B/sa] | üst doyum | alt doyum |",
         "|---|---|---|---|---|---|---|"]
    for name, by_cls in ref.items():
        for cls, m in by_cls.items():
            L.append(f"| {name} | {cls} | {m['success']:.0%} | {m['E']:.2f} | {m['P']:.1f} | "
                     f"%{100*m['sat_hi']:.2f} | %{100*m['sat_lo']:.2f} |")
    L += ["", f"Kural kararlarından sonra {horizon_min:g} dk içindeki sonuçlar. m̂: uygulanan hedefin ölçülen T0'daki "
          f"tahmini payı [°C]; T0 eğimi orta pencereden (düşüyor < {SLOPE_EDGES[0]:g}, yükseliyor > "
          f"{SLOPE_EDGES[1]:g} °C/dk). P(üst doyum): ufukta en az bir adım Q̇K = 0 sınırında; p10(min pay): ufuktaki en "
          "küçük gözlenen payın 10. yüzdeliği; ort. gözlenen pay: ufuktaki gözlenen payın ortalaması (tahminle farkı, "
          "besleme bileşiminin nominalden sapması ve dinamikten gelir).", ""]
    for cls, T in tables.items():
        L += [f"Sınıf: {cls}", "",
              "| m̂ aralığı | T0 eğimi | n | P(üst doyum) | ort. üst doyum | P(alt doyum) | P(maks.|e| > 0,5) | "
              "ort. gözlenen pay | p10(min pay) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in T:
            hi = "∞" if not np.isfinite(r["m_hi"]) else f"{r['m_hi']:.1f}"
            L.append(f"| {r['m_lo']:.1f}–{hi} | {r['slope']} | {r['n']} | {r['p_sat_hi']:.2f} | "
                     f"%{100*r['sat_hi_mean']:.2f} | {r['p_sat_lo']:.2f} | {r['p_err_05']:.2f} | "
                     f"{r['mean_margin']:.2f} | {r['min_margin_p10']:.2f} |")
        L.append("")
    return "\n".join(L).strip() + "\n"
