"""Aşama 3c-4 — hibrit HİPOTEZ TESTİ: hybrid_test (6000–6059), TEK SEFER. Plan: docs/plan_hibrit.md §0, §5.

Kullanım:  python scripts/run_hybrid_test.py --hybrid-test --llm-max-calls 300
           python scripts/run_hybrid_test.py --hybrid-test --report-only
- Ayarlar 3c-2'de DONDURULDU (config [hybrid]); bu koşuda hiçbir ayar değiştirilmez. Karar (i): rail_c_max değişmez;
  LLM-3b kolu yok. Kollar: sabit PID, kural, Kontrol-B (deterministik, her raporda yeniden hesaplanır) ve hibrit
  (LLM danışman, claude -p; parçalı, kaldığı yerden süren).
- Birim (sınıf, 3 tohum): her grupta önce arıza, sonra normal. Çağrı tavanında ya da art arda hatada (ör. plan limiti)
  durur. İçinde HERHANGİ bir LLM hatası olan birim KAYDEDİLMEZ (limit birimin sonuna denk gelirse hatalı "hold"lar
  sonuca sızmasın); hatalar önbelleğe yazılmadığından devam koşusu yalnız o kararları yeniden çağırır.
- Önceden kayıtlı hipotezler (§0; eşleştirilmiş bootstrap %95 GA, başarı için Wilson):
    H1 normal: ΔE(hibrit − kural) GA üst sınırı ≤ +0,3 kJ/mol B
    H2 ön ısıtıcı: Δüst doyum(hibrit − kural) GA üst sınırı < 0
    H3 ön ısıtıcı: hibrit, Kontrol-B'den doyumda YA DA E'de anlamlı iyi (ilgili farkın GA üst sınırı < 0)
    G  hibrit başarısı her iki sınıfta ≥ %95 (Wilson alt sınırı da raporlanır)
Çıktılar: results/hybrid/test/ (runs.csv = hibrit, baseline_runs.csv = sabit PID/kural/Kontrol-B, progress.json,
summary.txt, hypotheses.json, logs/hybrid/<sınıf>/<tohum>.jsonl.gz)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cstr import load_config  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.params import DEFAULT_CONFIG  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.stats import paired_bootstrap, wilson  # noqa: E402
from cstr.supervisor import (LLMUnavailable, RuleSupervisor, build, build_hybrid, config_hash,  # noqa: E402
                             detection_metrics, llm_log_stats, run_supervised)
from run_hybrid_pilot import KEEP, _f, append_runs, load_runs  # noqa: E402

H1_MARGIN = 0.3
ARMS = ("sabit PID", "kural", "Kontrol-B", "hibrit")


def run_units(cfg, ctx, seeds, OUT, make_sup, chunk=3, header_extra=None) -> dict:
    pid, op, pr, sl, em, Pn, rule = ctx
    OUT.mkdir(parents=True, exist_ok=True)
    pfile = OUT / "progress.json"
    prog = json.loads(pfile.read_text()) if pfile.exists() else dict(done=[], sessions=[])
    done = {(c, s) for c, s in prog["done"]} | set(load_runs(OUT / "runs.csv"))
    sup = make_sup()
    stopped, reason = None, "tüm birimler bitti"
    units = []
    for i in range(0, len(seeds), chunk):
        g = tuple(seeds[i:i + chunk])
        units += [("fault", g), ("normal", g)]
    for cls, grp in units:
        todo = [s for s in grp if (cls, s) not in done]
        if not todo:
            continue
        log_dir = OUT / "logs" / "hybrid" / cls
        profs = profiles(cfg, todo, cls)
        try:
            sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls, log_dir=log_dir,
                                 header_extra=header_extra or {}, compress_logs=True)
        except LLMUnavailable as e:
            stopped, reason = [cls, todo], str(e)
            break
        M = run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls)
        for m in M:
            m["cls"] = cls
            m.update(llm_log_stats(log_dir / f"{m['seed']}.jsonl.gz"))
        if any(m["llm_errors"] for m in M) or any(m.get("n_advice_errors", 0) for m in M):
            stopped = [cls, todo]
            reason = "birimde LLM hatası (ör. plan limiti); birim KAYDEDİLMEDİ, devamda yeniden çağrılır"
            for s in todo:                               # yarım/hatalı logları sil: devam koşusu yeniden yazar
                (log_dir / f"{s}.jsonl.gz").unlink(missing_ok=True)
            break
        append_runs(OUT / "runs.csv", M)
        done |= {(cls, s) for s in todo}
        prog["done"] = sorted([list(x) for x in done])
        pfile.write_text(json.dumps(prog, indent=1))
        print(f"bitti: {cls} {todo}  (bu çalıştırmada arka uç çağrısı {sup.advisor._backend_calls})", flush=True)
    sess = dict(max_calls=sup.advisor.max_calls, backend_calls=sup.advisor._backend_calls, stopped_in=stopped,
                reason=reason, n_done=len(done))
    prog["sessions"].append(sess)
    prog["done"] = sorted([list(x) for x in done])
    prog["next"] = stopped
    pfile.write_text(json.dumps(prog, indent=1))
    print(f"durum: {reason}; arka uç çağrısı {sup.advisor._backend_calls}; yarım kalan birim: {stopped}", flush=True)
    return sess


def baselines(cfg, ctx, seeds, cls):
    pid, op, pr, sl, em, Pn, rule = ctx
    profs = profiles(cfg, seeds, cls)
    out = {}
    for name, sup in (("sabit PID", None), ("kural", rule), ("Kontrol-B", build_hybrid(cfg, pr, op, rule, "fixed"))):
        sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls)
        out[name] = {m["seed"]: m for m in run_metrics(sim, cfg.reactor, em, Pn, cfg.safety, cls)}
    return out, profs


def pb(A, B, ss, k, sc=1.0):
    return paired_bootstrap([(float(A[s][k]) - float(B[s][k])) * sc for s in ss])


def report(cfg, ctx, seeds, OUT) -> tuple[str, dict]:
    runs = load_runs(OUT / "runs.csv")
    nd = {c: sum(1 for (cc, _) in runs if cc == c) for c in ("normal", "fault")}
    complete = nd["normal"] == len(seeds) and nd["fault"] == len(seeds)
    L = [f"Hibrit hipotez testi — hybrid_test {seeds[0]}–{seeds[-1]} (n = {len(seeds)}); biten hibrit birimleri: "
         f"normal {nd['normal']}/{len(seeds)}, arıza {nd['fault']}/{len(seeds)}"
         + ("" if complete else "  (EKSİK — hipotez kararı verilmez)")]
    hyp, base_rows, data = {}, [], {}
    for cls in ("normal", "fault"):
        ss = sorted(s for (c, s) in runs if c == cls)
        if not ss:
            continue
        base, profs = baselines(cfg, ctx, ss, cls)
        hyb = {s: {k: _f(v) for k, v in runs[(cls, s)].items()} for s in ss}
        arms = {**base, "hibrit": hyb}
        ftype = {p.seed: (p.fault or {}).get("type", "") for p in profs}
        for name in ("sabit PID", "kural", "Kontrol-B"):
            for s in ss:
                m = base[name][s]
                base_rows.append(dict(arm=name, cls=cls, seed=s, fault_type=ftype[s], success=bool(m["success"]),
                                      E=m["E"], P_mean=m["P_mean"], sat_hi_frac=m["sat_hi_frac"],
                                      sat_lo_frac=m["sat_lo_frac"], max_abs_err=m["max_abs_err"],
                                      n_T_sp_changes=m.get("n_T_sp_changes", 0), TV_F_V=m.get("TV_F_V", 0)))
        groups = [("tümü", ss)] + ([(ft, [s for s in ss if ftype[s] == ft]) for ft in ("preheater", "cooling_loss")]
                                   if cls == "fault" else [])
        data[cls] = (arms, groups)
        for grp, gs in groups:
            if not gs:
                continue
            L.append(f"\n[{cls}{'' if grp == 'tümü' else ': ' + grp}] n = {len(gs)}")
            L.append(f"{'':>10s}{'başarı [%95 GA]':>22s}{'E':>8s}{'P':>8s}{'üst doy%':>9s}{'alt doy%':>9s}"
                     f"{'maks|e|':>9s}{'#ΔT_sp':>8s}")
            for name in ARMS:
                M = arms[name]
                g = lambda k: np.array([float(M[s].get(k, 0) or 0) for s in gs])  # noqa: E731, B023
                k_ok = int(g("success").sum())
                lo, hi = wilson(k_ok, len(gs))
                L.append(f"{name:>10s}{k_ok:>6d}/{len(gs):<3d}[{lo:.2f}, {hi:.2f}]{g('E').mean():8.2f}"
                         f"{g('P_mean').mean():8.1f}{100 * g('sat_hi_frac').mean():9.2f}"
                         f"{100 * g('sat_lo_frac').mean():9.2f}{g('max_abs_err').max():9.2f}"
                         f"{g('n_T_sp_changes').mean():8.1f}")
            for a, b in (("hibrit", "kural"), ("hibrit", "Kontrol-B"), ("hibrit", "sabit PID"), ("kural", "sabit PID")):
                parts = []
                for k, sc, d, nm in (("E", 1, 2, "ΔE"), ("sat_hi_frac", 100, 2, "Δüst doy%"),
                                     ("max_abs_err", 1, 2, "Δmaks|e|")):
                    m, lo, hi = pb(arms[a], arms[b], gs, k, sc)
                    parts.append(f"{nm} {m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]")
                L.append(f"  {a} − {b}: " + "  ".join(parts))
        g = lambda k: np.array([float(hyb[s].get(k, 0) or 0) for s in ss])  # noqa: E731
        L.append(f"  hibrit ({cls}): alarm/koşu {g('n_alarm_events').mean():.2f}, AKTİF {g('active_min').mean():.1f} dk, "
                 f"danışman çağrısı/koşu {g('n_advice_calls').mean():.1f} (gerçek LLM {g('llm_calls').mean():.1f}), "
                 f"LLM hatası {int(g('llm_errors').sum())}")
        if cls == "fault":
            det = [detection_metrics(json.loads(hyb[s]["alarm_on_k"]), p.fault, cfg.control.Ts)
                   for s, p in zip(ss, profs)]
            pre = [d for d, p in zip(det, profs) if p.fault["type"] == "preheater"]
            L.append(f"  tespit (çevrim dışı): ön ısıtıcı {sum(bool(d['detected_in_time']) for d in pre)}/{len(pre)} "
                     f"≤5 dk; arıza öncesi yanlış alarm {sum(d['n_false_alarms'] for d in det)}")
    if "normal" in data:
        arms, groups = data["normal"]
        ss = groups[0][1]
        m, lo, hi = pb(arms["hibrit"], arms["kural"], ss, "E")
        k = int(sum(bool(arms["hibrit"][s]["success"]) for s in ss))
        hyp["H1"] = dict(test=f"normal ΔE(hibrit−kural) GA üst ≤ +{H1_MARGIN}", mean=m, ci=[lo, hi],
                         pass_=bool(hi <= H1_MARGIN))
        hyp["G_normal"] = dict(success=f"{k}/{len(ss)}", wilson=list(wilson(k, len(ss))), pass_=bool(k / len(ss) >= 0.95))
    if "fault" in data:
        arms, groups = data["fault"]
        pre = dict(groups)["preheater"]
        m2 = pb(arms["hibrit"], arms["kural"], pre, "sat_hi_frac", 100)
        hyp["H2"] = dict(test="ön ısıtıcı Δüst doyum(hibrit−kural) GA üst < 0 [puan]", mean=m2[0], ci=[m2[1], m2[2]],
                         pass_=bool(m2[2] < 0))
        s3 = pb(arms["hibrit"], arms["Kontrol-B"], pre, "sat_hi_frac", 100)
        e3 = pb(arms["hibrit"], arms["Kontrol-B"], pre, "E")
        hyp["H3"] = dict(test="ön ısıtıcı hibrit−Kontrol-B: Δdoyum ya da ΔE GA üst < 0",
                         sat=dict(mean=s3[0], ci=[s3[1], s3[2]]), E=dict(mean=e3[0], ci=[e3[1], e3[2]]),
                         pass_=bool(s3[2] < 0 or e3[2] < 0))
        ss = groups[0][1]
        k = int(sum(bool(arms["hibrit"][s]["success"]) for s in ss))
        hyp["G_fault"] = dict(success=f"{k}/{len(ss)}", wilson=list(wilson(k, len(ss))), pass_=bool(k / len(ss) >= 0.95))
    L.append("\nÖnceden kayıtlı hipotezler" + ("" if complete else " (EKSİK VERİ — karar verilmez)") + ":")
    for h, v in hyp.items():
        det = {k: v[k] for k in v if k not in ("test", "pass_")}
        L.append(f"  {h}: {'TUTTU' if v['pass_'] else 'TUTMADI'}  — {v.get('test', '')}  "
                 + json.dumps(det, ensure_ascii=False, default=lambda x: round(float(x), 3)))
    if base_rows:
        with open(OUT / "baseline_runs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(base_rows[0]))
            w.writeheader()
            w.writerows(base_rows)
    return "\n".join(L), dict(complete=complete, hypotheses=hyp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid-test", action="store_true", help="hybrid_test tohumlarını kullanmaya izin ver (zorunlu)")
    ap.add_argument("--llm-max-calls", type=int, default=None)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not args.hybrid_test:
        raise SystemExit("hybrid_test tohumları yalnızca --hybrid-test bayrağıyla (tek sefer) kullanılır.")
    cfg = load_config()
    cfg.seeds.assert_disjoint()
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    op = nominal_point(cfg)
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    rule = RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    ctx = (pid, op, pr, sl, em, Pn, rule)
    seeds = list(cfg.seeds.hybrid_test)
    OUT = ROOT / "results" / "hybrid" / "test"
    if not args.report_only:
        if args.llm_max_calls is None:
            raise SystemExit("--llm-max-calls zorunlu (plan kullanımı sınırlı)")
        hdr = dict(config_hash=config_hash(DEFAULT_CONFIG), seeds_set="hybrid_test")
        run_units(cfg, ctx, seeds, OUT,
                  lambda: build_hybrid(cfg, pr, op, rule, "llm", root=ROOT, max_calls=args.llm_max_calls),
                  header_extra=hdr)
    if (OUT / "runs.csv").exists():
        text, hyp = report(cfg, ctx, seeds, OUT)
        (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
        (OUT / "hypotheses.json").write_text(json.dumps(hyp, indent=1, ensure_ascii=False, default=float),
                                             encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
