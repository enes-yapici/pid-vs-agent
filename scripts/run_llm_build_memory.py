"""Aşama 3b — LLM hafızası: eğitim tohumlarında kural (ve sabit PID) koşularından deterministik notlar.

Kullanım:  python scripts/run_llm_build_memory.py
Yalnızca train tohumları (1000–1009) kullanılır; LLM çağrısı yoktur.
Çıktılar: results/llm/memory.md (sistem promptuna eklenen metin), results/llm/memory_table.csv
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cstr import load_config  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.supervisor import RuleSupervisor, build, read_log, run_supervised, stable_hash  # noqa: E402
from cstr.supervisor.memory import decision_outcomes, outcome_table, render_memory  # noqa: E402

HORIZON_H = 10.0 / 60.0
EXTRA_TARGETS = (2.5, 3.0, 3.5)
CLS_LABEL = {"normal": "normal", "fault": "arıza"}


def main() -> int:
    cfg = load_config()
    cfg.seeds.assert_disjoint()
    p, lim, sf = cfg.reactor, cfg.limits, cfg.safety
    seeds = cfg.seeds.sets()["train"]
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    pr, sl = build(cfg, em, Pn)
    op = nominal_point(cfg)
    rp = json.loads((ROOT / "results" / "supervisor" / "rule_params.json").read_text())
    main_rule = RuleSupervisor(pr, rp["target_C"], rp["hyst_C"], rp["boost_C"])
    # Ek kural varyantları: yalnız hafızadaki pay aralığını genişletmek için (koruma eşiği bağlayıcı olduğundan ana
    # kural hep m̂ ≈ 2,0–2,4 °C'de kalır). Hepsi eğitim tohumlarında.
    variants = [("kural", main_rule)] + [(f"kural, hedef {c:g} °C", RuleSupervisor(pr, c, rp["hyst_C"], rp["boost_C"]))
                                         for c in EXTRA_TARGETS]
    rule_desc = (f"ana kural tabanlı denetleyici: ölçülen T0'da hedef pay {rp['target_C']:g} °C, güvenlik tetikleyicisinde "
                 f"+{rp['boost_C']:g} °C, histerezis ±{rp['hyst_C']:g} °C; pay koruması {sl.sl.margin_guard_C:g} °C "
                 "olduğundan uygulanan tahmini pay pratikte korumanın hemen üstünde kalır. Sonuç tabloları ana kuralı ve "
                 "daha büyük hedefli (" + ", ".join(f"{c:g}" for c in EXTRA_TARGETS) + " °C) kural varyantlarını "
                 "birlikte içerir")

    tables, csv_rows = {}, []
    ref = {"sabit PID": {}, **{n: {} for n, _ in variants}}
    for cls in ("normal", "fault"):
        profs = profiles(cfg, seeds, cls)
        rows = []
        for name, sup in [("sabit PID", None), *variants]:
            with tempfile.TemporaryDirectory() as td:
                sim = run_supervised(op, pid, profs, cfg, sup, pr, sl, cls, log_dir=None if sup is None else td)
                if sup is not None:
                    logs = [read_log(Path(td) / f"{s}.jsonl") for s in seeds]
            M = run_metrics(sim, p, em, Pn, sf, cls)
            g = lambda k: float(np.mean([m[k] for m in M]))  # noqa: E731
            ref[name][CLS_LABEL[cls]] = dict(success=g("success"), E=g("E"), P=g("P_mean"), sat_hi=g("sat_hi_frac"),
                                             sat_lo=g("sat_lo_frac"))
            if sup is not None:
                rows += decision_outcomes(sim, logs, p, lim, HORIZON_H)
        T = outcome_table(rows)
        tables[CLS_LABEL[cls]] = T
        csv_rows += [dict(cls=cls, **r) for r in T]

    text = render_memory(tables, ref, rule_desc, HORIZON_H * 60)
    out = ROOT / cfg.llm.memory_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    with open(out.parent / "memory_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print(text)
    print(f"hafıza: {out}  (hash {stable_hash(text)}, {len(text)} karakter; tohumlar {seeds[0]}–{seeds[-1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
