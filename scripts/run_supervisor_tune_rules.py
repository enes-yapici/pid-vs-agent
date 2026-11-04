"""Aşama 3a — kural tabanlı denetleyicinin parametre seçimi (YALNIZCA eğitim tohumları, normal sınıf).

Izgara: rules.target_C × rules.hyst_C, mevcut margin_guard_C ile. Seçim kuralı: cstr.supervisor.tuning.tune_rules.
Sonuç: results/supervisor/rule_params.json
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cstr import load_config  # noqa: E402
from cstr.metrics import run_metrics  # noqa: E402
from cstr.pid import PIDParams  # noqa: E402
from cstr.scenario import P_nom, nominal_point, profiles, scenario_energy  # noqa: E402
from cstr.supervisor import run_supervised  # noqa: E402
from cstr.supervisor.tuning import tune_rules  # noqa: E402

OUT_DIR = ROOT / "results" / "supervisor"


def print_table(rows, best):
    print(f"{'hedef':>6s}{'hyst':>6s}{'başarı':>8s}{'E':>8s}{'P':>7s}{'P<Pn':>5s}{'maks|e|':>8s}"
          f"{'üst doy':>8s}{'alt doy':>8s}{'karar':>7s}{'ΔT_sp#':>7s}{'ΔF/V#':>7s}{'TV T_sp':>8s}{'TV F/V':>7s}"
          f"{'override':>9s}{'ödün':>6s}")
    for r in rows:
        mark = " ◀" if r is best else ""
        print(f"{r['target_C']:6.1f}{r['hyst_C']:6.1f}{r['success_rate']:8.0%}{r['E_mean']:8.3f}"
              f"{r['P_mean']:7.1f}{r['P_runs_below_nom']:5d}{r['max_err_max']:8.2f}{100*r['sat_hi']:7.2f}%"
              f"{100*r['sat_lo']:7.2f}%{r['decisions']:7.1f}{r['n_T_sp_changes']:7.1f}{r['n_F_V_changes']:7.1f}"
              f"{r['TV_T_sp']:8.1f}{r['TV_F_V']:7.1f}{r['overrides']:9.1f}{r['waived']:6.1f}{mark}")


def main() -> int:
    cfg = load_config()
    p, sf, rl = cfg.reactor, cfg.safety, cfg.rules
    pid = PIDParams.from_json(ROOT / "results" / "pid" / "pid_params.json")
    em, Pn = scenario_energy(cfg), P_nom(cfg)
    op = nominal_point(cfg)
    train = cfg.seeds.train
    assert not set(train) & set(cfg.seeds.test)
    profs = profiles(cfg, train, "normal")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base = run_metrics(run_supervised(op, pid, profs, cfg, None), p, em, Pn, sf, "normal")
    rows, best, feas = tune_rules(cfg, pid, op, profs, em, Pn, rl.target_C, rl.hyst_C, rl.boost_C)
    with open(OUT_DIR / "rule_tuning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(target_C=best["target_C"], hyst_C=best["hyst_C"], boost_C=rl.boost_C, feasible=feas,
                   margin_guard_C=cfg.safety_layer.margin_guard_C,
                   selection="min E s.t. success ≥ %g and mean P ≥ P_nom (train seeds, normal class)"
                   % sf.min_success_rate, train_seeds=list(train), train_metrics=best),
              open(OUT_DIR / "rule_params.json", "w"), indent=2, ensure_ascii=False)

    print("=" * 128)
    print(f"Eğitim tohumları {list(train)}, normal sınıf, koruma eşiği {cfg.safety_layer.margin_guard_C} °C.  "
          f"Sabit PID: E = {np.mean([m['E'] for m in base]):.3f}, başarı = "
          f"{np.mean([m['success'] for m in base]):.0%}, P = {np.mean([m['P_mean'] for m in base]):.1f}")
    print_table(rows, best)
    print(f"Seçilen: hedef = {best['target_C']} °C, hyst = {best['hyst_C']} °C"
          + ("" if feas else "  (⚠ uygun aday yok — en yüksek başarı seçildi)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
