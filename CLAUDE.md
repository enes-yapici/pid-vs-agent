# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Chemical-engineering portfolio project: compare PID control vs. AI-agent-assisted control of a jacketed Van de Vusse CSTR (Engell-Klatt parameter set, Klatt & Engell 1998) in terms of energy efficiency. Phase 1 (reactor model + open-loop validation) is done; PID and agent controllers come next. The user communicates in Turkish; code comments, plot labels and console output are in Turkish.

## Commands

```bash
source .venv/bin/activate                      # Python 3.13 venv (numpy, scipy, matplotlib, pytest)
python scripts/run_open_loop.py                # both open-loop experiments -> results/open_loop/*.csv, *.png; exit 1 if validation fails
python scripts/run_steady_state_map.py         # phase 1b steady-state maps -> results/steady_state_map/ (~3 s)
python scripts/run_energy_opt.py               # phase 1c constrained energy optimum (jacket only, kept as record) -> results/energy_opt/
python scripts/run_energy_opt_preheat.py       # phase 1d: same with feed preheating, ε sweep -> results/energy_opt_preheat/ (~5 s)
pytest tests/                                  # all tests
pytest tests/test_steady_state.py::test_steady_state_is_stable   # single test
```

There is no package install: scripts and tests put `src/` on `sys.path` themselves and import `cstr`. Keep that pattern for new scripts and tests, or switch to an installable package everywhere at once.

## Architecture

- **`config/vandevusse_engell_klatt.toml`** holds every physical parameter, the nominal operating point (inputs plus literature steady state), and the solver settings. Do not hard-code parameters in code. `cstr.params.load_config()` maps the TOML into frozen dataclasses.
  - `ReactorParams` is built from the `[kinetics]`, `[thermo]`, `[reactor]` and `[feed]` sections merged together, so key names must be unique across those four sections.
- **`cstr.model.rhs(t, x, u, p)`** is the single source of truth for the dynamics, and future controllers must reuse it.
  - State order is `x = [cA, cB, cC, cD, T, TK]`, given by `STATE_NAMES`.
  - Input order is `u = [F_V, Q_K]`, given by `INPUT_NAMES`.
  - `CORE_IDX = (0, 1, 4, 5)` marks the 4 literature states. cC and cD are tracking-only and never feed back into the other equations.
- **Units:** mol, L, **hours**, kJ, °C. Arrhenius terms use T + 273.15 with negative E/R values. Plots show time in minutes, but time is hours everywhere else.
- **Convention:** `r3 = k3·cA²` is the consumption rate of A. D forms at `r3/2`, which preserves the A-atom balance `cA + cB + cC + 2·cD = cA0` (a test checks this).
- **`cstr.simulate`:**
  - `simulate(x0, u, p, s)` accepts either a constant input array or a callable `u(t)`; the callable is the hook for closed-loop work.
  - `steady_state` wraps fsolve.
  - `find_all_steady_states` scans many fsolve guesses.
  - `is_stable` checks eigenvalues of a numerical Jacobian.

- **`cstr.steady_map`** (phase 1b):
  - The main map is over **(F/V, T)**, the future agent's decision variables. `steady_state_at_T` solves the steady state analytically at fixed T: a quadratic in cA, then cB, cC, cD, then the required Q̇K from the energy balances. No fsolve is involved.
  - Points with Q̇K outside `[limits]` are masked as unreachable.
  - Specific energy is `|Q̇K| / (F/V·VR·cB)` in kJ/mol B.
  - The secondary (F/V, Q̇K) map finds every steady state as a root of Q̇K(T; F/V) = Q̇K by scanning T. This gives exact multiplicity.
  - The `[limits]` and `[steady_map]` config sections are loaded separately from `ReactorParams`.

- **`cstr.energy_opt`** (phase 1c):
  - Solves min |Q̇K|/P over (F/V, T), where P = F/V·VR·cB, subject to P ≥ P_ref, Q̇K ≤ −margin, Q̇K ≥ Q̇K_min and the box bounds.
  - The solver is multi-start SLSQP in scaled variables.
  - With finite-difference gradients, SLSQP routinely stops with "Positive directional derivative for linesearch" even at the true optimum. A run is therefore accepted on constraint feasibility, not on `res.success`, and correctness is checked by `curve_check` (exact 1D search along Q̇K = −margin) and `grid_check` (2D brute force).
  - For margin = 0, E* = 0 and the optimum is not unique. A lexicographic tie-break then picks the point with maximum P on Q̇K = 0.
  - Phase 1d adds feed preheating through `EnergyModel(T_amb, epsilon, include_preheat)`.
    - Q_pre = F·ρ·Cp·(T0−T_amb)·(1−ε), and E = (Q_pre + |Q̇K|)/P. Because Q_pre/P = w/cB, the preheat term does not depend on F/V.
    - Passing `energy=None` (or `include_preheat=False`) reproduces phase 1c exactly. `run_energy_opt.py` relies on this, and so does a test.
    - `curve_check` is valid only when the margin constraint is active. `grid_check` is the general brute-force check.
  - Energy assumptions are documented in the README.

## Validated facts (nominal F/V = 14.19 1/h, Q̇K = −1113.5 kJ/h, T0 = 104.9 °C)

- The only steady state is cA = 2.1402, cB = 1.0903, cC = 1.1323, cD = 0.3686, T = 114.19 °C, TK = 112.91 °C, and it is stable.
- The main experiment starts at +5 % of that steady state (temperatures scaled in °C, not K). The far-start experiment (cA = cA0, other concentrations 0, T = TK = T0) converges to the same point in about 20–25 min.
- Q̇K(T; F/V) is strictly increasing over the whole F/V range, so every input pair has exactly one steady state, and that steady state is stable.
  - The exception is F/V ≤ 3.4 combined with heavy cooling, where the steady-state T falls below 20 °C, outside the scan range.
- At Q̇K = Q̇K_nom, cB(F/V) peaks at F/V ≈ 14.7, so the steady-state gain changes sign near the nominal point. This matters for PID design.
- The reachable region is bounded above by Q̇K = 0 (no heating), at roughly T ≈ 118 °C for low F/V down to 114 °C at F/V = 35.
  - Max cB (1.093) and min specific energy both sit on that boundary.
  - The energy minimum is degenerate: E → 0 as Q̇K → 0.
- Energy optimum: for every margin, the active constraints are Q̇K = −margin **and the upper bound F/V = 35**. The production constraint is inactive, with P ≈ 2·P_nom.
  - E* ≈ 0.78, 1.57 and 3.19 kJ/mol B for margins 250, 500 and 1000, against 7.20 at the nominal point.
  - The price is conversion dropping from 0.58 to about 0.37, and yield from 0.214 to about 0.18.
  - The result depends on excluding feed preheating, which would add about 226 kJ/mol B at nominal and about 258 at F/V = 35, reversing the ranking.
- Phase 1d (preheat included, T_amb = 20 °C, ε ∈ {0, 0.5, 0.8}):
  - Only Q̇K = −margin is active. The F/V upper bound and the production constraint are inactive, with P ≈ 1.1–1.3·P_nom.
  - The optimum sits at F/V ≈ 16–18.5 and T ≈ 114.3–116.7 °C, close to the max-cB region. Conversion is 0.53–0.57, against 0.58 at nominal.
  - For margin 0, the optimum is the same point for every ε: (17.27, 116.74), the max-cB point on Q̇K = 0.
  - Savings against nominal are small, 1.4–7.8 kJ/mol B. Preheating makes up 89–100 % of E, so the nominal point is already near-optimal.
