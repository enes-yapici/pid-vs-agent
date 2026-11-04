# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Chemical-engineering portfolio project: compare PID control vs. AI-agent-assisted control of a jacketed Van de Vusse CSTR (Engell-Klatt parameter set, Klatt & Engell 1998) in terms of energy efficiency. Phase 1 (reactor model + open-loop validation) is done; PID and agent controllers come next. The user communicates in Turkish; code comments, plot labels and console output are in Turkish.

## Commands

```bash
source .venv/bin/activate                      # Python 3.13 venv (numpy, scipy, matplotlib, pytest)
python scripts/run_open_loop.py                # both open-loop experiments -> results/open_loop/*.csv, *.png; exit 1 if validation fails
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

## Validated facts (nominal F/V = 14.19 1/h, Q̇K = −1113.5 kJ/h, T0 = 104.9 °C)

- The only steady state is cA = 2.1402, cB = 1.0903, cC = 1.1323, cD = 0.3686, T = 114.19 °C, TK = 112.91 °C, and it is stable.
- The main experiment starts at +5 % of that steady state (temperatures scaled in °C, not K). The far-start experiment (cA = cA0, other concentrations 0, T = TK = T0) converges to the same point in about 20–25 min.
