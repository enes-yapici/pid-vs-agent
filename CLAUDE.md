# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Chemical-engineering portfolio project: compare PID control vs. AI-agent-assisted control of a jacketed Van de Vusse CSTR (Engell-Klatt parameter set, Klatt & Engell 1998) in terms of energy efficiency. Phase 1 (model, steady-state maps, energy optimum) and phase 2 (PID with disturbance scenarios and safe-margin evaluation) are done. Phase 3a (supervisory layer + rule-based supervisor) is done. Phase 3b is the LLM agent, which must reuse the same PID (`results/pid/pid_params.json`) and the same supervisory layer. The user communicates in Turkish; code comments, plot labels and console output are in Turkish.

## Commands

```bash
source .venv/bin/activate                      # Python 3.13 venv (numpy, scipy, matplotlib, pytest)
python scripts/run_open_loop.py                # both open-loop experiments -> results/open_loop/*.csv, *.png; exit 1 if validation fails
python scripts/run_steady_state_map.py         # phase 1b steady-state maps -> results/steady_state_map/ (~3 s)
python scripts/run_energy_opt.py               # phase 1c constrained energy optimum (jacket only, kept as record) -> results/energy_opt/
python scripts/run_energy_opt_preheat.py       # phase 1d: same with feed preheating, ε sweep -> results/energy_opt_preheat/ (~5 s)
python scripts/run_pid_identify.py             # phase 2a: step tests + FOPDT/SOPDT fits at all points -> results/pid/design_model.json (~5 s)
python scripts/run_pid_diagnose.py             # phase 2: per-channel disturbance diagnosis, train seeds (~1 min)
python scripts/run_pid_tune.py                 # phase 2b: single PID, relative minimax on train seeds -> results/pid/pid_params.json (~80 s)
python scripts/run_pid_eval.py                 # phase 2c: test seeds, normal + fault classes, safe margin (~20 s)
python scripts/run_supervisor_tune_rules.py    # phase 3a: rule supervisor grid on train seeds -> results/supervisor/rule_params.json (~25 s)
python scripts/run_supervisor_eval.py          # phase 3a: none / hold / rule on test seeds, paired CIs -> results/supervisor/eval_test/ (~10 s)
python scripts/run_supervisor_guard_sensitivity.py  # margin_guard_C sweep on the development test (diagnostic only)
python scripts/run_supervisor_select_guard.py  # picks margin_guard_C on val seeds (n=100), writes it into the TOML + rule_params.json (~2 min)
python scripts/run_llm_build_memory.py         # phase 3b: memory notes from train-seed rule runs -> results/llm/memory.md (~10 s, no LLM)
python scripts/run_supervisor_eval.py --supervisors none rule llm --seeds train --subset 1000 1001 1002 --tag llm_pilot_train
                                               # phase 3b pilot via `claude -p` (user's Claude plan; ~450 calls, ~20 min)
python scripts/run_llm_val.py --llm-max-calls N
                                               # phase 3b val runs (normal class), chunked + resumable; stops at the call cap and
                                               # records progress; rerun to continue (interrupted seeds replay from the cache)
python scripts/run_llm_final.py --final --llm-max-calls N
                                               # phase 3b FINAL: final_test 4000–4029, none/rule/llm, normal+fault; chunked +
                                               # resumable like run_llm_val.py (normal before fault per group, shared cache)
python scripts/run_llm_figures.py              # phase 3b final figures from existing results (no LLM) -> results/supervisor/llm_final/figures/
python scripts/run_mpc_eval.py --set final_test|hybrid_test --final
                                               # phase 4 economic MPC vs fixed PID/rule/(LLM-3b|Control-B, hybrid); no LLM;
                                               # ~15 min per set; NOT run yet (waits for user approval)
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

- **Phase 2 modules** (`closed_loop`, `pid`, `disturbances`, `identification`, `metrics`, `scenario`):
  - `model.rhs_batch(x, F_V, Q_K, T0, cA0, p)` is the vectorized RHS with explicit disturbance inputs. `rhs` delegates to it, so a single source of truth is kept.
  - `closed_loop.simulate_sampled` runs a batch of seeds at once. It uses ZOH at Ts = 10 s with fixed-step RK4 at dt_int = 1 s, which agrees with LSODA to < 1e-6.
  - The controller callback is `(k, y_meas, u_lo, u_hi) -> (u, v)`, where v is the unsaturated request.
  - Saturation is counted from v, not u.
  - **This callback is the hook for the phase 3 agent.**
  - `DiscretePID` uses positional ideal form with derivative on measurement, back-calculation anti-windup and bumpless `reset`.
  - `PIDParams.to_json` / `from_json` persist the tuned controller.
  - `disturbances.generate(seed, …, disturbance_class, channels)` takes `disturbance_class` ∈ {"none", "normal", "fault"}.
    - `SeedSequence(seed).spawn(5)` gives fixed streams: T0, cA0, κ_normal, noise and fault.
    - Every channel is always generated and then masked. Single-channel runs therefore share realizations with full runs, and a test checks this.
    - Adding a channel must take a new spawn index; never reorder the existing ones.
  - `metrics.run_metrics(…, disturbance_class)` uses class-specific success.
    - Normal: max|e| ≤ 1 °C and upper + lower saturation ≤ 1 %.
    - Fault: max|e| ≤ 5 °C.
  - `scenario.operating_points(cfg, include_extra)` returns nominal plus the phase 1d optima at ε = `scenario_epsilon`. It recomputes them with `solve_energy_opt`, not from CSV.
    - `extra_eval_margins` are evaluation-only and are not used in tuning.
  - **Seed discipline:** there are four disjoint sets in `[seeds]`, enforced by `SeedSettings.assert_disjoint()` and a test.
    - `train` (1000–1009): all tuning, and 3b memory building.
    - `val` (3000–3099): all selection, e.g. `margin_guard_C` and 3b configuration choices.
    - `test` (2000–2029): the **development test**. It was seen during phases 2–3a, so never select anything on it.
    - `final_test` (4000–4029): **untouched**. It is used once, for the final comparison only, via `--seeds final_test --final`.
    - Never tune or select on a test set.

- **Phase 3 supervisory layer** (`cstr.supervisor`):
  - Pipeline: supervisor → `SafetyLayer` → `Ramp` (rate limits) → PID (unchanged) → plant.
  - `run_supervised(op, pid, profiles, cfg, supervisor, predictor, safety, cls, log_dir)` drives the loop. With `supervisor=None` it is exactly phase 2 `run_pid`, which is the "fixed PID" baseline.
  - Supervisors implement `decide(obs) -> Decision | None`. They may override `decide_batch` for parallel API calls.
  - **Observation:**
    - Contains only measurable quantities: measured T, TK, T0 (TK and T0 use their own noise streams, indices 5 and 6), applied Q̇K, F/V, T_sp, PID saturation flags, trends and model-based predictions.
    - `FORBIDDEN_KEYS` (cA0, κ, concentrations, seed, fault) must never appear in it, and neither may time or seed fields. A test enforces this.
  - **Predictor:**
    - Uses steady states with nominal cA0.
    - Key identity: margin_°C(T0) = margin_°C,nom + (T0 − T0_nom), where margin_°C = −Q̇K/(ρ·Cp·VR·F/V).
    - The rail consists of the E-optimal points for each margin_°C, not the phase 1d kJ/h optima. At 2.8 °C it coincides with the nominal point.
  - **SafetyLayer:** applies bounds, then a margin guard (always on), then a production guard P̂ ≥ P_nom. The production guard is waived only while a safety trigger is active (margin_low or sat_long), and every waiver is logged. Proposals that fail a guard are projected to the nearest admissible grid point.
  - **Varying F/V and T_sp:** `SimBatch.F_V_t` and `T_sp_t` carry time-varying values, and metrics then use flow-weighted integrals. With constant values the old code path runs unchanged.
  - **Movement metrics:** `n_T_sp_changes`, `n_F_V_changes`, and `TV_T_sp` / `TV_F_V` (total absolute variation of the applied values).
- **Phase 3b LLM supervisor** (`supervisor/llm_agent.py`, `llm_prompt.py`, `memory.py`, config `[llm]`):
  - `LLMSupervisor` replaces only the decision function; PID, safety layer, ramp, triggers and decision times are unchanged.
  - Backends implement `complete(system, user, schema) -> dict`. `ClaudeCLIBackend` runs `claude -p` (the user's Claude plan, **no Anthropic API key**). `CallableBackend` is the fake used by tests; no test may call the CLI or an API. Ollama is planned as a later backend.
  - Isolation of `claude -p`: empty temp cwd, `--tools ""`, `--safe-mode`, `--strict-mcp-config`, `--no-session-persistence`, parent-session env vars stripped. A probe confirmed no CLAUDE.md, files, memory or git info reach the agent.
  - The user message is the `Observation` without `limits` (those are in the system prompt), rounded and key-sorted, so the cache key is deterministic.
  - `Decision.hold=True` keeps the current targets like `None` but logs rationale/meta. LLM errors become holds; `max_consecutive_errors` in a row raises `LLMUnavailable` instead of silently holding.
  - Memory is built deterministically from **train seeds only** (main rule + rule variants with larger targets, to cover the margin range).
  - **Budget-driven scope (decided 2026-12-12):** runs go through `claude -p` on the user's plan, about 200 calls per **5-hour usage window**, and the model stays Opus. Weekly usage is not the binding limit; it was about 15 % on 2026-12-12. The configuration is fixed before looking at val: memory on, effort low. There is no memory on/off comparison. On val the LLM runs only on the first `[llm] val_n_seeds` = 30 seeds (3000–3029), as a pre-final check, not a selection. Every paid run must use `--llm-max-calls`.
  - The response cache is shared between the normal and fault runs of a seed (user decision). Identical observations before a fault reuse the same answer.
  - Variability check (train 1000/1002, uncached rerun): individual decisions sometimes differ by one rail step, but run-level E differs by ≤ 0.03 kJ/mol B. One LLM run per seed is enough.
- **Phase 3c hybrid supervisor** (`supervisor/detector.py`, `supervisor/hybrid.py`, config `[hybrid]`, plan `docs/plan_hibrit.md`):
  - The rule runs by default. A fault detector (S1–S6, measurable signals only) moves a per-seed state machine OFF → ACTIVE → COOL. While ACTIVE, an advisor proposes only a target margin (A1, clipped to [guard, guard + 2] with a ±1 °C step limit), and the rule applies it through `decide_target`.
  - The LLM advisor is called on entry, at each periodic decision, and when a new signal appears (P1). Control-B (`FixedAdvisor`) is the no-LLM arm: guard + Δc.
  - The runner has optional hooks: `attach`, `monitor`, `uses_index`, `run_extras`. A supervisor without them takes the old code path bit for bit. Batch indices (not seeds) reach the hybrid only for per-seed state, never the LLM.
  - Fault ground truth (`profile.fault`) is used only offline (`detection_metrics`), never in the detector or the prompt.
  - New seed sets: `hybrid_calib` 5000–5059 (calibration), `hybrid_test` 6000–6059 (one-shot test). The four older sets count as seen.
  - The `det_*` thresholds and `control_b_delta_C` are placeholders until 3c-2 calibration. Then they are frozen before `hybrid_test`.
- **Phase 4 economic MPC** (`supervisor/mpc.py`, `supervisor/estimator.py`, config `[mpc]`, plan `docs/plan_mpc.md`):
  - Same slot as rule/LLM/hybrid: it picks the (F/V, T_sp) target, and the same safety layer, ramp, PID and decision times apply. It never forces decisions.
  - For each candidate it simulates PID + ramp + nominal plant (nominal cA0, κ = 1) over a 30-minute horizon, batched with the same `DiscretePID`, `Ramp` and `rk4_step`.
  - Objective: energy per mol B over the horizon plus a steady-state terminal term. Hard constraints: steady-state margin ≥ guard and P ≥ P_nom, the same definitions as the safety layer. Soft constraints: no predicted saturation and |e| ≤ e_max. There is a move penalty and a hold threshold.
  - Arms: `mpc_nom` (T0 = short measured mean, concentrations from the nominal steady state) and `mpc_ekf` (EKF on [cA, cB, T, TK, T0], updated every sample through the runner's `monitor` hook).
  - The runner's monitor signals now also carry the raw per-sample T/TK/T0 measurements and the previous applied Q̇K and F/V. Committed 3a/3b/3c results reproduce byte-for-byte.
  - Final comparison sets: 4000–4029 (with recorded LLM-3b) and 6000–6059 (with recorded hybrid). The `[mpc]` settings are fixed without looking at those sets. MPC logs are deterministic and gitignored.
- **Log policy (rule):**
  - Rule and hold logs are deterministic and reproducible, so they are gitignored.
  - **LLM logs are not reproducible. Never gitignore them; always write them compressed (`compress_logs=True` → `.jsonl.gz`) and commit them.** The same applies to the LLM `ResponseCache`.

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
- Phase 2 (PID, ε = 0.8):
  - The loop's time constants are 31–264 s. The true T/Q̇K response is SOPDT-like with θ ≈ 0, which makes SIMC-PID from the SOPDT model far too aggressive. SIMC-PI from the FOPDT model wins.
  - Tuned controller: PI with τc/θ = 2, Kc = 805 (kJ/h)/°C and Ti = 323 s.
  - Plain minimax over points is degenerate. The smallest-margin point keeps pushing toward ever slower tuning, so relative minimax is used and on-bound points (margin 0) are excluded.
  - Normal-class failures are all upper-bound (Q̇K = 0) saturation.
  - Safety is governed by the margin in T0 units, −Q̇K0/(ρ·Cp·VR·F/V). The threshold is about 2.8 °C, against a T0 envelope of ±2.5 °C.
  - Safe points on test seeds: nominal (97 %), pay_1500 (97 %), pay_1750 and pay_2000 (100 %). pay_1250 reaches 87 %.
  - Safe pay_1500 has E = 52.2 kJ/mol B against 51.0 at nominal, but 31 % higher production.
- Guard selection on val seeds (n = 100):
  - The most aggressive guard with ≥ 95 % success is **margin_guard_C = 2.0**: rule 100/100, ΔE −1.75 [−2.08, −1.41].
  - Guards 1.0 and 1.5 reach only 90 % and 91 %.
  - The fixed PID at nominal scores 89/100 on val, so its phase 2 "safe" verdict (n = 30) does not hold at n = 100.
  - On the development test with guard 2.0, the rule supervisor reaches 100 % with ΔE −1.79 [−2.34, −1.23].
- Phase 3a (development test seeds, ε = 0.8, rule supervisor re-tuned on train seeds):
  - margin_guard_C = 1.5 (current config), rule target 1.0: success 93 % (2/30, both from saturation), ΔE = −2.96 [−3.49, −2.41], P +16.5.
  - margin_guard_C = 2.0: 100 % success, ΔE −1.79 [−2.34, −1.23].
  - margin_guard_C = 2.5: ΔE −0.53, with a CI that includes 0.
  - Ten train seeds cannot resolve failure rates of about 5 %: every rule candidate scores 100 % on train, so selection simply picks the most aggressive one. Choosing the guard from test results would leak the test set; use separate validation seeds.
  - The rule supervisor is busy: about 65 decisions and about 45 T_sp and 40 F/V target changes per run. Expect a similar event rate when estimating LLM call counts.
