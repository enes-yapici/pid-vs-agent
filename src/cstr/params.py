"""TOML yapılandırmasını okuyup değiştirilemez dataclass'lara çevirir."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "vandevusse_engell_klatt.toml"


@dataclass(frozen=True)
class ReactorParams:
    # kinetik
    k10: float
    k20: float
    k30: float
    E1: float
    E2: float
    E3: float
    # termodinamik
    dH_AB: float
    dH_BC: float
    dH_AD: float
    rho: float
    Cp: float
    # reaktör / ceket
    kw: float
    AR: float
    VR: float
    mK: float
    CPK: float
    # besleme
    cA0: float
    T0: float


@dataclass(frozen=True)
class Nominal:
    F_V: float
    Q_K: float
    cA_ss: float
    cB_ss: float
    T_ss: float
    TK_ss: float


@dataclass(frozen=True)
class SimSettings:
    t_end: float
    dt_out: float
    method: str
    rtol: float
    atol: float
    initial_deviation: float
    tolerance: float


@dataclass(frozen=True)
class Limits:
    """Fiziksel girdi sınırları (Engell-Klatt)."""
    F_V_min: float
    F_V_max: float
    Q_K_min: float
    Q_K_max: float


@dataclass(frozen=True)
class MapSettings:
    F_V_n: int
    T_min: float
    T_max: float
    T_n: int
    Q_K_n: int
    T_scan_min: float
    T_scan_max: float
    T_scan_n: int


@dataclass(frozen=True)
class EnergySettings:
    T_amb: float
    epsilon: float


@dataclass(frozen=True)
class EnergyOptSettings:
    margins: tuple[float, ...]
    epsilons: tuple[float, ...]
    production_factor: float
    n_starts: int
    active_tol: float


@dataclass(frozen=True)
class ControlSettings:
    Ts: float
    dt_int: float
    duration: float
    noise_sigma: float
    deriv_N: float
    scenario_epsilon: float
    eval_margins: tuple[float, ...]
    extra_eval_margins: tuple[float, ...]
    tc_ratios: tuple[float, ...]
    tuning_lambda: float


@dataclass(frozen=True)
class IdentSettings:
    step: float
    duration: float
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class DisturbanceSettings:
    T0_ou_sigma: float
    T0_ou_tau: float
    T0_step_rate: float
    T0_step_amp: float
    T0_envelope: float
    cA0_ou_sigma: float
    cA0_ou_tau: float
    cA0_step_rate: float
    cA0_step_amp: float
    kappa_rate: float
    kappa_dur_min: float
    kappa_dur_max: float
    kappa_normal_min: float
    kappa_normal_max: float
    fault_t_min: float
    fault_t_max: float
    fault_cool_kappa_min: float
    fault_cool_kappa_max: float
    fault_cool_dur_min: float
    fault_cool_dur_max: float
    fault_pre_drop_min: float
    fault_pre_drop_max: float
    fault_pre_dur_min: float
    fault_pre_dur_max: float


@dataclass(frozen=True)
class SeedSettings:
    """train: ayar | val: seçim | test: geliştirme testi (2000–2029) | final_test: yalnız final kıyas (3b) |
    hybrid_calib: 3c kalibrasyonu | hybrid_test: 3c hipotez testi (tek sefer)."""
    train_start: int
    n_train: int
    test_start: int
    n_test: int
    val_start: int
    n_val: int
    final_test_start: int
    n_final_test: int
    hybrid_calib_start: int
    n_hybrid_calib: int
    hybrid_test_start: int
    n_hybrid_test: int

    @property
    def train(self) -> tuple[int, ...]:
        return tuple(range(self.train_start, self.train_start + self.n_train))

    @property
    def test(self) -> tuple[int, ...]:
        """Geliştirme testi (Aşama 2–3a'da kullanıldı)."""
        return tuple(range(self.test_start, self.test_start + self.n_test))

    @property
    def val(self) -> tuple[int, ...]:
        return tuple(range(self.val_start, self.val_start + self.n_val))

    @property
    def final_test(self) -> tuple[int, ...]:
        return tuple(range(self.final_test_start, self.final_test_start + self.n_final_test))

    @property
    def hybrid_calib(self) -> tuple[int, ...]:
        """Aşama 3c kalibrasyonu (dedektör eşikleri, Kontrol-B Δc, hibrit parametreleri)."""
        return tuple(range(self.hybrid_calib_start, self.hybrid_calib_start + self.n_hybrid_calib))

    @property
    def hybrid_test(self) -> tuple[int, ...]:
        """Aşama 3c hipotez testi — yalnız bir kez."""
        return tuple(range(self.hybrid_test_start, self.hybrid_test_start + self.n_hybrid_test))

    def sets(self) -> dict[str, tuple[int, ...]]:
        return {"train": self.train, "val": self.val, "test": self.test, "final_test": self.final_test,
                "hybrid_calib": self.hybrid_calib, "hybrid_test": self.hybrid_test}

    def assert_disjoint(self) -> None:
        S = self.sets()
        names = list(S)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                common = set(S[a]) & set(S[b])
                if common:
                    raise AssertionError(f"tohum kümeleri kesişiyor: {a} ∩ {b} = {sorted(common)[:5]}…")


@dataclass(frozen=True)
class SafetySettings:
    max_abs_err: float
    max_sat_frac: float
    min_success_rate: float
    fault_max_abs_err: float


@dataclass(frozen=True)
class SupervisorSettings:
    period: float
    cooldown: float
    win_short: float
    win_mid: float
    win_long: float
    meas_sigma_TK: float
    meas_sigma_T0: float
    trig_margin_C: float
    trig_sat_frac: float
    trig_err: float
    trig_T0_jump: float
    rail_c_min: float
    rail_c_max: float
    rail_c_step: float
    n_candidates: int


@dataclass(frozen=True)
class SafetyLayerSettings:
    F_V_min: float
    F_V_max: float
    T_sp_min: float
    T_sp_max: float
    rate_T_sp: float
    rate_F_V: float
    margin_guard_C: float
    production_guard: bool
    grid_dF_V: float
    grid_dT_sp: float
    T_window_min: float
    T_window_max: float


@dataclass(frozen=True)
class RuleSettings:
    target_C: tuple[float, ...]
    hyst_C: tuple[float, ...]
    boost_C: float
    guard_sensitivity: tuple[float, ...]


@dataclass(frozen=True)
class LLMSettings:
    backend: str
    claude_bin: str
    model: str
    effort: str
    timeout_s: float
    concurrency: int
    max_retries: int
    retry_wait_s: float
    max_consecutive_errors: int
    use_memory: bool
    memory_path: str
    cache_path: str
    cache_mode: str
    val_n_seeds: int


@dataclass(frozen=True)
class HybridSettings:
    """Aşama 3c: dedektör eşikleri (3c-2'de kalibre edilir), danışman durum makinesi, A1 eylem alanı, P1 çağrı
    politikası, Kontrol-B."""
    det_T0_drop_C: float
    det_T0_below_env_C: float
    det_sat_lo_frac: float
    det_sat_hi_frac: float
    det_err_C: float
    det_mismatch_C: float
    det_persist_n: int
    det_exit_frac: float
    t_clean_min: float
    t_cool_min: float
    cool_rate_C_per_min: float
    cool_step_min: float
    advice_span_C: float
    advice_max_step_C: float
    llm_period_min: float
    max_calls_per_episode: int
    control_b_delta_C: float
    use_memory: bool
    memory_path: str
    cache_path: str


@dataclass(frozen=True)
class MPCSettings:
    """Aşama 4: ekonomik MPC (öngörü ufku, arama ızgarası, cezalar) ve EKF gürültü ayarları."""
    horizon_min: float
    n_sub: int
    terminal_h: float
    grid_dF_V: float
    grid_dT_sp: float
    refine_dF_V: float
    refine_dT_sp: float
    refine_span_F_V: float
    refine_span_T_sp: float
    e_max_C: float
    sat_weight: float
    err_weight: float
    move_weight: float
    hold_eps: float
    ekf_q_conc: float
    ekf_q_T: float
    ekf_q_TK: float
    ekf_q_T0: float
    ekf_p0_conc: float
    ekf_p0_T: float
    ekf_p0_T0: float


@dataclass(frozen=True)
class Config:
    reactor: ReactorParams
    nominal: Nominal
    sim: SimSettings
    limits: Limits
    steady_map: MapSettings
    energy: EnergySettings
    energy_opt: EnergyOptSettings
    control: ControlSettings
    identification: IdentSettings
    disturbances: DisturbanceSettings
    seeds: SeedSettings
    safety: SafetySettings
    supervisor: SupervisorSettings
    safety_layer: SafetyLayerSettings
    rules: RuleSettings
    llm: LLMSettings
    hybrid: HybridSettings
    mpc: MPCSettings


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    reactor = ReactorParams(
        **raw["kinetics"], **raw["thermo"], **raw["reactor"], **raw["feed"]
    )
    return Config(
        reactor=reactor,
        nominal=Nominal(**raw["nominal"]),
        sim=SimSettings(**raw["simulation"]),
        limits=Limits(**raw["limits"]),
        steady_map=MapSettings(**raw["steady_map"]),
        energy=EnergySettings(**raw["energy"]),
        energy_opt=EnergyOptSettings(**{
            **raw["energy_opt"],
            "margins": tuple(raw["energy_opt"]["margins"]),
            "epsilons": tuple(raw["energy_opt"]["epsilons"]),
        }),
        control=ControlSettings(**{
            **raw["control"],
            "eval_margins": tuple(raw["control"]["eval_margins"]),
            "extra_eval_margins": tuple(raw["control"]["extra_eval_margins"]),
            "tc_ratios": tuple(raw["control"]["tc_ratios"]),
        }),
        identification=IdentSettings(**{**raw["identification"],
                                        "seeds": tuple(raw["identification"]["seeds"])}),
        disturbances=DisturbanceSettings(**raw["disturbances"]),
        seeds=SeedSettings(**raw["seeds"]),
        safety=SafetySettings(**raw["safety"]),
        supervisor=SupervisorSettings(**raw["supervisor"]),
        safety_layer=SafetyLayerSettings(**raw["safety_layer"]),
        rules=RuleSettings(target_C=tuple(raw["rules"]["target_C"]), hyst_C=tuple(raw["rules"]["hyst_C"]),
                           boost_C=raw["rules"]["boost_C"],
                           guard_sensitivity=tuple(raw["rules"]["guard_sensitivity"])),
        llm=LLMSettings(**raw["llm"]),
        hybrid=HybridSettings(**raw["hybrid"]),
        mpc=MPCSettings(**raw["mpc"]),
    )
