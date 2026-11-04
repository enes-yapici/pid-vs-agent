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
    train_start: int
    n_train: int
    test_start: int
    n_test: int

    @property
    def train(self) -> tuple[int, ...]:
        return tuple(range(self.train_start, self.train_start + self.n_train))

    @property
    def test(self) -> tuple[int, ...]:
        return tuple(range(self.test_start, self.test_start + self.n_test))


@dataclass(frozen=True)
class SafetySettings:
    max_abs_err: float
    max_sat_frac: float
    min_success_rate: float
    fault_max_abs_err: float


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
    )
