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
class Config:
    reactor: ReactorParams
    nominal: Nominal
    sim: SimSettings
    limits: Limits
    steady_map: MapSettings
    energy: EnergySettings
    energy_opt: EnergyOptSettings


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
    )
