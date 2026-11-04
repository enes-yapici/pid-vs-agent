"""Aşama 3 denetleyici katmanı: arayüz, güvenlik katmanı, tahminci, kayıt sistemi, kural tabanlı denetleyici."""
from .base import FORBIDDEN_KEYS, Decision, HoldSupervisor, Observation, Supervisor
from .logging import ResponseCache, RunLogger, config_hash, read_log, stable_hash
from .predictor import Prediction, Predictor
from .rule_based import RuleSupervisor
from .runner import TRIGGERS, run_supervised
from .safety import Ramp, SafetyLayer, SafetyResult


def build(cfg, energy, P_nom):
    """Tahminci + güvenlik katmanı (config'ten)."""
    pr = Predictor(cfg.reactor, energy, P_nom, cfg.limits, cfg.safety_layer, cfg.supervisor)
    return pr, SafetyLayer(pr, cfg.safety_layer)


__all__ = ["FORBIDDEN_KEYS", "Decision", "HoldSupervisor", "Observation", "Supervisor", "ResponseCache",
           "RunLogger", "config_hash", "read_log", "stable_hash", "Prediction", "Predictor", "RuleSupervisor",
           "TRIGGERS", "run_supervised", "Ramp", "SafetyLayer", "SafetyResult", "build"]
