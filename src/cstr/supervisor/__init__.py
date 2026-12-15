"""Aşama 3 denetleyici katmanı: arayüz, güvenlik katmanı, tahminci, kayıt sistemi, kural tabanlı denetleyici."""
from pathlib import Path

from .base import FORBIDDEN_KEYS, Decision, HoldSupervisor, Observation, Supervisor
from .estimator import EKF
from .mpc import ClosedLoopPredictor, EconomicMPC, build_mpc
from .detector import SIGNALS, FaultDetector, detection_metrics
from .hybrid import FixedAdvisor, HybridSupervisor, LLMAdvisor, build_hybrid
from .llm_agent import CallableBackend, ClaudeCLIBackend, LLMSupervisor, LLMUnavailable, make_backend
from .llm_prompt import build_system_prompt, user_message
from .logging import ResponseCache, RunLogger, config_hash, llm_log_stats, read_log, stable_hash
from .predictor import Prediction, Predictor
from .rule_based import RuleSupervisor
from .runner import TRIGGERS, run_supervised
from .safety import Ramp, SafetyLayer, SafetyResult


def build(cfg, energy, P_nom):
    """Tahminci + güvenlik katmanı (config'ten)."""
    pr = Predictor(cfg.reactor, energy, P_nom, cfg.limits, cfg.safety_layer, cfg.supervisor)
    return pr, SafetyLayer(pr, cfg.safety_layer)


def build_llm(cfg, predictor, op0, root, backend=None, cache_mode: str | None = None,
              use_memory: bool | None = None, cache_path: str | None = None,
              max_calls: int | None = None) -> LLMSupervisor:
    """LLM denetleyici (config [llm]); backend verilmezse config'teki arka uç kurulur."""
    s = cfg.llm
    use_memory = s.use_memory if use_memory is None else use_memory
    mem, mem_hash = None, None
    if use_memory:
        mp = Path(root) / s.memory_path
        if not mp.exists():
            raise FileNotFoundError(f"{mp} yok: önce scripts/run_llm_build_memory.py çalıştırın")
        mem = mp.read_text(encoding="utf-8")
        mem_hash = stable_hash(mem)
    mode = s.cache_mode if cache_mode is None else cache_mode
    cache = None if mode == "off" else ResponseCache(Path(root) / (cache_path or s.cache_path), mode)
    return LLMSupervisor(backend or make_backend(s), build_system_prompt(cfg, predictor, op0, mem),
                         concurrency=s.concurrency, max_retries=s.max_retries, retry_wait_s=s.retry_wait_s,
                         max_consecutive_errors=s.max_consecutive_errors, cache=cache, memory_hash=mem_hash,
                         max_calls=max_calls)


__all__ = ["EKF", "ClosedLoopPredictor", "EconomicMPC", "build_mpc", "SIGNALS", "FaultDetector", "detection_metrics", "FixedAdvisor", "HybridSupervisor", "LLMAdvisor",
           "build_hybrid", "CallableBackend", "ClaudeCLIBackend", "LLMSupervisor", "LLMUnavailable", "make_backend",
           "build_system_prompt", "user_message", "build_llm", "llm_log_stats", "FORBIDDEN_KEYS", "Decision", "HoldSupervisor", "Observation", "Supervisor", "ResponseCache",
           "RunLogger", "config_hash", "read_log", "stable_hash", "Prediction", "Predictor", "RuleSupervisor",
           "TRIGGERS", "run_supervised", "Ramp", "SafetyLayer", "SafetyResult", "build"]
