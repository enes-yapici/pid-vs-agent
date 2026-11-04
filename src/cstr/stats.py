"""Kıyas istatistikleri: Wilson güven aralığı ve eşleştirilmiş bootstrap."""
from __future__ import annotations

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def paired_bootstrap(diff, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Aynı tohumlardaki farkların ortalaması ve %(1−α) bootstrap güven aralığı."""
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
