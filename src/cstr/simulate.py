"""solve_ivp sarmalayıcıları ve kararlı durum çözücüsü."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

from .model import STATE_NAMES, rhs
from .params import ReactorParams, SimSettings

InputFn = Callable[[float], np.ndarray]


@dataclass
class SimResult:
    t: np.ndarray        # (N,)   sa
    x: np.ndarray        # (N, 6) durumlar
    u: np.ndarray        # (N, 2) girdiler

    def final(self) -> dict[str, float]:
        return dict(zip(STATE_NAMES, self.x[-1]))


def simulate(
    x0: np.ndarray,
    u: np.ndarray | InputFn,
    p: ReactorParams,
    s: SimSettings,
    t_end: float | None = None,
) -> SimResult:
    """Sabit girdi dizisi ya da u(t) fonksiyonu ile simülasyon."""
    u_fn: InputFn = u if callable(u) else (lambda t, _u=np.asarray(u, float): _u)
    t_end = s.t_end if t_end is None else t_end
    t_eval = np.linspace(0.0, t_end, int(round(t_end / s.dt_out)) + 1)

    sol = solve_ivp(
        lambda t, x: rhs(t, x, u_fn(t), p),
        (0.0, t_end),
        np.asarray(x0, float),
        method=s.method,
        t_eval=t_eval,
        rtol=s.rtol,
        atol=s.atol,
    )
    if not sol.success:
        raise RuntimeError(f"solve_ivp başarısız: {sol.message}")

    u_hist = np.array([u_fn(ti) for ti in sol.t])
    return SimResult(t=sol.t, x=sol.y.T, u=u_hist)


def steady_state(u: np.ndarray, p: ReactorParams, guess: np.ndarray) -> np.ndarray:
    """rhs(x, u) = 0 çözümü."""
    x, info, ier, msg = fsolve(lambda x: rhs(0.0, x, u, p), guess, full_output=True, xtol=1e-12)
    if ier != 1:
        raise RuntimeError(f"fsolve yakınsamadı: {msg}")
    return x


def find_all_steady_states(u: np.ndarray, p: ReactorParams) -> list[np.ndarray]:
    """T için geniş bir başlangıç ızgarası tarayarak farklı kararlı durumları bulur."""
    found: list[np.ndarray] = []
    for T_guess in np.linspace(60.0, 250.0, 40):
        for cA_guess in (0.1, 1.0, 2.5, 4.5):
            guess = np.array([cA_guess, 0.5, 0.5, 0.5, T_guess, T_guess - 2])
            try:
                x = steady_state(u, p, guess)
            except RuntimeError:
                continue
            if np.any(x[:4] < -1e-9) or np.max(np.abs(rhs(0.0, x, u, p))) > 1e-6:
                continue
            if not any(np.allclose(x, f, atol=1e-4) for f in found):
                found.append(x)
    return sorted(found, key=lambda x: x[4])


def is_stable(x_ss: np.ndarray, u: np.ndarray, p: ReactorParams, eps: float = 1e-6) -> bool:
    """Sayısal Jacobian özdeğerleriyle yerel kararlılık."""
    n = len(x_ss)
    J = np.zeros((n, n))
    f0 = rhs(0.0, x_ss, u, p)
    for i in range(n):
        dx = np.zeros(n)
        dx[i] = eps * max(1.0, abs(x_ss[i]))
        J[:, i] = (rhs(0.0, x_ss + dx, u, p) - f0) / dx[i]
    return bool(np.all(np.linalg.eigvals(J).real < 0))
