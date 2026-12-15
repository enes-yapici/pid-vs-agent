"""Genişletilmiş Kalman filtresi (Aşama 4, MPC-EKF kolu). Plan: docs/plan_mpc.md §3.

Durum z = [cA, cB, T, TK, T0] (tohum başına; vektörize). T0 (besleme/giriş sıcaklığı) rastgele yürüyüş.
Ölçüm y = [T, TK, T0] (gürültülü; σ'lar config'ten). Girdi: [k−1, k] aralığında uygulanan F/V ve Q̇K.
Model: cstr.model.rhs_batch (tek doğruluk kaynağı) NOMİNAL cA0 ile; cC, cD dinamiğe geri beslemediği için durumda yok.
Ayrıklaştırma: Ts boyunca n_sub adımlı RK4 (runner ile aynı rk4_step). Jacobian sonlu farkla (tek toplu çağrı),
kovaryans güncellemesi Joseph formunda (simetrik, pozitif yarı tanımlı kalır).
YALNIZCA ölçülebilir büyüklükler kullanılır: cA0, κ, gerçek durumlar, tohum ve arıza bilgisi girmez.
"""
from __future__ import annotations

import numpy as np

from ..closed_loop import rk4_step

NZ = 5
H = np.array([[0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]], float)
EPS = np.array([1e-4, 1e-4, 1e-3, 1e-3, 1e-3])


class EKF:
    def __init__(self, p, ms, Ts: float, sigma_T: float, sigma_TK: float, sigma_T0: float, n_sub: int = 10):
        self.p, self.Ts, self.n_sub = p, Ts, n_sub
        q = np.array([ms.ekf_q_conc, ms.ekf_q_conc, ms.ekf_q_T, ms.ekf_q_TK, ms.ekf_q_T0])
        self.Q = np.diag(q ** 2)
        self.R = np.diag(np.array([sigma_T, sigma_TK, sigma_T0], float) ** 2)
        self.P0 = np.diag(np.array([ms.ekf_p0_conc, ms.ekf_p0_conc, ms.ekf_p0_T, ms.ekf_p0_T, ms.ekf_p0_T0]) ** 2)
        self.z = None
        self.P = None

    # --- model -----------------------------------------------------------------------------
    def f(self, z: np.ndarray, F_V, Q_K) -> np.ndarray:
        """Bir örnek (Ts) ileri; z: (..., 5). F_V, Q_K: (n,) -> z'nin önde gelen eksenine yayınlanır."""
        z = np.asarray(z, float)
        shape = (-1,) + (1,) * (z.ndim - 2)
        F_V = np.asarray(F_V, float).reshape(shape)
        Q_K = np.asarray(Q_K, float).reshape(shape)
        zero = np.zeros(z.shape[:-1])
        x = np.stack([z[..., 0], z[..., 1], zero, zero, z[..., 2], z[..., 3]], axis=-1)
        T0 = z[..., 4]
        h = self.Ts / self.n_sub
        for _ in range(self.n_sub):
            x = rk4_step(x, h, F_V, Q_K, T0, self.p.cA0, self.p)
        return np.stack([x[..., 0], x[..., 1], x[..., 4], x[..., 5], T0], axis=-1)

    # --- filtre ----------------------------------------------------------------------------
    def init(self, z0: np.ndarray):
        z0 = np.asarray(z0, float)
        self.z = z0.copy()
        self.P = np.tile(self.P0, (z0.shape[0], 1, 1))

    def step(self, y: np.ndarray, F_V_prev, Q_K_prev) -> np.ndarray:
        """Öngörü (önceki girdilerle) + ölçüm güncellemesi. y: (n, 3) = [T, TK, T0] ölçümleri."""
        z, P = self.z, self.P
        n = z.shape[0]
        Z = z[:, None, :] + np.diag(EPS)[None, :, :]                 # (n, 5 pertürbasyon, 5)
        fz = self.f(z, F_V_prev, Q_K_prev)
        fZ = self.f(Z, F_V_prev, Q_K_prev)
        F = np.transpose((fZ - fz[:, None, :]) / EPS[None, :, None], (0, 2, 1))   # F[i, satır, sütun] = ∂f/∂z
        P = F @ P @ np.transpose(F, (0, 2, 1)) + self.Q
        z = fz
        S = H @ P @ H.T + self.R                                     # (n, 3, 3)
        K = P @ H.T @ np.linalg.inv(S)                               # (n, 5, 3)
        innov = np.asarray(y, float) - z @ H.T
        z = z + np.einsum("nij,nj->ni", K, innov)
        IKH = np.eye(NZ)[None] - K @ H
        P = IKH @ P @ np.transpose(IKH, (0, 2, 1)) + K @ self.R @ np.transpose(K, (0, 2, 1))
        z[:, :2] = np.maximum(z[:, :2], 0.0)                         # konsantrasyonlar negatif olamaz
        self.z, self.P = z, 0.5 * (P + np.transpose(P, (0, 2, 1)))
        self.last_innov = innov
        return self.z
