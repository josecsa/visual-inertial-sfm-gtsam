"""Trajectory error after rigid or similarity alignment (Umeyama, 1991)."""

from __future__ import annotations

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool):
    """s, R, t minimising sum ||dst - (s R src + t)||^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def ate(est: np.ndarray, gt: np.ndarray, with_scale: bool) -> dict:
    """Absolute trajectory error (RMSE, metres) and the scale of the best alignment."""
    s, R, t = umeyama(est, gt, with_scale)
    aligned = (s * (R @ est.T)).T + t
    err = np.linalg.norm(aligned - gt, axis=1)
    out = {"ate_rmse": float(np.sqrt(np.mean(err**2))), "ate_max": float(err.max()), "R": R}
    if not with_scale:
        # scale error: how much the best similarity would still rescale the estimate
        out["scale_error"] = float(umeyama(est, gt, True)[0] - 1.0)
    return out | {"aligned": aligned}


def rotation_rmse_deg(est_R: list[np.ndarray], gt_R: list[np.ndarray]) -> float:
    """RMS of relative-rotation error between consecutive frames, in degrees."""
    errs = []
    for k in range(1, len(est_R)):
        de = est_R[k - 1].T @ est_R[k]
        dg = gt_R[k - 1].T @ gt_R[k]
        c = (np.trace(dg.T @ de) - 1) / 2
        errs.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
    return float(np.sqrt(np.mean(np.square(errs))))
