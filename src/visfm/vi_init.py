"""Visual-inertial initialisation: recover the metric scale, the gravity direction and the
velocities that make an up-to-scale visual trajectory agree with IMU preintegration.

For consecutive frames i, j with preintegrated (dR, dv, dp) and body rotations R_i from vision:

    s (c_j - c_i) - v_i dt - 1/2 g dt^2 = R_i dp - (R_wc_j - R_wc_i) t_cb
    v_j - v_i - g dt                    = R_i dv

with c the camera centres from vision and t_cb the body origin seen from the camera. Both are
linear in (s, g, v). The system is solved once, then again with |g| fixed to 9.81 m/s^2.
"""

from __future__ import annotations

from dataclasses import dataclass

import gtsam
import numpy as np

from visfm.geometry import GRAVITY


@dataclass
class ViInit:
    scale: float
    gravity: np.ndarray  # in the visual world frame, before alignment
    poses: list[gtsam.Pose3]  # world-from-body, metric, z up
    velocities: np.ndarray
    landmarks: dict[int, np.ndarray]


def _solve(cam_poses, body_P_cam, pims, gravity=None):
    n = len(cam_poses)
    t_cb = body_P_cam.inverse().translation()
    R_cb = body_P_cam.inverse().rotation().matrix()
    n_unk = 1 + 3 * n + (3 if gravity is None else 0)
    rows, rhs = [], []
    for i, pim in enumerate(pims):
        j = i + 1
        dt = pim.deltaTij()
        Rwc_i, Rwc_j = cam_poses[i].rotation().matrix(), cam_poses[j].rotation().matrix()
        R_i = Rwc_i @ R_cb
        ci, cj = cam_poses[i].translation(), cam_poses[j].translation()
        A = np.zeros((6, n_unk))
        b = np.zeros(6)
        A[:3, 0] = cj - ci
        A[:3, 1 + 3 * i : 4 + 3 * i] = -dt * np.eye(3)
        b[:3] = R_i @ pim.deltaPij() - (Rwc_j - Rwc_i) @ t_cb
        A[3:, 1 + 3 * j : 4 + 3 * j] = np.eye(3)
        A[3:, 1 + 3 * i : 4 + 3 * i] = -np.eye(3)
        b[3:] = R_i @ pim.deltaVij()
        if gravity is None:
            A[:3, -3:] = -0.5 * dt**2 * np.eye(3)
            A[3:, -3:] = -dt * np.eye(3)
        else:
            b[:3] += 0.5 * dt**2 * gravity
            b[3:] += dt * gravity
        rows.append(A)
        rhs.append(b)
    x, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
    s, v = x[0], x[1 : 1 + 3 * n].reshape(n, 3)
    g = gravity if gravity is not None else x[-3:]
    return s, g, v


def _rotation_to_z_down(g: np.ndarray) -> np.ndarray:
    """Rotation taking the direction of g onto -z (smallest such rotation)."""
    a = g / np.linalg.norm(g)
    b = np.array([0.0, 0.0, -1.0])
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def initialise(cam_poses: list[gtsam.Pose3], landmarks: dict, body_P_cam: gtsam.Pose3, pims) -> ViInit:
    s, g, _ = _solve(cam_poses, body_P_cam, pims)
    if s <= 0:
        raise RuntimeError(f"visual-inertial initialisation failed (scale {s:.3f})")
    g = g / np.linalg.norm(g) * GRAVITY
    s, g, v = _solve(cam_poses, body_P_cam, pims, gravity=g)

    R = _rotation_to_z_down(g)
    cPb = body_P_cam.inverse()
    poses = []
    for cp in cam_poses:
        scaled = gtsam.Pose3(cp.rotation(), s * cp.translation())
        wTb = scaled.compose(cPb)
        poses.append(gtsam.Pose3(gtsam.Rot3(R @ wTb.rotation().matrix()), R @ wTb.translation()))
    return ViInit(
        scale=float(s),
        gravity=g,
        poses=poses,
        velocities=(R @ v.T).T,
        landmarks={j: R @ (s * np.asarray(X)) for j, X in landmarks.items()},
    )
