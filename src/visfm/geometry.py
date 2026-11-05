"""Rigid-body helpers shared by the simulator, front end and metrics."""

from __future__ import annotations

import gtsam
import numpy as np

GRAVITY = 9.81


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rot_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """World-from-body rotation, Z-Y-X convention (yaw about world z first)."""
    return gtsam.Rot3.Ypr(yaw, pitch, roll).matrix()


def pose(R: np.ndarray, t: np.ndarray) -> gtsam.Pose3:
    return gtsam.Pose3(gtsam.Rot3(np.asarray(R, dtype=float)), np.asarray(t, dtype=float))


# Camera mounted on the body (IMU) frame looking forward along body +x, image x to the
# right (body -y) and image y down (body -z). The lever arm is the one of the AUV the
# original project used (camera 31 cm ahead of the IMU, 19 cm above it).
BODY_R_CAM = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
BODY_T_CAM = np.array([0.31172, -0.025, 0.19])


def body_P_cam() -> gtsam.Pose3:
    return pose(BODY_R_CAM, BODY_T_CAM)
