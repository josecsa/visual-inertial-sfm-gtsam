"""Readers and checks for the real AUV recording: a text dump of ROS `lsa_auv_msgs/Imu`
messages (250 Hz) and the front camera video (about 5 Hz).

The recording has no shared clock between camera and IMU, so before fusing them this module
compares the rotation each sensor sees: the gyro integrated over a frame interval against the
rotation between consecutive frames from matched SIFT bearings. At 5 Hz the vehicle moves a
few millimetres between frames while the walls are metres away, so a rotation-only model is
used: the essential matrix is degenerate at that baseline and returns spurious 180 degree
solutions on the near-static part of the recording."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Front camera intrinsics and distortion (plumb bob) from the vehicle calibration.
CAMERA_MATRIX = np.array(
    [[1110.344126, -0.598042, 1039.193868], [0.0, 1107.604563, 796.997243], [0.0, 0.0, 1.0]]
)
DISTORTION = np.array([-0.338651, 0.142042, -0.000232, 0.000173, -0.030265])

_STAMP = re.compile(r"header:\s*\n\s*seq:\s*\d+\s*\n\s*stamp:\s*\n\s*secs:\s*(\d+)\s*\n\s*nsecs:\s*(\d+)")
_VEC = r":\s*\[([^\]]+)\]"


@dataclass
class ImuLog:
    t: np.ndarray  # seconds from the first message
    accel: np.ndarray  # (M, 3) m/s^2
    gyro: np.ndarray  # (M, 3) rad/s


def read_imu_dump(path: str | Path) -> ImuLog:
    """Parse `rostopic echo` style output: blocks separated by '---'."""
    text = Path(path).read_text()
    raw = np.array(_STAMP.findall(text), dtype=np.int64).reshape(-1, 2)
    # subtract whole seconds before converting, so float64 keeps nanosecond resolution
    stamps = (raw[:, 0] - raw[0, 0]) + (raw[:, 1] - raw[0, 1]) * 1e-9
    acc = np.array([[float(v) for v in m.split(",")] for m in re.findall("acc" + _VEC, text)])
    gyr = np.array([[float(v) for v in m.split(",")] for m in re.findall("gyro" + _VEC, text)])
    if not (len(stamps) == len(acc) == len(gyr)):
        raise ValueError(f"inconsistent dump: {len(stamps)} stamps, {len(acc)} acc, {len(gyr)} gyro")
    return ImuLog(stamps, acc, gyr)


def read_gray_frames(path: str | Path) -> list[np.ndarray]:
    video = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    return frames


def _kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R minimising sum ||b - R a|| for unit bearings (rows)."""
    U, _, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def rotation_from_bearings(b0, b1, threshold_deg=0.3, iterations=300, seed=0):
    """RANSAC rotation between two sets of matched unit bearings, and its inlier mask."""
    rng = np.random.default_rng(seed)
    cos_thr = np.cos(np.radians(threshold_deg))
    best = np.zeros(len(b0), bool)
    for _ in range(iterations):
        idx = rng.choice(len(b0), 2, replace=False)
        R = _kabsch(b0[idx], b1[idx])
        inl = np.einsum("ij,ij->i", (R @ b0.T).T, b1) > cos_thr
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 3:
        return None, best
    return _kabsch(b0[best], b1[best]), best


def _bearings(pts: np.ndarray) -> np.ndarray:
    x = cv2.undistortPoints(pts.reshape(-1, 1, 2), CAMERA_MATRIX, DISTORTION).reshape(-1, 2)
    b = np.c_[x, np.ones(len(x))]
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def visual_rotation_steps(frames, ratio=0.75, min_inliers=30) -> np.ndarray:
    """Rotation angle (deg) between each pair of consecutive frames, NaN when fewer than
    `min_inliers` matches support it. Entry k is the rotation from frame k-1 to frame k."""
    sift = cv2.SIFT_create(3000)
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
    out = np.full(len(frames), np.nan)
    prev = None
    for k, img in enumerate(frames):
        kp, des = sift.detectAndCompute(img, None)
        if prev is not None and des is not None and prev[1] is not None and len(des) > 1:
            kp0, des0 = prev
            good = [m for m, n in matcher.knnMatch(des0, des, k=2) if m.distance < ratio * n.distance]
            if len(good) >= min_inliers:
                b0 = _bearings(np.float32([kp0[m.queryIdx].pt for m in good]))
                b1 = _bearings(np.float32([kp[m.trainIdx].pt for m in good]))
                R, inl = rotation_from_bearings(b0, b1)
                if R is not None and inl.sum() >= min_inliers:
                    out[k] = np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
        prev = (kp, des)
    return out


def gyro_rotation_steps(imu: ImuLog, n_frames: int, rate: float, offset: float) -> np.ndarray:
    """Gyro rotation angle (deg) over each frame interval, for frame k at time k/rate + offset."""
    out = np.full(n_frames, np.nan)
    dt = np.diff(imu.t, append=imu.t[-1])
    for k in range(1, n_frames):
        m = (imu.t >= (k - 1) / rate + offset) & (imu.t < k / rate + offset)
        if m.any():
            out[k] = np.degrees(np.linalg.norm((imu.gyro[m] * dt[m, None]).sum(0)))
    return out
