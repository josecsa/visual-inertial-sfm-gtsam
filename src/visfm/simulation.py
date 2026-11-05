"""Synthetic AUV survey: a smooth body trajectory in front of a textured wall, with a
250 Hz IMU and a 5 Hz camera. Every quantity has ground truth, so the estimators can be
scored exactly. The rates match the real vehicle (50 IMU samples per image)."""

from __future__ import annotations

from dataclasses import dataclass, field

import gtsam
import numpy as np

from visfm.geometry import GRAVITY, body_P_cam, rot_from_euler


@dataclass
class ImuNoise:
    gyro_sigma: float = 2e-3  # rad/s per sample
    accel_sigma: float = 2e-2  # m/s^2 per sample
    gyro_bias: tuple = (1.5e-3, -1.0e-3, 2.0e-3)  # rad/s
    accel_bias: tuple = (0.04, -0.03, 0.05)  # m/s^2


@dataclass
class SimConfig:
    duration: float = 60.0
    imu_rate: float = 250.0
    camera_rate: float = 5.0
    n_landmarks: int = 400
    pixel_sigma: float = 1.0
    image_size: tuple = (1280, 960)
    focal: float = 700.0
    seed: int = 0
    imu: ImuNoise = field(default_factory=ImuNoise)


@dataclass
class Dataset:
    """Everything an estimator may use, plus the ground truth it must not."""

    K: gtsam.Cal3_S2
    body_P_cam: gtsam.Pose3
    imu_t: np.ndarray  # (M,)
    accel: np.ndarray  # (M, 3) specific force in body frame
    gyro: np.ndarray  # (M, 3) angular rate in body frame
    frame_t: np.ndarray  # (N,)
    observations: list[dict[int, np.ndarray]]  # per frame: landmark id -> pixel (2,)
    # ground truth
    gt_poses: list[gtsam.Pose3]  # world-from-body at each frame
    gt_velocities: np.ndarray  # (N, 3)
    gt_landmarks: np.ndarray  # (L, 3)
    gt_bias: gtsam.imuBias.ConstantBias


def _trajectory(t: np.ndarray):
    """Body position and Z-Y-X euler angles. The vehicle sweeps sideways along the wall,
    changes depth and surges toward it, with gentle yaw, pitch and roll."""
    pos = np.stack(
        [
            0.8 * np.sin(2 * np.pi * t / 40.0),  # towards/away from the wall
            3.0 * np.sin(2 * np.pi * t / 60.0) + 0.6 * np.sin(2 * np.pi * t / 15.0),  # sideways
            -0.5 * t / 60.0 * 2 + 0.3 * np.sin(2 * np.pi * t / 20.0),  # depth
        ],
        axis=-1,
    )
    eul = np.stack(
        [
            0.05 * np.sin(2 * np.pi * t / 7.0),  # roll
            0.08 * np.sin(2 * np.pi * t / 11.0),  # pitch
            0.25 * np.sin(2 * np.pi * t / 30.0),  # yaw
        ],
        axis=-1,
    )
    return pos, eul


def _rotations(eul: np.ndarray) -> np.ndarray:
    return np.array([rot_from_euler(*e) for e in eul])


def _kinematics(t: np.ndarray, h: float = 1e-4):
    """Position, velocity, acceleration, rotation and body angular rate by central
    differences of the analytic trajectory."""
    p0, e0 = _trajectory(t)
    pp, ep = _trajectory(t + h)
    pm, em = _trajectory(t - h)
    vel = (pp - pm) / (2 * h)
    acc = (pp - 2 * p0 + pm) / h**2
    R0, Rp, Rm = _rotations(e0), _rotations(ep), _rotations(em)
    omega = np.empty_like(p0)
    for i in range(len(t)):
        dR = Rm[i].T @ Rp[i]  # body-frame rotation over 2h
        omega[i] = gtsam.Rot3.Logmap(gtsam.Rot3(dR)) / (2 * h)
    return p0, vel, acc, R0, omega


def simulate(cfg: SimConfig | None = None) -> Dataset:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    w, h = cfg.image_size
    K = gtsam.Cal3_S2(cfg.focal, cfg.focal, 0.0, w / 2, h / 2)
    bPc = body_P_cam()

    # wall at x = 7 m with 1 m of relief, spanning the sweep
    n = cfg.n_landmarks
    landmarks = np.stack(
        [rng.uniform(6.0, 7.0, n), rng.uniform(-8.0, 8.0, n), rng.uniform(-4.5, 3.5, n)], axis=1
    )

    imu_t = np.arange(0.0, cfg.duration, 1.0 / cfg.imu_rate)
    _, _, acc_w, R_wb, omega_b = _kinematics(imu_t)
    g_w = np.array([0.0, 0.0, -GRAVITY])
    specific = np.einsum("nji,nj->ni", R_wb, acc_w - g_w)  # R^T (a - g)
    noise = cfg.imu
    accel = specific + noise.accel_bias + rng.normal(0, noise.accel_sigma, specific.shape)
    gyro = omega_b + noise.gyro_bias + rng.normal(0, noise.gyro_sigma, omega_b.shape)

    step = int(round(cfg.imu_rate / cfg.camera_rate))
    frame_t = imu_t[::step]
    p_f, v_f, _, R_f, _ = _kinematics(frame_t)
    gt_poses = [gtsam.Pose3(gtsam.Rot3(R), p) for R, p in zip(R_f, p_f)]

    observations = []
    for wTb in gt_poses:
        cam = gtsam.PinholeCameraCal3_S2(wTb.compose(bPc), K)
        seen = {}
        for j, X in enumerate(landmarks):
            if cam.pose().transformTo(X)[2] < 0.5:
                continue
            uv = cam.project(X) + rng.normal(0, cfg.pixel_sigma, 2)
            if 0 <= uv[0] < w and 0 <= uv[1] < h:
                seen[j] = uv
        observations.append(seen)

    return Dataset(
        K=K,
        body_P_cam=bPc,
        imu_t=imu_t,
        accel=accel,
        gyro=gyro,
        frame_t=frame_t,
        observations=observations,
        gt_poses=gt_poses,
        gt_velocities=v_f,
        gt_landmarks=landmarks,
        gt_bias=gtsam.imuBias.ConstantBias(np.array(noise.accel_bias), np.array(noise.gyro_bias)),
    )
