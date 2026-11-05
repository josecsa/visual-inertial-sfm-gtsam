"""Factor graphs: visual bundle adjustment, and the same graph with IMU preintegration.

Variables: X(i) body pose, L(j) landmark, and for the visual-inertial graph V(i) velocity and
B(0) a constant IMU bias. Projection factors use the camera-on-body extrinsic, so both graphs
estimate body poses."""

from __future__ import annotations

from dataclasses import dataclass

import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, L, V, X

from visfm.geometry import GRAVITY


@dataclass
class ImuParams:
    gyro_sigma: float = 2e-3  # rad/s, per sample (white noise)
    accel_sigma: float = 2e-2  # m/s^2, per sample
    bias_prior_gyro: float = 1e-2  # rad/s, prior std on the constant gyro bias
    bias_prior_accel: float = 0.2  # m/s^2


def preintegration_params(imu: ImuParams, dt: float) -> gtsam.PreintegrationParams:
    p = gtsam.PreintegrationParams.MakeSharedU(GRAVITY)
    # discrete per-sample sigma -> continuous-time density expected by GTSAM
    p.setGyroscopeCovariance((imu.gyro_sigma**2 * dt) * np.eye(3))
    p.setAccelerometerCovariance((imu.accel_sigma**2 * dt) * np.eye(3))
    p.setIntegrationCovariance(1e-8 * np.eye(3))
    return p


def preintegrate(imu_t, accel, gyro, frame_t, params, bias=None):
    """One PreintegratedImuMeasurements per pair of consecutive frames."""
    bias = bias or gtsam.imuBias.ConstantBias()
    pims = []
    idx = np.searchsorted(imu_t, frame_t)
    for k in range(len(frame_t) - 1):
        pim = gtsam.PreintegratedImuMeasurements(params, bias)
        for m in range(idx[k], idx[k + 1]):
            t_next = imu_t[m + 1] if m + 1 < len(imu_t) else frame_t[k + 1]
            pim.integrateMeasurement(accel[m], gyro[m], t_next - imu_t[m])
        pims.append(pim)
    return pims


def _vision_factors(graph, observations, landmarks, K, body_P_cam, pixel_sigma, huber=1.345):
    noise = gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Huber.Create(huber),
        gtsam.noiseModel.Isotropic.Sigma(2, pixel_sigma),
    )
    for i, obs in enumerate(observations):
        for j, uv in obs.items():
            if j in landmarks:
                graph.add(gtsam.GenericProjectionFactorCal3_S2(
                    np.asarray(uv, float), noise, X(i), L(j), K, body_P_cam))  # fmt: skip


def _optimize(graph, values, max_iterations=100):
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(max_iterations)
    params.setRelativeErrorTol(1e-6)
    opt = gtsam.LevenbergMarquardtOptimizer(graph, values, params)
    result = opt.optimize()
    return result, graph.error(values), graph.error(result)


@dataclass
class Estimate:
    poses: list[gtsam.Pose3]  # world-from-body
    landmarks: dict[int, np.ndarray]
    velocities: np.ndarray | None = None
    bias: gtsam.imuBias.ConstantBias | None = None
    initial_error: float = 0.0
    final_error: float = 0.0


def bundle_adjust(observations, K, body_P_cam, poses, landmarks, pixel_sigma=1.0) -> Estimate:
    """Visual-only BA. Gauge: first pose fixed, and the first-to-last baseline length fixed,
    because monocular vision cannot observe scale."""
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    _vision_factors(graph, observations, landmarks, K, body_P_cam, pixel_sigma)
    graph.add(gtsam.PriorFactorPose3(X(0), poses[0], gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    n = len(poses)
    base = np.linalg.norm(poses[-1].translation() - poses[0].translation())
    graph.add(gtsam.RangeFactorPose3(X(0), X(n - 1), base, gtsam.noiseModel.Isotropic.Sigma(1, 1e-4)))
    for i, p in enumerate(poses):
        values.insert(X(i), p)
    for j, Xj in landmarks.items():
        values.insert(L(j), np.asarray(Xj, float))
    result, e0, e1 = _optimize(graph, values)
    return Estimate(
        [result.atPose3(X(i)) for i in range(n)],
        {j: result.atPoint3(L(j)) for j in landmarks},
        initial_error=e0,
        final_error=e1,
    )


def visual_inertial_adjust(observations, K, body_P_cam, pims, poses, velocities, landmarks,
                           bias=None, imu=None, pixel_sigma=1.0) -> Estimate:  # fmt: skip
    """Joint optimisation of projection factors and IMU preintegration factors. Gravity makes
    roll, pitch and scale observable, so only position and yaw need a prior (gauge)."""
    imu = imu or ImuParams()
    bias = bias or gtsam.imuBias.ConstantBias()
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    _vision_factors(graph, observations, landmarks, K, body_P_cam, pixel_sigma)
    graph.add(gtsam.PriorFactorPose3(X(0), poses[0],
              gtsam.noiseModel.Diagonal.Sigmas(np.array([1.0, 1.0, 1e-4, 1e-4, 1e-4, 1e-4]))))  # fmt: skip
    graph.add(gtsam.PriorFactorConstantBias(B(0), gtsam.imuBias.ConstantBias(),
              gtsam.noiseModel.Diagonal.Sigmas(np.r_[[imu.bias_prior_accel] * 3,
                                                     [imu.bias_prior_gyro] * 3])))  # fmt: skip
    for i, pim in enumerate(pims):
        graph.add(gtsam.ImuFactor(X(i), V(i), X(i + 1), V(i + 1), B(0), pim))
    for i, p in enumerate(poses):
        values.insert(X(i), p)
        values.insert(V(i), np.asarray(velocities[i], float))
    for j, Xj in landmarks.items():
        values.insert(L(j), np.asarray(Xj, float))
    values.insert(B(0), bias)
    result, e0, e1 = _optimize(graph, values)
    n = len(poses)
    return Estimate(
        [result.atPose3(X(i)) for i in range(n)],
        {j: result.atPoint3(L(j)) for j in landmarks},
        np.array([result.atVector(V(i)) for i in range(n)]),
        result.atConstantBias(B(0)),
        e0,
        e1,
    )
