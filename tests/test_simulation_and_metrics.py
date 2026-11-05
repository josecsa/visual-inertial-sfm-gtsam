import gtsam
import numpy as np

from visfm.geometry import rot_from_euler
from visfm.metrics import ate, umeyama
from visfm.simulation import ImuNoise, SimConfig, simulate


def test_noise_free_imu_integrates_to_ground_truth():
    data = simulate(SimConfig(duration=4.0, imu=ImuNoise(0, 0, (0, 0, 0), (0, 0, 0))))
    params = gtsam.PreintegrationParams.MakeSharedU(9.81)
    params.setAccelerometerCovariance(np.eye(3) * 1e-6)
    params.setGyroscopeCovariance(np.eye(3) * 1e-6)
    params.setIntegrationCovariance(np.eye(3) * 1e-8)
    pim = gtsam.PreintegratedImuMeasurements(params, gtsam.imuBias.ConstantBias())
    for k in range(10 * 50):  # 2 s = 10 frames
        pim.integrateMeasurement(data.accel[k], data.gyro[k], 1 / 250)
    state = pim.predict(gtsam.NavState(data.gt_poses[0], data.gt_velocities[0]),
                        gtsam.imuBias.ConstantBias())  # fmt: skip
    np.testing.assert_allclose(state.position(), data.gt_poses[10].translation(), atol=5e-3)
    np.testing.assert_allclose(state.velocity(), data.gt_velocities[10], atol=5e-3)


def test_observations_are_projections():
    data = simulate(SimConfig(duration=1.0, pixel_sigma=0.0))
    cam = gtsam.PinholeCameraCal3_S2(data.gt_poses[2].compose(data.body_P_cam), data.K)
    j, uv = next(iter(data.observations[2].items()))
    np.testing.assert_allclose(cam.project(data.gt_landmarks[j]), uv, atol=1e-9)
    assert all(len(o) > 50 for o in data.observations)


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    R = rot_from_euler(0.2, -0.1, 0.7)
    dst = (2.5 * (R @ src.T)).T + [1, 2, 3]
    s, R_est, t = umeyama(src, dst, with_scale=True)
    assert abs(s - 2.5) < 1e-9
    np.testing.assert_allclose(R_est, R, atol=1e-9)
    assert ate(src, dst, with_scale=True)["ate_rmse"] < 1e-9
    assert abs(ate(src * 2.5, dst, with_scale=False)["scale_error"]) < 1e-9
