import gtsam
import numpy as np
import pytest

from visfm.benchmark import run
from visfm.graph import ImuParams, preintegrate, preintegration_params
from visfm.simulation import SimConfig, simulate
from visfm.vi_init import initialise


def test_vi_initialisation_recovers_scale_and_gravity():
    data = simulate(SimConfig(duration=15.0))
    pims = preintegrate(data.imu_t, data.accel, data.gyro, data.frame_t,
                        preintegration_params(ImuParams(), 1 / 250))  # fmt: skip
    # an up-to-scale visual reconstruction: true camera poses, shrunk and turned
    s_true = 0.37
    T = gtsam.Pose3(gtsam.Rot3.Ypr(0.6, -0.3, 0.2), np.array([1.0, -2.0, 0.5]))
    cams = []
    for p in data.gt_poses:
        c = T.compose(p.compose(data.body_P_cam))
        cams.append(gtsam.Pose3(c.rotation(), s_true * c.translation()))
    init = initialise(cams, {}, data.body_P_cam, pims)
    assert init.scale == pytest.approx(1 / s_true, rel=0.2)
    up_est = init.poses[0].rotation().matrix().T @ [0, 0, 1]
    up_true = data.gt_poses[0].rotation().matrix().T @ [0, 0, 1]
    assert np.degrees(np.arccos(np.clip(up_est @ up_true, -1, 1))) < 2.0


@pytest.fixture(scope="module")
def short_run():
    return run(SimConfig(duration=20.0, seed=3))


def test_imu_makes_scale_observable(short_run):
    vi = short_run["vision_imu"]
    assert abs(vi["scale_error_pct"]) < 2.0
    assert vi["ate_rmse_se3"] < 0.05
    assert vi["gravity_error_deg"] < 0.5


def test_fusion_beats_each_sensor_alone(short_run):
    assert short_run["vision_imu"]["ate_rmse_se3"] < short_run["vision_only"]["ate_rmse_sim3"]
    assert short_run["vision_imu"]["ate_rmse_se3"] < short_run["imu_only"]["ate_rmse"]
