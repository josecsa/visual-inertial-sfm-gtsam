"""Score dead reckoning, visual-only BA and visual-inertial BA on one simulated survey."""

from __future__ import annotations

import time

import gtsam
import numpy as np

from visfm.frontend import initial_sfm
from visfm.graph import (
    ImuParams,
    bundle_adjust,
    preintegrate,
    preintegration_params,
    visual_inertial_adjust,
)
from visfm.metrics import ate, rotation_rmse_deg
from visfm.simulation import Dataset, SimConfig, simulate
from visfm.vi_init import initialise


def dead_reckoning(data: Dataset, pims) -> np.ndarray:
    """IMU only, from the true initial state, with an uncalibrated (zero) bias."""
    state = gtsam.NavState(data.gt_poses[0], data.gt_velocities[0])
    out = [state.position()]
    for pim in pims:
        state = pim.predict(state, gtsam.imuBias.ConstantBias())
        out.append(state.position())
    return np.array(out)


def run(cfg: SimConfig | None = None, imu: ImuParams | None = None) -> dict:
    cfg = cfg or SimConfig()
    imu = imu or ImuParams(cfg.imu.gyro_sigma, cfg.imu.accel_sigma)
    data = simulate(cfg)
    gt = np.array([p.translation() for p in data.gt_poses])
    gt_R = [p.rotation().matrix() for p in data.gt_poses]
    res: dict = {"frames": len(data.frame_t), "seconds": float(data.frame_t[-1])}

    pims = preintegrate(data.imu_t, data.accel, data.gyro, data.frame_t,
                        preintegration_params(imu, 1.0 / cfg.imu_rate))  # fmt: skip

    dr = dead_reckoning(data, pims)
    res["imu_only"] = {"final_drift_m": float(np.linalg.norm(dr[-1] - gt[-1])),
                       "ate_rmse": float(np.sqrt(np.mean(np.sum((dr - gt) ** 2, 1))))}  # fmt: skip

    t0 = time.time()
    sfm = initial_sfm(data.observations, data.K)
    cPb = data.body_P_cam.inverse()
    body0 = [p.compose(cPb) for p in sfm.cam_poses]
    vba = bundle_adjust(data.observations, data.K, data.body_P_cam, body0, sfm.landmarks,
                        cfg.pixel_sigma)  # fmt: skip
    est = np.array([p.translation() for p in vba.poses])
    a = ate(est, gt, with_scale=True)
    res["vision_only"] = {"ate_rmse_sim3": a["ate_rmse"],
                          "rot_rmse_deg": rotation_rmse_deg([p.rotation().matrix() for p in vba.poses], gt_R),
                          "seconds": time.time() - t0}  # fmt: skip
    res["_traj_vision"] = a["aligned"]

    t0 = time.time()
    cam_ba = [p.compose(data.body_P_cam) for p in vba.poses]
    init = initialise(cam_ba, vba.landmarks, data.body_P_cam, pims)
    vi = visual_inertial_adjust(
        data.observations, data.K, data.body_P_cam, pims, init.poses, init.velocities,
        init.landmarks, imu=imu, pixel_sigma=cfg.pixel_sigma,
    )  # fmt: skip
    est = np.array([p.translation() for p in vi.poses])
    a = ate(est, gt, with_scale=False)
    vba_pos = np.array([p.translation() for p in vba.poses])
    gt_scale = np.linalg.norm(gt[-1] - gt[0]) / np.linalg.norm(vba_pos[-1] - vba_pos[0])
    up_est = vi.poses[0].rotation().matrix() @ [0, 0, 1]
    up_true = data.gt_poses[0].rotation().matrix() @ [0, 0, 1]
    vel = (a["R"] @ vi.velocities.T).T
    res["vision_imu"] = {
        "ate_rmse_se3": a["ate_rmse"],
        "scale_error_pct": 100 * a["scale_error"],
        "init_scale_error_pct": 100 * (init.scale / gt_scale - 1),
        "rot_rmse_deg": rotation_rmse_deg([p.rotation().matrix() for p in vi.poses], gt_R),
        "gravity_error_deg": float(np.degrees(np.arccos(np.clip(up_est @ up_true, -1, 1)))),
        "velocity_rmse": float(np.sqrt(np.mean(np.sum((vel - data.gt_velocities) ** 2, 1)))),
        "gyro_bias_error": float(np.linalg.norm(vi.bias.gyroscope() - data.gt_bias.gyroscope())),
        "accel_bias_error": float(np.linalg.norm(vi.bias.accelerometer() - data.gt_bias.accelerometer())),
        "seconds": time.time() - t0,
    }  # fmt: skip
    res["_traj_vi"] = a["aligned"]
    res["_traj_imu"] = dr
    res["_gt"] = gt
    return res
