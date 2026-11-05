import numpy as np

from visfm.auv import read_imu_dump, rotation_from_bearings
from visfm.geometry import rot_from_euler

MSG = """header: 
  seq: {seq}
  stamp: 
    secs: 1655807431
    nsecs: {ns}
  frame_id: ''
time_stamp: 
  secs: 9
  nsecs:         0
acc: [0.07, -0.12, 9.84]
gyro: [-0.001, 0.004, {gz}]
mag: [0.0, 0.0, 0.0]
temperature: 29.0
---
"""


def test_reads_ros_imu_dump(tmp_path):
    path = tmp_path / "imu.csv"
    path.write_text("".join(MSG.format(seq=i, ns=162287134 + 4000000 * i, gz=0.01 * i) for i in range(3)))
    log = read_imu_dump(path)
    np.testing.assert_allclose(log.t, [0.0, 0.004, 0.008], atol=1e-9)
    np.testing.assert_allclose(log.accel[0], [0.07, -0.12, 9.84])
    np.testing.assert_allclose(log.gyro[:, 2], [0.0, 0.01, 0.02])


def test_rotation_from_bearings_with_outliers():
    rng = np.random.default_rng(0)
    b0 = rng.normal(size=(200, 3)) + [0, 0, 3]
    b0 /= np.linalg.norm(b0, axis=1, keepdims=True)
    R = rot_from_euler(0.01, 0.02, 0.08)
    b1 = (R @ b0.T).T
    b1[:40] = rng.normal(size=(40, 3))  # 20% wrong matches
    b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
    R_est, inl = rotation_from_bearings(b0, b1)
    np.testing.assert_allclose(R_est, R, atol=1e-6)
    assert inl[40:].all() and not inl[:40].any()
