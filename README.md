# visual-inertial-sfm-gtsam

Monocular structure from motion fused with an IMU in a GTSAM factor graph. Vision alone
recovers the trajectory only up to an unknown scale. Adding preintegrated IMU factors makes
scale and gravity observable, and the joint optimisation estimates the IMU bias as well.

![trajectory](results/trajectory.png)

## Results

The benchmark is a simulated 60 s survey of an underwater vehicle along a textured wall. The
camera runs at 5 Hz and the IMU at 250 Hz, which are the rates of the real vehicle. The IMU
has white noise and a constant bias, and pixels have 1 px noise. Results are the mean ± std
over 3 seeds (`make results`).

| Estimator | Alignment | ATE RMSE (m) | Scale error (%) | Rotation error (deg/frame) |
|---|---|---|---|---|
| IMU only (dead reckoning) | none | 245.702 ± 2.629 | n/a | n/a |
| Vision only, bundle adjustment | Sim(3) | 0.045 ± 0.001 | unobservable | 0.047 ± 0.001 |
| Vision + IMU, factor graph | SE(3) | **0.007 ± 0.002** | **0.29 ± 0.09** | **0.005 ± 0.000** |

- **IMU only.** An uncalibrated bias of 0.002 rad/s tilts the gravity estimate, and double
  integration turns that into hundreds of metres of drift within a minute.
- **Vision only.** The shape of the trajectory is good, but it can only be compared after a
  similarity alignment, because monocular vision does not know the scale.
- **Vision + IMU.** The error is 6× lower than vision only, with a rigid alignment and no
  scale correction. The fused estimate also recovers gravity to about 0.01°, the velocities
  within 2 mm/s RMS, and the gyro bias within 3×10⁻⁵ rad/s.

Per-seed numbers are in [results/benchmark.json](results/benchmark.json).

## Pipeline

| Step | Module | What it does |
|---|---|---|
| Simulation | `simulation.py` | Smooth 6-DoF trajectory, wall landmarks, IMU from the analytic kinematics (specific force and body rate), projections with noise. The camera-to-IMU lever arm is the one of the real vehicle. |
| Visual initialisation | `frontend.py` | Essential matrix and triangulation on the first pair with enough parallax. Every later frame gets PnP-RANSAC seeded with the previous pose, triangulation of new landmarks (minimum 4° ray angle, 2 px reprojection check), and a local bundle adjustment every 5 frames. |
| Visual BA | `graph.py` | `GenericProjectionFactorCal3_S2` with the camera-on-body extrinsic and a Huber loss. The gauge is fixed with a prior on the first pose and on the first-to-last baseline. |
| Visual-inertial initialisation | `vi_init.py` | Linear least squares for scale, gravity and every velocity from the preintegrated IMU deltas. The world is then rotated so that gravity points down. |
| Visual-inertial BA | `graph.py` | Projection factors plus `ImuFactor` between consecutive frames and one constant bias with a prior. Only position and yaw need a prior, because gravity fixes roll and pitch. |
| Metrics | `metrics.py` | ATE after Umeyama alignment (SE(3) or Sim(3)), scale error, and per-frame rotation error. |

The linear initialisation lands within about 13% of the true scale (`init_scale_error_pct` in
the JSON). The joint optimisation takes it from there to 0.3%.

## Real AUV data

This started as the LASMU project at ISEP (2022/23) with Sara Pereira. We used a recording from
an underwater vehicle in a test tank: the front camera at about 5 Hz and a 250 Hz IMU. That
version tracked SIFT features across frames and built a GTSAM graph, but the optimisation never
solved: GTSAM reported an indeterminate system. Two findings from rebuilding it:

1. **The graph was ill-posed by construction.** Landmarks seen in a single frame, and a gauge
   with no fixed scale, both make the linear system singular. That is the exact
   `IndeterminateSystemException` the 2022 report describes. The graphs in `graph.py` only add
   landmarks seen at least twice and fix the gauge explicitly.
2. **Camera and IMU do not agree in time.** The logs share no clock. The original code assumed
   frame *k* lines up with IMU samples 50*k* to 50*k*+50. Comparing the rotation each sensor sees
   shows that this is wrong. During the final turn the camera measures up to 16.6° per frame,
   while the gyro over the matching 0.2 s never exceeds 5.6°. Over the whole recording the camera
   sees 372° in total and the gyro 161°.

![camera vs gyro rotation](docs/auv_rotation.png)

For the plot, the camera rotation between consecutive frames comes from SIFT matches with a
rotation-only RANSAC. The essential matrix is degenerate at the very small baselines of the
near-static part of the recording. Fusing these logs first needs the camera timestamps, which
were not recorded, so the quantitative evaluation above uses simulation.

To reproduce the plot with the original recording (not included in this repository):

```bash
python scripts/auv_sync_check.py --video output.avi --imu imu.csv --out docs/auv_rotation.png
```

## Usage

```bash
pip install -e ".[dev]"
make results     # 3 seeds, about 3 minutes on a laptop CPU
make test
```

```python
from visfm.benchmark import run
from visfm.simulation import SimConfig

r = run(SimConfig(duration=30, seed=1))
print(r["vision_imu"]["ate_rmse_se3"], r["vision_imu"]["scale_error_pct"])
```

## What did not work

- **Incremental SfM without local bundle adjustment.** PnP on landmarks triangulated from
  2° rays drifted until PnP-RANSAC lost the track after about 200 frames on one of the seeds.
  A local BA every 5 frames over a 25-frame window fixed it, together with stricter
  triangulation.
- **Hard equality constraints for the anchors.** Fixing the window anchors with
  `NonlinearEqualityPose3` made each local BA take seconds. Tight priors give the same result
  in a fraction of the time.
- **Essential matrix on near-static frames.** On the real recording it returns spurious 180°
  rotations when the vehicle barely moves between frames. The rotation-only model above does not
  have that failure.

## Layout

```
src/visfm/
  simulation.py   synthetic survey with ground truth
  frontend.py     two-view init, PnP, triangulation, local BA
  graph.py        visual BA and visual-inertial BA (GTSAM)
  vi_init.py      scale, gravity and velocity initialisation
  metrics.py      ATE with SE(3)/Sim(3) alignment
  auv.py          readers for the AUV logs and the camera-vs-gyro check
  benchmark.py    one full run, all three estimators
  cli.py          visfm benchmark
scripts/auv_sync_check.py
```

## License

MIT, see [LICENSE](LICENSE).
