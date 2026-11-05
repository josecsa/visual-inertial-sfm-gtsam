Simulated 60 s survey, 300 frames at 5 Hz, IMU at 250 Hz, seeds [0, 1, 2] (mean ± std).

| Estimator | Alignment | ATE RMSE (m) | Scale error (%) | Rotation error (deg/frame) |
|---|---|---|---|---|
| IMU only (dead reckoning) | none | 245.702 ± 2.629 | n/a | n/a |
| Vision only, bundle adjustment | Sim(3) | 0.045 ± 0.001 | unobservable | 0.047 ± 0.001 |
| Vision + IMU, factor graph | SE(3) | 0.007 ± 0.002 | 0.292 ± 0.091 | 0.005 ± 0.000 |
