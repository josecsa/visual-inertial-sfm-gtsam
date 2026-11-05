"""Compare the rotation seen by the camera and by the gyro on the real AUV recording.

    python scripts/auv_sync_check.py --video output.avi --imu imu.csv --out docs/auv_rotation.png

The recording itself is not part of this repository.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from visfm.auv import (  # noqa: E402
    gyro_rotation_steps,
    read_gray_frames,
    read_imu_dump,
    visual_rotation_steps,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--imu", required=True)
    ap.add_argument("--rate", type=float, default=5.0, help="nominal camera rate (Hz)")
    ap.add_argument("--out", default="docs/auv_rotation.png")
    args = ap.parse_args()

    imu = read_imu_dump(args.imu)
    frames = read_gray_frames(args.video)
    vis = visual_rotation_steps(frames)
    gyr = gyro_rotation_steps(imu, len(frames), args.rate, 0.0)
    t = np.arange(len(frames)) / args.rate

    summary = {
        "frames": len(frames),
        "video_seconds_at_nominal_rate": len(frames) / args.rate,
        "imu_samples": len(imu.t),
        "imu_seconds": float(imu.t[-1]),
        "camera_total_rotation_deg": float(np.nansum(vis)),
        "gyro_total_rotation_deg": float(np.nansum(gyr)),
        "camera_peak_step_deg": float(np.nanmax(vis)),
        "gyro_peak_step_deg": float(np.nanmax(gyr)),
    }
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    ax[0].plot(t, vis, ".-", ms=3, lw=0.8, color="#3b6fb6", label="camera (SIFT bearings)")
    ax[0].plot(t, gyr, ".-", ms=3, lw=0.8, color="#d9822b", label="gyro, frame k at k/5 s")
    ax[0].set_ylabel("rotation per frame (deg)")
    ax[0].legend(frameon=False)
    ax[1].plot(t, np.nancumsum(vis), color="#3b6fb6")
    ax[1].plot(t, np.nancumsum(gyr), color="#d9822b")
    ax[1].set_ylabel("cumulative (deg)")
    ax[1].set_xlabel("time at the nominal 5 Hz (s)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)


if __name__ == "__main__":
    main()
