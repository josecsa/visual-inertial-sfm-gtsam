"""visfm benchmark --seeds 0 1 2 --out results"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from visfm.benchmark import run
from visfm.simulation import SimConfig

ROWS = [
    ("IMU only (dead reckoning)", "imu_only", "ate_rmse", None),
    ("Vision only, bundle adjustment", "vision_only", "ate_rmse_sim3", None),
    ("Vision + IMU, factor graph", "vision_imu", "ate_rmse_se3", "scale_error_pct"),
]


def _table(runs: list[dict]) -> str:
    def ms(vals):
        return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"

    lines = [
        "| Estimator | Alignment | ATE RMSE (m) | Scale error (%) | Rotation error (deg/frame) |",
        "|---|---|---|---|---|",
    ]
    for name, key, ate_key, scale_key in ROWS:
        align = {"imu_only": "none", "vision_only": "Sim(3)", "vision_imu": "SE(3)"}[key]
        ate = ms([r[key][ate_key] for r in runs])
        scale = (
            ms([abs(r[key][scale_key]) for r in runs])
            if scale_key
            else "unobservable"
            if key == "vision_only"
            else "n/a"
        )
        rot = ms([r[key]["rot_rmse_deg"] for r in runs]) if "rot_rmse_deg" in runs[0][key] else "n/a"
        lines.append(f"| {name} | {align} | {ate} | {scale} | {rot} |")
    return "\n".join(lines)


def _plot(r: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt = r["_gt"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for a, (i, j, lab) in zip(ax, [(1, 2, "side view: y vs depth"), (1, 0, "top view: y vs x")]):
        a.plot(gt[:, i], gt[:, j], color="black", lw=2, label="ground truth")
        a.plot(
            r["_traj_vision"][:, i],
            r["_traj_vision"][:, j],
            "--",
            color="#3b6fb6",
            label="vision only (Sim3 aligned)",
        )
        a.plot(
            r["_traj_vi"][:, i],
            r["_traj_vi"][:, j],
            color="#2e9e5b",
            lw=1,
            label="vision + IMU (SE3 aligned)",
        )
        a.set_title(lab)
        a.set_aspect("equal", "datalim")
        a.grid(alpha=0.3)
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="visfm")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark", help="simulated survey: IMU only vs vision vs vision+IMU")
    b.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    b.add_argument("--duration", type=float, default=60.0)
    b.add_argument("--out", default="results")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in args.seeds:
        r = run(SimConfig(seed=seed, duration=args.duration))
        runs.append(r)
        print(f"seed {seed}: " + json.dumps({k: v for k, v in r.items() if not k.startswith("_")}))
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]
    (out / "benchmark.json").write_text(json.dumps(clean, indent=2))
    md = (
        f"Simulated {clean[0]['seconds']:.0f} s survey, {clean[0]['frames']} frames at 5 Hz, "
        f"IMU at 250 Hz, seeds {args.seeds} (mean ± std).\n\n"
    )
    (out / "benchmark.md").write_text(md + _table(clean) + "\n")
    _plot(runs[0], out / "trajectory.png")
    print(_table(clean))


if __name__ == "__main__":
    main()
