"""Initial structure and motion from 2D tracks: two-view initialisation with the essential
matrix, then PnP for every later frame and triangulation of new landmarks. The result is
up to an unknown scale, which is exactly what monocular vision can give."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cv2
import gtsam
import numpy as np
from gtsam.symbol_shorthand import L, X


@dataclass
class SfmResult:
    cam_poses: list[gtsam.Pose3]  # world-from-camera, world = first camera, arbitrary scale
    landmarks: dict[int, np.ndarray]


def _K(K: gtsam.Cal3_S2) -> np.ndarray:
    return K.K()


def _triangulate(P1, P2, x1, x2):
    X = cv2.triangulatePoints(P1, P2, x1.T.astype(float), x2.T.astype(float))
    return (X[:3] / X[3]).T


def _projection(K: np.ndarray, cTw: gtsam.Pose3) -> np.ndarray:
    return K @ cTw.matrix()[:3]


def _reproj(P, X, uv) -> float:
    x = P @ np.append(X, 1.0)
    return float(np.linalg.norm(x[:2] / x[2] - uv))


def _in_front(cam_poses, X, frames) -> bool:
    return all(cam_poses[f].transformTo(X)[2] > 0 for f in frames)


def initial_sfm(observations: list[dict[int, np.ndarray]], K: gtsam.Cal3_S2, min_parallax_px=40.0,
                reproj_px=6.0, local_ba_every=5, local_ba_window=25) -> SfmResult:  # fmt: skip
    Km = _K(K)
    obs0 = observations[0]
    # 1. second view: first frame with enough median parallax to frame 0
    second = None
    for f in range(1, len(observations)):
        common = sorted(set(obs0) & set(observations[f]))
        if len(common) < 30:
            break
        par = np.median([np.linalg.norm(obs0[j] - observations[f][j]) for j in common])
        if par > min_parallax_px:
            second = f
            break
    if second is None:
        raise RuntimeError("not enough parallax to initialise")

    common = sorted(set(obs0) & set(observations[second]))
    x0 = np.array([obs0[j] for j in common])
    x1 = np.array([observations[second][j] for j in common])
    E, mask = cv2.findEssentialMat(x0, x1, Km, cv2.RANSAC, 0.999, 1.0)
    _, R, t, mask = cv2.recoverPose(E, x0, x1, Km, mask=mask)
    c1Tw = gtsam.Pose3(gtsam.Rot3(R), t.ravel())  # camera-from-world, world = camera 0
    poses: dict[int, gtsam.Pose3] = {0: gtsam.Pose3(), second: c1Tw.inverse()}
    X = _triangulate(_projection(Km, gtsam.Pose3()), _projection(Km, c1Tw), x0, x1)
    landmarks = {j: X[k] for k, j in enumerate(common) if mask[k] and _in_front(poses, X[k], (0, second))}

    # 2. every other frame: PnP on known landmarks, then triangulate what became visible
    order = list(range(1, len(observations)))
    order.remove(second)
    for f in order:
        obs = observations[f]
        ids = [j for j in obs if j in landmarks]
        if len(ids) < 8:
            raise RuntimeError(f"frame {f}: lost track ({len(ids)} known landmarks)")
        # start from the previous frame's pose: consecutive frames are 0.2 s apart
        prev = poses[max(g for g in poses if g < f)].inverse()
        rvec0 = cv2.Rodrigues(prev.rotation().matrix())[0]
        tvec0 = prev.translation().reshape(3, 1)
        obj = np.array([landmarks[j] for j in ids])
        img = np.array([obs[j] for j in ids])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, Km, None, rvec0.copy(), tvec0.copy(), useExtrinsicGuess=True,
            reprojectionError=reproj_px, iterationsCount=300, flags=cv2.SOLVEPNP_ITERATIVE,
        )  # fmt: skip
        if not ok or inl is None or len(inl) < 8:
            raise RuntimeError(f"frame {f}: PnP failed")
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl[:, 0]], img[inl[:, 0]], Km, None, rvec, tvec)
        cTw = gtsam.Pose3(gtsam.Rot3(cv2.Rodrigues(rvec)[0]), tvec.ravel())
        poses[f] = cTw.inverse()
        _triangulate_new(f, observations, poses, landmarks, Km)
        if f % local_ba_every == 0:
            _local_ba(observations, poses, landmarks, K, f, window=local_ba_window)

    return SfmResult([poses[f] for f in range(len(observations))], landmarks)


def _local_ba(observations, poses, landmarks, K, f, window, pixel_sigma=1.0):
    """Bundle-adjust the last `window` posed frames and the landmarks they see. Older frames
    that see those landmarks enter as fixed anchors, which keeps the scale from drifting."""
    active = [g for g in sorted(poses) if g <= f][-window:]
    seen = Counter(j for g in active for j in observations[g] if j in landmarks)
    lms = {j for j, c in seen.items() if c >= 2}  # single-view landmarks are indeterminate
    anchors = [g for g in sorted(poses) if g < active[0] and lms & observations[g].keys()][-window:]
    if not anchors:
        anchors = active[:2]
    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    noise = gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Huber.Create(1.345), gtsam.noiseModel.Isotropic.Sigma(2, pixel_sigma)
    )
    frames = sorted(set(active) | set(anchors))
    for g in frames:
        values.insert(X(g), poses[g])
        for j, uv in observations[g].items():
            if j in lms:
                graph.add(gtsam.GenericProjectionFactorCal3_S2(np.asarray(uv, float), noise, X(g), L(j), K))
    for g in anchors:
        graph.add(gtsam.PriorFactorPose3(X(g), poses[g], gtsam.noiseModel.Isotropic.Sigma(6, 1e-5)))
    for j in lms:
        values.insert(L(j), np.asarray(landmarks[j], float))
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(15)
    result = gtsam.LevenbergMarquardtOptimizer(graph, values, params).optimize()
    for g in active:
        if g not in anchors:
            poses[g] = result.atPose3(X(g))
    for j in lms:
        landmarks[j] = result.atPoint3(L(j))


def _triangulate_new(f, observations, poses, landmarks, Km, min_angle_deg=4.0, max_px=2.0):
    """Triangulate landmarks seen in frame f and in an earlier posed frame with enough angle."""
    obs = observations[f]
    new = [j for j in obs if j not in landmarks]
    if not new:
        return
    Pf = _projection(Km, poses[f].inverse())
    cf = poses[f].translation()
    for j in new:
        for g in range(f - 1, -1, -1):  # newest earlier frame that gives enough angle
            if g not in poses or j not in observations[g]:
                continue
            Pg = _projection(Km, poses[g].inverse())
            X = _triangulate(Pg, Pf, observations[g][j][None], obs[j][None])[0]
            a, b = X - poses[g].translation(), X - cf
            ang = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))
            if (
                ang >= min_angle_deg
                and _in_front(poses, X, (g, f))
                and _reproj(Pg, X, observations[g][j]) < max_px
                and _reproj(Pf, X, obs[j]) < max_px
            ):
                landmarks[j] = X
                break
