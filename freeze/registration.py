"""Feature matching, RANSAC and ICP.

The paper registers with an off-the-shelf correspondence RANSAC and refines with ICP, without
giving parameters. Both are written out here in NumPy, instead of calling Open3D, so that
every hypothesis and every ICP iterate can be recorded. The recorded trace feeds the
visualisation export (`scripts/export_registration.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .geometry import kabsch, transform


def match(model_desc: np.ndarray, scene_desc: np.ndarray) -> np.ndarray:
    """Nearest neighbour in descriptor space, model -> scene (paper: query to target).

    Returns (N_model, 2) pairs [model_index, scene_index].
    """
    d2 = (model_desc ** 2).sum(1)[:, None] + (scene_desc ** 2).sum(1)[None] - 2 * model_desc @ scene_desc.T
    nn = np.argmin(d2, axis=1)
    return np.stack([np.arange(len(model_desc)), nn], 1)


@dataclass
class Hypothesis:
    trial: int          # index of the sample that produced it
    T: np.ndarray       # model -> scene
    inliers: int


@dataclass
class RansacResult:
    T: np.ndarray                     # refit on the inliers of the best hypothesis
    inliers: np.ndarray               # boolean over correspondences
    best: Hypothesis
    trials: int
    history: list[Hypothesis] = field(default_factory=list)   # in the order tried


def ransac(src: np.ndarray, dst: np.ndarray, threshold: float, iters: int = 100_000, batch: int = 2_000,
           edge_ratio: float = 0.9, confidence: float = 0.999, seed: int = 0, keep_first: int = 24) -> RansacResult:
    """Correspondence RANSAC on paired points src[i] <-> dst[i].

    Hypotheses come from 3 random correspondences, after a pairwise edge-length check (as in
    Open3D's CorrespondenceCheckerBasedOnEdgeLength). The number of trials adapts to the best
    inlier ratio for the requested confidence. `history` keeps the first `keep_first` valid
    hypotheses and every new best, in the order they were tried.
    """
    rng = np.random.default_rng(seed)
    K = len(src)
    src32, dst32 = src.astype(np.float32), dst.astype(np.float32)
    best: Hypothesis | None = None
    history: list[Hypothesis] = []
    needed, tried, valid_seen = iters, 0, 0
    while tried < min(iters, needed):
        n = min(batch, iters - tried)
        idx = rng.integers(0, K, size=(n, 3))
        ok = (idx[:, 0] != idx[:, 1]) & (idx[:, 0] != idx[:, 2]) & (idx[:, 1] != idx[:, 2])
        a, b = src[idx], dst[idx]                                   # (n, 3, 3)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            la = np.linalg.norm(a[:, i] - a[:, j], axis=1)
            lb = np.linalg.norm(b[:, i] - b[:, j], axis=1)
            ok &= (la > 1e-9) & (lb > 1e-9)
            ok &= np.minimum(la, lb) >= edge_ratio * np.maximum(la, lb)
        sel = np.nonzero(ok)[0]
        if len(sel):
            Ts = kabsch(a[sel], b[sel]).astype(np.float32)
            moved = np.einsum("bij,kj->bki", Ts[:, :3, :3], src32) + Ts[:, None, :3, 3]
            counts = (np.linalg.norm(moved - dst32[None], axis=2) < threshold).sum(1)
            for s, c, T in zip(sel, counts, Ts):
                h = Hypothesis(int(tried + s), T.astype(np.float64), int(c))
                is_best = best is None or c > best.inliers
                if valid_seen < keep_first or is_best:
                    history.append(h)
                if is_best:
                    best = h
                valid_seen += 1
        tried += n
        if best is not None and best.inliers >= 3:
            w = best.inliers / K
            needed = int(np.ceil(np.log(1 - confidence) / np.log(max(1 - w ** 3, 1e-12))))
    if best is None:
        raise RuntimeError("RANSAC found no valid hypothesis")
    inl = np.linalg.norm(transform(best.T, src) - dst, axis=1) < threshold
    T = kabsch(src[inl], dst[inl]) if inl.sum() >= 3 else best.T
    return RansacResult(T, inl, best, tried, history)


@dataclass
class IcpResult:
    T: np.ndarray
    iterates: list[np.ndarray]        # pose after each iteration
    rmse: float
    fitness: float                    # fraction of model points with a correspondence


def _point_to_plane_step(p: np.ndarray, n: np.ndarray, s: np.ndarray) -> np.ndarray:
    """One linearised point-to-plane update (Chen and Medioni): moves points p with normals n
    towards s, minimising sum(((R p + t - s) . R n)^2) for small rotations."""
    c = s.mean(0)                                       # linearise about the target centre
    p, s = p - c, s - c
    A = np.concatenate([np.cross(p, n), n], 1)         # (k, 6)
    b = -((p - s) * n).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    w, t = x[:3], x[3:]
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        R = np.eye(3)
    else:
        k = w / theta
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + np.sin(theta) * Kx + (1 - np.cos(theta)) * Kx @ Kx
    D = np.eye(4)
    D[:3, :3], D[:3, 3] = R, t + c - R @ c
    return D


def icp(model: np.ndarray, scene: np.ndarray, T0: np.ndarray, max_distance: float, iters: int = 30,
        tolerance: float = 1e-6, model_normals: np.ndarray | None = None) -> IcpResult:
    """ICP of `model` onto `scene`, starting from T0.

    Point-to-plane (Chen and Medioni, the ICP the paper cites) when model normals are given,
    point-to-point otherwise. Correspondences go scene -> model: the scene only shows the
    visible side of the object while the model is complete, so pairing every model point would
    drag hidden back-face points onto the visible surface. `fitness` is the fraction of scene
    points paired.
    """
    T, iterates, rmse, fit = T0.copy(), [], np.inf, 0.0
    for _ in range(iters):
        moved = transform(T, model)
        d, j = cKDTree(moved).query(scene, distance_upper_bound=max_distance)
        keep = np.isfinite(d)
        if keep.sum() < 6:
            break
        if model_normals is None:
            T_new = kabsch(model[j[keep]], scene[keep])
        else:
            n = model_normals[j[keep]] @ T[:3, :3].T
            T_new = _point_to_plane_step(moved[j[keep]], n, scene[keep]) @ T
        rmse, fit = float(np.sqrt((d[keep] ** 2).mean())), float(keep.mean())
        delta = np.abs(T_new - T).max()
        T = T_new
        iterates.append(T.copy())
        if delta < tolerance:
            break
    return IcpResult(T, iterates, rmse, fit)
