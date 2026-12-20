"""Small geometry helpers shared by both sides of the pipeline."""

from __future__ import annotations

import numpy as np


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def backproject(depth: np.ndarray, K: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lift masked pixels with valid depth to 3D camera coordinates (OpenCV convention).

    Returns (points (P, 3), pixels (P, 2) as (u, v)).
    """
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], 1), np.stack([u, v], 1)


def remove_far_points(pts: np.ndarray, radius: float) -> np.ndarray:
    """Keep points within `radius` of the median point. Returns a boolean keep-mask."""
    centre = np.median(pts, axis=0)
    return np.linalg.norm(pts - centre, axis=1) < radius


def square_box(mask: np.ndarray, margin: float = 0.0) -> tuple[int, int, int, int]:
    """Square box (y0, y1, x0, x1) around the mask, clipped to the image."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return 0, H, 0, W
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(round(max(y1 - y0, x1 - x0) * (1 + margin)))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = cy - side // 2, cx - side // 2
    return max(y0, 0), min(y0 + side, H), max(x0, 0), min(x0 + side, W)


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rigid transform(s) that best map A onto B (least squares, no scale).

    A, B: (n, 3) or batched (b, n, 3). Returns (4, 4) or (b, 4, 4).
    """
    single = A.ndim == 2
    if single:
        A, B = A[None], B[None]
    ca, cb = A.mean(1, keepdims=True), B.mean(1, keepdims=True)
    H = np.einsum("bni,bnj->bij", A - ca, B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.transpose(0, 2, 1) @ U.transpose(0, 2, 1)))
    D = np.tile(np.eye(3), (len(A), 1, 1))
    D[:, 2, 2] = d
    R = Vt.transpose(0, 2, 1) @ D @ U.transpose(0, 2, 1)
    t = cb[:, 0] - np.einsum("bij,bj->bi", R, ca[:, 0])
    T = np.tile(np.eye(4), (len(A), 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T[0] if single else T


def pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> tuple[float, float]:
    """Rotation error (degrees) and translation error (millimetres)."""
    dR = T_est[:3, :3].T @ T_gt[:3, :3]
    ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    return float(ang), float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]) * 1e3)


def add_metric(T_est: np.ndarray, T_gt: np.ndarray, pts: np.ndarray, symmetric: bool = False) -> float:
    """ADD (or ADD-S when symmetric) in the units of `pts`."""
    a, b = transform(T_est, pts), transform(T_gt, pts)
    if not symmetric:
        return float(np.linalg.norm(a - b, axis=1).mean())
    from scipy.spatial import cKDTree

    return float(cKDTree(b).query(a)[0].mean())
