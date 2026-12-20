"""Draw an estimated pose on the input image."""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import transform


def project(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    uvw = pts @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def overlay(rgb: np.ndarray, K: np.ndarray, model_pts: np.ndarray, T: np.ndarray, diameter: float,
            mask: np.ndarray | None = None, T_gt: np.ndarray | None = None, crop: bool = True) -> np.ndarray:
    """Model points at pose T (green), optional GT (white outline points), axes at the pose."""
    img = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    img = (img * 0.6).astype(np.uint8)
    if mask is not None:
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, (90, 140, 255), 2)
    if T_gt is not None:
        for u, v in project(transform(T_gt, model_pts), K).astype(int):
            cv2.circle(img, (u, v), 1, (235, 235, 235), -1)
    uv = project(transform(T, model_pts), K).astype(int)
    for u, v in uv:
        cv2.circle(img, (u, v), 1, (60, 220, 90), -1)
    L = 0.5 * diameter
    axes = transform(T, np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]], float))
    a = project(axes, K).astype(int)
    for k, col in zip(range(1, 4), [(230, 60, 60), (60, 200, 60), (60, 110, 240)]):
        cv2.line(img, tuple(a[0]), tuple(a[k]), col, 3, cv2.LINE_AA)
    if crop:
        c = uv.mean(0)
        half = int(max(np.ptp(uv, 0).max() * 0.9, 160))
        H, W = img.shape[:2]
        y0, y1 = int(max(c[1] - half, 0)), int(min(c[1] + half, H))
        x0, x1 = int(max(c[0] - half, 0)), int(min(c[0] + half, W))
        img = img[y0:y1, x0:x1]
    return img
