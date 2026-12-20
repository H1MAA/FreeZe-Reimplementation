"""L2-balanced fusion of visual and geometric descriptors.

Each modality is L2-normalised per point before concatenation, so both contribute equally to
the Euclidean distance used in nearest-neighbour matching (paper, Sec. 3).
"""

from __future__ import annotations

import numpy as np


def l2n(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def fuse(visual: np.ndarray, geometric: np.ndarray) -> np.ndarray:
    return np.concatenate([l2n(visual), l2n(geometric)], 1).astype(np.float32)


def select(visual: np.ndarray | None, geometric: np.ndarray | None, mode: str) -> np.ndarray:
    """Descriptor used for matching: 'fused' (paper), or one modality for ablations."""
    if mode == "fused":
        return fuse(visual, geometric)
    if mode == "visual":
        return l2n(visual).astype(np.float32)
    if mode == "geometric":
        return l2n(geometric).astype(np.float32)
    raise ValueError(f"unknown feature mode {mode!r}")
