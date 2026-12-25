"""Multi-scale GeDi descriptors (geometric branch).

GeDi (Poiesi and Boscaini, TPAMI 2022) is used as a pretrained component from the pinned
submodule `third_party/gedi`: its network (`PointNet2Feature`) and its local reference frame
(`LRF`) are imported unchanged, with the 3DMatch checkpoint. This module replaces only GeDi's
`compute()` loop, so that the neighbour search uses a SciPy KD-tree instead of
`open3d.ml.torch.ops.radius_search`. That removes the coupling between Open3D's ML ops and a
specific PyTorch build.

Following the paper, descriptors are computed at two support radii, 30% and 40% of the
object's diameter, 32-d each, and concatenated into one 64-d descriptor.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types

import numpy as np
import torch
from scipy.spatial import cKDTree

from .config import CHECKPOINTS, THIRD_PARTY

GEDI_DIR = THIRD_PARTY / "gedi"
GEDI_CKPT = CHECKPOINTS / "gedi" / "chkpts" / "3dmatch" / "chkpt.tar"


POINTNET2_SRC = GEDI_DIR / "backbones" / "pointnet2_ops_lib" / "pointnet2_ops"


def pointnet2_backend() -> str:
    """'cuda' if the compiled pointnet2 ops are installed, else 'torch' (freeze/pointnet2_torch.py).
    FREEZE_POINTNET2=torch forces the PyTorch version."""
    if os.environ.get("FREEZE_POINTNET2") == "torch":
        return "torch"
    if "pointnet2_ops" in sys.modules and not hasattr(sys.modules["pointnet2_ops"], "__file__"):
        return "torch"  # our own stand-in package, installed by _import_gedi
    try:
        found = importlib.util.find_spec("pointnet2_ops._ext") is not None
    except ModuleNotFoundError:  # pointnet2_ops itself is not installed
        found = False
    return "cuda" if found else "torch"


def _import_gedi():
    """Import third_party/gedi/gedi.py.

    Its top-level `import open3d.ml.torch` is only used by the compute() loop replaced here, so a
    stub is installed when that import is unavailable. Without the compiled pointnet2 ops, the
    package's Python sources are used from the submodule with the ops from pointnet2_torch."""
    if "gedi" in sys.modules:
        return sys.modules["gedi"]
    try:
        importlib.import_module("open3d.ml.torch")
    except Exception:
        for name in ("open3d", "open3d.ml", "open3d.ml.torch"):
            sys.modules[name] = types.ModuleType(name)
        sys.modules["open3d"].ml = sys.modules["open3d.ml"]
        sys.modules["open3d.ml"].torch = sys.modules["open3d.ml.torch"]
    if pointnet2_backend() == "torch":
        from . import pointnet2_torch

        pkg = types.ModuleType("pointnet2_ops")
        pkg.__path__ = [str(POINTNET2_SRC)]
        pkg.pointnet2_utils = pointnet2_torch
        sys.modules["pointnet2_ops"] = pkg
        sys.modules["pointnet2_ops.pointnet2_utils"] = pointnet2_torch
    if str(GEDI_DIR) not in sys.path:
        sys.path.insert(0, str(GEDI_DIR))
    return importlib.import_module("gedi")


class GeDiFeatures:
    def __init__(self, radii=(0.3, 0.4), dim: int = 32, lrf_points: int = 4000, patch_points: int = 512,
                 batch: int = 500, device: str = "cuda", checkpoint=GEDI_CKPT, seed: int = 0):
        gedi = _import_gedi()
        self.backend = pointnet2_backend()
        self._LRF = gedi.LRF
        if not torch.cuda.is_available():
            # GeDi's network creates tensors on "cuda" inside its forward pass (qnet, tnet)
            raise RuntimeError("GeDi needs a CUDA GPU: its network allocates on 'cuda' internally. "
                               "Without a GPU, only --features visual can run.")
        self.device = torch.device("cuda")
        self.net = gedi.PointNet2Feature(dim=dim)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["pnet_model_state_dict"]
        self.net.load_state_dict(state)
        self.net.to(self.device).eval()
        self.radii, self.dim = tuple(radii), dim
        self.lrf_points, self.patch_points, self.batch = lrf_points, patch_points, batch
        self.seed = seed

    def __call__(self, pts: np.ndarray, support: np.ndarray, diameter: float) -> np.ndarray:
        """Descriptors (len(pts), dim * len(radii)) for `pts`, with patches drawn from `support`."""
        return np.concatenate([self._single(pts, support, r * diameter) for r in self.radii], 1)

    @torch.no_grad()
    def _single(self, pts: np.ndarray, support: np.ndarray, radius: float) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        np.random.seed(self.seed)  # GeDi's LRF subsamples with np.random
        lrf = self._LRF(samples_per_patch=self.patch_points, r_lrf=radius, device="cpu")
        tree = cKDTree(support)
        neighbours = tree.query_ball_point(pts, radius, return_sorted=True)
        out = np.empty((len(pts), self.dim), np.float32)
        for b0 in range(0, len(pts), self.batch):
            b1 = min(b0 + self.batch, len(pts))
            x = np.empty((b1 - b0, 3, self.lrf_points), np.float32)
            for j, i in enumerate(range(b0, b1)):
                nb = np.asarray(neighbours[i], dtype=np.int64)
                if len(nb) == 0:
                    nb = tree.query(pts[i], k=16)[1]
                if len(nb) >= self.lrf_points:
                    sel = rng.choice(nb, self.lrf_points, replace=False)
                else:  # pad small patches with repeated points, as GeDi does
                    sel = np.r_[nb, rng.choice(nb, self.lrf_points - len(nb))]
                x[j] = support[sel].T
            patch = lrf(torch.from_numpy(pts[b0:b1]).float(), torch.from_numpy(x))
            out[b0:b1] = self.net(patch.to(self.device)).float().cpu().numpy()
        # A point with no other point inside the radius gives a degenerate patch and GeDi's LRF
        # returns NaN. Zero those rows: after L2 normalisation they are far from every match.
        out[~np.isfinite(out).all(1)] = 0
        return out
