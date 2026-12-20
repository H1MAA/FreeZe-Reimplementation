"""GeDi wrapper on CPU: the pointnet2 CUDA ops are stubbed and the network is replaced by a
stand-in, so this checks the patch extraction, LRF and batching around the real GeDi code
and that the 3DMatch checkpoint loads into GeDi's network. It does not check descriptor values."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from freeze.geometric import GEDI_CKPT, GEDI_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (GEDI_DIR / "gedi.py").exists() or not GEDI_CKPT.exists(),
                                reason="needs the gedi submodule and scripts/download.py gedi")


@pytest.fixture
def gedi_features(monkeypatch):
    try:
        import pointnet2_ops._ext  # noqa: F401  real CUDA build available: nothing to stub
    except Exception:
        pkg = types.ModuleType("pointnet2_ops")  # python sources from the submodule, CUDA ops stubbed
        pkg.__path__ = [str(GEDI_DIR / "backbones" / "pointnet2_ops_lib" / "pointnet2_ops")]
        pkg.pointnet2_utils = types.ModuleType("pointnet2_ops.pointnet2_utils")
        class _Grouper(torch.nn.Module):  # parameter-free in the real code too
            def __init__(self, *args, **kwargs):
                super().__init__()

        pkg.pointnet2_utils.QueryAndGroup = pkg.pointnet2_utils.GroupAll = _Grouper
        monkeypatch.setitem(sys.modules, "pointnet2_ops", pkg)
        monkeypatch.setitem(sys.modules, "pointnet2_ops.pointnet2_utils", pkg.pointnet2_utils)
    from freeze.geometric import GeDiFeatures

    g = GeDiFeatures(device="cpu", batch=64, lrf_points=256, patch_points=64)

    class StandIn(torch.nn.Module):  # (B, 3, n) patch in its LRF -> (B, 32) unit vector
        def forward(self, x):
            f = torch.cat([x.mean(2), x.std(2), x.abs().amax(2)], 1).repeat(1, 4)[:, :32]
            return torch.nn.functional.normalize(f, dim=1)

    g.net = StandIn()
    return g


def test_multiscale_shape_and_unit_norm(gedi_features):
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(300, 3)) * [0.04, 0.02, 0.01]
    d = gedi_features(pts, pts, diameter=0.1)
    assert d.shape == (300, 64)
    assert np.isfinite(d).all(), f"{(~np.isfinite(d)).any(1).sum()} rows with NaN"
    n = np.linalg.norm(d[:, :32], axis=1)
    assert np.all(np.isclose(n, 1, atol=1e-5) | (n == 0))   # zero rows: isolated points


def test_support_can_differ_from_queries(gedi_features):
    rng = np.random.default_rng(1)
    support = rng.normal(size=(800, 3)) * 0.03
    d = gedi_features(support[:100], support, diameter=0.1)
    assert d.shape == (100, 64)
