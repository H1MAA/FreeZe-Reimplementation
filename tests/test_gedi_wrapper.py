"""GeDi with the real network and 3DMatch checkpoint.

Without the compiled pointnet2 ops these run on freeze/pointnet2_torch.py; with them (after
setup.sh on a GPU box) an extra test checks that both give the same results.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from freeze import pointnet2_torch as pt  # noqa: E402
from freeze.geometric import GEDI_CKPT, GEDI_DIR  # noqa: E402

needs_gedi = pytest.mark.skipif(
    not (GEDI_DIR / "gedi.py").exists() or not GEDI_CKPT.exists() or not torch.cuda.is_available(),
    reason="needs the gedi submodule, `scripts/download.py gedi` and a CUDA GPU (GeDi allocates on 'cuda')")
from freeze.geometric import pointnet2_backend  # noqa: E402

has_cuda_ops = pointnet2_backend() == "cuda" and torch.cuda.is_available()


# ---- the four ops against brute-force definitions of the CUDA kernels ------------------------

def ref_ball_query(r, k, xyz, centres):
    out = np.zeros((len(centres), k), int)
    for j, c in enumerate(centres):
        hits = [i for i in range(len(xyz)) if ((xyz[i] - c) ** 2).sum() < r * r][:k]
        if hits:
            out[j] = hits + [hits[0]] * (k - len(hits))
    return out


def ref_fps(xyz, m):
    valid = (xyz ** 2).sum(1) > 1e-3
    dist, idx, old = np.full(len(xyz), 1e10), [0], 0
    for _ in range(1, m):
        d = ((xyz - xyz[old]) ** 2).sum(1)
        dist = np.where(valid, np.minimum(dist, d), dist)
        old = int(np.argmax(np.where(valid, dist, -1)))
        idx.append(old)
    return np.array(idx)


def test_ops_match_kernel_definitions():
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(2, 200, 3)).astype(np.float32) * 0.5
    xyz[:, 5] = 0.0                                    # a point FPS must skip
    centres = xyz[:, :17] + 0.01
    got = pt.ball_query(0.3, 8, torch.from_numpy(xyz), torch.from_numpy(centres)).numpy()
    far = np.full((1, 1, 3), 50.0, np.float32)         # a centre with no neighbour -> zeros
    assert np.array_equal(pt.ball_query(0.3, 4, torch.from_numpy(xyz[:1]), torch.from_numpy(far)).numpy(),
                          np.zeros((1, 1, 4)))
    fps = pt.furthest_point_sample(torch.from_numpy(xyz), 32).numpy()
    for b in range(2):
        assert np.array_equal(got[b], ref_ball_query(0.3, 8, xyz[b], centres[b]))
        assert np.array_equal(fps[b], ref_fps(xyz[b], 32))
        assert 5 not in fps[b][1:]
    feats = torch.arange(2 * 4 * 200, dtype=torch.float32).reshape(2, 4, 200)
    g = pt.grouping_operation(feats, torch.from_numpy(got))
    assert g.shape == (2, 4, 17, 8) and torch.equal(g[1, 2, 3], feats[1, 2, got[1, 3]])
    assert torch.equal(pt.gather_operation(feats, torch.from_numpy(fps))[0, 1], feats[0, 1, fps[0]])


# ---- GeDi end to end -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def gedi():
    from freeze.geometric import GeDiFeatures
    return GeDiFeatures(device="cuda", batch=100)


def part_points(n=600, seed=0):
    """Points on an L-shaped bracket with a boss (metres): asymmetric local geometry."""
    import trimesh
    a = trimesh.creation.box((0.06, 0.004, 0.04))
    b = trimesh.creation.box((0.004, 0.05, 0.04))
    b.apply_translation((0.028, 0.025, 0))
    c = trimesh.creation.cylinder(0.008, 0.02)
    c.apply_translation((-0.015, 0.01, 0))
    mesh = trimesh.util.concatenate([a, b, c])
    return np.asarray(trimesh.sample.sample_surface(mesh, n, seed=seed)[0]), 0.09


@needs_gedi
def test_descriptors_shape_and_norm(gedi):
    pts, diam = part_points()
    d = gedi(pts, pts, diam)
    assert d.shape == (len(pts), 64) and np.isfinite(d).all()
    assert np.allclose(np.linalg.norm(d[:, :32], axis=1), 1, atol=1e-4)
    assert np.allclose(np.linalg.norm(d[:, 32:], axis=1), 1, atol=1e-4)


@needs_gedi
def test_descriptors_are_rotation_invariant(gedi):
    """GeDi works in a local reference frame, so a rigid motion must barely change it, while
    descriptors of different points must differ. This exercises the whole GeDi path."""
    pts, diam = part_points()
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [40, -70, 25], degrees=True).as_matrix()
    T[:3, 3] = [0.1, -0.2, 1.5]
    moved = pts @ T[:3, :3].T + T[:3, 3]
    a, b = gedi(pts, pts, diam), gedi(moved, moved, diam)
    same = (a * b).sum(1) / 2                               # mean cosine over the two scales
    other = (a * np.roll(b, 97, axis=0)).sum(1) / 2
    assert np.median(same) > 0.95, np.median(same)
    assert np.median(same) - np.median(other) > 0.2, (np.median(same), np.median(other))


@needs_gedi
@pytest.mark.skipif(not has_cuda_ops, reason="needs the compiled pointnet2 ops (setup.sh)")
def test_torch_ops_match_cuda_ops():
    from freeze import pointnet2_torch as t
    from pointnet2_ops import pointnet2_utils as c
    rng = np.random.default_rng(0)
    xyz = torch.from_numpy(rng.normal(size=(4, 512, 3)).astype(np.float32)).cuda()
    fps_c = c.furthest_point_sample(xyz, 128).long()
    assert torch.equal(fps_c, t.furthest_point_sample(xyz, 128).long())
    centres = t.gather_operation(xyz.transpose(1, 2).contiguous(), fps_c).transpose(1, 2).contiguous()
    assert torch.equal(c.ball_query(0.4, 32, xyz, centres).long(), t.ball_query(0.4, 32, xyz, centres).long())
