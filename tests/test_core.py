"""CPU-only tests of the parts that do not need the pretrained networks."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from freeze.fusion import fuse, select  # noqa: E402
from freeze.geometry import backproject, kabsch, pose_error, square_box, transform  # noqa: E402
from freeze.registration import icp, match, ransac  # noqa: E402
from freeze.visual import PCA  # noqa: E402


def random_pose(rng, angle=None):
    R = Rotation.random(random_state=rng.integers(1 << 30)).as_matrix() if angle is None else \
        Rotation.from_rotvec(rng.normal(size=3) / np.sqrt(3) * np.radians(angle)).as_matrix()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, rng.normal(size=3) * 0.05 + [0, 0, 1.0]
    return T


def box_points(rng, n=3000):
    """Points on the surface of an asymmetric box (metres) with outward normals."""
    size = np.array([0.08, 0.05, 0.03])
    face = rng.integers(0, 6, n)
    p = (rng.random((n, 3)) - 0.5) * size
    axis, sign = face // 2, np.where(face % 2, 1, -1)
    p[np.arange(n), axis] = sign * size[axis] / 2
    nrm = np.zeros((n, 3))
    nrm[np.arange(n), axis] = sign
    return p, nrm


def test_kabsch_recovers_transform():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 3))
    T = random_pose(rng)
    assert np.allclose(kabsch(A, transform(T, A)), T, atol=1e-9)
    Ts = kabsch(np.stack([A, A]), np.stack([transform(T, A), A]))
    assert np.allclose(Ts[0], T, atol=1e-9) and np.allclose(Ts[1], np.eye(4), atol=1e-9)


def test_backproject_inverts_projection():
    K = np.array([[500.0, 0, 32], [0, 500, 24], [0, 0, 1]])
    depth = np.full((48, 64), 0.8, np.float32)
    mask = np.zeros_like(depth, bool)
    mask[10:20, 30:40] = True
    pts, pix = backproject(depth, K, mask)
    uvw = pts @ K.T
    assert np.allclose(uvw[:, :2] / uvw[:, 2:], pix)
    assert square_box(mask) == (10, 20, 30, 40)


def test_fusion_balances_modalities():
    rng = np.random.default_rng(0)
    v, g = rng.normal(size=(10, 64)) * 100, rng.normal(size=(10, 64)) * 0.01
    f = fuse(v, g)
    assert f.shape == (10, 128)
    assert np.allclose(np.linalg.norm(f[:, :64], axis=1), 1, atol=1e-5)
    assert np.allclose(np.linalg.norm(f[:, 64:], axis=1), 1, atol=1e-5)
    assert select(v, None, "visual").shape == (10, 64)


def test_pca_is_shared_projection():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 32)) @ rng.normal(size=(32, 32))
    pca = PCA.fit(X, 8)
    Y = pca(X)
    assert Y.shape == (500, 8)
    assert np.all(np.diff(Y.var(0)) <= 1e-6)   # variance decreasing


def test_match_returns_nearest():
    rng = np.random.default_rng(0)
    scene = rng.normal(size=(40, 16))
    perm = rng.permutation(40)
    pairs = match(scene[perm] + 1e-4, scene)
    assert np.array_equal(pairs[:, 1], perm)


def test_ransac_and_icp_recover_pose_with_outliers():
    rng = np.random.default_rng(1)
    model, normals = box_points(rng)
    T = random_pose(rng)
    scene = transform(T, model)
    # correspondences: 15% correct, the rest random
    n = len(model)
    dst_idx = rng.integers(0, n, n)
    good = rng.random(n) < 0.15
    dst_idx[good] = np.nonzero(good)[0]
    diameter = 0.1
    rs = ransac(model, scene[dst_idx], 0.05 * diameter, iters=20_000, seed=0)
    rot, tra = pose_error(rs.T, T)
    assert rot < 2 and tra < 2
    assert rs.best.trial in [h.trial for h in rs.history]
    assert [h.trial for h in rs.history] == sorted(h.trial for h in rs.history)

    visible = transform(T, model)[transform(T, normals)[:, 2] - T[2, 3] < 0]  # roughly the camera-facing half
    T0 = T @ random_pose(rng, angle=8)
    T0[:3, 3] = T[:3, 3] + 0.004
    for nrm in (None, normals):
        res = icp(model, visible, T0, 0.1 * diameter, iters=30, model_normals=nrm)
        assert len(res.iterates) <= 30
        rot, tra = pose_error(res.T, T)
        assert rot < 1 and tra < 1, (nrm is None, rot, tra)


def test_export_format_and_limits():
    from export_registration import LIMITS, build, check

    rng = np.random.default_rng(0)
    model, _ = box_points(rng, 5000)
    T = random_pose(rng)
    scene = transform(T, model[:1000])
    matches = np.stack([np.arange(5000), rng.integers(0, 1000, 5000)], 1)
    hist_T = np.stack([random_pose(rng) for _ in range(40)])
    trace = {
        "model_points": model, "scene_points": scene, "matches": matches,
        "ransac_inliers": rng.random(5000) < 0.2,
        "ransac_T": hist_T, "ransac_trial": np.arange(40) * 7, "ransac_count": rng.integers(0, 300, 40),
        "ransac_best_trial": 39 * 7, "icp": np.stack([T] * 35), "final": T,
        "meta": np.array(['{"scene": "ipd/val/000012/000000/photoneo", "object": "obj_000000"}']),
    }
    d = build(trace, "0123abc")
    check(d)
    assert d["version"] == 1 and d["source"]["commit"] == "0123abc"
    assert len(d["model"]) == LIMITS["model"] and len(d["scene"]) == LIMITS["scene"]
    assert len(d["icp"]) == 30 and len(d["final"]) == 16
    trials = [int(trace["ransac_trial"][i]) for i in range(40)]
    assert all(h["T"] != list(np.round(hist_T[39].reshape(16), 5)) for h in d["ransac"])
    # every exported match points at the same 3D pair as in the trace
    m_pts, s_pts = np.array(d["model"]), np.array(d["scene"])
    for a, b in d["matches"]:
        hits = np.nonzero(np.all(np.abs(model - m_pts[a]) <= 5.1e-5, axis=1))[0]   # rounded to 0.1 mm
        assert any(np.allclose(scene[matches[h, 1]], s_pts[b], atol=5.1e-5) for h in hits)
    assert trials  # keep linters quiet


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
