"""The two failure causes found on the first real image: an outlier filter that dropped the points
telling a pose from its flip, and keeping only the hypothesis with the most matches."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from freeze.config import Config  # noqa: E402
from freeze.geometry import add_metric, pose_error, remove_far_points, transform  # noqa: E402
from freeze.registration import ransac, refine_and_select  # noqa: E402

DIAMETER = 0.103


def bracket(rng, n):
    """Points and outward normals on a thin L-bracket: a 57 x 76 mm plate with a 38 mm flange."""
    faces = [  # origin, edge a, edge b, normal
        ([0, 0, 0], [0.057, 0, 0], [0, 0.076, 0], [0, 0, -1]),
        ([0, 0, 0.003], [0.057, 0, 0], [0, 0.076, 0], [0, 0, 1]),
        ([0.057, 0, 0], [0, 0.076, 0], [0, 0, 0.038], [1, 0, 0]),
        ([0.054, 0, 0.003], [0, 0.076, 0], [0, 0, 0.035], [-1, 0, 0]),
        ([0.054, 0, 0.038], [0.003, 0, 0], [0, 0.076, 0], [0, 0, 1]),
    ]
    area = np.array([np.linalg.norm(np.cross(a, b)) for _, a, b, _ in faces])
    k = rng.choice(len(faces), n, p=area / area.sum())
    o, a, b, nrm = (np.array([f[i] for f in faces], float)[k] for i in range(4))
    return o + rng.random((n, 1)) * a + rng.random((n, 1)) * b, nrm, k


def scene_with_flip(rng):
    """A bracket seen mostly face on, its flange edge the only thing separating it from a flip."""
    model, normals, face = bracket(rng, 4000)
    T = np.eye(4)
    T[:3, 3] = [0.02, -0.01, 1.8]
    F = np.eye(4)                                   # 180 deg about the plate's in-plane x axis
    F[:3, :3] = np.diag([1.0, -1.0, -1.0])
    F[:3, 3] = [0, 0.076, 0.003]
    plate = np.nonzero(face == 1)[0]
    edge = np.nonzero(face == 4)[0]
    visible = transform(T, model[np.r_[plate, edge]]) + rng.normal(size=(len(plate) + len(edge), 3)) * 2e-4
    return model, normals, T, T @ F, visible


def matches_favouring(rng, model, visible, flip, truth, p_flip=0.3, p_truth=0.12):
    """Model -> scene pairs: most agree with the flip, fewer with the true pose, the rest are random."""
    from scipy.spatial import cKDTree

    tree, n = cKDTree(visible), len(model)
    dst = visible[rng.integers(0, len(visible), n)]
    u = rng.random(n)
    for T, sel in ((flip, u < p_flip), (truth, (u >= p_flip) & (u < p_flip + p_truth))):
        dst[sel] = visible[tree.query(transform(T, model[sel]))[1]]
    return dst


def test_filter_keeps_every_point_of_the_part():
    rng = np.random.default_rng(0)
    *_, visible = scene_with_flip(rng)
    stray = visible.mean(0) + [[0, 0, 1.5 * DIAMETER]]
    keep = remove_far_points(np.r_[visible, stray], Config().outlier_radius * DIAMETER)
    assert keep[:-1].all(), f"dropped {(~keep[:-1]).sum()} points that belong to the part"
    assert not keep[-1]


def test_selection_prefers_the_pose_that_explains_the_scene():
    rng = np.random.default_rng(0)
    model, normals, truth, flip, visible = scene_with_flip(rng)
    dst = matches_favouring(rng, model, visible, flip, truth)

    one = ransac(model, dst, 0.05 * DIAMETER, seed=0)
    assert pose_error(one.T, flip)[0] < 10            # most matches: the flip wins on its own

    rs = ransac(model, dst, 0.05 * DIAMETER, seed=0, n_candidates=20, min_trials=20_000)
    assert 1 < len(rs.candidates) <= 20
    counts = [h.inliers for h in rs.candidates]
    assert counts == sorted(counts, reverse=True)
    rot = [pose_error(a.T, b.T)[0] for i, a in enumerate(rs.candidates) for b in rs.candidates[:i]]
    assert min(rot) >= 25                             # candidates differ in orientation

    chosen, ic, fits = refine_and_select(rs, model, dst, normals, visible, 0.05 * DIAMETER, 0.05 * DIAMETER,
                                         0.03 * DIAMETER)
    rot, tra = pose_error(ic.T, truth)
    assert rot < 2 and tra < 3, (rot, tra)
    assert len(fits) == len(rs.candidates)
    # the result describes the accepted candidate, so exports and overlays stay consistent
    assert pose_error(chosen.T, truth)[0] < 25 and chosen.best.trial in [h.trial for h in chosen.history]
    assert [h.trial for h in chosen.history] == sorted(h.trial for h in chosen.history)


def test_single_candidate_is_the_old_behaviour():
    rng = np.random.default_rng(0)
    model, normals, truth, flip, visible = scene_with_flip(rng)
    dst = matches_favouring(rng, model, visible, flip, truth)
    rs = ransac(model, dst, 0.05 * DIAMETER, seed=0)
    chosen, _, fits = refine_and_select(rs, model, dst, normals, visible, 0.05 * DIAMETER, 0.05 * DIAMETER,
                                        0.03 * DIAMETER)
    assert len(rs.candidates) == len(fits) == 1
    assert np.allclose(chosen.T, rs.T) and chosen.best.trial == rs.best.trial


def test_flip_proposals_find_a_pose_ransac_never_offers():
    """Matches almost all support the flip, so the true pose is not among the RANSAC candidates."""
    rng = np.random.default_rng(0)
    model, normals, truth, flip, visible = scene_with_flip(rng)
    dst = matches_favouring(rng, model, visible, flip, truth, p_flip=0.6, p_truth=0.03)
    d = 0.05 * DIAMETER
    rs = ransac(model, dst, d, seed=0, n_candidates=3, min_trials=4_000)
    without = refine_and_select(rs, model, dst, normals, visible, d, d, 0.03 * DIAMETER)
    assert pose_error(without[1].T, truth)[0] > 90

    chosen, ic, fits = refine_and_select(rs, model, dst, normals, visible, d, d, 0.03 * DIAMETER, flip_top=3)
    assert add_metric(ic.T, truth, model) < 0.1 * DIAMETER
    assert len(fits) == len(chosen.candidates) > len(rs.candidates)
    assert chosen.best.trial >= rs.trials                      # proposals come after every RANSAC trial
    assert [h.trial for h in chosen.history] == sorted(h.trial for h in chosen.history)


def test_best_supported_mask_wins_over_mask_order():
    """A mask on another part comes first and is explained well, but few matches agree on it."""
    from types import SimpleNamespace

    from freeze.pipeline import PoseResult, select_poses

    def result(x, inliers, explained):
        T = np.eye(4)
        T[:3, 3] = [x, 0, 1]
        rs = SimpleNamespace(candidates=[SimpleNamespace(inliers=i) for i in inliers])
        return PoseResult(T=T, T_ransac=T, target=None, matches=np.zeros((5000, 2)), ransac=rs, icp=None, fits=explained)

    wrong_part = result(0.0, [198, 90], [0.70, 0.95])
    part_a = result(0.5, [671, 195], [0.93, 0.92])
    part_a_again = result(0.51, [400, 100], [0.90, 0.80])      # a second mask on the same part
    part_b = result(0.9, [605, 163], [0.95, 0.96])
    res = [wrong_part, part_a, part_a_again, part_b]
    assert select_poses(res, 2, min_distance=0.03) == [1, 3]
    assert select_poses(res, 9, min_distance=0.03) == [1, 3, 0]    # the duplicate is dropped
