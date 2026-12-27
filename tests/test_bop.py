"""BOP pieces: mask decoding, target selection, saved targets, and the scoring against bop_toolkit."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from freeze.bop import decode_rle, load_targets, score_poses  # noqa: E402
from freeze.pipeline import Target  # noqa: E402

LMO = ROOT / "data" / "lmo"


def test_rle_is_column_major_and_starts_with_background():
    m = np.zeros((4, 5), bool)
    m[1:3, 2], m[0, 3] = True, True
    flat, counts, value, run = m.T.ravel(), [], False, 0
    for x in flat:
        if x != value:
            counts, value, run = counts + [run], x, 0
        run += 1
    assert np.array_equal(decode_rle({"size": [4, 5], "counts": counts + [run]}), m)


def test_every_nth_image_keeps_all_its_objects(tmp_path):
    t = [{"scene_id": 2, "im_id": i, "obj_id": o, "inst_count": 1} for i in (3, 5, 8, 9, 11) for o in (1, 6)]
    (tmp_path / "test_targets_bop19.json").write_text(json.dumps(t))
    got = load_targets(tmp_path, every=2)
    assert sorted({x["im_id"] for x in got}) == [3, 8, 11] and len(got) == 6
    assert len(load_targets(tmp_path, every=2, objects=[6])) == 3


def test_saved_target_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    t = Target(rng.normal(size=(100, 3)), rng.normal(size=(300, 3)), None, rng.normal(size=(100, 64)))
    t.save(tmp_path / "a.npz", mask_score=0.5)
    u = Target.load(tmp_path / "a.npz")
    assert u.visual is None and np.allclose(u.points, t.points, atol=1e-6) and np.allclose(u.geometric, t.geometric, atol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec("bop_toolkit_lib") is None or not (LMO / "test").exists(),
                    reason="needs bop_toolkit_lib and `scripts/download.py lmo`")
def test_scoring_on_known_poses():
    """Ground truth scores 100%, a missing pose 0, and a clearly wrong one near 0."""
    targets = load_targets(LMO, every=100)
    gt = json.loads((LMO / "test" / "000002" / "scene_gt.json").read_text())

    def true_pose(t):
        g = next(g for g in gt[str(t["im_id"])] if g["obj_id"] == t["obj_id"])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.array(g["cam_R_m2c"]).reshape(3, 3), np.array(g["cam_t_m2c"]) * 1e-3
        return T

    k = lambda t: (t["scene_id"], t["im_id"], t["obj_id"])  # noqa: E731
    rows = score_poses(LMO, targets, {k(t): [(1.0, true_pose(t))] for t in targets})
    assert len(rows) == len(targets) and min(r["ar"] for r in rows) == 1.0
    shift = np.eye(4)
    shift[:3, 3] = [0.3, 0, 0.2]
    bad = score_poses(LMO, targets, {k(t): [(1.0, shift @ true_pose(t))] for t in targets[1:]})
    assert bad[0]["ar"] == 0 and max(r["ar"] for r in bad) < 0.05
