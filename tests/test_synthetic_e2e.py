"""End to end on synthetic scenes: render the CAD model at known poses, then recover them.

Opt-in, because it runs the pretrained networks (DINOv2 ViT-S, about 85 MB, and GeDi):

    FREEZE_E2E=1 python -m pytest tests/test_synthetic_e2e.py -q

A render-to-render test cannot show how well the method handles real images. It does show that
the two sides of the pipeline agree on frames, units, crops, the shared PCA and the solver: a
bug in any of them breaks it.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from freeze.geometric import GEDI_CKPT  # noqa: E402

MODELS = ROOT / "data" / "ipd" / "models"
pytestmark = pytest.mark.skipif(
    os.environ.get("FREEZE_E2E") != "1" or not (MODELS / "models_info.json").exists() or not GEDI_CKPT.exists(),
    reason="opt-in: FREEZE_E2E=1, after scripts/download.py models gedi")
needs_gpu = pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="GeDi needs a CUDA GPU")


@pytest.mark.parametrize("mode", [pytest.param("fused", marks=needs_gpu), "visual",
                                  pytest.param("geometric", marks=needs_gpu)])
def test_recovers_rendered_poses(mode, tmp_path_factory):
    from freeze.config import Config
    from freeze.data import SceneImage, load_object
    from freeze.geometry import pose_error
    from freeze.offline import load_or_build
    from freeze.pipeline import Models, estimate_pose
    from freeze.render import Renderer, icosphere_directions

    cfg = Config(features=mode, dino_model="dinov2_vits14", n_views=42)
    obj = load_object(MODELS, 0)
    models = Models(cfg)
    cache = Path(os.environ.get("FREEZE_E2E_CACHE", tmp_path_factory.getbasetemp() / "e2e_cache"))
    feats = load_or_build(obj, cfg, cache, models.dino, models.gedi, log=lambda *a: None)

    rng = np.random.default_rng(3)
    r = Renderer(obj.mesh)
    dirs = icosphere_directions(1)
    ok = 0
    for k in rng.choice(len(dirs), 4, replace=False):
        d = dirs[k] + rng.normal(size=3) * 0.15            # views between the offline ones
        v = r.render_direction(d / np.linalg.norm(d))
        scene = SceneImage(v.rgb, v.depth, v.K, None, 1.0, None, 0, "")
        rot, tra = pose_error(estimate_pose(scene, v.mask, feats, cfg, models).T, v.T_cam_obj)
        ok += rot < 5 and tra < 5
    r.close()
    assert ok >= 3, f"{mode}: {ok}/4 synthetic poses recovered"
