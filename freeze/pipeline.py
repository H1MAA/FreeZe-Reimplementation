"""Online stage: one RGB-D image + a mask of the target -> 6D pose of the CAD model."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .data import SceneImage
from .fusion import select
from .geometry import backproject, remove_far_points
from .offline import ObjectFeatures
from .registration import IcpResult, RansacResult, match, ransac, refine_and_select


@dataclass
class PoseResult:
    T: np.ndarray                  # final model -> camera, metres
    T_ransac: np.ndarray
    scene_points: np.ndarray       # (M, 3) sampled target points, camera frame
    scene_support: np.ndarray      # all cleaned target points, camera frame
    matches: np.ndarray            # (N, 2) [model_index, scene_index]
    ransac: RansacResult           # restated for the accepted candidate
    icp: IcpResult
    fits: list[float]              # share of target points explained, per ransac.candidates
    timings: dict = field(default_factory=dict)


class Models:
    """Loads the heavy networks once, on first use."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._dino = self._gedi = None

    def dino(self):
        if self._dino is None:
            from .visual import DinoFeatures
            self._dino = DinoFeatures(self.cfg.dino_model, self.cfg.device, self.cfg.dino_input,
                                      self.cfg.mask_background)
        return self._dino

    def gedi(self):
        if self._gedi is None:
            from .geometric import GeDiFeatures
            c = self.cfg
            self._gedi = GeDiFeatures(c.gedi_radii, c.gedi_dim, c.gedi_lrf_points, c.gedi_patch_points,
                                      c.gedi_batch, c.device, seed=c.seed)
        return self._gedi


def describe_target(scene: SceneImage, mask: np.ndarray, obj: ObjectFeatures, cfg: Config, models: Models):
    """Sample the target's points and describe them with the object's PCA and GeDi."""
    rng = np.random.default_rng(cfg.seed)
    pts, pix = backproject(scene.depth, scene.K, mask)
    if len(pts) < 10:
        raise RuntimeError("mask has fewer than 10 pixels with valid depth")
    keep = remove_far_points(pts, cfg.outlier_radius * obj.diameter)
    pts, pix = pts[keep], pix[keep]
    sel = rng.choice(len(pts), min(cfg.n_scene_points, len(pts)), replace=False)
    sample, sample_pix = pts[sel], pix[sel]

    visual = geometric = None
    if cfg.features in ("fused", "visual"):
        visual = obj.pca(models.dino()(scene.rgb, mask, sample_pix))
    if cfg.features in ("fused", "geometric"):
        geometric = models.gedi()(sample, pts, obj.diameter)
    return sample, pts, select(visual, geometric, cfg.features)


def estimate_pose(scene: SceneImage, mask: np.ndarray, obj: ObjectFeatures, cfg: Config, models: Models) -> PoseResult:
    t = {}
    t0 = time.time()
    sample, support, scene_desc = describe_target(scene, mask, obj, cfg, models)
    t["describe_target"] = time.time() - t0

    t0 = time.time()
    model_desc = select(obj.visual, obj.geometric, cfg.features)
    pairs = match(model_desc, scene_desc)
    src, dst = obj.points[pairs[:, 0]].astype(np.float64), sample[pairs[:, 1]]
    rs = ransac(src, dst, cfg.ransac_inlier * obj.diameter, cfg.ransac_iters, cfg.ransac_batch,
                cfg.ransac_edge_ratio, cfg.ransac_confidence, cfg.seed, n_candidates=cfg.pose_candidates,
                min_angle=cfg.candidate_angle, min_trials=cfg.ransac_min_trials)
    t["match_ransac"] = time.time() - t0

    t0 = time.time()
    rs, ic, fits = refine_and_select(
        rs, src, dst, obj.normals.astype(np.float64), support, cfg.ransac_inlier * obj.diameter,
        cfg.icp_distance * obj.diameter, cfg.explained_distance * obj.diameter, cfg.icp_iters, cfg.icp_tolerance,
        model=obj.points.astype(np.float64))
    t["icp"] = time.time() - t0
    return PoseResult(ic.T, rs.T, sample, support, pairs, rs, ic, fits, t)
