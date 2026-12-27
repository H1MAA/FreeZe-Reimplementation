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
class Target:
    """One segmented object in one image, described. Everything the CPU stage needs."""

    points: np.ndarray             # (M, 3) sampled target points, camera frame
    support: np.ndarray            # all target points kept after cleaning, camera frame
    visual: np.ndarray | None      # (M, 64), reduced with the object's PCA
    geometric: np.ndarray | None   # (M, 64)

    def save(self, path, **extra) -> None:
        arrays = {"points": self.points, "support": self.support, "visual": self.visual, "geometric": self.geometric}
        np.savez_compressed(path, **{k: v.astype(np.float32) for k, v in arrays.items() if v is not None}, **extra)

    @classmethod
    def load(cls, path) -> "Target":
        with np.load(path) as z:
            return cls(z["points"].astype(np.float64), z["support"].astype(np.float64),
                       z["visual"] if "visual" in z else None, z["geometric"] if "geometric" in z else None)


@dataclass
class PoseResult:
    T: np.ndarray                  # final model -> camera, metres
    T_ransac: np.ndarray
    target: Target
    matches: np.ndarray            # (N, 2) [model_index, scene_index]
    ransac: RansacResult           # restated for the accepted candidate
    icp: IcpResult
    fits: list[float]              # share of target points explained, per ransac.candidates
    timings: dict = field(default_factory=dict)

    @property
    def support(self) -> float:
        """How strongly the target backs this object: the share of matches agreeing on any one pose
        (few do when the mask is on something else) times the share of points the pose explains."""
        return max(h.inliers for h in self.ransac.candidates) / len(self.matches) * max(self.fits)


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


def describe_target(scene: SceneImage, mask: np.ndarray, obj: ObjectFeatures, cfg: Config, models: Models) -> Target:
    """Sample the target's points and describe them with the object's PCA and GeDi (GPU stage)."""
    rng = np.random.default_rng(cfg.seed)
    pts, pix = backproject(scene.depth, scene.K, mask)
    if len(pts) < 10:
        raise RuntimeError("mask has fewer than 10 pixels with valid depth")
    keep = remove_far_points(pts, cfg.outlier_radius * obj.diameter)
    pts, pix = pts[keep], pix[keep]
    if len(pts) < 10:
        raise RuntimeError("mask has fewer than 10 points near its centre")
    sel = rng.choice(len(pts), min(cfg.n_scene_points, len(pts)), replace=False)
    visual = geometric = None
    if cfg.features in ("fused", "visual"):
        visual = obj.pca(models.dino()(scene.rgb, mask, pix[sel]))
    if cfg.features in ("fused", "geometric"):
        geometric = models.gedi()(pts[sel], pts, obj.diameter)
    return Target(pts[sel], pts, visual, geometric)


def solve_pose(target: Target, obj: ObjectFeatures, cfg: Config) -> PoseResult:
    """Match, RANSAC, refine and select. CPU only, so saved targets can be re-solved without a GPU."""
    t, t0 = {}, time.time()
    pairs = match(select(obj.visual, obj.geometric, cfg.features),
                  select(target.visual, target.geometric, cfg.features))
    src, dst = obj.points[pairs[:, 0]].astype(np.float64), target.points[pairs[:, 1]]
    many = dict(n_candidates=cfg.pose_candidates, min_angle=cfg.candidate_angle,
                min_trials=cfg.ransac_min_trials) if cfg.refine else {}
    rs = ransac(src, dst, cfg.ransac_inlier * obj.diameter, cfg.ransac_iters, cfg.ransac_batch,
                cfg.ransac_edge_ratio, cfg.ransac_confidence, cfg.seed, **many)
    t["match_ransac"] = time.time() - t0

    t0 = time.time()
    rs, ic, fits = refine_and_select(
        rs, src, dst, obj.normals.astype(np.float64), target.support, cfg.ransac_inlier * obj.diameter,
        cfg.icp_distance * obj.diameter, cfg.explained_distance * obj.diameter, cfg.icp_iters if cfg.refine else 0,
        cfg.icp_tolerance, model=obj.points.astype(np.float64), flip_top=cfg.flip_top if cfg.refine else 0,
        seed=cfg.seed)
    t["icp"] = time.time() - t0
    return PoseResult(ic.T, rs.T, target, pairs, rs, ic, fits, t)


def select_poses(results: list[PoseResult], n: int, min_distance: float) -> list[int]:
    """Indices of up to n poses, best supported first, skipping repeats of the same instance.

    Segmentation scores are poorly calibrated, so more masks than instances are tried and the pose
    decides, as in the paper."""
    out: list[int] = []
    for i in sorted(range(len(results)), key=lambda i: -results[i].support):
        if all(np.linalg.norm(results[i].T[:3, 3] - results[j].T[:3, 3]) >= min_distance for j in out):
            out.append(i)
            if len(out) == n:
                break
    return out


def estimate_pose(scene: SceneImage, mask: np.ndarray, obj: ObjectFeatures, cfg: Config, models: Models) -> PoseResult:
    t0 = time.time()
    target = describe_target(scene, mask, obj, cfg, models)
    t1 = time.time() - t0
    res = solve_pose(target, obj, cfg)
    res.timings = {"describe_target": t1, **res.timings}
    return res
