"""Offline stage: describe the CAD model once and cache the result.

1. Sample N points on the mesh surface.
2. Render the model from views on an icosphere. For each view, lift the rendered pixels to 3D
   with the rendered depth, take their DINOv2 features, and add each pixel's feature to its
   nearest sampled point. Averaging over all views gives one visual feature per point. Only
   surfaces a view actually sees contribute, so occlusion is handled by the renderer.
3. Fit PCA on these averaged features (kept for the scene side) and reduce to 64-d.
4. Compute multi-scale GeDi descriptors on the sampled points.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .config import Config
from .data import ObjectModel
from .geometry import backproject, transform
from .render import Renderer, icosphere_directions
from .visual import PCA

_SUBDIV = {12: 0, 42: 1, 162: 2, 642: 3}


@dataclass
class ObjectFeatures:
    points: np.ndarray        # (N, 3) metres, object frame
    normals: np.ndarray       # (N, 3) unit surface normals, object frame
    visual: np.ndarray        # (N, pca_dim), after PCA
    geometric: np.ndarray | None  # (N, 64) or None if not computed
    pca: PCA
    diameter: float
    meta: dict

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")      # written whole, then renamed: other processes may be waiting
        np.savez_compressed(tmp, points=self.points, normals=self.normals, visual=self.visual,
                            geometric=self.geometric if self.geometric is not None else np.zeros((0,)),
                            pca_mean=self.pca.mean, pca_components=self.pca.components,
                            diameter=self.diameter, meta=np.array([repr(self.meta)]))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "ObjectFeatures":
        z = np.load(path, allow_pickle=False)
        geo = z["geometric"] if z["geometric"].size else None
        import ast
        return cls(z["points"], z["normals"], z["visual"], geo, PCA(z["pca_mean"], z["pca_components"]),
                   float(z["diameter"]), ast.literal_eval(str(z["meta"][0])))


def lift_view_features(view, points_tree: cKDTree, n_points: int, dino, max_pixels: int, max_dist: float,
                       rng: np.random.Generator):
    """Sum of DINOv2 features per sampled point for one rendered view, and hit counts."""
    pts_cam, pix = backproject(view.depth, view.K, view.mask)
    if len(pts_cam) == 0:
        return None, None
    if len(pts_cam) > max_pixels:
        keep = rng.choice(len(pts_cam), max_pixels, replace=False)
        pts_cam, pix = pts_cam[keep], pix[keep]
    pts_obj = transform(np.linalg.inv(view.T_cam_obj), pts_cam)
    d, nn = points_tree.query(pts_obj)
    ok = d < max_dist
    feats = dino(view.rgb, view.mask, pix[ok])
    # sum the pixel features of each sampled point: a sparse (points x pixels) one-hot product,
    # about 50x faster than np.add.at for 1536-d ViT-g features
    idx = nn[ok]
    onehot = sparse.csr_matrix((np.ones(len(idx), np.float32), (idx, np.arange(len(idx)))),
                               shape=(n_points, len(idx)))
    sums = np.asarray(onehot @ feats, dtype=np.float64)
    counts = np.bincount(idx, minlength=n_points)
    return sums, counts


def build_object_features(obj: ObjectModel, cfg: Config, dino, gedi=None, log=print) -> ObjectFeatures:
    rng = np.random.default_rng(cfg.seed)
    t0 = time.time()
    points, faces = _sample_surface(obj, cfg.n_object_points, cfg.seed)
    normals = np.asarray(obj.mesh.face_normals[faces], dtype=np.float32)
    tree = cKDTree(points)
    spacing = float(np.median(tree.query(points, k=2)[0][:, 1]))

    if cfg.n_views not in _SUBDIV:
        raise ValueError(f"n_views must be one of {sorted(_SUBDIV)} (icosphere sizes)")
    renderer = Renderer(obj.mesh, size=cfg.render_size)
    sums, counts = None, np.zeros(len(points), np.int64)
    for k, direction in enumerate(icosphere_directions(_SUBDIV[cfg.n_views])):
        view = renderer.render_direction(direction)
        s, c = lift_view_features(view, tree, len(points), dino, cfg.pixels_per_view, 3 * spacing, rng)
        if s is None:
            continue
        sums = s if sums is None else sums + s
        counts += c
        if (k + 1) % 20 == 0:
            log(f"  rendered and encoded {k + 1}/{cfg.n_views} views")
    renderer.close()

    seen = counts > 0
    raw = np.zeros_like(sums, dtype=np.float32)
    raw[seen] = (sums[seen] / counts[seen, None]).astype(np.float32)
    if (~seen).any():  # points no view saw (deep concavities): copy the nearest seen point
        j = cKDTree(points[seen]).query(points[~seen])[1]
        raw[~seen] = raw[seen][j]
    log(f"  visual: {seen.mean():.1%} of points seen by at least one view")

    pca = PCA.fit(raw, cfg.pca_dim)
    visual = pca(raw).astype(np.float32)

    geometric = None
    if gedi is not None:
        geometric = gedi(points, points, obj.diameter)
        log("  geometric: GeDi descriptors done")

    meta = {"obj_id": obj.obj_id, "model": str(obj.path.name), "key": cfg.object_key(),
            "seconds": round(time.time() - t0, 1)}
    return ObjectFeatures(points.astype(np.float32), normals, visual, geometric, pca, obj.diameter, meta)


def _sample_surface(obj: ObjectModel, n: int, seed: int):
    import trimesh

    pts, faces = trimesh.sample.sample_surface(obj.mesh, n, seed=seed)
    return np.asarray(pts, dtype=np.float64), faces


def load_or_build(obj: ObjectModel, cfg: Config, cache_dir: Path, dino_factory, gedi_factory, log=print) -> ObjectFeatures:
    """Cached object features; builds them (and the models they need) only when missing."""
    path = Path(cache_dir) / f"obj_{obj.obj_id:06d}_{cfg.object_key()}.npz"
    need_geo = cfg.features in ("fused", "geometric")
    if path.exists():
        feats = ObjectFeatures.load(path)
        if feats.geometric is not None or not need_geo:
            log(f"[offline] cached features: {path}")
            return feats
    log(f"[offline] building features for object {obj.obj_id} -> {path}")
    feats = build_object_features(obj, cfg, dino_factory(), gedi_factory() if need_geo else None, log)
    feats.save(path)
    return feats
