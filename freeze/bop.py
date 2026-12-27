"""BOP benchmark pieces: the target list, published detections, results files and scoring.

Poses are kept in metres inside the package and written in millimetres, as BOP expects.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# Settings of the BOP Challenge 2019 protocol (bop_toolkit/scripts/eval_bop19_pose.py)
VSD_DELTA_MM = defaultdict(lambda: 15, itodd=5)
FRACTIONS = np.arange(0.05, 0.51, 0.05)            # VSD taus; VSD and MSSD thresholds
MSPD_PX = np.arange(5, 51, 5)                      # at an image width of 640 px


def load_targets(dataset: Path, every: int = 1, objects: list[int] | None = None) -> list[dict]:
    """Entries of test_targets_bop19.json, keeping every n-th image (all of its objects)."""
    targets = json.loads((Path(dataset) / "test_targets_bop19.json").read_text())
    images = sorted({(t["scene_id"], t["im_id"]) for t in targets})
    keep = set(images[::every])
    return [t for t in targets if (t["scene_id"], t["im_id"]) in keep and (not objects or t["obj_id"] in objects)]


def decode_rle(seg: dict) -> np.ndarray:
    """COCO uncompressed run-length mask: column-major runs, starting with background."""
    h, w = seg["size"]
    counts = np.asarray(seg["counts"], dtype=np.int64)
    values = np.arange(len(counts)) % 2 == 1
    return np.repeat(values, counts).reshape(w, h).T


def load_detections(path: Path) -> dict[tuple[int, int, int], list[dict]]:
    """Published detections (BOP default format) by (scene, image, object), best score first."""
    out = defaultdict(list)
    for d in json.loads(Path(path).read_text()):
        out[d["scene_id"], d["image_id"], d["category_id"]].append(d)
    for v in out.values():
        v.sort(key=lambda d: -d["score"])
    return out


def write_results(path: Path, rows: list[dict]) -> None:
    """BOP results csv. Each row: scene_id, im_id, obj_id, score, T (4x4, metres)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene_id", "im_id", "obj_id", "score", "R", "t", "time"])
        for r in rows:
            w.writerow([r["scene_id"], r["im_id"], r["obj_id"], f"{r['score']:.6f}",
                        " ".join(f"{x:.8f}" for x in r["T"][:3, :3].ravel()),
                        " ".join(f"{x:.6f}" for x in r["T"][:3, 3] * 1e3), -1])


class DepthRenderer:
    """The interface bop_toolkit's VSD needs, on pyrender: depth of one object at a pose, in mm."""

    def __init__(self, width: int, height: int):
        from . import render  # noqa: F401  picks the OpenGL platform before pyrender loads
        import pyrender

        self.pr, self.meshes = pyrender, {}
        self.r = pyrender.OffscreenRenderer(width, height)

    def add_object(self, obj_id: int, mesh) -> None:
        self.meshes[obj_id] = self.pr.Mesh.from_trimesh(mesh, smooth=False)

    def render_object(self, obj_id, R, t, fx, fy, cx, cy) -> dict:
        from .render import CV_TO_GL

        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, np.ravel(t)
        scene = self.pr.Scene()
        scene.add(self.meshes[obj_id], pose=CV_TO_GL @ T)
        # OpenGL samples pixel centres at +0.5, BOP's intrinsics put them at integers
        scene.add(self.pr.IntrinsicsCamera(fx, fy, cx + 0.5, cy + 0.5, znear=10.0, zfar=10000.0), pose=np.eye(4))
        return {"depth": self.r.render(scene, flags=self.pr.RenderFlags.DEPTH_ONLY)}


def score_poses(dataset: Path, targets: list[dict], poses: dict[tuple[int, int, int], list[tuple[float, np.ndarray]]],
                split: str = "test") -> list[dict]:
    """Per ground-truth instance: the share of thresholds passed for VSD, MSSD and MSPD.

    `poses` maps (scene, image, object) to [(score, T in metres), ...]. The errors come from
    bop_toolkit. Estimates are matched to instances greedily by score, separately per threshold, as
    in the toolkit's localisation protocol; averaging the rows gives AR.
    """
    import trimesh
    from bop_toolkit_lib import misc, pose_error
    from PIL import Image

    dataset = Path(dataset)
    info = json.loads((dataset / "models_eval" / "models_info.json").read_text())
    by_image = defaultdict(list)
    for t in targets:
        by_image[t["scene_id"], t["im_id"]].append(t)
    renderer, models, scenes, rows = None, {}, {}, []
    for (s, im), ts in sorted(by_image.items()):
        d = dataset / split / f"{s:06d}"
        if s not in scenes:
            scenes[s] = [json.loads((d / f"{n}.json").read_text()) for n in ("scene_camera", "scene_gt", "scene_gt_info")]
        cam, gt, gt_info = (x[str(im)] for x in scenes[s])
        K = np.array(cam["cam_K"], float).reshape(3, 3)
        depth = np.array(Image.open(d / "depth" / f"{im:06d}.png"), np.float32) * cam["depth_scale"]
        if renderer is None:
            renderer = DepthRenderer(depth.shape[1], depth.shape[0])
        for t in ts:
            o = t["obj_id"]
            if o not in models:
                mesh = trimesh.load(dataset / "models_eval" / f"obj_{o:06d}.ply", force="mesh", process=False)
                renderer.add_object(o, mesh)
                models[o] = (np.asarray(mesh.vertices), misc.get_symmetry_transformations(info[str(o)], 0.01),
                             info[str(o)]["diameter"])
            pts, syms, diameter = models[o]
            # the toolkit scores the inst_count most visible instances of each target
            gts = sorted((k for k, g in enumerate(gt) if g["obj_id"] == o), key=lambda k: -gt_info[k]["visib_fract"])
            gts = gts[:t["inst_count"]]
            ests = sorted(poses.get((s, im, o), []), key=lambda p: -p[0])[:t["inst_count"]]
            passed = {}
            for e, (_, T) in enumerate(ests):
                R, tr = T[:3, :3], T[:3, 3:] * 1e3
                for k in gts:
                    Rg, tg = np.array(gt[k]["cam_R_m2c"]).reshape(3, 3), np.array(gt[k]["cam_t_m2c"], float).reshape(3, 1)
                    vsd = np.array(pose_error.vsd(R, tr, Rg, tg, depth, K, VSD_DELTA_MM[dataset.name], FRACTIONS, True,
                                                  diameter, renderer, o))
                    mssd = pose_error.mssd(R, tr, Rg, tg, pts, syms) / diameter
                    mspd = pose_error.mspd(R, tr, Rg, tg, K, pts, syms) * 640 / depth.shape[1]
                    passed[e, k] = {"vsd": (vsd[:, None] < FRACTIONS[None]).ravel(), "mssd": mssd < FRACTIONS,
                                    "mspd": mspd < MSPD_PX}
            for k in gts:
                rows.append({"scene_id": s, "im_id": im, "obj_id": o, "gt": k, "visib": gt_info[k]["visib_fract"]})
            for m in ("vsd", "mssd", "mspd"):
                n = len(FRACTIONS) ** 2 if m == "vsd" else len(FRACTIONS)
                hit = {k: np.zeros(n, bool) for k in gts}
                for c in range(n):
                    free = list(gts)
                    for e in range(len(ests)):
                        k = next((k for k in free if passed[e, k][m][c]), None)
                        if k is not None:
                            hit[k][c] = True
                            free.remove(k)
                for row, k in zip(rows[-len(gts):], gts):
                    row[m] = float(hit[k].mean())
            for row in rows[-len(gts):]:
                row["ar"] = (row["vsd"] + row["mssd"] + row["mspd"]) / 3
    return rows
