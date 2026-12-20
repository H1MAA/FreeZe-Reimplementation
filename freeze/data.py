"""Readers for BOP-format datasets (models, scenes, cameras, ground truth).

Everything is converted to metres on load. BOP stores CAD models and translations in
millimetres and depth images in units of `depth_scale` millimetres.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


@dataclass
class ObjectModel:
    obj_id: int
    mesh: trimesh.Trimesh          # metres, object frame
    diameter: float                # metres
    info: dict                     # raw models_info.json entry (mm)
    path: Path


@dataclass
class SceneImage:
    rgb: np.ndarray                # (H, W, 3) uint8
    depth: np.ndarray              # (H, W) float32, metres, 0 where invalid
    K: np.ndarray                  # (3, 3)
    depth_raw: np.ndarray          # (H, W) as stored, for SAM-6D
    depth_scale: float             # mm per raw depth unit
    scene_dir: Path
    image_id: int
    camera: str


def load_object(models_dir: str | Path, obj_id: int) -> ObjectModel:
    models_dir = Path(models_dir)
    info = json.loads((models_dir / "models_info.json").read_text())[str(obj_id)]
    path = models_dir / f"obj_{obj_id:06d}.ply"
    mesh = trimesh.load(path, force="mesh", process=False)
    mesh.apply_scale(1e-3)
    return ObjectModel(obj_id, mesh, info["diameter"] * 1e-3, info, path)


def load_scene_image(scene_dir: str | Path, image_id: int, camera: str = "photoneo") -> SceneImage:
    scene_dir = Path(scene_dir)
    suffix = f"_{camera}" if camera else ""
    cams = json.loads((scene_dir / f"scene_camera{suffix}.json").read_text())
    cam = cams[str(image_id)]
    rgb = Image.open(scene_dir / f"rgb{suffix}" / f"{image_id:06d}.png").convert("RGB")
    depth_raw = np.array(Image.open(scene_dir / f"depth{suffix}" / f"{image_id:06d}.png"))
    scale = float(cam.get("depth_scale", 1.0))
    depth = depth_raw.astype(np.float32) * scale * 1e-3
    K = np.array(cam["cam_K"], dtype=np.float64).reshape(3, 3)
    return SceneImage(np.array(rgb), depth, K, depth_raw, scale, scene_dir, image_id, camera)


def load_gt(scene: SceneImage, obj_id: int) -> list[dict]:
    """Ground-truth instances of one object: pose (4x4, metres), visible mask, visible fraction."""
    suffix = f"_{scene.camera}" if scene.camera else ""
    gt = json.loads((scene.scene_dir / f"scene_gt{suffix}.json").read_text())[str(scene.image_id)]
    info_path = scene.scene_dir / f"scene_gt_info{suffix}.json"
    info = json.loads(info_path.read_text())[str(scene.image_id)] if info_path.exists() else [{}] * len(gt)
    out = []
    for k, (g, gi) in enumerate(zip(gt, info)):
        if g["obj_id"] != obj_id:
            continue
        T = np.eye(4)
        T[:3, :3] = np.array(g["cam_R_m2c"]).reshape(3, 3)
        T[:3, 3] = np.array(g["cam_t_m2c"]) * 1e-3
        mpath = scene.scene_dir / f"mask_visib{suffix}" / f"{scene.image_id:06d}_{k:06d}.png"
        mask = np.array(Image.open(mpath)) > 0 if mpath.exists() else None
        out.append({"index": k, "T": T, "mask": mask, "visib_fract": gi.get("visib_fract")})
    return out
