"""Render a CAD model from many viewpoints with pyrender (RGB, depth, mask, camera).

On a headless Linux box pyrender needs an OpenGL platform. setup.sh checks whether EGL (GPU)
or OSMesa (CPU) works in the container and saves the answer in .gl_platform; without that
file EGL is tried. PYOPENGL_PLATFORM, if set, takes precedence.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    _saved = Path(__file__).resolve().parents[1] / ".gl_platform"   # written by setup.sh
    os.environ.setdefault("PYOPENGL_PLATFORM", _saved.read_text().strip() if _saved.exists() else "egl")

import pyrender  # noqa: E402  (must come after PYOPENGL_PLATFORM is set)

# OpenCV camera (x right, y down, z forward) <-> OpenGL camera (x right, y up, z backward)
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass
class View:
    rgb: np.ndarray        # (S, S, 3) uint8
    depth: np.ndarray      # (S, S) float32 metres, 0 = background
    mask: np.ndarray       # (S, S) bool
    K: np.ndarray          # (3, 3)
    T_cam_obj: np.ndarray  # (4, 4) object -> camera, OpenCV convention


def icosphere_directions(subdivisions: int) -> np.ndarray:
    """Unit viewing directions: 12, 42, 162, 642 ... for 0, 1, 2, 3 subdivisions."""
    return np.asarray(trimesh.creation.icosphere(subdivisions=subdivisions).vertices)


def look_at(direction: np.ndarray, distance: float, centre: np.ndarray) -> np.ndarray:
    """Camera-to-object transform (OpenCV) for a camera at centre + distance * direction looking at centre."""
    eye = centre + distance * direction
    z = (centre - eye) / np.linalg.norm(centre - eye)          # forward
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)                                          # down
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = eye
    return T


class Renderer:
    def __init__(self, mesh: trimesh.Trimesh, size: int = 448, fill: float = 0.85):
        self.size = size
        self.radius = float(np.linalg.norm(mesh.vertices - mesh.bounding_box.centroid, axis=1).max())
        self.centre = np.asarray(mesh.bounding_box.centroid)
        self.f = size * 1.2
        # distance at which the bounding sphere fills `fill` of the image width
        self.distance = self.radius * self.f / (fill * size / 2)
        self.K = np.array([[self.f, 0, size / 2], [0, self.f, size / 2], [0, 0, 1.0]])

        if mesh.visual.kind is None:
            material = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=[0.6, 0.6, 0.6, 1.0], metallicFactor=0.0, roughnessFactor=0.7)
            pm = pyrender.Mesh.from_trimesh(mesh, material=material, smooth=False)
        else:
            pm = pyrender.Mesh.from_trimesh(mesh, smooth=False)
        self.scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.25, 0.25, 0.25])
        self.scene.add(pm)
        cam = pyrender.IntrinsicsCamera(self.f, self.f, size / 2, size / 2,
                                        znear=max(self.distance - 2 * self.radius, 1e-3),
                                        zfar=self.distance + 2 * self.radius)
        self.cam_node = self.scene.add(cam, pose=np.eye(4))
        self.light_node = self.scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0), pose=np.eye(4))
        self.r = pyrender.OffscreenRenderer(size, size)

    def render(self, T_obj_cam: np.ndarray) -> View:
        """Render with the camera at T_obj_cam (camera -> object, OpenCV convention)."""
        pose_gl = T_obj_cam @ CV_TO_GL
        self.scene.set_pose(self.cam_node, pose_gl)
        self.scene.set_pose(self.light_node, pose_gl)   # head light
        color, depth = self.r.render(self.scene)
        mask = depth > 0
        return View(color[..., :3].copy(), depth.astype(np.float32), mask, self.K.copy(), np.linalg.inv(T_obj_cam))

    def render_direction(self, direction: np.ndarray) -> View:
        return self.render(look_at(direction, self.distance, self.centre))

    def render_rotation(self, R_obj_cam: np.ndarray) -> View:
        """Camera orientation given; it is placed on the viewing sphere looking at the centre."""
        T = np.eye(4)
        T[:3, :3] = R_obj_cam
        T[:3, 3] = self.centre - self.distance * R_obj_cam[:, 2]
        return self.render(T)

    def close(self) -> None:
        self.r.delete()
