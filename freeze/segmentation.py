"""Target segmentation.

One backend: the Instance Segmentation Model (ISM) of SAM-6D (Lin et al., CVPR 2024), used
from the pinned submodule `third_party/SAM-6D`. SAM proposes masks over the whole image and
each proposal is scored against templates of the CAD model with DINOv2 (semantic, appearance
and geometric scores). This follows SAM-6D's `run_inference_custom.py`.

SAM-6D renders its 42 templates with BlenderProc. Here they are rendered with the same
pyrender code as the offline stage, at the same 42 camera orientations SAM-6D uses
(`cam_poses_level0.npy`), so the geometric score's template poses still apply.

For debugging and for the example, `gt_mask` reads the dataset's ground-truth visible masks
instead, which separates pose errors from segmentation errors.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import CHECKPOINTS, THIRD_PARTY
from .data import ObjectModel, SceneImage
from .render import Renderer

ISM_DIR = THIRD_PARTY / "SAM-6D" / "SAM-6D" / "Instance_Segmentation_Model"


@dataclass
class Detection:
    mask: np.ndarray   # (H, W) bool
    score: float


def render_ism_templates(obj: ObjectModel, out_dir: Path, size: int = 448) -> Path:
    """Write rgb_i.png, mask_i.png, xyz_i.npy for SAM-6D's 42 level-0 template views."""
    out_dir = Path(out_dir)
    if len(list(out_dir.glob("xyz_*.npy"))) == 42:
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_poses = np.load(ISM_DIR / "utils" / "poses" / "predefined_poses" / "cam_poses_level0.npy")
    r = Renderer(obj.mesh, size=size)
    for i, c2w in enumerate(cam_poses):
        v = r.render_rotation(c2w[:3, :3])
        Image.fromarray(v.rgb).save(out_dir / f"rgb_{i}.png")
        Image.fromarray(v.mask.astype(np.uint8) * 255).save(out_dir / f"mask_{i}.png")
        np.save(out_dir / f"xyz_{i}.npy", np.zeros((1, 1, 3), np.float16))  # SAM-6D only counts these
    r.close()
    return out_dir


class Sam6dSegmenter:
    def __init__(self, device: str = "cuda", stability_score_thresh: float = 0.97,
                 checkpoints: Path = CHECKPOINTS):
        import torch
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from hydra.utils import instantiate

        if str(ISM_DIR) not in sys.path:
            sys.path.insert(0, str(ISM_DIR))
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(ISM_DIR / "configs"), version_base=None):
            cfg = compose(config_name="run_inference.yaml")
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(ISM_DIR / "configs" / "model"), version_base=None):
            cfg.model = compose(config_name="ISM_sam.yaml")
        cfg.model.segmentor_model.stability_score_thresh = stability_score_thresh
        cfg.model.segmentor_model.sam.checkpoint_dir = str(Path(checkpoints) / "segment-anything")
        cfg.model.descriptor_model.checkpoint_dir = str(Path(checkpoints) / "dinov2")

        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        model = instantiate(cfg.model)
        model.descriptor_model.model = model.descriptor_model.model.to(self.device)
        model.descriptor_model.model.device = self.device
        model.segmentor_model.predictor.model = model.segmentor_model.predictor.model.to(self.device)
        self.model = model

    def _load_templates(self, template_dir: Path) -> None:
        from utils.bbox_utils import CropResizePad

        torch = self.torch
        n = len(list(Path(template_dir).glob("xyz_*.npy")))
        boxes, masks, templates = [], [], []
        for i in range(n):
            image = Image.open(template_dir / f"rgb_{i}.png")
            mask = Image.open(template_dir / f"mask_{i}.png")
            boxes.append(mask.getbbox())
            image = torch.from_numpy(np.array(image.convert("RGB")) / 255).float()
            mask = torch.from_numpy(np.array(mask.convert("L")) / 255).float()
            templates.append(image * mask[:, :, None])
            masks.append(mask.unsqueeze(-1))
        templates = torch.stack(templates).permute(0, 3, 1, 2)
        masks = torch.stack(masks).permute(0, 3, 1, 2)
        boxes = torch.tensor(np.array(boxes))
        proc = CropResizePad(224)
        templates = proc(images=templates, boxes=boxes).to(self.device)
        masks_cropped = proc(images=masks, boxes=boxes).to(self.device)
        dm = self.model.descriptor_model
        self.model.ref_data = {
            "descriptors": dm.compute_features(templates, token_name="x_norm_clstoken").unsqueeze(0).data,
            "appe_descriptors": dm.compute_masked_patch_feature(templates, masks_cropped[:, 0]).unsqueeze(0).data,
        }

    def __call__(self, obj: ObjectModel, scene: SceneImage, template_dir: Path) -> list[Detection]:
        """All proposals for `obj`, best first."""
        from model.utils import Detections
        from utils.poses.pose_utils import get_obj_poses_from_template_level, load_index_level_in_level2

        torch, m = self.torch, self.model
        with torch.no_grad():
            self._load_templates(Path(template_dir))
            dets = Detections(m.segmentor_model.generate_masks(scene.rgb))
            q_desc, q_appe = m.descriptor_model.forward(scene.rgb, dets)
            idx, pred_idx, sem_score, best_tpl = m.compute_semantic_score(q_desc)
            dets.filter(idx)
            q_appe = q_appe[idx, :]
            appe_score, ref_aux = m.compute_appearance_score(best_tpl, pred_idx, q_appe)

            batch = {
                "depth": torch.from_numpy(scene.depth_raw.astype(np.int32)).unsqueeze(0).to(self.device),
                "cam_intrinsic": torch.from_numpy(scene.K).unsqueeze(0).to(self.device),
                "depth_scale": torch.tensor([scene.depth_scale]).to(self.device),
            }
            poses = get_obj_poses_from_template_level(level=2, pose_distribution="all")
            poses[:, :3, 3] *= 0.4
            poses = torch.tensor(poses).float().to(self.device)
            m.ref_data["poses"] = poses[load_index_level_in_level2(0, "all"), :, :]
            pts = obj.mesh.sample(2048).astype(np.float32)          # metres, as SAM-6D expects
            m.ref_data["pointcloud"] = torch.tensor(pts).unsqueeze(0).to(self.device)
            uv = m.project_template_to_image(best_tpl, pred_idx, batch, dets.masks)
            geo_score, vis_ratio = m.compute_geometric_score(uv, dets, q_appe, ref_aux, visible_thred=m.visible_thred)
            score = (sem_score + appe_score + geo_score * vis_ratio) / (1 + 1 + vis_ratio)
            dets.add_attribute("scores", score)
            dets.to_numpy()
        order = np.argsort(-dets.scores)
        return [Detection(dets.masks[i].astype(bool), float(dets.scores[i])) for i in order]


def gt_mask(gt_instances: list[dict], rank: int = 0) -> Detection:
    """Ground-truth visible mask of the `rank`-th most visible instance."""
    inst = sorted(gt_instances, key=lambda g: -(g["visib_fract"] or 0))[rank]
    return Detection(inst["mask"], float(inst["visib_fract"] or 1.0))
