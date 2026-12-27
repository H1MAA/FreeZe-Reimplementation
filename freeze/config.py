"""All tunable settings in one place.

Values marked "paper" come from Caraffa et al. (2024). Values marked "ours" are not given in
the paper and were chosen for this reimplementation; change them here, not in the code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY = ROOT / "third_party"
CHECKPOINTS = ROOT / "checkpoints"

# facebookresearch/dinov2 is loaded through torch.hub at this exact commit (Apache-2.0).
DINOV2_REPO = "facebookresearch/dinov2"
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


@dataclass
class Config:
    # Object (offline) side
    n_object_points: int = 5000        # paper: N = 5K points sampled on the CAD surface
    n_views: int = 162                 # ours: icosphere with 2 subdivisions (paper does not give R)
    render_size: int = 448             # ours: square render, the crop is resized to 224 anyway
    pixels_per_view: int = 20000       # ours: cap on lifted pixels per view, to bound memory

    # Scene (online) side
    n_scene_points: int = 1000         # paper: M = 1K points on the segmented target
    outlier_radius: float = 1.0        # ours: drop scene points farther than this many diameters
                                       # from the median point. No two points of the object are
                                       # more than 1 diameter apart, so none of its own points go;
                                       # the competition code used 0.5, which cut off thin flanges
    mask_background: bool = True       # ours: black out pixels outside the mask before DINOv2,
                                       # so scene crops look like the black-background renders

    # Visual features
    dino_model: str = "dinov2_vitg14"  # paper: DINOv2 ViT-g
    dino_input: int = 224              # paper: 224 x 224 input
    pca_dim: int = 64                  # paper: PCA to 64 dims; ours: fitted on the object's
                                       # averaged features and reused for the scene

    # Geometric features (GeDi, 3DMatch checkpoint)
    gedi_radii: tuple[float, ...] = (0.3, 0.4)  # paper: 30% and 40% of the object diameter
    gedi_dim: int = 32                 # paper: 32-d per scale, concatenated to 64-d
    gedi_lrf_points: int = 4000        # GeDi defaults
    gedi_patch_points: int = 512
    gedi_batch: int = 500

    # Which descriptor to match with: "fused" (paper), "visual" or "geometric" (ablations)
    features: str = "fused"

    # Registration (ours: the paper uses RANSAC + ICP without giving parameters)
    ransac_iters: int = 100_000
    ransac_batch: int = 2_000
    ransac_inlier: float = 0.05        # inlier distance, as a fraction of the diameter
    ransac_edge_ratio: float = 0.9     # triplet check: model and scene edge lengths must agree
    ransac_confidence: float = 0.999
    ransac_min_trials: int = 40_000    # keep sampling past the early stop, to find other candidates
    pose_candidates: int = 20          # hypotheses refined with ICP (paper: "several")
    candidate_angle: float = 25.0      # degrees by which candidates must differ in rotation
    explained_distance: float = 0.03   # candidates are ranked by the share of target points this
                                       # close to the posed model, as a fraction of the diameter
    flip_top: int = 3                  # also try this many of the best poses turned by 180 degrees
                                       # about each principal axis (0 turns this off)
    refine: bool = True                # False: return the RANSAC pose, without candidates or ICP
    nms_distance: float = 0.3          # poses from different masks closer than this many diameters
                                       # are the same instance
    icp_iters: int = 30
    icp_distance: float = 0.05         # ICP correspondence cut-off, fraction of the diameter
    icp_tolerance: float = 1e-6

    seed: int = 0
    device: str = "cuda"
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def object_key(self) -> str:
        """Everything that changes the cached object features."""
        return f"{self.dino_model}_v{self.n_views}_n{self.n_object_points}_p{self.pca_dim}"
