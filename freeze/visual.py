"""DINOv2 per-pixel features (visual branch).

An image is cropped to a square box around the mask, resized to 224 x 224 and passed through
DINOv2. Its 16 x 16 grid of patch tokens is bilinearly interpolated back to crop resolution,
read only at the pixels we need. `grid_sample` does that interpolation at the requested
pixels without building the full-resolution feature map.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .config import DINOV2_COMMIT, DINOV2_REPO
from .geometry import square_box

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DinoFeatures:
    def __init__(self, model: str = "dinov2_vitg14", device: str = "cuda", input_size: int = 224,
                 mask_background: bool = True):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.net = torch.hub.load(f"{DINOV2_REPO}:{DINOV2_COMMIT}", model,
                                  trust_repo=True, skip_validation=True).to(self.device).eval()
        self.dim = self.net.embed_dim
        self.input_size = input_size
        self.mask_background = mask_background

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, mask: np.ndarray, pixels: np.ndarray) -> np.ndarray:
        """Features (P, C) at integer pixels (P, 2) = (u, v) of `rgb`, using `mask` to crop."""
        y0, y1, x0, x1 = square_box(mask)
        crop = rgb[y0:y1, x0:x1]
        if self.mask_background:
            crop = crop * mask[y0:y1, x0:x1, None]
        h, w = crop.shape[:2]

        img = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1)[None].float() / 255
        img = F.interpolate(img, size=(self.input_size, self.input_size), mode="bicubic",
                            align_corners=False).clamp(0, 1)
        img = ((img - MEAN) / STD).to(self.device)
        tokens = self.net.forward_features(img)["x_norm_patchtokens"]       # (1, g*g, C)
        g = self.input_size // self.net.patch_size
        grid = tokens.reshape(1, g, g, -1).permute(0, 3, 1, 2)             # (1, C, g, g)

        # pixel centres in the crop -> [-1, 1], matching interpolate(align_corners=False)
        u = (pixels[:, 0] - x0 + 0.5) / w * 2 - 1
        v = (pixels[:, 1] - y0 + 0.5) / h * 2 - 1
        loc = torch.from_numpy(np.stack([u, v], 1)).float().to(self.device).view(1, 1, -1, 2)
        out = []
        for chunk in loc.split(50_000, dim=2):
            f = F.grid_sample(grid.float(), chunk, mode="bilinear", align_corners=False)
            out.append(f[0, :, 0].T)
        return torch.cat(out).cpu().numpy().astype(np.float32)


class PCA:
    """PCA fitted once (on the object) and applied to both object and scene features."""

    def __init__(self, mean: np.ndarray, components: np.ndarray):
        self.mean, self.components = mean, components

    @classmethod
    def fit(cls, X: np.ndarray, k: int) -> "PCA":
        mean = X.mean(0)
        _, _, Vt = np.linalg.svd(X - mean, full_matrices=False)
        return cls(mean.astype(np.float32), Vt[:k].astype(np.float32))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) @ self.components.T
