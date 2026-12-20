"""Pure-PyTorch versions of the four PointNet++ ops GeDi's network uses.

GeDi's network calls furthest-point sampling, gather, ball query and grouping from
Erik Wijmans' Pointnet2_PyTorch CUDA extension (Unlicense). That extension has to be compiled
with nvcc, which is easy on a Linux GPU box (setup.sh does it) but not on every machine. When
the compiled ops are missing, `freeze.geometric` uses this module instead. It reproduces the
kernels' semantics, including their edge cases:

- furthest-point sampling starts at index 0 and skips points with squared norm <= 1e-3;
- ball query returns the first `nsample` points inside the radius in index order, pads the
  remaining slots with the first point found, and returns zeros when none is found.

It is slower than the CUDA build and meant for testing and small runs.
"""

from __future__ import annotations

import torch
from torch import nn


def furthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """(B, N, 3) -> (B, npoint) int indices."""
    B, N, _ = xyz.shape
    valid = (xyz ** 2).sum(-1) > 1e-3
    dist = torch.full((B, N), 1e10, device=xyz.device, dtype=xyz.dtype)
    idx = torch.zeros((B, npoint), dtype=torch.long, device=xyz.device)
    old = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for j in range(1, npoint):
        d = ((xyz - xyz[ar, old][:, None]) ** 2).sum(-1)
        dist = torch.where(valid, torch.minimum(dist, d), dist)
        old = torch.where(valid, dist, torch.full_like(dist, -1.0)).argmax(1)
        idx[:, j] = old
    return idx.int()


def gather_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """(B, C, N), (B, npoint) -> (B, C, npoint)."""
    idx = idx.long()
    return torch.gather(features, 2, idx[:, None].expand(-1, features.shape[1], -1))


def ball_query(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """(B, N, 3) points, (B, S, 3) centres -> (B, S, nsample) int indices."""
    B, N, _ = xyz.shape
    d2 = ((new_xyz[:, :, None] - xyz[:, None]) ** 2).sum(-1)           # (B, S, N)
    ar = torch.arange(N, device=xyz.device).expand_as(d2)
    cand = torch.where(d2 < radius * radius, ar, torch.full_like(ar, N))
    first = cand.sort(-1).values[..., :nsample]                          # in index order
    head = first[..., :1]
    out = torch.where(first == N, head, first)                           # pad with first hit
    out = torch.where(out == N, torch.zeros_like(out), out)              # no hit at all
    return out.int()


def grouping_operation(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """(B, C, N), (B, S, k) -> (B, C, S, k)."""
    B, C, _ = features.shape
    _, S, k = idx.shape
    flat = idx.long().reshape(B, 1, S * k).expand(-1, C, -1)
    return torch.gather(features, 2, flat).reshape(B, C, S, k)


class QueryAndGroup(nn.Module):
    def __init__(self, radius: float, nsample: int, use_xyz: bool = True):
        super().__init__()
        self.radius, self.nsample, self.use_xyz = radius, nsample, use_xyz

    def forward(self, xyz, new_xyz, features=None):
        idx = ball_query(self.radius, self.nsample, xyz, new_xyz)
        grouped = grouping_operation(xyz.transpose(1, 2).contiguous(), idx)
        grouped = grouped - new_xyz.transpose(1, 2).unsqueeze(-1)
        if features is None:
            return grouped
        gf = grouping_operation(features, idx)
        return torch.cat([grouped, gf], 1) if self.use_xyz else gf


class GroupAll(nn.Module):
    def __init__(self, use_xyz: bool = True):
        super().__init__()
        self.use_xyz = use_xyz

    def forward(self, xyz, new_xyz, features=None):
        grouped = xyz.transpose(1, 2).unsqueeze(2)
        if features is None:
            return grouped
        gf = features.unsqueeze(2)
        return torch.cat([grouped, gf], 1) if self.use_xyz else gf
