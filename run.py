"""Estimate the 6D pose of one CAD model in one RGB-D image.

    python run.py                                  # the downloaded example, SAM-6D masks
    python run.py --mask gt                        # same, with the ground-truth mask
    python run.py --obj 0 --scene 000012 --image 0 --features visual

The offline stage (object features) runs once per object and is cached under cache/.
Outputs go to outputs/<scene>_<image>_obj<id>/: pose.json, overlay.png and trace.npz (the
matches, RANSAC hypotheses and ICP iterates that scripts/export_registration.py reads).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from freeze.config import ROOT, Config
from freeze.data import load_gt, load_object, load_scene_image
from freeze.geometry import add_metric, pose_error
from freeze.offline import load_or_build
from freeze.pipeline import Models, estimate_pose, select_poses
from freeze.visualize import overlay


def hardware() -> dict:
    """GPU name, total memory and peak memory used by PyTorch in this process (GB)."""
    import platform

    import torch

    info = {"torch": torch.__version__, "python": platform.python_version(), "os": platform.platform()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({"gpu": props.name, "gpu_memory_gb": round(props.total_memory / 2**30, 1),
                     "cuda": torch.version.cuda,
                     "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                     "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
    return info


def git_state() -> dict:
    """Commit of this checkout and whether tracked files differ from it."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def parse() -> tuple[argparse.Namespace, Config]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=str(ROOT / "data" / "ipd"), help="BOP dataset root")
    p.add_argument("--split", default="val")
    p.add_argument("--obj", type=int, default=0)
    p.add_argument("--scene", default="000012")
    p.add_argument("--image", type=int, default=0)
    p.add_argument("--camera", default="photoneo", help="BOP camera suffix ('' for single-camera datasets)")
    p.add_argument("--mask", choices=["sam6d", "gt"], default="sam6d")
    p.add_argument("--rank", type=int, default=0,
                   help="which pose (SAM-6D: best supported first) or GT instance (by visibility)")
    p.add_argument("--masks", type=int, default=6, help="SAM-6D detections to try before ranking the poses")
    p.add_argument("--features", choices=["fused", "visual", "geometric"], default="fused")
    p.add_argument("--dino", default="dinov2_vitg14")
    p.add_argument("--views", type=int, default=162, choices=[12, 42, 162, 642])
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default=str(ROOT / "cache"))
    p.add_argument("--out", default=str(ROOT / "outputs"))
    a = p.parse_args()
    cfg = Config(features=a.features, dino_model=a.dino, n_views=a.views, device=a.device, seed=a.seed)
    return a, cfg


def main() -> None:
    a, cfg = parse()
    dataset = Path(a.dataset)
    obj = load_object(dataset / "models", a.obj)
    scene = load_scene_image(dataset / a.split / a.scene, a.image, a.camera)
    gts = load_gt(scene, a.obj)
    models = Models(cfg)
    t_start = time.time()

    feats = load_or_build(obj, cfg, Path(a.cache) / dataset.name, models.dino, models.gedi)

    if a.mask == "gt":
        from freeze.segmentation import gt_mask
        if not gts:
            raise SystemExit("no ground truth for this object in this image")
        dets = [gt_mask(gts, a.rank)]
    else:
        from freeze.segmentation import Sam6dSegmenter, render_ism_templates
        tpl = render_ism_templates(obj, Path(a.cache) / dataset.name / f"ism_templates_obj_{a.obj:06d}")
        dets = Sam6dSegmenter(cfg.device)(obj, scene, tpl)
        if not dets:
            raise SystemExit("SAM-6D returned no detection")
        dets = dets[:max(a.masks, a.rank + 1)]
    results, used = [], []
    for i, d in enumerate(dets):
        try:
            results.append(estimate_pose(scene, d.mask, feats, cfg, models))
        except RuntimeError as e:
            print(f"[segment] mask {i} skipped: {e}")
            continue
        used.append(d)
        print(f"[segment] mask {i}: {int(d.mask.sum())} px, mask score {d.score:.3f}, pose support {results[-1].support:.3f}")
    order = select_poses(results, len(results), cfg.nms_distance * obj.diameter)
    pick = 0 if a.mask == "gt" else a.rank
    if pick >= len(order):
        raise SystemExit(f"only {len(order)} distinct poses found")
    res, det = results[order[pick]], used[order[pick]]
    total = time.time() - t_start
    k = [h.trial for h in res.ransac.candidates].index(res.ransac.best.trial)
    print(f"[ransac ] {res.ransac.trials} trials, {len(res.fits)} candidates; accepted number {k + 1} by matches "
          f"({res.ransac.best.inliers}/{len(res.matches)}), explaining {res.fits[k]:.1%} of the target")
    print(f"[icp    ] {len(res.icp.iterates)} iterations, fitness {res.icp.fitness:.2f}, rmse {res.icp.rmse * 1e3:.2f} mm")
    np.set_printoptions(precision=4, suppress=True)
    print("[pose   ] model -> camera (metres):\n", res.T)

    report = {"object": a.obj, "scene": a.scene, "image": a.image, "camera": a.camera, "mask": a.mask,
              "rank": a.rank, "mask_score": det.score, "pose_support": round(res.support, 4), "masks_tried": len(dets), "features": cfg.features, "dino": cfg.dino_model, "T_model_to_camera_m": res.T.tolist(), "T_ransac_m": res.T_ransac.tolist(),
              "ransac": {"trials": res.ransac.trials, "inliers": res.ransac.best.inliers, "matches": len(res.matches)},
              "candidates": [{"inliers": h.inliers, "explained": round(f, 4), "accepted": i == k}
                             for i, (h, f) in enumerate(zip(res.ransac.candidates, res.fits))],
              "icp": {"iterations": len(res.icp.iterates), "fitness": res.icp.fitness, "rmse_m": res.icp.rmse},
              "timings_s": {**{k: round(v, 2) for k, v in res.timings.items()}, "total_incl_offline": round(total, 2)},
              "hardware": hardware(), "git": git_state(), "config": cfg.to_dict()}
    hw = report["hardware"]
    if "gpu" in hw:
        print(f"[gpu    ] {hw['gpu']} ({hw['gpu_memory_gb']} GB), peak PyTorch memory {hw['peak_reserved_gb']} GB reserved")

    T_gt = None
    if gts:  # one-image sanity check against the closest ground-truth instance, not an evaluation
        g = min(gts, key=lambda g: np.linalg.norm(g["T"][:3, 3] - res.T[:3, 3]))
        T_gt = g["T"]
        sym = bool(obj.info.get("symmetries_discrete") or obj.info.get("symmetries_continuous"))
        rot, tra = pose_error(res.T, T_gt)
        add = add_metric(res.T, T_gt, feats.points, symmetric=sym)
        report["sanity_check_vs_gt"] = {"gt_instance": g["index"], "rot_err_deg": round(rot, 2),
                                        "trans_err_mm": round(tra, 2), "add_mm": round(add * 1e3, 2),
                                        "add_over_diameter": round(add / obj.diameter, 3), "add_s": sym}
        print(f"[check  ] vs GT instance {g['index']}: {rot:.1f} deg, {tra:.1f} mm, "
              f"ADD{'-S' if sym else ''} {add / obj.diameter:.1%} of the diameter")

    out = Path(a.out) / f"{a.scene}_{a.image:06d}_obj{a.obj:06d}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pose.json").write_text(json.dumps(report, indent=2))
    Image.fromarray(overlay(scene.rgb, scene.K, feats.points, res.T, obj.diameter, det.mask, T_gt)).save(out / "overlay.png")
    hist = res.ransac.history
    np.savez_compressed(
        out / "trace.npz", model_points=feats.points, scene_points=res.target.points, matches=res.matches,
        ransac_inliers=res.ransac.inliers, ransac_T=np.array([h.T for h in hist]),
        ransac_trial=np.array([h.trial for h in hist]), ransac_count=np.array([h.inliers for h in hist]),
        ransac_best_trial=res.ransac.best.trial, ransac_refit=res.T_ransac,
        icp=np.array(res.icp.iterates).reshape(-1, 4, 4), final=res.T, mask=det.mask,
        meta=np.array([json.dumps({"scene": f"ipd/{a.split}/{a.scene}/{a.image:06d}/{a.camera}",
                                   "object": f"obj_{a.obj:06d}", **report["git"]})]))
    print(f"[output ] {out}")


if __name__ == "__main__":
    main()
