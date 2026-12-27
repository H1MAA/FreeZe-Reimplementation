"""Run and score a BOP dataset (6D localisation) in three steps.

    python scripts/bop_run.py features --dataset data/lmo --detections data/lmo/cnos.json --every 4   # GPU
    python scripts/bop_run.py solve    --dataset data/lmo --tag vitg                                  # CPU only
    python scripts/bop_run.py score    --dataset data/lmo --tag vitg                                  # CPU only

`features` describes every (image, object, mask) once with DINOv2 and GeDi and saves the result under
outputs/bop/<dataset>/<tag>/targets/. That is the only step that needs a GPU, and the saved files hold
the visual and geometric descriptors separately. So `solve` can be repeated on any CPU to try other
solver settings, or one feature type alone, without running the networks again.

Several processes can share the `features` work: start each with --shard 0/3, --shard 1/3, ...
Existing files are skipped, so an interrupted run continues where it stopped.

`solve` writes a results file in the BOP format, which bop_toolkit's own scripts also accept.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    if len(sys.argv) > 1 and sys.argv[1] == "solve":    # one thread per worker process
        os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from freeze.bop import decode_rle, load_detections, load_targets, score_poses, write_results  # noqa: E402
from freeze.config import Config  # noqa: E402
from freeze.offline import ObjectFeatures  # noqa: E402
from freeze.pipeline import Target, select_poses, solve_pose  # noqa: E402


def key(t: dict) -> str:
    return f"{t['scene_id']:06d}_{t['im_id']:06d}_{t['obj_id']:06d}"


def features(a: argparse.Namespace, out: Path) -> None:
    from freeze.data import load_object, load_scene_image
    from freeze.offline import load_or_build
    from freeze.pipeline import Models, describe_target

    cfg = Config(features=a.features, dino_model=a.dino, n_views=a.views, device=a.device)
    models, dataset = Models(cfg), Path(a.dataset)
    targets = load_targets(dataset, a.every, a.objects)
    (out / "targets").mkdir(parents=True, exist_ok=True)
    (out / "objects").mkdir(exist_ok=True)
    shard, shards = (int(x) for x in a.shard.split("/"))
    if shard == 0:
        (out / "targets.json").write_text(json.dumps(targets))
        (out / "features.json").write_text(json.dumps({"dataset": str(dataset), "every": a.every, "detections":
            a.detections or "ground truth", "extra_masks": a.extra_masks, "config": cfg.to_dict()}, indent=2))
    dets = load_detections(a.detections) if a.detections else None
    objects = {}
    for o in sorted({t["obj_id"] for t in targets})[shard::shards]:       # build each object once
        load_or_build(load_object(dataset / "models", o), cfg, ROOT / "cache" / dataset.name, models.dino, models.gedi)

    images = defaultdict(list)
    for t in targets:
        images[t["scene_id"], t["im_id"]].append(t)
    todo, n, t0 = sorted(images.items())[shard::shards], 0, time.time()
    for i, ((s, im), ts) in enumerate(todo):
        scene = gts = None
        for t in ts:
            o = t["obj_id"]
            if dets is None:
                n_masks = t["inst_count"]
            else:
                n_masks = min(t["inst_count"] + a.extra_masks, len(dets[s, im, o]))
            todo_k = [k for k in range(n_masks) if not (out / "targets" / f"{key(t)}_{k:02d}.npz").exists()]
            if not todo_k:
                continue
            if o not in objects:
                path = ROOT / "cache" / dataset.name / f"obj_{o:06d}_{cfg.object_key()}.npz"
                while not path.exists():                                 # another shard is building it
                    time.sleep(2)
                time.sleep(1)
                objects[o] = ObjectFeatures.load(path)
                (out / "objects" / f"{o:06d}.npz").write_bytes(path.read_bytes())
            if scene is None:
                scene = load_scene_image(dataset / a.split / f"{s:06d}", im, camera="")
                gts = json.loads((dataset / a.split / f"{s:06d}" / "scene_gt.json").read_text())[str(im)] if dets is None else None
            for k in todo_k:
                if dets is None:
                    from PIL import Image

                    g = [q for q, x in enumerate(gts) if x["obj_id"] == o][k]
                    mask = np.array(Image.open(dataset / a.split / f"{s:06d}" / "mask_visib" / f"{im:06d}_{g:06d}.png")) > 0
                    score = 1.0
                else:
                    d = dets[s, im, o][k]
                    mask, score = decode_rle(d["segmentation"]), d["score"]
                path = out / "targets" / f"{key(t)}_{k:02d}.npz"
                try:
                    target = describe_target(scene, mask, objects[o], cfg, models)
                except RuntimeError as e:
                    print(f"  {path.stem}: {e}", flush=True)
                    continue
                tmp = path.with_suffix(".tmp.npz")
                target.save(tmp, mask_score=score, mask_px=int(mask.sum()))
                tmp.rename(path)
                n += 1
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f"[features] shard {a.shard}: {i + 1}/{len(todo)} images, {n} targets, {(time.time() - t0) / max(n, 1):.2f} s each", flush=True)


_OBJ: dict = {}


def _solve_one(job: tuple) -> dict:
    """All masks of one target: pose each, rank by support, keep the best inst_count."""
    t, files, obj_dir, cfg = job
    if t["obj_id"] not in _OBJ:
        _OBJ[t["obj_id"]] = ObjectFeatures.load(Path(obj_dir) / f"{t['obj_id']:06d}.npz")
    obj, results, t0 = _OBJ[t["obj_id"]], [], time.time()
    for f in files:
        try:
            results.append(solve_pose(Target.load(f), obj, cfg))
        except RuntimeError:                                             # no valid hypothesis on this mask
            continue
    order = select_poses(results, t["inst_count"], cfg.nms_distance * obj.diameter)
    return {"target": t, "seconds": time.time() - t0, "masks": len(files),
            "poses": [{"score": results[i].support, "T": results[i].T, "mask": i} for i in order]}


def result_name(a: argparse.Namespace) -> str:
    parts = [a.features] + ([] if a.refine else ["norefine"]) + ([] if a.flips else ["noflips"])
    return "-".join(parts + ([f"masks{a.max_masks}"] if a.max_masks else []) + ([f"seed{a.seed}"] if a.seed else []))


def solve(a: argparse.Namespace, out: Path) -> None:
    cfg = Config(features=a.features, refine=a.refine, seed=a.seed, **({} if a.flips else {"flip_top": 0}))
    targets, jobs = json.loads((out / "targets.json").read_text()), []
    for t in targets:
        files = sorted((out / "targets").glob(f"{key(t)}_??.npz"))
        jobs.append((t, [str(f) for f in (files[:a.max_masks] if a.max_masks else files)], str(out / "objects"), cfg))
    t0, done = time.time(), []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(_solve_one, [j for j in jobs if j[1]], chunksize=2):
            done.append(r)
            if len(done) % 100 == 0:
                print(f"[solve] {len(done)} targets, {time.time() - t0:.0f} s", flush=True)
    rows = [{**r["target"], "score": p["score"], "T": p["T"]} for r in done for p in r["poses"]]
    name = result_name(a)
    path = out / f"freeze-{name}_{Path(a.dataset).name}-{a.split}.csv"
    write_results(path, rows)
    cpu = sum(r["seconds"] for r in done)
    first = np.mean([r["poses"][0]["mask"] == 0 for r in done if r["poses"]]) if done else 0
    (out / f"{name}.solve.json").write_text(json.dumps({"wall_s": time.time() - t0, "cpu_s": cpu, "workers": a.workers,
        "targets": len(targets), "without_masks": sum(not j[1] for j in jobs), "top_mask_kept": first,
        "config": cfg.to_dict()}, indent=2))
    print(f"[solve] {name}: {len(rows)} poses for {len(targets)} targets in {time.time() - t0:.0f} s "
          f"({cpu / max(len(done), 1):.1f} CPU s per target); top-scored mask kept for {first:.0%} -> {path}")


def read_results(path: Path) -> dict:
    import csv

    poses = defaultdict(list)
    for r in csv.DictReader(open(path, newline="")):
        T = np.eye(4)
        T[:3, :3] = np.array(r["R"].split(), float).reshape(3, 3)
        T[:3, 3] = np.array(r["t"].split(), float) * 1e-3
        poses[int(r["scene_id"]), int(r["im_id"]), int(r["obj_id"])].append((float(r["score"]), T))
    return poses


def score(a: argparse.Namespace, out: Path) -> None:
    targets = json.loads((out / "targets.json").read_text())
    images = len({(t["scene_id"], t["im_id"]) for t in targets})
    lines = [f"{Path(a.dataset).name}: {images} images, {sum(t['inst_count'] for t in targets)} instances. BOP recall in %.", "",
             "| results | AR | VSD | MSSD | MSPD | AR per object |", "|---|---|---|---|---|---|"]
    for path in sorted(out.glob("freeze-*.csv")):
        name = path.name[len("freeze-"):].rsplit("_", 1)[0]
        cache = out / f"{name}.scores.json"
        if not cache.exists() or cache.stat().st_mtime < path.stat().st_mtime:
            cache.write_text(json.dumps(score_poses(a.dataset, targets, read_results(path), a.split)))
        rows = json.loads(cache.read_text())
        mean = lambda k, rs=rows: 100 * float(np.mean([r[k] for r in rs]))  # noqa: E731
        per = ", ".join(f"{o}: {mean('ar', [r for r in rows if r['obj_id'] == o]):.0f}" for o in sorted({r["obj_id"] for r in rows}))
        lines.append(f"| {name} | {mean('ar'):.1f} | {mean('vsd'):.1f} | {mean('mssd'):.1f} | {mean('mspd'):.1f} | {per} |")
    text = "\n".join(lines) + "\n"
    (out / "scores.md").write_text(text)
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["features", "solve", "score"])
    p.add_argument("--dataset", default=str(ROOT / "data" / "lmo"))
    p.add_argument("--split", default="test")
    p.add_argument("--tag", default="vitg", help="name of this run's folder")
    p.add_argument("--features", choices=["fused", "visual", "geometric"], default="fused",
                   help="features step: what to compute (fused saves both); solve step: what to match with")
    g = p.add_argument_group("features")
    g.add_argument("--detections", default=None, help="BOP default detections json; without it, ground-truth masks")
    g.add_argument("--extra-masks", type=int, default=1, help="masks to try beyond the number of instances")
    g.add_argument("--every", type=int, default=1, help="use every n-th test image")
    g.add_argument("--objects", type=int, nargs="*", default=None)
    g.add_argument("--dino", default="dinov2_vitg14")
    g.add_argument("--views", type=int, default=162, choices=[12, 42, 162, 642])
    g.add_argument("--device", default="cuda")
    g.add_argument("--shard", default="0/1")
    g = p.add_argument_group("solve")
    g.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) * 3 // 4))
    g.add_argument("--max-masks", type=int, default=0, help="use only the first n masks (0: all saved)")
    g.add_argument("--no-refine", dest="refine", action="store_false", help="best RANSAC pose only")
    g.add_argument("--no-flips", dest="flips", action="store_false")
    g.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = ROOT / "outputs" / "bop" / Path(a.dataset).name / a.tag
    {"features": features, "solve": solve, "score": score}[a.step](a, out)


if __name__ == "__main__":
    main()
