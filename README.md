# FreeZe: unofficial reimplementation

Training-free, zero-shot 6D object pose estimation from a CAD model and one RGB-D image, in PyTorch.

> **Unofficial.** This is an independent reimplementation of FreeZe by Andrea Caraffa, Davide Boscaini, Amir Hamza and Fabio Poiesi (Fondazione Bruno Kessler and University of Trento), published at ECCV 2024 ([paper](https://arxiv.org/abs/2312.00947), [project page](https://andreacaraffa.github.io/freeze/)). It is not affiliated with or endorsed by the authors, and all credit for the method is theirs. As of December 2026 the authors' repository contains only the project website, so this code is written from the paper.
>
> **Status:** the full pipeline runs end to end, including SAM-6D segmentation and DINOv2 ViT-g, and has been checked on one image (see [Evaluation](#evaluation)). It has not been evaluated on the BOP benchmark, so it makes no claim to reproduce the paper's results.

![Pipeline overview](docs/pipeline.svg)

## What it does

A robot that picks parts out of a bin needs each part's **6D pose**: where the part is (3D position) and how it is turned (3D rotation) relative to the camera. FreeZe estimates this for objects it has never seen, given only the object's CAD model and one colour-plus-depth (RGB-D) image. There is no training step for new objects.

It does this by describing points with features from two pretrained models, used as they come:

- **DINOv2**, a vision transformer trained without labels, describes what a point *looks like*. On the CAD side, the model is rendered from many viewpoints and the image features are carried back onto 3D points on its surface.
- **GeDi**, a learned 3D descriptor, describes the *shape* of the surface around a point.

Each point's two descriptors are normalised and joined. Points on the CAD model are then matched to points on the object in the image, and a rigid transform is fitted to the matches with RANSAC (which tolerates wrong matches) and refined with ICP. The result is the object's pose in the camera frame.

## Origin and credits

The code began as a team entry to the [OpenCV Perception Challenge for Bin-Picking](https://bpc.opencv.org/) (2025), a competition on estimating the poses of industrial parts in bins. The team built a FreeZe pipeline and a ROS 2 / Docker submission; that work is in [mohamedbassem6/FreeZe](https://github.com/mohamedbassem6/FreeZe). By area, from that repository's history:

- **Mohamed Bassem** (core developer): the visual branch (DINOv2 features and lifting them onto 3D points) and the first end-to-end pipeline.
- **Ibrahim Hamoda** ([H1MAA](https://github.com/H1MAA), core developer): the geometric branch (multi-scale GeDi), the feature fusion, the offline CAD stage and rendering scripts, and the ROS 2 / Docker submission (adapted from the challenge template).
- **Ahmed Anan**: the first pose solver (RANSAC and ICP) and the symmetry-estimation step.
- **Hattan Yossri**: the symmetry-selection step and work on the pose estimator.
- **Ahmed Reda**: the SAM-6D segmentation integration and a YOLO segmenter.
- **Yousef Kotp**: feature-extraction jobs and environment fixes.

This repository is a rewrite by Ibrahim Hamoda: new files, one segmentation backend, no competition-specific code, and some problems of the competition version fixed (see [Relation to the competition code](#relation-to-the-competition-code)).

The method also depends on the work of others, credited in [Acknowledgements](#acknowledgements). The authors have since published a follow-up, FreeZeV2 ([arXiv 2506.09784](https://arxiv.org/abs/2506.09784)), which this repository does not implement.

## Implementation status

| Component | Status | Notes |
|---|---|---|
| Offline: 5,000 points sampled on the CAD surface | Done | as in the paper |
| Offline: DINOv2 ViT-g features from rendered views, averaged per point | Done | 162 views on an icosphere; the paper does not give the number |
| PCA of visual features to 64 dimensions | Done | fitted on the object and reused for the scene; the paper does not say what it is fitted on |
| GeDi descriptors at 30% and 40% of the object's diameter (2 x 32-d) | Done | as in the paper; 3DMatch checkpoint |
| Fusion: each descriptor L2-normalised, then concatenated (128-d) | Done | as in the paper |
| Segmentation of the target object | Done | SAM-6D's Instance Segmentation Model, one of the paper's two mask sources; ground-truth masks also supported. Several masks are tried and the pose the image supports best is kept, as in the paper |
| 1,000 target points from the masked depth image | Done | as in the paper; points more than one diameter from the median point are dropped, which can only remove points that are not on the object |
| Nearest-neighbour matching, model to scene | Done | |
| RANSAC on the matches | Done | 3-point samples with an edge-length check; keeps up to 20 candidates that differ by at least 25 degrees. Written in NumPy so every hypothesis can be recorded |
| ICP refinement | Done | point-to-plane, on every candidate (the paper also refines several); the pose that explains the largest share of the measured points is kept |
| Flip proposals | Done | ours, not in the paper: the best poses are also tried turned by 180 degrees about each principal axis |
| Symmetry-aware refinement | Not implemented | the paper's last stage, which chooses between poses that are equivalent under the object's symmetries |
| CNOS masks (with FastSAM), the paper's other mask source | Published detections only | read from the BOP benchmark's files by `scripts/bop_run.py`; CNOS itself is not run here |
| Evaluation on the BOP benchmark | Runner ready, not yet run in full | see [Evaluation](#evaluation) |

Every setting is in [`freeze/config.py`](freeze/config.py), marked "paper" or "ours" according to where its value comes from.

## Requirements

- Linux with an NVIDIA GPU, CUDA 12 and `nvcc` (needed to compile GeDi's PointNet++ operators).
- A GPU with 24 GB of memory for the full configuration. Measured peak PyTorch memory on an RTX 3090: 16.6 GB with SAM-6D segmentation (SAM ViT-H, DINOv2 ViT-L and ViT-g together), 8.0 GB with ground-truth masks.
- About 20 GB of disk for data, weights and caches.

A reduced configuration (DINOv2 ViT-S, ground-truth masks) has been run on a 6 GB laptop GPU under Windows. It works without compiling GeDi's operators: a PyTorch version of them is used instead. GeDi does need a CUDA GPU in every configuration; without one, only `--features visual` runs.

## Installation

The setup script is written for a cloud GPU instance running a PyTorch CUDA *devel* image. It has been run on a vast.ai PyTorch image (RTX 3090, PyTorch 2.14.1, CUDA 13.2, Python 3.12).

```bash
git clone --recursive https://github.com/H1MAA/FreeZe-Reimplementation
cd FreeZe-Reimplementation
bash setup.sh
```

`setup.sh` installs the Python packages, compiles GeDi's operators for the GPU it finds, checks that headless rendering works (EGL, or OSMesa as a fallback), downloads the example data and weights (about 9 GB, most of it DINOv2 ViT-g and SAM ViT-H), and runs the tests.

On a machine without PyTorch, create the conda environment first:

```bash
conda env create -f environment.yml
conda activate freeze
bash setup.sh
```

## Quickstart

```bash
python run.py
```

This estimates the pose of one part (object 0) in one image of the validation set of IPD, the industrial bin-picking dataset used by the challenge. Results go to `outputs/000012_000000_obj000000/`:

- `overlay.png`: the image with the model drawn at the estimated pose (green), at the ground-truth pose (white), the pose axes, and the mask outline;
- `pose.json`: the 4 x 4 pose, RANSAC and ICP statistics, timings, the configuration, and the error against the ground-truth pose of that image;
- `trace.npz`: the matches, RANSAC hypotheses and ICP iterates, which `scripts/export_registration.py` turns into a small JSON file for visualisation.

The first run renders the CAD model and computes its features, then caches them in `cache/`. Later runs on the same object skip that step.

Other options:

```bash
python run.py --mask gt                  # ground-truth mask instead of SAM-6D
python run.py --masks 1                  # only SAM-6D's best-scored mask (default: try 6)
python run.py --features geometric       # one feature type only: geometric or visual
python run.py --dino dinov2_vits14       # smaller DINOv2, for GPUs with less memory
python scripts/download.py scene --scene 000006 && python run.py --obj 1 --scene 000006
```

Other datasets in [BOP format](https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md) work with `--dataset`, `--split`, `--scene` and `--camera`.

## Evaluation

No benchmark evaluation has been run yet, so there are no accuracy numbers to report. What has been checked:

- **Unit tests** (`python -m pytest -q`, about 15 seconds): geometry, RANSAC and ICP on data with known poses, fusion, the export format, the PyTorch PointNet++ operators against the definitions of the CUDA kernels, and GeDi with its released weights. GeDi descriptors should not change when the point cloud is moved rigidly; the median cosine similarity between a point's descriptor before and after such a motion is 1.000, against 0.52 between different points.
- **Synthetic end-to-end test** (`FREEZE_E2E=1 python -m pytest -q tests/test_synthetic_e2e.py`): the CAD model is rendered at known poses and the pipeline recovers them to within about 0.1 degrees and 0.3 mm. This checks that the two sides of the pipeline agree on frames, units and crops, not how the method handles real images.
![Input crop, the CAD model, and the estimated pose](docs/figures/triptych-success.png)

*One correct estimate from the first full GPU run, chosen for illustration (one of 3 correct out of 5 instances with ground-truth masks): the input crop, the CAD model, and the model's points at the estimated pose (green) with the ground-truth outline (orange). A typical failure, a 180 degree flip, is in [`docs/figures/overlay-failure.png`](docs/figures/overlay-failure.png). Image: Industrial Plenoptic Dataset (IPD) by Intrinsic, Kalra et al., CVPR 2024, CC BY 4.0.*

- **Check on real data, full configuration** (RTX 3090; DINOv2 ViT-g; object 0 in the example image, IPD validation scene 000012). An estimate counts as correct when its average point distance (ADD) is under 10% of the object's diameter.

  | Masks | Features | Correct |
  |---|---|---|
  | ground truth, 5 most visible instances | fused (the method) | 3 of 5 |
  | ground truth, 5 most visible instances | geometric only | 3 of 5 |
  | ground truth, 5 most visible instances | visual only | 2 of 5 |
  | SAM-6D, 3 best detections | fused | 0 of 3 |

  These numbers are from the first full run (commit `0edca7f`), before the change described below. Most misses are 180 degree flips that keep the object's visible face in place. SAM-6D's two best detections were the two most visible instances, and their poses show the same flips as with ground-truth masks; its third detection was a different part. With DINOv2 ViT-S on a 6 GB laptop GPU the ground-truth-mask results were the same counts. One image and a handful of instances is a check that the pipeline works, not an evaluation.

  Timing on the RTX 3090: about 25 seconds per image with ground-truth masks and 50 seconds with SAM-6D, most of it loading the networks. The object's features (162 renders through DINOv2 ViT-g, then GeDi) take about 75 seconds to compute once and are then cached.

- **What caused the flips, and the change.** The bracket's visible face looks the same after a flip, so only a few measured points, on the edge of its flange, tell the two poses apart. Two choices in this code lost that evidence. An outlier filter dropped points farther than half a diameter from the centre, which removed most of those points: 154 of 202 on one instance and 185 of 195 on another. And only the hypothesis with the most matches was refined, which was the flip. Now the filter keeps every point that can belong to the object, and up to 20 candidates are refined and compared by how much of the measured surface they explain.

  Re-running the pose solver on the feature matches saved from that run, with ground-truth masks and 11 new random seeds for each of the 5 instances:

  | Features | Before (5 instances) | After (55 attempts) |
  |---|---|---|
  | fused | 3 of 5 | 49 of 55 (89%) |
  | geometric only | 3 of 5 | 44 of 55 (80%) |
  | visual only | 2 of 5 | 43 of 55 (78%) |

  This is the same image the problem was found on, and the features were not recomputed with the new filter, so it shows the cause was found rather than how well the method does in general. The remaining misses are mostly cases where the true pose never became a candidate. Refining 20 candidates takes about 3 seconds per object on a laptop CPU.

To repeat these checks with the full configuration, in one go:

```bash
bash scripts/gpu_session.sh
```

It runs the ground-truth-mask checks above with each feature type, the same pipeline with SAM-6D masks, and the visualisation export, then writes a summary table (`summary.md`) and packs results, logs and GPU details (including peak GPU memory) into one archive. `DINO=dinov2_vits14` and `RANKS="0 1"` make it smaller.

### LM-O, from the BOP benchmark

The runner for the first benchmark evaluation is in place. LM-O has 200 test images with 8 partly hidden household objects, and the paper reports each part of its method on it.

```bash
bash scripts/lmo_session.sh             # every 4th image: 50 images, 365 objects
EVERY=1 bash scripts/lmo_session.sh     # all 200 images
```

The work is split so that a GPU is needed only once. The first step describes every (image, object, mask) with DINOv2 and GeDi and saves the result. Matching, RANSAC, ICP and scoring then run on the CPU, so other settings can be tried on the saved files without a GPU:

```bash
python scripts/bop_run.py solve --tag vitg14-every4 --features geometric
python scripts/bop_run.py score --tag vitg14-every4
```

Masks are the CNOS detections published by BOP. Scoring uses the error functions of [bop_toolkit](https://github.com/thodan/bop_toolkit) with the BOP settings (AR over VSD, MSSD and MSPD); `solve` also writes the standard BOP results file. A run on part of the images is only a rough guide: a number comparable with the paper needs all 200.

So far only a small check has run, on a CPU: visual features alone, from DINOv2 ViT-S (42 views per object), on the 50 images. It scores 51.7 AR without refinement and 66.3 with it (95% interval for the unrefined score: 48 to 55). The MSSD and MSPD parts were confirmed with BOP's own evaluation scripts. The paper reports 31.9 for ViT-S without refinement on all 200 images. The reason for the difference is not known yet, so it should not be read as an improvement over the paper. Trying a second mask added 1.9 points, close to the 1.7 the FreeZeV2 paper reports for the same change; the flip proposals, which helped on the thin bracket above, made no measurable difference here.

## Relation to the competition code

The design follows the team's competition entry; the files are new. Differences worth knowing:

- The competition code reduced the object's and the scene's visual features with two separately fitted PCAs, so their 64-d spaces did not correspond. Here the scene reuses the PCA fitted on the object.
- The competition code dropped target points farther than half a diameter from the median point and refined a single RANSAC hypothesis. Both caused flipped poses here and were changed (see [Evaluation](#evaluation)).
- The symmetry stage existed in the competition code but was disabled for the competition run. It is not included here.
- One segmentation backend (SAM-6D) instead of two, and no ROS 2 or Docker code.
- GeDi's neighbour search uses SciPy instead of Open3D's ML operators, which removes a dependency on a specific PyTorch build.

## Repository layout

```
run.py                          entry point
freeze/
  config.py                     all settings, with their source (paper or ours)
  data.py                       BOP-format readers, converted to metres
  render.py                     renders of the CAD model (pyrender)
  visual.py                     DINOv2 per-pixel features, PCA
  geometric.py                  multi-scale GeDi
  pointnet2_torch.py            PyTorch PointNet++ operators, used when the CUDA build is missing
  fusion.py                     descriptor fusion
  offline.py                    object features, cached
  segmentation.py               SAM-6D wrapper, ground-truth masks
  pipeline.py                   online stage
  registration.py               matching, RANSAC, ICP, choosing between candidate poses
  bop.py                        BOP targets, detections, results files and scoring
  visualize.py                  overlay image
scripts/download.py             example data and model weights
scripts/export_registration.py  matches and solver steps as JSON
scripts/gpu_session.sh          all reported runs in one go, packed into an archive
scripts/summarize_runs.py       results of several runs as one table
scripts/bop_run.py              a BOP dataset in three steps: features (GPU), solve and score (CPU)
scripts/lmo_session.sh          the LM-O run in one go
scripts/make_figures.py         figures, results.json and the exports of a session
tests/                          unit and end-to-end tests
third_party/                    GeDi and SAM-6D (git submodules)
docs/pipeline.svg               the pipeline figure
docs/figures/                   figures and data from the GPU run (made by make_figures.py)
setup.sh, environment.yml
```

Data, weights, caches and outputs are downloaded or generated and never committed.

## Citation

If you use this code, please cite the FreeZe paper:

```bibtex
@inproceedings{caraffa2024freeze,
  title     = {FreeZe: Training-free zero-shot 6D pose estimation with geometric and vision foundation models},
  author    = {Caraffa, Andrea and Boscaini, Davide and Hamza, Amir and Poiesi, Fabio},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024}
}
```

and, if this implementation was useful in itself, the repository (GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{hamoda2026freeze_reimpl,
  author = {Hamoda, Ibrahim},
  title  = {{FreeZe}: unofficial reimplementation},
  year   = {2026},
  url    = {https://github.com/H1MAA/FreeZe-Reimplementation}
}
```

## Acknowledgements

- The FreeZe authors, for a paper detailed enough to rebuild the method from.
- [DINOv2](https://github.com/facebookresearch/dinov2) (Oquab et al., 2023), loaded through `torch.hub` at a pinned commit.
- [GeDi](https://github.com/fabiopoiesi/gedi) (Poiesi and Boscaini, TPAMI 2022): its network and released 3DMatch weights, used from a git submodule.
- [SAM-6D](https://github.com/JiehongLin/SAM-6D) (Lin et al., CVPR 2024) for segmentation, which builds on [CNOS](https://github.com/nv-nguyen/cnos) (Nguyen et al., 2023) and [Segment Anything](https://github.com/facebookresearch/segment-anything) (Kirillov et al., 2023).
- [Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch) (Erik Wijmans) for the PointNet++ operators inside GeDi.
- The [IPD dataset](https://huggingface.co/datasets/bop-benchmark/ipd), distributed by the BOP benchmark under CC BY 4.0, and the organisers of the OpenCV Perception Challenge for Bin-Picking.
- The original competition team, listed under [Origin and credits](#origin-and-credits).

## License

The code in this repository is released under the [MIT License](LICENSE), copyright Ibrahim Hamoda. Third-party code, weights and data keep their own licences; see [`third_party/README.md`](third_party/README.md). In particular, the GeDi repository has no licence file, so it is used from its original location and not redistributed here.
