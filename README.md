# FreeZe: unofficial reimplementation

Training-free, zero-shot 6D object pose estimation from a CAD model and one RGB-D image, in PyTorch.

> **Unofficial.** This is an independent reimplementation of FreeZe by Andrea Caraffa, Davide Boscaini, Amir Hamza and Fabio Poiesi (Fondazione Bruno Kessler and University of Trento), published at ECCV 2024 ([paper](https://arxiv.org/abs/2312.00947), [project page](https://andreacaraffa.github.io/freeze/)). It is not affiliated with or endorsed by the authors, and all credit for the method is theirs. As of December 2026 the authors' repository contains only the project website, so this code is written from the paper.
>
> **Status:** the pipeline runs end to end in a reduced configuration (smaller DINOv2, ground-truth masks). The full configuration and an evaluation on the BOP benchmark have not been run yet, so it makes no claim to reproduce the paper's results.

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
- **`ahmed.anan418`**: the first pose solver (RANSAC and ICP) and the symmetry-estimation step.
- **Hattan Yossri**: the symmetry-selection step and work on the pose estimator.
- **`reda`**: the SAM-6D segmentation integration and a YOLO segmenter.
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
| Segmentation of the target object | Done | SAM-6D's Instance Segmentation Model, one of the paper's two mask sources; ground-truth masks also supported |
| 1,000 target points from the masked depth image | Done | as in the paper; outlier points beyond half a diameter are dropped |
| Nearest-neighbour matching, model to scene | Done | |
| RANSAC on the matches | Done | 3-point samples with an edge-length check; written in NumPy so every hypothesis can be recorded |
| ICP refinement | Done | point-to-plane; the paper refines several RANSAC candidates, this code refines the best one |
| Symmetry-aware refinement | Not implemented | the paper's last stage, which fixes flips about an object's symmetry axes |
| Other mask sources (CNOS, FastSAM) | Not implemented | |
| Evaluation on the BOP benchmark | Not yet run | see [Evaluation](#evaluation) |

Every setting is in [`freeze/config.py`](freeze/config.py), marked "paper" or "ours" according to where its value comes from.

## Requirements

- Linux with an NVIDIA GPU, CUDA 12 and `nvcc` (needed to compile GeDi's PointNet++ operators).
- About 24 GB of GPU memory for the full configuration, which keeps DINOv2 ViT-g, SAM ViT-H and a second DINOv2 in memory together. This is an estimate: the full configuration has not been run yet.
- About 20 GB of disk for data, weights and caches.

A reduced configuration (DINOv2 ViT-S, ground-truth masks) has been run on a 6 GB laptop GPU under Windows. It works without compiling GeDi's operators: a PyTorch version of them is used instead. GeDi does need a CUDA GPU in every configuration; without one, only `--features visual` runs.

## Installation

The setup script is written for a cloud GPU instance running a PyTorch CUDA *devel* image, such as `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel`.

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
python run.py --features geometric       # one feature type only: geometric or visual
python run.py --dino dinov2_vits14       # smaller DINOv2, for GPUs with less memory
python scripts/download.py scene --scene 000006 && python run.py --obj 1 --scene 000006
```

Other datasets in [BOP format](https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md) work with `--dataset`, `--split`, `--scene` and `--camera`.

## Evaluation

No benchmark evaluation has been run yet, so there are no accuracy numbers to report. What has been checked:

- **Unit tests** (`python -m pytest -q`, about 15 seconds): geometry, RANSAC and ICP on data with known poses, fusion, the export format, the PyTorch PointNet++ operators against the definitions of the CUDA kernels, and GeDi with its released weights. GeDi descriptors should not change when the point cloud is moved rigidly; the median cosine similarity between a point's descriptor before and after such a motion is 1.000, against 0.52 between different points.
- **Synthetic end-to-end test** (`FREEZE_E2E=1 python -m pytest -q tests/test_synthetic_e2e.py`): the CAD model is rendered at known poses and the pipeline recovers them to within about 0.1 degrees and 0.3 mm. This checks that the two sides of the pipeline agree on frames, units and crops, not how the method handles real images.
- **Smoke test on real data** (RTX 3060 Laptop GPU, DINOv2 ViT-S instead of ViT-g, ground-truth masks, the five most visible instances of object 0 in the example image). Counting an estimate as correct when its average point distance (ADD) is under 10% of the object's diameter, fused features gave 3 of 5, geometric features alone 3 of 5, and visual features alone 2 of 5. The misses were mostly 180 degree flips that keep the visible face in place. Five instances with a smaller backbone is a smoke test, not an evaluation.

To repeat these checks with the full configuration, in one go:

```bash
bash scripts/gpu_session.sh
```

It runs the ground-truth-mask checks above with each feature type, the same pipeline with SAM-6D masks, and the visualisation export, then writes a summary table (`summary.md`) and packs results, logs and GPU details (including peak GPU memory) into one archive. `DINO=dinov2_vits14` and `RANKS="0 1"` make it smaller.

A BOP evaluation, with results next to the paper's and the exact commands that produce them, is the next step.

## Relation to the competition code

The design follows the team's competition entry; the files are new. Differences worth knowing:

- The competition code reduced the object's and the scene's visual features with two separately fitted PCAs, so their 64-d spaces did not correspond. Here the scene reuses the PCA fitted on the object.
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
  registration.py               matching, RANSAC, ICP
  visualize.py                  overlay image
scripts/download.py             example data and model weights
scripts/export_registration.py  matches and solver steps as JSON
scripts/gpu_session.sh          all reported runs in one go, packed into an archive
scripts/summarize_runs.py       results of several runs as one table
tests/                          unit and end-to-end tests
third_party/                    GeDi and SAM-6D (git submodules)
docs/pipeline.svg               the figure above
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
