# FreeZe, reimplemented

**Original team:** Mohamed Bassem, Ibrahim Hamoda ([H1MAA](https://github.com/H1MAA)), Hattan Yossri, Yousef Kotp, `ahmed.anan418` and `reda` built the first version of this pipeline as an entry to the OpenCV 2025 Perception Challenge for Bin-Picking. That work, including the ROS 2 / Docker submission, is in [mohamedbassem6/FreeZe](https://github.com/mohamedbassem6/FreeZe). This repository is a clean rebuild of the method by Ibrahim Hamoda, written as new files. Who built what originally is listed under [Credits](#credits).

This is an unofficial reimplementation of **FreeZe** (Caraffa, Boscaini, Hamza and Poiesi, ECCV 2024, [arXiv 2312.00947](https://arxiv.org/abs/2312.00947)). Given the CAD model of an object it was never trained on and one RGB-D image, FreeZe estimates the object's 6D pose (rotation and translation) without any task-specific training. It describes points on the model and in the image with features from two pretrained models, DINOv2 for appearance and GeDi for local geometry, matches them, and registers the two point clouds.

The authors published a project page but no implementation (checked on 2026-12-20: `andreacaraffa/freeze` holds only the website), so this code is rebuilt from the paper. Where the paper leaves a choice open, the choice made here is marked "ours" in [`freeze/config.py`](freeze/config.py).

**Results status:** not evaluated yet. There is no BOP evaluation in this repository, so it makes no claim to reproduce the paper's numbers.

![Pipeline](docs/pipeline.svg)

## Quickstart

Written for a [vast.ai](https://vast.ai) GPU instance running a PyTorch CUDA *devel* image (for example `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel`). Any Linux machine with an NVIDIA GPU, CUDA 12 and `nvcc` works. On a machine without PyTorch, create the conda environment first: `conda env create -f environment.yml && conda activate freeze`.

```bash
git clone --recursive https://github.com/H1MAA/FreeZe-Reimplementation
cd FreeZe-Reimplementation
bash setup.sh        # packages, GeDi's CUDA ops, a rendering check, data and weights (about 5 GB), tests
python run.py        # example: object 0 in IPD validation scene 000012, image 0
```

`run.py` writes three files to `outputs/000012_000000_obj000000/`:

- `overlay.png`: the input image with the model drawn at the estimated pose (green), the ground-truth pose (white), the pose axes and the mask outline;
- `pose.json`: the 4x4 pose, RANSAC and ICP statistics, timings, the config, and a comparison with the ground-truth pose for that one image (a sanity check, not an evaluation);
- `trace.npz`: the matches, RANSAC hypotheses and ICP iterates of the run.

The first run also builds the object's features (162 renders through DINOv2 ViT-g, then GeDi) and caches them in `cache/`. Later runs on the same object skip that step.

Other options:

```bash
python run.py --mask gt                  # ground-truth mask instead of SAM-6D, to separate pose errors from segmentation errors
python run.py --features visual          # visual or geometric features alone, for ablations
python scripts/download.py scene --scene 000006 && python run.py --obj 1 --scene 000006
python scripts/export_registration.py outputs/000012_000000_obj000000/trace.npz   # JSON for a visualisation
```

**Hardware.** The full pipeline holds DINOv2 ViT-g, SAM ViT-H and SAM-6D's DINOv2 ViT-L in GPU memory at the same time, so a 24 GB GPU (RTX 3090 or 4090, A5000, L4 or larger) is the intended target. Full configuration tested on: *not yet; this line will give the GPU and its VRAM after the first run.*

A reduced configuration also runs on a 6 GB laptop GPU, Windows included: `python run.py --mask gt --dino dinov2_vits14`. GeDi's compiled ops are not needed for it; without them a PyTorch version of the four ops is used (`freeze/pointnet2_torch.py`). That is how the checks under [Tests](#tests) were run.

## What is implemented

| Stage | Where | Notes |
|---|---|---|
| Sample 5K points on the CAD surface | `freeze/offline.py` | paper: N = 5K |
| Render the model, lift DINOv2 ViT-g features to the points, average over views | `freeze/render.py`, `freeze/offline.py` | 162 views on an icosphere (ours: the paper does not give the number) |
| PCA to 64-d | `freeze/visual.py` | paper: 64-d. Fitted on the object's features and reused for the scene (ours: the paper does not say what it is fitted on) |
| Multi-scale GeDi: 32-d at 0.3 and 0.4 of the diameter, concatenated | `freeze/geometric.py` | GeDi's own network and local reference frame from the submodule, 3DMatch checkpoint. The neighbour search uses a SciPy KD-tree instead of Open3D's ML ops, so any PyTorch version works. PointNet++ ops: the compiled CUDA build when present, else `freeze/pointnet2_torch.py` |
| L2-balanced fusion to 128-d | `freeze/fusion.py` | each modality L2-normalised, then concatenated |
| Segmentation with SAM-6D's Instance Segmentation Model | `freeze/segmentation.py` | one of the paper's two mask sources. Templates are rendered with pyrender instead of BlenderProc, at SAM-6D's own 42 camera poses |
| 1K target points from the masked depth | `freeze/pipeline.py` | paper: M = 1K. Points farther than half a diameter from the median are dropped (ours, from the competition code) |
| Nearest-neighbour matching, model to target | `freeze/registration.py` | |
| RANSAC on the correspondences | `freeze/registration.py` | 3-point hypotheses with an edge-length check and adaptive stopping. Written in NumPy so that every hypothesis can be recorded |
| ICP | `freeze/registration.py` | point-to-plane (Chen and Medioni, the ICP the paper cites), pairing scene points to the model |
| Entry script | `run.py` | |
| Export of matches, RANSAC hypotheses and ICP iterates | `scripts/export_registration.py` | feeds an animation on the author's website |

**Not in v1:**

- **Symmetry-aware refinement**, the paper's last stage, which fixes flips about an object's symmetry axes. It is left out rather than half-done. The competition code had a version of it, disabled for the competition run. It is planned for v2, together with an evaluation that can show whether it helps.
- **BOP evaluation**, so no accuracy numbers yet.
- **Refining several RANSAC candidates.** The paper refines "several" initial poses with ICP; this version refines the best one.
- **Other mask sources** (CNOS, FastSAM) and **several objects or instances per run**: one instance per call.

**Differences from the competition code.** The design is the same and the files are new. One fix is worth naming: on the competition `main` branch, the object features and the scene features were each reduced by their own PCA, so their 64-d spaces did not line up. Here the scene reuses the PCA fitted on the object. The Docker and ROS 2 submission is not part of this repository.

## Layout

```
run.py                        entry point
freeze/
  config.py                   every setting, with its source (paper or ours)
  data.py                     BOP-format readers, converted to metres
  render.py                   pyrender views of the CAD model
  visual.py                   DINOv2 per-pixel features, PCA
  geometric.py                multi-scale GeDi
  fusion.py                   L2-balanced fusion
  offline.py                  object features, cached
  segmentation.py             SAM-6D wrapper, ground-truth masks
  pipeline.py                 online stage
  registration.py             matching, RANSAC, ICP
  visualize.py                overlay image
scripts/download.py           IPD models, one validation image, GeDi, SAM and DINOv2 checkpoints
scripts/export_registration.py
tests/                        CPU tests
third_party/                  GeDi and SAM-6D submodules (see third_party/README.md)
setup.sh, environment.yml
```

Data, checkpoints, caches and outputs are downloaded or generated, never committed.

## Tests

```bash
python -m pytest -q
```

The default tests take about 15 seconds and cover the geometry helpers, RANSAC and ICP on data with known poses, fusion, the export format, the PyTorch PointNet++ ops against the CUDA kernels' definitions, and GeDi with its real checkpoint. GeDi descriptors must not change under a rigid motion: the median cosine similarity between a point's descriptor before and after one is 1.000, against 0.52 between different points. With the compiled ops installed, one more test checks that both versions of the ops agree.

```bash
FREEZE_E2E=1 python -m pytest -q tests/test_synthetic_e2e.py   # about 2 minutes on a laptop GPU
```

This opt-in test renders the CAD model at known poses and recovers them with each feature mode. It shows that the two sides of the pipeline agree on frames, units, crops, the PCA and the solver. It says nothing about real images.

**Checks on real data so far** (RTX 3060 Laptop, 6 GB; DINOv2 ViT-S in place of ViT-g; ground-truth masks; the five most visible instances of object 0 in the example image). An estimate counts as correct when its ADD error is under 10% of the object's diameter. Fused features gave 3 of 5, geometric features alone 3 of 5 (not the same three), visual features alone 2 of 5. Every miss was a large rotation error, mostly a 180 degree flip that keeps the visible face in place. Five instances in one image with a smaller backbone is a smoke test, not an evaluation.

## Credits

**Original competition team** ([mohamedbassem6/FreeZe](https://github.com/mohamedbassem6/FreeZe)), by area, from that repository's history:

- **Mohamed Bassem**, one of the two core developers: the visual branch (DINOv2 features and lifting them to 3D) and the first end-to-end pipeline.
- **Ibrahim Hamoda**, the other core developer: the geometric branch (multi-scale GeDi), the L2-balanced fusion, the offline CAD stage and rendering scripts, and the ROS 2 / Docker submission, adapted from the challenge template.
- **`ahmed.anan418`**: the first pose solver (RANSAC and ICP on Open3D), the symmetry-estimation step, and a RANSAC written from scratch.
- **Hattan Yossri**: the symmetry-selection step and work on the pose estimator.
- **`reda`**: the SAM-6D integration and the YOLO segmenter.
- **Yousef Kotp**: feature-extraction jobs on a compute cluster and environment fixes.

**Method:** Andrea Caraffa, Davide Boscaini, Amir Hamza and Fabio Poiesi (FreeZe).

**Pretrained components and code** (versions and licences in [`third_party/README.md`](third_party/README.md)):

- DINOv2: Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023.
- GeDi: Poiesi and Boscaini, *Learning general and distinctive 3D local deep descriptors for point cloud registration*, TPAMI 2022.
- SAM-6D: Lin et al., *SAM-6D: Segment Anything Model Meets Zero-Shot 6D Object Pose Estimation*, CVPR 2024, which builds on CNOS (Nguyen et al.) and Segment Anything (Kirillov et al., 2023).
- PointNet++ CUDA ops: Erik Wijmans, [Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch).
- IPD dataset, from the BOP benchmark (CC BY 4.0).

## Citation

If you use this code, please cite the paper it implements:

```bibtex
@inproceedings{caraffa2024freeze,
  title     = {FreeZe: Training-free zero-shot 6D pose estimation with geometric and vision foundation models},
  author    = {Caraffa, Andrea and Boscaini, Davide and Hamza, Amir and Poiesi, Fabio},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024},
  note      = {arXiv:2312.00947}
}
```

## Licence

MIT for the code in this repository ([LICENSE](LICENSE)). Third-party code, weights and data keep their own terms.
