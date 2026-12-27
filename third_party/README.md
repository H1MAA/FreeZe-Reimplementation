# Third-party code, models and data

Nothing from these projects is copied into this repository. Code comes in as git submodules
or through `torch.hub` at pinned commits; weights and data are downloaded by
`scripts/download.py` from their original hosts.

| Component | Used for | How it is included | Pinned at | Licence |
|---|---|---|---|---|
| [DINOv2](https://github.com/facebookresearch/dinov2) (Oquab et al., 2023) | visual features (ViT-g/14) | `torch.hub` | commit `7764ea0f912e` | Apache-2.0 (code and weights) |
| [GeDi](https://github.com/fabiopoiesi/gedi) (Poiesi and Boscaini, TPAMI 2022) | geometric features: network, LRF, 3DMatch checkpoint | submodule `third_party/gedi` | commit `b3dd8677` | The repository has no licence file. It is referenced, not redistributed: `freeze/geometric.py` imports its classes, and the checkpoint is downloaded from the authors' Google Drive link |
| [Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch) ops (Erik Wijmans) | CUDA ops inside GeDi's network | the copy inside the GeDi submodule, compiled by `setup.sh`. Without that build, `freeze/pointnet2_torch.py` reimplements the four ops GeDi uses in PyTorch | as in GeDi | Unlicense (public domain) |
| [SAM-6D](https://github.com/JiehongLin/SAM-6D) (Lin et al., CVPR 2024) | target segmentation (Instance Segmentation Model) | submodule `third_party/SAM-6D` | commit `1c2543b3` | No top-level licence file; its `Instance_Segmentation_Model/LICENSE` is MIT (Copyright 2023 Van Nguyen Nguyen, from CNOS) |
| [Segment Anything](https://github.com/facebookresearch/segment-anything) (Kirillov et al., 2023) | mask proposals inside SAM-6D; ViT-H checkpoint | inside the SAM-6D submodule; checkpoint downloaded | as in SAM-6D | Apache-2.0 |
| [bop_toolkit](https://github.com/thodan/bop_toolkit) (Hodan et al.) | pose errors for the BOP scoring | installed by `scripts/install_bop_toolkit.sh`, optional | commit `de5451f7` | MIT |
| [LM-O](https://huggingface.co/datasets/bop-benchmark/lmo) (Brachmann et al., 2014) and CNOS detections, BOP releases | benchmark evaluation | downloaded | current BOP release | CC BY-SA 4.0 (dataset) |
| [IPD](https://huggingface.co/datasets/bop-benchmark/ipd), BOP release | example CAD models and one validation image | downloaded | current BOP release | CC BY 4.0 |

The IPD CAD models are untextured industrial parts, so no third-party textures or brand marks
are redistributed.
