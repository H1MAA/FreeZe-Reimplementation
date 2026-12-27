"""Download everything the example needs. Nothing here is committed to git.

What it fetches, and from where:
  models  IPD CAD models (BOP format, ~5 MB) from the BOP benchmark on Hugging Face.
  scene   one IPD validation image (Photoneo RGB-D, camera file, GT poses and masks).
          Only the needed files are read out of the 6 GB ipd_val.zip, using HTTP range requests.
  gedi    the GeDi 3DMatch checkpoint, from the Google Drive link in the GeDi repository.
  sam     SAM ViT-H and DINOv2 ViT-L checkpoints for SAM-6D's segmentation model.
  dino    DINOv2 for the visual features (default ViT-g, 4.4 GB), through torch.hub at the pinned
          commit, into the torch.hub cache. Fetched here so a slow or failed download shows up
          during setup rather than in the middle of the first run.

  lmo     (only when named) the LM-O test set of the BOP benchmark and the published CNOS
          detections for it, about 135 MB, for scripts/bop_run.py.

IPD is distributed by the BOP benchmark under CC BY 4.0. Its CAD models are untextured industrial parts,
so no third-party textures or brand marks are redistributed by this repository.

Usage:
  python scripts/download.py                 # models + scene + gedi + sam + dino (about 9 GB)
  python scripts/download.py dino --dino dinov2_vits14   # a smaller DINOv2
  python scripts/download.py models scene    # only some of them
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints"

HF = "https://huggingface.co/datasets/bop-benchmark/ipd/resolve/main"
GEDI_GDRIVE_ID = "1Lpep5QigALjk60h8bNJAUH3DnxtnGcZX"  # "chkpts" link in fabiopoiesi/gedi download_data.py
SAM_VIT_H = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
DINOV2_VITL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[skip] {dest.relative_to(ROOT)} exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get ] {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)


def get_models() -> None:
    out = DATA / "ipd" / "models"
    if (out / "models_info.json").exists():
        print("[skip] IPD models exist")
        return
    zpath = DATA / "ipd_models.zip"
    fetch(f"{HF}/ipd_models.zip", zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DATA / "ipd")
    zpath.unlink()
    print(f"[ok  ] models -> {out.relative_to(ROOT)}")


def get_scene(scene: str, image: str, camera: str) -> None:
    from remotezip import RemoteZip  # pip install remotezip

    prefix = f"val/{scene}/"
    wanted_dirs = [f"rgb_{camera}", f"depth_{camera}", f"mask_visib_{camera}"]
    wanted_json = [f"scene_camera_{camera}.json", f"scene_gt_{camera}.json", f"scene_gt_info_{camera}.json"]
    with RemoteZip(f"{HF}/ipd_val.zip") as z:
        names = []
        for n in z.namelist():
            if not n.startswith(prefix) or n.endswith("/"):
                continue
            rel = n[len(prefix):]
            top, _, fname = rel.partition("/")
            if top in wanted_json and not fname:
                names.append(n)
            elif top in wanted_dirs and (fname == f"{image}.png" or fname.startswith(f"{image}_")):
                names.append(n)
        if not names:
            sys.exit(f"nothing found for scene {scene} image {image} camera {camera}")
        for n in names:
            dest = DATA / "ipd" / n
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, open(dest, "wb") as f:
                shutil.copyfileobj(src, f)
    print(f"[ok  ] {len(names)} files -> data/ipd/val/{scene}")


def get_gedi() -> None:
    dest = CKPT / "gedi" / "chkpts" / "3dmatch" / "chkpt.tar"
    if dest.exists():
        print("[skip] GeDi checkpoint exists")
        return
    import gdown  # pip install gdown

    zpath = CKPT / "gedi" / "chkpts.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=GEDI_GDRIVE_ID, output=str(zpath))
    with zipfile.ZipFile(zpath) as z:
        z.extractall(CKPT / "gedi")
    zpath.unlink()
    if not dest.exists():
        sys.exit(f"GeDi archive did not contain {dest.relative_to(ROOT)}")
    print(f"[ok  ] GeDi -> {dest.relative_to(ROOT)}")


def get_sam() -> None:
    fetch(SAM_VIT_H, CKPT / "segment-anything" / "sam_vit_h_4b8939.pth")
    fetch(DINOV2_VITL, CKPT / "dinov2" / "dinov2_vitl14_pretrain.pth")


def get_dino(model: str) -> None:
    import torch

    sys.path.insert(0, str(ROOT))
    from freeze.config import DINOV2_COMMIT, DINOV2_REPO

    net = torch.hub.load(f"{DINOV2_REPO}:{DINOV2_COMMIT}", model, trust_repo=True, skip_validation=True)
    n = sum(p.numel() for p in net.parameters())
    print(f"[ok  ] {model}: {n / 1e6:.0f}M parameters, cached in {torch.hub.get_dir()}")


def get_lmo() -> None:
    root, base = DATA / "lmo", "https://huggingface.co/datasets/bop-benchmark"
    if not (root / "test").exists():
        for name, dest in (("lmo_base", DATA), ("lmo_models", root), ("lmo_test_bop19", root)):
            zpath = DATA / f"{name}.zip"
            fetch(f"{base}/lmo/resolve/main/{name}.zip", zpath)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(dest)
            zpath.unlink()
    fetch(f"{base}/bop_extra/resolve/main/default_detections/classic_bop23_model_based_unseen/cnos-fastsam/"
          "cnos-fastsam_lmo-test_3cb298ea-e2eb-4713-ae9e-5a7134c5da0f.json", root / "cnos-fastsam.json")
    print(f"[ok  ] LM-O -> {root.relative_to(ROOT)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = ["models", "scene", "gedi", "sam", "dino"]
    p.add_argument("what", nargs="*", choices=[*steps, "lmo"], help="steps to run (default: all but lmo)")
    p.add_argument("--scene", default="000012")
    p.add_argument("--image", default="000000")
    p.add_argument("--camera", default="photoneo")
    p.add_argument("--dino", default="dinov2_vitg14", help="DINOv2 model for the dino step")
    a = p.parse_args()
    for w in a.what or steps:
        if w == "models":
            get_models()
        elif w == "scene":
            get_scene(a.scene, a.image, a.camera)
        elif w == "gedi":
            get_gedi()
        elif w == "sam":
            get_sam()
        elif w == "lmo":
            get_lmo()
        elif w == "dino":
            get_dino(a.dino)


if __name__ == "__main__":
    main()
