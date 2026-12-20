#!/usr/bin/env bash
# Set up FreeZe on a fresh Linux GPU machine (written for a vast.ai instance).
#
# Recommended instance: the "PyTorch (CUDA devel)" template, e.g. the image
# pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel, which already has PyTorch with CUDA and nvcc.
# Elsewhere: `conda env create -f environment.yml && conda activate freeze` first.
#
#   bash setup.sh              # install, build, check rendering, download data and weights
#   SKIP_DOWNLOAD=1 bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

step() { printf '\n== %s\n' "$*"; }

step "submodules (GeDi, SAM-6D at pinned commits)"
git submodule update --init --recursive

step "system libraries for headless rendering (EGL, OSMesa)"
if command -v apt-get >/dev/null; then
  SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq libegl1 libgl1 libgles2 libosmesa6 libglu1-mesa >/dev/null
fi

step "PyTorch with CUDA"
if ! $PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "No PyTorch with CUDA in '$PY'. Use a PyTorch CUDA image, or create the conda env:"
  echo "  conda env create -f environment.yml && conda activate freeze && bash setup.sh"
  exit 1
fi
$PY -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '|', torch.cuda.get_device_name(0), '|', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GB')"
command -v nvcc >/dev/null || { echo "nvcc not found: use a CUDA *devel* image or the conda env (needed to build pointnet2 ops)"; exit 1; }

step "Python packages"
$PY -m pip install -q -e ".[sam6d,dev]"

step "pointnet2 ops for GeDi (CUDA build for this GPU)"
# The upstream setup.py fixes TORCH_CUDA_ARCH_LIST to 7.0-8.6. Build a copy for this GPU instead,
# leaving the submodule untouched.
ARCH=$($PY -c "import torch; print('%d.%d' % torch.cuda.get_device_capability(0))")
rm -rf build/pointnet2_ops_lib && mkdir -p build
cp -r third_party/gedi/backbones/pointnet2_ops_lib build/
sed -i "s/os.environ\[\"TORCH_CUDA_ARCH_LIST\"\] = .*/os.environ[\"TORCH_CUDA_ARCH_LIST\"] = \"$ARCH\"/" build/pointnet2_ops_lib/setup.py
$PY -m pip install -q --no-build-isolation build/pointnet2_ops_lib
$PY -c "import pointnet2_ops._ext; print('pointnet2_ops built for sm_$ARCH')"

step "headless OpenGL for pyrender"
check_gl() { PYOPENGL_PLATFORM=$1 $PY - <<'EOF' 2>/dev/null
import numpy as np, trimesh
from freeze.render import Renderer
v = Renderer(trimesh.creation.box((0.05, 0.03, 0.02)), size=64).render_direction(np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8]))
assert v.mask.sum() > 100
EOF
}
GL=""
for p in egl osmesa; do
  if check_gl $p; then GL=$p; break; fi
done
if [ -z "$GL" ]; then  # PyOpenGL 3.1.0 (pinned by pyrender) fails on some setups; 3.1.7 fixes it
  $PY -m pip install -q --no-deps "pyopengl==3.1.7"
  for p in egl osmesa; do
    if check_gl $p; then GL=$p; break; fi
  done
fi
[ -n "$GL" ] || { echo "neither EGL nor OSMesa rendering works"; exit 1; }
echo "$GL" > .gl_platform
echo "rendering works with PYOPENGL_PLATFORM=$GL (saved to .gl_platform)"

if [ -z "${SKIP_DOWNLOAD:-}" ]; then
  step "data and checkpoints"
  $PY scripts/download.py
fi

step "tests (including the end-to-end synthetic test)"
FREEZE_E2E=1 $PY -m pytest -q

printf '\nDone. Try:  python run.py\n'
