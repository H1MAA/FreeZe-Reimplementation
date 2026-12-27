#!/usr/bin/env bash
# LM-O on one GPU machine, after setup.sh: the GPU step once, then every solver variant on the CPU.
#
#   bash scripts/lmo_session.sh                 # every 4th image: 50 images, 365 objects
#   EVERY=1 bash scripts/lmo_session.sh         # all 200 images
#   SHARDS=2 DINO=dinov2_vitl14 bash scripts/lmo_session.sh
#
# Everything lands in outputs/bop/lmo/<tag>/, packed into one archive. The saved targets are included,
# so the solver can be rerun and tuned later on any CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
EVERY=${EVERY:-4}
DINO=${DINO:-dinov2_vitg14}
SHARDS=${SHARDS:-2}          # processes sharing the GPU; about 8 GB each with ViT-g
TAG=${TAG:-${DINO#dinov2_}-every$EVERY}
OUT=outputs/bop/lmo/$TAG
mkdir -p "$OUT"
[ -z "$(git status --porcelain --untracked-files=no)" ] || echo "WARNING: uncommitted changes to tracked files"
{ git rev-parse HEAD; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } | tee "$OUT/machine.txt"

$PY scripts/download.py lmo
$PY -c "import bop_toolkit_lib" 2>/dev/null || bash scripts/install_bop_toolkit.sh

t0=$SECONDS
pids=()
for i in $(seq 0 $((SHARDS - 1))); do
  $PY scripts/bop_run.py features --detections data/lmo/cnos-fastsam.json --every "$EVERY" --dino "$DINO" \
    --tag "$TAG" --shard "$i/$SHARDS" > "$OUT/features-$i.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "features: $((SECONDS - t0)) s" | tee -a "$OUT/machine.txt"
tail -qn 1 "$OUT"/features-*.log

for mode in geometric visual fused; do
  $PY scripts/bop_run.py solve --tag "$TAG" --features $mode --no-refine --max-masks 1   # as in V1's ablation
  $PY scripts/bop_run.py solve --tag "$TAG" --features $mode
done
$PY scripts/bop_run.py solve --tag "$TAG" --no-flips
$PY scripts/bop_run.py solve --tag "$TAG" --max-masks 1
$PY scripts/bop_run.py score --tag "$TAG"

tar czf "$OUT.tar.gz" "$OUT"
echo "done: $OUT.tar.gz ($(du -h "$OUT.tar.gz" | cut -f1))"
