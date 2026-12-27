#!/usr/bin/env bash
# One GPU session, run after setup.sh: every run the README reports, in one go, with the results,
# logs and hardware details packed into a single archive to copy back.
#
#   bash scripts/gpu_session.sh                 # full configuration (DINOv2 ViT-g, SAM-6D)
#   DINO=dinov2_vits14 bash scripts/gpu_session.sh   # smaller GPU
#   RANKS="0 1 2" bash scripts/gpu_session.sh        # fewer instances
#   EXTRA="--views 42" bash scripts/gpu_session.sh   # extra run.py arguments, e.g. fewer views
#
# Runs (object 0, IPD validation scene 000012, image 0):
#   1. fused features with ground-truth masks, on the most visible instances (RANKS)
#   2. the same instances with geometric and visual features alone
#   3. fused features with SAM-6D masks: the best supported poses over several masks (SAM_RANKS)
#   4. the visualisation export for every run with a trace
# A failed run is logged and the session goes on.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
DINO=${DINO:-dinov2_vitg14}
RANKS=${RANKS:-"0 1 2 3 4"}
SAM_RANKS=${SAM_RANKS-"0 1 2"}   # set to "" to skip SAM-6D
EXTRA=${EXTRA:-}
OUT=outputs/session_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
LOG="$OUT/session.log"
say() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }

say "commit $(git rev-parse HEAD), DINO=$DINO, RANKS=$RANKS, SAM_RANKS=$SAM_RANKS, EXTRA=$EXTRA"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  say "WARNING: uncommitted changes to tracked files; the exports will refuse to run"
fi
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1
$PY -c "import torch, platform; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'python', platform.python_version()); print(torch.cuda.get_device_name(0))" > "$OUT/env.txt" 2>&1
$PY -m pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null
git rev-parse HEAD > "$OUT/commit.txt"
git submodule status > "$OUT/submodules.txt"

run() {  # run <name> <run.py args...>
  local name=$1; shift
  say "run $name: $*"
  local t0=$SECONDS
  if $PY run.py --dino "$DINO" --out "$OUT/$name" $EXTRA "$@" > "$OUT/$name.log" 2>&1; then
    say "  ok in $((SECONDS - t0)) s: $(grep -h '^\[check' "$OUT/$name.log" | sed 's/\[check  \] //')"
  else
    say "  FAILED after $((SECONDS - t0)) s (see $name.log)"
  fi
}

for r in $RANKS; do run "gt_fused_r$r" --mask gt --rank "$r" --features fused; done
for f in geometric visual; do
  for r in $RANKS; do run "gt_${f}_r$r" --mask gt --rank "$r" --features "$f"; done
done
for r in $SAM_RANKS; do run "sam6d_fused_r$r" --mask sam6d --rank "$r" --features fused; done

say "exports"
for t in "$OUT"/*/*/trace.npz; do
  [ -e "$t" ] || continue
  $PY scripts/export_registration.py "$t" >> "$LOG" 2>&1 || say "  export failed for $t"
done

$PY scripts/summarize_runs.py "$OUT" >> "$LOG" 2>&1 || say "summary failed"
nvidia-smi --query-gpu=name,memory.total --format=csv > "$OUT/gpu.csv" 2>&1
tar czf "$OUT.tar.gz" "$OUT"
say "done: $OUT.tar.gz ($(du -h "$OUT.tar.gz" | cut -f1))"
cat "$OUT/summary.md" 2>/dev/null
echo
echo "Copy it back from your own machine, for example:"
echo "  scp -P <port> root@<host>:$(pwd)/$OUT.tar.gz ."
