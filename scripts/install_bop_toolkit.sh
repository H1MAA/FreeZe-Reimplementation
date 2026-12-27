#!/usr/bin/env bash
# bop_toolkit (MIT) for scoring, at a pinned commit. --no-deps: only its error functions are used, and
# its dependency list would downgrade NumPy.
set -euo pipefail
${PYTHON:-python} -m pip install -q --no-deps \
  "bop_toolkit_lib @ git+https://github.com/thodan/bop_toolkit.git@de5451f78c675ac0aaaf4e9e3852e479aa0963fc"
