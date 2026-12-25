"""Write freeze-registration.json for the website's hero animation, from a real run.

    python run.py                    # writes outputs/<scene>_<image>_obj<id>/trace.npz
    python scripts/export_registration.py outputs/000012_000000_obj000000/trace.npz

Format (version 1; transforms are 4x4 row-major, metres, model -> camera, 5 decimals):
  source   {repo, commit, scene, object, exportedAt}
  model    <= 400 points, object frame (coordinates rounded to 0.1 mm)
  scene    <= 600 points, camera frame, the sampled target points (rounded to 0.1 mm)
  matches  <= 150 [modelIndex, sceneIndex] pairs, indices into the two lists above
  ransac   <= 12 rejected hypotheses {T, inliers}, in the order they were tried
  icp      <= 30 ICP iterates after the accepted hypothesis
  final    the final pose
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/H1MAA/FreeZe-Reimplementation"
LIMITS = {"model": 400, "scene": 600, "matches": 150, "ransac": 12, "icp": 30}


def git_commit() -> tuple[str, bool]:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    return sha, dirty


def mat(T: np.ndarray, nd: int = 5) -> list[float]:
    return [round(float(x), nd) for x in np.asarray(T).reshape(16)]


def pts(P: np.ndarray, nd: int = 4) -> list[list[float]]:
    return [[round(float(x), nd) for x in p] for p in P]


def pick_rejected(trial: np.ndarray, count: np.ndarray, best_trial: int, k: int) -> list[int]:
    """Indices into the RANSAC history: every superseded best first, then the earliest others."""
    order = np.argsort(trial, kind="stable")
    improvements, others, running = [], [], -1
    for i in order:
        if count[i] > running:
            running = count[i]
            if trial[i] != best_trial:
                improvements.append(i)
        elif trial[i] != best_trial:
            others.append(i)
    if len(improvements) >= k:
        chosen = [improvements[j] for j in np.linspace(0, len(improvements) - 1, k).round().astype(int)]
    else:
        chosen = improvements + others[: k - len(improvements)]
    return sorted(set(chosen), key=lambda i: trial[i])


def build(trace: dict, commit: str, seed: int = 0, n_matches: int = 150, inlier_share: float = 0.7) -> dict:
    rng = np.random.default_rng(seed)
    model_all, scene_all = trace["model_points"], trace["scene_points"]
    matches_all, inl = trace["matches"], trace["ransac_inliers"].astype(bool)

    # matches: mostly RANSAC inliers, with some outliers so the rejection is visible
    i_in, i_out = np.nonzero(inl)[0], np.nonzero(~inl)[0]
    n_in = min(len(i_in), int(round(n_matches * inlier_share)))
    n_out = min(len(i_out), n_matches - n_in)
    sel = np.r_[rng.choice(i_in, n_in, replace=False), rng.choice(i_out, n_out, replace=False)].astype(int)
    m = matches_all[sel]

    def subset(all_pts, used, limit):
        used = list(dict.fromkeys(int(u) for u in used))[:limit]
        rest = np.setdiff1d(np.arange(len(all_pts)), used)
        fill = rng.choice(rest, min(limit - len(used), len(rest)), replace=False)
        idx = np.r_[used, fill].astype(int)
        return idx, {int(o): n for n, o in enumerate(idx)}

    m_idx, m_map = subset(model_all, m[:, 0], LIMITS["model"])
    s_idx, s_map = subset(scene_all, m[:, 1], LIMITS["scene"])
    pairs = [[m_map[int(a)], s_map[int(b)]] for a, b in m if int(a) in m_map and int(b) in s_map]

    rej = pick_rejected(trace["ransac_trial"], trace["ransac_count"], int(trace["ransac_best_trial"]), LIMITS["ransac"])
    meta = json.loads(str(trace["meta"][0]))
    icp_iters = trace["icp"][-LIMITS["icp"]:]
    return {
        "version": 1,
        "source": {"repo": REPO, "commit": commit, "scene": meta["scene"], "object": meta["object"],
                   "exportedAt": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
        "model": pts(model_all[m_idx]),
        "scene": pts(scene_all[s_idx]),
        "matches": pairs,
        "ransac": [{"T": mat(trace["ransac_T"][i]), "inliers": int(trace["ransac_count"][i])} for i in rej],
        "icp": [mat(T) for T in icp_iters],
        "final": mat(trace["final"]),
    }


def check(d: dict) -> None:
    for key, limit in LIMITS.items():
        assert len(d[key]) <= limit, f"{key}: {len(d[key])} > {limit}"
    nm, ns = len(d["model"]), len(d["scene"])
    assert all(0 <= a < nm and 0 <= b < ns for a, b in d["matches"]), "match index out of range"
    for T in [d["final"], *d["icp"], *(h["T"] for h in d["ransac"])]:
        assert len(T) == 16 and T[12:] == [0, 0, 0, 1], "bad 4x4"


def resolve_commit(trace: dict, override: str | None, allow_dirty: bool) -> str:
    """The commit the run came from: given explicitly, recorded by run.py, or this checkout's HEAD."""
    if override:
        return override
    meta = json.loads(str(trace["meta"][0]))
    if meta.get("commit"):
        if meta.get("dirty") and not allow_dirty:
            sys.exit("the run was made with uncommitted changes; pass --allow-dirty to export it anyway")
        return meta["commit"]
    commit, dirty = git_commit()
    if not commit:
        sys.exit("not a git checkout: the export must name the commit it came from")
    if dirty and not allow_dirty:
        sys.exit("uncommitted changes to tracked files: commit first, or pass --allow-dirty")
    return commit


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trace", type=Path)
    p.add_argument("-o", "--out", type=Path, default=None, help="default: next to the trace")
    p.add_argument("--commit", default=None,
                   help="commit that produced the run (default: recorded in the trace, else this checkout's HEAD)")
    p.add_argument("--allow-dirty", action="store_true", help="export even with uncommitted changes")
    a = p.parse_args()
    trace = dict(np.load(a.trace))
    d = build(trace, resolve_commit(trace, a.commit, a.allow_dirty))
    check(d)
    out = a.out or a.trace.with_name("freeze-registration.json")
    out.write_text(json.dumps(d, separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB): {len(d['model'])} model pts, {len(d['scene'])} scene pts, "
          f"{len(d['matches'])} matches, {len(d['ransac'])} rejected hypotheses, {len(d['icp'])} ICP iterates")


if __name__ == "__main__":
    main()
