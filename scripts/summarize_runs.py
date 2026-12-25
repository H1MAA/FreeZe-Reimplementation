"""Collect the pose.json files under a folder into one table (Markdown and CSV).

    python scripts/summarize_runs.py outputs/session_20270102_101500

An estimate counts as correct when its ADD (ADD-S for symmetric objects) is under 10% of the
object's diameter. The comparison is with the ground truth of the one image each run used; it is
a sanity check, not a benchmark evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

COLS = ["run", "mask", "rank", "features", "dino", "rot_err_deg", "trans_err_mm", "add_over_diameter",
        "correct", "ransac_inliers", "icp_iters", "seconds", "gpu", "peak_reserved_gb"]


def row(path: Path, root: Path) -> dict:
    r = json.loads(path.read_text())
    chk = r.get("sanity_check_vs_gt", {})
    hw = r.get("hardware", {})
    add = chk.get("add_over_diameter")
    return {
        "run": str(path.parent.relative_to(root).parts[0]),
        "mask": r.get("mask"), "rank": r.get("rank"), "features": r.get("features"), "dino": r.get("dino"),
        "rot_err_deg": chk.get("rot_err_deg"), "trans_err_mm": chk.get("trans_err_mm"),
        "add_over_diameter": add, "correct": None if add is None else add < 0.1,
        "ransac_inliers": r["ransac"]["inliers"], "icp_iters": r["icp"]["iterations"],
        "seconds": r["timings_s"].get("total_incl_offline"),
        "gpu": hw.get("gpu"), "peak_reserved_gb": hw.get("peak_reserved_gb"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    rows = sorted((row(f, a.folder) for f in a.folder.rglob("pose.json")), key=lambda r: r["run"])
    if not rows:
        raise SystemExit(f"no pose.json under {a.folder}")
    with open(a.folder / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in COLS) + " |" for r in rows]
    groups = {}
    for r in rows:
        if r["correct"] is not None:
            groups.setdefault((r["mask"], r["features"]), []).append(r["correct"])
    lines += ["", "Correct (ADD < 10% of diameter), by mask source and features:"]
    lines += [f"- {m} masks, {feat}: {sum(v)} of {len(v)}" for (m, feat), v in sorted(groups.items())]
    text = "\n".join(lines) + "\n"
    (a.folder / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
