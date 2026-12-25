"""Figures and data for write-ups, from a GPU session made with scripts/gpu_session.sh.

    python scripts/make_figures.py outputs/session_20261225_152630 \
        --success gt_fused_r3 --failure gt_fused_r0 [--stage DIR]

Writes to docs/figures/ (and copies to --stage if given):
  overlay-success.png, overlay-failure.png   cropped image, model points at the estimate (green
                                             dots), ground-truth outline (orange), pose axes, legend
  triptych-success.png                       input crop | CAD model | overlay
  cad-obj<id>.png                            the CAD model on a transparent background
  freeze-registration.json, freeze-registration-flip.json   visualisation exports of the two runs
  results.json                               every run of the session as data
  credits.txt                                attribution for figures that use the IPD image
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from export_registration import build, check  # noqa: E402
from freeze.data import load_gt, load_object, load_scene_image  # noqa: E402
from freeze.geometry import transform  # noqa: E402
from freeze.visualize import project  # noqa: E402

GREEN, ORANGE = (60, 220, 90), (255, 159, 28)
AXES = [(230, 60, 60), (60, 200, 60), (70, 120, 245)]
CREDIT = ("Image: Industrial Plenoptic Dataset (IPD) by Intrinsic, Kalra et al., CVPR 2024, "
          "CC BY 4.0 (https://huggingface.co/datasets/bop-benchmark/ipd). Pose overlay added.")


def load_run(session: Path, name: str) -> dict:
    run_dir = next((session / name).glob("*/pose.json")).parent
    return {"name": name, "pose": json.loads((run_dir / "pose.json").read_text()),
            "trace": dict(np.load(run_dir / "trace.npz"))}


def square_crop(uv: np.ndarray, H: int, W: int, margin: float = 0.45, min_half: float = 80) -> tuple:
    lo, hi = uv.min(0), uv.max(0)
    c, half = (lo + hi) / 2, max((hi - lo).max() / 2 * (1 + margin), min_half)
    x0, y0 = int(max(c[0] - half, 0)), int(max(c[1] - half, 0))
    side = int(min(2 * half, W - x0, H - y0))
    return x0, y0, side


def outline(uv: np.ndarray, size: int, close_px: int) -> list:
    """Contours of the region covered by projected points (a silhouette outline)."""
    m = np.zeros((size, size), np.uint8)
    p = np.round(uv).astype(int)
    ok = (p[:, 0] >= 0) & (p[:, 0] < size) & (p[:, 1] >= 0) & (p[:, 1] < size)
    m[p[ok, 1], p[ok, 0]] = 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    m = cv2.morphologyEx(cv2.dilate(m, k), cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cnts


def dashed(img, p0, p1, color, th, dash):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(np.linalg.norm(p1 - p0) / dash))
    for i in range(0, n, 2):
        a, b = p0 + (p1 - p0) * i / n, p0 + (p1 - p0) * min(i + 1, n) / n
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), color, th, cv2.LINE_AA)


def legend(img: np.ndarray, scale: float) -> None:
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, max(1, round(scale))
    rows = [("estimate (model points)", "dot"), ("ground truth (outline)", "line"),
            ("axes: estimate solid, truth dashed", "axes")]
    pad, lh = int(10 * scale), int(24 * scale)
    w = int(290 * scale)
    h = pad * 2 + lh * len(rows)
    x0, y0 = pad, img.shape[0] - h - pad
    over = img.copy()
    cv2.rectangle(over, (x0, y0), (x0 + w, y0 + h), (20, 20, 20), -1)
    img[:] = cv2.addWeighted(over, 0.7, img, 0.3, 0)
    for i, (text, kind) in enumerate(rows):
        cy = y0 + pad + lh * i + lh // 2
        if kind == "dot":
            cv2.circle(img, (x0 + pad + int(8 * scale), cy), int(4 * scale), GREEN, -1, cv2.LINE_AA)
        elif kind == "line":
            cv2.line(img, (x0 + pad, cy), (x0 + pad + int(16 * scale), cy), ORANGE, max(2, int(2 * scale)), cv2.LINE_AA)
        else:
            cv2.line(img, (x0 + pad, cy), (x0 + pad + int(16 * scale), cy), AXES[0], max(2, int(2 * scale)), cv2.LINE_AA)
        cv2.putText(img, text, (x0 + pad + int(26 * scale), cy + int(5 * scale)), font, fs, (235, 235, 235), th, cv2.LINE_AA)


def overlay_figure(rgb, K, mesh, T_est, T_gt, diameter, model_pts, size=960, with_legend=True):
    dense = np.asarray(mesh.sample(30000))
    uv_est, uv_gt = project(transform(T_est, model_pts), K), project(transform(T_gt, dense), K)
    x0, y0, side = square_crop(np.concatenate([uv_est, uv_gt]), *rgb.shape[:2])
    s = size / side
    base = cv2.resize(rgb[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_CUBIC)
    img = (base * 0.72).astype(np.uint8)
    to_crop = lambda uv: (uv - [x0, y0]) * s  # noqa: E731
    for c in outline(to_crop(uv_gt), size, max(5, int(3 * s))):
        cv2.polylines(img, [c], True, ORANGE, max(2, int(0.9 * s)), cv2.LINE_AA)
    r = max(2, int(round(0.45 * s)))
    sel = np.random.default_rng(0).choice(len(uv_est), min(1800, len(uv_est)), replace=False)
    dots = img.copy()
    for u, v in to_crop(uv_est[sel]).astype(int):
        cv2.circle(dots, (u, v), r, GREEN, -1, cv2.LINE_AA)
    img = cv2.addWeighted(dots, 0.8, img, 0.2, 0)
    L = 0.5 * diameter
    tri = np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]], float)
    g = to_crop(project(transform(T_gt, tri), K))
    for k in range(3):
        dashed(img, g[0], g[k + 1], AXES[k], max(2, int(0.8 * s)), max(6, 3 * s))
    a = to_crop(project(transform(T_est, tri), K)).astype(int)
    for k in range(3):
        cv2.line(img, tuple(a[0]), tuple(a[k + 1]), AXES[k], max(3, int(1.3 * s)), cv2.LINE_AA)
    if with_legend:
        legend(img, size / 640)
    return img, base


def cad_render(mesh, size: int, direction, bg=None, fill: float = 0.8) -> np.ndarray:
    """The model from `direction`, lit by a head light and a key light from above left, centred."""
    import pyrender
    from scipy.spatial.transform import Rotation

    from freeze.render import CV_TO_GL, Renderer, look_at

    r = Renderer(mesh, size=2 * size, fill=0.9)
    d = np.asarray(direction, float)
    T = look_at(d / np.linalg.norm(d), r.distance, r.centre)
    key = T.copy()
    key[:3, :3] = T[:3, :3] @ Rotation.from_euler("xy", [-35, -30], degrees=True).as_matrix()
    r.light_node.light.intensity = 1.6
    r.scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.6), pose=key @ CV_TO_GL)
    v = r.render(T)
    r.close()
    ys, xs = np.nonzero(v.mask)
    rgba = np.dstack([v.rgb, (v.mask * 255).astype(np.uint8)])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = rgba.shape[:2]
    k = fill * size / max(h, w)
    rgba = cv2.resize(rgba, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 4), np.uint8)
    y0, x0 = (size - rgba.shape[0]) // 2, (size - rgba.shape[1]) // 2
    out[y0:y0 + rgba.shape[0], x0:x0 + rgba.shape[1]] = rgba
    if bg is None:
        return out
    a = out[..., 3:4] / 255.0
    return (out[..., :3] * a + np.array(bg, float) * (1 - a)).astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("--success", required=True, help="run name, e.g. gt_fused_r3")
    p.add_argument("--failure", required=True, help="run name, e.g. gt_fused_r0")
    p.add_argument("--dataset", type=Path, default=ROOT / "data" / "ipd")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    p.add_argument("--stage", type=Path, default=None, help="also copy everything here")
    p.add_argument("--cad-view", type=float, nargs=3, default=(0.55, -0.6, 0.6))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    commit = (a.session / "commit.txt").read_text().strip()
    session_log = (a.session / "session.log").read_text()

    runs = {n: load_run(a.session, n) for n in (a.success, a.failure)}
    first = runs[a.success]["pose"]
    obj = load_object(a.dataset / "models", first["object"])
    scene = load_scene_image(a.dataset / "val" / first["scene"], first["image"], first["camera"])
    gts = {g["index"]: g for g in load_gt(scene, obj.obj_id)}

    # overlays and triptych
    for tag, name in (("success", a.success), ("failure", a.failure)):
        r = runs[name]
        T = np.array(r["pose"]["T_model_to_camera_m"])
        g = gts[r["pose"]["sanity_check_vs_gt"]["gt_instance"]]
        img, base = overlay_figure(scene.rgb, scene.K, obj.mesh, T, g["T"], obj.diameter, r["trace"]["model_points"])
        cv2.imwrite(str(a.out / f"overlay-{tag}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if tag == "success":
            h = 520
            ov, _ = overlay_figure(scene.rgb, scene.K, obj.mesh, T, g["T"], obj.diameter,
                                   r["trace"]["model_points"], size=h, with_legend=True)
            inp = cv2.resize(base, (h, h), interpolation=cv2.INTER_AREA)
            bg = tuple(int(x) for x in np.median(inp.reshape(-1, 3), 0))
            cad = cad_render(obj.mesh, h, a.cad_view, bg=bg)
            gap = np.full((h, 8, 3), 255, np.uint8)
            tri = np.concatenate([inp, gap, cad, gap, ov], 1)
            cv2.imwrite(str(a.out / "triptych-success.png"), cv2.cvtColor(tri, cv2.COLOR_RGB2BGR))
    cad = cad_render(obj.mesh, 800, a.cad_view)
    cv2.imwrite(str(a.out / f"cad-obj{obj.obj_id}.png"), cv2.cvtColor(cad, cv2.COLOR_RGBA2BGRA))

    # visualisation exports
    for tag, name in (("", a.success), ("-flip", a.failure)):
        d = build(runs[name]["trace"], commit)
        check(d)
        (a.out / f"freeze-registration{tag}.json").write_text(json.dumps(d, separators=(",", ":")))

    # results.json
    rows = []
    for f in sorted(a.session.glob("*/*/pose.json")):
        r = json.loads(f.read_text())
        name = f.parent.parent.name
        chk, hw = r.get("sanity_check_vs_gt", {}), r.get("hardware", {})
        built = "[offline] building features" in (a.session / f"{name}.log").read_text()
        g = gts.get(chk.get("gt_instance"))
        rows.append({
            "run": name, "mask": "SAM-6D" if r["mask"] == "sam6d" else "GT", "mode": r["features"],
            "rank": r.get("rank"), "gt_instance": chk.get("gt_instance"),
            "visib_fract": None if g is None else round(float(g["visib_fract"]), 3),
            "correct": chk.get("add_over_diameter", 1) < 0.1, "add_over_diameter": chk.get("add_over_diameter"),
            "rot_err_deg": chk.get("rot_err_deg"), "trans_err_mm": chk.get("trans_err_mm"),
            "runtime_s": r["timings_s"].get("total_incl_offline"), "includes_offline_build": built,
            "gpu": hw.get("gpu"), "peak_memory_gb": hw.get("peak_reserved_gb"),
        })
    counts = {}
    for row in rows:
        k = f"{row['mask']}/{row['mode']}"
        c = counts.setdefault(k, {"correct": 0, "runs": 0})
        c["runs"] += 1
        c["correct"] += row["correct"]
    pick = lambda n: next(r for r in rows if r["run"] == n)  # noqa: E731
    results = {
        "commit": commit, "dino": first["dino"], "object": f"obj_{obj.obj_id:06d}",
        "scene": f"ipd/val/{first['scene']}/{first['image']:06d}/{first['camera']}",
        "criterion": "correct when ADD < 10% of the object's diameter, against the ground truth of this one image",
        "gpu": rows[0]["gpu"], "counts": counts,
        "exports": {
            "freeze-registration.json": {**{k: pick(a.success)[k] for k in ("run", "gt_instance", "rank", "visib_fract", "add_over_diameter")},
                                         "note": f"chosen for illustration, one of {counts['GT/fused']['correct']} correct out of {counts['GT/fused']['runs']} (GT masks, fused)"},
            "freeze-registration-flip.json": {**{k: pick(a.failure)[k] for k in ("run", "gt_instance", "rank", "visib_fract", "rot_err_deg")},
                                              "note": "a typical failure: a flip that keeps the visible face in place"},
        },
        "runs": rows,
        "session_log_tail": session_log.strip().splitlines()[-1],
    }
    (a.out / "results.json").write_text(json.dumps(results, indent=2))
    (a.out / "credits.txt").write_text(
        f"{CREDIT}\n\nLicence note: the dataset's own repository (github.com/intrinsic-ai/ipd) points to the Hugging Face "
        "page, which lists CC BY 4.0. The BOP benchmark's dataset page lists CC BY-SA 4.0 for IPD.\n"
        f"CAD render (cad-obj{obj.obj_id}.png) and registration data are derived from the IPD CAD model and image; credit as above.\n")

    if a.stage:
        a.stage.mkdir(parents=True, exist_ok=True)
        for f in a.out.iterdir():
            shutil.copy2(f, a.stage / f.name)
    for f in sorted(a.out.iterdir()):
        print(f"{f.name:34s} {f.stat().st_size / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
