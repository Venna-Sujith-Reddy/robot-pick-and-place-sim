"""Measure the pick and place pipeline over many random scenes.

Writes results/episodes.csv, results/perception.csv and results/summary.md.
Run: MUJOCO_GL=egl python scripts/evaluate.py --episodes 40
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics as st
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results")


def run_episode(seed: int):
    from pickplace.robot import PickPlace
    ep = PickPlace(seed).run()
    rows = []
    for p in ep.picks:
        r = asdict(p)
        r["seed"] = seed
        r["episode_sim_s"] = round(ep.sim_seconds, 1)
        rows.append(r)
    return rows


def perception_only(seed: int):
    """Perception accuracy on a fresh scene, no motion. Cheap, so we can run many."""
    import mujoco

    from pickplace.perception import DepthCamera, detect
    from pickplace.robot import HOME, yaw_error
    from pickplace.scene import build_xml, random_objects
    rng = np.random.default_rng(10_000 + seed)
    specs = random_objects(rng, 3)
    m = mujoco.MjModel.from_xml_string(build_xml(specs))
    d = mujoco.MjData(m)
    d.qpos[:5] = HOME
    mujoco.mj_forward(m, d)
    cam = DepthCamera(m)
    dets = detect(cam.to_world(cam.depth(d), d))
    rows = []
    for s in specs:
        bid = m.body(s.name).id
        p = d.xpos[bid]
        if not dets:
            rows.append(dict(seed=seed, shape=s.shape, found=False))
            continue
        det = min(dets, key=lambda e: np.linalg.norm(e.center[:2] - p[:2]))
        found = np.linalg.norm(det.center[:2] - p[:2]) < 0.03
        R = d.xmat[bid].reshape(3, 3)
        if s.shape == "box":
            ax = R[:, 0] if s.size[0] <= s.size[1] else R[:, 1]
            yerr = yaw_error(det.yaw, float(np.arctan2(ax[1], ax[0])), np.pi)
            true_w = 2 * min(s.size[0], s.size[1])
        else:
            yerr = 0.0
            true_w = 2 * s.size[0]
        rows.append(dict(seed=seed, shape=s.shape, found=bool(found),
                         xy_error_mm=round(float(np.linalg.norm(det.center[:2] - p[:2]) * 1000), 3),
                         top_error_mm=round(float(abs(det.top_z - (p[2] + s.half_height)) * 1000), 3),
                         yaw_error_deg=round(yerr, 3),
                         width_error_mm=round((det.width - true_w) * 1000, 3)))
    return rows


def write(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--scenes", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        per = [r for rows in pool.map(perception_only, range(a.scenes)) for r in rows]
        picks = [r for rows in pool.map(run_episode, range(a.episodes)) for r in rows]
    write("perception.csv", per)
    write("episodes.csv", picks)

    L = ["# Results", "", f"Run on {time.strftime('%Y-%m-%d')}, {os.cpu_count()} CPU threads, MuJoCo simulation, "
         f"total wall time {time.time() - t0:.0f} s.", ""]
    L += ["## Perception (overhead depth camera, 320 x 240)", ""]
    found = [r for r in per if r["found"]]
    L.append(f"{len(per)} objects in {a.scenes} random scenes. Detected: {len(found)} ({len(found) / len(per):.1%}).")
    L.append("")
    L.append("| shape | objects | median xy error (mm) | 95th pct xy error (mm) | median yaw error (deg) | 95th pct yaw error (deg) | median width error (mm) |")
    L.append("|---|---|---|---|---|---|---|")
    for shape in ("box", "cylinder"):
        g = [r for r in found if r["shape"] == shape]
        xy = np.array([r["xy_error_mm"] for r in g])
        yw = np.array([r["yaw_error_deg"] for r in g])
        wd = np.array([r["width_error_mm"] for r in g])
        yaw_txt = (f"{np.median(yw):.2f} | {np.percentile(yw, 95):.2f}") if shape == "box" else "n/a | n/a"
        L.append(f"| {shape} | {len(g)} | {np.median(xy):.2f} | {np.percentile(xy, 95):.2f} | {yaw_txt} | {np.median(wd):.1f} |")
    L += ["", "## Full pick and place", ""]
    n = len(picks)
    grasped = sum(r["grasped"] for r in picks)
    placed = sum(r["placed"] for r in picks)
    L.append(f"{a.episodes} scenes, {n} pick attempts (3 objects per scene: two boxes, one cylinder).")
    L.append("")
    L.append(f"- Grasp success: {grasped} of {n} ({grasped / n:.1%})")
    L.append(f"- Placed in tray: {placed} of {n} ({placed / n:.1%})")
    fails = {}
    for r in picks:
        if r["failure"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    if fails:
        L.append("- Failures: " + ", ".join(f"{k} ({v})" for k, v in sorted(fails.items(), key=lambda kv: -kv[1])))
    naive = [r for r in picks if r["naive_path_collides"] is not None]
    if naive:
        hit = sum(r["naive_path_collides"] for r in naive)
        L.append(f"- The wall stands between the pick zone and the tray. A straight joint space move from lift to tray would have hit it "
                 f"(or the tray) in {hit} of {len(naive)} transfers ({hit / len(naive):.0%}), so a planner is needed.")
    wall = [r for r in picks if r.get("wall_hit_steps", 0) > 0]
    tray = [r for r in picks if r.get("tray_hit_steps", 0) > 0]
    L.append(f"- Picks where the arm or the held object touched the wall during execution: {len(wall)} of {n}.")
    L.append(f"- Picks where the arm, fingers or held object touched the tray rim (or the fingers touched the tray floor): {len(tray)} of {n}.")
    ps = [r["plan_s"] for r in picks]
    L.append(f"- Planning time per pick (both RRT-Connect calls plus shortcutting): median {st.median(ps):.2f} s, max {max(ps):.2f} s")
    eps = {r["seed"]: r["episode_sim_s"] for r in picks}
    L.append(f"- Simulated time per scene: median {st.median(eps.values()):.0f} s for three objects")
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
