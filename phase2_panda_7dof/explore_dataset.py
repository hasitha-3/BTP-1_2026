"""
Statistics and interactive 3D inspection for the quotient-space dataset.

This script does NOT need parallelization -- stats_mode only reads
already-computed numbers from dataset.json and plots them (fast), and
run_3d shows one sample at a time interactively (no RRT re-planning, just
visualization of what generate_dataset.py already computed and saved).

No functional changes were needed for the Panda-only dataset: this script
was already robot-agnostic (it reads whichever robots appear in
data["metadata"]["robots"] and data["statistics"]["per_robot"]). The only
change here is cosmetic -- the per-robot bar chart no longer applies a
side-by-side offset when there is just one robot, since that offset was
only meaningful for comparing two robots.

Usage
-----
    python explore_dataset.py --mode stats
    python explore_dataset.py --mode 3d --sample-id 42
    python explore_dataset.py --mode 3d --sample-id 42 --level 4
"""
import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt

OUT = "figures"
os.makedirs(OUT, exist_ok=True)


def load(path):
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# STATS MODE
# ─────────────────────────────────────────────────────────────────────────────

def stats_mode(data):
    if "statistics" not in data:
        raise SystemExit("dataset.json has no 'statistics' section -- "
                         "regenerate it with the current generate_dataset.py.")
    st = data["statistics"]

    labels = [str(i) for i in range(8)]
    counts = [st["class_distribution"].get(k, 0) for k in labels]
    plt.figure(figsize=(9, 4))
    plt.bar(labels, counts)
    plt.xlabel("Label")
    plt.ylabel("Samples")
    plt.title("0 = feasible; k = first failure at DOF k")
    plt.tight_layout()
    plt.savefig(f"{OUT}/class_distribution.png", dpi=200)
    plt.close()

    robots = list(st["per_robot"])
    x = np.arange(8)
    plt.figure(figsize=(8, 4))
    if len(robots) == 1:
        vals = [st["per_robot"][robots[0]]["class_distribution"].get(str(k), 0) for k in range(8)]
        plt.bar(x, vals, 0.6, label=robots[0])
    else:
        w = 0.35
        for j, r in enumerate(robots):
            vals = [st["per_robot"][r]["class_distribution"].get(str(k), 0) for k in range(8)]
            plt.bar(x + (j - 0.5) * w, vals, w, label=r)
    plt.xticks(x, labels)
    plt.xlabel("Label")
    plt.ylabel("Samples")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/per_robot_distribution.png", dpi=200)
    plt.close()

    dist = st["obstacle_count_distribution"]
    keys = sorted(dist, key=int)
    plt.figure(figsize=(6, 4))
    plt.bar(keys, [dist[k] for k in keys])
    plt.xlabel("Obstacle count")
    plt.ylabel("Samples")
    plt.tight_layout()
    plt.savefig(f"{OUT}/obstacle_distribution.png", dpi=200)
    plt.close()

    per_level = st["rrt_statistics"]["per_level"]
    keys = sorted(per_level, key=int)
    plt.figure(figsize=(6, 4))
    plt.bar(keys, [per_level[k]["avg_iterations"] for k in keys])
    plt.xlabel("Quotient level (DOF)")
    plt.ylabel("Avg RRT iterations")
    plt.tight_layout()
    plt.savefig(f"{OUT}/rrt_iterations_per_level.png", dpi=200)
    plt.close()

    reasons = st["rrt_statistics"]["failure_reason_counts"]
    plt.figure(figsize=(6, 4))
    plt.bar(list(reasons.keys()), list(reasons.values()))
    plt.ylabel("Count")
    plt.xticks(rotation=20, ha="right")
    plt.title("RRT outcome reasons (all levels, all samples)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/rrt_failure_reasons.png", dpi=200)
    plt.close()

    print(f"Saved plots to {OUT}/")


# ─────────────────────────────────────────────────────────────────────────────
# 3D MODE
# ─────────────────────────────────────────────────────────────────────────────

def run_3d(data, sample_id, level=None):
    try:
        import pybullet as p
        import pybullet_data
    except ImportError:
        raise SystemExit("pip install pybullet")

    if "metadata" not in data:
        raise SystemExit("dataset.json has no 'metadata' section -- "
                         "regenerate it with the current generate_dataset.py.")

    sample = next((s for s in data["samples"] if s["id"] == sample_id), None)
    if sample is None:
        raise SystemExit(f"Sample {sample_id} not found")

    robot = sample["robot_id"]
    robot_meta = data["metadata"]["robots"][robot]
    urdf = robot_meta["urdf"]

    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, 0)
    p.loadURDF("plane.urdf")

    rid = p.loadURDF(urdf, useFixedBase=True)
    by_name = {p.getJointInfo(rid, j)[1].decode(): j for j in range(p.getNumJoints(rid))}
    joints = [by_name[n] for n in robot_meta["joint_names"]]

    obs_meta = data["metadata"]["obstacles"]
    for o in sample["obstacles"]:
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=obs_meta["radius"], height=obs_meta["height"])
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=obs_meta["radius"], length=obs_meta["height"],
                                  rgbaColor=[0.85, 0.2, 0.2, 0.65])
        p.createMultiBody(0, col, vis, basePosition=[o["x"], o["y"], o["z"]])

    results = sample["level_results"]
    idx = 0 if level is None else max(0, min(level - 1, len(results) - 1))
    mode = "start"

    def set_config(q):
        for j, a in zip(joints, q):
            p.resetJointState(rid, j, a)

    def show():
        nonlocal mode
        lr = results[idx]
        if mode == "start":
            q = lr["visual_start_config"]
        elif mode == "goal":
            q = lr["visual_goal_config"]
        else:
            q = lr.get("visual_failure_config")
        set_config(q or lr["visual_start_config"])
        status = "PASS" if lr["success"] else f"FAIL: {lr['reason']}"
        print(f"Level {lr['level']} | {status} | view={mode} | "
              f"collisions={lr.get('failure_collisions', [])}")

    p.resetDebugVisualizerCamera(1.8, 45, -30, [0, 0, 0.4])
    print(f"Sample {sample_id} | robot={robot} | label={sample['label']}")
    print("Controls: N next level, S start config, G goal config, "
          "F failure config, Q quit")
    show()

    running = True
    while running:
        for key, state in p.getKeyboardEvents().items():
            if not (state & p.KEY_WAS_TRIGGERED):
                continue
            if key == ord("n"):
                idx = (idx + 1) % len(results)
                mode = "start"
                show()
            elif key == ord("s"):
                mode = "start"
                show()
            elif key == ord("g"):
                mode = "goal"
                show()
            elif key == ord("f"):
                mode = "failure"
                show()
            elif key == ord("q"):
                running = False

    p.disconnect()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset.json")
    ap.add_argument("--mode", choices=["stats", "3d"], default="stats")
    ap.add_argument("--sample-id", type=int)
    ap.add_argument("--level", type=int)
    args = ap.parse_args()

    if not os.path.exists(args.dataset):
        raise SystemExit("Dataset not found")

    data = load(args.dataset)
    if args.mode == "stats":
        stats_mode(data)
    else:
        if args.sample_id is None:
            raise SystemExit("--sample-id is required for --mode 3d")
        run_3d(data, args.sample_id, args.level)


if __name__ == "__main__":
    main()
