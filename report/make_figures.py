#!/usr/bin/env python3
"""Draw the report figures from the real 7-DOF dataset and the saved model.

Run from the repository root:
    python report/make_figures.py --dataset path/to/dataset.json

PyBullet is not needed. The extra scene plots use forward kinematics built from
the joint offsets of the Panda URDF.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PHASE2 = ROOT / "phase2_panda_7dof"
sys.path.insert(0, str(PHASE2))
from model import QuotientSpaceDataset, QuotientTransformer  # noqa: E402

OUT = ROOT / "report" / "figures"
NAMES = ["Feasible"] + [f"DOF{k} fail" for k in range(1, 8)]
BLUE, ORANGE = "#1769aa", "#e07a1f"
HALF = np.pi / 2

# (translation, roll) of panda_joint1..7, then the fixed offsets to the hand.
JOINTS = [((0, 0, 0.333), 0), ((0, 0, 0), -HALF), ((0, -0.316, 0), HALF),
          ((0.0825, 0, 0), HALF), ((-0.0825, 0.384, 0), -HALF),
          ((0, 0, 0), HALF), ((0.088, 0, 0), HALF)]
HAND_OFFSET = (0, 0, 0.107)


def arm_points(q):
    """Joint-frame origins (base, joints 1-7, hand) for configuration q."""
    T = np.eye(4)
    points = [T[:3, 3].copy()]
    for (xyz, roll), angle in zip(JOINTS, q):
        c, s = np.cos(roll), np.sin(roll)
        A = np.array([[1, 0, 0, xyz[0]], [0, c, -s, xyz[1]],
                      [0, s, c, xyz[2]], [0, 0, 0, 1]])
        c, s = np.cos(angle), np.sin(angle)
        Rz = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        T = T @ A @ Rz
        points.append(T[:3, 3].copy())
    points.append((T @ np.array([*HAND_OFFSET, 1.0]))[:3])
    return np.array(points)


def bar(ax, x, y, labels=None, color=BLUE):
    bars = ax.bar(x, y, color=color)
    if labels is not None:
        ax.bar_label(bars, labels=labels, fontsize=8, padding=2)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("saved", name)


def dataset_figures(samples):
    counts = Counter(s["label"] for s in samples)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    values = [counts[k] for k in range(8)]
    bar(ax, NAMES, values, [f"{v:,}" for v in values])
    ax.set_ylabel("Samples")
    save(fig, "class_distribution.png")

    totals = Counter(s["num_obstacles"] for s in samples)
    failed = Counter(s["num_obstacles"] for s in samples if s["label"])
    xs = sorted(totals)
    rate = [100 * failed[n] / totals[n] for n in xs]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bar(ax, [str(n) for n in xs], rate, [f"{r:.0f}%" for r in rate], ORANGE)
    ax.set_xlabel("Number of obstacles")
    ax.set_ylabel("Infeasible samples (%)")
    save(fig, "infeasible_vs_obstacles.png")


def draw_cylinder(ax, o, radius, height):
    t = np.linspace(0, 2 * np.pi, 28)
    T, Z = np.meshgrid(t, [o["z"] - height / 2, o["z"] + height / 2])
    ax.plot_surface(o["x"] + radius * np.cos(T), o["y"] + radius * np.sin(T), Z,
                    color="grey", alpha=0.35, linewidth=0)


def scene_figure(index, sample, pred, conf):
    start, goal = arm_points(sample["start_config"]), arm_points(sample["goal_config"])
    fig = plt.figure(figsize=(7, 6.4))
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=25, azim=-55)
    for o in sample["obstacles"]:
        draw_cylinder(ax, o, sample["obstacle_radius"], sample["obstacle_height"])
    ax.plot(*start.T, "-o", color=BLUE, lw=3.5, ms=3, label="Robot at start")
    ax.plot(*goal.T, "--o", color=ORANGE, lw=2.5, ms=3, label="Robot at goal")
    ax.scatter(*goal[-1], marker="*", s=220, color="#d62728", label="Goal hand position")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_zlim(0, 1.5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    verdict = "correct" if pred == sample["label"] else "wrong"
    ax.set_title(f"Sample {index} (test) | {sample['num_obstacles']} obstacles\n"
                 f"True: {NAMES[sample['label']]} | Predicted: {NAMES[pred]} "
                 f"({verdict}, {conf:.0%})", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, f"scene_extra_label{sample['label']}.png")


def extra_scenes(dataset_path):
    """First test-split sample of classes 1, 2 and 6 (not hand-picked)."""
    data = QuotientSpaceDataset(dataset_path)
    model = QuotientTransformer(d_model=128, n_heads=8, num_layers=3, dropout=0.0)
    model.load_state_dict(torch.load(PHASE2 / "results" / "best_model_weights.pth",
                                     map_location="cpu"))
    model.eval()
    for label in (1, 2, 6):
        index = next(i for i, s in enumerate(data.data)
                     if s["split"] == "test" and s["label"] == label)
        item = data[index]
        with torch.no_grad():
            probs = torch.softmax(model(item["state"][None], item["obstacles"][None],
                                        item["padding_mask"][None]), dim=1)[0]
        pred = int(probs.argmax())
        print(f"sample {index}: true {label}, predicted {pred}, {float(probs[pred]):.3f}")
        scene_figure(index, data.data[index], pred, float(probs[pred]))
    return data.data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset.json")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    samples = extra_scenes(args.dataset)
    dataset_figures(samples)


if __name__ == "__main__":
    main()
