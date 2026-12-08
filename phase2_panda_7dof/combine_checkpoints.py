import json
import random
from pathlib import Path
from collections import Counter
import numpy as np


CHECKPOINT_DIR = Path("checkpoints_45k")
OUTPUT = Path("dataset.json")

TARGET_FEASIBLE = 10000
TARGET_PER_FAILURE_LEVEL = 5000


def load_samples():
    samples = []

    files = sorted(CHECKPOINT_DIR.glob("chunk_*.json"))

    if not files:
        raise SystemExit("No checkpoint files found.")

    print("Checkpoint files:", len(files))

    for path in files:
        with open(path, "r") as f:
            chunk = json.load(f)

        chunk_samples = chunk.get("samples", [])

        if isinstance(chunk_samples, list):
            samples.extend(chunk_samples)

    print("Raw samples:", len(samples))
    return samples


def deduplicate(samples):
    seen = set()
    unique = []

    for s in samples:
        key = (
            json.dumps(s.get("start_config"), sort_keys=True),
            json.dumps(s.get("goal_config"), sort_keys=True),
            json.dumps(s.get("obstacles"), sort_keys=True),
            str(s.get("label")),
        )

        if key not in seen:
            seen.add(key)
            unique.append(s)

    print("After deduplication:", len(unique))
    return unique


def enforce_label_targets(samples):
    targets = {
        0: TARGET_FEASIBLE,
        **{k: TARGET_PER_FAILURE_LEVEL for k in range(1, 8)},
    }

    kept = []
    counts = Counter()

    for s in samples:
        label = int(s["label"])

        if label not in targets:
            continue

        if counts[label] < targets[label]:
            kept.append(s)
            counts[label] += 1

    return kept, counts


def assign_splits(samples, seed=42):
    rng = random.Random(seed)

    groups = {}

    for i, s in enumerate(samples):
        label = int(s["label"])
        groups.setdefault(label, []).append(i)

    split = [None] * len(samples)

    for indices in groups.values():
        rng.shuffle(indices)

        n = len(indices)
        train_end = int(0.8 * n)
        val_end = int(0.9 * n)

        for i in indices[:train_end]:
            split[i] = "train"

        for i in indices[train_end:val_end]:
            split[i] = "validation"

        for i in indices[val_end:]:
            split[i] = "test"

    for sample, value in zip(samples, split):
        sample["split"] = value


def percentile(values, pct):
    return float(np.percentile(values, pct)) if values else 0.0


def calculate_statistics(samples):
    labels = Counter(int(s["label"]) for s in samples)

    stats = {
        "total_samples": len(samples),
        "target_total_samples": 45000,
        "feasible_target": TARGET_FEASIBLE,
        "infeasible_target_per_level": TARGET_PER_FAILURE_LEVEL,

        "feasible_count": labels.get(0, 0),
        "infeasible_count": sum(labels.get(k, 0) for k in range(1, 8)),

        "class_distribution": {
            str(k): {
                "count": labels.get(k, 0),
                "percentage": (
                    100.0 * labels.get(k, 0) / max(1, len(samples))
                ),
            }
            for k in range(8)
        },

        "failure_level_distribution": {
            str(k): labels.get(k, 0)
            for k in range(1, 8)
        },

        "obstacle_count_distribution": dict(
            sorted(
                Counter(
                    str(s["num_obstacles"])
                    for s in samples
                ).items(),
                key=lambda x: int(x[0]),
            )
        ),
    }

    # Joint statistics
    joint_stats = {
        "start": {},
        "goal": {},
    }

    for kind in ("start", "goal"):
        key = f"{kind}_config"

        for j in range(7):
            values = [
                float(s[key][j])
                for s in samples
                if len(s.get(key, [])) == 7
            ]

            joint_stats[kind][f"joint_{j + 1}"] = {
                "min": float(np.min(values)) if values else 0.0,
                "max": float(np.max(values)) if values else 0.0,
                "mean": float(np.mean(values)) if values else 0.0,
                "std": float(np.std(values)) if values else 0.0,
            }

    stats["joint_statistics"] = joint_stats

    # Obstacle coordinate statistics
    coords = {
        "x": [],
        "y": [],
        "z": [],
    }

    for s in samples:
        for o in s.get("obstacles", []):
            coords["x"].append(float(o["x"]))
            coords["y"].append(float(o["y"]))
            coords["z"].append(float(o["z"]))

    stats["obstacle_coordinate_statistics"] = {}

    for axis, values in coords.items():
        stats["obstacle_coordinate_statistics"][axis] = {
            "min": float(np.min(values)) if values else 0.0,
            "max": float(np.max(values)) if values else 0.0,
            "mean": float(np.mean(values)) if values else 0.0,
            "std": float(np.std(values)) if values else 0.0,
        }

    # RRT statistics
    all_levels = [
        level
        for s in samples
        for level in s.get("level_results", [])
    ]

    iteration_values = [
        int(x["iterations_used"])
        for x in all_levels
    ]

    time_values = [
        float(x["time_sec"])
        for x in all_levels
    ]

    rrt = {
        "total_level_calls": len(all_levels),
        "successful_levels": sum(
            bool(x["success"]) for x in all_levels
        ),
        "failed_levels": sum(
            not bool(x["success"]) for x in all_levels
        ),
        "average_iterations": (
            float(np.mean(iteration_values))
            if iteration_values else 0.0
        ),
        "average_time_sec": (
            float(np.mean(time_values))
            if time_values else 0.0
        ),
        "max_iterations_configured": 10000,
        "restarts_configured": 2,
        "timeout_cases_saved": 0,
        "timeout_cases_rejected": None,
        "per_level": {},
    }

    for k in range(1, 8):
        values = [
            x for x in all_levels
            if int(x["level"]) == k
        ]

        its = [
            int(x["iterations_used"])
            for x in values
        ]

        secs = [
            float(x["time_sec"])
            for x in values
        ]

        rrt["per_level"][str(k)] = {
            "calls": len(values),
            "successes": sum(bool(x["success"]) for x in values),
            "failures": sum(not bool(x["success"]) for x in values),
            "average_iterations": (
                float(np.mean(its)) if its else 0.0
            ),
            "median_iterations": (
                float(np.median(its)) if its else 0.0
            ),
            "p95_iterations": percentile(its, 95),
            "average_time_sec": (
                float(np.mean(secs)) if secs else 0.0
            ),
            "median_time_sec": (
                float(np.median(secs)) if secs else 0.0
            ),
            "p95_time_sec": percentile(secs, 95),
        }

    stats["rrt_statistics"] = rrt

    # Splits
    split_counts = Counter(
        s.get("split")
        for s in samples
    )

    stats["split_statistics"] = {
        split: {
            "count": split_counts.get(split, 0),
            "percentage": (
                100.0
                * split_counts.get(split, 0)
                / max(1, len(samples))
            ),
        }
        for split in ("train", "validation", "test")
    }

    return stats


def main():
    samples = load_samples()

    samples = deduplicate(samples)

    samples, counts = enforce_label_targets(samples)

    print("\nFINAL COUNTS:")
    for k in range(8):
        print(f"  label {k}: {counts.get(k, 0)}")

    # Renumber IDs
    samples.sort(key=lambda x: int(x.get("id", 0)))

    for i, sample in enumerate(samples):
        sample["id"] = i

    # Create stratified splits
    assign_splits(samples, seed=42)

    statistics = calculate_statistics(samples)

    metadata = {
        "dataset_version": "panda_7dof_3d_v4_checkpoint_merge",
        "robot": "Franka Emika Panda",
        "robot_id": "panda",
        "dof": 7,
        "arm_joint_names": [
            "panda_joint1",
            "panda_joint2",
            "panda_joint3",
            "panda_joint4",
            "panda_joint5",
            "panda_joint6",
            "panda_joint7",
        ],
        "hand_gripper_included": False,
        "collision_links": [
            "panda_link1",
            "panda_link2",
            "panda_link3",
            "panda_link4",
            "panda_link5",
            "panda_link6",
            "panda_link7",
        ],
        "targets": {
            "feasible_label_0": TARGET_FEASIBLE,
            "infeasible_each_level_1_to_7":
                TARGET_PER_FAILURE_LEVEL,
            "total": 45000,
        },
        "obstacles": {
            "type": "cylinder",
            "count_range": [8, 20],
            "radius_m": 0.10,
            "height_m": 0.45,
            "same_radius_for_all": True,
            "same_height_for_all": True,
            "workspace_xy_radius_m": 1.0,
            "z_range_m": [0.10, 1.20],
        },
        "rrt": {
            "restarts": 2,
            "max_iterations_per_restart_per_level": 10000,
            "timeout_sec_per_attempt": 60.0,
            "timeout_policy": "reject_sample",
            "step_size": 0.15,
            "edge_resolution": 0.05,
            "goal_bias": 0.10,
        },
        "labels": {
            "0": "feasible through all 7 levels",
            "1": "first RRT failure at level 1",
            "2": "first RRT failure at level 2",
            "3": "first RRT failure at level 3",
            "4": "first RRT failure at level 4",
            "5": "first RRT failure at level 5",
            "6": "first RRT failure at level 6",
            "7": "first RRT failure at level 7",
        },
        "generation": {
            "checkpoint_dir": str(CHECKPOINT_DIR),
            "resume_enabled": True,
            "source": "checkpoint_merge",
        },
    }

    payload = {
        "metadata": metadata,
        "statistics": statistics,
        "samples": samples,
    }

    with open(OUTPUT, "w") as f:
        json.dump(payload, f, indent=2)

    print("\nDONE")
    print("Output:", OUTPUT.resolve())
    print("Total samples:", len(samples))


if __name__ == "__main__":
    main()
