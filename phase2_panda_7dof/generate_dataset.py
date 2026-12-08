#!/usr/bin/env python3
"""
Panda-only 7-DOF 3D quotient-space dataset generator.

Targets:
  - 10,000 feasible samples (label 0)
  - 5,000 samples for each first-failure level 1..7
  - 45,000 final samples total
  - 2 RRT restarts
  - 10,000 iterations maximum per restart/level
  - timeout candidates are rejected, never stored as infeasible
  - 8..20 cylinders, fixed radius and height
  - checkpoint chunks allow safe resume after a killed job

The generator keeps complete accepted samples in checkpoint JSON chunks.
Candidates that belong to an already-full class are discarded and a new
random scenario is generated.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

try:
    import pybullet as p
    import pybullet_data
except ImportError:
    raise SystemExit("ERROR: install pybullet with: pip install pybullet")


DOF = 7
RRT_STEP_SIZE = 0.15
EDGE_RESOLUTION = 0.05
GOAL_BIAS = 0.10
MIN_START_GOAL_DISTANCE = 1.0

DEFAULT_MAX_ITERATIONS = 10_000
DEFAULT_RESTARTS = 2
DEFAULT_TIMEOUT_SEC = 60.0

DEFAULT_MIN_OBSTACLES = 8
DEFAULT_MAX_OBSTACLES = 20
DEFAULT_OBSTACLE_RADIUS = 0.10
DEFAULT_OBSTACLE_HEIGHT = 0.45
DEFAULT_WORKSPACE_XY_RADIUS = 1.00
DEFAULT_WORKSPACE_Z_RANGE = (0.10, 1.20)
OBSTACLE_SEPARATION_FACTOR = 2.2

TARGET_FEASIBLE = 10_000
TARGET_PER_FAILURE_LEVEL = 5_000

ROBOT_SPECS = {
    "panda": {
        "default_urdf": "franka_panda/panda.urdf",
        "joint_names": [f"panda_joint{i}" for i in range(1, 8)],
        "link_names": [f"panda_link{i}" for i in range(1, 8)],
    }
}


# ---------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------

def load_robot(name, urdf_path):
    spec = ROBOT_SPECS[name]

    if not os.path.exists(urdf_path) and not urdf_path.startswith("franka_"):
        raise FileNotFoundError(f"{name} URDF not found: {urdf_path}")

    rid = p.loadURDF(urdf_path, useFixedBase=True)

    joints_by_name = {}
    links_by_name = {}

    for j in range(p.getNumJoints(rid)):
        info = p.getJointInfo(rid, j)
        joints_by_name[info[1].decode()] = j
        links_by_name[info[12].decode()] = j

    missing_j = [x for x in spec["joint_names"] if x not in joints_by_name]
    missing_l = [x for x in spec["link_names"] if x not in links_by_name]

    if missing_j or missing_l:
        p.removeBody(rid)
        raise RuntimeError(f"{name}: missing joints={missing_j}, links={missing_l}")

    arm_joints = [joints_by_name[x] for x in spec["joint_names"]]
    arm_links = [links_by_name[x] for x in spec["link_names"]]

    if any(p.getJointInfo(rid, j)[2] != p.JOINT_REVOLUTE for j in arm_joints):
        p.removeBody(rid)
        raise RuntimeError("Panda arm joints must all be revolute.")

    limits = []
    for j in arm_joints:
        info = p.getJointInfo(rid, j)
        lo, hi = float(info[8]), float(info[9])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            p.removeBody(rid)
            raise RuntimeError(f"Invalid joint limits for {info[1].decode()}: {lo}, {hi}")
        limits.append((lo, hi))

    return rid, arm_joints, arm_links, limits


def set_config(rid, joints, q):
    for j, a in zip(joints, q):
        p.resetJointState(rid, j, float(a))


def random_config(limits, rng):
    return [rng.uniform(lo, hi) for lo, hi in limits]


# ---------------------------------------------------------------------------
# Cylinders
# ---------------------------------------------------------------------------

def clear_obstacles(ids):
    for oid in ids:
        try:
            p.removeBody(oid)
        except Exception:
            pass


def spawn_obstacles(n, rng, radius, height, workspace_xy_radius, z_range):
    separation = OBSTACLE_SEPARATION_FACTOR * radius
    obstacles = []
    ids = []

    try:
        attempts = 0

        while len(obstacles) < n:
            attempts += 1
            if attempts > 20_000:
                raise RuntimeError(
                    f"Could not place {n} cylinders; reduce obstacle count/radius "
                    f"or increase workspace radius."
                )

            rr = math.sqrt(rng.uniform(0.0, workspace_xy_radius ** 2))
            theta = rng.uniform(0.0, 2.0 * math.pi)

            x = rr * math.cos(theta)
            y = rr * math.sin(theta)
            z = rng.uniform(*z_range)

            if any(
                math.hypot(x - o["x"], y - o["y"]) < separation
                for o in obstacles
            ):
                continue

            col = p.createCollisionShape(
                p.GEOM_CYLINDER, radius=radius, height=height
            )
            vis = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=radius,
                length=height,
                rgbaColor=[0.85, 0.2, 0.2, 0.65],
            )
            oid = p.createMultiBody(0, col, vis, [x, y, z])

            obstacles.append({"x": x, "y": y, "z": z})
            ids.append(oid)

        return obstacles, ids

    except Exception:
        clear_obstacles(ids)
        raise


# ---------------------------------------------------------------------------
# Collision checking
# ---------------------------------------------------------------------------

def collision_info(rid, active_links, obstacle_ids):
    p.performCollisionDetection()
    hits = []

    for obstacle_index, oid in enumerate(obstacle_ids):
        for link in active_links:
            if p.getContactPoints(rid, oid, linkIndexA=link):
                hits.append({
                    "link_index": int(link),
                    "obstacle_index": int(obstacle_index),
                })

    return hits


def interpolate(a, b, t):
    return [x + t * (y - x) for x, y in zip(a, b)]


def edge_free(rid, joints, links, obstacle_ids, a, b, deadline):
    distance = float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
    steps = max(1, int(math.ceil(distance / EDGE_RESOLUTION)))

    for i in range(steps + 1):
        if time.perf_counter() >= deadline:
            return False, None, "timeout"

        q = interpolate(a, b, i / steps)
        set_config(rid, joints, q)

        hits = collision_info(rid, links, obstacle_ids)
        if hits:
            return False, {"config": q, "collisions": hits}, "collision"

    return True, None, None


# ---------------------------------------------------------------------------
# RRT
# ---------------------------------------------------------------------------

def rrt_attempt(
    rid,
    joints,
    links,
    limits,
    obstacle_ids,
    start,
    goal,
    max_iterations,
    timeout_sec,
    rng,
):
    t0 = time.perf_counter()
    deadline = t0 + timeout_sec

    set_config(rid, joints, start)
    hits = collision_info(rid, links, obstacle_ids)
    if hits:
        return False, 0, time.perf_counter() - t0, "start_collision", {
            "config": start,
            "collisions": hits,
        }

    set_config(rid, joints, goal)
    hits = collision_info(rid, links, obstacle_ids)
    if hits:
        return False, 0, time.perf_counter() - t0, "goal_collision", {
            "config": goal,
            "collisions": hits,
        }

    tree = [list(start)]
    last_block = None

    for iteration in range(1, max_iterations + 1):
        if time.perf_counter() >= deadline:
            return False, iteration - 1, time.perf_counter() - t0, "timeout", last_block

        qrand = goal if rng.random() < GOAL_BIAS else random_config(limits, rng)

        nearest = min(
            tree,
            key=lambda q: np.linalg.norm(np.asarray(q) - np.asarray(qrand)),
        )

        distance = np.linalg.norm(np.asarray(qrand) - np.asarray(nearest))
        if distance < 1e-12:
            continue

        qnew = interpolate(
            nearest,
            qrand,
            min(1.0, RRT_STEP_SIZE / distance),
        )

        free, info, reason = edge_free(
            rid,
            joints,
            links,
            obstacle_ids,
            nearest,
            qnew,
            deadline,
        )

        if not free:
            if reason == "timeout":
                return False, iteration, time.perf_counter() - t0, "timeout", info
            last_block = info or last_block
            continue

        tree.append(qnew)

        if np.linalg.norm(np.asarray(qnew) - np.asarray(goal)) <= RRT_STEP_SIZE:
            free, info, reason = edge_free(
                rid,
                joints,
                links,
                obstacle_ids,
                qnew,
                goal,
                deadline,
            )

            if free:
                return True, iteration, time.perf_counter() - t0, "success", None

            if reason == "timeout":
                return False, iteration, time.perf_counter() - t0, "timeout", info

            last_block = info or last_block

    return (
        False,
        max_iterations,
        time.perf_counter() - t0,
        "exhausted_iterations",
        last_block,
    )


def plan_level(
    rid,
    arm_joints,
    arm_links,
    limits,
    obstacle_ids,
    start,
    goal,
    level,
    max_iterations,
    restarts,
    timeout_sec,
    rng,
):
    joints = arm_joints[:level]
    links = arm_links[:level]
    level_limits = limits[:level]

    level_start = start[:level]
    level_goal = goal[:level]

    attempt_results = []
    total_iterations = 0
    total_time = 0.0
    last_failure = None

    for attempt in range(1, restarts + 1):
        ok, iterations, elapsed, reason, failure = rrt_attempt(
            rid,
            joints,
            links,
            level_limits,
            obstacle_ids,
            level_start,
            level_goal,
            max_iterations,
            timeout_sec,
            rng,
        )

        attempt_results.append({
            "attempt": attempt,
            "success": bool(ok),
            "iterations": int(iterations),
            "time_sec": round(elapsed, 6),
            "reason": reason,
        })

        total_iterations += iterations
        total_time += elapsed

        if failure is not None:
            last_failure = failure

        # A successful restart makes the level successful.
        if ok:
            return {
                "level": level,
                "success": True,
                "iterations_used": total_iterations,
                "time_sec": round(total_time, 6),
                "attempts_used": attempt,
                "reason": "success",
                "attempt_results": attempt_results,
                "start_subconfig": level_start,
                "goal_subconfig": level_goal,
                "failure_config": None,
                "failure_collisions": [],
            }

        # Timeout is a candidate-level rejection condition.
        if reason == "timeout":
            return {
                "level": level,
                "success": False,
                "iterations_used": total_iterations,
                "time_sec": round(total_time, 6),
                "attempts_used": attempt,
                "reason": "timeout",
                "attempt_results": attempt_results,
                "start_subconfig": level_start,
                "goal_subconfig": level_goal,
                "failure_config": None,
                "failure_collisions": [],
            }

    return {
        "level": level,
        "success": False,
        "iterations_used": total_iterations,
        "time_sec": round(total_time, 6),
        "attempts_used": restarts,
        "reason": "failure",
        "attempt_results": attempt_results,
        "start_subconfig": level_start,
        "goal_subconfig": level_goal,
        "failure_config": last_failure["config"] if last_failure else level_start,
        "failure_collisions": last_failure["collisions"] if last_failure else [],
    }


def full_config(subconfig, level):
    q = [0.0] * DOF
    q[:level] = subconfig
    return q


def quotient_label(
    rid,
    joints,
    links,
    limits,
    obstacle_ids,
    start,
    goal,
    max_iterations,
    restarts,
    timeout_sec,
    rng,
):
    levels = []

    for level in range(1, DOF + 1):
        result = plan_level(
            rid,
            joints,
            links,
            limits,
            obstacle_ids,
            start,
            goal,
            level,
            max_iterations,
            restarts,
            timeout_sec,
            rng,
        )

        result["visual_start_config"] = full_config(
            result["start_subconfig"], level
        )
        result["visual_goal_config"] = full_config(
            result["goal_subconfig"], level
        )
        result["visual_failure_config"] = (
            full_config(result["failure_config"], level)
            if result["failure_config"] is not None
            else None
        )

        levels.append(result)

        if result["reason"] == "timeout":
            return None, levels, "timeout"

        if not result["success"]:
            return level, levels, "valid"

    return 0, levels, "valid"


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def generate_candidates(
    robot_name,
    urdf_path,
    worker_id,
    batch_size,
    seed,
    max_iterations,
    restarts,
    timeout_sec,
    min_obstacles,
    max_obstacles,
    obstacle_radius,
    obstacle_height,
    workspace_radius,
    z_range,
    candidate_offset,
):
    """
    Generate independent candidate scenarios.

    Candidates are not quota-filtered here. The parent process owns the global
    quotas, so if a class is already full the candidate is simply discarded.
    Timeout candidates are marked separately and are never saved.
    """
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, 0)

    rid, joints, links, limits = load_robot(robot_name, urdf_path)

    rng = random.Random(
        seed + worker_id * 1_000_003 + candidate_offset * 9_176
    )

    candidates = []
    invalid = 0
    timeouts = 0

    try:
        for local_index in range(batch_size):
            obstacle_ids = []

            try:
                obstacle_count = rng.randint(min_obstacles, max_obstacles)

                obstacles, obstacle_ids = spawn_obstacles(
                    obstacle_count,
                    rng,
                    obstacle_radius,
                    obstacle_height,
                    workspace_radius,
                    z_range,
                )

                valid_start_goal = False

                for _ in range(100):
                    start = random_config(limits, rng)
                    goal = random_config(limits, rng)

                    if np.linalg.norm(
                        np.asarray(start) - np.asarray(goal)
                    ) < MIN_START_GOAL_DISTANCE:
                        continue

                    set_config(rid, joints, start)
                    if collision_info(rid, links, obstacle_ids):
                        continue

                    set_config(rid, joints, goal)
                    if collision_info(rid, links, obstacle_ids):
                        continue

                    valid_start_goal = True
                    break

                if not valid_start_goal:
                    invalid += 1
                    continue

                label, levels, status = quotient_label(
                    rid,
                    joints,
                    links,
                    limits,
                    obstacle_ids,
                    start,
                    goal,
                    max_iterations,
                    restarts,
                    timeout_sec,
                    rng,
                )

                if status == "timeout":
                    timeouts += 1
                    continue

                candidates.append({
                    "candidate_seed": rng.randrange(0, 2**63 - 1),
                    "robot_id": "panda",
                    "dof": 7,
                    "start_config": start,
                    "goal_config": goal,
                    "num_obstacles": obstacle_count,
                    "obstacle_radius": obstacle_radius,
                    "obstacle_height": obstacle_height,
                    "obstacles": obstacles,
                    "first_failure_dof": label if label != 0 else None,
                    "label": label,
                    "feasibility": "feasible" if label == 0 else "infeasible",
                    "level_results": levels,
                })

            except Exception:
                invalid += 1

            finally:
                clear_obstacles(obstacle_ids)

    finally:
        try:
            p.removeBody(rid)
        except Exception:
            pass
        p.disconnect()

    return candidates, invalid, timeouts


# ---------------------------------------------------------------------------
# Checkpoint handling
# ---------------------------------------------------------------------------

def atomic_json_write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")

    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)

    os.replace(tmp, path)


def load_checkpoint_samples(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    samples = []

    for path in sorted(checkpoint_dir.glob("chunk_*.json")):
        try:
            with open(path, "r") as f:
                chunk = json.load(f)

            chunk_samples = chunk.get("samples", [])
            if isinstance(chunk_samples, list):
                samples.extend(chunk_samples)

        except Exception as exc:
            print(f"WARNING: skipping unreadable checkpoint {path}: {exc}")

    return samples


def save_checkpoint(
    checkpoint_dir,
    chunk_number,
    new_samples,
    counts,
    rejected,
):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    path = checkpoint_dir / f"chunk_{chunk_number:06d}.json"

    payload = {
        "checkpoint_version": 1,
        "chunk_number": chunk_number,
        "created_unix": time.time(),
        "samples": new_samples,
        "counts_after_chunk": dict(counts),
        "rejected_after_chunk": dict(rejected),
    }

    atomic_json_write(path, payload)
    return path


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def percentile(values, pct):
    return float(np.percentile(values, pct)) if values else 0.0


def calculate_statistics(samples, rejected, generation_time):
    labels = Counter(int(s["label"]) for s in samples)

    stats = {
        "total_samples": len(samples),
        "target_total_samples": 45_000,
        "feasible_target": TARGET_FEASIBLE,
        "infeasible_target_per_level": TARGET_PER_FAILURE_LEVEL,
        "feasible_count": labels.get(0, 0),
        "infeasible_count": sum(labels.get(k, 0) for k in range(1, 8)),
        "class_distribution": {},
        "failure_level_distribution": {},
        "obstacle_count_distribution": dict(
            sorted(
                Counter(str(s["num_obstacles"]) for s in samples).items(),
                key=lambda x: int(x[0]),
            )
        ),
        "rejected_candidates": dict(rejected),
        "generation_time_sec": round(generation_time, 3),
        "average_generation_time_per_sample_sec": (
            generation_time / len(samples) if samples else 0.0
        ),
    }

    for k in range(8):
        count = labels.get(k, 0)
        stats["class_distribution"][str(k)] = {
            "count": count,
            "percentage": 100.0 * count / max(1, len(samples)),
        }

    stats["failure_level_distribution"] = {
        str(k): labels.get(k, 0) for k in range(1, 8)
    }

    # Joint statistics.
    joint_stats = {"start": {}, "goal": {}}

    for kind in ("start", "goal"):
        key = f"{kind}_config"

        for j in range(DOF):
            values = [float(s[key][j]) for s in samples]

            joint_stats[kind][f"joint_{j + 1}"] = {
                "min": float(np.min(values)) if values else 0.0,
                "max": float(np.max(values)) if values else 0.0,
                "mean": float(np.mean(values)) if values else 0.0,
                "std": float(np.std(values)) if values else 0.0,
            }

    stats["joint_statistics"] = joint_stats

    # Obstacle coordinate statistics.
    coordinates = {"x": [], "y": [], "z": []}

    for sample in samples:
        for obstacle in sample["obstacles"]:
            coordinates["x"].append(float(obstacle["x"]))
            coordinates["y"].append(float(obstacle["y"]))
            coordinates["z"].append(float(obstacle["z"]))

    stats["obstacle_coordinate_statistics"] = {}

    for axis, values in coordinates.items():
        stats["obstacle_coordinate_statistics"][axis] = {
            "min": float(np.min(values)) if values else 0.0,
            "max": float(np.max(values)) if values else 0.0,
            "mean": float(np.mean(values)) if values else 0.0,
            "std": float(np.std(values)) if values else 0.0,
        }

    # RRT statistics.
    all_levels = [
        level
        for sample in samples
        for level in sample["level_results"]
    ]

    iteration_values = [int(x["iterations_used"]) for x in all_levels]
    time_values = [float(x["time_sec"]) for x in all_levels]

    stats["rrt_statistics"] = {
        "total_level_calls": len(all_levels),
        "successful_levels": sum(x["success"] for x in all_levels),
        "failed_levels": sum(not x["success"] for x in all_levels),
        "average_iterations": (
            float(np.mean(iteration_values)) if iteration_values else 0.0
        ),
        "average_time_sec": (
            float(np.mean(time_values)) if time_values else 0.0
        ),
        "max_iterations_configured": DEFAULT_MAX_ITERATIONS,
        "restarts_configured": DEFAULT_RESTARTS,
        "timeout_cases_saved": 0,
        "timeout_cases_rejected": rejected.get("timeout", 0),
        "per_level": {},
    }

    for k in range(1, 8):
        values = [
            x for x in all_levels
            if int(x["level"]) == k
        ]

        its = [int(x["iterations_used"]) for x in values]
        secs = [float(x["time_sec"]) for x in values]

        stats["rrt_statistics"]["per_level"][str(k)] = {
            "calls": len(values),
            "successes": sum(x["success"] for x in values),
            "failures": sum(not x["success"] for x in values),
            "average_iterations": float(np.mean(its)) if its else 0.0,
            "median_iterations": float(np.median(its)) if its else 0.0,
            "p95_iterations": percentile(its, 95),
            "average_time_sec": float(np.mean(secs)) if secs else 0.0,
            "median_time_sec": float(np.median(secs)) if secs else 0.0,
            "p95_time_sec": percentile(secs, 95),
        }

    # Splits.
    split_counts = Counter(s.get("split") for s in samples)
    stats["split_statistics"] = {
        split: {
            "count": split_counts.get(split, 0),
            "percentage": 100.0 * split_counts.get(split, 0) / max(1, len(samples)),
        }
        for split in ("train", "validation", "test")
    }

    return stats


def assign_stratified_splits(samples, seed):
    rng = random.Random(seed)

    groups = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[int(sample["label"])].append(i)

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


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

def progress_loop(stop_event, state, lock, start_time):
    while not stop_event.is_set():
        with lock:
            accepted = state["accepted"]
            targets = state["targets"].copy()
            rejected = state["rejected"].copy()

        elapsed = time.perf_counter() - start_time
        rate = accepted / elapsed if elapsed > 0 else 0.0
        remaining = max(0, sum(targets.values()) - accepted)
        eta = remaining / rate if rate > 0 else 0.0

        width = 30
        fraction = accepted / 45_000
        filled = min(width, int(width * fraction))
        bar = "#" * filled + "-" * (width - filled)

        level_text = " ".join(
            f"{k}:{state['counts'].get(k, 0)}"
            for k in range(8)
        )

        sys.stdout.write(
            f"\r[{bar}] {accepted:,}/45,000 "
            f"rate={rate:.2f}/s ETA={eta/3600:.2f}h "
            f"labels[{level_text}] "
            f"timeout={rejected.get('timeout', 0):,}"
        )
        sys.stdout.flush()

        time.sleep(2)

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--panda-urdf", default="franka_panda/panda.urdf")
    parser.add_argument("--workers", type=int, default=10)

    parser.add_argument("--max-iterations", type=int, default=10_000)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)

    parser.add_argument("--min-obstacles", type=int, default=DEFAULT_MIN_OBSTACLES)
    parser.add_argument("--max-obstacles", type=int, default=DEFAULT_MAX_OBSTACLES)
    parser.add_argument("--obstacle-radius", type=float, default=DEFAULT_OBSTACLE_RADIUS)
    parser.add_argument("--obstacle-height", type=float, default=DEFAULT_OBSTACLE_HEIGHT)
    parser.add_argument("--workspace-radius", type=float, default=DEFAULT_WORKSPACE_XY_RADIUS)

    parser.add_argument("--output", default="dataset.json")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--checkpoint-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing checkpoints and start a new dataset.",
    )

    args = parser.parse_args()

    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")

    if args.restarts != 2:
        raise SystemExit("This final dataset specification requires exactly 2 RRT restarts.")

    if args.max_iterations != 10_000:
        raise SystemExit("This final dataset specification requires exactly 10,000 RRT iterations.")

    if args.min_obstacles < 1 or args.max_obstacles < args.min_obstacles:
        raise SystemExit("Invalid obstacle count range.")

    if args.obstacle_radius <= 0 or args.obstacle_height <= 0:
        raise SystemExit("Obstacle radius and height must be positive.")

    workers = min(args.workers, 10)

    checkpoint_dir = Path(args.checkpoint_dir)

    if args.fresh and checkpoint_dir.exists():
        for path in checkpoint_dir.glob("chunk_*.json"):
            path.unlink()

    print("Validating Panda URDF, joints, and collision links...")

    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    rid, joints, links, limits = load_robot("panda", args.panda_urdf)

    print(f"  Panda URDF: {args.panda_urdf}")
    print(f"  Arm joints: {ROBOT_SPECS['panda']['joint_names']}")
    print(f"  Collision links: {ROBOT_SPECS['panda']['link_names']}")
    print("  Hand/gripper: excluded")
    print("Validation passed.\n")

    p.removeBody(rid)
    p.disconnect()

    samples = load_checkpoint_samples(checkpoint_dir)

    # De-duplicate checkpoint contents if a manual copy/restart left duplicates.
    seen_ids = set()
    unique_samples = []

    for sample in samples:
        sid = (
            json.dumps(sample.get("start_config"), sort_keys=True)
            + json.dumps(sample.get("goal_config"), sort_keys=True)
            + json.dumps(sample.get("obstacles"), sort_keys=True)
            + str(sample.get("label"))
        )

        if sid not in seen_ids:
            seen_ids.add(sid)
            unique_samples.append(sample)

    samples = unique_samples

    counts = Counter(int(s["label"]) for s in samples)

    # A checkpoint can only contain valid final classes.
    samples = [
        s for s in samples
        if str(s.get("robot_id", "")).lower().startswith("panda")
        and int(s.get("label", -1)) in range(8)
    ]

    counts = Counter(int(s["label"]) for s in samples)

    targets = {
        0: TARGET_FEASIBLE,
        **{k: TARGET_PER_FAILURE_LEVEL for k in range(1, 8)},
    }

    # If a manually supplied checkpoint already exceeded a target, trim it
    # before continuing. Normally this never occurs because the parent process
    # enforces quotas before writing checkpoints.
    trimmed = []
    used = Counter()

    for sample in samples:
        label = int(sample["label"])
        if used[label] < targets[label]:
            trimmed.append(sample)
            used[label] += 1

    samples = trimmed
    counts = Counter(int(s["label"]) for s in samples)

    rejected = Counter()

    state = {
        "accepted": len(samples),
        "counts": dict(counts),
        "targets": targets,
        "rejected": rejected,
    }

    print(
        f"Checkpoint resume: {len(samples):,} accepted samples found."
    )
    print(
        "Current targets: "
        f"feasible={TARGET_FEASIBLE:,}, "
        f"each failure level={TARGET_PER_FAILURE_LEVEL:,}, "
        f"total=45,000."
    )

    if len(samples) >= 45_000:
        print("All targets already reached; rebuilding final dataset.json.")
    else:
        print(
            f"Starting generation with {workers} worker processes "
            f"(requested={args.workers})."
        )
        print(
            f"RRT: 2 restarts x 10,000 iterations maximum; "
            f"timeout={args.timeout_sec:.1f}s per attempt."
        )
        print(
            f"Cylinders: 8-20, fixed radius={args.obstacle_radius:.3f}m, "
            f"fixed height={args.obstacle_height:.3f}m."
        )
        print("Timeout candidates are rejected and never saved.\n")

    manager = mp.Manager()
    progress_queue = manager.Queue()

    start_time = time.perf_counter()
    stop_progress = threading.Event()
    lock = threading.Lock()

    progress_state = {
        "accepted": len(samples),
        "counts": dict(counts),
        "targets": targets,
        "rejected": rejected,
    }

    progress_thread = threading.Thread(
        target=progress_loop,
        args=(stop_progress, progress_state, lock, start_time),
        daemon=True,
    )
    progress_thread.start()

    chunk_number = (
        len(list(checkpoint_dir.glob("chunk_*.json"))) + 1
    )

    candidate_counter = 0

    while any(counts[k] < targets[k] for k in range(8)):
        remaining = sum(
            max(0, targets[k] - counts[k])
            for k in range(8)
        )

        # Oversample candidates because many will belong to already-full classes
        # or may be rejected by timeout/invalid-start-goal conditions.
        batch_size = max(50, min(500, remaining * 2))
        batch_workers = min(workers, max(1, math.ceil(batch_size / 50)))

        tasks = []

        for worker_id in range(batch_workers):
            local_size = batch_size // batch_workers
            if worker_id < batch_size % batch_workers:
                local_size += 1

            if local_size <= 0:
                continue

            tasks.append((
                "panda",
                args.panda_urdf,
                worker_id,
                local_size,
                args.seed,
                args.max_iterations,
                args.restarts,
                args.timeout_sec,
                args.min_obstacles,
                args.max_obstacles,
                args.obstacle_radius,
                args.obstacle_height,
                args.workspace_radius,
                DEFAULT_WORKSPACE_Z_RANGE,
                candidate_counter,
            ))

        candidate_counter += batch_size

        batch_accepted = []

        with ProcessPoolExecutor(max_workers=batch_workers) as executor:
            futures = [
                executor.submit(generate_candidates, *task)
                for task in tasks
            ]

            for future in as_completed(futures):
                candidates, invalid, timeouts = future.result()

                rejected["invalid"] += invalid
                rejected["timeout"] += timeouts

                for candidate in candidates:
                    label = int(candidate["label"])

                    if counts[label] >= targets[label]:
                        rejected[f"quota_full_label_{label}"] += 1
                        continue

                    # Only accept candidates whose class still needs samples.
                    counts[label] += 1
                    candidate["id"] = len(samples) + len(batch_accepted)
                    batch_accepted.append(candidate)

                    if all(counts[k] >= targets[k] for k in range(8)):
                        break

                if all(counts[k] >= targets[k] for k in range(8)):
                    break

        if batch_accepted:
            samples.extend(batch_accepted)

            save_checkpoint(
                checkpoint_dir,
                chunk_number,
                batch_accepted,
                counts,
                rejected,
            )
            chunk_number += 1

        with lock:
            progress_state["accepted"] = len(samples)
            progress_state["counts"] = dict(counts)
            progress_state["rejected"] = dict(rejected)

        # If workers produced no usable candidates, try another batch rather
        # than terminating a long cluster job.
        if not batch_accepted:
            print(
                "\nNo accepted candidates in the last batch; "
                "generating another random scenario batch..."
            )

    stop_progress.set()
    progress_thread.join(timeout=3)

    elapsed = time.perf_counter() - start_time

    samples.sort(key=lambda x: int(x["id"]))

    # IDs are made contiguous after sorting.
    for i, sample in enumerate(samples):
        sample["id"] = i

    assign_stratified_splits(samples, args.seed)

    stats = calculate_statistics(samples, rejected, elapsed)

    metadata = {
        "dataset_version": "panda_7dof_3d_v4",
        "robot": "Franka Emika Panda",
        "robot_id": "panda",
        "dof": 7,
        "arm_joint_names": ROBOT_SPECS["panda"]["joint_names"],
        "hand_gripper_included": False,
        "collision_links": ROBOT_SPECS["panda"]["link_names"],
        "targets": {
            "feasible_label_0": TARGET_FEASIBLE,
            "infeasible_each_level_1_to_7": TARGET_PER_FAILURE_LEVEL,
            "total": 45_000,
        },
        "obstacles": {
            "type": "cylinder",
            "count_range": [args.min_obstacles, args.max_obstacles],
            "radius_m": args.obstacle_radius,
            "height_m": args.obstacle_height,
            "same_radius_for_all": True,
            "same_height_for_all": True,
            "workspace_xy_radius_m": args.workspace_radius,
            "z_range_m": list(DEFAULT_WORKSPACE_Z_RANGE),
        },
        "rrt": {
            "restarts": 2,
            "max_iterations_per_restart_per_level": 10_000,
            "timeout_sec_per_attempt": args.timeout_sec,
            "timeout_policy": "reject_sample",
            "step_size": RRT_STEP_SIZE,
            "edge_resolution": EDGE_RESOLUTION,
            "goal_bias": GOAL_BIAS,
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
            "seed": args.seed,
            "workers": workers,
            "checkpoint_dir": str(checkpoint_dir),
            "checkpoint_size": args.checkpoint_size,
            "resume_enabled": True,
        },
    }

    final_payload = {
        "metadata": metadata,
        "statistics": stats,
        "samples": samples,
    }

    # Final dataset is also written atomically.
    atomic_json_write(args.output, final_payload)

    print("\nGeneration complete.")
    print(f"Final dataset: {args.output}")
    print(f"Total samples: {len(samples):,}")
    print(f"Feasible: {counts[0]:,}")
    print(
        "Infeasible levels: "
        + ", ".join(f"{k}={counts[k]:,}" for k in range(1, 8))
    )
    print(f"Timeout candidates rejected: {rejected.get('timeout', 0):,}")
    print(f"Invalid candidates rejected: {rejected.get('invalid', 0):,}")
    print(f"Checkpoint chunks: {chunk_number - 1:,}")
    print(f"Generation time: {elapsed / 3600:.2f} hours")
    print(f"Saved: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
