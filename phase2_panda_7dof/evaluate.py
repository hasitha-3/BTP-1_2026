"""
evaluate.py
===========
Comprehensive evaluation of the trained Quotient-Space Transformer on the
held-out TEST split (Panda, 7-DOF, 8 classes). All terminal output is
simultaneously written to evaluation_report.txt via the same Logger
approach used in training.py.

Produces
--------
  evaluation_report.txt           - full text report (also printed live)
  confusion_matrix.png            - absolute counts, 8x8
  confusion_matrix_normalised.png - row-normalised, 8x8
  roc_curves.png                  - one-vs-rest ROC, 8 classes
  calibration.png                 - reliability diagrams, 8 classes
  confidence_hist.png             - correct vs. wrong prediction confidence
  obstacle_count_accuracy.png     - accuracy vs. num_obstacles (8-20)

Usage
-----
    python evaluate.py
    python evaluate.py --dataset dataset.json --weights best_model_weights.pth
"""

import argparse
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_curve, auc,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from model import QuotientTransformer, QuotientSpaceDataset, NUM_CLASSES

CLASS_NAMES = ["Feasible"] + [f"DOF{k} fail" for k in range(1, 8)]
MIN_RELIABLE_SUPPORT = 50   # below this, flag the class's metrics as noisy


class Logger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def load_model(weights_path, device, d_model, n_heads, num_layers):
    model = QuotientTransformer(d_model=d_model, n_heads=n_heads,
                                num_layers=num_layers, dropout=0.0).to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded weights from: {weights_path}")
    return model


def run_inference(model, loader, device):
    all_targets, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            state = batch["state"].to(device)
            obstacles = batch["obstacles"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            target = batch["target"].to(device)

            logits = model(state, obstacles, padding_mask)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            all_targets.extend(target.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.append(probs.cpu().numpy())

    return np.array(all_targets), np.array(all_preds), np.vstack(all_probs)


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(cm_arr, title, filename, normalise=False):
    fig, ax = plt.subplots(figsize=(9, 8))
    data = cm_arr.astype(float)
    if normalise:
        with np.errstate(divide="ignore", invalid="ignore"):
            row_sums = data.sum(axis=1, keepdims=True)
            data = np.divide(data, row_sums, out=np.zeros_like(data), where=row_sums != 0)

    im = ax.imshow(data, interpolation="nearest", cmap="Blues",
                   vmin=0, vmax=(1.0 if normalise else None))
    plt.colorbar(im, ax=ax)

    tick_marks = np.arange(NUM_CLASSES)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)

    thresh = data.max() / 2.0 if data.max() > 0 else 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = data[i, j]
            txt = f"{val:.2f}" if normalise else f"{int(val)}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if val > thresh else "black", fontsize=8)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()
    print(f"Saved: {filename}")


def plot_roc_curves(targets, probs, filename):
    y_bin = label_binarize(targets, classes=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(9, 7))
    colours = plt.cm.tab10(np.linspace(0, 1, NUM_CLASSES))
    for i, (name, col) in enumerate(zip(CLASS_NAMES, colours)):
        if y_bin[:, i].sum() == 0:
            continue  # class absent from this split, skip
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{name}  (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()
    print(f"Saved: {filename}")


def plot_calibration(targets, probs, filename, n_bins=10):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    y_bin = label_binarize(targets, classes=list(range(NUM_CLASSES)))

    for i, name in enumerate(CLASS_NAMES):
        ax = axes[i]
        bin_edges = np.linspace(0, 1, n_bins + 1)
        frac_pos, mean_conf = [], []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (probs[:, i] >= lo) & (probs[:, i] < hi)
            if mask.sum() == 0:
                continue
            frac_pos.append(y_bin[mask, i].mean())
            mean_conf.append(probs[mask, i].mean())
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        ax.plot(mean_conf, frac_pos, "o-", color="steelblue", lw=2, ms=4, label="Model")
        ax.set_title(name, fontsize=10)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7)

    fig.suptitle("Calibration / Reliability Diagrams", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()
    print(f"Saved: {filename}")


def plot_confidence_histogram(targets, preds, probs, filename):
    confidence = probs.max(axis=1)
    correct = targets == preds
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 30)
    ax.hist(confidence[correct], bins=bins, alpha=0.65, color="steelblue",
           label=f"Correct (n={correct.sum():,})")
    ax.hist(confidence[~correct], bins=bins, alpha=0.65, color="tomato",
           label=f"Wrong (n={(~correct).sum():,})")
    ax.set_xlabel("Max-class Softmax Probability")
    ax.set_ylabel("Count")
    ax.set_title("Prediction Confidence Distribution", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()
    print(f"Saved: {filename}")


def plot_obstacle_count_accuracy(dataset, targets, preds, filename):
    counts = np.array([item["num_obstacles"] for item in dataset.data])
    unique_counts = sorted(set(counts.tolist()))
    accs, ns = [], []
    for c in unique_counts:
        mask = counts == c
        n = int(mask.sum())
        acc = 100.0 * (targets[mask] == preds[mask]).mean() if n else 0
        accs.append(acc)
        ns.append(n)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([str(c) for c in unique_counts], accs, color="#5a8a6a", edgecolor="white")
    for bar, n in zip(bars, ns):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"n={n}", ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("Number of obstacles")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy vs. Obstacle Count", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()
    print(f"Saved: {filename}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(args):
    sys.stdout = Logger(args.report_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("  Quotient-Space Transformer — Evaluation")
    print("  Panda, 7-DOF, 8-class (labels 0-7)")
    print("=" * 70)
    print(f"Dataset   : {args.dataset}")
    print(f"Weights   : {args.weights}")
    print(f"Eval split: {args.split}")
    print(f"Device    : {device}")

    dataset = QuotientSpaceDataset(args.dataset, split=args.split)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    print(f"Samples   : {len(dataset)}")

    model = load_model(args.weights, device, args.d_model, args.n_heads, args.num_layers)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    print("\nRunning inference...")
    targets, preds, probs = run_inference(model, loader, device)

    # ── Core metrics ──────────────────────────────────────────────────────
    overall_acc = 100.0 * accuracy_score(targets, preds)
    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(targets, preds, average="weighted", zero_division=0)
    macro_prec = precision_score(targets, preds, average="macro", zero_division=0)
    macro_rec = recall_score(targets, preds, average="macro", zero_division=0)

    print("\n" + "=" * 70)
    print("  OVERALL METRICS")
    print("=" * 70)
    print(f"  Accuracy          : {overall_acc:.4f}%")
    print(f"  Macro Precision   : {macro_prec:.4f}")
    print(f"  Macro Recall      : {macro_rec:.4f}")
    print(f"  Macro F1          : {macro_f1:.4f}")
    print(f"  Weighted F1       : {weighted_f1:.4f}")

    # ── Per-class ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PER-CLASS METRICS")
    print("=" * 70)
    present_labels = sorted(set(targets.tolist()) | set(preds.tolist()))
    target_names = [CLASS_NAMES[c] for c in present_labels]
    report = classification_report(
        targets, preds, labels=present_labels, target_names=target_names,
        digits=4, zero_division=0,
    )
    print(report)

    supports = {c: int((targets == c).sum()) for c in range(NUM_CLASSES)}
    low_support = [CLASS_NAMES[c] for c, s in supports.items() if 0 < s < MIN_RELIABLE_SUPPORT]
    if low_support:
        print(f"  NOTE: these classes have fewer than {MIN_RELIABLE_SUPPORT} test "
              f"samples, so their precision/recall/F1 are statistically noisy: "
              f"{', '.join(low_support)}")

    # ── Confusion matrices ────────────────────────────────────────────────
    cm_abs = confusion_matrix(targets, preds, labels=list(range(NUM_CLASSES)))
    plot_confusion_matrix(cm_abs, "Confusion Matrix (Absolute Counts)",
                          "confusion_matrix.png", normalise=False)
    plot_confusion_matrix(cm_abs, "Confusion Matrix (Row-Normalised)",
                          "confusion_matrix_normalised.png", normalise=True)

    print("\nConfusion matrix (rows=true, cols=pred):")
    header = "        " + "".join(f"{c:>7}" for c in range(NUM_CLASSES))
    print(header)
    for i, row in enumerate(cm_abs):
        print(f"  true{i}:" + "".join(f"{v:>7}" for v in row))

    # ── ROC / calibration / confidence ───────────────────────────────────
    plot_roc_curves(targets, probs, "roc_curves.png")
    plot_calibration(targets, probs, "calibration.png")
    plot_confidence_histogram(targets, preds, probs, "confidence_hist.png")
    plot_obstacle_count_accuracy(dataset, targets, preds, "obstacle_count_accuracy.png")

    y_bin = label_binarize(targets, classes=list(range(NUM_CLASSES)))
    print("\nPer-class AUC (one-vs-rest):")
    for i, name in enumerate(CLASS_NAMES):
        if y_bin[:, i].sum() == 0:
            print(f"  {name:<12}: n/a (no positive samples in this split)")
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        print(f"  {name:<12}: AUC = {auc(fpr, tpr):.4f}")

    # ── Obstacle-count accuracy table ────────────────────────────────────
    counts = np.array([item["num_obstacles"] for item in dataset.data])
    print("\nAccuracy by obstacle count:")
    for c in sorted(set(counts.tolist())):
        mask = counts == c
        n = int(mask.sum())
        acc = 100.0 * (targets[mask] == preds[mask]).mean() if n else 0
        print(f"  {c:2d} obstacles: {acc:5.1f}%  (n={n})")

    print("\n" + "=" * 70)
    print("  Saved artefacts")
    print("=" * 70)
    for f in ["confusion_matrix.png", "confusion_matrix_normalised.png",
             "roc_curves.png", "calibration.png", "confidence_hist.png",
             "obstacle_count_accuracy.png", args.report_file]:
        print(f"  {f}")

    print(f"\nReport saved to: {args.report_file}")


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate the trained Quotient-Space Transformer.")
    ap.add_argument("--dataset", default="dataset.json")
    ap.add_argument("--weights", default="best_model_weights.pth")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--report-file", default="evaluation_report.txt")
    return ap.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
