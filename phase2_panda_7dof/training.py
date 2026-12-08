"""
training.py
============
Trains the Quotient-Space Transformer on the Panda-only, 7-DOF, 8-class
dataset (dataset.json). Every epoch prints train AND validation loss,
accuracy, and PER-CLASS accuracy/support for all 8 labels (0-7). All
terminal output is simultaneously written to training_log.txt via the
Logger class below (redirects sys.stdout, so it also captures any
library warnings etc., not just this script's own print() calls).

Outputs
-------
  training_log.txt            - full console output, every epoch, all classes
  best_model_weights.pth      - weights at best validation accuracy
  final_model_weights.pth     - weights at the last completed epoch
  training_curves.png         - train/val loss and accuracy over epochs
  per_class_accuracy_heatmap.png - validation per-class accuracy, epoch x class

Usage
-----
    python training.py
    python training.py --dataset dataset.json --epochs 150 --batch-size 32
"""

import argparse
import json
import os
import random
import signal
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import QuotientTransformer, QuotientSpaceDataset, NUM_CLASSES

CLASS_NAMES = ["Feasible"] + [f"DOF{k} fail" for k in range(1, 8)]


# ─────────────────────────────────────────────────────────────────────────────
# Dual console + file logging -- redirects sys.stdout so every print() in
# this script (and anything else that writes to stdout) lands in the file.
# ─────────────────────────────────────────────────────────────────────────────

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


def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_class_weights(dataset, num_classes=NUM_CLASSES, device="cpu"):
    counts = np.zeros(num_classes, dtype=np.float64)
    for item in dataset.data:
        counts[int(item["label"])] += 1

    print("\n  Class distribution (train split):")
    for c, name in enumerate(CLASS_NAMES):
        pct = 100.0 * counts[c] / counts.sum() if counts.sum() else 0
        print(f"    {name:<12}: {int(counts[c]):6d}  ({pct:5.1f}%)")

    counts_safe = np.where(counts == 0, 1, counts)
    weights = counts.sum() / (num_classes * counts_safe)
    print(f"\n  Class weights: {np.round(weights, 3)}")
    return torch.tensor(weights, dtype=torch.float32).to(device)


def per_class_stats(targets, preds, num_classes=NUM_CLASSES):
    targets = np.asarray(targets)
    preds = np.asarray(preds)
    out = {}
    for c in range(num_classes):
        mask = targets == c
        support = int(mask.sum())
        correct = int((preds[mask] == c).sum()) if support else 0
        acc = 100.0 * correct / support if support else float("nan")
        out[c] = {"accuracy": acc, "support": support}
    return out


def format_per_class_line(stats):
    parts = []
    for c in range(NUM_CLASSES):
        acc = stats[c]["accuracy"]
        sup = stats[c]["support"]
        acc_str = f"{acc:5.1f}%" if not np.isnan(acc) else "  n/a"
        parts.append(f"L{c}:{acc_str}({sup})")
    return "  ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(history, out_path="training_curves.png"):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], "b-", linewidth=2, label="Train Loss")
    plt.plot(epochs, history["val_loss"], "r--", linewidth=2, label="Val Loss")
    plt.title("Loss", fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], "g-", linewidth=2, label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], "m--", linewidth=2, label="Val Accuracy")
    plt.title("Accuracy", fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"\n  Saved: {out_path}")


def plot_per_class_heatmap(per_class_acc_history, out_path="per_class_accuracy_heatmap.png"):
    # per_class_acc_history: list (per epoch) of dict {class: {"accuracy":..}}
    n_epochs = len(per_class_acc_history)
    mat = np.full((NUM_CLASSES, n_epochs), np.nan)
    for e, stats in enumerate(per_class_acc_history):
        for c in range(NUM_CLASSES):
            mat[c, e] = stats[c]["accuracy"]

    plt.figure(figsize=(max(8, n_epochs * 0.15), 5))
    im = plt.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100,
                    interpolation="nearest")
    plt.colorbar(im, label="Validation accuracy (%)")
    plt.yticks(range(NUM_CLASSES), CLASS_NAMES)
    plt.xlabel("Epoch")
    plt.title("Per-class validation accuracy across training")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Train / validate for one epoch
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_targets, all_preds = [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            state = batch["state"].to(device)
            obstacles = batch["obstacles"].to(device)
            padding_mask = batch["padding_mask"].to(device)
            target = batch["target"].to(device)

            if train:
                optimizer.zero_grad()

            logits = model(state, obstacles, padding_mask)
            loss = criterion(logits, target)

            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            preds = logits.argmax(1)
            correct += (preds == target).sum().item()
            total += target.size(0)
            all_targets.extend(target.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader)
    acc = 100.0 * correct / total
    stats = per_class_stats(all_targets, all_preds)
    return avg_loss, acc, stats



STOP_REQUESTED = False
STOP_SIGNAL_NAME = None


def _handle_stop_signal(signum, frame):
    """Request a graceful stop after the current epoch finishes."""
    global STOP_REQUESTED, STOP_SIGNAL_NAME
    STOP_REQUESTED = True
    try:
        STOP_SIGNAL_NAME = signal.Signals(signum).name
    except ValueError:
        STOP_SIGNAL_NAME = str(signum)
    print(f"\n[STOP REQUEST] Received {STOP_SIGNAL_NAME}. "
          "The current epoch will finish, then a checkpoint will be saved.")


def atomic_torch_save(obj, path):
    """Atomically save a PyTorch object to avoid partial checkpoint files."""
    path = os.fspath(path)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_save(obj, path):
    """Atomically save JSON state/history."""
    path = os.fspath(path)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def save_training_checkpoint(path, epoch, model, optimizer, scheduler,
                             history, val_per_class_history, best_val_acc,
                             best_epoch, epochs_no_improve, args):
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "history": history,
        "val_per_class_history": val_per_class_history,
        "best_val_acc": float(best_val_acc),
        "best_epoch": int(best_epoch),
        "epochs_no_improve": int(epochs_no_improve),
        "args": vars(args),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    atomic_torch_save(payload, path)


def load_training_checkpoint(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    history = checkpoint.get(
        "history",
        {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []},
    )
    val_per_class_history = checkpoint.get("val_per_class_history", [])
    best_val_acc = float(checkpoint.get("best_val_acc", 0.0))
    best_epoch = int(checkpoint.get("best_epoch", 0))
    epochs_no_improve = int(checkpoint.get("epochs_no_improve", 0))
    start_epoch = int(checkpoint["epoch"]) + 1

    return (
        start_epoch,
        history,
        val_per_class_history,
        best_val_acc,
        best_epoch,
        epochs_no_improve,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset.json")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--early-stop-patience", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-file", default="training_log.txt")
    ap.add_argument("--checkpoint-file", default="training_checkpoint.pth")
    ap.add_argument("--history-json", default="training_history.json")
    ap.add_argument(
        "--resume-checkpoint",
        default=None,
        help="Resume from a checkpoint created by this script.",
    )
    args = ap.parse_args()

    sys.stdout = Logger(args.log_file)

    signal.signal(signal.SIGUSR1, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    print("=" * 70)
    print("  Quotient-Space Transformer Training")
    print("  Panda, 7-DOF, 8-class (labels 0-7)")
    print("=" * 70)
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset file   : {args.dataset}")
    print(f"Epochs (max)   : {args.epochs}")
    print(f"Batch size     : {args.batch_size}")
    print(f"LR             : {args.lr}")
    print(f"Weight decay   : {args.weight_decay}")
    print(f"Dropout        : {args.dropout}")
    print(f"d_model        : {args.d_model}")
    print(f"n_heads        : {args.n_heads}")
    print(f"num_layers     : {args.num_layers}")
    print(f"Early stop pat.: {args.early_stop_patience}")
    print(f"Seed           : {args.seed}")
    print("=" * 70)

    set_random_seed(args.seed)

    if not os.path.exists(args.dataset):
        print(f"ERROR: {args.dataset} not found.")
        return

    train_ds = QuotientSpaceDataset(args.dataset, split="train")
    val_ds = QuotientSpaceDataset(args.dataset, split="validation")
    print(f"\nTrain samples: {len(train_ds)}")
    print(f"Val samples  : {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    model = QuotientTransformer(
        d_model=args.d_model, n_heads=args.n_heads,
        num_layers=args.num_layers, dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    class_weights = compute_class_weights(train_ds, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    val_per_class_history = []

    best_val_acc = float("-inf")
    best_epoch = 0
    epochs_no_improve = 0
    start_epoch = 1

    if args.resume_checkpoint:
        if not os.path.exists(args.resume_checkpoint):
            raise SystemExit(
                f"Resume checkpoint not found: {args.resume_checkpoint}"
            )
        (
            start_epoch,
            history,
            val_per_class_history,
            best_val_acc,
            best_epoch,
            epochs_no_improve,
        ) = load_training_checkpoint(
            args.resume_checkpoint,
            model,
            optimizer,
            scheduler,
            device,
        )
        print(
            f"\nResumed from checkpoint: {args.resume_checkpoint}"
        )
        print(
            f"  Starting epoch: {start_epoch}"
            f"  | Best val accuracy so far: {best_val_acc:.2f}%"
        )

    print("\n" + "=" * 70)
    print("  Training")
    print("=" * 70)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc, train_stats = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc, val_stats = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )

        scheduler.step(val_loss)
        val_per_class_history.append(val_stats)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_no_improve = 0
            atomic_torch_save(
                model.state_dict(),
                "best_model_weights.pth",
            )
        else:
            epochs_no_improve += 1

        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        marker = "  * best" if improved else ""

        print(f"\nEpoch [{epoch:03d}/{args.epochs}]  ({dt:.1f}s)  LR={lr_now:.2e}{marker}")
        print(f"  Train | loss={train_loss:.4f}  acc={train_acc:.2f}%")
        print(f"        | {format_per_class_line(train_stats)}")
        print(f"  Val   | loss={val_loss:.4f}  acc={val_acc:.2f}%")
        print(f"        | {format_per_class_line(val_stats)}")

        # Persist every completed epoch. This protects the run against
        # preemption, wall-time signals, node failures, or manual interruption.
        save_training_checkpoint(
            args.checkpoint_file,
            epoch,
            model,
            optimizer,
            scheduler,
            history,
            val_per_class_history,
            best_val_acc,
            best_epoch,
            epochs_no_improve,
            args,
        )
        atomic_json_save(history, args.history_json)

        if STOP_REQUESTED:
            print(
                f"\nGraceful stop after epoch {epoch} "
                f"(signal={STOP_SIGNAL_NAME})."
            )
            break

        if epochs_no_improve >= args.early_stop_patience:
            print(f"\nEarly stopping at epoch {epoch} "
                  f"(no val accuracy improvement for {args.early_stop_patience} epochs).")
            break

    atomic_torch_save(model.state_dict(), "final_model_weights.pth")

    print("\n" + "=" * 70)
    print("  Final Summary")
    print("=" * 70)
    print(f"Best validation accuracy : {best_val_acc:.2f}%")
    print(f"Best epoch               : {best_epoch}")
    print(f"Total epochs run         : {len(history['train_loss'])}")
    print(f"Best weights saved to    : best_model_weights.pth")
    print(f"Final weights saved to   : final_model_weights.pth")
    print(f"Training checkpoint      : {args.checkpoint_file}")
    print(f"Training history JSON    : {args.history_json}")

    final_val_stats = val_per_class_history[-1] if val_per_class_history else {}
    print("\nFinal-epoch per-class validation accuracy:")
    for c in range(NUM_CLASSES):
        s = final_val_stats.get(
            c,
            {"accuracy": float("nan"), "support": 0},
        )
        acc_str = f"{s['accuracy']:.1f}%" if not np.isnan(s["accuracy"]) else "n/a"
        print(f"  {CLASS_NAMES[c]:<12}: {acc_str:>7}  (support={s['support']})")

    best_epoch_idx = int(np.argmax(history["val_acc"])) if history["val_acc"] else 0
    best_epoch_stats = val_per_class_history[best_epoch_idx] if val_per_class_history else {}
    print(f"\nPer-class validation accuracy AT BEST EPOCH ({best_epoch_idx + 1}):")
    for c in range(NUM_CLASSES):
        s = best_epoch_stats[c]
        acc_str = f"{s['accuracy']:.1f}%" if not np.isnan(s["accuracy"]) else "n/a"
        print(f"  {CLASS_NAMES[c]:<12}: {acc_str:>7}  (support={s['support']})")

    plot_training_curves(history)
    plot_per_class_heatmap(val_per_class_history)

    print(f"\nFinished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Full log saved to: {args.log_file}")


if __name__ == "__main__":
    main()
