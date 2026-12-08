# Phase 2: 7-DOF Franka Panda

| File | Purpose |
|---|---|
| `generate_dataset.py` | PyBullet scenes and level-by-level RRT labels, with checkpoints |
| `combine_checkpoints.py` | Merge checkpoints into `dataset.json` and split 80/10/10 |
| `explore_dataset.py` | Dataset inspection |
| `model.py` | Dataset loader and Quotient-Space Transformer |
| `training.py` | Training with class weights and early stopping |
| `evaluate.py` | Test metrics and plots |
| `visualize_scenes.py` | 3-D scene plots with actual and predicted labels |
| `submit_*.sh`, `combine_dataset.sh` | Slurm job scripts used on the ADA cluster |
| `results/` | Saved weights, logs, metrics, plots and example scenes |

## Dataset
15,842 samples (target 45,000): feasible 10,000; failure levels 1-7: 900, 2,936, 511, 227, 480,
380, 408. Cylinders have radius 0.10 m and height 0.45 m.

## Test results (1,586 samples)
Accuracy 57.4%, macro F1 0.246. Full numbers are in `results/evaluation_report.txt`.
Four of the five scenes in `results/scenes/` are training samples; they are examples, not a test.
