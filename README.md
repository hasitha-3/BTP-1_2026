# Quotient-Space Based Learning for Motion Planning Infeasibility

Can a robot arm move from a start to a goal without hitting obstacles, and if not, at which level of
the arm does planning first fail? A Quotient-Space Transformer learns to answer this from the scene,
using labels produced by PyBullet and RRT.

**Report (7-DOF, with the link back to Phase 1):** [report/BTP_Report_7DOF.pdf](report/BTP_Report_7DOF.pdf)

## Two phases, one idea

| | [Phase 1](phase1_planar_4dof/) | [Phase 2](phase2_panda_7dof/) |
|---|---|---|
| Robot | Planar 4-DOF arm | 7-DOF Franka Emika Panda |
| Obstacles | 3-10 spheres | 8-20 cylinders |
| Classes | 5 | 8 |
| Samples | 100,000 | 15,842 |
| Accuracy | 98.68% (validation) | 57.4% (test) |
| Macro F1 | 0.967 (all samples, training included) | 0.246 (test) |

Label `0` means every level succeeds. Label `k` means planning first fails when the first `k` joints
and links are considered.

Phase 2 is harder and not yet solved: always answering "feasible" would score 63.1% on its test set.
The model detects failures at levels 1 and 2 well, but not at levels 3-7.

## Layout

```
phase1_planar_4dof/   4-DOF planar arm: code, results, earlier reports
phase2_panda_7dof/    7-DOF Panda: dataset generation, training, testing, results
report/               Phase 2 report (PDF, LaTeX source, figures)
```

## Run Phase 2

```bash
cd phase2_panda_7dof
pip install -r requirements.txt
python generate_dataset.py --workers 10    # several days on 10 CPU cores
python combine_checkpoints.py              # if generation stopped before the target
python training.py
python evaluate.py --weights best_model_weights.pth --split test
```

`generate_dataset.py` writes checkpoints to `checkpoints/` by default, while
`combine_checkpoints.py` reads `checkpoints_45k/`. To combine, generate with
`--checkpoint-dir checkpoints_45k`, as `submit_panda_45k.sh` does.

To test the saved model on an existing dataset:

```bash
python evaluate.py --dataset dataset.json --weights results/best_model_weights.pth
```

The dataset file (about 158 MB) is larger than GitHub's file limit and is not included.

## Rebuild the report

```bash
python report/make_figures.py --dataset path/to/dataset.json
cd report
pdflatex BTP_Report_7DOF.tex
pdflatex BTP_Report_7DOF.tex
```

`make_figures.py` draws the dataset plots and three of the scenes. The other plots are copies of
those in `phase2_panda_7dof/results/`.
