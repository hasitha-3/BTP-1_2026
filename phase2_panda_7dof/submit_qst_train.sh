#!/bin/bash
#SBATCH -J qst_train
#SBATCH -A research
#SBATCH -p u22
#SBATCH -c 10
#SBATCH -g 1
#SBATCH --mem-per-cpu=2048
#SBATCH --time=4-00:00:00
#SBATCH -o qst_train_%j.out
#SBATCH -e qst_train_%j.err

cd ~/dataset
source ~/dataset/venv/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

echo "=========================================="
echo "QST TRAINING JOB"
echo "SLURM_JOB_ID = $SLURM_JOB_ID"
echo "SLURM_NODELIST = $SLURM_NODELIST"
echo "CPUS = $SLURM_CPUS_PER_TASK"
echo "GPUS = $SLURM_JOB_GPUS"
echo "START = $(date)"
echo "=========================================="

# Ask Slurm to send SIGUSR1 15 minutes before the 4-day limit.
# training.py catches it, finishes the current epoch, saves the
# latest checkpoint/history, keeps the best weights, and exits cleanly.
set +e
srun --signal=USR1@900   python training.py     --dataset dataset.json     --epochs 150     --batch-size 32     --lr 1e-3     --weight-decay 3e-4     --dropout 0.35     --d-model 128     --n-heads 8     --num-layers 3     --early-stop-patience 20     --seed 42     --log-file training_log.txt     --checkpoint-file training_checkpoint.pth     --history-json training_history.json

TRAIN_EXIT=$?

echo "=========================================="
echo "TRAINING EXIT CODE = $TRAIN_EXIT"
echo "TIME = $(date)"
echo "=========================================="

# Always evaluate the BEST validation-accuracy model that was saved.
EVAL_EXIT=1
if [ -f best_model_weights.pth ]; then
  python evaluate.py     --dataset dataset.json     --weights best_model_weights.pth     --split test     --d-model 128     --n-heads 8     --num-layers 3     --report-file evaluation_report.txt

  EVAL_EXIT=$?
else
  echo "ERROR: best_model_weights.pth was not found; evaluation skipped."
fi

echo "=========================================="
echo "EVALUATION EXIT CODE = $EVAL_EXIT"
echo "END = $(date)"
echo "=========================================="

if [ "$TRAIN_EXIT" -ne 0 ]; then
  exit "$TRAIN_EXIT"
fi

exit "$EVAL_EXIT"
