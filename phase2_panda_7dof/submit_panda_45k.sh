#!/bin/bash
#SBATCH -J "panda_45k"
#SBATCH -c 10
#SBATCH --mem-per-cpu=2048
#SBATCH --time="4-00:00:00"
#SBATCH -o "panda_45k_%j.out"
#SBATCH -e "panda_45k_%j.err"

cd ~/dataset
source ~/dataset/venv/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg

python generate_dataset.py \
    --workers 10 \
    --max-iterations 10000 \
    --restarts 2 \
    --timeout-sec 60 \
    --min-obstacles 8 \
    --max-obstacles 20 \
    --obstacle-radius 0.10 \
    --obstacle-height 0.45 \
    --workspace-radius 1.00 \
    --output dataset_45k.json \
    --checkpoint-dir checkpoints_45k \
    --checkpoint-size 500 \
    --seed 12345

echo "========================================"
echo "DATASET JOB FINISHED"
echo "TIME: $(date)"
echo "========================================"
