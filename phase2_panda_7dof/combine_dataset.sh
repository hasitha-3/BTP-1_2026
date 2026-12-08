#!/bin/bash
#SBATCH -J combine_ds
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH -o combine_ds_%j.out
#SBATCH -e combine_ds_%j.err

cd ~/dataset
source ~/dataset/venv/bin/activate

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg

python combine_checkpoints.py
