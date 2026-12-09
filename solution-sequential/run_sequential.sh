#!/bin/bash
#SBATCH --job-name=nbody_seq
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH -p plgrid
#SBATCH -A plgar2026-cpu
#SBATCH --output=results/seq_%j.out
#SBATCH --error=results/seq_%j.err

# Wersja sekwencyjna: punkt odniesienia dla poprawności (sumy kontrolne) i czasu T(1) na CPU.
# UWAGA: katalog results/ musi istnieć przed sbatch (mkdir -p results); konto -A dostosuj do swojego grantu CPU.
NS=${NS:-"4096 16384 32768"}
module purge
module load python
unset PYTHONPATH
source "$HOME/algo-row-proj/solution1/venv_ring/bin/activate"
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"
for N in $NS; do
    python nbody_sequential.py -N "$N" --csv "results/sequential_${SLURM_JOB_ID:-local}.csv"
done
