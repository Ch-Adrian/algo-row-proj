#!/bin/bash
#SBATCH --job-name=ring_sym_check
#SBATCH --time=00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --mem=16G
#SBATCH -p plgrid-gpu-v100
#SBATCH -A plgar2026-gpu
#SBATCH --output=check_sym_%j.out
#SBATCH --error=check_sym_%j.err

# Diagnostyka: p=2,3,4 na małym N, kilka powtórzeń, wynik każdego procesu vs obliczenie bezpośrednie.
module purge
module load cuda/11.4.1
module load openmpi/4.1.2-gcc-11.2.0-cuda-11.4.1
module load python
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH PYTHONPATH
source "$HOME/algo-row-proj/solution1/venv_ring/bin/activate"
export OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"
nvidia-smi -L
for P in 2 3 4; do
  for WU_REP in "0 1" "1 3"; do
    set -- $WU_REP
    echo "=== p=$P N=3072 warmup=$1 repeat=$2 ==="
    mpiexec -np $P python ring_sym_nbody.py -N 3072 --check --warmup $1 --repeat $2 --csv /dev/null
  done
done
