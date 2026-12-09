#!/bin/bash
#SBATCH --job-name=ring_sym
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --mem=32G
#SBATCH -p plgrid-gpu-v100
#SBATCH -A plgar2026-gpu
#SBATCH --output=ring_sym_%j.out
#SBATCH --error=ring_sym_%j.err


#  Zmienne: N_SMALL (test poprawności), N_BIG (pomiar przyspieszenia), PLIST (liczby procesów)
N_SMALL=${N_SMALL:-4096}
N_BIG=${N_BIG:-1048576}
PLIST=${PLIST:-"1 2 4"}
DTYPE=${DTYPE:-float64}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
 
module purge
module load cuda/11.4.1
module load openmpi/4.1.2-gcc-11.2.0-cuda-11.4.1
module load python
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH PYTHONPATH
source "$HOME/algo-row-proj/solution1/venv_ring/bin/activate"
export OMP_NUM_THREADS=1
 
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results
CSV="results/results_${SLURM_JOB_ID:-local}.csv"
 
for N in $N_SMALL $N_BIG; do
  for P in $PLIST; do
    echo "=== N=$N p=$P ==="
    mpiexec -np $P python ring_sym_nbody.py -N $N --dtype $DTYPE --csv "$CSV"
  done
done

echo
echo "=== Przyspieszenie i efektywność ==="
[ -f "$CSV" ] && python summarize.py "$CSV"