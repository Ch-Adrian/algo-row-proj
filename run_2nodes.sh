#!/bin/bash
#SBATCH --job-name=nbody_2nodes
#SBATCH --time=00:20:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --mem=32G
#SBATCH -p plgrid-gpu-v100
#SBATCH -A plgar2026-gpu
#SBATCH --output=twonodes_%j.out
#SBATCH --error=twonodes_%j.err

# Zadanie 1 (pierścień) vs zadanie 2 (symetria) na 2 węzłach (do 8 GPU): p=8 obejmuje komunikację między węzłami.
# Uruchom z ~/algo-row-proj:  sbatch run_2nodes.sh      (nadpisanie: N=524288 PLIST="1 2 4 8" REPEAT=5 sbatch ...)
# Procesy są układane po kolei: rangi 0-3 na węźle 1, rangi 4-7 na węźle 2 (p<=4 pracuje na jednym węźle).
N=${N:-1048576}
PLIST=${PLIST:-"1 2 4 8"}
REPEAT=${REPEAT:-5}
N_CHECK=${N_CHECK:-4096}

module purge
module load cuda/11.4.1
module load openmpi/4.1.2-gcc-11.2.0-cuda-11.4.1
module load python
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH PYTHONPATH
source "$HOME/algo-row-proj/solution1/venv_ring/bin/activate"
export OMP_NUM_THREADS=1

cd "${SLURM_SUBMIT_DIR:-.}"
for d in solution1 solution2; do [ -d "$d" ] || { echo "BRAK katalogu $d - uruchom sbatch z ~/algo-row-proj"; exit 2; }; done
RES="twonodes_results_${SLURM_JOB_ID:-local}"
mkdir -p "$RES"

echo "węzły: ${SLURM_JOB_NODELIST:-lokalnie}"
echo "=== rozmieszczenie procesów dla p=8 (liczba procesów na węzeł):"
mpiexec -np 8 hostname | sort | uniq -c

echo "=== poprawność na 2 węzłach (p=8, N=$N_CHECK, --check): każdy proces musi mieć OK"
mpiexec -np 8 python solution1/ring_nbody.py -N "$N_CHECK" --check --warmup 0 --repeat 1 --csv /dev/null
mpiexec -np 8 python solution2/ring_sym_nbody.py -N "$N_CHECK" --check --warmup 0 --repeat 1 --csv /dev/null

for P in $PLIST; do
    echo "=== N=$N p=$P zadanie 1 (pierścień)"
    mpiexec -np "$P" python solution1/ring_nbody.py -N "$N" --repeat "$REPEAT" --csv "$RES/ring.csv"
    echo "=== N=$N p=$P zadanie 2 (symetria)"
    mpiexec -np "$P" python solution2/ring_sym_nbody.py -N "$N" --repeat "$REPEAT" --csv "$RES/sym.csv"
done

echo
echo "=== zadanie 1: przyspieszenie i efektywność"
python solution1/summarize.py "$RES/ring.csv"
echo "=== zadanie 2: przyspieszenie i efektywność"
python solution1/summarize.py "$RES/sym.csv"
echo "=== porównanie zadanie 1 vs zadanie 2"
python compare_tasks.py "$RES/ring.csv" "$RES/sym.csv"
