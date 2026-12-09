#!/bin/bash
#SBATCH --job-name=nbody_verify
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --mem=16G
#SBATCH -p plgrid-gpu-v100
#SBATCH -A plgar2026-gpu
#SBATCH --output=verify_%j.out
#SBATCH --error=verify_%j.err

# Weryfikacja gwiazda po gwieździe: wynik sekwencyjny (CPU) vs pierścień (solution1) vs pierścień symetryczny (solution2).
# Uruchom z katalogu ~/algo-row-proj (tam, gdzie leżą solution1, solution2 i solution-sequential):
#     sbatch verify_all.sh                      # NS i PLIST można nadpisać zmiennymi środowiskowymi
# Wyniki: verify_results_<jobid>/ (pliki .npy, CSV); na końcu wypisywane jest podsumowanie PASS/FAIL.
NS=${NS:-"3072 12288"}        # każde N musi być podzielne przez każde p
PLIST=${PLIST:-"1 2 3 4"}
TOL=${TOL:-1e-10}

module purge
module load cuda/11.4.1
module load openmpi/4.1.2-gcc-11.2.0-cuda-11.4.1
module load python
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH PYTHONPATH
source "$HOME/algo-row-proj/solution1/venv_ring/bin/activate"
export OMP_NUM_THREADS=1

cd "${SLURM_SUBMIT_DIR:-.}"
for d in solution1 solution2 solution-sequential; do
    [ -d "$d" ] || { echo "BRAK katalogu $d w $(pwd) - uruchom sbatch z ~/algo-row-proj"; exit 2; }
done
RES="verify_results_${SLURM_JOB_ID:-local}"
mkdir -p "$RES"
pass=0; fail=0; failed=""

for N in $NS; do
    echo "######## N=$N"
    python solution-sequential/nbody_sequential.py -N "$N" --save --csv "$RES/seq.csv"
    for P in $PLIST; do
        echo "=== p=$P zadanie 1 (pierścień)"
        mpiexec -np "$P" python solution1/ring_nbody.py -N "$N" --save --check --warmup 0 --repeat 1 --csv "$RES/ring.csv"
        echo "=== p=$P zadanie 2 (symetria)"
        mpiexec -np "$P" python solution2/ring_sym_nbody.py -N "$N" --save --check --warmup 0 --repeat 1 --csv "$RES/sym.csv"
        for kind in ring sym; do
            f="$RES/acc_${kind}_N${N}_P${P}.npy"
            printf "porównanie %-4s N=%s p=%s: " "$kind" "$N" "$P"
            if [ -f "$f" ] && python solution-sequential/compare_acc.py "$RES/acc_N${N}.npy" "$f" "$TOL"; then
                pass=$((pass + 1))
            else
                fail=$((fail + 1)); failed="$failed ${kind}:N${N}:p${P}"
            fi
        done
    done
done

echo
echo "=== PODSUMOWANIE: zgodnych z sekwencyjnym: $pass, niezgodnych: $fail ${failed:+(${failed# })}"
[ "$fail" -eq 0 ]
