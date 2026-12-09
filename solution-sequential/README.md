# Wersja sekwencyjna (CPU, NumPy)

Punkt odniesienia dla `solution1` (pierścień) i `solution2` (pierścień symetryczny).
Dane początkowe i parametry (seed 12345, eps 1e-3, float64) są takie same jak w `ring_nbody.py`,
więc sumy kontrolne można porównywać dla tego samego N.

```bash
python nbody_sequential.py -N 4096              # wynik: suma |a_i| = 8.4067958551e+06
python nbody_sequential.py -N 16384 --save      # zapisuje results/acc_N16384.npy
mkdir -p results && sbatch run_sequential.sh    # ARES (CPU); N z listy NS
```

Wynik dla N=4096 jest zgodny z `ring_nbody.py` na GPU (p=1, 2): 8.406795855087e+06.
Koszt O(N^2) - dla N rzędu 10^6 (benchmark GPU) wersja CPU jest niepraktyczna (godziny).
