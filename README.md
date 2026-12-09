# algo-row-proj
Problem wielu ciał (N-body): obliczanie przyspieszeń grawitacyjnych metodą pierścienia (MPI + GPU) na klastrze Ares.

## Struktura repozytorium
| Katalog / plik | Zawartość |
|---|---|
| `solution-sequential/` | wersja sekwencyjna (CPU, NumPy) - punkt odniesienia; `compare_acc.py` porównuje wyniki gwiazda po gwieździe |
| `solution1/` | zadanie 1: pierścień (MPI + CuPy), środowisko `setup_env.sh`, joby `run_ring.sh`, `check_ring.sh` |
| `solution2/` | zadanie 2: pierścień z symetrią oddziaływań (floor(p/2) kroków), joby `run_ring_sym.sh`, `check_ring_sym.sh` |
| `verify_all.sh` | job SLURM: weryfikacja zadań 1 i 2 względem wersji sekwencyjnej |
| `send_all_to_ares.sh`, `fetch_verify_results.sh` | kopiowanie kodu na Ares i pobieranie wyników weryfikacji |

Wszystkie programy używają tych samych danych początkowych (seed 12345, eps 1e-3, float64), więc wyniki są porównywalne
dla tego samego N. Szczegóły: README w każdym katalogu.

## Weryfikacja poprawności (sekwencyjnie vs zadanie 1 vs zadanie 2)
`verify_all.sh` dla każdego N (domyślnie 3072 i 12288) liczy wersję sekwencyjną, potem zadania 1 i 2 dla p = 1, 2, 3, 4
z opcją `--save` i porównuje przyspieszenia każdej gwiazdy z wynikiem sekwencyjnym (tolerancja 1e-10).
Każde N musi być podzielne przez każde p.

1. Na laptopie skopiuj kod na Ares (bez wyników i bez `venv_ring`; wymaga `rsync`):
   ```bash
   ./send_all_to_ares.sh
   ```
2. Na Aresie (środowisko wirtualne z `solution1/setup_env.sh` musi istnieć) zakolejkuj zadanie z `~/algo-row-proj`:
   ```bash
   cd ~/algo-row-proj
   sbatch verify_all.sh
   squeue -u $USER                       # czekaj na zakończenie
   ```
   Parametry można nadpisać: `NS="4096" PLIST="1 2 4" TOL=1e-9 sbatch verify_all.sh`.
3. Gdy zadanie się skończy, na laptopie pobierz wyniki do `./verify/`:
   ```bash
   ./fetch_verify_results.sh
   ```
4. Otwórz `verify/verify_<jobid>.out`. Na końcu jest podsumowanie:
   `PODSUMOWANIE: zgodnych z sekwencyjnym: 16, niezgodnych: 0`. Przy niezgodności wypisane są przypadki
   (np. `ring:N3072:p4`), a linie `[check] rank=... bloki=[...]` powyżej pokazują, który proces i który blok jest błędny.

Pojedyncze porównanie ręcznie (pliki `.npy` mają kształt (3, N)):
```bash
python solution-sequential/compare_acc.py verify/verify_results_<jobid>/acc_N3072.npy \
                                          verify/verify_results_<jobid>/acc_ring_N3072_P4.npy
```

## Pomiary wydajności
- zadanie 1: `cd solution1 && sbatch run_ring.sh` (test N=4096 i benchmark N=1048576, p = 1, 2, 4),
- zadanie 2: `cd solution2 && sbatch run_ring_sym.sh`,
- wyniki: `results/results_<jobid>.csv` i `results/summary_results_<jobid>.csv` (przyspieszenie, efektywność, zgodność sum kontrolnych).

## Porównanie zadania 1 i 2 na 2 węzłach (do 8 GPU)
`run_2nodes.sh` uruchamia oba algorytmy w jednym zadaniu na 2 węzłach (4 GPU każdy), dla p = 1, 2, 4, 8, N = 1048576,
5 powtórzeń. Dla p ≤ 4 procesy pracują na jednym węźle, p = 8 obejmuje komunikację między węzłami (rangi 0-3 i 4-7).
Najpierw sprawdza poprawność na p = 8 (`--check`, każdy proces musi mieć `OK`), potem mierzy czasy i wypisuje tabelę
`compare_tasks.py` (czas, przyspieszenie, efektywność i stosunek T2/T1).

```bash
./send_all_to_ares.sh                       # laptop: kod na Ares
cd ~/algo-row-proj && sbatch run_2nodes.sh  # Ares; nadpisanie: N=524288 PLIST="1 2 4 8" REPEAT=5 sbatch run_2nodes.sh
./fetch_2nodes_results.sh                   # laptop, po zakończeniu: wyniki w ./twonodes/
```
W `twonodes/twonodes_<jobid>.out` sprawdź: (1) rozmieszczenie procesów (4 + 4 na dwóch węzłach), (2) linie `[check]` = `OK`,
(3) tabelę porównawczą na końcu. Jeśli zadanie zawiedzie przy uruchomieniu `mpiexec` na 2 węzłach, pierwsze linie `.err`
pokażą przyczynę (mpiexec w OpenMPI musi korzystać z alokacji SLURM).
