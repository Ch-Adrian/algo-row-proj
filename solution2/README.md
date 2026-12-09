# Zadanie 2: pierścień z symetrią oddziaływań (MPI + GPU)

`ring_sym_nbody.py` - zmniejsza liczbę kroków komunikacji z p-1 do floor(p/2), korzystając z III zasady
dynamiki: para bloków (własny, odebrany) jest liczona raz, a reakcja na odebrane gwiazdy trafia do
akumulatora przechodniego, który podróżuje razem z gwiazdami i na końcu wraca do właściciela.
Dla parzystego p w ostatnim kroku każdy proces dodaje tylko swoją stronę (bez reakcji).

Dane, kernel i parametry (seed, eps) są takie same jak w `../solution1` i `../solution-sequential`,
więc sumy kontrolne są porównywalne dla tego samego N.

## Uruchomienie (ARES)
Środowisko wirtualne jest wspólne z `solution1` (`~/algo-row-proj/solution1/venv_ring`, tworzone przez
`solution1/setup_env.sh`).
```bash
../solution2/send_lab_to_ares.sh           # z laptopa
sbatch check_ring_sym.sh                   # diagnostyka p=2,3,4: błąd względny i kolejność bloków na każdym procesie
sbatch run_ring_sym.sh                     # test (N=4096) + benchmark (N=1048576), p=1,2,4
```
Wyniki: `results/results_<jobid>.csv` i `results/summary_results_<jobid>.csv`; porównanie z zadaniem 1:
czasy i `checksum` dla tych samych N i p w `solution1/results`.
