# algo-row-proj
Problem wielu ciał (N-body)

# Symulacja N-ciał metodą pierścienia (MPI + GPU)

Równoległe obliczanie przyspieszeń grawitacyjnych układu $N$ gwiazd na wielu kartach GPU w topologii pierścienia z użyciem `mpi4py` oraz kernela CUDA w `CuPy`. Komunikacja nieblokująca (`Isend`/`Irecv`) nakładana jest na obliczenia na GPU.

## Pliki w repozytorium
* `ring_nbody.py` – główny skrypt MPI + CUDA obliczający przyspieszenia gwiazd oraz sumy kontrolne (`checksum`, wypadkowa siła układu).
* `setup_env.sh` – jednorazowa konfiguracja środowiska wirtualnego `$HOME/venv_ring` na klastrze Ares.
* `run_ring.sh` – skrypt wsadowy SLURM wykonujący test poprawności (`N=4096`) oraz benchmark skalowalności (`N=1048576`).
* `summarize.py` – skrypt przetwarzający wyniki z CSV do pliku `summary.csv` (przyspieszenie, efektywność, błąd względny sumy kontrolnej).

## Uruchomienie na klastrze Ares

1. Zainstaluj środowisko na węźle dostępowym:
```bash
bash setup_env.sh
```
2. Wpisz swój identyfikator grantu w nagłówku run_ring.sh (#SBATCH -A <TWOJ_GRANT>) i zakolejkuj zadanie:
 ```bash
 sbatch run_ring.sh
 ```
