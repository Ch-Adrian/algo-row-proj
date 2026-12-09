#!/bin/bash
set -e
module purge
module load cuda/11.4.1
module load openmpi/4.1.2-gcc-11.2.0-cuda-11.4.1
module load python
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH PYTHONPATH
module list
gcc --version | head -1
 
rm -rf "$HOME/algo-row-proj/solution1/venv_ring"
python -m venv "$HOME/algo-row-proj/solution1/venv_ring"
source "$HOME/algo-row-proj/solution1/venv_ring/bin/activate"
pip install --upgrade pip numpy pandas
pip install cupy-cuda11x
MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py
python -c "import cupy, mpi4py; print('cupy', cupy.__version__, 'mpi4py', mpi4py.__version__)"
echo "OK: $HOME/algo-row-proj/solution1/venv_ring"
 