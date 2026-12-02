#!/bin/bash
set -e
module purge
module load cuda/11.4.1
module load openmpi/4.1.2-gcc-11.2.0-cuda-11.4.1
module load python
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
module list
gcc --version | head -1
 
rm -rf "$HOME/venv_ring"
python -m venv "$HOME/venv_ring"
source "$HOME/venv_ring/bin/activate"
pip install --upgrade pip numpy pandas
pip install cuda-11.4.1
MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py
python -c "import cupy, mpi4py; print('cupy', cupy.__version__, 'mpi4py', mpi4py.__version__)"
echo "OK: $HOME/venv_ring"
 