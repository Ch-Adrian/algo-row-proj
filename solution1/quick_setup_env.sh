#!/bin/bash
# Use:  source quick_setup_env.sh   (must be sourced, so modules and venv apply to your shell)
# No `set -e` here: in a sourced file it would close the SSH session on the first error.
deactivate 2>/dev/null || true

module purge
module load cuda/11.4.1
module load openmpi/4.1.2-gcc-11.2.0-cuda-11.4.1
module load python

unset PYTHONPATH CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
source "$HOME/algo-row-proj/solution1/venv_ring/bin/activate"
