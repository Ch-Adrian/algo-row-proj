#!/bin/bash
# Kopiuje solution1, solution2, solution-sequential i verify_all.sh na ARES (bez wyników i bez venv_ring).
cd "$(dirname "$0")"
rsync -av --exclude results --exclude venv_ring --exclude __pycache__ --exclude '*.npy' \
    solution1 solution2 solution-sequential verify_all.sh run_2nodes.sh compare_tasks.py \
    plgachrobot@ares.cyfronet.pl:/net/people/plgrid/plgachrobot/algo-row-proj/
