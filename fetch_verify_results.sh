#!/bin/bash
# Pobiera wyniki weryfikacji (verify_<jobid>.out/.err i katalogi verify_results_<jobid>) z ARES.
cd "$(dirname "$0")"
mkdir -p verify
scp -r 'plgachrobot@ares.cyfronet.pl:/net/people/plgrid/plgachrobot/algo-row-proj/verify_*' verify/
