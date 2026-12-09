#!/bin/bash
# Pobiera wyniki zadania na 2 węzłach (twonodes_<jobid>.out/.err i twonodes_results_<jobid>/) z ARES do ./twonodes/.
cd "$(dirname "$0")"
mkdir -p twonodes
scp -r 'plgachrobot@ares.cyfronet.pl:/net/people/plgrid/plgachrobot/algo-row-proj/twonodes_*' twonodes/
