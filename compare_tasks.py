#!/usr/bin/env python3
"""Zestawienie zadania 1 (pierścień) i zadania 2 (symetria) z dwóch plików CSV (bez pandas).

  python compare_tasks.py ring.csv sym.csv
Dla każdego (N, p): czas, przyspieszenie S=T(1)/T(p), efektywność E=S/p oraz stosunek T2/T1 (<1: zadanie 2 szybsze).
"""
import csv
import sys
from collections import defaultdict


def load(path):
    t = defaultdict(list)
    for r in csv.DictReader(open(path)):
        t[(int(r["N"]), int(r["p"]))].append(float(r["tmin"]))
    return {k: min(v) for k, v in t.items()}


ring, sym = load(sys.argv[1]), load(sys.argv[2])
print(f"{'N':>8} {'p':>3} | {'T1 [s]':>9} {'S1':>6} {'E1':>5} | {'T2 [s]':>9} {'S2':>6} {'E2':>5} | {'T2/T1':>6}")
for (n, p) in sorted(set(ring) & set(sym)):
    row = []
    for d in (ring, sym):
        t = d[(n, p)]
        s = d[(n, 1)] / t if (n, 1) in d else float("nan")
        row += [t, s, s / p]
    print(f"{n:>8} {p:>3} | {row[0]:>9.4f} {row[1]:>6.2f} {row[2]:>5.2f} | {row[3]:>9.4f} {row[4]:>6.2f} {row[5]:>5.2f} | {row[3] / row[0]:>6.3f}")
