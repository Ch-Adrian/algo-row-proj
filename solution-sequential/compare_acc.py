#!/usr/bin/env python3
"""Porównanie przyspieszeń gwiazda po gwieździe: wynik sekwencyjny vs wynik pierścieniowy.

  python compare_acc.py results/acc_N4096.npy ../solution1/results/acc_ring_N4096_P4.npy
Oba pliki mają kształt (3, N). Błąd względny liczony jest względem największego |a_i| (jak w --check).
"""
import sys

import numpy as np

ref, res = np.load(sys.argv[1]), np.load(sys.argv[2])
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-10
if ref.shape != res.shape:
    raise SystemExit(f"różne kształty: {ref.shape} vs {res.shape}")
ref, res = ref.astype(np.float64), res.astype(np.float64)
scale = np.abs(ref).max()
err = np.abs(res - ref).max() / scale
per_star = np.linalg.norm(res - ref, axis=0) / np.maximum(np.linalg.norm(ref, axis=0), 1e-300)
worst = int(np.argmax(per_star))
print(f"N={ref.shape[1]}  max|Δa|/max|a| = {err:.3e}   max błąd względny gwiazdy = {per_star.max():.3e} (gwiazda {worst})")
print("OK" if err < tol else f"RÓŻNICA (próg {tol:g})")
sys.exit(0 if err < tol else 1)
