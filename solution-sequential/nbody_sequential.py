#!/usr/bin/env python3
"""Wersja sekwencyjna (CPU, NumPy) - punkt odniesienia dla wersji pierścieniowych (solution1, solution2).

Te same dane początkowe co w ring_nbody.py (seed, rozkłady, eps), więc sumy kontrolne
(suma |a_i| oraz |sum m_i a_i|) można porównywać bezpośrednio z wynikami MPI+GPU dla tego samego N.
Koszt O(N^2): rozsądne dla N do kilkudziesięciu tysięcy.
"""
import argparse
import os
import time

import numpy as np


def generate(n_stars, seed, dtype):
    # kolejność losowania identyczna jak w ring_nbody.py: najpierw położenia (3, N), potem masy
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1.0, 1.0, size=(3, n_stars))
    mass = rng.uniform(0.5, 1.5, size=n_stars)
    return pos.astype(dtype), mass.astype(dtype)


def accelerations(pos, mass, eps2, pairs_per_chunk=1 << 22):
    """a_i = sum_j m_j (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2); wkład i=j wynosi 0."""
    n_stars = pos.shape[1]
    acc = np.empty_like(pos)
    rows = max(1, pairs_per_chunk // n_stars)
    for s in range(0, n_stars, rows):
        e = min(s + rows, n_stars)
        d = pos[:, None, :] - pos[:, s:e, None]              # (3, rows, N) = r_j - r_i
        r2 = np.einsum("kij,kij->ij", d, d) + eps2
        w = mass[None, :] * r2 ** -1.5
        acc[:, s:e] = np.einsum("ij,kij->ki", w, d)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-N", "--nstars", type=int, default=4096)
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--csv", default="results/sequential.csv")
    ap.add_argument("--save", action="store_true", help="zapisz przyspieszenia do results/acc_N<N>.npy")
    args = ap.parse_args()

    dt = np.dtype(args.dtype)
    pos, mass = generate(args.nstars, args.seed, dt)
    eps2 = dt.type(args.eps ** 2)

    times = []
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        acc = accelerations(pos, mass, eps2)
        times.append(time.perf_counter() - t0)

    a64 = acc.astype(np.float64)
    norm_sum = float(np.sqrt((a64 ** 2).sum(axis=0)).sum())
    net = float(np.linalg.norm((a64 * mass.astype(np.float64)).sum(axis=1)))
    tmin, tmean = min(times), sum(times) / len(times)
    N = args.nstars
    print(f"sekwencyjnie N={N} dtype={args.dtype}")
    print(f"czas min={tmin:.4f}s średnia={tmean:.4f}s  ({N * float(N) / tmin / 1e9:.3f} mld par/s)")
    print(f"suma |a_i| = {norm_sum:.10e}   |sum m_i a_i| = {net:.3e} (powinno być ~0)")

    out_dir = os.path.dirname(os.path.abspath(args.csv))
    os.makedirs(out_dir, exist_ok=True)
    new = not os.path.exists(args.csv)
    with open(args.csv, "a") as f:
        if new:
            f.write("p,N,dtype,tmin,tmean,checksum,netforce\n")
        f.write(f"1,{N},{args.dtype},{tmin:.6f},{tmean:.6f},{norm_sum:.12e},{net:.6e}\n")
    if args.save:
        np.save(os.path.join(out_dir, f"acc_N{N}.npy"), acc)


if __name__ == "__main__":
    main()
