#!/usr/bin/env python3
"""Zadanie 2: pierścień z wykorzystaniem symetrii oddziaływań (MPI + GPU).

Po kroku s proces trzyma blok gwiazd procesu (rank+s)%p razem z akumulatorem przechodnim.
Parę bloków (własny, odebrany) liczymy raz na proces: przyspieszenia własnych gwiazd trafiają do
akumulatora lokalnego, reakcja (III zasada dynamiki) na gwiazdy odebrane - do akumulatora przechodniego.
Wystarczy k = floor(p/2) kroków zamiast p-1; na końcu akumulator przechodni wraca do właściciela.

Dla parzystego p ostatni krok (s = p/2) łączy rank z rank+p/2 po obu stronach, więc tam każdy proces
dodaje tylko swoją stronę (bez reakcji) - brak podwójnego liczenia i równy podział pracy.

Gwiazdy są przekazywane dalej od razu po odebraniu (nakłada się na obliczenia GPU); akumulator
dopiero po dodaniu reakcji, w osobnej wiadomości. Reakcję liczy ten sam kernel z zamienionymi rolami
(cele = odebrane gwiazdy, źródła = własne), więc liczba operacji na parę jak w zadaniu 1, a liczba
komunikatów ~2x mniejsza.
"""
import argparse
import os
import sys

import numpy as np
from mpi4py import MPI
import cupy as cp
import cupyx

BS = 256  # rozmiar bloku wątków (i kafelka w pamięci dzielonej)

KERNEL_SRC = r"""
extern "C" __global__
void interact(const REAL* __restrict__ own,   // (4, n): x, y, z, m  własnych gwiazd
              const REAL* __restrict__ buf,   // (4, n): x, y, z, m  gwiazd z bufora
              REAL* __restrict__ acc,         // (3, n): akumulator przyspieszeń
              const int n, const REAL eps2)
{
    __shared__ REAL sx[BS], sy[BS], sz[BS], sm[BS];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    REAL xi = 0, yi = 0, zi = 0;
    if (i < n) { xi = own[i]; yi = own[n + i]; zi = own[2 * n + i]; }
    REAL ax = 0, ay = 0, az = 0;

    for (int t = 0; t < n; t += BS) {
        const int j = t + threadIdx.x;
        if (j < n) {
            sx[threadIdx.x] = buf[j];
            sy[threadIdx.x] = buf[n + j];
            sz[threadIdx.x] = buf[2 * n + j];
            sm[threadIdx.x] = buf[3 * n + j];
        }
        __syncthreads();
        const int lim = min(BS, n - t);
        #pragma unroll 8
        for (int k = 0; k < lim; ++k) {
            const REAL dx = sx[k] - xi;
            const REAL dy = sy[k] - yi;
            const REAL dz = sz[k] - zi;
            const REAL r2 = dx * dx + dy * dy + dz * dz + eps2;
            const REAL inv = rsqrt(r2);
            const REAL s = sm[k] * inv * inv * inv;
            ax += dx * s; ay += dy * s; az += dz * s;
        }
        __syncthreads();
    }
    if (i < n) { acc[i] += ax; acc[n + i] += ay; acc[2 * n + i] += az; }
}
"""


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-N", "--nstars", type=int, default=1 << 20, help="łączna liczba gwiazd (podzielna przez p)")
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    ap.add_argument("--eps", type=float, default=1e-3, help="parametr zmiękczenia (>0)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--warmup", type=int, default=1, help="liczba rozgrzewkowych przebiegów")
    ap.add_argument("--repeat", type=int, default=3, help="liczba mierzonych przebiegów")
    ap.add_argument("--csv", default="results/results.csv", help="plik, do którego dopisywany jest wynik")
    ap.add_argument("--check", action="store_true",
                    help="diagnostyka: porównaj wynik każdego procesu z bezpośrednim obliczeniem bez pierścienia "
                         "i wypisz, które bloki odebrał proces w kolejnych krokach")
    ap.add_argument("--save", action="store_true",
                    help="zapisz przyspieszenia (3, N) do results/acc_sym_N<N>_P<p>.npy (obok pliku --csv) "
                         "do porównania z wersją sekwencyjną")
    return ap.parse_args()


def main():
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank, p = comm.Get_rank(), comm.Get_size()
    left, right = (rank - 1) % p, (rank + 1) % p
    k = p // 2  # liczba kroków pierścienia

    local = comm.Split_type(MPI.COMM_TYPE_SHARED)
    ngpu = cp.cuda.runtime.getDeviceCount()
    gpu = local.Get_rank() % ngpu
    cp.cuda.Device(gpu).use()

    N = args.nstars
    if N % p != 0:
        if rank == 0:
            print(f"BŁĄD: N={N} musi być podzielne przez p={p}", file=sys.stderr)
        comm.Abort(1)
    n = N // p
    dt = np.dtype(args.dtype)
    ctype = "double" if dt == np.float64 else "float"
    kernel = cp.RawKernel(f"#define REAL {ctype}\n#define BS {BS}\n" + KERNEL_SRC, "interact")
    eps2 = dt.type(args.eps ** 2)
    grid = ((n + BS - 1) // BS,)
    n32 = np.int32(n)

    # te same dane dla każdego p (i takie same jak w solution1 / sekwencyjnej), każdy proces bierze swój wycinek
    rng = np.random.default_rng(args.seed)
    pos = rng.uniform(-1.0, 1.0, size=(3, N))
    mass = rng.uniform(0.5, 1.5, size=N)
    sl = slice(rank * n, (rank + 1) * n)
    own_host = np.ascontiguousarray(np.vstack([pos[:, sl], mass[sl][None, :]]).astype(dt))  # (4, n)
    full_host = np.ascontiguousarray(np.vstack([pos, mass[None, :]]).astype(dt)) if args.check else None
    del pos, mass
    own = cp.asarray(own_host)              # własne gwiazdy na GPU
    d_buf = cp.empty_like(own)              # odebrane gwiazdy na GPU
    acc = cp.zeros((3, n), dtype=dt)        # akumulator własnych gwiazd
    d_racc = cp.zeros((3, n), dtype=dt)     # reakcja na odebrane gwiazdy (jeden krok)

    # bufory hosta (pinned): gwiazdy (4, n) i akumulatory przechodnie (3, n), po dwa do wymiany ról
    s_a, s_b = (cupyx.empty_pinned(own_host.shape, dtype=dt) for _ in range(2))
    t_a, t_b = (cupyx.empty_pinned((3, n), dtype=dt) for _ in range(2))
    racc_h = cupyx.empty_pinned((3, n), dtype=dt)
    back = cupyx.empty_pinned((3, n), dtype=dt)

    seen = []  # --check: właściciele kolejno przetwarzanych bloków

    def owner_of(buf):
        for b in range(p):
            if np.array_equal(full_host[:, b * n], buf[:, 0]):
                return b
        return -1

    def run():
        acc.fill(0)
        seen.clear()
        s_cur, s_nxt = s_a, s_b        # gwiazdy trzymanego bloku / bufor na kolejny
        t_cur, t_nxt = t_a, t_b        # jego akumulator przechodni / bufor na kolejny
        s_cur[...] = own_host
        t_cur[...] = 0
        sreq = treq = []
        if k > 0:   # etap 1: własny blok z zerowym akumulatorem -> lewy sąsiad
            sreq = [comm.Isend(s_cur, dest=left, tag=2), comm.Irecv(s_nxt, source=right, tag=2)]
            treq = [comm.Isend(t_cur, dest=left, tag=3), comm.Irecv(t_nxt, source=right, tag=3)]
        kernel(grid, (BS,), (own, own, acc, n32, eps2))
        if args.check:
            seen.append(rank)

        for s in range(1, k + 1):
            MPI.Request.Waitall(sreq)
            s_cur, s_nxt = s_nxt, s_cur            # odebrane gwiazdy stają się bieżące
            if s < k:                              # przekaż gwiazdy dalej od razu (nakłada się na GPU)
                sreq = [comm.Isend(s_cur, dest=left, tag=2 * (s + 1)),
                        comm.Irecv(s_nxt, source=right, tag=2 * (s + 1))]
            d_buf.set(s_cur)
            kernel(grid, (BS,), (own, d_buf, acc, n32, eps2))          # a_i od odebranych gwiazd
            half = (p % 2 == 0 and s == k)         # ostatni krok dla parzystego p: bez reakcji
            if not half:
                d_racc.fill(0)
                kernel(grid, (BS,), (d_buf, own, d_racc, n32, eps2))   # reakcja na odebrane gwiazdy
            MPI.Request.Waitall(treq)
            t_cur, t_nxt = t_nxt, t_cur            # odebrany akumulator przechodni bloku s_cur
            if not half:
                d_racc.get(out=racc_h)             # synchronizuje z GPU
                t_cur += racc_h
            if s < k:
                treq = [comm.Isend(t_cur, dest=left, tag=2 * (s + 1) + 1),
                        comm.Irecv(t_nxt, source=right, tag=2 * (s + 1) + 1)]
            if args.check:
                seen.append(owner_of(s_cur))

        if k > 0:   # akumulator przechodni wraca do właściciela bloku (rank+k)%p
            comm.Sendrecv(t_cur, dest=(rank + k) % p, recvbuf=back, source=(rank - k) % p)
            acc.__iadd__(cp.asarray(back))
        cp.cuda.Device().synchronize()

    def timed():
        cp.cuda.Device().synchronize()
        comm.Barrier()
        t0 = MPI.Wtime()
        run()
        comm.Barrier()
        return comm.allreduce(MPI.Wtime() - t0, op=MPI.MAX)

    for _ in range(args.warmup):
        timed()
    times = [timed() for _ in range(args.repeat)]

    if args.check:
        # wynik odniesienia: te same gwiazdy, ale wszystkie bloki liczone lokalnie, bez MPI
        ref = cp.zeros((3, n), dtype=dt)
        for b in range(p):
            d_buf.set(np.ascontiguousarray(full_host[:, b * n:(b + 1) * n]))
            kernel(grid, (BS,), (own, d_buf, ref, n32, eps2))
        cp.cuda.Device().synchronize()
        err = float(cp.abs(acc - ref).max() / cp.abs(ref).max())
        expected = [(rank + s) % p for s in range(k + 1)]
        info = (rank, os.uname().nodename, gpu, err, seen == expected, list(seen))
        for r in comm.gather(info, root=0) or []:
            print(f"[check] rank={r[0]} węzeł={r[1]} gpu={r[2]} błąd_wzgl={r[3]:.2e} "
                  f"bloki={r[5]} {'OK' if r[4] and r[3] < 1e-10 else 'BŁĄD'}", flush=True)

    if args.save:
        h_acc = np.ascontiguousarray(cp.asnumpy(acc))
        parts = np.empty((p, 3, n), dtype=h_acc.dtype) if rank == 0 else None
        comm.Gather(h_acc, parts, root=0)
        if rank == 0:
            out_dir = os.path.dirname(os.path.abspath(args.csv))
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"acc_sym_N{N}_P{p}.npy")
            np.save(path, parts.transpose(1, 0, 2).reshape(3, N))   # (3, N), kolumna = numer gwiazdy
            print("zapisano", path)

    # sumy kontrolne
    norm_sum = comm.allreduce(float(cp.sqrt((acc.astype(cp.float64) ** 2).sum(axis=0)).sum()), op=MPI.SUM)
    net = comm.allreduce(cp.asnumpy((acc.astype(cp.float64) * own[3].astype(cp.float64)).sum(axis=1)), op=MPI.SUM)
    net_norm = float(np.linalg.norm(net))

    if rank == 0:
        tmin, tmean = min(times), sum(times) / len(times)
        pairs = float(N) * N / tmin
        print(f"zadanie 2 (symetria): p={p} N={N} dtype={args.dtype} gpu/węzeł={ngpu} kroków pierścienia={k}")
        print(f"czas min={tmin:.4f}s średnia={tmean:.4f}s  ({pairs/1e9:.2f} mld par/s)")
        print(f"suma |a_i| = {norm_sum:.10e}   |sum m_i a_i| = {net_norm:.3e} (powinno być ~0)")
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        new = not os.path.exists(args.csv)
        with open(args.csv, "a") as f:
            if new:
                f.write("p,N,dtype,tmin,tmean,checksum,netforce\n")
            f.write(f"{p},{N},{args.dtype},{tmin:.6f},{tmean:.6f},{norm_sum:.12e},{net_norm:.6e}\n")


if __name__ == "__main__":
    main()
