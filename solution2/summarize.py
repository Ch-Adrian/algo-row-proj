#!/usr/bin/env python3
"""Przyspieszenie S=T(1)/T(p), efektywność E=S/p oraz zgodność sum kontrolnych między różnymi p."""
import os
import sys
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "results/results.csv"
df = pd.read_csv(src)
out = []
for (N, dt), g in df.groupby(["N", "dtype"]):
    g = g.sort_values("p").drop_duplicates("p", keep="last")
    if (g.p == 1).any():
        t1 = float(g[g.p == 1].tmin.iloc[0])
        g = g.assign(speedup=t1 / g.tmin, efficiency=t1 / g.tmin / g.p)
    ref = float(g.checksum.iloc[0])
    g = g.assign(rel_diff_checksum=(g.checksum - ref).abs() / abs(ref))
    out.append(g)

res = pd.concat(out)
cols = ["N", "dtype", "p", "tmin", "speedup", "efficiency", "rel_diff_checksum"]
pd.set_option("display.width", 160)
print(res[[c for c in cols if c in res.columns]].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
out_dir = os.path.dirname(os.path.abspath(src))
res.to_csv(os.path.join(out_dir, "summary_" + os.path.basename(src)), index=False)
