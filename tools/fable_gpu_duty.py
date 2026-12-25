#!/usr/bin/env python3
"""
Fable helper (read-only): tools/fable_gpu_duty.py  <campaign.log | ->

Parses a G6K-GPU-Tensor campaign log (the per-iteration lines printed by kernel/gpu_sieve.cpp for n >= 80:
  n It #B Bsize Bvar A/S lenbound s.i.len #Ql #Q2 #Q3 #nondup #replaced | L B P Qi T Psflops
and the solver's "[DONE #k] d=... dt=...s" lines) and reports where wall time goes:
  * per sieving dimension n: iterations, total T, B (bucketing, GPU ~90% busy), P (processing, GPU 100%),
    Qi (CPU-only queue insertion, GPU idle), estimated GPU duty = (P + 0.9*B)/T, lift/sieve queue ratio,
    tensor throughput (Psflops = bucket.size^2 * ceil(n/32)*32 / P -> TMAC/s)
  * per-pump wall time dt(d) and the fitted growth exponent alpha (T ~ 2^(alpha*d)).

Typical use (no SSH side effects): copy the log locally first, e.g.
  python cluster/bootstrap_colab_node.py --node Node-01 --cmd "cat /opt/svp_work/campaign.log" > %TEMP%\\n01.log
  python -I tools/fable_gpu_duty.py %TEMP%\\n01.log
"""
from __future__ import annotations

import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

STATS_RE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*\|"
    r"\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)"
)
DONE_RE = re.compile(r"\[DONE #(\d+)(?:/\d+)?\].*?d=(\d+).*?dt=([\d.]+)s")


def parse(text: str):
    per_n: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    pumps: List[Tuple[int, float]] = []
    for line in text.splitlines():
        m = STATS_RE.match(line)
        if m:
            g = m.groups()
            n = int(g[0])
            d = per_n[n]
            d["iters"] += 1
            d["Ql"] += int(g[8])
            d["Q2"] += int(g[9])
            d["replaced"] += int(g[12])
            d["B"] += float(g[14])
            d["P"] += float(g[15])
            d["Qi"] += float(g[16])
            d["T"] += float(g[17])
            d["Psflops_sum"] += float(g[18])
            continue
        m = DONE_RE.search(line)
        if m:
            pumps.append((int(m.group(2)), float(m.group(3))))
    return per_n, pumps


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    src = sys.argv[1]
    text = sys.stdin.read() if src == "-" else Path(src).read_text(encoding="utf-8", errors="replace")
    per_n, pumps = parse(text)

    print("per sieving dimension (all sieves found in the log):")
    print("   n  iters      T(s)   B%    P%   Qi%  GPUduty  Ql/Q2  TMAC/s  replaced/it")
    tot = defaultdict(float)
    for n in sorted(per_n):
        d = per_n[n]
        T = d["T"] or 1e-9
        duty = (d["P"] + 0.9 * d["B"]) / T
        print(f"  {n:3d} {int(d['iters']):6d} {d['T']:9.0f} {100*d['B']/T:5.1f} {100*d['P']/T:5.1f} {100*d['Qi']/T:5.1f}"
              f"   {100*duty:5.1f}%  {d['Ql']/max(1,d['Q2']):5.2f}  {d['Psflops_sum']/max(1,d['iters']):6.1f}  {d['replaced']/max(1,d['iters']):11.3g}")
        for k in ("T", "B", "P", "Qi"):
            tot[k] += d[k]
    if tot["T"]:
        print(f"  ALL   T={tot['T']:.0f}s  B={100*tot['B']/tot['T']:.1f}%  P={100*tot['P']/tot['T']:.1f}%  Qi={100*tot['Qi']/tot['T']:.1f}%"
              f"  -> GPU duty inside sieve loops ~ {100*(tot['P']+0.9*tot['B'])/tot['T']:.1f}%")

    if pumps:
        print("\nper-pump wall time:")
        for d, dt in pumps:
            print(f"  d={d:3d}  dt={dt:8.1f}s")
        pts = [(d, dt) for d, dt in pumps if d >= 100 and dt > 0]
        if len({d for d, _ in pts}) >= 2:
            xs = [d for d, _ in pts]
            ys = [math.log2(dt) for _, dt in pts]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            den = sum((x - mx) ** 2 for x in xs) or 1e-9
            print(f"  fitted alpha (T ~ 2^(alpha*d), d>=100): {num/den:.3f}  -> x{2**(num/den):.3f} per dimension")
    return 0


if __name__ == "__main__":
    sys.exit(main())
