#!/usr/bin/env python3
"""summarize_bench.py LOG [LOG ...] -- per-pump summary of remote_fast_blitz campaign logs (stdlib only).
Per pump: dt, tot, best/AF, kernel-column sums (T/P/Qi/B), outside = dt - sum(T), layers >= 80, iterations,
DH-active layers (n with #Ql > 0), Psflops p50/p90 for n >= 104, plus every WATCHER/CANDIDATE/Solution/ROTATE/Traceback line."""
import re, sys, statistics
RE_START = re.compile(r"\[START_BLITZ\] (\S+) \| dim=(\d+) seed=(\d+) .*?GH=([\d.]+) \| bkz60=([\d.]+)s init_best=([\d.]+).*?sched=\[([^\]]*)\]")
RE_DONE = re.compile(r"\[DONE #(\d+)/(\d+)\] dim=(\d+) s=(\d+) .*?@ d=(\d+)/(\d+) \| best=([\d.]+) \(rec=(\d+), AF=([\d.]+).*?dt=([\d.]+)s tot=([\d.]+)s")
RE_IT = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)")
RE_EVT = re.compile(r"WATCHER_RECORD_HIT|CANDIDATE_BLITZ|Solution:|BLITZ_EARLY_ROTATE|Traceback|Segmentation|SaturationError|WARNING:root:saturation|RECORD_REFRESH|SKIP_MID_SEED|\[CUDA_FLAGS\]")
def pct(v, q):
    if not v: return float("nan")
    s = sorted(v); return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]
for path in sys.argv[1:]:
    print(f"===== {path}")
    acc = None
    def new_acc():
        return {"T": 0.0, "P": 0.0, "Qi": 0.0, "B": 0.0, "layers": 0, "its": 0, "dh_n": set(), "ps104": [], "top_n": 0}
    acc = new_acc()
    for line in open(path, encoding="utf-8", errors="replace"):
        m = RE_START.search(line)
        if m:
            node, dim, seed, gh, bkz, ib, sched = m.groups()
            print(f"[SEED] {node} dim={dim} seed={seed} GH={gh} bkz60={bkz}s init_best={ib} sched=[{sched}]")
            acc = new_acc(); continue
        m = RE_IT.match(line)
        if m:
            n, it = int(m.group(1)), int(m.group(2)); ql = int(m.group(9))
            L, B, P, Qi, T = (float(m.group(i)) for i in range(14, 19))
            acc["T"] += T; acc["P"] += P; acc["Qi"] += Qi; acc["B"] += B; acc["its"] += 1
            if it == 0: acc["layers"] += 1
            if ql > 0: acc["dh_n"].add(n)
            acc["top_n"] = max(acc["top_n"], n)
            try:
                if n >= 104: acc["ps104"].append(float(m.group(19)))
            except ValueError: pass
            continue
        m = RE_DONE.search(line)
        if m:
            k, N, dim, seed, d, msd, best, rec, af, dt, tot = m.groups()
            dt = float(dt); out = dt - acc["T"]
            dh = sorted(acc["dh_n"])
            dh_s = (f"n={dh[0]}..{dh[-1]}" if dh else "none") if len(dh) != 1 else f"n={dh[0]}"
            ps = acc["ps104"]
            print(f"  [PUMP {k}/{N}] d={d}/{msd} dt={dt:7.1f}s tot={float(tot):7.1f}s best={best} AF={af} | "
                  f"sumT={acc['T']:6.1f} P={acc['P']:6.1f} Qi={acc['Qi']:6.1f} B={acc['B']:5.1f} outside={out:6.1f} | "
                  f"layers>=80={acc['layers']} its={acc['its']} DH-active:{dh_s}"
                  + (f" | Psflops(n>=104) p50={pct(ps,0.5):.0f} p90={pct(ps,0.9):.0f}" if ps else ""))
            acc = new_acc(); continue
        if RE_EVT.search(line):
            print("  [EVT] " + line.rstrip()[:200])
