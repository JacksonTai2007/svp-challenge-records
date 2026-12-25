#!/usr/bin/env python3
"""
shadow_gate.py - numeric PASS/FAIL gate for the int8 IMMA shadow mode (G6K_P_INT8_MODE=2).

The patched GPUStreamGeneral::P_int8_shadow_compare prints, every G6K_P_INT8_REPORT buckets, one line of
CUMULATIVE (process-lifetime) counters:

  [int8-shadow] n=132 VECDIM=160 buckets=256 half(res=.. true=.. fp=.. ovf=..) int8(res=.. true=.. fp=.. ovf=..) both=..
                missed_by_int8=..% gained_by_int8=..% int8_fp_frac=..% res_ratio=..

  half/int8 res  = candidates returned by the fp16 / int8 kernel (capped at VECNUM)
  true           = candidates whose exact fp32 length (kernel_postprocess) is < lenbound
  fp             = candidates with exact length >= lenbound
  both           = true candidates found by BOTH kernels (same unordered index pair)
  ovf            = buckets whose result counter exceeded VECNUM (silent truncation)

This script attributes the per-interval DELTAS of those counters to the VECDIM printed on the line (the two template
instantiations kernel_triple_sieve_int8<128,*> and <160,*> are distinct code and must be gated separately), sums them
per VECDIM over all given logs, and PASSES only if for every VECDIM (all seen, or the ones listed with --expect-vecdim):

    missed_by_int8 = (half_true - both) / half_true * 100  <  --max-missed      (default 1.0 %)
    int8 ovf                                                <= --max-ovf        (default 0 buckets)
    half_true                                               >= --min-true       (default 1000 true pairs; smaller samples
                                                                                 cannot resolve a 1 % miss rate)

A VECDIM listed in --expect-vecdim but absent from the logs is a FAIL (exit 2).  Counter resets (a new process writes
to the same log) are detected by a decreasing 'buckets' value.  Lines that straddle a VECDIM change (the sieve moving
from n<=128 to n>=129 inside one report interval) attribute at most G6K_P_INT8_REPORT buckets to the wrong VECDIM; with
the default 256-bucket period that is negligible against the thousands of buckets of a layer.

usage:
  python3 shadow_gate.py LOG [LOG ...] [--expect-vecdim 128 160] [--max-missed 1.0] [--max-ovf 0] [--min-true 1000] [--json OUT]
  python3 shadow_gate.py --selftest
exit code: 0 = PASS, 1 = FAIL (a gate violated), 2 = no usable line / expected VECDIM missing / bad input
"""
import argparse
import json
import math
import re
import sys

LINE_RE = re.compile(
    r"\[int8-shadow\]\s+n=(?P<n>\d+)\s+VECDIM=(?P<vecdim>\d+)\s+buckets=(?P<buckets>\d+)\s+"
    r"half\(res=(?P<hres>\d+)\s+true=(?P<htrue>\d+)\s+fp=(?P<hfp>\d+)\s+ovf=(?P<hovf>\d+)\)\s+"
    r"int8\(res=(?P<ires>\d+)\s+true=(?P<itrue>\d+)\s+fp=(?P<ifp>\d+)\s+ovf=(?P<iovf>\d+)\)\s+"
    r"both=(?P<both>\d+)"
)
COUNTERS = ["buckets", "hres", "htrue", "hfp", "hovf", "ires", "itrue", "ifp", "iovf", "both"]


def parse_lines(text):
    """Yield (n, vecdim, dict of cumulative counters) for every shadow line, in file order."""
    for line in text.splitlines():
        m = LINE_RE.search(line)
        if not m:
            continue
        vals = {k: int(m.group(k)) for k in COUNTERS}
        yield int(m.group("n")), int(m.group("vecdim")), vals


def aggregate(texts):
    """Per-VECDIM sums of the per-interval deltas over all logs. Returns (per_vecdim dict, n_lines, n_resets)."""
    per = {}
    n_lines = 0
    n_resets = 0
    for text in texts:
        prev = {k: 0 for k in COUNTERS}
        for n, vecdim, cur in parse_lines(text):
            n_lines += 1
            if cur["buckets"] < prev["buckets"]:
                # a new process started writing into this log: the counters restarted from zero
                n_resets += 1
                prev = {k: 0 for k in COUNTERS}
            delta = {k: cur[k] - prev[k] for k in COUNTERS}
            if any(v < 0 for v in delta.values()):
                # cumulative counters never decrease inside one process; treat as a reset as well
                n_resets += 1
                delta = dict(cur)
            acc = per.setdefault(vecdim, {k: 0 for k in COUNTERS})
            for k in COUNTERS:
                acc[k] += delta[k]
            acc.setdefault("n_seen", set()).add(n)
            prev = cur
    return per, n_lines, n_resets


def evaluate(per, max_missed, max_ovf, min_true, expect):
    rows = []
    ok_all = True
    vecdims = sorted(set(per) | set(expect or []))
    for vd in vecdims:
        if vd not in per:
            rows.append({"vecdim": vd, "status": "MISSING", "reason": "no [int8-shadow] line with this VECDIM"})
            ok_all = False
            continue
        a = per[vd]
        ht, it, bt = a["htrue"], a["itrue"], a["both"]
        missed = (100.0 * (ht - bt) / ht) if ht > 0 else float("nan")
        gained = (100.0 * (it - bt) / ht) if ht > 0 else float("nan")
        fp_frac = (100.0 * a["ifp"] / a["ires"]) if a["ires"] > 0 else float("nan")
        res_ratio = (a["ires"] / a["hres"]) if a["hres"] > 0 else float("nan")
        reasons = []
        if ht < min_true:
            reasons.append(f"half_true={ht} < min_true={min_true} (sample too small)")
        if not (ht > 0 and missed < max_missed):
            reasons.append(f"missed_by_int8={missed:.3f}% >= {max_missed}%")
        if a["iovf"] > max_ovf:
            reasons.append(f"int8 ovf={a['iovf']} > {max_ovf}")
        status = "PASS" if not reasons else "FAIL"
        ok_all = ok_all and status == "PASS"
        rows.append({
            "vecdim": vd, "status": status, "reason": "; ".join(reasons),
            "n_seen": sorted(a.get("n_seen", [])), "buckets": a["buckets"],
            "half_res": a["hres"], "half_true": ht, "half_fp": a["hfp"], "half_ovf": a["hovf"],
            "int8_res": a["ires"], "int8_true": it, "int8_fp": a["ifp"], "int8_ovf": a["iovf"], "both": bt,
            "missed_by_int8_pct": None if math.isnan(missed) else round(missed, 4),
            "gained_by_int8_pct": None if math.isnan(gained) else round(gained, 4),
            "int8_fp_frac_pct": None if math.isnan(fp_frac) else round(fp_frac, 3),
            "res_ratio": None if math.isnan(res_ratio) else round(res_ratio, 4),
        })
    return ok_all, rows


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def selftest():
    # two processes in one log (counter reset), VECDIM 128 then 160, one straddling interval
    log = "\n".join([
        "junk line",
        "[int8-shadow] n=118 VECDIM=128 buckets=256 half(res=1000 true=900 fp=100 ovf=0) int8(res=1300 true=905 fp=395 ovf=0) both=899 missed_by_int8=0.111111% gained_by_int8=0.666667% int8_fp_frac=30.3846% res_ratio=1.3",
        "[int8-shadow] n=120 VECDIM=128 buckets=512 half(res=2000 true=1800 fp=200 ovf=0) int8(res=2600 true=1810 fp=790 ovf=0) both=1798 missed_by_int8=0.111111% gained_by_int8=0.666667% int8_fp_frac=30.3846% res_ratio=1.3",
        "[int8-shadow] n=129 VECDIM=160 buckets=768 half(res=3000 true=2800 fp=200 ovf=0) int8(res=3900 true=2812 fp=1088 ovf=0) both=2794 missed_by_int8=0.214286% gained_by_int8=0.642857% int8_fp_frac=27.8974% res_ratio=1.3",
        "[int8-shadow] n=129 VECDIM=160 buckets=1024 half(res=4000 true=3800 fp=200 ovf=0) int8(res=5200 true=3812 fp=1388 ovf=1) both=3790 missed_by_int8=0.263158% gained_by_int8=0.315789% int8_fp_frac=26.6923% res_ratio=1.3",
        # second process (reset): VECDIM 128 with a bad miss rate
        "[int8-shadow] n=110 VECDIM=128 buckets=256 half(res=500 true=400 fp=100 ovf=0) int8(res=600 true=380 fp=220 ovf=0) both=380 missed_by_int8=5% gained_by_int8=0% int8_fp_frac=36.6667% res_ratio=1.2",
    ])
    per, n_lines, n_resets = aggregate([log])
    assert n_lines == 5 and n_resets == 1, (n_lines, n_resets)
    a128, a160 = per[128], per[160]
    assert a128["htrue"] == 1800 + 400 and a128["both"] == 1798 + 380, a128
    assert a160["htrue"] == 2000 and a160["both"] == 1992 and a160["itrue"] == 2002 and a160["iovf"] == 1, a160
    ok, rows = evaluate(per, 1.0, 0, 1000, [128, 160])
    by = {r["vecdim"]: r for r in rows}
    assert by[128]["status"] == "FAIL" and "missed_by_int8" in by[128]["reason"], by[128]
    assert by[160]["status"] == "FAIL" and "ovf" in by[160]["reason"], by[160]
    assert not ok
    ok2, rows2 = evaluate({128: a128, 160: a160}, 1.0, 1, 1000, [160])
    assert ok2 is False  # 128 still present and failing -> all seen VECDIMs are gated
    ok3, rows3 = evaluate({160: a160}, 1.0, 1, 1000, [160])
    assert ok3 is True, rows3
    ok4, rows4 = evaluate({160: a160}, 1.0, 1, 1000, [96, 160])
    assert ok4 is False and any(r["status"] == "MISSING" for r in rows4)
    print("shadow_gate selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*", help="stderr logs of runs with G6K_P_INT8_MODE=2")
    ap.add_argument("--expect-vecdim", type=int, nargs="*", default=[], help="VECDIMs that MUST be present (e.g. 128 160)")
    ap.add_argument("--max-missed", type=float, default=1.0, help="max missed_by_int8 in percent (default 1.0)")
    ap.add_argument("--max-ovf", type=int, default=0, help="max number of int8 result-overflow buckets (default 0)")
    ap.add_argument("--min-true", type=int, default=1000, help="min half_true pairs per VECDIM for a meaningful gate (default 1000)")
    ap.add_argument("--json", type=str, default=None, help="write the per-VECDIM table as JSON to this path")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.logs:
        ap.error("no logs given")
    texts = []
    for p in args.logs:
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                texts.append(fh.read())
        except OSError as e:
            print(f"SHADOW_GATE: cannot read {p}: {e}")
            return 2
    per, n_lines, n_resets = aggregate(texts)
    if n_lines == 0:
        print("SHADOW_GATE: FAIL (no '[int8-shadow]' line found: was the library built with -DG6K_P_INT8 and run with "
              "G6K_P_INT8_MODE=2 and G6K_P_INT8_REPORT>0 ?)")
        return 2
    ok, rows = evaluate(per, args.max_missed, args.max_ovf, args.min_true, args.expect_vecdim)
    print(f"shadow lines: {n_lines}   counter resets (new processes): {n_resets}   "
          f"gates: missed<{args.max_missed}%  int8_ovf<={args.max_ovf}  half_true>={args.min_true}")
    print(f"{'VECDIM':>6} {'status':>7} {'buckets':>8} {'half_true':>10} {'int8_true':>10} {'both':>10} "
          f"{'missed%':>8} {'gained%':>8} {'fp_frac%':>9} {'res_ratio':>9} {'int8_ovf':>8}  n")
    for r in rows:
        if r["status"] == "MISSING":
            print(f"{r['vecdim']:>6} {r['status']:>7}  {r['reason']}")
            continue
        print(f"{r['vecdim']:>6} {r['status']:>7} {r['buckets']:>8} {r['half_true']:>10} {r['int8_true']:>10} {r['both']:>10} "
              f"{fmt(r['missed_by_int8_pct']):>8} {fmt(r['gained_by_int8_pct']):>8} {fmt(r['int8_fp_frac_pct'],2):>9} "
              f"{fmt(r['res_ratio'],3):>9} {r['int8_ovf']:>8}  {r['n_seen'][0]}..{r['n_seen'][-1]}"
              + (f"   <- {r['reason']}" if r["reason"] else ""))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"pass": ok, "lines": n_lines, "resets": n_resets, "rows": rows,
                       "gates": {"max_missed_pct": args.max_missed, "max_ovf": args.max_ovf, "min_true": args.min_true}},
                      fh, indent=2)
    missing = any(r["status"] == "MISSING" for r in rows)
    print("SHADOW_GATE: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else (2 if missing else 1)


if __name__ == "__main__":
    sys.exit(main())
