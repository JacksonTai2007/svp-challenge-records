#!/usr/bin/env python3
"""
parse_gpu_sieve_log.py - summarize G6K-GPU gpu_sieve() per-iteration tables and nvidia-smi dmon output.

  python3 parse_gpu_sieve_log.py log      LOGFILE [LOGFILE ...] [--min-n 110] [--max-n 132] [--per-n]
  python3 parse_gpu_sieve_log.py compare  LEGACY.log OVERLAP.log [--min-n 110] [--max-n 132]
  python3 parse_gpu_sieve_log.py dmon     DMONFILE [DMONFILE ...] [--idle-threshold 5]
  python3 parse_gpu_sieve_log.py selftest

"log": parses rows of the table printed by kernel/gpu_sieve.cpp
    n It #B Bsize Bvar A/S lenbound s.i.len #Ql #Q2 #Q3 #nondup #replaced | L B P Qi T Psflops
  and tags them with the mode printed by the patched binary ("gpu_sieve: Qi overlap ON/OFF";
  unpatched binaries are reported as mode "unknown"). Prints per file: rows, sum/mean/median of
  B, P, Qi, T, mean #replaced, mean #nondup, mean Psflops, the share Qi/T, and the number of
  table-like lines that could NOT be parsed (never silently dropped).

  The C++ prints the 13 leading columns with `std::left << std::setw(w)` and NO separator, so a
  value that exactly fills its field (9-digit #Q2 / #nondup / #Ql at n=132, db=366M) is glued to the
  next column and whitespace splitting fails. The parser therefore slices the prefix by the exact
  field widths (4,4,7,7,7,9,9,9,9,9,9,9,9 -> '|' at offset 101) whenever the '|' is at offset 101,
  which is exact as long as no value overflows its field; whitespace splitting is only a fallback for
  lines whose '|' is elsewhere (e.g. logs with collapsed blanks), and anything else is counted.

"compare": per-n A/B table legacy vs overlap plus the stop rule of README section 9.7:
  the design is treated as CPU-bound (fall back / try streams_per_thread=2) when the overlap P column
  grows by more than the legacy Qi column at the same n, or Psflops drops by more than 5%; a
  #replaced ratio below 0.9 is flagged as a possible yield regression.

"dmon": averages the "sm" column of `nvidia-smi dmon -s u -d 1 [-o T]` output (GPU duty proxy) and
  reports the fraction of samples below --idle-threshold percent.

"selftest": emulates the exact C++ formatting (incl. glued 9-digit fields and an overflowing field)
  and checks the parser; exit code 0 on success.
"""
import argparse
import re
import statistics
import sys

# cumulative offsets of the 13 left-aligned fixed-width prefix fields (see gpu_sieve.cpp "performance overview")
PREFIX_OFFSETS = [0, 4, 8, 15, 22, 29, 38, 47, 56, 65, 74, 83, 92, 101]
PREFIX_COLS = ["n", "it", "nb", "bsize", "bvar", "a_s", "lenbound", "silen", "ql", "q2", "q3", "nondup", "replaced"]
TIMING_COLS = ["L", "B", "P", "Qi", "T", "psflops"]
TIMING_WIDTH = 8
INT_COLS = {"n", "it", "nb", "bsize", "ql", "q2", "q3", "nondup", "replaced"}
COLS = PREFIX_COLS + TIMING_COLS

MODE_RE = re.compile(r"gpu_sieve: Qi overlap (ON|OFF)")
# a line that looks like a table row (starts with three integers and contains the column separator)
TABLE_LIKE_RE = re.compile(r"^\s*\d+\s*\d+\s*\d+.*\|")


def _convert(name, text):
    text = text.strip()
    if not text:
        raise ValueError("empty field %s" % name)
    if name in INT_COLS:
        return int(text)
    return float(text)


def parse_row(line):
    """Return a dict of the 19 columns, or None if the line is not a (parsable) table row."""
    line = line.rstrip("\r\n")
    bar = line.find("|")
    if bar < 0:
        return None
    prefix, rest = line[:bar], line[bar + 1:]

    vals = None
    if bar == PREFIX_OFFSETS[-1]:
        # exact C++ layout: slicing is exact even when a value fills its whole field (no blank after it)
        sliced = [prefix[a:b] for a, b in zip(PREFIX_OFFSETS, PREFIX_OFFSETS[1:])]
        if all(s.strip() for s in sliced):
            vals = sliced
    if vals is None:
        toks = prefix.split()
        if len(toks) != len(PREFIX_COLS):
            return None
        vals = toks

    if rest.startswith(" "):
        rest = rest[1:]                      # the C++ prints "| " before the first timing field
    tvals = None
    if len(rest) == TIMING_WIDTH * len(TIMING_COLS):
        sliced = [rest[i * TIMING_WIDTH:(i + 1) * TIMING_WIDTH] for i in range(len(TIMING_COLS))]
        if all(s.strip() for s in sliced):
            tvals = sliced
    if tvals is None:
        toks = rest.split()
        if len(toks) != len(TIMING_COLS):
            return None
        tvals = toks

    row = {}
    try:
        for name, v in zip(PREFIX_COLS, vals):
            row[name] = _convert(name, v)
        for name, v in zip(TIMING_COLS, tvals):
            row[name] = _convert(name, v)
    except ValueError:
        return None
    return row


def parse_log(path, report=True):
    rows = []
    mode = "unknown"
    unparsed = []
    with open(path, "r", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            m = MODE_RE.search(line)
            if m:
                mode = m.group(1)
                continue
            row = parse_row(line)
            if row is None:
                if TABLE_LIKE_RE.match(line):
                    unparsed.append((lineno, line.rstrip("\r\n")))
                continue
            row["mode"] = mode
            rows.append(row)
    if report:
        if unparsed:
            print("  WARNING %s: %d table-like line(s) NOT parsed (shown: first 3):" % (path, len(unparsed)))
            for lineno, text in unparsed[:3]:
                print("    line %d: %s" % (lineno, text))
        else:
            print("  %s: %d rows parsed, 0 table-like lines dropped" % (path, len(rows)))
    return rows


def fmt_stats(rows, key):
    xs = [float(r[key]) for r in rows]
    if not xs:
        return "n/a"
    return "sum=%.1f mean=%.2f median=%.2f max=%.2f" % (sum(xs), statistics.mean(xs), statistics.median(xs), max(xs))


def summarize(rows, label):
    if not rows:
        print("  %s: no rows" % label)
        return
    sumT = sum(float(r["T"]) for r in rows)
    sumQi = sum(float(r["Qi"]) for r in rows)
    print("  %s: %d iterations, modes=%s" % (label, len(rows), sorted(set(r["mode"] for r in rows))))
    for key in ("B", "P", "Qi", "T"):
        print("    %-9s %s" % (key + " [s]", fmt_stats(rows, key)))
    print("    Qi/T      %.1f%%" % (100.0 * sumQi / sumT if sumT else 0.0))
    for key, name in (("replaced", "#replaced"), ("nondup", "#nondup"), ("q2", "#Q2"), ("ql", "#Ql"), ("psflops", "Psflops")):
        xs = [float(r[key]) for r in rows]
        print("    %-9s mean=%.0f median=%.0f max=%.0f" % (name, statistics.mean(xs), statistics.median(xs), max(xs)))
    rep = sum(float(r["replaced"]) for r in rows)
    nd = sum(float(r["nondup"]) for r in rows)
    if nd > 0:
        print("    accept    #replaced/#nondup = %.3f" % (rep / nd))


def in_range(r, args):
    return (args.min_n is None or r["n"] >= args.min_n) and (args.max_n is None or r["n"] <= args.max_n)


def cmd_log(args):
    for path in args.files:
        print("== %s ==" % path)
        rows = [r for r in parse_log(path) if in_range(r, args)]
        summarize(rows, "all n in range")
        if args.per_n:
            for n in sorted(set(r["n"] for r in rows)):
                summarize([r for r in rows if r["n"] == n], "n=%d" % n)


def _mean(rows, key):
    return statistics.mean(float(r[key]) for r in rows)


def cmd_compare(args):
    print("== legacy: %s ==" % args.legacy)
    leg = [r for r in parse_log(args.legacy) if in_range(r, args)]
    print("== overlap: %s ==" % args.overlap)
    ovl = [r for r in parse_log(args.overlap) if in_range(r, args)]
    modes_l = set(r["mode"] for r in leg)
    modes_o = set(r["mode"] for r in ovl)
    if modes_l - {"OFF", "unknown"} or modes_o - {"ON"}:
        print("  WARNING: mode tags do not match the file roles (legacy=%s overlap=%s); check G6K_QI_OVERLAP / loaded .so"
              % (sorted(modes_l), sorted(modes_o)))
    ns = sorted(set(r["n"] for r in leg) & set(r["n"] for r in ovl))
    if not ns:
        print("  no common n between the two logs")
        return 2
    print("  %4s %5s %5s | %8s %8s %7s | %7s %7s %7s | %7s %7s | %6s | %s" %
          ("n", "it_l", "it_o", "T_leg", "T_ovl", "dT%", "Qi_leg", "P_leg", "P_ovl", "Psf_l", "Psf_o", "rep_r", "verdict"))
    worst = []
    for n in ns:
        L = [r for r in leg if r["n"] == n]
        O = [r for r in ovl if r["n"] == n]
        T_l, T_o = _mean(L, "T"), _mean(O, "T")
        P_l, P_o = _mean(L, "P"), _mean(O, "P")
        Qi_l = _mean(L, "Qi")
        ps_l, ps_o = _mean(L, "psflops"), _mean(O, "psflops")
        rep_l, rep_o = _mean(L, "replaced"), _mean(O, "replaced")
        dT = 100.0 * (T_o - T_l) / T_l if T_l else 0.0
        ps_drop = 100.0 * (ps_l - ps_o) / ps_l if ps_l else 0.0
        rep_ratio = rep_o / rep_l if rep_l else float("nan")
        flags = []
        if P_o - P_l > Qi_l:
            flags.append("CPU-BOUND(P grows > legacy Qi)")
        if ps_drop > 5.0:
            flags.append("CPU-BOUND(Psflops -%.1f%%)" % ps_drop)
        if rep_ratio < 0.9:
            flags.append("YIELD(#replaced x%.2f)" % rep_ratio)
        if dT >= 0:
            flags.append("NO-GAIN")
        verdict = "OK" if not flags else "; ".join(flags)
        if flags:
            worst.append((n, verdict))
        print("  %4d %5d %5d | %8.2f %8.2f %+6.1f%% | %7.2f %7.2f %7.2f | %7.1f %7.1f | %6.2f | %s" %
              (n, len(L), len(O), T_l, T_o, dT, Qi_l, P_l, P_o, ps_l, ps_o, rep_ratio, verdict))
    if worst:
        print("  STOP RULE: %d of %d n-levels flagged -> treat the overlapped path as CPU-bound / regressed at those n;"
              " keep G6K_QI_OVERLAP unset (legacy) or try streams_per_thread=2 before further tuning." % (len(worst), len(ns)))
        return 1
    print("  STOP RULE: no n-level flagged (T lower, P growth <= legacy Qi, Psflops within 5%%, #replaced >= 0.9x) at %d n-levels." % len(ns))
    return 0


def cmd_dmon(args):
    for path in args.files:
        sm = []
        with open(path, "r", errors="replace") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                # with -o T: "HH:MM:SS gpu sm mem enc dec ..." ; without: "gpu sm mem ..."
                try:
                    if ":" in parts[0]:
                        val = parts[2]
                    else:
                        val = parts[1]
                    sm.append(float(val))
                except (IndexError, ValueError):
                    continue
        if not sm:
            print("== %s == no samples" % path)
            continue
        idle = sum(1 for x in sm if x < args.idle_threshold)
        print("== %s == samples=%d  mean sm%%=%.1f  median=%.1f  idle(<%g%%)=%.1f%%" %
              (path, len(sm), statistics.mean(sm), statistics.median(sm), args.idle_threshold, 100.0 * idle / len(sm)))


# ----------------------------------------------------------------------------- selftest
def emulate_row(n, it, nb, bsize, bvar, a_s, lenbound, silen, ql, q2, q3, nondup, replaced, L, B, P, Qi, T, ps):
    """Reproduce `std::left << std::setw(w)` output of gpu_sieve.cpp (pads right, never truncates)."""
    def w(s, width):
        return s.ljust(width)
    prefix = (w(str(n), 4) + w(str(it), 4) + w(str(nb), 7) + w(str(bsize), 7) + w("%.0f" % bvar, 7) +
              w("%.2f" % a_s, 9) + w("%.3f" % lenbound, 9) + w("%.3f" % silen, 9) +
              w(str(ql), 9) + w(str(q2), 9) + w(str(q3), 9) + w(str(nondup), 9) + w(str(replaced), 9))
    return prefix + "| " + "".join(w("%.2f" % x, 8) for x in (L, B, P, Qi, T, ps))


def cmd_selftest(args):
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  PASS " if cond else "  FAIL ") + msg)
        ok = ok and cond

    # 1. real low-dim row (fields < 9 digits, blanks everywhere)
    real = "80  0   64     10815  1616   0.63     1.500    1.337    0        127715   7898     0        96830    | 0.00    0.01    0.02    0.12    0.15    37.05   "
    r = parse_row(real)
    check(r is not None and r["n"] == 80 and r["nb"] == 64 and r["q2"] == 127715 and r["replaced"] == 96830
          and abs(r["T"] - 0.15) < 1e-9 and abs(r["psflops"] - 37.05) < 1e-9, "real low-dim row")
    # 2. n=132 row with 9-digit #Ql/#Q2/#nondup glued to their neighbours (the reviewer's case)
    glued = emulate_row(132, 7, 38912, 37620, 1234, 1.00, 1.012, 0.996, 123456789, 109800000, 3000000, 100000000, 36600000,
                        0.95, 41.03, 76.44, 0.01, 118.9, 121.3)
    check(glued.find("|") == 101 and "1234567891098000003000000" in glued, "emulated row has the glued layout")
    r = parse_row(glued)
    check(r is not None and r["ql"] == 123456789 and r["q2"] == 109800000 and r["q3"] == 3000000
          and r["nondup"] == 100000000 and r["replaced"] == 36600000 and r["bsize"] == 37620
          and abs(r["P"] - 76.44) < 1e-9 and abs(r["T"] - 118.9) < 1e-9, "glued 9-digit fields parsed exactly")
    check(len(glued.split("|")[0].split()) != 13, "whitespace splitting really fails on the glued row (so the fix matters)")
    # 3. timing field exactly 8 chars glued to its neighbour (T=12345.67) is still parsed by fixed widths
    big = emulate_row(120, 3, 20480, 17000, 900, 1.00, 1.1, 1.0, 0, 5000000, 10000, 4000000, 2000000, 0.1, 10.5, 18.2, 3.3, 12345.67, 88.8)
    r = parse_row(big)
    check(r is not None and abs(r["T"] - 12345.67) < 1e-9 and abs(r["psflops"] - 88.8) < 1e-9, "8-char timing field parsed")
    # 4. an overflowing prefix field (it=12345 in setw(4)) shifts the '|' -> not parsable -> must be reported, not dropped silently
    over = emulate_row(132, 12345, 38912, 37620, 1234, 1.00, 1.012, 0.996, 1, 2, 3, 4, 5, 0.9, 41.0, 76.0, 0.0, 118.0, 121.0)
    check(parse_row(over) is None and TABLE_LIKE_RE.match(over) is not None, "overflowing field -> None and counted as table-like")
    # 5. collapsed blanks (e.g. a log post-processed with tr -s ' ') still parse through the whitespace fallback
    collapsed = re.sub(r" +", " ", real)
    r = parse_row(collapsed)
    check(r is not None and r["q2"] == 127715 and abs(r["psflops"] - 37.05) < 1e-9, "collapsed-blank row parsed via fallback")
    # 6. header / mode lines are not rows
    check(parse_row("n   It  #B     Bsize  Bvar   A/S      lenbound s.i.len  #Ql      #Q2      #Q3      #nondup  #replaced| L       B       P       Qi      T       Psflops") is None, "header line ignored")
    check(parse_row("gpu_sieve: Qi overlap ON (G6K_QI_OVERLAP=1)") is None, "mode line ignored")
    print("selftest %s" % ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("log")
    p.add_argument("files", nargs="+")
    p.add_argument("--min-n", type=int, default=None)
    p.add_argument("--max-n", type=int, default=None)
    p.add_argument("--per-n", action="store_true")
    p.set_defaults(func=cmd_log)
    c = sub.add_parser("compare")
    c.add_argument("legacy")
    c.add_argument("overlap")
    c.add_argument("--min-n", type=int, default=None)
    c.add_argument("--max-n", type=int, default=None)
    c.set_defaults(func=cmd_compare)
    d = sub.add_parser("dmon")
    d.add_argument("files", nargs="+")
    d.add_argument("--idle-threshold", type=float, default=5.0)
    d.set_defaults(func=cmd_dmon)
    s = sub.add_parser("selftest")
    s.set_defaults(func=cmd_selftest)
    args = ap.parse_args()
    rc = args.func(args)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
