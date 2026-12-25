#!/usr/bin/env bash
# =============================================================================
# fable_bgj_bench.sh -- node-side, end-to-end KNOWN-ANSWER benchmark of the
# competitor engine BGJ-Sieve-GPU (virtualsecureplatform fork, record-holder
# branch perf/a100-2gpu-1TB, pinned commit b1733d6) on ONE Colab node:
# A100-SXM4-80GB, 167 GiB RAM, 12 vCPU, NVMe scratch at /mnt/local-scratch.
#
# Known answer: SVP Challenge dim 145 / seed 300955 -> norm 3016
# (||v||^2 = 9094428, exact 3015.6969, AF 0.99437), found by our own
# G6K-GPU-Tensor blitz at sieve dim 120 after 6.14 h on half an A100
# (dual-process slot).  PASS == BGJ finds a lattice vector with
# ||v|| <= KNOWN_NORM_INT (3016), i.e. ||v||^2 <= 3016^2 = 9096256 (any
# HoF-equivalent norm-3016 answer); exact_match (||v||^2 <= 9094428) is
# reported alongside.  Membership is re-verified against the raw lattice.
#
# Pipeline (idempotent stages, marker files under $BGJ_WORK/markers):
#   build       clone pinned commit -> patch config.h thread counts (12 vCPU)
#               -> make src + app/hd_sieve for 1 GPU (sm_80) -> manifest
#   lattice     svp_gen_ntl930 --dim 145 --seed 300955  (+ canonical sha256
#               check against the official generator.php copy)
#   preprocess  fplll LLL + pruned BKZ-60 (8 loops)   [fplll CLI, else fpylll]
#   bkz         hd_sieve --task bkz stages  BSD:D4F:JUMP  with --BDH 0
#   sieve       hd_sieve --task sieve --TSD $BGJ_TSD --MLD $BGJ_MLD  (60 -> TSD)
#   dh          hd_sieve --task dh --POS 0  (dh_final on a copy of the pool)
#   (auto)      if still FAIL: resume sieve TSD -> BGJ_TSD2, second dh pass
#   report      parse logs -> wall/stage, peak RSS, pool size, best norm,
#               membership check, PASS/FAIL line (exit 0 = PASS, 3 = FAIL)
#
# Usage:
#   bash fable_bgj_bench.sh [all|plan|build|lattice|preprocess|bkz|sieve|dh|report]
#   Run it detached:  tmux new -d -s bgj_bench 'bash fable_bgj_bench.sh all \
#                       > /opt/svp_work/bgj_bench.out 2>&1'
#   BGJ_DRY_RUN=1 prints every heavy command instead of running it.
#   BGJ_FORCE=1   ignores stage markers (re-runs stages).
# Everything configurable below can be overridden from the environment.
# =============================================================================
set -euo pipefail

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
DIM=${DIM:-145}
SEED=${SEED:-300955}
KNOWN_NORM2=${KNOWN_NORM2:-9094428}            # ||v||^2 of our verified answer (drives the exact_match flag only)
KNOWN_NORM_INT=${KNOWN_NORM_INT:-3016}         # PASS gate: ||v|| <= 3016  <=>  ||v||^2 <= 3016^2 = 9096256 (HoF integer-norm criterion)
KNOWN_NORM_INT2=$(( KNOWN_NORM_INT * KNOWN_NORM_INT ))
PREV_RECORD_NORM=${PREV_RECORD_NORM:-3035}     # HoF record before our win (context)
# sha256 over the canonical text of the official generator.php lattice
# (rows joined by '\n', ints by ' ', trailing '\n'); empty string disables check
LATTICE_CANON_SHA256=${LATTICE_CANON_SHA256:-f1e06298fb1a53e1a41e79ba4f66de81faf7e1dfdb537307e71a6d08e3caa4e5}

BGJ_ROOT=${BGJ_ROOT:-/opt/svp_stack/bgj-gpu}
BGJ_SRC=${BGJ_SRC:-$BGJ_ROOT/BGJ-Sieve-GPU}
BGJ_BIN=${BGJ_BIN:-$BGJ_ROOT/bin/hd_sieve}
BGJ_REPO_URL=${BGJ_REPO_URL:-https://github.com/virtualsecureplatform/BGJ-Sieve-GPU.git}
BGJ_BRANCH=${BGJ_BRANCH:-perf/a100-2gpu-1TB}
BGJ_COMMIT=${BGJ_COMMIT:-b1733d6c8fca97d3c49240573d1bdde5d22ba0d4}

if [[ -d /mnt/local-scratch ]]; then _default_scratch=/mnt/local-scratch; else _default_scratch=/opt/svp_work; fi
BGJ_SCRATCH=${BGJ_SCRATCH:-$_default_scratch}
BGJ_WORK=${BGJ_WORK:-$BGJ_SCRATCH/bgj_bench/dim${DIM}_seed${SEED}}

GEN_BIN=${GEN_BIN:-/opt/svp_stack/local/bin/svp_gen_ntl930}
SVP_ACTIVATE=${SVP_ACTIVATE:-/opt/svp_stack/activate.sh}
VENV_PY=${VENV_PY:-/opt/svp_stack/venv/bin/python}
PY3=${PY3:-python3}
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
CUARCH=${CUARCH:--gencode arch=compute_80,code=sm_80}
BUILD_JOBS=${BUILD_JOBS:-$(nproc)}
BGJ_PREPROCESS_BACKEND=${BGJ_PREPROCESS_BACKEND:-auto}   # auto|cli|fpylll
BGJ_BKZ_BETA=${BGJ_BKZ_BETA:-60}
BGJ_BKZ_LOOPS=${BGJ_BKZ_LOOPS:-8}

# compile-time cache caps (config.h values are #ifndef-guarded -> plain -D)
BGJ_PWC_GB=${BGJ_PWC_GB:-96}        # pool cache cap; CSD 130 pool (~93 GiB) is this node's physical limit
BGJ_BWC_GB=${BGJ_BWC_GB:-64}        # host bucket cache cap (also BWC_SSD_SLIMIT in the 1TB profile)
BGJ_SWC_GB=${BGJ_SWC_GB:-16}        # solution cache
BGJ_HOST_VEC_MAX_DIM=${BGJ_HOST_VEC_MAX_DIM:-144}   # host slot = dim+14 B -> 158 B/vector
BGJ_FILTER_TASK_VECS=${BGJ_FILTER_TASK_VECS:-524288}

# runtime caches in GiB; pinned at process start: RSS ~= ARENA + BWC (+ ~10-15 GiB staging)
# (record holder's BSD-100 BKZ tour filled a 64 GiB bucket cache even with a 5.6M-vector pool,
#  so the BKZ stages get 48 GiB of bucket cache; the sieve/dh pools here are <= 20 GiB)
BGJ_BKZ_ARENA_GB=${BGJ_BKZ_ARENA_GB:-24};     BGJ_BKZ_BWC_GB=${BGJ_BKZ_BWC_GB:-48}
BGJ_SIEVE_ARENA_GB=${BGJ_SIEVE_ARENA_GB:-48}; BGJ_SIEVE_PWC_GB=${BGJ_SIEVE_PWC_GB:-48}; BGJ_SIEVE_BWC_GB=${BGJ_SIEVE_BWC_GB:-32}
BGJ_DH_ARENA_GB=${BGJ_DH_ARENA_GB:-48};       BGJ_DH_BWC_GB=${BGJ_DH_BWC_GB:-24}
BGJ_BWC_SSD_GB=${BGJ_BWC_SSD_GB:-64}          # total bucket storage budget (auto-capped to 2.5x pool bytes by the engine)

# CPU threads for the 6C/12T host (multiples of gpu_num=1)
BGJ_REDUCER_THREADS=${BGJ_REDUCER_THREADS:-6}
BGJ_BUCKET_THREADS=${BGJ_BUCKET_THREADS:-6}
BGJ_POOL_THREADS=${BGJ_POOL_THREADS:-12}

# schedule: record-holder SVP-165 recipe stages (block = BSD + D4F -> 124, 134);
# add "116:26:7" for the third (BKZ-142) stage if time allows
BGJ_BKZ_STAGES=${BGJ_BKZ_STAGES:-"100:24:6 108:26:6"}
BGJ_TSD=${BGJ_TSD:-120}            # progressive sieve target (== G6K baseline sieve dim 120, ESD 25 for dh)
BGJ_TSD2=${BGJ_TSD2:-122}          # continuation target if the first dh pass misses (0 = disabled)
BGJ_MLD=${BGJ_MLD:-112}            # show_min_lift from this CSD on (cheap for 10^7-10^8 pools)
BGJ_DH_MAXTIME=${BGJ_DH_MAXTIME:-2700}   # seconds; dh_final max_time (0 = unlimited)
BGJ_SIEVE_SEED=${BGJ_SIEVE_SEED:-0}
BGJ_GPU_NATIVE_BWC=${BGJ_GPU_NATIVE_BWC:-0}   # 1 = buckets resident in HBM (experiment; H200 path)
BGJ_HBM_BWC_GB=${BGJ_HBM_BWC_GB:-0}           # e.g. 24 together with BGJ_GPU_NATIVE_BWC=1

# guards / timeouts (seconds)
BGJ_RAM_LIMIT_GB=${BGJ_RAM_LIMIT_GB:-148}         # watchdog kills hd_sieve above this RSS
BGJ_MIN_FREE_RAM_GB=${BGJ_MIN_FREE_RAM_GB:-120}
BGJ_MIN_FREE_SCRATCH_GB=${BGJ_MIN_FREE_SCRATCH_GB:-80}
BGJ_T_BUILD=${BGJ_T_BUILD:-3600}
BGJ_T_PRE=${BGJ_T_PRE:-2400}
BGJ_T_BKZ=${BGJ_T_BKZ:-14400}
BGJ_T_SIEVE=${BGJ_T_SIEVE:-10800}
BGJ_DRY_RUN=${BGJ_DRY_RUN:-0}
BGJ_FORCE=${BGJ_FORCE:-0}
BGJ_ALLOW_SHARED_GPU=${BGJ_ALLOW_SHARED_GPU:-0}

CPPFLAGS_BGJ="-DHD_A100X2_1TB_CACHE_PROFILE=1 -DHD_GPU_NUM=1 -DPOOL_HOST_VEC_MAX_DIM=${BGJ_HOST_VEC_MAX_DIM} -DHD_A100X2_PWC_GB=${BGJ_PWC_GB} -DHD_A100X2_BWC_GB=${BGJ_BWC_GB} -DHD_A100X2_SWC_GB=${BGJ_SWC_GB} -DENABLE_PROFILING=1 -DHD_FILTER_TASK_VECS=${BGJ_FILTER_TASK_VECS}"

# ----------------------------------------------------------------------------
# small utilities
# ----------------------------------------------------------------------------
mkdir -p "$BGJ_WORK"/{markers,logs,tools,pre,bkz}
BENCH_LOG=$BGJ_WORK/bench.log
STAGES_JSONL=$BGJ_WORK/stages.jsonl
HELPERS=$BGJ_WORK/tools/bgj_helpers.py

log()  { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$BENCH_LOG" >&2; }
die()  { log "ERROR: $*"; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }
marker_done() { [[ $BGJ_FORCE != 1 && -f $BGJ_WORK/markers/$1.done ]]; }
mark()        { date -u +%FT%TZ > "$BGJ_WORK/markers/$1.done"; }
run_cmd() {   # run_cmd <description> -- <command...>
    local desc=$1; shift; [[ ${1:-} == -- ]] && shift
    if [[ $BGJ_DRY_RUN == 1 ]]; then log "[dry-run] $desc: $*"; return 0; fi
    log "$desc"; "$@"
}
json_escape() { printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'; }
record_stage() {  # record_stage <stage> <kind> <label> <workdir> <log> <start> <end> <rc> <extra-json-fields>
    printf '{"stage":"%s","kind":"%s","label":"%s","workdir":"%s","log":"%s","start":%s,"end":%s,"wall_s":%s,"rc":%s%s}\n' \
        "$1" "$2" "$(json_escape "$3")" "$(json_escape "$4")" "$(json_escape "$5")" "$6" "$7" "$(( $7 - $6 ))" "$8" "${9:-}" >> "$STAGES_JSONL"
}
with_stack() {  # run a command with /opt/svp_stack/activate.sh sourced (subshell)
    ( if [[ -f $SVP_ACTIVATE ]]; then set +u; # shellcheck disable=SC1090
        source "$SVP_ACTIVATE" >/dev/null 2>&1 || true; set -u; fi; "$@" )
}

# ----------------------------------------------------------------------------
# embedded python helper (stdlib only; fpylll only inside preprocess-fpylll)
# ----------------------------------------------------------------------------
write_helpers() {
cat > "$HELPERS" <<'PYEOF'
#!/usr/bin/env python3
"""bgj_helpers.py -- helpers for fable_bgj_bench.sh.

Subcommands:
  canon-hash  <lattice>                      canonical sha256 / shape of an NTL-format lattice
  basis-stats <raw> <basis> --label L [--json out]
                                             row norms, GH, AF, GSO slope, per-row membership
  preprocess-fpylll <raw> <lll_out> <bkz_out> --beta 60 --loops 8     (needs fpylll)
  report --work DIR --dim N --raw RAW --known-norm2 K [--known-norm-int M] --prev-record R [--decide]
                                             parse stages.jsonl + hd_sieve logs -> report.{json,txt}
                                             PASS <=> best lattice vector has norm2 <= M^2 (M defaults to ceil(sqrt(K)))
All lattice arithmetic is exact (Python ints / Fractions); only GSO slopes use floats.
"""
import argparse, hashlib, json, math, os, re, sys, time
from fractions import Fraction

ANSI = re.compile(r"\x1b\[[0-9;]*m")
# Two print formats exist for the same line (pinned commit b1733d6):
#  * std::cout << NTL::quad_float, integers, " " separated, "]\n"   (pool_hd_device.cu:1985-1992 show_min_lift,
#    dh_device.cu:291-298 dh_final end-of-run summary)
#  * dh reducer hit lines "[dhr|ts] out: [pos 0] ..." built with sprintf("%g ") per coordinate and closed with
#    sprintf("\b]\n")  (dh_device.cu:1353-1358 and 1520-1525) -> a 0x08 byte sits before ']' and %g may print
#    "1e+06"-style tokens.  parse_hd_log strips the 0x08 first; the group below accepts %g tokens.
POS0 = re.compile(r"\[pos 0\] length = ([0-9.]+)\(([0-9.]+) gh, ([-0-9.eE+]+) old\), vec = \[([-0-9.eE+ ]*)\]")
TS = re.compile(r"\[(?:pool|buc|red|dhb|dhr|dh)\|(\d\d-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\] ?(.*)$")
PHASE = re.compile(r"\[(?:cache|rss)\] (?:epoch_ms=\d+ )?phase=(\w+) csd=(-?\d+)(.*)$")


def tok_int(tok):
    try:
        return int(tok)
    except ValueError:
        from decimal import Decimal
        d = Decimal(tok)
        if d != d.to_integral_value():
            raise ValueError("non-integer basis entry %r" % tok)
        return int(d)


def vec_int(tok):
    """printed coordinate -> int: plain ints as-is; '%g' tokens such as '1e+06' or '-0' rounded.
    (%g keeps 6 significant digits: exact for |x| < 1e6, which every coordinate of a short vector satisfies.)"""
    try:
        return int(tok)
    except ValueError:
        f = float(tok)
        if math.isnan(f) or math.isinf(f):
            raise ValueError("non-finite coordinate %r" % tok)
        return int(round(f))


def read_rows(path):
    rows = []
    with open(path, errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            s = s.lstrip("[").rstrip("]").strip()
            if not s:
                continue
            rows.append([tok_int(t) for t in s.split()])
    if not rows or any(len(r) != len(rows[0]) for r in rows):
        raise SystemExit("not a rectangular integer matrix: %s" % path)
    return rows


def write_ntl(path, rows):
    with open(path, "w") as fh:
        fh.write("[")
        for i, r in enumerate(rows):
            fh.write(("" if i == 0 else "") + "[" + " ".join(str(x) for x in r) + "]\n")
        fh.write("]\n")


def canon_sha256(rows):
    text = "\n".join(" ".join(str(x) for x in r) for r in rows) + "\n"
    return hashlib.sha256(text.encode()).hexdigest()


def hnf_params(rows):
    """SVP-challenge HNF shape: row0 = [p 0 .. 0], row_i = [a_i, e_i]. Returns (ok, p, a)."""
    n = len(rows)
    if len(rows[0]) != n:
        return False, None, None
    p = rows[0][0]
    if p <= 0 or any(x != 0 for x in rows[0][1:]):
        return False, None, None
    a = []
    for i in range(1, n):
        r = rows[i]
        if r[i] != 1 or any(r[j] != 0 for j in range(1, n) if j != i):
            return False, None, None
        a.append(r[0])
    return True, p, a


def bareiss_det(rows):
    m = [list(r) for r in rows]
    n = len(m)
    sign, prev = 1, 1
    for k in range(n - 1):
        if m[k][k] == 0:
            sw = next((i for i in range(k + 1, n) if m[i][k] != 0), None)
            if sw is None:
                return 0
            m[k], m[sw] = m[sw], m[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                m[i][j] = (m[i][j] * m[k][k] - m[i][k] * m[k][j]) // prev
        prev = m[k][k]
    return sign * m[n - 1][n - 1]


def lattice_det(rows):
    ok, p, _ = hnf_params(rows)
    return p if ok else abs(bareiss_det(rows))


def gaussian_heuristic(n, det):
    return math.exp(math.lgamma(n / 2.0 + 1.0) / n - 0.5 * math.log(math.pi) + math.log(det) / n)


def fsqrt(n2):
    """float sqrt for Python ints of any size; raw HNF rows (~1450-bit entries) exceed float range -> inf."""
    try:
        return math.sqrt(n2)
    except OverflowError:
        try:
            return math.exp(0.5 * math.log(n2))
        except OverflowError:
            return math.inf


def membership(raw_rows, v):
    """Exact: is v in the lattice spanned by raw_rows?  HNF fast path, Fraction fallback."""
    n = len(raw_rows)
    if len(v) != n:
        return False, "dimension mismatch"
    ok, p, a = hnf_params(raw_rows)
    if ok:
        r = (v[0] - sum(v[i] * a[i - 1] for i in range(1, n))) % p
        return r == 0, "hnf"
    # generic exact solve x * B = v  <=>  B^T x^T = v^T
    A = [[Fraction(raw_rows[j][i]) for j in range(n)] + [Fraction(v[i])] for i in range(n)]
    for c in range(n):
        piv = next((r_ for r_ in range(c, n) if A[r_][c] != 0), None)
        if piv is None:
            return False, "singular"
        A[c], A[piv] = A[piv], A[c]
        inv = 1 / A[c][c]
        A[c] = [x * inv for x in A[c]]
        for r_ in range(n):
            if r_ != c and A[r_][c] != 0:
                f = A[r_][c]
                A[r_] = [x - f * y for x, y in zip(A[r_], A[c])]
    return all(A[i][n].denominator == 1 for i in range(n)), "fraction-solve"


def gso_slope(rows):
    try:
        n = len(rows)
        b = [[float(x) for x in r] for r in rows]
        bstar, rr = [], []
        for i in range(n):
            v = b[i][:]
            for j in range(i):
                mu = sum(x * y for x, y in zip(b[i], bstar[j])) / rr[j]
                v = [x - mu * y for x, y in zip(v, bstar[j])]
            nn = sum(x * x for x in v)
            if nn <= 0:
                return None
            bstar.append(v)
            rr.append(nn)
        logs = [0.5 * math.log(x) for x in rr]
        m = (n - 1) / 2.0
        return sum((i - m) * y for i, y in enumerate(logs)) / sum((i - m) ** 2 for i in range(n))
    except (OverflowError, ValueError):
        return None


def basis_stats(raw_rows, rows):
    n = len(rows)
    det = lattice_det(raw_rows)
    gh = gaussian_heuristic(n, det)
    norms2 = [sum(x * x for x in r) for r in rows]
    mi = min(range(n), key=lambda i: norms2[i])
    members = sum(1 for r in rows if membership(raw_rows, r)[0])
    return {
        "dim": n, "gh": gh, "b0_norm": fsqrt(norms2[0]), "b0_norm2": norms2[0],
        "b0_af": fsqrt(norms2[0]) / gh, "min_row": mi, "min_norm": fsqrt(norms2[mi]),
        "min_norm2": norms2[mi], "min_af": fsqrt(norms2[mi]) / gh,
        "gso_slope": gso_slope(rows), "rows_in_lattice": members, "rows": n,
        "all_rows_in_lattice": members == n,
    }


def cmd_canon_hash(a):
    rows = read_rows(a.lattice)
    ok, p, _ = hnf_params(rows)
    print(json.dumps({"rows": len(rows), "cols": len(rows[0]), "canon_sha256": canon_sha256(rows),
                      "hnf_shape": ok, "p_bits": p.bit_length() if ok else None,
                      "gh": gaussian_heuristic(len(rows), lattice_det(rows))}))


def cmd_basis_stats(a):
    raw = read_rows(a.raw)
    rows = read_rows(a.basis)
    st = basis_stats(raw, rows)
    st["label"] = a.label
    st["basis"] = os.path.abspath(a.basis)
    print("[%s] dim=%d ||b0||=%.2f (%.4f GH) min_row=b_%d ||b_min||=%.2f (%.4f GH) slope=%s rows_in_lattice=%d/%d" % (
        a.label, st["dim"], st["b0_norm"], st["b0_af"], st["min_row"], st["min_norm"], st["min_af"],
        "%.6f" % st["gso_slope"] if st["gso_slope"] is not None else "n/a", st["rows_in_lattice"], st["rows"]))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(st, fh, indent=1)
    if not st["all_rows_in_lattice"]:
        raise SystemExit("[%s] FATAL: %d rows are not lattice vectors" % (a.label, st["rows"] - st["rows_in_lattice"]))


def cmd_preprocess_fpylll(a):
    from fpylll import BKZ, IntegerMatrix, LLL  # noqa: fpylll lives in /opt/svp_stack/venv
    rows = read_rows(a.raw)
    A = IntegerMatrix.from_matrix(rows)
    t0 = time.time()
    LLL.reduction(A)
    t_lll = time.time() - t0
    write_ntl(a.lll_out, [[A[i, j] for j in range(A.ncols)] for i in range(A.nrows)])
    par = BKZ.Param(block_size=a.beta, strategies=BKZ.DEFAULT_STRATEGY, max_loops=a.loops, flags=BKZ.MAX_LOOPS)
    t0 = time.time()
    BKZ.reduction(A, par)
    t_bkz = time.time() - t0
    write_ntl(a.bkz_out, [[A[i, j] for j in range(A.ncols)] for i in range(A.nrows)])
    print(json.dumps({"backend": "fpylll", "lll_s": round(t_lll, 2), "bkz_s": round(t_bkz, 2),
                      "beta": a.beta, "loops": a.loops, "strategies": str(BKZ.DEFAULT_STRATEGY)}))


# ----------------------------- log parsing -----------------------------------
def parse_ts(s):
    return time.mktime(time.strptime(s[:17], "%y-%m-%d %H:%M:%S")) + float(s[17:] or 0)


def parse_hd_log(path, dim):
    out = {"pos0": [], "hwm_gib_max": 0.0, "rss_gib_max": 0.0, "csd_sieve_s": {}, "csd_algo": {},
           "pool_vectors": {}, "pump_times": [], "load_vectors": None, "dh_pairs": None, "dh_lifts": None,
           "dh_elapsed_s": None, "errors": [], "first_ts": None, "last_ts": None, "cmd": None,
           "pwc_io": None, "spill_lines": 0}
    cur_csd, enter_t, last_ts, last_ts_str = None, None, None, None
    with open(path, errors="replace") as fh:
        for raw in fh:
            # strip ANSI colour codes and the 0x08 backspace the dh reducer writes before the closing ']'
            line = ANSI.sub("", raw.rstrip("\r\n")).replace("\x08", "")
            m = TS.search(line)
            if m:
                try:
                    last_ts_str = m.group(1)
                    last_ts = parse_ts(m.group(1))
                    if out["first_ts"] is None:
                        out["first_ts"] = last_ts
                    out["last_ts"] = last_ts
                except ValueError:
                    pass
                rest = m.group(2)
                if rest.startswith("enter keyfunc bgj"):
                    enter_t = last_ts
                elif rest.startswith("exit keyfunc bgj") and enter_t is not None and cur_csd is not None:
                    out["csd_sieve_s"][cur_csd] = out["csd_sieve_s"].get(cur_csd, 0.0) + (last_ts - enter_t)
                    out["csd_algo"][cur_csd] = rest.split()[-1]
                    enter_t = None
            if line.startswith("Cmd:") and out["cmd"] is None:
                out["cmd"] = line[4:].strip()
            pm = PHASE.search(line)
            if pm:
                phase, csd, rest = pm.group(1), int(pm.group(2)), pm.group(3)
                if phase == "sieve_start":
                    cur_csd = csd
                if line.startswith("[rss]"):
                    hw = re.search(r"hwm_gib=([0-9.]+)", rest)
                    rs = re.search(r"rss_gib=([0-9.]+)", rest)
                    if hw:
                        out["hwm_gib_max"] = max(out["hwm_gib_max"], float(hw.group(1)))
                    if rs:
                        out["rss_gib_max"] = max(out["rss_gib_max"], float(rs.group(1)))
                elif phase in ("sieve_end", "sieve_workers_done"):
                    pv = re.search(r"pool_vectors=(\d+)", rest)
                    if pv:
                        out["pool_vectors"][csd] = int(pv.group(1))
            pt = re.search(r"pump time = ([0-9.]+)s", line)
            if pt:
                out["pump_times"].append(float(pt.group(1)))
            lv = re.search(r"load: (\d+) vectors loaded to (\d+) chunks", line)
            if lv:
                out["load_vectors"] = int(lv.group(1))
            dp = re.search(r"dhr: ([0-9.]+)T, mlf: ([0-9.]+)G.*elapsed: ([0-9.]+)s", line)
            if dp:
                out["dh_pairs"], out["dh_lifts"], out["dh_elapsed_s"] = float(dp.group(1)), float(dp.group(2)), float(dp.group(3))
            pw = re.search(r"pwc \(f [^|]*\|I ([0-9.]+)\|O ([0-9.]+)\)", line)
            if pw:
                out["pwc_io"] = (float(pw.group(1)), float(pw.group(2)))
            if "SPILL-FORBIDDEN" in line or "[Error]" in line or "[crash]" in line or "sieve stuck" in line:
                out["errors"].append(line[:200])
            v = POS0.search(line)
            if v:
                try:
                    vec = [vec_int(x) for x in v.group(4).split()]
                except ValueError:
                    out["errors"].append("unparsable [pos 0] vector: " + line[:200])
                    vec = []
                if len(vec) == dim:
                    n2 = sum(x * x for x in vec)
                    if n2 > 0:
                        printed = float(v.group(1))
                        if abs(math.sqrt(n2) - printed) > 1.0:   # %.2f printed length vs exact norm: catches coordinate precision loss
                            out["errors"].append("[pos 0] printed length %.2f != parsed norm %.2f: %s" % (printed, math.sqrt(n2), line[:120]))
                        out["pos0"].append({"norm2": n2, "norm": math.sqrt(n2), "printed_len": printed,
                                            "ts": last_ts, "ts_str": last_ts_str, "csd": cur_csd, "vec": vec})
    return out


def load_stages(work):
    stages = {}
    order = []
    p = os.path.join(work, "stages.jsonl")
    if os.path.exists(p):
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                if d["stage"] not in stages:
                    order.append(d["stage"])
                stages[d["stage"]] = d
    return [stages[s] for s in order]


def fmt_s(x):
    if x is None:
        return "n/a"
    x = int(round(x))
    return "%dh %02dm %02ds" % (x // 3600, (x % 3600) // 60, x % 60)


def cmd_report(a):
    raw = read_rows(a.raw)
    n = len(raw)
    if n != a.dim:
        raise SystemExit("raw lattice has %d rows, expected %d" % (n, a.dim))
    gh = gaussian_heuristic(n, lattice_det(raw))
    stages = load_stages(a.work)
    best = None
    best_stage = None
    parsed = {}
    for st in stages:
        if st.get("kind") in ("bkz", "sieve", "dh") and st.get("log") and os.path.exists(st["log"]):
            pl = parse_hd_log(st["log"], n)
            parsed[st["stage"]] = pl
            for c in pl["pos0"]:
                if best is None or c["norm2"] < best["norm2"]:
                    best, best_stage = c, st["stage"]
        if st.get("kind") in ("preprocess", "bkz") and st.get("basis_out") and os.path.exists(st["basis_out"]):
            try:
                rows = read_rows(st["basis_out"])
                norms2 = [sum(x * x for x in r) for r in rows]
                mi = min(range(len(rows)), key=lambda i: norms2[i])
                if best is None or norms2[mi] < best["norm2"]:
                    best = {"norm2": norms2[mi], "norm": fsqrt(norms2[mi]), "vec": rows[mi], "ts": None,
                            "csd": None, "printed_len": None}
                    best_stage = st["stage"] + " (basis row %d)" % mi
            except SystemExit:
                pass
    member = (False, "none")
    if best:
        member = membership(raw, best["vec"])
    if a.decide:
        # continuation decision for the bash driver: norm2 of the best *lattice* vector, "none" if nothing usable
        print(best["norm2"] if best and member[0] else "none")
        return 0

    known_norm_int = a.known_norm_int
    if known_norm_int is None:                      # HoF integer norm of the known answer: ceil(sqrt(known_norm2))
        known_norm_int = math.isqrt(a.known_norm2)
        if known_norm_int * known_norm_int < a.known_norm2:
            known_norm_int += 1
    pass_norm2 = known_norm_int * known_norm_int    # ||v|| <= M  <=>  ||v||^2 <= M^2, exact in integers
    passed = bool(best and member[0] and best["norm2"] <= pass_norm2)
    exact_match = bool(best and member[0] and best["norm2"] <= a.known_norm2)
    prev_ok = bool(best and member[0] and best["norm"] <= a.prev_record - 0.5)

    lines = []
    lines.append("=== BGJ-Sieve-GPU known-answer benchmark: dim %d seed %s ===" % (n, a.seed))
    lines.append("known answer: norm2=%d (norm %.6f, %.5f GH); GH(dim %d)=%.4f" % (
        a.known_norm2, math.sqrt(a.known_norm2), math.sqrt(a.known_norm2) / gh, n, gh))
    lines.append("PASS gate: lattice vector with norm <= %d (norm2 <= %d, HoF integer-norm criterion); exact_match flag: norm2 <= %d" % (
        known_norm_int, pass_norm2, a.known_norm2))
    lines.append("%-26s %12s %-60s" % ("stage", "wall", "engine-internal / notes"))
    total_wall = 0.0
    gpu_wall = 0.0
    peak_hwm = 0.0
    final_pool = None
    for st in stages:
        wall = st.get("wall_s")
        kind = st.get("kind")
        note = []
        if st["stage"] not in ("build", "lattice") and wall is not None:
            total_wall += wall
        if kind in ("bkz", "sieve", "dh") and wall is not None:
            gpu_wall += wall
        pl = parsed.get(st["stage"])
        if pl:
            peak_hwm = max(peak_hwm, pl["hwm_gib_max"])
            if kind == "bkz":
                note.append("pumps=%d sum(pump time)=%s" % (len(pl["pump_times"]), fmt_s(sum(pl["pump_times"]))))
            if kind == "sieve":
                if pl["csd_sieve_s"]:
                    cs = sorted(pl["csd_sieve_s"])
                    note.append("sieve CSD %d..%d sum=%s" % (cs[0], cs[-1], fmt_s(sum(pl["csd_sieve_s"].values()))))
                if pl["pool_vectors"]:
                    top = max(pl["pool_vectors"])
                    final_pool = (top, pl["pool_vectors"][top])
                    note.append("pool@%d=%d" % final_pool)
            if kind == "dh":
                note.append("pool=%s pairs=%sT lifts=%sG dh_elapsed=%s" % (
                    pl["load_vectors"], pl["dh_pairs"], pl["dh_lifts"], fmt_s(pl["dh_elapsed_s"])))
            if pl["pos0"]:
                bb = min(pl["pos0"], key=lambda c: c["norm2"])
                if bb.get("ts") is not None and pl["first_ts"] is not None:
                    note.append("best[pos0]=%.2f@+%s" % (bb["norm"], fmt_s(bb["ts"] - pl["first_ts"])))   # time-to-hit
                else:
                    note.append("best[pos0]=%.2f" % bb["norm"])
            if pl["hwm_gib_max"]:
                note.append("hwm=%.1fGiB" % pl["hwm_gib_max"])
            if pl["errors"]:
                note.append("ERRORS=%d" % len(pl["errors"]))
        if st.get("stats") and os.path.exists(st["stats"]):
            try:
                with open(st["stats"]) as fh:
                    sj = json.load(fh)
                note.append("||b0||=%.1f(%.3fGH) slope=%s" % (sj["b0_norm"], sj["b0_af"],
                            "%.5f" % sj["gso_slope"] if sj.get("gso_slope") is not None else "n/a"))
            except (OSError, ValueError, KeyError):
                pass
        if st.get("rc") not in (0, None):
            note.append("rc=%s" % st["rc"])
        lines.append("%-26s %12s %s" % (st.get("label", st["stage"])[:26], fmt_s(wall), " ".join(note)))
    # per-CSD table for sieve stages (CSD >= 108)
    for st in stages:
        pl = parsed.get(st["stage"])
        if pl and st.get("kind") == "sieve" and pl["csd_sieve_s"]:
            lines.append("per-CSD sieve seconds (%s):" % st["stage"])
            for c in sorted(pl["csd_sieve_s"]):
                if c >= 108:
                    lines.append("  CSD %3d  %9.1f s  %-14s pool=%s" % (
                        c, pl["csd_sieve_s"][c], pl["csd_algo"].get(c, ""), pl["pool_vectors"].get(c, "")))
    tel_max = 0.0
    for st in stages:
        tp = (st.get("log") or "") + ".telemetry.csv"
        if os.path.exists(tp):
            with open(tp) as fh:
                next(fh, None)
                for row in fh:
                    f = row.strip().split(",")
                    if len(f) > 3:
                        try:
                            tel_max = max(tel_max, float(f[3]))
                        except ValueError:
                            pass
    lines.append("peak RSS of hd_sieve: %.1f GiB (engine [rss] hwm) / %.1f GiB (sampler VmHWM)" % (peak_hwm, tel_max))
    if final_pool:
        lines.append("final pool size: %d vectors at CSD %d (3.2*(4/3)^(CSD/2) = %d)" % (
            final_pool[1], final_pool[0], int(3.2 * (4.0 / 3.0) ** (final_pool[0] / 2.0))))
    if best:
        lines.append("best lattice vector: norm2=%d norm=%.6f AF=%.5f stage=%s membership=%s(%s) logged_at=%s csd=%s" % (
            best["norm2"], best["norm"], best["norm"] / gh, best_stage, "OK" if member[0] else "FAILED", member[1],
            best.get("ts_str") or "n/a", best.get("csd") if best.get("csd") is not None else "n/a"))
        lines.append("beats previous HoF record %d (norm <= %.1f): %s" % (a.prev_record, a.prev_record - 0.5, "yes" if prev_ok else "no"))
        with open(os.path.join(a.work, "candidate_best.txt"), "w") as fh:
            fh.write("[" + " ".join(str(x) for x in best["vec"]) + "]\n")
    else:
        lines.append("best lattice vector: none logged")
    lines.append("total wall (preprocess+bkz+sieve+dh): %s; GPU-stage wall: %s; G6K baseline (half A100): 6h 08m" % (
        fmt_s(total_wall), fmt_s(gpu_wall)))
    verdict = "PASS" if passed else "FAIL"
    result = ("BGJ_BENCH_RESULT: %s best_norm=%s best_norm2=%s norm_le_%d=%s exact_match=%s pass_norm2=%d known_norm2=%d "
              "ratio=%s total_wall_s=%d gpu_wall_s=%d peak_rss_gib=%.1f") % (
        verdict, "%.4f" % best["norm"] if best else "none", best["norm2"] if best else "none",
        known_norm_int, "yes" if passed else "no", "yes" if exact_match else "no", pass_norm2, a.known_norm2,
        "%.5f" % (best["norm"] / math.sqrt(a.known_norm2)) if best else "n/a", total_wall, gpu_wall, max(peak_hwm, tel_max))
    lines.append(result)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(a.work, "report.txt"), "w") as fh:
        fh.write(text)
    with open(os.path.join(a.work, "report.json"), "w") as fh:
        json.dump({"dim": n, "seed": a.seed, "gh": gh, "known_norm2": a.known_norm2, "known_norm_int": known_norm_int,
                   "pass_norm2": pass_norm2, "pass": passed, "exact_match": exact_match,
                   "best": ({k: v for k, v in best.items() if k != "vec"} | {"vec": best["vec"], "stage": best_stage,
                            "membership": member[0]}) if best else None,
                   "stages": stages, "total_wall_s": total_wall, "gpu_wall_s": gpu_wall,
                   "peak_hwm_gib": peak_hwm, "peak_sampler_gib": tel_max, "final_pool": final_pool,
                   "parsed": {k: {kk: vv for kk, vv in v.items() if kk != "pos0"} | {"pos0_best": min((c["norm2"] for c in v["pos0"]), default=None)}
                              for k, v in parsed.items()}}, fh, indent=1, default=str)
    sys.stdout.write(text)
    return 0 if passed else 3


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("canon-hash"); s.add_argument("lattice"); s.set_defaults(fn=cmd_canon_hash)
    s = sub.add_parser("basis-stats"); s.add_argument("raw"); s.add_argument("basis"); s.add_argument("--label", default="basis")
    s.add_argument("--json"); s.set_defaults(fn=cmd_basis_stats)
    s = sub.add_parser("preprocess-fpylll"); s.add_argument("raw"); s.add_argument("lll_out"); s.add_argument("bkz_out")
    s.add_argument("--beta", type=int, default=60); s.add_argument("--loops", type=int, default=8); s.set_defaults(fn=cmd_preprocess_fpylll)
    s = sub.add_parser("report"); s.add_argument("--work", required=True); s.add_argument("--dim", type=int, required=True)
    s.add_argument("--seed", default="?"); s.add_argument("--raw", required=True); s.add_argument("--known-norm2", type=int, required=True)
    s.add_argument("--known-norm-int", type=int, default=None, help="PASS gate: norm <= M (default ceil(sqrt(known_norm2)))")
    s.add_argument("--prev-record", type=float, default=0.0); s.add_argument("--decide", action="store_true"); s.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    rc = a.fn(a)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
PYEOF
}

# ----------------------------------------------------------------------------
# environment capture + preflight
# ----------------------------------------------------------------------------
capture_env() {
    {
        echo "date_utc=$(date -u +%FT%TZ)"; echo "host=$(hostname)"; echo "kernel=$(uname -r)"
        echo "nproc=$(nproc)"; grep -E 'MemTotal|MemAvailable' /proc/meminfo | tr -s ' '
        have nvidia-smi && nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader
        [[ -x $NVCC ]] && "$NVCC" --version | tail -1
        have g++ && g++ --version | head -1
        df -h "$BGJ_SCRATCH" 2>/dev/null | tail -1
        echo "BGJ_WORK=$BGJ_WORK BGJ_BIN=$BGJ_BIN commit=$BGJ_COMMIT"
        echo "CPPFLAGS=$CPPFLAGS_BGJ"
    } > "$BGJ_WORK/env.txt" 2>&1 || true
}

preflight() {
    local need_gpu=${1:-1}
    have git || die "git missing"; have make || die "make missing"; have g++ || die "g++ missing"
    have "$PY3" || die "python3 missing"
    [[ -x $NVCC ]] || die "nvcc not found at $NVCC (set NVCC=...)"
    if (( need_gpu )); then
        have nvidia-smi || die "nvidia-smi missing"
        local ngpu; ngpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
        (( ngpu >= 1 )) || die "no GPU visible"
        local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
        if (( used > 4096 )) && [[ $BGJ_ALLOW_SHARED_GPU != 1 ]]; then
            die "GPU 0 already has ${used} MiB in use (another job?). Set BGJ_ALLOW_SHARED_GPU=1 to override."
        fi
        if pgrep -x hd_sieve >/dev/null && [[ $BGJ_FORCE != 1 ]]; then die "an hd_sieve process is already running"; fi
    fi
    local avail_gb; avail_gb=$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)
    (( avail_gb >= BGJ_MIN_FREE_RAM_GB )) || die "only ${avail_gb} GiB RAM available (< BGJ_MIN_FREE_RAM_GB=$BGJ_MIN_FREE_RAM_GB)"
    local free_gb; free_gb=$(df -BG --output=avail "$BGJ_SCRATCH" | tail -1 | tr -dc '0-9')
    (( free_gb >= BGJ_MIN_FREE_SCRATCH_GB )) || die "only ${free_gb} GB free on $BGJ_SCRATCH (< $BGJ_MIN_FREE_SCRATCH_GB)"
    log "preflight ok: RAM avail ${avail_gb} GiB, scratch free ${free_gb} GB, GPU check=$need_gpu"
}

# ----------------------------------------------------------------------------
# telemetry + RAM watchdog (runs in background while hd_sieve runs)
# ----------------------------------------------------------------------------
telemetry_loop() {   # telemetry_loop <csv> <flagfile>
    local csv=$1 flag=$2 limit_kib=$(( BGJ_RAM_LIMIT_GB * 1048576 ))
    echo "ts,pid,rss_gib,hwm_gib,memavail_gib,gpu_util_pct,gpu_mem_mib,gpu_power_w" > "$csv"
    while true; do
        local pid rss=0 hwm=0 avail gpu
        pid=$(pgrep -n -x hd_sieve || true)
        if [[ -n $pid && -r /proc/$pid/status ]]; then
            rss=$(awk '/^VmRSS/{print $2}' /proc/"$pid"/status 2>/dev/null || echo 0)
            hwm=$(awk '/^VmHWM/{print $2}' /proc/"$pid"/status 2>/dev/null || echo 0)
        fi
        avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
        gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || echo ",,")
        awk -v ts="$(date -u +%FT%TZ)" -v pid="${pid:-}" -v r="${rss:-0}" -v h="${hwm:-0}" -v av="${avail:-0}" -v g="$gpu" \
            'BEGIN{printf "%s,%s,%.2f,%.2f,%.2f,%s\n", ts, pid, r/1048576, h/1048576, av/1048576, g}' >> "$csv"
        if [[ -n $pid ]] && (( ${rss:-0} > limit_kib )); then
            log "RAM WATCHDOG: hd_sieve pid $pid RSS $(( rss / 1048576 )) GiB > ${BGJ_RAM_LIMIT_GB} GiB -> SIGTERM"
            echo "RAM_LIMIT rss_kib=$rss limit_gib=$BGJ_RAM_LIMIT_GB $(date -u +%FT%TZ)" > "$flag"
            kill -TERM "$pid" 2>/dev/null || true; sleep 60; kill -KILL "$pid" 2>/dev/null || true
        fi
        sleep 10
    done
}

# run_hd_sieve <stage> <kind> <label> <workdir> <logfile> <timeout_s> <env-array-name> -- <hd_sieve args...>
run_hd_sieve() {
    local stage=$1 kind=$2 label=$3 wdir=$4 logf=$5 tmo=$6 envname=$7; shift 7; [[ ${1:-} == -- ]] && shift
    local -n envref=$envname
    mkdir -p "$wdir"/.{pool,bucket,sol,uid}/{0,1}
    if [[ $BGJ_DRY_RUN == 1 ]]; then
        log "[dry-run] (cd $wdir && env ${envref[*]} $BGJ_BIN $*) > $logf"
        return 0
    fi
    log "START $stage: $label"
    log "  cwd=$wdir log=$logf timeout=${tmo}s"
    log "  env: ${envref[*]}"
    log "  cmd: $BGJ_BIN $*"
    local t0 t1 rc=0 flag="$wdir/KILLED_BY_WATCHDOG"
    rm -f "$flag"
    t0=$(date +%s)
    telemetry_loop "$logf.telemetry.csv" "$flag" & local tpid=$!
    ( cd "$wdir" && exec env "${envref[@]}" timeout --signal=TERM --kill-after=120 "$tmo" stdbuf -oL -eL "$BGJ_BIN" "$@" ) > "$logf" 2>&1 || rc=$?
    kill "$tpid" 2>/dev/null || true; wait "$tpid" 2>/dev/null || true
    t1=$(date +%s)
    local extra=""
    [[ -f $flag ]] && extra=",\"killed_by_watchdog\":\"$(json_escape "$(cat "$flag")")\""
    record_stage "$stage" "$kind" "$label" "$wdir" "$logf" "$t0" "$t1" "$rc" "$extra"
    if (( rc != 0 )); then
        log "FAILED $stage rc=$rc after $(( t1 - t0 ))s (tail of $logf):"; tail -5 "$logf" | sed 's/^/    /' >&2
        return $rc
    fi
    log "DONE $stage in $(( t1 - t0 ))s"
}

# ----------------------------------------------------------------------------
# common runtime environment for hd_sieve (record-holder A100 settings, 1 GPU)
# ----------------------------------------------------------------------------
COMMON_ENV=(
    "HD_SIEVE_SEED=$BGJ_SIEVE_SEED"
    "HD_POOL_THREADS=$BGJ_POOL_THREADS"
    "HD_BUCKET_THREADS=$BGJ_BUCKET_THREADS"
    "HD_BGJ2_REDUCER_THREADS=$BGJ_REDUCER_THREADS"
    "HD_GPU_NATIVE_BWC=$BGJ_GPU_NATIVE_BWC"
    "HD_HBM_BWC_GB=$BGJ_HBM_BWC_GB"
    "HD_HBM_PWC_GB=0" "HD_HBM_PWC_WRITEBACK=0"
    "HD_BWC_LAZY_SYNC=1" "HD_LAZY_SYNC=1" "HD_PWC_NO_GROW=1"
    "HD_FULL_WAVE_BATCH0=1" "HD_BUC_DOUBLE_BUFFER=1" "HD_BUC_KERNEL_BLOCKS=104"
    "HD_PROFILE_BUCKET_STATS=0" "HD_RSS_TELEMETRY=1"
    "HD_FAIL_ON_SPILL=0" "HD_BGJ3_MIN_CSD=150"
    "HD_RELEASE_POOL_STAGING=1"
    "MALLOC_ARENA_MAX=4"
    "OMP_NUM_THREADS=$(nproc)"
    "LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
)

# ----------------------------------------------------------------------------
# stage: build
# ----------------------------------------------------------------------------
apply_config_edits() {   # 12-vCPU thread counts; idempotent; verified
    local cfg=$BGJ_SRC/include/config.h
    local -a edits=(
        's/^#define BGJ1_RED_DEFAULT_NUM_THREADS    12$/#define BGJ1_RED_DEFAULT_NUM_THREADS    8/'
        's/^#define BGJ2_RED_DEFAULT_NUM_THREADS    10$/#define BGJ2_RED_DEFAULT_NUM_THREADS    6/'
        's/^#define BUC_DEFAULT_NUM_THREADS         12$/#define BUC_DEFAULT_NUM_THREADS         6/'
        's/^#define UT_DEFAULT_NUM_THREADS          16$/#define UT_DEFAULT_NUM_THREADS          8/'
        's/^#define DHB_DEFAULT_NUM_THREADS         24$/#define DHB_DEFAULT_NUM_THREADS         6/'
        's/^#define DHR_DEFAULT_NUM_THREADS         32$/#define DHR_DEFAULT_NUM_THREADS         8/'
    )
    local e; for e in "${edits[@]}"; do sed -i -e "$e" "$cfg"; done
    local -a expect=(
        '#define BGJ1_RED_DEFAULT_NUM_THREADS    8'
        '#define BGJ2_RED_DEFAULT_NUM_THREADS    6'
        '#define BUC_DEFAULT_NUM_THREADS         6'
        '#define UT_DEFAULT_NUM_THREADS          8'
        '#define DHB_DEFAULT_NUM_THREADS         6'
        '#define DHR_DEFAULT_NUM_THREADS         8'
    )
    local x; for x in "${expect[@]}"; do grep -qxF "$x" "$cfg" || die "config.h edit missing: '$x' (source drift? pinned commit expected)"; done
    log "config.h thread edits verified (BGJ1 8, BGJ2 6, BUC 6, UT 8, DHB 6, DHR 8)"
}

stage_build() {
    local manifest=$BGJ_ROOT/build.manifest
    if marker_done build && [[ -x $BGJ_BIN && -f $manifest ]] && grep -qxF "commit=$BGJ_COMMIT" "$manifest" \
        && grep -qxF "cppflags=$CPPFLAGS_BGJ" "$manifest"; then
        log "build: reusing $BGJ_BIN ($(grep sha256 "$manifest" | head -1))"; return 0
    fi
    preflight 0
    # build deps: NTL from apt is used ONLY to link hd_sieve (quad_float matrix I/O);
    # lattice generation stays on the isolated ntl-9.3.0 generator (AGENTS.md 2.1)
    local -a pkgs=(libntl-dev libgmp-dev libmpfr-dev libnuma-dev)
    local missing=() p
    for p in "${pkgs[@]}"; do dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p"); done
    if (( ${#missing[@]} )); then
        run_cmd "apt-get install ${missing[*]}" -- bash -c "export DEBIAN_FRONTEND=noninteractive; apt-get update -qq >/dev/null && apt-get install -y -qq ${missing[*]} >/dev/null"
    fi
    mkdir -p "$BGJ_ROOT/bin"
    if [[ ! -d $BGJ_SRC/.git ]]; then
        run_cmd "git clone $BGJ_REPO_URL ($BGJ_BRANCH)" -- git clone -q --branch "$BGJ_BRANCH" --single-branch "$BGJ_REPO_URL" "$BGJ_SRC"
    fi
    if [[ $BGJ_DRY_RUN != 1 ]]; then
        git -C "$BGJ_SRC" cat-file -e "$BGJ_COMMIT^{commit}" 2>/dev/null || git -C "$BGJ_SRC" fetch -q origin "$BGJ_BRANCH"
        git -C "$BGJ_SRC" checkout -q --force "$BGJ_COMMIT"      # discards previous local edits -> re-applied below
        [[ $(git -C "$BGJ_SRC" rev-parse HEAD) == "$BGJ_COMMIT" ]] || die "checkout of $BGJ_COMMIT failed"
        apply_config_edits
        [[ -f $BGJ_SRC/dep/phmap/phmap.h ]] || die "dep/phmap missing in checkout (vendored headers expected)"
    fi
    local t0 t1 rc=0; t0=$(date +%s)
    # clean environment: keep /opt/svp_stack (ntl-9.3.0) headers/libs out of the compile
    local -a clean_env=(env -i "PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" "HOME=${HOME:-/root}" "LANG=C.UTF-8")
    run_cmd "make -C src clean" -- "${clean_env[@]}" make -s -C "$BGJ_SRC/src" clean
    run_cmd "make -C app clean" -- "${clean_env[@]}" make -s -C "$BGJ_SRC/app" clean
    run_cmd "make -C src -j$BUILD_JOBS (libllib.a, sm_80)" -- "${clean_env[@]}" timeout "$BGJ_T_BUILD" \
        make -C "$BGJ_SRC/src" -j"$BUILD_JOBS" NVCC="$NVCC" CUARCH="$CUARCH" CPPFLAGS="$CPPFLAGS_BGJ" || rc=$?
    (( rc == 0 )) || die "src build failed rc=$rc"
    run_cmd "make -C app hd_sieve" -- "${clean_env[@]}" timeout "$BGJ_T_BUILD" \
        make -C "$BGJ_SRC/app" hd_sieve NVCC="$NVCC" CUARCH="$CUARCH" CPPFLAGS="$CPPFLAGS_BGJ" EXTRA_LDFLAGS="" || rc=$?
    (( rc == 0 )) || die "app build failed rc=$rc"
    t1=$(date +%s)
    if [[ $BGJ_DRY_RUN != 1 ]]; then
        install -m 0755 "$BGJ_SRC/app/hd_sieve" "$BGJ_BIN"
        # smoke test: no args -> usage text (hd_sieve exits 1 there, so mask its status under pipefail)
        ( "$BGJ_BIN" 2>&1 || true ) | grep -q 'Usage:' || die "smoke test failed: $BGJ_BIN did not print usage"
        {
            echo "commit=$BGJ_COMMIT"; echo "branch=$BGJ_BRANCH"; echo "cppflags=$CPPFLAGS_BGJ"; echo "cuarch=$CUARCH"
            echo "nvcc=$("$NVCC" --version | tail -1)"; echo "gxx=$(g++ --version | head -1)"
            echo "config_h_sha256=$(sha256sum "$BGJ_SRC/include/config.h" | cut -d' ' -f1)"
            echo "sha256=$(sha256sum "$BGJ_BIN" | cut -d' ' -f1)"; echo "built_utc=$(date -u +%FT%TZ)"; echo "build_s=$(( t1 - t0 ))"
        } > "$manifest"
        record_stage build build "build hd_sieve @${BGJ_COMMIT:0:7} (1 GPU, sm_80)" "$BGJ_SRC" "$manifest" "$t0" "$t1" 0
        mark build
        log "build done in $(( t1 - t0 ))s -> $BGJ_BIN"
    fi
}

# ----------------------------------------------------------------------------
# stage: lattice (official NTL<9.4 generator binary + canonical hash check)
# ----------------------------------------------------------------------------
RAW=$BGJ_WORK/L_${DIM}_${SEED}.raw
stage_lattice() {
    if marker_done lattice && [[ -s $RAW ]]; then log "lattice: reusing $RAW"; return 0; fi
    [[ -x $GEN_BIN ]] || die "generator binary missing: $GEN_BIN"
    local t0 t1; t0=$(date +%s)
    run_cmd "svp_gen_ntl930 --dim $DIM --seed $SEED" -- bash -c "'$GEN_BIN' --dim $DIM --seed $SEED > '$RAW.tmp' && mv -f '$RAW.tmp' '$RAW'"
    [[ $BGJ_DRY_RUN == 1 ]] && return 0
    local info; info=$("$PY3" -I "$HELPERS" canon-hash "$RAW")
    log "lattice: $info"
    local h; h=$(printf '%s' "$info" | sed -n 's/.*"canon_sha256": "\([0-9a-f]*\)".*/\1/p')
    if [[ -n $LATTICE_CANON_SHA256 && $h != "$LATTICE_CANON_SHA256" ]]; then
        die "lattice canonical sha256 $h != expected $LATTICE_CANON_SHA256 (NOT the official generator.php lattice; red line 2.1)"
    fi
    printf '%s' "$info" | grep -q "\"rows\": $DIM" || die "lattice has wrong dimension"
    t1=$(date +%s)
    record_stage lattice lattice "lattice dim$DIM seed$SEED (ntl-9.3.0 generator)" "$BGJ_WORK" "$RAW" "$t0" "$t1" 0 ",\"canon_sha256\":\"$h\""
    mark lattice
}

# ----------------------------------------------------------------------------
# stage: preprocess (fplll LLL + pruned BKZ-60, 8 loops)
# ----------------------------------------------------------------------------
LLL_BASIS=$BGJ_WORK/pre/lll.basis
PRE_BASIS=$BGJ_WORK/pre/bkz${BGJ_BKZ_BETA}.basis
find_strategies() {
    local s=""
    if [[ -x $VENV_PY ]]; then s=$("$VENV_PY" -c 'from fpylll import BKZ; print(BKZ.DEFAULT_STRATEGY)' 2>/dev/null || true); fi
    [[ -n $s && -f $s ]] && { echo "$s"; return 0; }
    local c; for c in /opt/svp_stack/local/share/fplll/strategies/default.json /opt/svp_stack/share/fplll/strategies/default.json \
                     /usr/local/share/fplll/strategies/default.json /usr/share/fplll/strategies/default.json; do
        [[ -f $c ]] && { echo "$c"; return 0; }
    done
    return 1
}
stage_preprocess() {
    if marker_done preprocess && [[ -s $PRE_BASIS ]]; then log "preprocess: reusing $PRE_BASIS"; return 0; fi
    [[ -s $RAW ]] || die "raw lattice missing; run the lattice stage first"
    local t0 t1 backend="" fplll_bin="" strat=""; t0=$(date +%s)
    fplll_bin=$(with_stack bash -c 'command -v fplll' 2>/dev/null || true)
    strat=$(find_strategies || true)
    if [[ $BGJ_PREPROCESS_BACKEND == cli || ( $BGJ_PREPROCESS_BACKEND == auto && -n $fplll_bin && -n $strat ) ]]; then
        [[ -n $fplll_bin ]] || die "fplll CLI not found (BGJ_PREPROCESS_BACKEND=cli)"
        [[ -n $strat ]] || die "fplll strategies default.json not found"
        backend="fplll-cli:$fplll_bin strategies=$strat"
        run_cmd "fplll -a lll" -- with_stack bash -c "'$fplll_bin' -a lll '$RAW' > '$LLL_BASIS.tmp' && mv -f '$LLL_BASIS.tmp' '$LLL_BASIS'"
        # fplll may return non-zero when it stops at -bkzmaxloops; accept if the full basis was written
        run_cmd "fplll -a bkz -b $BGJ_BKZ_BETA -s default.json -bkzmaxloops $BGJ_BKZ_LOOPS" -- with_stack bash -c \
            "'$fplll_bin' -a bkz -b $BGJ_BKZ_BETA -s '$strat' -bkzmaxloops $BGJ_BKZ_LOOPS '$LLL_BASIS' > '$PRE_BASIS.tmp'; rc=\$?; \
             rows=\$(grep -c '\\[' '$PRE_BASIS.tmp'); if [ \"\$rows\" -ge $DIM ]; then mv -f '$PRE_BASIS.tmp' '$PRE_BASIS'; exit 0; fi; \
             echo \"fplll bkz rc=\$rc rows=\$rows\" >&2; exit 1"
    else
        [[ -x $VENV_PY ]] || die "neither fplll CLI nor $VENV_PY (fpylll) available"
        backend="fpylll:$VENV_PY"
        run_cmd "fpylll LLL + BKZ-$BGJ_BKZ_BETA ($BGJ_BKZ_LOOPS loops)" -- with_stack "$VENV_PY" "$HELPERS" preprocess-fpylll \
            "$RAW" "$LLL_BASIS" "$PRE_BASIS" --beta "$BGJ_BKZ_BETA" --loops "$BGJ_BKZ_LOOPS"
    fi
    [[ $BGJ_DRY_RUN == 1 ]] && return 0
    "$PY3" -I "$HELPERS" basis-stats "$RAW" "$LLL_BASIS" --label lll --json "$LLL_BASIS.json" | tee -a "$BENCH_LOG"
    "$PY3" -I "$HELPERS" basis-stats "$RAW" "$PRE_BASIS" --label "bkz$BGJ_BKZ_BETA" --json "$PRE_BASIS.json" | tee -a "$BENCH_LOG"
    "$PY3" -I "$BGJ_SRC/tools/check_basis_det_mod.py" "$RAW" "$PRE_BASIS" | tail -1 | tee -a "$BENCH_LOG"
    t1=$(date +%s)
    record_stage preprocess preprocess "fplll LLL + pruned BKZ-$BGJ_BKZ_BETA x$BGJ_BKZ_LOOPS" "$BGJ_WORK/pre" "$BENCH_LOG" "$t0" "$t1" 0 \
        ",\"basis_out\":\"$(json_escape "$PRE_BASIS")\",\"stats\":\"$(json_escape "$PRE_BASIS.json")\",\"backend\":\"$(json_escape "$backend")\""
    mark preprocess
}

# ----------------------------------------------------------------------------
# stage: GPU pump-and-jump BKZ tours (dual hash OFF: --BDH 0)
# ----------------------------------------------------------------------------
FINAL_BASIS_FILE=$BGJ_WORK/bkz/final_basis.path
expected_pumps() {   # expected_pumps <dim> <bsd> <jump>; mirrors _run_bkz (bin_hd_sieve.cu:1047-1056):
    # pumps at index 0, JUMP, 2*JUMP, ...; the pump with index + BSD + 2 >= dim is the last one
    local n=$1 bsd=$2 jump=$3 need
    (( jump >= 1 )) || { echo "?"; return 0; }
    need=$(( n - bsd - 2 ))
    if (( need <= 0 )); then echo 1; else echo $(( (need + jump - 1) / jump + 1 )); fi
}
bkz_pump_plan() {    # "bkz124: 9 pumps; bkz134: 7 pumps" for $BGJ_BKZ_STAGES at $DIM
    local spec bsd d4f jump out=""
    for spec in $BGJ_BKZ_STAGES; do
        IFS=: read -r bsd d4f jump <<< "$spec"
        out+="bkz$(( bsd + d4f )): $(expected_pumps "$DIM" "$bsd" "$jump") pumps; "
    done
    printf '%s' "${out%; }"
}
stage_bkz() {
    [[ -s $PRE_BASIS ]] || die "preprocessed basis missing; run preprocess first"
    local in_basis=$PRE_BASIS i=0 spec bsd d4f jump name out wdir
    for spec in $BGJ_BKZ_STAGES; do
        IFS=: read -r bsd d4f jump <<< "$spec"
        i=$(( i + 1 )); name="bkz$(( bsd + d4f ))"; out=$BGJ_WORK/bkz/${name}.basis
        if marker_done "bkz_$i" && [[ -s $out ]]; then log "bkz_$i: reusing $out"; in_basis=$out; continue; fi
        preflight 1
        log "bkz_$i: $name expects $(expected_pumps "$DIM" "$bsd" "$jump") pumps (indices 0,$jump,.. until index + $bsd + 2 >= $DIM)"
        wdir=$BGJ_WORK/bkz/${name}_work
        rm -rf "$wdir"; mkdir -p "$wdir"
        cp "$in_basis" "$wdir/input.basis"          # bkz/pump derive '.input.basis_<idx>' names -> stay relative, cwd = wdir
        local -a E=("${COMMON_ENV[@]}" "HD_HOST_ARENA_INITIAL_GB=$BGJ_BKZ_ARENA_GB" "HD_BWC_CACHE_GB=$BGJ_BKZ_BWC_GB" "HD_BWC_SSD_GB=$BGJ_BWC_SSD_GB")
        run_hd_sieve "bkz_$i" bkz "$name GPU BKZ tour BSD$bsd/D4F$d4f/JUMP$jump (BDH 0)" "$wdir" "$BGJ_WORK/logs/${name}.log" "$BGJ_T_BKZ" E -- \
            --task bkz --input input.basis --output out.basis --BSD "$bsd" --D4F "$d4f" --JUMP "$jump" --BDH 0 || die "bkz stage $i failed"
        [[ $BGJ_DRY_RUN == 1 ]] && { in_basis=$out; continue; }
        [[ -s $wdir/out.basis ]] || die "bkz stage $i produced no out.basis"
        cp "$wdir/out.basis" "$out"
        "$PY3" -I "$HELPERS" basis-stats "$RAW" "$out" --label "$name" --json "$out.json" | tee -a "$BENCH_LOG"
        "$PY3" -I "$BGJ_SRC/tools/check_basis_det_mod.py" "$RAW" "$out" | tail -1 | tee -a "$BENCH_LOG"
        # annotate the stage record with the basis + stats paths (last record wins in the report)
        local last; last=$(tail -1 "$STAGES_JSONL")
        sed -i '$ d' "$STAGES_JSONL"; printf '%s\n' "${last%\}},\"basis_out\":\"$(json_escape "$out")\",\"stats\":\"$(json_escape "$out.json")\"}" >> "$STAGES_JSONL"
        rm -rf "$wdir"                                 # scratch only; logs kept under logs/
        mark "bkz_$i"; in_basis=$out
    done
    echo "$in_basis" > "$FINAL_BASIS_FILE"
    log "bkz: final preprocessed basis = $in_basis"
}

# ----------------------------------------------------------------------------
# stage: progressive sieve 60 -> TSD, then dual-hash lifting on the pool
# ----------------------------------------------------------------------------
SIEVE_DIR=$BGJ_WORK/sieve
final_basis() { [[ -s $FINAL_BASIS_FILE ]] && cat "$FINAL_BASIS_FILE" || echo "$PRE_BASIS"; }
sieve_env() {  # sieve_env <array-name> [extra...]
    local -n ref=$1; shift
    ref=("${COMMON_ENV[@]}" "HD_HOST_ARENA_INITIAL_GB=$BGJ_SIEVE_ARENA_GB" "HD_PWC_CACHE_GB=$BGJ_SIEVE_PWC_GB"
         "HD_BWC_CACHE_GB=$BGJ_SIEVE_BWC_GB" "HD_BWC_SSD_GB=$BGJ_BWC_SSD_GB" "$@")
}
stage_sieve() {   # stage_sieve <tsd> [<resume_from_csd>]
    local tsd=$1 from=${2:-}
    local basis; basis=$(final_basis)
    local stage="sieve_$tsd"
    if marker_done "$stage"; then log "$stage: already done"; return 0; fi
    preflight 1
    local -a E
    if [[ -z $from ]]; then
        rm -rf "$SIEVE_DIR"; mkdir -p "$SIEVE_DIR"
        sieve_env E
        run_hd_sieve "$stage" sieve "progressive sieve CSD 60->$tsd (MLD $BGJ_MLD)" "$SIEVE_DIR" "$BGJ_WORK/logs/sieve_${tsd}.log" "$BGJ_T_SIEVE" E -- \
            --task sieve --input "$basis" --TSD "$tsd" --MLD "$BGJ_MLD" || die "sieve to $tsd failed"
    else
        # resume from the CSD-<from> checkpoint in .pool (fully sieved -> skip re-sieving it)
        rm -rf "$SIEVE_DIR"/.bucket "$SIEVE_DIR"/.sol "$SIEVE_DIR"/.uid
        sieve_env E "HD_RESUME_COMPLETED_CSD=$from"
        run_hd_sieve "$stage" sieve "resume sieve CSD $from->$tsd (MLD $BGJ_MLD)" "$SIEVE_DIR" "$BGJ_WORK/logs/sieve_${tsd}.log" "$BGJ_T_SIEVE" E -- \
            --task sieve --input "$basis" --CSD "$from" --TSD "$tsd" --MLD "$BGJ_MLD" || die "sieve $from->$tsd failed"
    fi
    mark "$stage"
}
stage_dh() {      # stage_dh <csd of the pool>
    local csd=$1 stage="dh_$1" ddir=$BGJ_WORK/dh_$1
    local basis; basis=$(final_basis)
    if marker_done "$stage"; then log "$stage: already done"; return 0; fi
    [[ -d $SIEVE_DIR/.pool/0 ]] || die "no sieve pool to lift (run the sieve stage first)"
    preflight 1
    rm -rf "$ddir"; mkdir -p "$ddir"
    run_cmd "copy CSD-$csd pool checkpoint -> $ddir" -- cp -a --reflink=auto "$SIEVE_DIR/.pool" "$ddir/.pool"
    local -a E=("${COMMON_ENV[@]}" "HD_DH_MAXTIME=$BGJ_DH_MAXTIME" "HD_HOST_ARENA_INITIAL_GB=$BGJ_DH_ARENA_GB"
                "HD_PWC_CACHE_GB=$BGJ_SIEVE_PWC_GB" "HD_BWC_CACHE_GB=$BGJ_DH_BWC_GB" "HD_BWC_SSD_GB=$BGJ_BWC_SSD_GB")
    run_hd_sieve "$stage" dh "dual-hash lifting dh_final on CSD-$csd pool (ESD $(( DIM - csd )), POS 0, max ${BGJ_DH_MAXTIME}s)" \
        "$ddir" "$BGJ_WORK/logs/dh_${csd}.log" $(( BGJ_DH_MAXTIME + 3600 )) E -- --task dh --input "$basis" --POS 0 || die "dh at $csd failed"
    [[ $BGJ_DRY_RUN == 1 ]] || rm -rf "$ddir/.pool" "$ddir/.bucket" "$ddir/.sol" "$ddir/.uid"
    mark "$stage"
}
best_norm2_so_far() {
    "$PY3" -I "$HELPERS" report --work "$BGJ_WORK" --dim "$DIM" --seed "$SEED" --raw "$RAW" --known-norm2 "$KNOWN_NORM2" \
        --known-norm-int "$KNOWN_NORM_INT" --decide 2>/dev/null || echo none
}

# ----------------------------------------------------------------------------
# stage: report
# ----------------------------------------------------------------------------
stage_report() {
    [[ -s $RAW ]] || die "raw lattice missing"
    local rc=0
    "$PY3" -I "$HELPERS" report --work "$BGJ_WORK" --dim "$DIM" --seed "$SEED" --raw "$RAW" \
        --known-norm2 "$KNOWN_NORM2" --known-norm-int "$KNOWN_NORM_INT" --prev-record "$PREV_RECORD_NORM" | tee -a "$BENCH_LOG" || rc=${PIPESTATUS[0]}
    log "report written: $BGJ_WORK/report.txt, report.json, candidate_best.txt (pull them back and run tools/verify_vector.py locally)"
    return "$rc"
}

plan() {
    cat <<EOF
BGJ-Sieve-GPU known-answer benchmark plan
  engine      : $BGJ_REPO_URL  branch $BGJ_BRANCH  commit $BGJ_COMMIT
  install     : $BGJ_ROOT  (src $BGJ_SRC, bin $BGJ_BIN)
  compile     : CUARCH="$CUARCH"  CPPFLAGS="$CPPFLAGS_BGJ"
  config.h    : BGJ1_RED 12->8, BGJ2_RED 10->6, BUC 12->6, UT 16->8, DHB 24->6, DHR 32->8 (12 vCPU host)
  work dir    : $BGJ_WORK
  lattice     : $GEN_BIN --dim $DIM --seed $SEED   (canonical sha256 ${LATTICE_CANON_SHA256:-<unchecked>})
  preprocess  : fplll -a lll ; fplll -a bkz -b $BGJ_BKZ_BETA -s default.json -bkzmaxloops $BGJ_BKZ_LOOPS   (fpylll fallback)
  bkz stages  : $BGJ_BKZ_STAGES  (BSD:D4F:JUMP, --BDH 0; env HD_HOST_ARENA_INITIAL_GB=$BGJ_BKZ_ARENA_GB HD_BWC_CACHE_GB=$BGJ_BKZ_BWC_GB HD_BWC_SSD_GB=$BGJ_BWC_SSD_GB)
  bkz pumps   : $(bkz_pump_plan)  (_run_bkz: pump at 0,JUMP,2*JUMP,.. until index + BSD + 2 >= $DIM)
  sieve       : hd_sieve --task sieve --TSD $BGJ_TSD --MLD $BGJ_MLD  (env arena $BGJ_SIEVE_ARENA_GB / PWC $BGJ_SIEVE_PWC_GB / BWC $BGJ_SIEVE_BWC_GB GiB, BWC SSD budget $BGJ_BWC_SSD_GB GiB)
  dh          : hd_sieve --task dh --POS 0  on a copy of the CSD-$BGJ_TSD pool (ESD $(( DIM - BGJ_TSD )), HD_DH_MAXTIME=$BGJ_DH_MAXTIME)
  continuation: $( (( BGJ_TSD2 > BGJ_TSD )) && echo "if FAIL: resume --CSD $BGJ_TSD --TSD $BGJ_TSD2 then dh at $BGJ_TSD2" || echo "disabled" )
  threads     : pool $BGJ_POOL_THREADS, bucketer $BGJ_BUCKET_THREADS, bgj2 reducers $BGJ_REDUCER_THREADS; GPU-native BWC=$BGJ_GPU_NATIVE_BWC HBM BWC ${BGJ_HBM_BWC_GB} GiB
  guards      : RAM watchdog ${BGJ_RAM_LIMIT_GB} GiB, timeouts bkz ${BGJ_T_BKZ}s sieve ${BGJ_T_SIEVE}s, min free RAM ${BGJ_MIN_FREE_RAM_GB} GiB
  pass        : lattice vector with norm <= $KNOWN_NORM_INT (norm2 <= $KNOWN_NORM_INT2, HoF integer-norm criterion); exact_match flag = norm2 <= $KNOWN_NORM2 (our G6K vector); previous HoF record $PREV_RECORD_NORM
  common env  : ${COMMON_ENV[*]}
EOF
}

# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
main() {
    local what=${1:-all}
    write_helpers
    capture_env
    log "fable_bgj_bench.sh $what  (work dir $BGJ_WORK, dry-run=$BGJ_DRY_RUN, force=$BGJ_FORCE)"
    case $what in
        plan)       plan ;;
        build)      stage_build ;;
        lattice)    stage_lattice ;;
        preprocess) stage_lattice; stage_preprocess ;;
        bkz)        stage_bkz ;;
        sieve)      stage_sieve "$BGJ_TSD" ;;
        dh)         stage_dh "$BGJ_TSD" ;;
        report)     stage_report ;;
        all)
            plan | tee -a "$BENCH_LOG"
            stage_build
            stage_lattice
            stage_preprocess
            stage_bkz
            stage_sieve "$BGJ_TSD"
            stage_dh "$BGJ_TSD"
            if [[ $BGJ_DRY_RUN != 1 ]]; then
                local best; best=$(best_norm2_so_far)
                log "best lattice-vector norm2 after dh@$BGJ_TSD: $best (PASS gate norm <= $KNOWN_NORM_INT <=> norm2 <= $KNOWN_NORM_INT2; exact answer $KNOWN_NORM2)"
                if [[ $best == none || $best -gt $KNOWN_NORM_INT2 ]] && (( BGJ_TSD2 > BGJ_TSD )); then
                    log "known answer not reached -> continuing sieve $BGJ_TSD -> $BGJ_TSD2 and a second dh pass"
                    stage_sieve "$BGJ_TSD2" "$BGJ_TSD"
                    stage_dh "$BGJ_TSD2"
                fi
                stage_report
            fi
            ;;
        *) die "unknown stage '$what' (all|plan|build|lattice|preprocess|bkz|sieve|dh|report)" ;;
    esac
}
main "$@"
