#!/usr/bin/env python3
"""
Quantisation-error / false-negative analysis for an INT8 tensor-core pair search
in G6K-GPU-Tensor (kernel_triple_sieve).  CPU only, numpy only.

Model
-----
* yr coordinates of a sieve vector are ~ isotropic Gaussian; squared lengths follow the
  saturated-db law  P(len <= s) = (s/s_max)^(n/2),  s_max = 4/3 (gh^2 units);
  lenbound ~ 0.999*s_max (cdb[size - max_results].len in gpu_sieve.cpp).
* pair test (as in kernel_prepare_len_and_ips):   <x,y> > (len_x + len_y - lenbound)/2
  i.e. cos(x,y) > thr(x,y) ~ 0.5 for typical pairs.
* schemes:
    A  unit vector * 127, one global scale 1/127                  (task text)
    B  per-vector absmax scale  s_x = max_i|x_i|/127              (DeepSeek-style)
    C  per-bucket absmax scale  S = max_{bucket}|x_ij|/127        (additive thresholds -> cheap epilogue)
    C2 per-bucket scale from a k-sigma clip (S = 4.5 sigma_coord/127), clipping allowed
    H  fp16 baseline: fp16 inputs, exact products, fp16 accumulator rounded after every 16-term k-step
* error is measured on pairs constructed with a prescribed cosine c near thr, and
  FN/FP rates are integrated over the exact cosine density p(c) ~ (1-c^2)^((n-3)/2).
"""
import numpy as np, math, sys, json

rng = np.random.default_rng(20261222)

def sample_len(n, size, s_max=4.0/3.0):
    u = rng.random(size)
    return s_max * u ** (2.0 / n)

def bucket_absmax_sigma_units(n, M=65536):
    # distribution of max |g| over M*n standard normals (inverse CDF of the max)
    N = M * n
    u = rng.random()
    from math import erf, sqrt
    # solve (2*Phi(m)-1)^N = u  ->  Phi(m) = (1 + u^(1/N))/2
    p = (1.0 + u ** (1.0 / N)) / 2.0
    # inverse normal CDF via bisection (no scipy)
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1 + erf(mid / sqrt(2))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def quantise(v, s):
    q = np.rint(v / s)
    return np.clip(q, -127, 127)

def fp16_dot(x, y, k=16):
    # emulate HMMA m16n16k16 with fp16 accumulate: products exact (fp16*fp16 fits in fp32),
    # 16-term partial sums in fp32, accumulator rounded to fp16 after each k-step.
    xh = x.astype(np.float16).astype(np.float32)
    yh = y.astype(np.float16).astype(np.float32)
    acc = np.float16(0)
    n = x.shape[-1]
    for r in range(0, n, k):
        part = np.sum(xh[..., r:r + k] * yh[..., r:r + k], axis=-1, dtype=np.float32)
        acc = (acc.astype(np.float32) + part).astype(np.float16)
    return acc.astype(np.float32)

def fp16_dot_batch(X, Y, k=16):
    xh = X.astype(np.float16).astype(np.float32)
    yh = Y.astype(np.float16).astype(np.float32)
    acc = np.zeros(X.shape[0], dtype=np.float16)
    for r in range(0, X.shape[1], k):
        part = np.sum(xh[:, r:r + k] * yh[:, r:r + k], axis=1, dtype=np.float32)
        acc = (acc.astype(np.float32) + part).astype(np.float16)
    return acc.astype(np.float32)

def make_pairs(n, c, N, s_max=4.0/3.0):
    """pairs (x,y) with cos(x,y) = c exactly; lengths from the saturated-db law."""
    g = rng.standard_normal((N, n))
    xhat = g / np.linalg.norm(g, axis=1, keepdims=True)
    z = rng.standard_normal((N, n))
    z -= np.sum(z * xhat, axis=1, keepdims=True) * xhat
    zhat = z / np.linalg.norm(z, axis=1, keepdims=True)
    yhat = c * xhat + math.sqrt(max(0.0, 1 - c * c)) * zhat
    lx = sample_len(n, N, s_max); ly = sample_len(n, N, s_max)
    return xhat * np.sqrt(lx)[:, None], yhat * np.sqrt(ly)[:, None], lx, ly

def errors_for_scheme(scheme, X, Y, n, S_bucket=None):
    """returns estimated <x,y> for the scheme (same units as X,Y)."""
    if scheme == 'A':
        nx = np.linalg.norm(X, axis=1); ny = np.linalg.norm(Y, axis=1)
        qx = quantise(X / nx[:, None], 1.0 / 127); qy = quantise(Y / ny[:, None], 1.0 / 127)
        return (nx * ny / 127.0 ** 2) * np.sum(qx * qy, axis=1)
    if scheme == 'B':
        sx = np.max(np.abs(X), axis=1) / 127; sy = np.max(np.abs(Y), axis=1) / 127
        qx = quantise(X, sx[:, None]); qy = quantise(Y, sy[:, None])
        return sx * sy * np.sum(qx * qy, axis=1)
    if scheme in ('C', 'C2'):
        S = S_bucket
        qx = quantise(X, S); qy = quantise(Y, S)
        return S * S * np.sum(qx * qy, axis=1)
    if scheme == 'H':
        return fp16_dot_batch(X, Y)
    raise ValueError(scheme)

def cos_density_log(c, n):
    return 0.5 * (n - 3) * np.log1p(-c * c)

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 132
    s_max = 4.0 / 3.0
    lenbound = 0.999 * s_max
    sigma_coord = math.sqrt(s_max / n)                     # coordinate std of a top-length vector
    # per-bucket scale: absmax over 65536 vectors (expected max of 65536*n normals)
    m_bucket = np.mean([bucket_absmax_sigma_units(n) for _ in range(64)])
    S_C = m_bucket * sigma_coord / 127.0
    S_C2 = 4.5 * sigma_coord / 127.0
    print(f"n={n}  s_max={s_max:.4f} lenbound={lenbound:.4f}  sigma_coord={sigma_coord:.5f}")
    print(f"per-vector absmax ~ {math.sqrt(2*math.log(2*n)):.2f} sigma (asymptotic), per-bucket absmax ~ {m_bucket:.2f} sigma  -> S_C = {S_C:.3e}, S_C2(4.5sig) = {S_C2:.3e}")
    print(f"typical |q| per coordinate: C: {sigma_coord/S_C:.1f}  B: ~{127/math.sqrt(2*math.log(2*n)):.1f}  A: {127*sigma_coord/math.sqrt(s_max):.1f}")

    # ---- 1. error std at the threshold region (c = 0.5) ----
    N = 20000
    X, Y, lx, ly = make_pairs(n, 0.5, N, s_max)
    true_ip = np.sum(X * Y, axis=1)
    norms = np.sqrt(lx * ly)
    sig = {}
    print("\nerror of the estimated inner product at cos=0.5 (in cosine units, i.e. divided by |x||y|):")
    for sch, Sb in (('A', None), ('B', None), ('C', S_C), ('C2', S_C2), ('H', None)):
        est = errors_for_scheme(sch, X, Y, n, Sb)
        e = (est - true_ip) / norms
        sig[sch] = float(np.std(e))
        print(f"  {sch:2s}: std = {sig[sch]:.2e}   mean = {np.mean(e):+.2e}   max|e| = {np.max(np.abs(e)):.2e}")

    # ---- 2. FN / FP integrated over the cosine density around the threshold ----
    # threshold in cosine units for a pair:  thr = (lx+ly-lenbound)/(2 sqrt(lx ly)); use the typical pair (lx=ly=s_max)
    thr = (2 * s_max - lenbound) / (2 * s_max)
    print(f"\nthreshold cos for a typical pair: {thr:.4f}; tail mass P(cos>thr) = {math.exp(cos_density_log(thr,n))/ (n*thr):.2e} (approx)")
    # grid around thr
    smax = max(sig.values())
    cs = np.linspace(thr - 8 * smax, thr + 8 * smax, 161)
    dc = cs[1] - cs[0]
    logw = cos_density_log(cs, n); w = np.exp(logw - logw.max())
    # tail mass above the grid: numeric integration of the exact density on [c_end, 1]
    ct = np.linspace(cs[-1], 1.0, 20001)
    tail_above = float(np.sum(np.exp(cos_density_log(ct, n) - logw.max())) * (ct[1] - ct[0]))
    Npc = 4000
    slacks = [0.0, 1.0, 2.0, 2.5, 3.0]
    results = {}
    for sch, Sb in (('A', None), ('B', None), ('C', S_C), ('C2', S_C2), ('H', None)):
        joint_tp = {k: np.zeros(len(cs)) for k in slacks}   # P(pass & true | c)
        joint_fp = {k: np.zeros(len(cs)) for k in slacks}   # P(pass & !true | c)
        p_true = np.zeros(len(cs))
        for i, c in enumerate(cs):
            Xc, Yc, lxc, lyc = make_pairs(n, c, Npc, s_max)
            true_ipc = np.sum(Xc * Yc, axis=1)
            est = errors_for_scheme(sch, Xc, Yc, n, Sb)
            # pair-specific threshold in ip units (exactly what the kernel compares against)
            T = 0.5 * (lxc + lyc - lenbound)
            sig_ip = sig[sch] * np.sqrt(lxc * lyc)       # error std in ip units
            is_true = true_ipc > T
            p_true[i] = np.mean(is_true)
            for k in slacks:
                ok = est > T - k * sig_ip
                joint_tp[k][i] = np.mean(ok & is_true)
                joint_fp[k][i] = np.mean(ok & ~is_true)
        true_mass = np.sum(w * p_true) * dc + tail_above
        row = {}
        for k in slacks:
            found_true = np.sum(w * joint_tp[k]) * dc + tail_above   # above the grid everything passes
            fp = np.sum(w * joint_fp[k]) * dc
            row[k] = (1 - found_true / true_mass, fp / true_mass)
        results[sch] = row
    print("\nmissed true pairs (FN) and false positives relative to #true pairs, by slack k (in sigma units):")
    print("scheme  " + "  ".join(f"k={k:<3}: FN%   FP%  " for k in slacks))
    for sch in results:
        print(f"  {sch:3s}  " + "  ".join(f"{100*results[sch][k][0]:7.3f} {100*results[sch][k][1]:7.1f}  " for k in slacks))
    json.dump({'n': n, 'sigma_cos': sig, 'thr': thr, 'S_C': S_C, 'S_C2': S_C2,
               'fn_fp': {s: {str(k): v for k, v in r.items()} for s, r in results.items()}},
              open(f"int8_error_analysis_n{n}.json", "w"), indent=1)

if __name__ == '__main__':
    main()
