#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline_sim.py -- host-side simulation of the fragment software pipeline used by
kernel_bucketing / kernel_triple_sieve in cuda/GPUStreamGeneral.cu (G6K-GPU-Tensor).

It models, per b-block, the register/shared slots of the kernel
    frags[0], frags[1]           (compute registers)
    frags_cache[0], frags_cache[1]  (prefetch registers)
    shared[0], shared[1]         (shared-memory staging)
and records which (a-fragment, b-block, b-fragment) products are accumulated into
cfrags for every processed b block.

Two schedules are simulated:
  * "orig" : the unmodified loop  for r in 0..R-1 step 2   (correct only for even R)
  * "patch": even part + odd tail (this patch)              (correct for every R >= 3)

For each schedule and each R in 2..12 it checks that every b block accumulates exactly
the set {(F_k, block, F_k) : k = 0..R-1} once (all K fragments, same block, no garbage).

Run:  python pipeline_sim.py
"""
import sys

B = 2


def simulate(R: int, nblocks: int, patched: bool):
    """Return dict block -> list of (a_frag, b_block, b_frag) mma products, plus the
    final pipeline state, following the kernel code line by line."""
    bstep = 1  # one b block per step
    bid = 0
    bid_end = nblocks

    # a side: the same aid block for all b blocks -> represent a fragment by its index only.
    # b side: (block, frag)
    def A(f):
        return ("A", f)

    def Bf(blk, f):
        return ("B", blk, f)

    # ---- prologue (before the bid loop) ----
    cache = [None, None]      # (a, b) pairs
    shared = [None, None]
    frags = [None, None]
    # Preload G0 -> frags_cache[1]
    cache[1] = (A(0), Bf(bid, 0))
    # frags_cache[1] -> shared_frags[0]
    shared[0] = cache[1]
    # Preload G1,2 -> frags_cache[0..1]
    for i in range(B):
        cache[i] = (A(i + 1), Bf(bid, i + 1))
    # shared_frags[0] -> frags[0]
    frags[0] = shared[0]

    products = {}
    R_even = (R // B) * B
    r_limit = R_even if patched else ((R + B - 1) // B) * B  # orig loop: r < R step 2 -> ceil

    rounds = 0
    while bid < bid_end:
        rounds += 1
        if rounds > nblocks + 2:
            # the kernel's bid loop would never terminate (happens for R=2: r+i+3 == R never holds)
            products["HANG"] = True
            break
        cur = []
        rng = range(0, r_limit, B) if patched else range(0, R, B)
        for r in rng:
            # frags_cache -> shared_frags
            for i in range(B):
                shared[i ^ 1] = cache[i]
            # G -> frags_cache
            for i in range(B):
                fa = (r + i + 3) % R
                cache_a = A(fa)
                if r + i + 3 == R:
                    bid += bstep
                if bid < bid_end:
                    cache_b = Bf(bid, fa)
                else:
                    cache_b = cache[i][1]  # stale (not reloaded)
                cache[i] = (cache_a, cache_b)
            # shared_frags[1] -> frags[1]
            frags[1] = shared[1]
            # compute frags[0]
            cur.append((frags[0][0][1], frags[0][1][1], frags[0][1][2]))
            # shared_frags[0] -> frags[0]
            frags[0] = shared[0]
            # compute frags[1]
            cur.append((frags[1][0][1], frags[1][1][1], frags[1][1][2]))

        if patched and R_even < R:
            # ---- odd tail ----
            for i in range(B):
                shared[i ^ 1] = cache[i]
            # register shift cache[0] <- cache[1]
            cache[0] = cache[1]
            # G -> cache[1] : fragment 2 of (already advanced) bid
            cache_b = Bf(bid, 2) if bid < bid_end else cache[1][1]
            cache[1] = (A(2), cache_b)
            # compute frags[0]
            cur.append((frags[0][0][1], frags[0][1][1], frags[0][1][2]))
            # shared[1] -> frags[0]
            frags[0] = shared[1]

        # 'process results' uses block (bid - bstep)
        products[bid - bstep] = cur

    state = (frags[0], cache[0], cache[1])
    return products, state


def check(R: int, patched: bool, nblocks: int = 4) -> bool:
    products, _ = simulate(R, nblocks, patched)
    ok = True
    for blk in range(nblocks):
        got = products.get(blk)
        want = [(k, blk, k) for k in range(R)]
        if got is None or sorted(got) != sorted(want):
            ok = False
            print(f"  R={R:2d} {'patch' if patched else 'orig '} block {blk}: BAD")
            print(f"      got : {got}")
            print(f"      want: {want}")
    return ok


def main() -> int:
    rc = 0
    print("fragment-pipeline simulation (R = VECDIM/16 fragments per row)")
    print("R= 2 (VECDIM= 32): skipped -- pre-existing: the bid loop never advances for R=2 "
          "(r+i+3 == R never holds), VECDIM=32 is unused by the siever")
    for R in range(3, 13):
        o = check(R, patched=False)
        p = check(R, patched=True)
        vec = 16 * R
        print(f"R={R:2d} (VECDIM={vec:3d}): orig={'OK ' if o else 'BAD'}  patch={'OK ' if p else 'BAD'}")
        if not p:
            rc = 1
        if R % 2 == 0 and not o:
            rc = 1  # the original must be right for even R (regression in the model itself)
        if R % 2 == 1 and o:
            rc = 1  # the model must reproduce the odd-R defect of the original schedule
    print("exit", rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
