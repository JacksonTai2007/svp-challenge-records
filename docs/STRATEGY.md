# Strategy and method

<!-- Sources: the private fact base facts_repo.md (records, parameters, economics, benchmark, profile), the Antigravity transcript timeline, the Claude Code transcript timelines, state/bench_plan_20261224.md, tools/remote_fast_blitz.py. Numbers are measured unless marked "model" or "estimate". -->

## 中文摘要

- 问题：SVP Challenge 对每个维度公开随机格基，谁找到比名人堂纪录更短的向量谁上榜；衡量标准是近似因子（向量长度 ÷ 高斯启发式）。
- 条件：单张 Colab A100（40 或 80 GB），12 个 vCPU，24 小时一到即回收；一个学生加两个 AI 代理；榜上有人用同样的开源工具收割同样的旧纪录。
- 第一阶段（Gemini）：接入与编译；官方生成器必须用 NTL 9.3.0；精确整数验算与"纪录减 0.5"规则；小素数选种；渐进泵日程；拿下 133、135、141；159/161 深筛失败。
- 第二阶段（Claude 审计）：命中概率被高估 22 倍；候选不落盘；阈值冻结；GPU 占空 76%，空转的是 CPU 插入；dh_dim 28 静默失效；int8 与 pnj-BKZ 实验。
- 第三阶段（收割）：按"每命中所需槽小时"排序只打便宜的旧纪录；每卡双槽；深度取"维度减 19"并用探针校准；qi_overlap 补丁慢两倍回滚；10 代理工作流发现 dh_dim=20 关掉了提升，A/B 实测叠加配置提速 39%，18.5 小时内再下 4 条。
- 竞争与诚实：133 和 135 被超；133 近失 0.003 被官网拒收，证明官网按整数比较；151 在我们放弃两天后被别人拿走。
- 再来一次：第一天就做经济学表；改参数前读源码；守护进程独立运行加看门狗；产出即回传；尊重用更便宜的卡做同样事情的对手。

## 0. The problem in plain words

A **lattice** is the set of all integer combinations of n basis vectors in n-dimensional space: an infinite, perfectly regular grid of points. Given a basis that is deliberately "ugly" (long, nearly parallel vectors), the **shortest vector problem** asks for the grid point closest to the origin. The best known algorithms take time exponential in n; at n = 130 the search space is astronomically large, which is why the hardness of this problem underpins the lattice-based schemes chosen for post-quantum cryptography.

The **SVP Challenge** (TU Darmstadt) turns this into a public benchmark. For each dimension n and a seed, a generator produces a random basis whose determinant is a large prime; the **Hall of Fame** lists, per dimension, the shortest vector anyone has submitted, with the submitter's name, date and notes. Submitting a shorter vector than the current entry replaces it.

How short is "short"? For a random lattice of that volume the **Gaussian heuristic (GH)** predicts the length of the shortest vector. The **approximation factor (AF)** is found length ÷ GH. A record at AF 0.97 means that seed's lattice happens to contain a vector 3% shorter than the typical shortest vector; the lower the AF of an existing record, the rarer such a seed is, and the more seeds one has to try. Old records with AF near 1 are the "soft" ones.

**Sieving** is the algorithm family that holds these records today. It fills memory with hundreds of millions of lattice vectors and repeatedly replaces pairs by their shorter differences until the set is "saturated". G6K (Eurocrypt 2019) organises this as **pumps**: sieve a small sub-lattice, insert the short vectors found into the basis, extend by one dimension, repeat, climbing to a **maximum sieving dimension (MSD)**; the gap f = n − MSD is the number of dimensions handled by cheaper lifting instead of sieving. G6K-GPU-Tensor (Eurocrypt 2021) moves the pairwise work to GPU tensor cores and adds **dual-hash lifting**, a fast filter that finds pairs whose difference, after lifting back to the full lattice, is unusually short. Memory is the hard limit: each vector costs about 370 bytes here, so a sieve at MSD 130 needs about 126 GiB of host RAM.

## 1. Where we started

- Hardware: Google Colab sessions, each a 12-vCPU Xeon host (6 cores, 2.2 GHz) with either an A100 40 GB and 83.5 GiB RAM or an A100 80 GB and 167 GiB RAM; every session is recycled after 24 hours and may die earlier. Over six days we used 16 sessions (plus two L4 sessions we barely used).
- Software: everything open source — G6K-GPU-Tensor, G6K, fplll/fpylll, NTL 9.3.0 for the official generator, and our own glue.
- People: one student directing two AI coding agents. Gemini (in the Antigravity IDE) did the bootstrap and the first records; Claude Code audited read-only from the first night and became the round-the-clock operator from the third day.
- Competition: the same week, other people were using the same engine on cheaper hardware for the same soft records (Chongyang Wang on a Colab L4, Yufeng Zou on an RTX 4080 laptop, Guohao Long), while the top of the table was being contested by groups with 250 GB to 2.6 TB of RAM and multiple GPUs, or Colab's new 48-core G4 machines.

## 2. Phase 1: making it run (Gemini, 19–20 December)

**Access.** Colab offers no ssh. Inside the VM we start an isolated sshd on 127.0.0.1:2222 (Ed25519 keys only), wrap it with wstunnel behind a cloudflared quick tunnel, and print one line `SVP_TUNNEL|node|wss://…|secret`. The student pastes that line to the controller, which writes an ssh `ProxyCommand` entry. Everything later (deploy, launch, monitoring) is plain ssh.

**Toolchain.** CUDA 13 and a 2021-era code base did not get along: Cython 3 choked on `embedsignature`, the CPU sieve path trapped with SIGILL under the `NOYR` build, `streams_per_thread = 2` dereferenced a null stream, and fpylll silently picked a 4× slower quad-double type at n ≥ 160. The build passed 24 minutes after it started; `cuobjdump` counted 6,400 `HMMA.16816` instructions in the sm_80 cubin, which is the proof that tensor cores are used. Later we recompiled with `MAX_SIEVING_DIM = 144` (saves 32 bytes per vector versus the default 160) and `madvise(MADV_HUGEPAGE)` on the big arrays (huge pages hold 86% of the sieve database), and measured 368.6 bytes per vector.

**The generator trap.** The site's bases come from NTL's random generator as it was before version 9.4 (2015). Modern NTL produces different matrices for the same seed, and a vector in the wrong lattice is worthless. We built NTL 9.3.0 in isolation, compiled the official generator against it, and checked all 19,600 entries of the official dimension-140, seed-0 example before trusting it. The same binary later let us scan thousands of seeds per minute.

**The verifier and the half-unit rule.** Before anything is submitted, a read-only script checks three things in exact arithmetic: the vector has n entries and is non-zero; its squared length satisfies 4·Σvᵢ² < (2·record − 1)², which is the same as length < record − 0.5 without any floating point; and solving x·B = v over the rationals gives integer coefficients, so the vector really is in the lattice. The script was tested on a real Hall-of-Fame vector plus five negatives and then locked read-only; it was never edited in six days. The half-unit margin looked like caution; on day six the site showed us it is simply the rule (section 5).

**Seeds: the small-prime filter.** The generator puts a prime p in the top-left corner of the basis and p is the lattice's determinant, so the lattice's volume is p and GH scales with p^(1/n). Seeds whose prime lands just above 2^(10n−1) give a slightly smaller lattice, hence a slightly shorter expected shortest vector. Gemini's scanner regenerates only p for thousands of seeds and keeps those with p / 2^(10n−1) ≤ 1.015; typically 20 to 80 of 5,500 pass. The model gain is a factor of about 1.4 to 1.5 in the per-seed probability of a record; all 15 records came from filtered seeds.

**Schedules.** A seed is preprocessed with LLL and progressive BKZ (block sizes 24, 44, 60), then pumped at sieve dimensions 76, 82, 88, 94, 100, 104 and onward to the target. The last pump is "boosted" (saturation ratio 0.5 instead of 0.375, lift radius 2.0, dual-hash acceptance 1e-5) and its down-sieve is skipped, because a seed that has not produced a record by then should be abandoned, not polished. A record watcher stops the seed the moment a vector below the threshold appears and moves to the next dimension. One parameter fix mattered here: the paper's `dh_min = 112` had disabled dual-hash lifting below dimension ~150; `dh_min = dim − 37` re-enabled it at 133–141.

**Results of phase 1.** Record 133 (2884 vs 2905) on 20 December 04:35Z, 135 (2907 vs 2910) at 08:13Z after the first schedule optimisations cut a canary run by 27.8%, and 141 (2908 vs 2978, a record from 2019) at 14:20Z. The deep attempts at 161 and 159 reached 3502.70 (d=126) and 3334.63 (d=130, record 3296) and taught us that the top 50 needs memory we did not have.

## 3. Phase 2: the audit (Claude, 19–21 December)

From the first night Claude Code worked next to Gemini under a strict rule: read everything, change nothing, report in writing. The findings shaped the rest of the week.

- **A 22× error in the hit-rate estimate.** The expected number of lattice vectors below a target length is proportional to (target/GH)^n. The code computed GH with a Stirling approximation that was 1.97% low; raised to the 159th power that inflates the expected count 22-fold, which is why every plan said "P = 100%" and every deep run missed. Fixed with the exact log-gamma formula; from then on only the conservative `p_succ_msd_r43` figure was quoted, and predictions were compared with outcomes daily.
- **Candidates were not persisted.** A record vector lived only on the Colab disk until the verification chain, which involved two network calls, had succeeded. Now every candidate is written to `state/candidates/` first.
- **Thresholds froze at launch.** A competitor's new record could silently make a run chase an obsolete target, or mark a dimension "solved" that no longer was. The daemon now pushes `record_live.json` to the nodes every cycle.
- **Where the GPU idles.** Sampling `nvidia-smi` against the kernel's phase log showed 76.6% GPU duty at the top layers; the idle 20% is the CPU-only phase that inserts new vectors into the database. This led to the two schedule changes that produced record 135, and later to the two-slots-per-GPU layout.
- **The dh_dim 28 trap.** Copying a competitor's `dh_dim = 28` into a 159@132 run left only l = 27 free dimensions; the kernel computes k = min(dh_dim, …) and, if k < dh_dim, disables the dual hash entirely. A 5.8-hour run ended exactly where it started (3309.13). Same mechanism, different numbers, bit us again on day six.
- **Experiments that did not pay.** int8 coordinate storage (176 instead of 320 bytes per entry): a CUDA crash at the first dual-hash layer and tens of millions of coordinate overflows; abandoned. pnj-BKZ preprocessing of the 159 basis: +13% model hit rate for 79 GPU-minutes at block size 108, nothing at block size 100. BGJ-Sieve-GPU, a competing engine: built, then lost with the node.

On 21 December at 07:04 Beijing the student's Google subscription expired and Claude Code took over operations. Its first act was the dh_dim 27 fix and a new layout: on each 40 GB card two 6-thread processes pinned to hyper-thread pairs (cores 0,1,2,6,7,8 and 3,4,5,9,10,11), which raised GPU utilisation during the low-dimension ramps from 16% to 71–77%. Records 136 (first seed of a slot, 68 minutes) and 145 (seventh seed, 6.1 hours, our best position) followed within 12 hours.

## 4. Phase 3: the harvest (22–25 December)

### 4.1 The pivot, in the student's words

After two 80 GB cards had spent another night on 159 without a hit:

> 调整战术，把低维全部收完了再集中资源干高维的。现在立刻切。
> ("Change tactics: harvest all the low dimensions first, then concentrate on the high ones. Switch now.")

Twenty-six minutes after the switch, dimension 132 fell. Two hours later:

> 机会低的就没必要跑了 我要收割榜单 那些老旧记录全都捡漏
> ("Don't run low-probability work. I want to harvest the board: pick up every old, stale record.")

### 4.2 Harvest economics

For every dimension 118–175 we computed:

- P(exists) = 1 − exp(−(AF_record)^n / 2) — the Poisson probability that a random lattice of dimension n contains at least one vector below the record (model). With the small-prime filter the effective AF is about 0.3% smaller, which multiplies this by ≈1.4.
- cost per seed in half-GPU slot-hours, first from the model 1.6 h × 1.2^(MSD − 113), later from measured seed times;
- capture probability ≈ 0.7 (the chance the sieve actually finds a vector that exists at the chosen depth);
- slot-hours per hit = cost ÷ (P × capture).

The first table (22 December 05:20Z) ranked 129 (23 slot-hours), 122 (25), 124 (26), 125 (27), 126 (29), 127 (33), 134 (39), 139 (57), 133 (59), 130 (67), and put 137, 138, 142, 143, 146 at 144–431 hours — dropped. The table was recomputed from measurements on 23 December (after 135 fell) and on 24 December (after the speed-up), which is how 139 moved from "excluded at 60 hours" to the head of a list at ≈24 hours and hit on its first seed.

Realised rates agreed with the model to within a factor of about two: 122 took ≈85 seeds at a model 1.1% per seed; 125 hit after ≈11 slot-hours against a model of 27; the first harvest-phase hit arrived 26 minutes after the switch.

### 4.3 Depth

Deeper sieving catches more of the record vectors that exist but costs about 1.45× per two extra dimensions. We calibrated with two tools: the capture model evaluated on our own checkpoints (for example 127 vs 2789.5: 1% at depth 108, 4% at 114; 122 vs 2703.5: 0.7% at 103 to 1.1% at 107), and a deep probe — one 122 seed re-sieved to depth 110 with a full down-sieve found 2888.0 where the shallow run had found 2884.5, i.e. nothing shorter existed. Observed best/GH medians across finished seeds (1.016–1.022) sit well above the textbook 1.0025, so "close but not below the record" usually means the lattice has no better vector, not that we stopped too early. We settled on hedged depths around dimension − 19 (122@104, 127@111, 129@113, 134@117), moved to dimension − 19 exactly after the benchmark, and went deeper only for targets with AF close to 1 (139@120, 145@120).

### 4.4 What did not work: qi_overlap

An 11-agent workflow produced a 282-line kernel patch that folds the CPU-only insertion phase into the GPU phase. It was correct (identical known-answer result) and in production it was 2.1–3.6× slower per pump, with GPU utilisation on the node dropping from 50% to 11%. The reason is the layout: with two 6-thread slots the 12 vCPUs are already saturated; hiding CPU work "behind" the GPU only starves the GPU. Rolled back within 25 minutes of switching in. The lesson generalised: on these machines the harvest is CPU-bound, which is also why an A100 is no faster than an L4 at these depths and why competitors with L4s could keep pace.

### 4.5 The optimisation workflow and the A/B benchmark

On 24 December at 04:47 Beijing the student asked for an algorithmic push. A ten-agent workflow (three profilers, three designers, two judges, a planner, an adversarial checker) parsed 188 seeds, 1,299 pumps and 113,634 iteration lines from six slot logs:

| where a full 129@113 seed's 3,921 s go | share |
|---|---|
| P: GPU bucket processing (+ CPU lifting inside it) | 37.8% |
| Qi: CPU-only insertion, GPU idle | 26.9% |
| B: bucketing | 10.7% |
| outside the kernel loop (basis/db recompute, insert chain, checkpoint) | 21.0% |
| BKZ-60 preprocessing | 2.6% |
| sort / saturation checks | 1.1% |

CPU-only phases 51.5%, GPU-involved 48.5%; two independent slots at 48.5% predict 73% GPU busy, matching the measured 71–77%. The top three pumps are 67% of a seed, and 4 of the 5 logged hits had appeared before the final pump.

The decisive finding was structural. The blitz used `dh_dim = 20`, but at 126@109 only l = dim − MSD = 17 dimensions are free; `reset_dual_vecs` computes k = min(dh_dim, min(dh_dim4free, l − ll)) and, because k < dh_dim, zeroes the dual-hash filter. The record-deciding top layers had been running without pair lifting: 143 iterations at n = 107–109 with zero lifts in the logs. Setting `dh_dim = 16` turns lifting on in the top four layers of every pump for every target.

Three candidate changes went to a controlled test on one slot's six cores, same seed (126 / 735047), while the rest kept harvesting:

| arm | change | seconds | best | verdict |
|---|---|---|---|---|
| C | production, depth 109 | 1614.5 | 2808.29 at d=109 only | baseline |
| V3 | depth 107 | 998.7 | 2905 | fast but lost the capture |
| V1 | dh_dim 16 | 1721.8 | 2875 | lifting active; this vector not reproduced |
| V4 | depth 107 + dh_dim 16 + step-3 schedule | 980.8 | 2808.29 at d=104 | −39%, capture kept → shipped |
| V2 | step-3 schedule | 1486.0 | 2808.29 at d=109 | −8%, pass |

The step-3 schedule replaces the old MSD−2/MSD−1/MSD tail with strides of three from the top (e.g. 76 82 88 94 100 104 107 110 for a target of 110) and turns off an "early rotate" heuristic that had skipped final pumps. Decision rule, written before the run: V3 missing while V4 hits means ship the whole stack, never the depth cut alone. Rolled out at seed boundaries on all four slots by 01:48Z. Measured afterwards: a 129 seed 1685 s instead of 3832 s (−56%); records 129, 126 (found by the lift at d=104), 139 and 130 within 18.5 hours.

### 4.6 Operations that made the harvest possible

Two slots per card, targets as `dim:record:msd` lists, `SOLVED` flags shared between nodes so a dimension taken by one slot is dropped by all, relaunches only at seed boundaries, checkpoints after each pump, a controller daemon that verifies and submits within about a minute, pre-wall log pulls, and a watchdog for the daemon itself. Details are in OPERATIONS.md.

## 5. Competition and honesty

- 133 was overtaken by Chongyang Wang (2852) about seven hours after we set it, with a Colab L4. 135 was overtaken by Guohao Long (2893) three days later. Both used G6K-GPU-Tensor. Soft records are soft for everyone.
- The 133 near miss: our best vector for seed 743733 had exact norm 2851.502937 against a record of 2852. By our rule it was 0.003 too long; with the student's approval we submitted it anyway, and the site replied that the vector's norm "is 2852" and "not short enough". The site rounds to integers and rejects ties. We now know the half-unit rule is not conservative; it is exact.
- 151: after an 80 GB card spent 6.2 hours to reach 3171 (record 3128) we moved on; Dixing Xu took it two days later with 3112.
- The top 50 remained out of reach: a 159 record needs sieving at MSD ≈ 132–134 with full databases, i.e. 140–250 GB of RAM and, in the entries we studied, hours on multi-GPU servers or Colab G4 machines we could not obtain.

## 6. If we did it again

1. Build the economics table on day one and start harvesting immediately; the top-50 attempt cost the first two nights.
2. Read `reset_dual_vecs` (and the other kernel guards) before touching any `dh_*` parameter; both silent failures were avoidable.
3. Run the controller daemon as an independent process with a watchdog from the start.
4. Pull every artefact home as it is produced; three sessions died an hour before their walls with results on them.
5. Measure before optimising the GPU: the 12 vCPUs, not the A100, were the bottleneck, so the right investments were schedule, depth and the lifting fix, not kernel tricks.
6. Treat other open-source harvesters as the real benchmark: with the same engine and cheaper cards they were as fast as we were until the dh_dim fix.

What we think generalises: the capture-vs-cost model for choosing depth, the slot-hours-per-hit ranking recomputed from measurements, the small-prime seed filter, the half-unit rule, and the habit of checking every parameter against the kernel's own guards.

## 7. Glossary

- **Lattice**: all integer combinations of a basis of n vectors.
- **SVP**: find the shortest non-zero lattice vector.
- **Basis / seed**: the challenge basis for dimension n is generated from a seed; different seeds, different lattices.
- **GH (Gaussian heuristic)**: predicted shortest length for a random lattice of that volume.
- **AF (approximation factor)**: found length ÷ GH; lower is better.
- **Sieving**: shortening a large set of vectors by pairwise differences until saturation.
- **Pump**: one sieve-and-insert step at a given sub-lattice dimension; a schedule is a list of pump dimensions.
- **MSD**: maximum sieving dimension of a run; f = n − MSD.
- **Lifting / dual-hash lifting**: extending vectors from the sieved sub-lattice to the full lattice; dual hash is a fast filter for promising pairs.
- **dh_dim, dh_min, dh_vecs**: dual-hash parameters: number of dual vectors, minimum dimension to enable it, vectors per hash.
- **Saturation ratio**: fraction of the expected number of short vectors at which a sieve stops.
- **Slot**: one of two processes sharing a GPU, each with six CPU threads.
- **Record − 0.5 rule**: a vector counts only if its exact length is below the record minus one half, which is what the site's integer rounding requires.
- **24-hour wall**: Colab recycles a VM 24 hours after boot.
