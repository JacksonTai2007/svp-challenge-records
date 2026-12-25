# Results

<!-- Every number here is taken from the submission packages in results/hall_of_fame_ready/ (WIN_*.txt and *.submitted.json), results/leaderboard_targets.json (synced 2026-12-25T11:19:47Z), the pulled campaign logs and the benchmark summary; the private fact base facts_repo.md cites the exact lines. Nothing was re-measured for this document. -->

## 中文摘要

- 2026 年 12 月 20 日至 24 日共提交 **15 条**通过本地精确验算与官网确认的名人堂纪录；2026 年 12 月 25 日收手时 **13 个维度**仍为我们持有：122、124、125、126、127、129、130、132、134、136、139、141、145。
- 被重新打破的两条：133（2884，约 7 小时后被 Chongyang Wang 的 2852 超越）和 135（2907，12 月 23 日被 Guohao Long 的 2893 超越）。
- 最大改进 141 维（2978 → 2908，−70.15）；最小改进 135 维（−2.51）和 129 维（−2.56）；最快命中 124 维 310 秒；最慢 145 维 6.1 小时。
- 名人堂"位置"是按维度从高到低排序的行号，不是名次；我们位置最高的是 145 维，第 96 位（共 1166 条）。
- 15 条里 9 条来自 A100 40 GB（83.5 GB 内存）会话，6 条来自 A100 80 GB（167 GB 内存）会话；这种浅筛不需要大内存。
- 12 月 24 日的 A/B 基准：同一颗 126 维种子，生产配置 1615 秒，叠加配置（深度 107、`dh_dim` 16、步长 3 日程）981 秒（−39%），且在更浅的层抓到同一条向量；上线后 18.5 小时内出 4 条纪录。
- 本文把"实测"与"估计"分开标注；无法从日志证明的数字列在最后一节。

## 1. Headline numbers

| | |
|---|---|
| Verified records submitted | 15 (first 2026-12-20 04:35Z, last 2026-12-24 19:50Z) |
| Dimensions held at the final sync (2026-12-25 11:19Z) | 13: 122, 124, 125, 126, 127, 129, 130, 132, 134, 136, 139, 141, 145 |
| Overtaken by others | 133 (by Chongyang Wang, 2852, same day) and 135 (by Guohao Long, 2893, 2026-12-23) |
| Best Hall-of-Fame position | 145 @ #96 (the table is sorted by dimension, so "position" is a row number, not a rank) |
| Largest / smallest improvement | 141: −70.15 · 135: −2.51 |
| Fastest / slowest hit | 124: 310 s · 145: 6 h 8 min |
| GPU sessions used | 16 Colab VM sessions (6 × A100-80GB/167 GiB, 8 × A100-40GB/83.5 GiB, 2 × L4); 6 reached the 24 h wall, 5 died early, 2 were discarded within minutes, 1 was left idle at the end |
| Records per hardware class | 9 on 40 GB cards, 6 on 80 GB cards |
| Operators | Gemini (Antigravity) for 133, 135, 141; Claude Code for the other 12 (one of them, 124, submitted by hand after a monitoring stall) |

![records over time](../SHOWCASE/figures/records_timeline.png)

![improvement over the previous entry](../SHOWCASE/figures/records_af.png)

## 2. The complete records table

Conventions: "norm" is the integer the site shows; "exact norm" is √(Σ vᵢ²) printed by `tools/verify_vector.py`; "AF (site)" is the approximation factor reported by the site after submission; "verified" is the local exact check; "submitted" is the HTTP POST by the daemon. All 15 passed the same rule, 4·Σvᵢ² < (2·record − 1)², i.e. exact norm < record − 0.5, and an exact rational solve proving x·B = v with integer x.

| # | dim | seed | norm | exact norm | ‖v‖² | AF (site) | previous record | verified (UTC) | submitted (UTC) | position then → final | machine / slot | time to hit | depth & where found | era |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 122 | 511739 | **2690** | 2689.555539489750 | 7233709 | 0.9645 | 2704 (seed 49, AF 0.96937; Jim Johnson, 2022-02-12) | 2026-12-22T14:15:27.337737+00:00 | 2026-12-22T14:15:40.331000+00:00 | #212 → #223 | Node-06 / A100-80GB, 167 GiB / slot a | 8.1 min (484.5 s) | MSD 104; final pump d=104 (tag blitz_d104) | Claude |
| 2 | 124 | 512116 | **2740** | 2740.053466631628 | 7507893 | 0.9749 | 2743 (seed 3, AF 0.97261; Jim Johnson, 2021-10-21) | 2026-12-23T12:53:35.750921+00:00 | 2026-12-23T12:53:47.987403+00:00 | #202 → #210 | Node-06 / A100-40GB, 83 GiB / slot a | 5.2 min (309.9 s) | MSD 106; pump 5/7 at d=100 (blitz_d100; first seen as sieve_l24_r124:best_lift_i0) | Claude |
| 3 | 125 | 812226 | **2730** | 2729.713904422953 | 7451338 | 0.9674 | 2753 (seed 10, AF 0.97402; Jim Johnson, 2022-02-12) | 2026-12-22T08:14:16.791509+00:00 | 2026-12-22T08:14:30.918514+00:00 | #194 → #204 | Node-01 / A100-80GB, 167 GiB / slot b | 12.8 min (766.6 s) | MSD 106; final pump d=106 (blitz_d106; kernel goal_r0 exit at n=104) | Claude |
| 4 | 126 | 734052 | **2763** | 2762.974665102813 | 7634029 | 0.9754 | 2775 (seed 5, AF 0.97512; Jim Johnson, 2022-02-12) | 2026-12-24T05:49:27.006828+00:00 | 2026-12-24T05:49:42.893710+00:00 | #192 → #196 | Node-01 / A100-80GB, 167 GiB / slot a | 8.8 min (530.3 s) | MSD 107; pump 6 at d=104 by dual-hash lift (sieve_l22_r126:best_lift_i0) | Claude (V4 config) |
| 5 | 127 | 630309 | **2785** | 2784.973788027456 | 7756079 | 0.9794 | 2790 (seed 3, AF 0.97573; N. Tateiwa et al., 2020-06-07) | 2026-12-23T15:34:35.511521+00:00 | 2026-12-23T15:34:49.973300+00:00 | #185 → #191 | Node-06 / A100-40GB, 83 GiB / slot b | 15.3 min (917.5 s) | MSD 111; pump 7 at d=108 (blitz_d108) | Claude |
| 6 | 129 | 634779 | **2815** | 2815.441883612588 | 7926713 | 0.9827 | 2818 (seed 1, AF 0.98161; Yuga Miyagi and Eiichiro Fujisaki, 2019-04-11) | 2026-12-24T02:36:45.681450+00:00 | 2026-12-24T02:37:01.553740+00:00 | #175 → #179 | Node-06 / A100-40GB, 83 GiB / slot b | 25.6 min (1535.5 s) | MSD 110; final pump d=110 (blitz_d110) | Claude (V4 config) |
| 7 | 130 | 743945 | **2798** | 2797.651336389151 | 7826853 | 0.9728 | 2812 (seed 52, AF 0.97515; Ziyu Zhao, Jintai Ding, Bo-Yin Yang, 2024-05-04) | 2026-12-24T19:50:42.978285+00:00 | 2026-12-24T19:50:55.099995+00:00 | #171 → #173 | Node-01 / A100-80GB, 167 GiB / slot a | 31.0 min (1860.1 s) | MSD 111; final pump d=111 (blitz_d111) | Claude (V4 config) |
| 8 | 132 | 500824 | **2838** | 2837.607442899740 | 8052016 | 0.9794 | 2865 (seed 4, AF 0.98687; Jim Johnson, 2022-04-18) | 2026-12-22T00:56:01.504521+00:00 | 2026-12-22T00:56:15.340384+00:00 | #158 → #164 | Node-06 / A100-80GB, 167 GiB / slot a | 26.1 min (1566.8 s) | MSD 113; pump 8/11 at d=110 (blitz_d110; goal_r0 exit at n=107) | Claude |
| 9 | 133 | 65444 | **2884** | 2883.772875938741 | 8316146 | 0.9917 | 2905 (seed 1842, AF 0.99894; Yuta Imaizumi and Masaya Yasuda, 2026-10-25) | 2026-12-20T04:35:35.098852+00:00 | not recorded (Gemini era; live on the site by 2026-12-20 06:51Z) | #147 → overtaken (2852, 2026-12-20) | Node-06 / A100-40GB, 83.5 GiB / single process | 49.9 min (2994.9 s) | MSD 113; MSD 113 (tag pre_insert_l21:best_lift_i0) | Gemini |
| 10 | 134 | 623194 | **2872** | 2872.073467026914 | 8248806 | 0.9841 | 2876 (seed 203, AF 0.98534; Yufeng Zou, 2026-12-19) | 2026-12-23T02:55:44.079453+00:00 | 2026-12-23T02:55:57.198336+00:00 | #148 → #152 | Node-06 / A100-40GB, 83 GiB / slot b | 1 h 11 min (4292.4 s) | MSD 118; pump 10/13 at d=114 (blitz_d114; goal_r0 exit during down-sieve at n=112) | Claude |
| 11 | 135 | 61484 | **2907** | 2907.488950967828 | 8453492 | 0.9926 | 2910 (seed 2, AF 0.99321; Yuta Imaizumi and Masaya Yasuda, 2026-10-20) | 2026-12-20T08:13:24.458937+00:00 | not recorded (Gemini era; live on the site by 2026-12-20 08:17Z) | #136 → overtaken (2893, 2026-12-23) | Node-06 / A100-40GB, 83.5 GiB / single process | 46.9 min (2812.5 s) | MSD 114; d=114 (blitz_d114), pump_ec21 + multi_bucket 4 canary | Gemini |
| 12 | 136 | 200677 | **2892** | 2892.129319376988 | 8364412 | 0.9838 | 2914 (seed 0, AF 0.98959; Tadanori Teruya, 2019-04-04) | 2026-12-21T00:28:37.250571+00:00 | 2026-12-21T00:28:50.881247+00:00 | #135 → #142 | Node-01 / A100-40GB, 83.5 GiB / slot b | 1 h 7 min (4066.0 s) | MSD 116; pump d=114 (blitz_d114) | Claude |
| 13 | 139 | 740106 | **2920** | 2919.940067878106 | 8526050 | 0.9828 | 2942 (seed 159, AF 0.99007; Yuta Imaizumi and Masaya Yasuda, 2026-10-25) | 2026-12-24T12:25:02.208846+00:00 | 2026-12-24T12:25:18.642935+00:00 | #123 → #125 | Node-01 / A100-80GB, 167 GiB / slot a | 2 h 35 min (9341.3 s) | MSD 120; final pump d=120 (blitz_d120) | Claude (V4 config) |
| 14 | 141 | 108354 | **2908** | 2907.854019719697 | 8455615 | 0.9926 | 2978 (seed 0, AF 0.99519; Tadanori Teruya, 2019-04-04) | 2026-12-20T14:20:56.536583+00:00 | not recorded (Gemini era; live on the site by 2026-12-20 14:22Z) | #112 → #119 | Node-06 / A100-40GB, 83.5 GiB / single process | 3 h 36 min (12977.4 s) | MSD 118; d=118 (blitz_d118) | Gemini |
| 15 | 145 | 300955 | **3016** | 3015.696934375203 | 9094428 | 0.9944 | 3035 (seed 12, AF 0.99602; A. Kaul, K. Sarpatwar, S. Nishad, V. Ramakrishna, 2026-07-15) | 2026-12-21T11:28:09.994897+00:00 | 2026-12-21T11:28:26.008675+00:00 | #92 → #96 | Node-01 / A100-40GB, 83.5 GiB / slot b | 6 h 8 min (22098.1 s) | MSD 120; top pump d=120, second top repeat (blitz_d120) | Claude |

Improvement per record (previous record − exact norm):

- 122: 2704 → 2689.555539489750 (−14.44)
- 124: 2743 → 2740.053466631628 (−2.95)
- 125: 2753 → 2729.713904422953 (−23.29)
- 126: 2775 → 2762.974665102813 (−12.03)
- 127: 2790 → 2784.973788027456 (−5.03)
- 129: 2818 → 2815.441883612588 (−2.56)
- 130: 2812 → 2797.651336389151 (−14.35)
- 132: 2865 → 2837.607442899740 (−27.39)
- 133: 2905 → 2883.772875938741 (−21.23)
- 134: 2876 → 2872.073467026914 (−3.93)
- 135: 2910 → 2907.488950967828 (−2.51)
- 136: 2914 → 2892.129319376988 (−21.87)
- 139: 2942 → 2919.940067878106 (−22.06)
- 141: 2978 → 2907.854019719697 (−70.15)
- 145: 3035 → 3015.696934375203 (−19.30)

## 3. Records that were overtaken, and the near miss

| dim | our entry | overtaken by | when | their notes on the site |
|---|---|---|---|---|
| 133 | 2884 (seed 65444, 2026-12-20 04:35Z) | Chongyang Wang, 2852, seed 880396, AF 0.98082 | seen at the 2026-12-20 09:22Z sync, about 7 hours after ours | "NVIDIA L4 + 12-core Xeon (Colab), G6K-GPU-Tensor + BKZ pre-reduction" |
| 135 | 2907 (seed 61484, 2026-12-20 08:13Z) | Guohao Long, 2893, seed 710300, AF 0.9875 | daemon leaderboard check 2026-12-23 ~20:06Z | "G6K-GPU-Tensor, fpylll BKZ-50" |

Both were taken with the same open-source engine on weaker hardware. After 135 fell we queued it again at depth 119, then 116; 24 more seeds produced no hit.

**The near miss (dimension 133, seed 743733, 2026-12-24).** The pump at d=111 produced a vector with ‖v‖² = 8131069, exact norm 2851.502937; the final pump at d=114 did not improve it. The record was 2852. Our safety rule requires exact norm < 2851.5, so neither the on-node watcher nor the verifier counted it, and the daemon did not package it. With the student's explicit go-ahead we fetched the official basis, confirmed lattice membership (`verify_vector.py --record 2853`), and posted the vector by hand. The site answered: "Euclidean norm of submitted vector is 2852 … Your vector is not short enough, sorry! (Norm to beat in dimension 133 is 2852)". In plain words: the site rounds the length to a whole number and does not accept a tie, so a vector only 0.003 too long is worth nothing. The "record − 0.5" rule we had treated as caution turned out to be the site's own rule. The vector and its checkpoint are kept under `results/near_miss/`.

Other documented misses: dimension 135 seed 833372 reached 2905.65 (record 2893) and stayed there after being resumed twice across session walls; dimension 159 seed 111 reached 3334.63 at MSD 130 and 3309.13 at MSD 132 (record 3296, later 3242); dimension 151 reached 3258 on a 40 GB card (MSD 128) and 3171 on an 80 GB card (MSD 132) against a record of 3128, which another team then took with 3112.

## 4. Effort per dimension

Seed counts come from the campaign logs pulled before each 24 h wall (`grep -c START_BLITZ`, which includes crash restarts); logs of the Gemini-era sessions, the L4 session and the final hours of the last Node-06 VM were never pulled, so some dimensions have no count. "Model" is the pre-run estimate; "slot-hours" means hours of one half-GPU slot (two slots per card).

| dim | seeds in pulled logs | hits | measured time per seed (s) | model P(exist) per seed | slot-hours per hit (model, 2026-12-22) | notes |
|---|---|---|---|---|---|---|
| 122 | 69 | 1 | ≈528 median (122@103), 741–872 pure sieve | 1.1% | 25 | status reports at the time counted ≈85 seeds before the hit |
| 124 | 35 | 1 | 889 (124@106) | 1.5% | 26 | hit was the 13th seed of its list |
| 125 | 9 | 1 | 1248–1328 | 1.8% | 27 | hit ≈11 slot-hours after the queue was enabled |
| 126 | 78 | 1 | 1583 (126@109); 981 (126@107, V4) | 2.0% | 29 | 11th seed under V4 on that slot |
| 127 | 22 | 1 | 2422 (127@111) | 2.1% | 33 | first seed of a fresh VM's list |
| 129 | 43 | 1 | 3921 (129@113); 1535–1685 (129@110, V4) | 4.4% | 23 | 2nd seed after the V4 switch |
| 130 | 38 | 1 | ≈3800 (130@113); 1860–2020 (130@111, V4) | 1.8% | 66 | ≈32nd 130 seed across both nodes |
| 132 | 1 | 1 | 1567 | — | — | first seed of the low-dimension campaign |
| 133 | 36 (+ Gemini-era seeds) | 0 (+1 Gemini-era) | 5663 (133@113); ≈3300 (133@114, V4) | 3.7% | 59 | near miss 2851.50 |
| 134 | 12 | 1 | 5760 (134@114); 4292 to hit at 134@118 | 6.5% | 39 | 3rd seed of the 134@118 list |
| 135 (harvest phase) | 37 | 0 | ≈4800 (135@116, V4) | 8.7% (vs 2893) | ≈15 (V4 estimate) | Gemini-era: 1 hit in 6 seeds at 135@114 |
| 136 | not pulled | 1 | 4066 to hit | — | — | first seed cycle of its slot (inferred) |
| 139 | 4 | 1 | 9341 to hit (139@120) | 11.5% | 57 (24 under V4 timings) | first seed at depth 120 after five fruitless seeds at 118 |
| 141 | not pulled | 1 | 12977 to hit | — | — | Gemini era |
| 145 | not pulled | 1 | 22098 to hit (7th seed overall) | — | — | two top repeats at depth 120/121 |

Rates quoted at the time: four of the five logged harvest hits (124, 132, 134, 127) appeared before the final pump, at 35–70% of a non-hit seed's duration. After the V4 rollout (2026-12-24 01:13Z) the four slots produced 129 after 1.4 h, 126 after 4.6 h, 139 after 11.5 h and 130 after 18.5 h.

## 5. The 2026-12-24 A/B benchmark

One seed (dimension 126, seed 735047, GH 2832.54) was run five times on the same six cores of one GPU while the other slot kept harvesting. Production had found this seed's best vector, 2808.29 (AF 0.991), only in the final pump at depth 109, which makes it a genuine capture test.

| arm | change | schedule | seconds | vs C | best | where found | verdict |
|---|---|---|---|---|---|---|---|
| C | production (dh_dim 20), depth 109 | 76 82 88 94 100 104 108 109 | 1614.5 | — | 2808.29 | final pump d=109 only | baseline; dual-hash lifting active only at n=106 |
| V3 | depth 107 only | 76 82 88 94 100 104 107 | 998.7 | −38% | 2905.29 | — | lost the capture |
| V1 | dh_dim 16 only, depth 109 | 76 82 88 94 100 104 108 109 | 1721.8 | +7% | 2875.39 | — | lifting confirmed active at n=106..109; vector not reproduced this time |
| V4 | depth 107 + dh_dim 16 + step-3 schedule | 76 82 88 94 100 104 107 | 980.8 | −39% | 2808.29 | pump 6 at d=104 | strong pass → rolled out to all four slots |
| V2 | step-3 schedule only, depth 109 | 76 82 88 94 100 104 106 109 | 1486.0 | −8% | 2808.29 | final pump d=109 | pass |

Reading: the marginal 2808 vector was caught in two arms out of four, so a vector at AF 0.991 is caught about half the time at either depth; V4 saves 39% per seed, which is roughly +65% hits per unit time. Real record vectors are shorter and easier to lift. Measured after rollout: a 129 seed took 1685 s at depth 110 versus 3832 s at depth 113 (−56%).

Behind the benchmark was a profile of 188 seeds and 1299 pumps: in a full 129@113 seed, GPU-involved phases took 48.5% of the time and CPU-only phases 51.5% (CPU insertion alone 26.9%), the top three pumps took 67%, and with `dh_dim = 20` but only 17 free dimensions the dual-hash lifter had been silently disabled in the record-deciding layers (143 iterations with zero lifts).

## 6. Final leaderboard snapshot (our 13 dimensions)

| dim | norm | AF | HoF position (2026-12-25 11:19Z) | date |
|---|---|---|---|---|
| 122 | 2690 | 0.9645 | #223 | 2026-12-22 |
| 124 | 2740 | 0.9749 | #210 | 2026-12-23 |
| 125 | 2730 | 0.9674 | #204 | 2026-12-22 |
| 126 | 2763 | 0.9754 | #196 | 2026-12-24 |
| 127 | 2785 | 0.9794 | #191 | 2026-12-23 |
| 129 | 2815 | 0.9827 | #179 | 2026-12-24 |
| 130 | 2798 | 0.9728 | #173 | 2026-12-24 |
| 132 | 2838 | 0.9794 | #164 | 2026-12-22 |
| 134 | 2872 | 0.9841 | #152 | 2026-12-23 |
| 136 | 2892 | 0.9838 | #142 | 2026-12-21 |
| 139 | 2920 | 0.9828 | #125 | 2026-12-24 |
| 141 | 2908 | 0.9719 | #119 | 2026-12-20 |
| 145 | 3016 | 0.9944 | #96 | 2026-12-21 |

## 7. Honest notes

- Measured: every norm, seed, timestamp, position, runtime and benchmark figure above. Estimated: the model probabilities and slot-hours per hit, and the per-seed times marked "≈".
- The three Gemini-era submissions (133, 135, 141) have no recorded submission timestamp in the repository; their "live" times come from the Antigravity transcript (06:51Z, 08:17Z, 14:22Z on 2026-12-20).
- Seed counts differ between the pulled logs and the status reports made at the time (122: 69 vs ≈85; 124: 13th-of-list vs "8th"); restarts and list ranks explain part of it, not all.
- Which physical VM carried which node label changed several times; the "machine" column uses the GPU and RAM actually observed at submission time.
- The exact norm of Chongyang Wang's 2852 is unknown (anywhere in [2851.5, 2852.5)); our 2851.503 may or may not be the shorter vector. The site compares integers.
- The post-rollout capture-efficiency metric (hits ÷ Σ P_msd) defined on 2026-12-23 was never computed; "4 records in 18.5 h" is the only yield figure.
