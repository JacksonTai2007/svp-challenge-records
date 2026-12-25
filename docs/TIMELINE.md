# Timeline: six days, hour by hour

<!-- Sources: the Antigravity transcript (steps s0–s2141), the Claude Code transcripts, state/fable_audit_report.md §10.3, the WIN packages. Times UTC; Beijing = UTC+8. Where sources disagree, facts_repo.md was preferred and the disagreement is listed at the end. -->

## 中文摘要

- 12 月 19 日（周五）晚：搭 Colab 隧道、编译 CUDA 13 版 G6K-GPU-Tensor、冲 159/161 维，Antigravity 服务器重启丢了一夜。
- 12 月 20 日：改打老旧软纪录，小素数选种；133、135、141 三条纪录；133 当天被超；手滑删掉 80 GB 会话；Claude 审计报告修了四个要命的问题。
- 12 月 21 日：Google 会员到期，Claude 接手值班；136、145 两条；三个会话在墙前一小时同时消失。
- 12 月 22 日：下令"把低维全部收完"，经济学排序；132、125、122 三条；内核补丁上线即慢两倍，回滚。
- 12 月 23 日：134、124、127 三条；135 被超；151 维失败；夜里启动 10 代理优化工作流。
- 12 月 24 日：A/B 实测提速 39% 并全线切换；129、126、139、130 四条；133 近失被官网拒收；守护进程加看门狗。
- 12 月 25 日：Node-01 退役，Node-06 跑完手头种子即停；转入开源整理。

## 2026-12-19 (Friday; Beijing evening of the 19th)

| UTC | Beijing | event |
|---|---|---|
| 14:50 | 22:50 | The student posts the mission brief to Gemini in Antigravity: three Colab A100 sessions, goal = at least two verified record dimensions. |
| 14:52–14:56 | 22:52 | Gemini writes the leaderboard sync (1097 Hall-of-Fame rows), the official-basis fetcher (19,600/19,600 element parity with the official dimension-140 file) and the exact verifier, self-tests it on a real Hall-of-Fame vector and locks it read-only. |
| 14:56–15:42 | 22:56–23:42 | Tunnel design (sshd on localhost + wstunnel + cloudflared quick tunnel); three rounds of paste debugging (`!` history expansion in the terminal, gzip CRC errors from terminal line truncation, a CPU-only tab mistaken for a GPU). All three nodes online at 15:42. |
| 15:21–15:45 | 23:21–23:45 | Build on Node-06: NTL 9.3.0 + official generator, fplll, fpylll, G6K-GPU-Tensor (python3 branch) for CUDA 13 / sm_80. Cython 3 fails on `embedsignature`; fixed; import passes 24 minutes after the start. `cuobjdump` later shows 6,400 `HMMA.16816` tensor-core instructions. |
| 16:16–17:03 | — | First campaigns on dimensions 161, 156, 159; the student pastes a node script into the wrong terminal and a running campaign is overwritten (hostname guard added). |
| 17:30–18:04 | 01:30–02:04 (20th) | Student pastes the Eurocrypt'21 quantitative plan; recompile with `MAX_SIEVING_DIM=144`, huge-page `madvise`, `shortest_x` accessor; memory measured at 368.6 B per vector. |
| 17:48–18:29 | 01:48–02:29 (20th) | In parallel, Claude Code is given a strictly read-only audit brief and writes `state/fable_audit_report.md` plus three audit tools. |
| 19:17 → 03:03 | 03:17 → 11:03 (20th) | Antigravity server restart kills every background task for 7.75 hours; the external daemon keeps running. |

## 2026-12-20 (Saturday)

| UTC | Beijing | event |
|---|---|---|
| 03:34–03:45 | 11:34 | Dimension 134, the fast-track target, was taken overnight by Yufeng Zou (2876). Gemini finds that `dh_min = 112` had disabled dual-hash lifting at these dimensions, builds the small-prime seed scanner (`svp_scan_small_p`) and the blitz script. |
| 04:04 | 12:04 | Student pastes Claude's audit summary; Gemini applies the fixes within ten minutes: CLI contract break in the auto-launcher, candidate vectors persisted before any network step, the Stirling-approximation bug that inflated expected hits 22×, the frozen record threshold. |
| **04:35** | **12:35** | **Record 1: dimension 133, seed 65444, norm 2884** (previous 2905, Imaizumi & Yasuda, 2026-10). 49.9 minutes of sieving. Submitted 06:51; position 145. |
| 06:40–07:10 | 14:40 | Claude measures GPU duty from the logs: 76.6% at the top layer, the idle 20% is CPU insertion; proposes skipping the final down-sieve and `multi_bucket 4`. |
| **08:13** | **16:13** | **Record 2: dimension 135, seed 61484, norm 2907** (previous 2910) — the very canary run of those two proposals (−27.8% wall time). Position 136. |
| 09:07 | 17:07 | Record 1 is overtaken: Chongyang Wang, 2852, "NVIDIA L4 + 12-core Xeon (Colab), G6K-GPU-Tensor + BKZ pre-reduction". Our 133 lasted about seven hours. |
| 13:58 | 21:58 | Node-01 finishes the 159-dimension deep sieve at MSD 130: 3334.63, 38.6 above the record 3296, after 16,723 s. |
| 14:04–14:10 | 22:04 | Gemini advises "Disconnect and delete runtime" on the 80 GB node; the slot is gone and Colab offers only an L4. Rule from then on: Reconnect, never Delete. |
| **14:20** | **22:20** | **Record 3: dimension 141, seed 108354, norm 2908** (previous 2978, Teruya, 2019-04; −70.15, the largest cut of the campaign). Position 112. |
| 14:33–15:10 | 22:33–23:10 | Cluster rebuilt from the artifact bundle; Node-06 comes back as the 80 GB machine. |
| 15:09 | 23:09 | A competitor's recipe (`dh_dim 28`) is tried at 159@132: with only 27 free dimensions the kernel silently zeroes the dual hash; the run ends at 3309.13 after 5.8 h. |
| 20:15 | 04:15 (21st) | Last Gemini planning step. |
| 23:04 | 07:04 (21st) | Student: 「你来继续吧，我谷歌会员到期了」 ("you take over, my Google subscription expired"). Claude Code becomes the operator; diagnoses the dh_dim 28 bug, relaunches all three nodes (dual 6-thread slots on the 40 GB cards), creates the 40-minute check-in schedule. |

## 2026-12-21 (Sunday)

| UTC | Beijing | event |
|---|---|---|
| **00:28** | **08:28** | **Record 4: dimension 136, seed 200677, norm 2892** (previous 2914, Teruya, 2019). First seed of a Node-01 slot, 67.8 minutes. Candidate to live in about seven minutes. |
| 04:56 | 12:56 | Antigravity reports its final server restart; the Gemini transcript ends. |
| 07:11 | 15:11 | Boosted 159@132 attempt with dh_dim 27 ends at 3309.13 unchanged after 7.85 h; a plain attempt follows and also misses. |
| **11:28** | **19:28** | **Record 5: dimension 145, seed 300955, norm 3016** (previous 3035, Kaul et al., 2026-07). 6.14 hours, seventh 145 seed overall. Position 92, our best. |
| 12:14–13:05 | 20:14–21:05 | Student pushes for the top 50 (「把所有算力集合起来砸到前50」); analysis: top 50 means a 159-dimension record; separate Colab VMs cannot be pooled; int8 storage tried and crashed; competitors' pnj-BKZ preprocessing studied (+13% model hit rate for 79 GPU-minutes). |
| 13:17–13:48 | 21:17–21:48 | All three Colab sessions vanish one to two hours before their walls; cause never confirmed. Node-05's experiment outputs are lost. |
| 15:00–15:09 | 23:00 | Two new A100-80GB/167 GiB sessions; the student tried for a Colab G4 (48 cores, 176 GiB) and could not get one. |
| 15:31 / 16:32 | 23:31 / 00:32 | Both cards start 159@132 attempts with two top passes after pnj-BKZ preprocessing. |
| 21:50 | 05:50 (22nd) | Double top pass measured at 12–13 h per attempt instead of 7.5; single-pass chain adopted for the next boundary. |

## 2026-12-22 (Monday)

| UTC | Beijing | event |
|---|---|---|
| 00:21–00:27 | 08:21–08:27 | Student: 「什么时候开始打榜，都挂一个晚上了」, then 「调整战术，把低维全部收完了再集中资源干高维的」 and 「现在立刻切」. Both 159 attempts (≈9 h each) are killed; four slots switch to low dimensions. |
| **00:56** | **08:56** | **Record 6: dimension 132, seed 500824, norm 2838** (previous 2865, Jim Johnson, 2022). First seed, 26 minutes. |
| 03:20–04:12 | 11:20 | Daemon false-offline fixed (probe timeout 40 → 100 s; ssh stdin hang found and fixed). |
| 04:08–04:25 | 12:08 | Student: 「继续 检查所有并优化100倍」. Audit: hardware at its limit, no 100×; an 11-agent engineering workflow starts in parallel. |
| 05:15–05:23 | 13:15 | Student: 「机会低的就没必要跑了 我要收割榜单 那些老旧记录全都捡漏」. The harvest doctrine: every dimension 118–175 ranked by slot-hours per hit; four slots on 122, 125, 129, 134 → 126, 133; up to 40 small-prime seeds per dimension. |
| 06:25–07:14 | 14:25 | The qi_overlap kernel build (CPU insertion hidden behind GPU work) is switched in at seed boundaries, measured 2.1–3.6× slower per pump in the two-slot layout (GPU utilisation 50% → 11%), and rolled back. Top repeats 2 → 1. |
| **08:14** | **16:14** | **Record 7: dimension 125, seed 812226, norm 2730** (previous 2753, Jim Johnson, 2022). |
| 10:40–11:44 | 18:40 | Student: 「看看为什么开始接近记录但是破不了」. Depth analysis on real checkpoints; a deep probe on a 122 seed finds 2888 versus 2884.5 shallow — no shorter vector existed. Hedged depths adopted. |
| 11:49–11:56 | 19:49 | Student: 「尽可能的在卡到期之前刷多几个记录做贡献吧」, 「在断连之前把卡吃尽了 别浪费每一秒」. |
| **14:15** | **22:15** | **Record 8: dimension 122, seed 511739, norm 2690** (previous 2704, Jim Johnson, 2022), after roughly 85 seeds of the day. |
| 14:33 / 14:44 | 22:33 | Node-06 reaches its 24 h wall; Node-01 disconnected by the student to reconnect both together. |
| 16:01–16:14 | 00:01 (23rd) | New sessions: an A100-40GB and an L4. The 40 GB card tries 151@128 directly. |
| ~20:30 | 04:30 (23rd) | The L4 session dies after 4.7 hours. |

## 2026-12-23 (Tuesday)

| UTC | Beijing | event |
|---|---|---|
| **02:55** | **10:55** | **Record 9: dimension 134, seed 623194, norm 2872** (previous 2876, Yufeng Zou, 2026-12-19). Third seed at depth 118, 71.5 minutes. |
| 04:22 | 12:22 | 151@128 on the 40 GB card ends at 3258 (record 3128): a 40 GB card cannot reach 151. |
| 06:32 | 14:32 | The dead L4 slot becomes an A100-80GB; it starts a 151 chain (blitz to 118, then one pump straight to 132). |
| 12:33 → 12:53 | 20:33 → 20:53 | **Record 10: dimension 124, seed 512116, norm 2740** (previous 2743). The hit happens at 12:33 but the candidate line enlarges the daemon's probe output, the ssh channel stalls and the node is marked offline; found and submitted by hand 21 minutes later. Fix: candidates pulled in a separate ssh call. |
| 14:50–15:18 | 22:50 | Node-06 wall; new Node-06 (A100-40GB) deployed in 56 s. |
| 15:08–15:29 | 23:08 | The 151 attempt on the 80 GB card ends at 3171.04 (AF 1.025; record 3128). Student: 「切到收割」; Node-01 joins the harvest. |
| **15:34** | **23:34** | **Record 11: dimension 127, seed 630309, norm 2785** (previous 2790, Tateiwa et al., 2020). First seed of the fresh list, 15 minutes. |
| 18:57–19:20 | 02:57 (24th) | The daemon dies with a Claude Code process restart (23-minute gap, nothing missed); restarted via WMI so it no longer depends on the tool process. |
| ~20:06 | 04:06 (24th) | Record 2 (135) is overtaken by Guohao Long (2893, "G6K-GPU-Tensor, fpylll BKZ-50"). Targets re-ranked; 135 re-queued at depth 119. |
| 20:47 | 04:47 (24th) | Student: 「那我们也得抓紧抢了 优化算法和编排工作流 他们用L4都行 我们可是A100啊」. |
| 20:52 → 22:49 | 04:52 → 06:49 (24th) | Ten-agent optimisation workflow (profile → three design angles → two judges → plan → adversarial check): CPU-only phases 51.5%; `dh_dim 20` silently disables dual-hash lifting where l = dim − MSD < 20; depth dim − 19; step-3 top schedule. |
| 23:17 | 07:17 (24th) | A/B benchmark starts on one slot's cores. |

## 2026-12-24 (Wednesday)

| UTC | Beijing | event |
|---|---|---|
| 00:46–01:13 | 08:46–09:13 | Benchmark verdict: V4 (depth 107 + dh_dim 16 + step-3) 981 s vs 1615 s and the capture kept; V2 passes too. Rolled out to all four slots at seed boundaries (01:07, 01:12, 01:13, 01:48). |
| **02:37** | **10:37** | **Record 12: dimension 129, seed 634779, norm 2815** (previous 2818, Miyagi & Fujisaki, 2019). Second seed after the switch; 1535 s for the whole seed (old depth: 3832 s). |
| 02:51 | 10:51 | Bug fixed: a dimension solved by the other node was skipped seed by seed (≈100 s of BKZ each) instead of as a whole. |
| **05:49** | **13:49** | **Record 13: dimension 126, seed 734052, norm 2763** (previous 2775, Jim Johnson, 2022). Found by the dual-hash lift at d=104 — the mechanism that had been switched off. 530 s. |
| 06:21 | 14:21 | Node-01 wall; its promising 135 seed (2905.65 at d=110) is checkpointed and resumed on the next VM. |
| 07:03 → 08:17 | 15:03 → 16:17 | New Node-01 (A100-40GB) dies after 1.4 hours. |
| 08:42–09:12 | 16:42–17:12 | New Node-01 (A100-80GB). The standard deploy is cut twice by the tunnel mid-stream; a robust deploy (scp with retries, unpack inside tmux, MD5 checks) is written and used from then on. |
| 09:38 | 17:38 | Leaderboard re-check (1160 rows, no competitor moves). With the new seed times, 139@120 costs ≈24 slot-hours per hit and moves to the head of a list. |
| **12:25** | **20:25** | **Record 14: dimension 139, seed 740106, norm 2920** (previous 2942, Imaizumi & Yasuda, 2026-10). First seed at depth 120, 2.6 hours. |
| 12:52–13:19 | 20:52 | The daemon exits silently (27-minute gap, nothing missed); a Windows scheduled task now restarts it whenever its heartbeat is older than 7 minutes. |
| 14:53 | 22:53 | Node-06 wall. |
| **19:50** | **03:50 (25th)** | **Record 15: dimension 130, seed 743945, norm 2798** (previous 2812, Zhao, Ding, Yang, 2024). About the 32nd 130 seed; the d=108 best was still 2903. |
| 23:05–23:33 | 07:05–07:33 (25th) | Dimension 133 near miss: exact 2851.503 vs record 2852. Student: 「手工提交试试」. The site rounds to 2852 and rejects the tie. Also noticed: 151 taken by Dixing Xu (3112) on the 24th. |
| 23:39 | 07:39 (25th) | New Node-06 session deployed in 95 s. |

## 2026-12-25 (Thursday)

| UTC | Beijing | event |
|---|---|---|
| 08:23 | 16:23 | Node-01 reaches its wall and is retired; its last 133 and 135 seeds did not hit. |
| 10:39 | 18:39 | Student issues the wind-down order: no new seeds, finish the running ones, keep everything, stop the daemon and monitors afterwards. |
| 11:04 / 11:20 | 19:04 / 19:20 | Node-06 slot b (135 seed 8, 2975.67) and slot a (133 seed 12, 2943.11) finish and stop. Daemon, watchdog and monitors stopped; all state and checkpoints kept. |
| 11:17 | 19:17 | Student: open-source everything and write it up for the university showcase. |

## By the numbers

| | |
|---|---|
| Campaign | 2026-12-19 14:50Z → 2026-12-25 11:20Z (5 days 20.5 hours) |
| Records / held | 15 / 13 |
| Colab VM sessions | 16 (6 × A100-80GB, 8 × A100-40GB, 2 × L4); 6 reached the 24 h wall, 5 died early, 2 discarded within minutes, 1 left idle |
| Hardware per VM | Intel Xeon 2.20 GHz, 6 cores / 12 threads; 83.5 or 167 GiB RAM; CUDA 13.0, driver 580.82.07 |
| Seeds in pulled logs | 188 in the six logs profiled on 12-23; ≈69 (122), 78 (126), 43 (129), 38 (130), 36 (133), 37 (135) in the pre-wall pulls |
| Local daemon restarts | 5; final guard: a 5-minute Windows scheduled task |
| Scheduled check-ins by the operator agent | 195 (every ~30–40 minutes, 12-21 → 12-25) |
| Agent workflows | 11 agents / 77 min (engineering, 12-22) and 10 agents / 117 min (optimisation, 12-23) |
| Hall-of-Fame size | 1097 rows on 12-19 → 1166 on 12-25 |

## Where the sources disagree

- Seed counts: 122 "≈85" (status report) vs 69 START_BLITZ lines in the pulled logs; 124 "13th of its list" (log) vs "8th" (change log).
- Why all three sessions died on 12-21 13:17–13:48Z, and why the L4 (12-22) and an A100-40 (12-24) died early: never confirmed.
- Exact submission times of the three Gemini-era records are known only from the Antigravity transcript.
- Node labels (Node-01/05/06) were attached to different physical VMs over the week; this chronicle names the hardware, not the label, wherever it matters.
