# 校正后的 126@109 单槽 A/B 基准计划（Node-01 slot-a 核组，2026-12-24，可直接执行）

## 0. 本轮核实的事实（只读，2026-12-23 22:28–22:43Z）
- 生产脚本三处一致：本地 `tools/remote_fast_blitz.py`、Node-01 与 Node-06 的 `/opt/svp_stack/tools/remote_fast_blitz.py`、`/opt/svp_work/bench/remote_fast_blitz_bench.py` 均为 md5 `d464bdbab8fde23bcf3f2e965beb0c28`；`remote_gpu_solver.py` 三处 `c8a5920875a9fc05229899df39c91861`。
- 所有 flag 存在（argparse L400-451）：`--targets --explicit-first-seeds --max-seeds-per-dim --top-repeats --skip-final-down-sieve --up-lift-off --final-pump-boost --threads --work-dir --node-id --down-sieve-min-n-gap`。
- `SieverParams.dh_dim` 存在（节点 `g6k/siever_params.pyx` L59 / L121-122 默认 20 / L218 setter），无取值校验。`siever.pyx reset_dual_vecs` L1302-1316：`dual_hash_d4f=min(dh_dim4free, l-ll)`，`k=min(dh_dim, dual_hash_d4f)`，`n<dh_min` 或 `k<dh_dim` 时双哈希置零；k=16 <= MAX_LIFT（`GPUStreamGeneral.cu` L2110-2128 按 MAX_LIFT 步长拷贝 k 列）。
- 日志证实：`state/checkpoints/wall_20261223/Node-06/campaign_a.log` dim126 n=107/108/109 共 81+39+23 次迭代 `#Ql` 全 0（n=106 为 32/58 次 >0；dim124 n=105/106 即 l=19/18 也全 0）。`summarize_bench.py` 在该日志的 dim126 种子上给出 `PUMP 8/8 DH-active:n=106`、`PUMP 7/8 n=105..106`。
- 对照种子 735047（`/opt/svp_work/a/campaign.log` L13279-14383）：GH=2832.54 bkz60=91.8s init_best=4364.92 sched=[76,82,88,94,100,104,108,109]；best 76:4020.03 82:3697.37 88:3636.60 94:3239.17 100:2991.38 104:2926.85 108:2926.85 109:2808.29；dt 15.8/24.7/36.8/75.5/157.2/300.4/527.8/445.0 s；tot=1675.4 s。Node-01a 15 颗完整 126@109 种子 tot 1577.9–1710.2 s。备用抓捕种子 734937：best 108:2887.23 → 109:2822.84，tot 1678.6 s。
- `record_live.json` `"126": 2775`；`state/leaderboard_targets.json` 126=2775（synced 22:34Z）；无 `SOLVED_DIM_126.flag`（现有 flag：122/124/125/127/132/134/136/141/145）。
- Node-01：A100-SXM4-80GB，RAM 167 GiB（used 16），VRAM 2303 MiB，load ≈11，`cpu.max=max`，siblings (0,6)(1,7)(2,8)(3,9)(4,10)(5,11)；boot `2026-12-23T06:32:30Z`（22:41Z 时 uptime 16.2 h，22 h 线 = 04:32Z）；tmux 会话 `0 / svp_a / svp_b / svp_cf / svp_wst`（`svp_cf`、`svp_wst` 是隧道，绝不能动）；节点上无 daemon 进程；两槽日志 `Qi overlap` 计数 0（基线内核）。
- 22:41Z：slot a 在 126 种子 #16（735415）的 `[DONE #6/8]`（tot 680.8 s）→ 种子边界约 22:57–22:59Z；slot b 在 129 种子 832288 的 d=100（22:34Z 起，重泵 110–113 约 23:05–23:40Z）。
- 本地 `cluster/mission_daemon.py` 正在运行（`--loop --interval 90`）：只读探测，`cat /opt/svp_work/*/candidates_breaking_record.jsonl` 与 `*/live_status.json`，无 relaunch 逻辑；`monitor_tick.py` 未运行，其自动拉起条件（无 svp_a/svp_b 且 VRAM<500 MiB）在基准期间不成立。
- 工具验证：`patch_s2.py` 在生产副本上 7 个日程全部 OK、py_compile OK；sed 锚 `^        dh_dim=20,$` 唯一命中（v1 在 L226，经 patch_s2 的 v4 在 L240）；节点 GNU grep 3.11 支持 `\[DONE #([0-9]+)/\1\]`（BACKREF_OK/NEG_OK）；Git Bash 下 `ssh -o BatchMode=yes -F cluster/ssh_config -T Node-01` 可用；节点 `/usr/bin/python3` 3.13、venv python 3.11、tmux 3.4；从 `/opt/svp_work/bench` 以 `PYTHONPATH=/opt/svp_stack/tools` 可导入 `/opt/svp_stack/tools/remote_gpu_solver.py`。
- 资源预算：126@109 峰值 RSS ≈ N(109)=17.85M × 370 B + 基座 ≈ 8 GiB（<< 60 GB）；基准 6 线程 + slot b 6 线程 = 12；VRAM +1–2.3 GB。

## 1. 本轮改动的辅助文件（本地仓库，已就绪）
- 新增 `tools/bench/bench_driver.sh`（md5 `ec6935b606d3fe767d5a3f8fad7ca9c7`；`bash -n` 通过，边界正则在本地与节点 grep 上实测；未在节点整体执行过，用 `PREP_ONLY=1` 做无副作用预检）。
- `cluster/fable_harvest_relaunch4.sh`：`pgrep -f ... | head -n 1` → `pgrep -o -f`（md5 `aba275bbb217cc57c3eaa32ec7cae8b9`，替代计划中的 658454…）。
- `tools/bench/patch_s2.py`（`b711ca435002fe342066143605ce03a9`）、`tools/bench/summarize_bench.py`（`1cfa183766da43fd8f5d66d718958151`）未改。

## 2. 执行步骤

### STEP 0 上传（本地 Git Bash，仓库目录；约 1 min）
```bash
cd "./"
SSH="ssh -o BatchMode=yes -F cluster/ssh_config -T Node-01"
$SSH 'mkdir -p /opt/svp_work/bench && cat > /opt/svp_work/bench/patch_s2.py' < tools/bench/patch_s2.py
$SSH 'cat > /opt/svp_work/bench/summarize_bench.py' < tools/bench/summarize_bench.py
$SSH 'cat > /opt/svp_work/bench/bench_driver.sh' < tools/bench/bench_driver.sh
$SSH 'cat > /opt/svp_work/fable_harvest_relaunch4.sh' < cluster/fable_harvest_relaunch4.sh
$SSH 'md5sum /opt/svp_work/bench/patch_s2.py /opt/svp_work/bench/summarize_bench.py /opt/svp_work/bench/bench_driver.sh /opt/svp_work/fable_harvest_relaunch4.sh /opt/svp_stack/tools/remote_fast_blitz.py; ls /opt/svp_work/SOLVED_DIM_126.flag 2>&1; grep -o "\"126\": [0-9]*" /opt/svp_work/record_live.json'
```
期望：`b711ca43… / 1cfa1837… / ec6935b6… / aba275bb… / d464bdba…`；flag 为 `No such file`；`"126": 2775`。任一 md5 不符 → 重传，不要继续。

### STEP 0b 无副作用预检（约 10 s；不碰任何槽）
```bash
$SSH 'PREP_ONLY=1 bash /opt/svp_work/bench/bench_driver.sh'
```
期望输出两行 `[BENCH …] prep OK: v1=… v2=… v4=… arms=[c v3 v1 v4 v2] seed=735047 cores=0,1,2,6,7,8` 与 `PREP_ONLY=1: copies built and verified, exiting …`，并在 `/opt/svp_work/bench/` 生成 `v1_dh16.py v2_step3.py v4_stack.py patch_v2.out patch_v4.out`。出现 `ABORT:` → 停下排查（生产 md5 变化 / 锚不唯一 / py_compile 失败）。

### STEP 1 启动（一条命令，之后无人值守约 2.3 h）
```bash
$SSH 'tmux new-session -d -s svp_bench "bash /opt/svp_work/bench/bench_driver.sh" && sleep 2 && tmux ls && tail -n 3 /opt/svp_work/fable_chain.log | cut -c1-200'
```
driver 做的事（全部记入 `/opt/svp_work/fable_chain.log` 的 `[BENCH …]` 行）：
1. 等 `/opt/svp_work/a/campaign.log` 最后两行出现 seed-final（`[DONE #N/N]` / `BLITZ_EARLY_ROTATE` / `CANDIDATE_BLITZ`）且无新 `START_BLITZ`（下一颗种子仍在 gen/LLL/BKZ，<=100 s 浪费、不丢种子），然后 `kill -TERM $(pgrep -o -f '^python -u /opt/svp_stack/tools/remote_fast_blitz.py --node-id Node-01a ')`（5 s 后必要时 -KILL），`tmux kill-session -t =svp_a`。
2. 顺序运行 c → v3 → v1 → v4 → v2，每臂：
   `taskset -c 0,1,2,6,7,8 python -u <脚本> --node-id Node-01x --targets <126:2775:109 | 126:2775:107> --explicit-first-seeds 735047:1.001336 --max-seeds-per-dim 1 --top-repeats 1 --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6 --work-dir /opt/svp_work/bench_<arm>`
   （c/v3 用 `/opt/svp_stack/tools/remote_fast_blitz.py`；v1 `bench/v1_dh16.py`；v2 `bench/v2_step3.py`；v4 `bench/v4_stack.py`；c/v1/v2 目标 126:2775:109，v3/v4 目标 126:2775:107；环境 `source /opt/svp_stack/activate.sh; OMP_NUM_THREADS=1; PYTHONPATH=/opt/svp_stack/tools:$PYTHONPATH`）。一臂结束后若日志无 seed-final 行（段错误类），在 `bench_<arm>_retry` 重跑一次；每臂后 `summarize_bench.py` 追加到 `/opt/svp_work/bench/summary.txt`。每臂开始前检查 `SOLVED_DIM_126.flag`（生产命中 126 则停止）。
3. 结束后按生产配置重启 slot a：`--targets 126:2775:109,129:2818:113 --scan-start 730000 --scan-count 5500 --max-seeds-per-dim 40 --top-repeats 1 --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6 --skip-seeds <该槽日志全部 START_BLITZ 种子>`，tmux 会话名 `svp_a`。
可选环境变量：`ARMS="c v3 v1 v4"`（时间不够时省掉 v2）、`RESTORE=0`（结束后不重启 slot a，直接进入 rollout）、`SEED=734937 PR=1.00117 ARMS=v4`（第二颗抓捕种子）。
硬约束满足：只写 `/opt/svp_work/bench*`、`bench_*`、`fable_chain.log`；不含 pkill；不触及 `svp_b / svp_cf / svp_wst / Node-06 / daemon`；RecordWatcher、`candidates_breaking_record.jsonl`（位于各 bench 目录，daemon 的 `/opt/svp_work/*/candidates_breaking_record.jsonl` 通配能看到）、`4·n2 < (2·rec−1)²` 精确检查、`goal_r0=(rec−0.5)²` 内核提前退出均未改动。

### STEP 2 监控（只读，每 20–30 min 一次）
```bash
$SSH 'date -u; tail -n 8 /opt/svp_work/fable_chain.log | cut -c1-200; tmux ls; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; free -g | sed -n 2p'
$SSH 'cat /opt/svp_work/bench/summary.txt'
```
预计时间线（22:46Z 启动）：边界 ≈22:58Z → C 完成 ≈23:26 → V3 ≈23:45 → V1 ≈00:16 → V4 ≈00:35 → V2 ≈01:03 → slot a 重启 ≈01:04Z（Node-01 uptime ≈18.5 h；若有重试仍须在 04:00Z 前结束，22 h 线 04:32Z）。基准期间 `state/daemon_latest.json` 里 Node-01 的 solver 可能显示 `Node-01x / fast_blitz_seed1of1`，属展示污染，不是故障。

### STEP 3 取回与清理
```bash
for r in c v3 v1 v4 v2 c_retry v3_retry v1_retry v4_retry v2_retry; do $SSH "cat /opt/svp_work/bench_$r/campaign.log 2>/dev/null" > state/checkpoints/bench_20261224_node01_$r.log; [ -s state/checkpoints/bench_20261224_node01_$r.log ] || rm -f state/checkpoints/bench_20261224_node01_$r.log; done
python -I tools/bench/summarize_bench.py state/checkpoints/bench_20261224_node01_*.log
$SSH 'mkdir -p /opt/svp_bench_done && for d in /opt/svp_work/bench_*; do [ -s "$d/candidates_breaking_record.jsonl" ] || mv "$d" /opt/svp_bench_done/; done; ls /opt/svp_bench_done'
```
有 candidates 文件的目录留在原处给 daemon（真实命中 = 真实候选，daemon 会审计/提交并由控制器写 `SOLVED_DIM_126.flag`）。

## 3. 判读规则
- 门 0 有效性：5 个 `[SEED]` 行 GH=2832.54、init_best=4364.92、bkz60≈90–95 s；sched：C/V1 `[76,82,88,94,100,104,108,109]`，V2 `[76,82,88,94,100,104,106,109]`，V3/V4 `[76,82,88,94,100,104,107]`；无 Traceback/Segmentation（有则读 `*_retry`）。
- 门 1 噪声：时间基线 `T0 = min(tot_C, 1675 s)`（slot b 重泵 23:05–23:40Z 与 C 的重泵重叠，tot_C 可能被抬高；取 min 保守）。各臂 Psflops p50(n>=104) 与 C 相差 >20% 时该臂墙钟不作结论，改用 `tot_adj = tot − ΣP + ΣP·(p50_arm/p50_C)`（ΣP = summary 各泵 P 之和）或 CPU 独占量（`Qi+outside`，核组独立、不受 GPU 争用影响）。同一臂两次结果相差 >10% 以争用解释并以 CPU 独占量为准。
- V1：PASS = `PUMP 8/8 DH-active:n=106..109` 且 `PUMP 7/8 n=105..108`（C 为 `n=106` / `n=105..106`；原始核对：末泵 n=107–109 行第 9 列 #Ql>0）且 `tot_V1 <= 1.08·T0`（争用门触发时改用末泵 n=107..109 层 (P+Qi)/迭代 <= 1.30×C）且 `best_V1 <= max(best_C, 2808.29)` 且无 Traceback。#Ql 仍为 0 → FAIL（先查 reset_dual_vecs 的 length_bound<=0→conv_ratio=0）；tot 超 +8% → `sed -i 's/dh_vecs=48,/dh_vecs=64,/' v1_dh16.py` 重试一臂；best 变差先重跑一次再判（DH 只增加 lift）。注意 k=16 也作用于中间泵（过滤变弱、假阳性 lift 增多），V1 是“dh_dim 单机制”而非“仅末泵”。
- V2：PASS = sched 正确 且 `dt(V2 pump7 d=106)/dt(C pump7 d=108) <= 0.80`（期望≈0.72）且 `dt(V2 末泵)/dt(C 末泵)` 在 0.85–1.15 且 `tot_V2 <= 0.95·T0` 且 `best_V2 <= max(best_C, 2808.29)`。“无 EARLY_ROTATE 行”在此种子上必然成立，不作证据。126 上只省一泵（6–9%），129/133/135 的收益与抓捕风险由 rollout 后 KPI 监控。
- V3：PASS(强) = `tot_V3 <= 0.70·T0` 且 `best_V3 <= 2808.29`；PASS(弱) = tot 达标且 `best_V3 <= best_C`（C 未复现 2808.29 时）；INCONCLUSIVE = C 复现而 V3 未达 → 不要据此否定 dim-19（生产的 108 泵 f=18 同样没找到该向量；单颗种子是一次伯努利试验），先跑第二颗抓捕种子：
  `$SSH 'ARMS=v4 SEED=734937 PR=1.00117 tmux new-session -d -s svp_bench2 "bash /opt/svp_work/bench/bench_driver.sh"'`（会再次等 slot a 边界并停机 ~18 min，然后自动重启；目标 best <= 2822.84）。两颗都 miss 才退到 `126:2775:108`。V3 末泵的 DH 在 n=104..106 生效（l=22..20，k=20），仅 n=107 关闭，summary 应显示 `DH-active:n=104..106`。
- V4：PASS = `tot_V4 <= 0.75·T0` 且 `PUMP 7/7 DH-active:n=104..107` 且抓捕按 V3 规则 且无 Traceback；DH 成本 = `tot_V4/tot_V3`（期望 1.00–1.08），>1.10 → dh_vecs=64 重试。
- 决策映射：V1 过 → 生产 `dh_dim=16`；V2 过 → 生产 patch_s2；V3 过 → a 槽 `126:2775:107`；V3+V2 过 → a 槽 `126:2775:107,129:2818:110`，b 槽 `129:2818:110,135:2893:116,133:2852:114`；V3 miss 而 V4 命中 → 只整套上线（不单独上 S1）；任何负面抓捕结论必须有第二颗种子；若命中（WATCHER_RECORD_HIT → CANDIDATE_BLITZ → jsonl 行）该臂提前结束，这本身就是结果。

## 4. Rollout（判读完成后；全部在种子边界、单槽、relaunch4）
1) 本地改生产脚本并原子上传两节点（运行中的进程不受影响，只有重启的槽加载新代码）：
```bash
cd "./"; cp tools/remote_fast_blitz.py tools/remote_fast_blitz.py.bak_20261224
sed -i 's/^        dh_dim=20,$/        dh_dim=16,  # P1: dual-hash lifting also where l = dim - msd < 20/' tools/remote_fast_blitz.py   # V1/V4 通过时
python -I tools/bench/patch_s2.py tools/remote_fast_blitz.py                                                                      # V2 通过时（输出 PATCH_S2 OK）
python -I -m py_compile tools/remote_fast_blitz.py && md5sum tools/remote_fast_blitz.py
for N in Node-01 Node-06; do ssh -o BatchMode=yes -F cluster/ssh_config -T $N 'cat > /opt/svp_stack/tools/.rfb.tmp && mv -f /opt/svp_stack/tools/.rfb.tmp /opt/svp_stack/tools/remote_fast_blitz.py && md5sum /opt/svp_stack/tools/remote_fast_blitz.py' < tools/remote_fast_blitz.py; done
ssh -o BatchMode=yes -F cluster/ssh_config -T Node-06 'cat > /opt/svp_work/fable_harvest_relaunch4.sh' < cluster/fable_harvest_relaunch4.sh
```
同步把 `cluster/fable_harvest_launch_v3.sh` 的 TA/TB 默认改为新列表并上传到两节点 `/opt/svp_work/`（供下次新会话用），但绝不在活节点执行 launch_v3（它 pkill 两槽并重写 flag）。不要用 relaunch3（默认已删除的 qi 树、TOP_REPEATS=2、pkill -f）。
2) 逐槽在种子边界重启（detached；b 槽等待可达 ~3 h）：
```bash
SSH6="ssh -o BatchMode=yes -F cluster/ssh_config -T Node-06"
$SSH  "tmux new-session -d -s svp_roll_a \"bash /opt/svp_work/fable_harvest_relaunch4.sh Node-01 a 0,1,2,6,7,8 730000 '126:2775:107,129:2818:110' boundary\""
$SSH  "tmux new-session -d -s svp_roll_b \"bash /opt/svp_work/fable_harvest_relaunch4.sh Node-01 b 3,4,5,9,10,11 830000 '129:2818:110,135:2893:116,133:2852:114' boundary\""
$SSH6 "tmux new-session -d -s svp_roll_a \"bash /opt/svp_work/fable_harvest_relaunch4.sh Node-06 a 0,1,2,6,7,8 530000 '126:2775:107,129:2818:110' boundary\""
$SSH6 "tmux new-session -d -s svp_roll_b \"bash /opt/svp_work/fable_harvest_relaunch4.sh Node-06 b 3,4,5,9,10,11 630000 '129:2818:110,135:2893:116,133:2852:114' boundary\""
```
（若 slot a 刚被 driver 以 RESTORE=0 停下，relaunch4 看不到 PID 会立即启动。）验证：`tail -n 6 /opt/svp_work/fable_chain.log`；`grep START_BLITZ /opt/svp_work/a/campaign.log | tail -n 1` 显示新 sched（如 `[76, 82, 88, 94, 100, 104, 107]`）；`ps -eo args | grep '[r]emote_fast_blitz'` 显示新 `--targets`；首个 `[DONE]` dt 与基准一致（126@107 ~1000–1100 s，129@110 ~1700 s）。
3) 上线后 KPI：每维 `hits / Σ P_msd`（`grep -oE 'P_msd=[0-9.]+' /opt/svp_work/[ab]/campaign.log` 的 seed-final 行，滚动 >=100 颗，基线 ≈0.8，样本小）；<0.5 → relaunch4 回到 dim-18（`126:2775:108,129:2818:111,133:2852:115,135:2893:117`）。同时看 `send_X_range` 段错误率（今日 3.7%/种子）与每维平均 tot（预测 ±15%）。

## 5. 中止与恢复
```bash
$SSH 'tmux kill-session -t =svp_bench; sleep 3; pgrep -fa -- "--node-id Node-01x" || echo no_bench_proc'
# 若仍有 Node-01x 进程：
$SSH 'kill -TERM $(pgrep -o -f "^python -u .* --node-id Node-01x ")'
# slot a 已停时立即按生产配置重启（PID 为空 → relaunch4 不等待）：
$SSH "bash /opt/svp_work/fable_harvest_relaunch4.sh Node-01 a 0,1,2,6,7,8 730000 '126:2775:109,129:2818:113' now"
```

## 附录 A 不用 driver 时的手工逐臂命令（已修正；绝不同时跑两臂，先按 STEP 0/0b 完成上传与预检，再按原计划 STEP 1 的边界停机，但把 `pgrep -f ... | head -n 1` 换成 `pgrep -o -f`）
```bash
# 模板：ARM=c|v3|v1|v4|v2，SCRIPT 与 TG 按下表
#  c : SCRIPT=/opt/svp_stack/tools/remote_fast_blitz.py TG=126:2775:109
#  v3: SCRIPT=/opt/svp_stack/tools/remote_fast_blitz.py TG=126:2775:107
#  v1: SCRIPT=/opt/svp_work/bench/v1_dh16.py            TG=126:2775:109   # grep -n 'dh_dim=' 应只打印 226:        dh_dim=16, ...
#  v4: SCRIPT=/opt/svp_work/bench/v4_stack.py           TG=126:2775:107   # grep -n 'dh_dim=' 应只打印 240:        dh_dim=16, ...
#  v2: SCRIPT=/opt/svp_work/bench/v2_step3.py           TG=126:2775:109
mkdir -p /opt/svp_work/bench_$ARM && tmux new-session -d -s svp_bench_$ARM "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 PYTHONPATH=/opt/svp_stack/tools:\$PYTHONPATH && exec taskset -c 0,1,2,6,7,8 python -u $SCRIPT --node-id Node-01x --targets $TG --explicit-first-seeds 735047:1.001336 --max-seeds-per-dim 1 --top-repeats 1 --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6 --work-dir /opt/svp_work/bench_$ARM >> /opt/svp_work/bench_$ARM/campaign.log 2>&1'" && echo "[BENCH $(date -u +%FT%TZ)] $ARM started" >> /opt/svp_work/fable_chain.log
while tmux has-session -t =svp_bench_$ARM 2>/dev/null; do sleep 30; done; python3 /opt/svp_work/bench/summarize_bench.py /opt/svp_work/bench_$ARM/campaign.log
```
结束后用 `bash /opt/svp_work/fable_harvest_relaunch4.sh Node-01 a 0,1,2,6,7,8 730000 '126:2775:109,129:2818:113' now` 恢复 slot a。

## 附录 B 下一批（不在本窗口）
- 已知答案回放是最强的抓捕验证，但 `record_live.json` 现为 125→2730、127→2785，在 `/opt/svp_work` 之内回放不会再登记命中，且 daemon 会扫描该树；必须放到 `/opt/svp_work` 之外（如 `--work-dir /opt/svp_bench/replay`，其父目录无 record_live.json）：`--targets 125:2753:106 --explicit-first-seeds 812226:1.0`（期望 WATCHER_RECORD_HIT 2729.71，末泵 f=19）、`--targets 127:2790:111 --explicit-first-seeds 630309:1.0`（期望 d=108 命中 2784.97），用 `v4_stack.py` 与生产脚本各跑一次。
- S4 `--down-sieve-min-n-gap 4`（relaunch4 的 `EXTRA_FLAGS`，期望 −8..−12%），S3 跳过末泵 pump-down（`remote_gpu_solver.py pump_ec21`），然后一颗 `129:2818:110` 计时跑确认 ~1700 s。
- 被否决项不变：qi_overlap、更深 MSD/top_repeats 2、阻塞式 CUDA 同步/三槽布局、bdgl、streams_per_thread 2、合成纪录、pkill -f、活节点 launch_v3。