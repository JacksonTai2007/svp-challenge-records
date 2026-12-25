# bgj_bench：BGJ-Sieve-GPU 单卡已知答案基准（dim 145 / seed 300955 → 3016）

目的：在我们自己的一台 Colab 节点（A100-SXM4-80GB、167 GiB RAM、12 vCPU、`/mnt/local-scratch` NVMe）上，端到端跑一遍对手引擎 **BGJ-Sieve-GPU**（记录保持者 virtualsecureplatform 分支），用我们已经用 G6K-GPU-Tensor 解出的 **dim 145 seed 300955 → norm 3016（‖v‖² = 9094428，精确 3015.6969，AF 0.99437，G6K 在 sieve dim 120 的顶层 pump 命中，半张 A100 双进程槽位耗时 6.14 h）** 作为已知答案，测量 BGJ 的每阶段墙钟、峰值 RSS、pool 规模与最短范数，输出一行 `BGJ_BENCH_RESULT: PASS|FAIL`，为"159 维攻坚是否切换到 BGJ"提供实测依据。

本目录交付物（均为本地文件，节点上尚未执行任何东西）：

| 文件 | 说明 |
| --- | --- |
| `./tools\fable_bgj_bench.sh` | 节点侧 bash 脚本（LF 行尾，`bash -n` 通过），1118 行，内嵌纯标准库 Python 助手 `bgj_helpers.py`（格基哈希/统计、fpylll 回退预处理、日志解析——含 dh reducer 行 `\b]` 退格字节的处理——与 PASS/FAIL 判定）；评审修复记录见 §9 |
| `./artifacts\kernel_patches\bgj_bench\config_h_12vcpu_threads.patch` | 对 `include/config.h` 的唯一源码改动（线程数适配 12 vCPU），`git apply --check` 已对 pinned commit 验证通过；脚本用等价的 `sed` 幂等应用并校验 |
| `./artifacts\kernel_patches\bgj_bench\README.md` | 本文 |

源码阅读基于本地克隆 `%TEMP%\bgj_src\upstream`（zhaoziyu0008/BGJ-Sieve-GPU main 26589a2）与 `%TEMP%\bgj_src\vsp*`（virtualsecureplatform 各分支 worktree）。下文所有行号均指 **virtualsecureplatform 分支 `perf/a100-2gpu-1TB` commit `b1733d6c8fca97d3c49240573d1bdde5d22ba0d4`（2026-12-19）**。

---

## 1. 设计

### 1.1 为什么选 `perf/a100-2gpu-1TB @ b1733d6`

- 上游 `zhaoziyu0008/BGJ-Sieve-GPU`（main）`include/config.h` 写死 `gpu_num = 8`、`ssd_num = 2`，`src/Makefile` 写死 `-gencode arch=compute_89,code=sm_89`（RTX 4090），无任何运行时内存旋钮，缓存上限全部是编译期常量（PWC 8 GiB / BWC 262 GiB / SWC 36 GiB / UT 1500 GiB）。要在 A100 单卡上跑必须改源码。
- virtualsecureplatform（Kotaro Matsuoka，HoF dim 160/164/165/175/177 记录）的 fork 分支祖先关系（`git merge-base --is-ancestor` 验证）：`perf/a100-4gpu` ⊂ `perf/h200-2gpu` ⊂ `perf/a100-2gpu-1TB`（后者比 h200 分支多 9 个提交，比 a100-4gpu 多 18 个）。`perf/a100-2gpu-1TB` 是最新的超集：
  - `config.h:7-27` 增加编译期 `HD_GPU_NUM`（支持 1/2/4/8），`HD_GPU_NUM=1` 时 `gpu_id_list = {0}`，**不需要改源码即可单卡**。
  - `src/Makefile:4` 已是 `CUARCH ?= -gencode arch=compute_80,code=sm_80`（A100），`app/Makefile:7` 同；含 `-static-global-template-stub=false`（nvcc ≥ 12.8，节点 CUDA 13.0 满足）。
  - 四套 host 缓存 profile 均为 `#ifndef` 守卫（`config.h:142-189`），PWC/BWC/SWC 大小可用 `-D` 覆盖；且该分支的 `HD_A100X2_1TB_CACHE_PROFILE` 开启 `HD_STAGED_HOST_ARENA`（`config.h:141`），才有运行时旋钮 `HD_HOST_ARENA_INITIAL_GB`（`src/pool_hd_device.cu:440-452`）、`HD_PWC_CACHE_GB`（`include/pool_hd.h:1883-1899`）、`HD_BWC_CACHE_GB`（`include/sieve_cache_budget.h:47-60`）。
  - 该 commit 就是 SVP-177 记录（norm 3517，2×A100-PCIe-40GB，2026-12-17..19）使用的代码（`reproduce/svp177-seed0/README.md`：BKZ 阶段 commit 9a4a26d，sieve/dh 阶段 f318623，b1733d6 只是归档提交）。归档里有完整原始日志（`logs/bkz124/bkz124.log` 45966 行、`logs/csd60_145/sieve145.log`、`logs/csd146_dh/dh146.log`）和启动脚本（`logs/run_phase1_bkz.sh`、`run_phase2_sieve.sh`、`tools/run_a100x2.sh`、`tools/build_a100x2.sh`），本基准的环境变量、命令行和日志解析器全部按这些文件对齐，并已用这些真实日志离线验证解析器（见 §7）。
- 不选 `perf/h200-2gpu`：默认 profile 为 H200 180/4/16 GiB，`HD_GPU_NATIVE_BWC`、HBM PWC 等默认开启，是 sm_90 + 141 GB HBM3e 的调优；A100 分支的默认更贴近我们的卡。

### 1.2 单 GPU / 167 GiB / 12 vCPU 的资源预算

**host 向量槽位**：`POOL_HOST_VEC_SLOT_NBYTES = POOL_HOST_VEC_MAX_DIM + 14 = 158 B`（`config.h:73`，保持默认 144），每 chunk 8192 向量 + 4096 B 头 = 1,298,432 B。pool 规模 `N(CSD) = 3.2·(4/3)^(CSD/2) − 5`（`bin_hd_sieve.cu:652`），与 177 维日志实测一致（pool@120 = 100,340,018，pool@132 = 563,776,013）：

| CSD | pool 向量数 | pool 占 host 缓存 | 备注 |
| ---: | ---: | ---: | --- |
| 108 | 1.79e7 | 2.6 GiB | BKZ 第二阶段顶层 |
| 116 | 5.64e7 | 8.3 GiB | 可选第三阶段顶层 |
| **120** | **1.00e8** | **14.8 GiB** | 基准主目标（= G6K 基线 sieve dim） |
| 122 | 1.34e8 | 19.7 GiB | 续跑目标 |
| 124 | 1.78e8 | 26.3 GiB | |
| 132 | 5.64e8 | 83.0 GiB | 159 维攻坚所需（G6K 同维 N(130)=366M×369 B ≈ 126 GiB） |
| 134 | 7.52e8 | 110.6 GiB | 超出本节点 |

**编译期上限**（`-D`，不改源码）：`HD_A100X2_PWC_GB=96`、`HD_A100X2_BWC_GB=64`、`HD_A100X2_SWC_GB=16`。96 GiB 的 PWC 上限刚好覆盖未来 159@132 的 83 GiB pool；运行时再用环境变量压低。`RED_GRAM_SLIMIT` 32 GiB / `DHR_GRAM_SLIMIT` 28 GiB（`config.h:226-227, 340-341`，1TB profile 固定值）在 80 GB HBM 内。

**运行时固定内存**（实测规律：177 日志 `[rss] phase=allocator_ready` 的 RSS = `HD_HOST_ARENA_INITIAL_GB + HD_BWC_CACHE_GB`，592+240 → 828.5 GiB；BKZ 阶段 64+64 → 128.3 GiB）：

| 阶段 | `HD_HOST_ARENA_INITIAL_GB` | `HD_PWC_CACHE_GB` | `HD_BWC_CACHE_GB` | 启动 RSS | 预计峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bkz（BSD 100/108） | 24（代码下限，`pool_hd_device.cu:446`） | 未设（编译上限 96） | 48 | ~72 GiB | ~80 GiB |
| sieve 60→120/122 | 48 | 48 | 32 | ~80 GiB | ~90-95 GiB |
| dh | 48 | 48 | 24 | ~72 GiB | ~80 GiB |

BKZ 阶段给 48 GiB 桶缓存的依据：177 的 BSD-100 tour（pool 仅 565 万向量）日志显示 `bucket_peak=55370 / bucket_capacity=55434`，64 GiB 桶缓存被填满；桶空间与 pool 不成比例，给小了会溢出到 NVMe（能跑但慢）。sieve 阶段 BWC/pool 比按 177 的 CSD 145（240 GiB / 550 GiB）外推，CSD 120 只需约 7 GiB，32 GiB 充裕。所有阶段都在 `BGJ_RAM_LIMIT_GB=148` 的看门狗之下（与 AGENTS.md 2.4 的 90% 熔断、我们 G6K 的 `--ram-limit-gb 148` 一致）。

**线程**（宿主 6C/12T；记录保持者的机器是 32-64 核）：运行时 `HD_POOL_THREADS=12`、`HD_BUCKET_THREADS=6`、`HD_BGJ2_REDUCER_THREADS=6`（三者都要求是 `gpu_num` 的倍数且在 `[gpu_num, 64/32/64]` 内：`bin_hd_sieve.cu:27-33`、`bgj_hd_device.cu:2418-2429`、`bgj_hd_device.cu:385-396`）。没有环境变量的几个编译期线程数由 `config.h` 补丁调整（§2.1）。

**GPU 侧**：沿用记录保持者 A100 路径 `HD_GPU_NATIVE_BWC=0`、`HD_HBM_BWC_GB=0`（他们在 A100-PCIe-40GB 上关闭 GPU 原生桶；注意 1TB profile 下代码默认是开启的：`src/bgj_hd.cpp:217-219` 默认 `env_enabled = true`、`bgj_hd.cpp:152-155` 默认 18.5 GiB，所以必须显式关）。在我们 80 GB SXM 卡上开启（`BGJ_GPU_NATIVE_BWC=1 BGJ_HBM_BWC_GB=24`，即 H200 路径）是基准通过后的第一个加速实验。

### 1.3 流水线与参数依据（记录保持者配方）

```
svp_gen_ntl930 → fplll LLL → pruned BKZ-60 ×8 loops
  → hd_sieve --task bkz --BSD 100 --D4F 24 --JUMP 6 --BDH 0     (block 124)
  → hd_sieve --task bkz --BSD 108 --D4F 26 --JUMP 6 --BDH 0     (block 134)
  → hd_sieve --task sieve --TSD 120 --MLD 112                   (progressive 60→120)
  → hd_sieve --task dh --POS 0  (dh_final，ESD = 145−120 = 25，HD_DH_MAXTIME=2700)
  → 若最佳格向量仍未达 ‖v‖ ≤ 3016（‖v‖² ≤ 3016² = 9096256）：--task sieve --CSD 120 --TSD 122 (HD_RESUME_COMPLETED_CSD=120) → dh@122
```

- 两个 GPU BKZ 阶段取自 SVP-165 记录（`reproduce/svp165-seed0/README.md`：BKZ-124 = BSD 100/D4F 24/JUMP 6，BKZ-134 = BSD 108/D4F 26/JUMP 6，第三阶段 BKZ-142 = BSD 116/D4F 26/JUMP 7，全部 `--BDH 0` 即 BKZ 期间关闭 dual hash）。SVP-159 记录只用了 BKZ-124 一个阶段（JUMP 4）就 sieve 到 138 命中，SVP-177 用 JUMP 9 的 4 阶段。脚本 `BGJ_BKZ_STAGES="100:24:6 108:26:6"` 可改成 `"100:24:6"`（最快）或追加 `116:26:7`。
- `--task bkz` 内部（`bin_hd_sieve.cu:1030-1087`）：block = BSD + D4F（1045 行），每个 pump 从 `min(100, BSD)` 维开始（1063-1064 行）、强制 down-sieve（1068 行）、按 JUMP 步进（pump 起点为 index 0, JUMP, 2·JUMP, …，`index + BSD + 2 >= n` 的那个是最后一个 pump，1055 行；dim 145 下 BSD 100/JUMP 6 → **9** 个 pump（index 0..48），BSD 108/JUMP 6 → **7** 个（index 0..36）；脚本 `plan` 子命令与 `bkz_i` 启动日志会打印预期 pump 数，公式已对 177 归档的 4 个 BKZ 日志核对：10/8/7/6），中间基写成 `.<input>_<idx>`（1050-1051 行）——**文件名由输入名拼接，因此必须 `cd` 进工作目录并用相对路径 `--input input.basis`**（记录保持者的 `run_phase1_bkz.sh` 亦如此）；脚本已按此处理。
- `--task sieve`（`bin_hd_sieve.cu:594-770`）：从 CSD 60 采样（651-654 行），每维 `_sieve`（425-447 行：CSD<112 bgj1，<144 bgj2，否则 bgj3l）→ `pool.store(true)` 落盘 checkpoint（718 行）→ CSD ≥ MLD 时 `show_min_lift` 把整个 pool Babai 提升到位置 `max(0, index_l−40)`（734 行，对 dim 145/CSD ≥ 105 即位置 0，输出完整格向量）→ `extend_left`。`--MLD 112` 对 1e7-1e8 规模的 pool 开销可忽略（177 日志中 44.6 万 chunk 的 show_min_lift 38 s）。
- `--task dh`（964-1028 行）：读取 `.pool/` 中最后一个完成的 CSD checkpoint（`_get_real_context` 511-558 行读 chunk 000000 的元数据），`dh_final(POS=0, eta=1.2, max_time)`（1025 行）对整个 pool 做 dual-hash 配对提升，这是 165/175/177 记录命中的那一步（165：dh 第二遍 1h48m 命中；177：dh 1h29m 命中）。dh 内核要求 `CSD16 == 176`（恒成立：`dh_device.cu:666` 用 `vec_nbytes`=176）且 `ESD8 ∈ {32,40,48}`（`include/dh_device.h:89-94`；`ESD8 = max(32, ⌈ESD/8⌉·8)`，`dh_device.cu:667`），即 ESD ≤ 48 → dim 145 要求 CSD ≥ 97；CSD 120/122 的 ESD 25/23 → ESD8 = 32，合法。
- dh 在 `.pool` 的**副本**上运行（`cp -a --reflink=auto`），保持原 checkpoint 可继续 `--CSD 120 --TSD 122`；记录保持者在 XFS 上用 reflink 克隆的目的相同。`--task dh/sieve` 启动前要求 `.bucket/.sol/.uid` 为空，`bkz/pump` 还要求 `.pool` 为空（`run()` 563-578 行），脚本按阶段使用独立目录并清理。

### 1.4 为什么 CSD 取 120（备选 122）

1. **同口径**：G6K 基线就是 sieve dim 120 命中（d4f 25，dh_dim 24），BGJ 取 TSD 120 → dh 的 ESD = 25，lifting 维度完全对应，比较的是"同一深度下谁先找到"。
2. **资源**：pool 1.0e8 × 158 B = 14.8 GiB，全驻内存、零溢出；CSD 122 也只有 19.7 GiB。两者都远低于 48 GiB 的 PWC 运行时上限。
3. **时间**：按 177 日志（2×A100-PCIe-40GB + 32 核）CSD 60→120 累计 sieve 仅 238 s、→122 358 s；其 CPU 时间 60→120 约 5560 CPU·s，对 12 vCPU 是 ≥ 8 min 的下界。CSD 每 +2 维时间约 ×1.7，122 仍在"分钟级"。
4. **成功率**：BGJ 的 `show_min_lift` 是单向量 Babai 提升，弱于 G6K 顶层 pump 的 dual-hash 配对提升；因此把 `dh_final` 作为第一轮判定点，**未命中时自动续跑到 122 再 dh 一次**（范围落在任务要求的 118-122 内）。122 之后不再自动加深——基准的目的是测量而非不惜代价命中。

### 1.5 PASS/FAIL 判据

解析器对所有 `[pos 0] length = …, vec = [ … ]` 行及各阶段输出基的行向量，用 Python 大整数精确计算 ‖v‖²，取最小者，并对原始格做精确成员检验（SVP challenge HNF：`(v₀ − Σ vᵢaᵢ) mod p == 0`，非 HNF 时退化为 Fraction 高斯消元）。`[pos 0]` 行在 pinned commit 中有**两种打印格式**，解析器两种都覆盖：

- sieve 的 `show_min_lift`（`src/pool_hd_device.cu:1985-1992`）与 dh_final **正常结束**时的汇总行（`src/dh_device.cu:291-298`）：`std::cout << NTL::quad_float`，整数、空格分隔、`]\n` 结尾，没有时间戳前缀；
- dh reducer **命中当下**打印的 `[dhr|yy-mm-dd hh:mm:ss.fff] out: [pos 0] …`（`src/dh_device.cu:1353-1358`、`1520-1525`）：每个分量 `sprintf("%g ")`，再 `sprintf("\b]\n")` 收尾——日志里 `]` 前面有一个 **0x08 退格字节**，且分量理论上可能是 `1e+06` 这类 `%g` 形式。解析器先剥 `\r`/ANSI 色码，再删除 `\x08`，分量整数直取、`%g` 形式四舍五入（短向量分量 |vᵢ| ≤ ‖v‖ < 10⁶，`%g` 的 6 位有效数字不会丢精度；解析后仍把 √‖v‖² 与行内打印的 `length` 对照，偏差 > 1 记入 `errors`）。

这些 `dhr` 行带时间戳，因此报告中的 `logged_at=` / `best[pos0]=…@+Δt` 是**真实命中时刻**（距该阶段首条时间戳的时长），不是 dh 结束时间；即使 hd_sieve 在命中之后被阶段 `timeout`、RAM 看门狗杀死或崩溃（汇总行不会打印），命中也不会丢失，PASS/FAIL 与续跑判定仍然正确。

判据（`KNOWN_NORM_INT=3016`，可用环境变量覆盖；`KNOWN_NORM2=9094428` 只用于 `exact_match` 标志）：

- `PASS`：存在**格向量**（成员检验通过）满足 ‖v‖ ≤ 3016，即 ‖v‖² ≤ 3016² = 9096256（纯整数比较）——与 HoF 的整数范数口径一致：任何 norm-3016 的格向量都是"已知答案等价"的解。
- `exact_match=yes|no`：‖v‖² ≤ 9094428（找到我们那条向量或更短），只作附加标志打印在 `BGJ_BENCH_RESULT` 行（`norm_le_3016=` 与 `exact_match=` 并列），不影响 PASS。
- `FAIL`：否则（exit 3）；同时报告最佳范数、与 3016 的比值、是否 ≤ 3034.5（即是否足以打破当时的 HoF 纪录 3035）。
- 续跑判定（`all` 流程 dh@120 之后）使用**同一门槛**：`report --decide` 输出最佳**格向量**的 ‖v‖²（成员检验不过则输出 `none`），bash 侧与 `KNOWN_NORM_INT²` 比较，大于才续跑到 122。
- 为什么不用 ‖v‖² ≤ 9094428 作 PASS 门槛：满足 9094428 < ‖v‖² ≤ 9096256 的另一条格向量（按高斯启发式概率 < 1%）同样是 norm-3016 的 HoF 等价答案，旧门槛会把它误判为 FAIL 并触发不必要的 CSD-122 续跑。
- `candidate_best.txt` 以 HoF 单行格式写出最佳向量；**权威验算仍是本地只读的 `tools/verify_vector.py`**（节点上的检验只是过滤；§6 第 7 步的 `--record 3017` 即要求 norm < 3016.5，与本门槛一致）。

---

## 2. 精确改动清单

### 2.1 `include/config.h`（`config_h_12vcpu_threads.patch`，6 行）

| 行 | 原值 | 新值 | 理由 |
| ---: | --- | --- | --- |
| 239 | `BGJ1_RED_DEFAULT_NUM_THREADS 12` | 8 | bgj1 归约线程（CSD<112）无环境变量，12 vCPU 还要留给 bucketer |
| 240 | `BGJ2_RED_DEFAULT_NUM_THREADS 10` | 6 | 与运行时 `HD_BGJ2_REDUCER_THREADS=6` 一致 |
| 281 | `BUC_DEFAULT_NUM_THREADS 12` | 6 | 与运行时 `HD_BUCKET_THREADS=6` 一致 |
| 324 | `UT_DEFAULT_NUM_THREADS 16` | 8 | UID 表检查线程 |
| 335 | `DHB_DEFAULT_NUM_THREADS 24` | 6 | dual-hash bucketer 线程，无环境变量；`dh_device.h:217-222` 用它定义事件数组大小 |
| 336 | `DHR_DEFAULT_NUM_THREADS 32` | 8 | dual-hash reducer 线程上限（`dh_device.h:75` 再按 `DHR_GRAM_SLIMIT` 自动收缩） |

脚本用 6 条精确整行匹配的 `sed` 应用并 `grep -qxF` 校验（`apply_config_edits`），每次 `git checkout --force <commit>` 后重做，幂等；源码漂移时直接报错。其余全部通过编译宏，不触碰源码。

### 2.2 编译

```
CUARCH="-gencode arch=compute_80,code=sm_80"
CPPFLAGS="-DHD_A100X2_1TB_CACHE_PROFILE=1 -DHD_GPU_NUM=1 -DPOOL_HOST_VEC_MAX_DIM=144 \
          -DHD_A100X2_PWC_GB=96 -DHD_A100X2_BWC_GB=64 -DHD_A100X2_SWC_GB=16 \
          -DENABLE_PROFILING=1 -DHD_FILTER_TASK_VECS=524288"
make -C src -j12 NVCC=/usr/local/cuda/bin/nvcc CUARCH=... CPPFLAGS=...
make -C app hd_sieve NVCC=... CUARCH=... CPPFLAGS=... EXTRA_LDFLAGS=""
```

与记录保持者 `tools/build_a100x2.sh` 相同的宏集合，仅 `HD_GPU_NUM` 1、三项缓存上限不同（他们是 740/240/36 对应 1 TiB）。依赖：`libntl-dev libgmp-dev libmpfr-dev libnuma-dev`（`app/Makefile:4` 链接 `-lntl -lgmp`，`:48` 链接 `-lcudart -lnuma`）。**apt 的 NTL 11 只用于链接 hd_sieve（`src/lattice.cpp:59-79` 用 `NTL::Mat<quad_float>` 读写基文件），不生成格基**，与 AGENTS.md 2.1 不冲突；编译在 `env -i` 的干净环境中进行，避免把 `/opt/svp_stack` 里 ntl-9.3.0 的头文件/库混入。构建产物安装到 `/opt/svp_stack/bgj-gpu/bin/hd_sieve`，`build.manifest` 记录 commit、宏、config.h 与二进制 sha256，匹配时跳过重编。

### 2.3 运行时环境变量（全部在 pinned commit 中有读取点）

| 变量 | 本基准取值 | 读取位置 | 含义 |
| --- | --- | --- | --- |
| `HD_SIEVE_SEED` | 0 | `src/bgj_hd_device.cu:25-33, 3289-3296` | 固定筛 RNG（结果仍不可逐位复现，GPU 调度非确定） |
| `HD_POOL_THREADS` | 12 | `app/bin_hd_sieve.cu:23-35` | 采样/扩展/检查阶段 pool 工作线程 |
| `HD_BUCKET_THREADS` | 6 | `src/bgj_hd_device.cu:2418-2429` | bucketer 线程 |
| `HD_BGJ2_REDUCER_THREADS` | 6 | `src/bgj_hd_device.cu:385-396` | bgj2 归约线程 |
| `HD_HOST_ARENA_INITIAL_GB` | bkz 24 / sieve 48 / dh 48 | `src/pool_hd_device.cu:440-452` | 启动即固定的 regular arena（pool+solution chunk），<24 取 24 |
| `HD_PWC_CACHE_GB` | sieve/dh 48 | `include/pool_hd.h:1883-1899`（构造时 `src/pool_hd.cpp:113/129` 调用） | pool 缓存运行时上限（≥256 chunk 且 ≤ 编译上限） |
| `HD_BWC_CACHE_GB` | bkz 48 / sieve 32 / dh 24 | `include/sieve_cache_budget.h:47-60` | host 桶缓存运行时上限 |
| `HD_BWC_SSD_GB` | 64 | `src/bgj_hd_device.cu:2370-2376` | 桶存储总预算（引擎自动截到 2.5×pool 字节） |
| `HD_BWC_LAZY_SYNC` / `HD_LAZY_SYNC` | 1 / 1 | `src/bgj_hd.cpp:112` / `include/pool_hd.h:858-861` | 脏 chunk 不立即写盘（1TB 调优默认） |
| `HD_PWC_NO_GROW` | 1 | `src/pool_hd_device.cu:1810-1812` | 维间不借用 SWC 槽位 |
| `HD_GPU_NATIVE_BWC` / `HD_HBM_BWC_GB` | 0 / 0 | `src/bgj_hd.cpp:217-219` / `:152-155` | 关闭 GPU 原生桶（记录保持者 A100 设置；1TB profile 代码默认为开） |
| `HD_HBM_PWC_GB` / `HD_HBM_PWC_WRITEBACK` | 0 / 0 | `src/pool_hd_device.cu:49-70` / `:728` | 关闭 HBM pool 分层 |
| `HD_FULL_WAVE_BATCH0` | 1 | `src/bgj_hd_device.cu:2581-2590` | 满波次 batch0（≥16 时为数值上限） |
| `HD_BUC_DOUBLE_BUFFER` | 1 | `src/bgj_hd_device.cu:2844-2847` | 双缓冲 bucketer（9a4a26d 修复了其 pop 死锁） |
| `HD_BUC_KERNEL_BLOCKS` | 104 | `include/bgj_hd_device.h:132-139` | bucketer kernel block 数（108 SM 的 A100 调优值） |
| `HD_PROFILE_BUCKET_STATS` | 0 | `src/bgj_hd_device.cu:16-23` | 关闭逐桶统计 |
| `HD_RSS_TELEMETRY` | 1 | `src/pool_hd.cpp:19-25` | 打印 `[rss] … hwm_gib=` 行（解析峰值 RSS 用） |
| `HD_FAIL_ON_SPILL` | 0 | `include/pool_hd.h:1525-1536`, `src/bgj_hd.cpp:50-66` | 0 = 允许溢出到 NVMe 继续跑（基准优先跑完；日志 `pwc/bwc (…|I x|O y)` 中 O=0.00 表示无写盘） |
| `HD_BGJ3_MIN_CSD` | 150 | `app/bin_hd_sieve.cu:435` | 本基准 CSD ≤ 122 不触及，与记录保持者一致 |
| `HD_RELEASE_POOL_STAGING` | 1 | `app/bin_hd_sieve.cu:703-707` | 筛前释放 pool staging 的 HBM |
| `HD_DH_MAXTIME` | 2700 | `app/bin_hd_sieve.cu:1023-1025` | dh_final 最长秒数（0 = 不限） |
| `HD_RESUME_COMPLETED_CSD` | 120（续跑时） | `app/bin_hd_sieve.cu:685-697` | 声明 `.pool` 中的 CSD 已完成，直接 `extend_left` |
| `MALLOC_ARENA_MAX` / `OMP_NUM_THREADS` | 4 / nproc | glibc / OpenMP | 记录保持者同设 |

未使用但存在的旋钮（备查）：`HD_SIZE_RATIO`（`bgj_hd.cpp:27`，pool 倍率默认 3.2），`HD_DH_TH`（`dh_device.h:79-83`，默认 199），`HD_DH_CSD/HD_DH_ETA`（`bin_hd_sieve.cu:749-757`，筛循环内顺带 dh_insert），`HD_SYNC_EVERY`（`pool_hd.cpp:842-845`），`HD_REQUIRE_GPU_NATIVE_BWC`（`bgj_hd_device.cu:2508-2519`），`HD_BWC_FINALIZE_THREADS`（`bgj_hd_device.cu:2709-2714`）。记录保持者脚本里的 `HD_CUDA_BLOCKING_SYNC` 在该 commit 中没有读取点，已不设置。

---

## 3. CLI 参数与定义源码行（`app/bin_hd_sieve.cu @ b1733d6`）

| 参数 | 解析位置 | 语义 / 本基准用法 |
| --- | --- | --- |
| `--task sieve\|pump\|dh\|bkz`（或 `-t`，缩写 `s/p/d/b`） | 208-227 | 任务选择；`run()` 560-592 按任务检查目录洁净度 |
| `--input FILE`（或 `-i`，或首个位置参数） | 235-251 | NTL `Mat<quad_float>` 格式（`[[…]\n[…]\n]`，`src/lattice.cpp:59-79`）；**不能直接喂原始 HNF 格（1450-bit 条目超出 quad_float 精度），必须先 LLL** |
| `--TSD N` | 255-260 | sieve：目标 CSD（默认 176，601-603）；须 ≤ `POOL_HOST_VEC_MAX_DIM`（608-612） |
| `--CSD N` | 261-266 | sieve：续跑时必须等于 `.pool` 中记录的上下文维度（636-642） |
| `--MLD N` | 267-272 | sieve：从该 CSD 起每维做 `show_min_lift`（734） |
| `--POS N` | 343-348 | dh：提升目标位置（默认 `index_l−40`，988），我们用 0 → 完整格向量 |
| `--BSD N` | 359-364 | bkz：每个 pump 的最大筛维 |
| `--JUMP N` | 365-370 | bkz：块起点步进（默认 8） |
| `--D4F N` | 371-376 | bkz：dimension-for-free，block = BSD + D4F（1045） |
| `--BDH N` | 377-382 | bkz：dual-hash 比例，**0 = 关闭**（1037） |
| `--STI N` / `--STOP_INDEX N` | 383-388 / 389-394 | bkz：起始块索引 / 提前停止（165 记录用 `--STI 24` 续跑中断的 tour） |
| `--output FILE`（或 `-o`） | 295-300（pump）、395-400（bkz） | 输出基；缺省为 `<input>r` 且存在即报错（407-415） |
| `--ind_l/--ind_r/--MSD/--SSD/--DH/--DS` | 283-325 | pump 任务专用，本基准不直接调用（bkz 内部构造 pump：1057-1068） |
| `hd_sieve FILE.cmd` | 136-141 | 批处理模式，未用 |

退出码：`main` 158 行 `return rc ? 1 : 0`，任务失败返回 1；无参数时打印 Usage 并退出 1（脚本烟雾测试据此判断）。

---

## 4. 预期耗时与资源

参照数据来自记录保持者归档日志（`reproduce/svp177-seed0/artifacts/runtime-summary.tsv`，2×A100-PCIe-40GB + 2×Xeon Silver 4216（32 核）+ 1 TiB；`reproduce/svp165-seed0`，2×H200 NVL + 64 核 EPYC）。换算假设：单张 A100-SXM4-80GB 的筛吞吐 ≈ 2×A100-PCIe-40GB 的 0.6（算力相同、HBM 2.0 vs 1.55 TB/s），≈ 2×H200 的 0.3；CPU 侧只有 12 vCPU，对 CPU 密集阶段取 CPU·s/12 为下界。

| 阶段 | 参照实测 | 本节点预估 | 依据 |
| --- | --- | --- | --- |
| fplll LLL | dim159 12.4 s、dim165 15.9 s | 10-20 s | 单线程，Xeon 2.2 GHz 略慢 |
| pruned BKZ-60 ×8 | dim159 128 s、dim165 135 s | 3-4 min | 同上 |
| GPU BKZ-124（BSD 100/D4F 24/J 6） | 177：263-295 s/pump（2×A100-40） | 400-700 s/pump × **9** pump ≈ **60-105 min** | 9 个 pump（index 0..48，`index + 100 + 2 >= 145` 终止）；pump 由 100→60 的 down-sieve+插入主导，CPU 占比高 |
| GPU BKZ-134（BSD 108/D4F 26/J 6） | 165：165 s/pump（2×H200） | 500-660 s/pump × **7** pump ≈ **58-77 min** | 7 个 pump（index 0..36） |
| sieve 60→120 | 177：累计 238 s GPU、约 5560 CPU·s | **8-15 min** | 12 vCPU 下 CPU 下界 ≈ 460 s；含采样/扩展/min_lift 开销 |
| sieve 120→122（如需） | 177：+120 s、+2740 CPU·s | +4-6 min | |
| dh_final @120（ESD 25，pool 1.0e8） | 165 dh@140 pass1：2048 s（pool 1.78e9，64 核） | ≤ 15-45 min（上限 `HD_DH_MAXTIME` 2700 s） | 配对提升为 CPU 密集（177 的 dh 平均 50 核满载），最不确定的一项 |
| **合计** | — | **约 2.5-4.2 h**（各行之和 2.4-4.2 h，另加 5 次 hd_sieve 启动的 arena 固定与 pool 复制开销；BKZ 占 2/3 以上） | 对比 G6K 基线 6.14 h（半卡） |

内存：各阶段启动 RSS 72/80/72 GiB（见 §1.2），峰值 ≤ 100 GiB，远低于 148 GiB 看门狗；pool 本身 ≤ 20 GiB（G6K 同深度 db 为 37 GiB）。NVMe：每完成一维写一次 pool checkpoint（CSD 120 为 14.8 GiB），dh 阶段再复制一份；总占用 < 60 GB。

**预期收益（基准要验证的核心命题）**：177 日志显示 BGJ 在 2×A100-PCIe 上 CSD 60→132 累计 sieve 仅 2770 s（46 min），CPU 约 50200 CPU·s；换算到本节点约 **1.3-1.5 h**（CPU 下界 70 min，GPU 侧 78 min），而我们 G6K-GPU-Tensor 在同一张 167 GiB 卡上 159@132 only-up 实测 5.84 h（21035 s），且 BGJ 的 pool 158 B/向量对 G6K 369 B/向量意味着 CSD 132 全 pool 83 GiB 可完全驻留（G6K 只能开到 N(130) 上限）。基准的 per-CSD 表（CSD 112-122）与 177 表逐维相除得到的"本节点减速系数" f，即可预测 159@132 ≈ f × 2770 s；若 f ≤ 2.5（≤ 2 h）且 dh 在 CSD ≤ 122 命中 3016，切换 159 攻坚到 BGJ 的收益明确。

---

## 5. 不确定项与风险（按影响排序）

1. **编译器组合未验证**：记录保持者用 CUDA 13.3 + Ubuntu 24.04（GCC 13）容器或自带 sysroot；节点是 CUDA 13.0 + GCC 11。代码未用到 C++20 特性（已 grep `<format>/ranges/concepts/bit_cast/semaphore` 等，无），`-static-global-template-stub=false` 需 nvcc ≥ 12.8（满足）。仍可能出现警告升级或模板实例化差异，首次 `build` 阶段需人工看日志。
2. **12 vCPU 是最大的性能未知数**：bucketer/reducer/dh 提升都有显著 CPU 份额（177 的 dh 阶段平均 50 核满载）。§4 的估计可能偏乐观 1.5-2×；BKZ 第一阶段的实测 pump 时间出来后即可重新标定（`logs/bkz124.log` 中 `pump time = …s`）。
3. **12 vCPU 线程数的选择只是起点**：若遥测 `gpu_util_pct` 长期 < 60%，先把运行时 `BGJ_BUCKET_THREADS`/`BGJ_REDUCER_THREADS` 提到 8（无需重编）；DHB/DHR 需重编。
4. **dh_final 是否命中 3016**：G6K 是在顶层 pump 内用 dual-hash 配对提升命中的；BGJ 在 CSD 120 的 Babai 提升 + dh_final 命中概率未知，这正是基准要测的。未命中则自动续跑到 122；若仍未命中，结果为 FAIL 但 per-CSD 时间表仍然有效，可据此单独评估速度。
5. **GPU 原生桶路径未在 sm_80 单卡验证**：默认关闭（跟随记录保持者 A100 设置）。打开后 HBM 占用 +24 GiB，仍在 80 GB 内。
6. **libnuma 在 Colab VM**：`_ck_allocator_start`（`pool_hd_device.cu:433-436`）无条件调用 `numa_get_mems_allowed/numa_set_interleave_mask`；单 NUMA 节点的 VM 上 libnuma 可用（`/sys/devices/system/node/node0` 存在），未实机确认。
7. **fplll CLI 是否在节点 PATH**：未知。脚本优先用 `source /opt/svp_stack/activate.sh` 后的 `fplll`（与记录保持者命令完全一致：`-a lll`；`-a bkz -b 60 -s default.json -bkzmaxloops 8`，允许其在轮数上限返回非零），否则回退到 `/opt/svp_stack/venv/bin/python` 的 fpylll（`LLL.reduction` + `BKZ.reduction(BKZ.Param(60, strategies=BKZ.DEFAULT_STRATEGY, max_loops=8, flags=BKZ.MAX_LOOPS))`，算法相同但非逐位一致）。strategies 路径从 `fpylll.BKZ.DEFAULT_STRATEGY` 获取（我们的 remote_* 脚本已在节点上成功使用该常量）。
8. **格基一致性**：`svp_gen_ntl930` 输出经 canonical sha256（`f1e06298…a4e5`，由本地 `state/lattices/svpchallengedim145seed300955.txt` 即官方 generator.php 副本算得）比对，不一致直接终止；hd_sieve 输出基的每一行都做精确成员检验 + 四素数行列式检验（引擎自带 `tools/check_basis_det_mod.py`）。
9. **GPU/内存独占**：preflight 拒绝在 GPU 已被占用 > 4 GiB、`MemAvailable` < 120 GiB、已有 `hd_sieve` 进程或 NVMe 空闲 < 80 GB 时启动（可用 `BGJ_ALLOW_SHARED_GPU=1`/`BGJ_FORCE=1` 覆盖，但 RAM 看门狗仍生效）。不要与 G6K 任务同卡运行。
10. **Colab 24 h 墙**：总时长 ≤ 4 h；结束后立即把 `report.txt/json`、`candidate_best.txt`、`logs/` 拉回本地（AGENTS.md 2.4），不要让结果只留在 VM 上。
11. 解析器已在真实 177 日志上验证（含 dh reducer `[dhr|ts] out:` 行的 `\b]` 退格收尾与 `%g` 分量格式，见 §1.5/§7），但 `pump time`、`[rss]`、`[cache] phase=…`、`[pos 0]` 等行的格式若在后续 commit 改变会失配——因此 commit 必须 pin 在 b1733d6。
12. **PASS 门槛是 HoF 整数范数口径**（‖v‖ ≤ 3016），不是“必须复现我们那条向量”：另一条 norm-3016 的格向量也算 PASS（`exact_match=no` 会标出）。`--decide` 只认成员检验通过的向量，解析异常时输出 `none` → 保守地触发续跑，而不是误判 PASS。

---

## 6. 节点实施步骤

前提：节点已通过 `cluster/bootstrap_colab_node.py` 恢复 `/opt/svp_stack`（含 `local/bin/svp_gen_ntl930`、`venv`、`activate.sh`），`/mnt/local-scratch` 存在（`/opt/svp_stack` 实际是它的软链）。以 Node-06 为例；本节只列命令，**未在本轮执行**。

```bash
# 0) 本地 -> 节点（只推脚本；不改 cluster/、state/）
scp -F cluster/ssh_config tools/fable_bgj_bench.sh Node-06:/opt/svp_work/fable_bgj_bench.sh

# 1) 只打印计划（不执行任何重任务）
ssh -F cluster/ssh_config Node-06 'bash /opt/svp_work/fable_bgj_bench.sh plan'

# 2) 构建（15-25 min）；在 tmux 里跑，避免阻塞 SSH
ssh -F cluster/ssh_config Node-06 'tmux new -d -s bgj_build \
  "bash /opt/svp_work/fable_bgj_bench.sh build > /opt/svp_work/bgj_build.out 2>&1"'
#    观察：tail -n 30 /opt/svp_work/bgj_build.out ; cat /opt/svp_stack/bgj-gpu/build.manifest
#    成功标志：bench.log 出现 "build done in …s -> /opt/svp_stack/bgj-gpu/bin/hd_sieve"
#    若编译报错：先看第一条 error（GCC 11 兼容性），不要改 config.h 之外的源码再重试，记录后回报

# 3) 格基 + 预处理（约 5 min），顺便验证 fplll/fpylll 路径
ssh -F cluster/ssh_config Node-06 'bash /opt/svp_work/fable_bgj_bench.sh preprocess'
#    看 bench.log 里的 [lll]/[bkz60] 行：||b0||、slope、rows_in_lattice=145/145、determinant_check status=ok

# 4) 全流程（build/lattice/preprocess 已完成的阶段按 marker 自动跳过）
ssh -F cluster/ssh_config Node-06 'tmux new -d -s bgj_bench \
  "bash /opt/svp_work/fable_bgj_bench.sh all > /opt/svp_work/bgj_bench.out 2>&1"'

# 5) 每 3-5 min 非阻塞轮询（AGENTS.md 2.4）
ssh -F cluster/ssh_config Node-06 'W=/mnt/local-scratch/bgj_bench/dim145_seed300955; \
  tail -n 5 $W/bench.log; tail -n 2 $W/logs/*.telemetry.csv 2>/dev/null | cut -c1-120; \
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'

# 6) 结束：报告 + 结果拉回
ssh -F cluster/ssh_config Node-06 'W=/mnt/local-scratch/bgj_bench/dim145_seed300955; cat $W/report.txt'
scp -F cluster/ssh_config -r Node-06:/mnt/local-scratch/bgj_bench/dim145_seed300955/{report.txt,report.json,candidate_best.txt,bench.log,stages.jsonl,env.txt,logs} \
    artifacts/kernel_patches/bgj_bench/run_$(date +%Y%m%d)/
# 7) 本地权威验算（只读脚本；--record 3017 表示要求 norm < 3016.5，即“找到已知答案或更短”；
#    --record 3035 表示检验其是否足以打破当时的 HoF 纪录）
python tools/verify_vector.py --basis state/lattices/svpchallengedim145seed300955.txt \
    --vec "$(cat artifacts/kernel_patches/bgj_bench/run_*/candidate_best.txt)" --dim 145 --record 3017
```

单阶段重跑：`bash fable_bgj_bench.sh bkz|sieve|dh|report`；`BGJ_FORCE=1` 忽略 marker。常用覆盖：`BGJ_BKZ_STAGES="100:24:6"`（只做 BKZ-124，最快）、`BGJ_TSD2=0`（不自动续跑）、`BGJ_GPU_NATIVE_BWC=1 BGJ_HBM_BWC_GB=24`（GPU 原生桶实验）、`BGJ_DRY_RUN=1`（只打印命令）。

中断恢复：每个完成的 CSD 都在 `sieve/.pool/` 留有 checkpoint；筛阶段被杀后可 `BGJ_FORCE=1 … sieve` 前手工删除 `sieve/.bucket .sol .uid` 并用 `--CSD <最后完成维>` 续跑（脚本的续跑分支即此逻辑）。看门狗触发时会在工作目录留下 `KILLED_BY_WATCHDOG` 并把 `"killed_by_watchdog"` 写进 `stages.jsonl`。

---

## 7. 日志解析与报告字段

`bgj_helpers.py report` 读取 `stages.jsonl`（脚本为每个阶段记录 start/end/rc/log/basis_out）并解析每个 hd_sieve 日志（逐行先剥 `\r`、ANSI 色码，再删除 dh reducer 行中 `]` 前的 0x08 退格字节）：

| 报告字段 | 来源 |
| --- | --- |
| 每阶段墙钟 | 脚本 `date +%s` 包裹，与 hd_sieve 内部计时（`pump time = …s`、`[pool\|ts] enter/exit keyfunc bgjX_Sieve_hd` 逐维差值）并列 |
| 峰值 RSS | `[rss] … hwm_gib=` 最大值，以及后台采样器每 10 s 读 `/proc/<pid>/status VmHWM` 的最大值（`*.telemetry.csv`，同时记录 MemAvailable、GPU 利用率/显存/功耗） |
| pool 规模 | `[cache] phase=sieve_end csd=N pool_vectors=M`；dh 日志 `load: N vectors loaded to M chunks` |
| 最短范数 | 所有 `[pos 0] length = …, vec = [...]` 行——两种格式都解析：sieve `show_min_lift` 与 dh 结束汇总的 `cout << quad_float` 整数行（`pool_hd_device.cu:1985`、`dh_device.cu:291`），以及 dh reducer 命中即打的 `[dhr\|ts] out:` 行（`dh_device.cu:1353-1358`/`1520-1525`，`%g` 分量 + `\b]` 收尾）；恰好 dim 个分量 → 精确 ‖v‖²，并与打印的 `length` 对照；另扫描各输出基的行 |
| 命中时刻 | `[pos 0]` 行之前最近的 `[dhr\|ts]`/`[pool\|ts]` 时间戳：报告 `logged_at=`，阶段表 `best[pos0]=…@+Δt`（距该阶段首条时间戳） |
| dh 统计 | `dhr: XT, mlf: YG, elapsed: Zs` |
| 溢出指示 | `pwc/bwc (…\|I x\|O y)`，`[CACHE-SPILL-FORBIDDEN]`、`[Error]`、`[crash]` 行计数 |

离线验证（本地 Python 3.14，`-I` 模式，输入为记录保持者 177 维真实日志 `reproduce/svp177-seed0/logs/`，`stages.jsonl` 伪造 4 个阶段指向这些日志）：

- per-CSD 时间与其 `runtime-summary.tsv` 一致（CSD 145：14227.8 s vs 14227.24 s；CSD 120：42.0 vs 41.74），pool@145 = 3,657,702,527、hwm 917.1/927.2 GiB、dh 9787.302T pairs / 138.121G lifts 均与其 README 一致；bkz124 日志 `pumps=10`。
- `dh146.log` 的 4 条 `[pos 0]` 行**全部**解析（3 条带退格的 `[dhr|ts] out:` 行 + 1 条结束汇总行）：‖v‖² = 12983372 / 12907274 / 12369195 / 12369195，各 177 个分量；最佳向量与其 `known-vector.txt` 逐分量相同，HNF 成员检验通过；命中时刻 `26-12-19 10:17:51.535`，距 dh 启动 +1h 34m 56s（修复前只能从结束汇总行取到，时刻为 10:21:07）。
- 被杀模拟：把 `dh146.log` 截断到第 118 行（命中行之后、汇总行之前，`rc=124`）→ 新解析器仍 `PASS`（exit 0，`--decide` 输出 12369195）；修复前的解析器在同一文件上 `best lattice vector: none logged` → `FAIL`。
- 门槛测试：`--known-norm2 12369195 --known-norm-int 3517` → `PASS norm_le_3517=yes exact_match=yes`，exit 0；`--known-norm-int 3516`（3516² = 12362256 < 12369195）→ `FAIL`，exit 3；`--known-norm2 12369194 --known-norm-int 3517` → `PASS … exact_match=no`；不传 `--known-norm-int` 时默认 ⌈√known_norm2⌉ = 3517（dim145 的 9094428 → 3016）。
- pump 数公式 `⌈(n − BSD − 2)/JUMP⌉ + 1` 对 177 归档的 4 个 BKZ 日志逐一核对：BSD 100/116/126/132（JUMP 9）→ 10/8/7/6 条 `pump time` 行，全部一致；dim 145 的 `plan` 输出 `bkz124: 9 pumps; bkz134: 7 pumps`。
- 对本地官方 dim145 格基：rows 145、HNF 形状、p 1450 bit、GH 3032.7852、已知向量 ‖v‖² 9094428 成员检验通过。`bash -n` 通过，文件 0 个 `\r` 字节。

---

## 8. 与 AGENTS.md 红线的关系

- **2.1 格基一致性**：格基只由 `/opt/svp_stack/local/bin/svp_gen_ntl930`（ntl-9.3.0 隔离二进制）生成并与官方 generator.php 副本的 canonical sha256 比对；apt 安装的 NTL 11 仅作为 hd_sieve 的链接库（矩阵 I/O），绝不参与生成。
- **2.2 只读审计官**：节点上的成员/范数检验只是预筛，`tools/verify_vector.py` 不被触碰，最终以本地验算为准。
- **2.3 线程纪律**：运行线程 ≤ 12（pool 12 与 bucketer 6 + reducer 6 分属不同阶段），编译 `-j12`。
- **2.4 非阻塞与熔断**：tmux 后台运行、10 s 遥测、148 GiB RSS 看门狗、结果及时拉回。
- 本轮未 ssh 任何节点、未改 `cluster/`、`state/`、`tools/remote_*.py`；BGJ 源码只读取于 `%TEMP%\bgj_src`，唯一源码改动即 §2.1 的 6 行补丁。

---

## 9. 修订记录（对抗性评审后的修复，2026-12-22）

| 级别 | 问题 | 修复 | 验证 |
| --- | --- | --- | --- |
| major | `parse_hd_log` 不处理 dh reducer 行 `sprintf("\b]\n")` 留下的 0x08 字节，`[dhr\|ts] out: [pos 0]` 命中行全部漏解析，只能依赖 dh 正常结束时的汇总行（被杀/崩溃即丢命中，命中时刻也取成结束时间） | `line = ANSI.sub("", raw.rstrip("\r\n")).replace("\x08", "")`；`POS0` 的向量组改为 `[-0-9.eE+ ]*`，分量经 `vec_int()`（整数直取、`%g` 形式四舍五入、非有限值报错）解析；加入打印 `length` 与 √‖v‖² 的对照；记录 `ts_str`，报告输出 `logged_at=` 与 `best[pos0]=…@+Δt` | dh146.log 4/4 行解析；截断日志模拟 PASS（旧版 FAIL） |
| minor | PASS 门槛 `norm2 <= 9094428` 比文档口径 `norm <= 3016`（9096256）更严 | 新增 `KNOWN_NORM_INT=3016`（`KNOWN_NORM_INT2` 由 bash 整数乘法得出）与 `report --known-norm-int`（缺省 ⌈√known_norm2⌉）；`passed = member and norm2 <= M²`；`BGJ_BENCH_RESULT` 同时打印 `norm_le_<M>=` 与 `exact_match=`、`pass_norm2=`；`--decide` 只输出成员检验通过的最佳向量；`all` 流程续跑比较改用 `KNOWN_NORM_INT2`；`plan` 的 `pass` 行同步 | 3517/3516/12369194 三组门槛测试 |
| minor | §4 pump 数写成 8/6，实际 `_run_bkz` 为 9/7（`index + BSD + 2 >= n` 终止） | §4 改为 × 9 ≈ 60-105 min、× 7 ≈ 58-77 min，合计约 2.5-4.2 h；脚本新增 `expected_pumps()`/`bkz_pump_plan()`，`plan` 打印 `bkz pumps`，`bkz_i` 启动时记录预期 pump 数 | 177 四个 BKZ 日志 10/8/7/6 全部吻合 |
| minor | §2.3 `HD_BWC_LAZY_SYNC` 读取点写成 `bgj_hd.cpp:128-129`；§1.5/§7 声称 `dhr out` 行已解析 | 改为 `src/bgj_hd.cpp:112`；§1.5/§7 重写为"两种打印格式都解析、退格字节已处理" | `grep -n HD_BWC_LAZY_SYNC src/bgj_hd.cpp` → 112 |

`config_h_12vcpu_threads.patch` 本轮未改动（评审确认对 b1733d6 `git apply --check` 通过，且与脚本 `sed` 编辑逐字节一致；本轮再次 `--check` 通过）。仍未在节点上执行任何东西；§5 的编译器组合、libnuma、fplll PATH、12 vCPU 实际性能四项仍是未验证风险。
