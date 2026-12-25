# int8_imma — G6K-GPU-Tensor 配对搜索核的 INT8 IMMA（Tensor Core）原型

状态：**设计 + 可编译原型（未在本机编译，本机无 nvcc/GPU）**，所有改动都藏在编译开关 `-DG6K_P_INT8` 后面；不加开关时源码与生产版逐字节一致（patch 只新增带 `#ifdef G6K_P_INT8` 的块，另加 `rebuild.sh --p-int8` 与 `bench_sieving.cpp` 的命令行参数）。**修订 v2（对抗审阅之后）**：修复共享内存阈值数组的 8 字节向量读取对齐缺陷、默认模式改为 0（不设环境变量就是生产 fp16 路径）、MODE=1 过滤改为按真实可插入界而不是 lenbound、补齐已知答案测试（KAT）与 shadow 数值门禁、微基准输出改为显式格式并可测 triple 路径、构建脚本重定向 rpath 防止加载生产库。逐条对照见第 0 节。

交付物（全部在本目录）：

| 文件 | 内容 |
| --- | --- |
| `int8_imma.patch` | 统一 diff（`git diff --no-index`，路径相对 g6k-gpu 根），对快照 `git apply --check -p1` / `patch -p1 --dry-run` 均通过，应用后与 `apply_edits.py` 生成的树逐字节一致。**6 个文件，+666/−4 行** |
| `apply_edits.py` | 生成 patch 的锚定编辑脚本（每个锚点要求唯一命中，失败即中止），可对任何同版本快照副本重放：`python apply_edits.py <树副本>` |
| `build_int8_tree.sh` | **节点脚本**：复制生产树 → 重定向 `kernel/Makefile`、`setup.py`、`Makefile.local` 里硬编码的 `/opt/svp_stack/g6k-gpu/kernel` → 打补丁 → `EXTRAFLAGS += -DG6K_P_INT8` → 全量重编 → 验证（库内含 banner 字符串、RPATH/RUNPATH 指向新树、`import g6k` 映射的是新树的 `libG6K.so`）→ 编译并运行累加器布局探针 |
| `bench_sieving_sm80.sh` | **节点脚本**：编译 fp16 / int8 两个 `cuda/bench_sieving`，n=120/132 × pair/triple 核内计时（cudaEvent，bench mode 1），再用合成数据跑 **shadow 数值门禁**（MODE=2，两个 VECDIM 实例），`shadow_gate.py` 不通过则非零退出 |
| `shadow_gate.py` | 解析 `[int8-shadow]` 行（累计计数，按 VECDIM 分组求差分），门禁 `missed_by_int8 < 1%`、`int8 ovf == 0`、每个 VECDIM ≥ 1000 个真对；`--selftest` 自检 |
| `kat_int8.sh` + `kat_check.py` | **已知答案测试**：用生产求解器 `tools/remote_gpu_solver.py` 在 dim 145 / seed 300955（已知 norm 3016）上各跑一次 MODE=0（对照）与 MODE=1，比较 banner、错误、逐层迭代数、P/T 列，int8 运行必须找到整数范数 ≤ 3016 的向量并通过 `tools/verify_vector.py`（只读审计官，在本地 `kat_int8.sh verify` 阶段调用），否则非零退出 |
| `int8_error_analysis.py` + `int8_error_analysis_n{120,132,144}.json` | 量化误差 / 漏检率 / 误报率的数值分析脚本（numpy，CPU）与输出，第 4 节数据由它产出 |
| `probe_int8_frag_layout.cu` | 节点探针：验证 int32 累加器片段的 element→(row,col) 映射（FAST epilogue 的唯一未文档化假设），并打印 s8 A/B 片段寄存器布局；`build_int8_tree.sh` 第 6 步自动编译运行 |

---

## 0. 对抗审阅问题 → 修复对照（v2）

| # | 审阅发现 | 修复 | 位置 |
| --- | --- | --- | --- |
| 1 (major) | `a_thr_len/b_thr_len/a_thr_ips/b_thr_ips` 无对齐属性，epilogue 用 `int2`（LDS.64）读取；nvcc 对 `__shared__ int32_t[]` 只给 `.align 4`，同 TU 的 4 字节共享标量（`tmpwriteidx` 等）可把数组推到 4 mod 8 的偏移 → 首次启动即 `cudaErrorMisalignedAddress` | 四个数组改为 `__shared__ __align__(16) int32_t ...`；所有 TRIPLE 专用访问改为 `if constexpr( TRIPLE )`，pair-only 实例里 1 元素数组不再被任何语句引用（也消除越界下标告警） | `apply_edits.py` KERNELS 段；patch `GPUStreamGeneral.cu` 新核；已重放生成树并重生成 patch |
| 2 (major) | 没有任何脚本执行正确性 / 已知答案判据；bench 只计时不断言；README 只让人目测 shadow 输出 | 新增 `kat_int8.sh`/`kat_check.py`（第 7.4 节）：对照与 int8 各跑一次生产求解器，判据 (A) banner 证据 (B) 无 CUDA 错误、overflow 行数 (C) 逐层迭代数在容差内 (D) int8 运行找到 ≤3016 且 `verify_vector.py --record 3017` 退出 0；新增 `shadow_gate.py` 把 shadow 目测改为数值门禁，并要求 VECDIM=128 与 160 **分别**通过（`[int8-shadow]` 行新增 `n= VECDIM= both=` 字段） | 本目录新文件；`apply_edits.py` 'shadow line' |
| 3 (minor) | 脚本注释声称打印 `<MACs> <ms> <TMAC/s>`，实际 `bench_results()` 被注释掉；唯一输出是全平方、含 send/receive 的墙钟速率；`gpu_triple` 硬编码 false | `bench_sieving.cpp`：`argv[4]` = triple、`argv[5]` = lenbound；mode>0 时重新启用 `bench_results()`（核内 cudaEvent 计时）并先打印一行字段说明；原始输出行保留，另加一行带标签的显式输出（注明 full-square、n、含 send/receive）。脚本与第 7.2 节按真实格式说明 | `apply_edits.py` 第 4 段；`bench_sieving_sm80.sh` |
| 4 (minor) | 在复制树里编译，但 `kernel/Makefile` 的 `-L/-rpath` 与 `setup.py` 的 `library_dirs` 硬编码生产树 `kernel/` → 新树的 `siever.so` 可能通过 DT_RPATH 加载生产的 fp16 库，A/B 变成 fp16 对 fp16 | `build_int8_tree.sh` 第 2 步 `sed` 重定向三处文字并校验无残留；第 5 步 `readelf -d` 检查 RPATH/RUNPATH、`import g6k` 后读 `/proc/self/maps` 确认映射的 `libG6K.so` 在新树；`kat_int8.sh` 对每个运行进程再记录一次 `/proc/<pid>/maps`；stderr banner `[G6K_P_INT8] P-phase mode=…` 列为 **必需证据**（`kat_check.py` 判据 A） | 新脚本；第 7.1 节 |
| 5 (minor) | `g6k_p_int8_mode()` 默认 1：忘记设环境变量就在生产跑未验证的核 | 默认改为 0（非法值也回落 0）；MODE=1 必须显式设置 | `apply_edits.py` 'mode default'；第 3 节环境变量表 |
| 6 (minor) | 2.3 节用"lenbound ≈ cdb 尾部长度，反正插不进去"为过滤辩护，但 `lenbound = min(cdb[size−max_results].len, max_lenbound)` 之上还有 `max_results` 个条目，`gpu_sieve_replace_in_db` 只要求 `REDUCE_LEN_MARGIN_HALF·len < ce.len`，`[lenbound, cdb.back().len)` 内的候选可插入，fp16 自己的 ~0.8% 假阳性就是这样进库的；"#replaced 相差 <2%" 是未经检验的猜测 | 过滤界改为 **`max(lenbound, cdb.back().len / REDUCE_LEN_MARGIN_HALF)`**：`Siever::gpu_processing_task` 每轮把 `cdb.back().len/1.001` 写进每个流的公开成员 `p_insert_bound`，`P_send_data` 与 lenbound 一起捕获为 curr/prev，`P_receive_data` 用它过滤；GPU 阈值仍用 lenbound。等价性判据改为逐层迭代数（第 7.4 节），`#replaced` 只报告不门禁，并给出推导 | `apply_edits.py` 3i（`kernel/gpu_sieve.cpp` 新 hunk）、header、'send bound'、'receive filter'；第 2.3 节 |

审阅已核实且本次未改动的部分：patch 可干净应用；host 侧符号/类型；`kernel_int8_prepare_thr` 与 `kernel_prepare_len_and_ips` 代数一致且先于原地覆盖执行；`save_result2` 解码与 cmask 位一致；流水线索引（RF=4/6/8/10）无竞态；`crt/mma.h` 的 s8 片段/`__CUDA_IMMA__`/`num_elements` 枚举满足 static_assert 的编译假设；误差分析 JSON 与第 4 节表格一致。

---

## 1. 结论先行

- **推荐方案**：bucket 级单一缩放 `S = max_bucket|yr| / 127`（不是逐向量 scale），int8 面板布局 + `wmma m16n16k16 s8→s32`，阈值变成**纯 int32 加法比较**（`acc > t_x + t_y`），epilogue 代价与 fp16 核持平。任务书里的"逐向量归一化 + 1/127"方案在第 2.2 节说明为什么**不能直接用**（每对阈值需要 5–6 条 FP32 指令，会把 IMMA 省下来的时间全部吃掉；而且固定 1/127 的量化误差是 absmax 方案的 2–4 倍）。
- **精度**：n=132 时 int8 内积误差 σ ≈ 1.5e-3（余弦单位），fp16 现网核 σ ≈ 2.2e-4。配合 k=2σ 的阈值松弛：漏检 ≈ **0.10%**（现网 fp16 核自身漏检 ≈ 0.73%，int8+松弛反而多找到 ~0.6% 真对），代价是候选数 +29%，这些多出来的候选在 host 端按精确 fp32 长度与**真实可插入界**比较后过滤（`G6K_P_INT8_FILTER=1`，第 2.3 节），不进入 CPU 队列。
- **预期收益**：P 核 Tensor Core 时间减半，epilogue 不变 → 核耗时约 **×0.62–0.67**（1.5–1.6×），P 相 76 s → 约 48–52 s，单次迭代 125 s → 约 100 s（−20%）；全 bucket 的 GPU 操作数流量减半（21 MB → 10.5 MB/bucket）。"P 相翻倍"只在 epilogue 也被压缩后才可能（第 8 节）。以上全部是**估算**，实测以第 7 节为准。
- **门槛（顺序不可颠倒）**：① `build_int8_tree.sh`（含布局探针）→ ② `bench_sieving_sm80.sh`（核内计时 + 合成数据 shadow 门禁，两个 VECDIM）→ ③ 真实格 shadow（MODE=2，`shadow_gate.py`）→ ④ `kat_int8.sh`（已知答案 A/B，`verify_vector.py` 退出 0）→ 才允许在生产树之外以 `G6K_P_INT8_MODE=1` 做计时试验。库的默认行为（不设变量）就是生产 fp16 路径。

---

## 2. 设计

### 2.1 现状（fp16 核，`kernel_triple_sieve<VECDIM,TRIPLE>`）

数据通路（NOYR=1，`P_send_data`）：

1. `send_X_range<true,false,false>`：从 db 取 `x`（int16，VECDIM 列，n 之后补 0）与 `len`（fp32，gh² 归一化的平方长度）进 pinned host → `dev_X`、`dev_len_in`；`bucket.ips`（half，`<x, b/|b|>`）→ `dev_ips`。
2. `X_to_Xfloat_negate`：按 ip 符号翻转，使 bucket 内所有向量与中心内积为正 → `dev_X_float`。
3. `cublasSgemm(mu_R^T · X)` → **`dev_YR_float`（fp32 的 yr，就是 GPU 上 yr 的产地）**；`float_to_half` → `dev_YR_half`。
4. `kernel_prepare_len_and_ips`：`len_half = len/2 − lenbound/4`；`ips`（原地覆盖）`= lenbound/4 − len/2 − |b|²/4 + |b|·|ip|`。
5. `kernel_reorder`：把每行 half 重排成 `row_matrix::load_pack` 的"快速加载"布局（依赖 sm_7x/8x 的 fp16 片段寄存器布局，`_adjust_atob` 里的 swap 就是这个假设）。
6. 核：块 = 128 个 a 行 × 其下方全部 b 行（`bid_end = aid − aid%256`），8 warp = 2×4，每 warp 4×4 片段（64×64），每 2 个 k-step 一级双缓冲（global → 寄存器 → shared → 片段），**fp16 累加**。判定：
   - pair：`acc > len_x' + len_y'` ⇔ `‖x−y‖² < lenbound`
   - triple：`acc < ips_x' + ips_y'` ⇔ `‖b−x−y‖² < lenbound`
   - 命中位写入 32 位 `cmask`（bit = 16·(j%2) + 8·triple + 2k + e），`save_result2` 解码为 (i,j)（triple 为负索引），每块最多 128 条（`max_results_per_block`，超出**静默丢弃**），全局最多 `VECNUM`。
7. `kernel_postprocess`：对每个候选用 `dev_YR_float` 精确重算 fp32 长度 → `dev_len_out`；host `P_receive_data` 把**全部**候选连同长度推入 `queue.sieve_pairs/triples`，`gpu_sieve_delayed_replace` 对每个非重复候选都做 `compute_x + uid + recompute_data_for_entry`（没有 `len < lenbound` 过滤——这是 Qi 相 CPU 时间的来源之一）。

**核心事实：GPU 核只是候选过滤器，真值由 fp32 postprocess 给出。** 所以 int8 的误差只影响候选集（漏检 = 丢失归约，误报 = 浪费 postprocess/CPU），不影响结果正确性。

### 2.2 为什么不用"逐向量 scale"（任务书方案）

设 `x ≈ s_x·q_x`（q_x 为 int8，s_x 为该向量 scale），pair 判定为

    s_x·s_y·acc > L_x + L_y        （L_x = len_x/2 − lenbound/4）

右边除以 `s_x s_y` 后**不是逐向量项之和**，每个累加器元素都需要：int32→fp32 转换（I2F 在 A100 只有 16/clk/SM，需用 magic-number 技巧换成 IADD+FADD 2 条）、`s_x·s_y` 乘、`(L_x+L_y)` 加、比较、写掩码 ≈ 6–7 条指令/元素，而 fp16 核约 2.5 条。每 warp 每 64×64 子块 128 元素/线程：

| | TC 时间 /块-子块 (clk, 2 warp 共享一个 TC) | epilogue (clk) | 合计 |
| --- | --- | --- | --- |
| fp16 现网 | 160 mma × 16 clk × 2 = 5120 | ~1280 | ~7000 (TC 利用率 73%，与实测 70–84% 吻合) |
| int8 + 逐向量 scale、每对 fp32 阈值 | 2560 | ~3300 | ~6400 (**只快 ~9%**) |
| **int8 + bucket 级 scale、int32 加法阈值（本方案）** | 2560 | ~1600 | **~4600 (快 1.5×)** |

Gram 结构（B = Aᵀ）也排除了把 `L_x/(s_x s_y)` 塞进额外列的"增广维度"技巧：需要的双线性型 `−(t_x+t_y)` 不是半正定的，只有 A≠B 的双编码才行（第 8 节作为后续优化）。

误差上也更糟：任务书写的"单位向量 × 127"是固定 scale 1/127，典型 |q| 只有 ~11（n=132 时坐标 σ ≈ 0.087），σ_ip ≈ 3.2e-3；逐向量 absmax 是 7.9e-4；bucket 级 absmax 是 1.5e-3（第 4 节表）。

### 2.3 采用方案：bucket 级单 scale + 加法 int32 阈值 + 按可插入界过滤

- `S = max_{bucket} |yr_ij| / 127`，`q = rint(yr/S) ∈ [−127,127]`（不会出现裁剪，S 由真实最大值决定）。
- `<x,y> ≈ S²·acc`，两类判定都除以 S² 后保持可加：

      pair   : acc > t_x + t_y,   t_x = floor( L_x / S² − slack_x ) − 1
      triple : acc < u_x + u_y,   u_x = ceil ( I_x / S² + slack_x ) + 1
      I_x    = lenbound/4 − len_x/2 − |b|²/4 + |b|·|<x,b/|b|>|        （与 kernel_prepare_len_and_ips 完全同式）
      slack_x = k · sqrt(len_x / 24) / S                            （见下，k 默认 2.0）

- 为什么 bucket 级 scale 够用：bucket 内长度差 ≤ ~15%（饱和 db 的长度集中在 4/3·gh² 附近），坐标最大值 65536×n 个高斯样本的极值 ≈ 5.4σ，对比逐向量极值 ≈ 3.3σ，只损失 1.6×，但换来 epilogue 1 条 IADD3 + 1 条 ISETP + 1 条 LOP3。
- 噪声：`e_i ~ U(−S/2, S/2)`，`Var(acc − <x,y>/S²) = (len_x + len_y)/(12 S²)`，按 `sqrt(a+b) ≈ sqrt(a)+sqrt(b)`（len_x≈len_y 时精确）拆成逐向量的 `slack_x`，再各减 1 覆盖阈值本身的取整。
- **host 端过滤（`G6K_P_INT8_FILTER`，默认 1，仅 MODE=1 生效）的界是真实可插入界，不是 lenbound。** 插入规则（`kernel/gpu_sieve.cpp`）：`gpu_insert_queue` 从 cdb 尾部向前逐位替换，`gpu_sieve_replace_in_db(i, e)` 要求 `REDUCE_LEN_MARGIN_HALF·e.len < cdb[i].len`（`REDUCE_LEN_MARGIN_HALF = 1.001`，`siever.h:115`）。而 `lenbound = min(cdb[size − max_results].len, max_lenbound)`，其上还有 `max_results` 个更长的条目，所以长度落在 `[lenbound, cdb.back().len/1.001)` 的候选**是可以插入的**，fp16 路径自己的 ~0.8% 假阳性正是这样进库的。因此：
  - `Siever::gpu_processing_task` 每轮迭代开始（此时 cdb 已由上一轮末尾的 `parallel_sort_cdb()` 排好序，lenbound 本身就取自 `cdb[size−max_results]`）把 `cdb.back().len / REDUCE_LEN_MARGIN_HALF` 写入该线程每个流的公开成员 `p_insert_bound`（`#ifdef G6K_P_INT8`，11 行）。
  - `P_send_data` 与 lenbound 一起把 `max(lenbound, p_insert_bound)` 捕获为 `p_insbound_curr/prev`；`P_receive_data` 中 `host_len_out[i] < p_insbound` 不成立的候选 `continue`，不进入 CPU 队列。GPU 阈值仍只用 lenbound（候选集定义不变）。`bench_sieving` 没有 Siever，`p_insert_bound` 保持 −1 → 界退化为 lenbound。
  - 两种工况：**饱和期**（顶层大部分时间）`max_results` 收缩到 1.5×上一轮插入数，lenbound → `cdb.back().len`，n=132 时 cdb 尾部 10% 的长度展宽只有 0.16%，可插入界 `cdb.back().len/1.001` ≤ lenbound·1.0006 → 过滤几乎等于按 lenbound 过滤，int8 的 +29% 松弛候选全部在这里消失；**未饱和期**（层初、`max_lenbound` 生效时）cdb 尾部远长于 lenbound，int8 松弛候选（长度 ≤ ~1.006·lenbound）全部可插入 → 全部放行，与 fp16 的处理一致（fp16 也会把它自己找到的此类候选推入队列），只是 int8 找到的更多。
  - 被过滤掉的候选满足 `len ≥ 可插入界`，在 CPU 端本来也会在 `gpu_sieve_replace_in_db` 被拒绝（白做 `compute_x + uid + recompute`），因此 MODE=1 相对 fp16 **不会少插入任何向量**；多出来的真对（~0.6%）与可插入的近尾候选会让 `#replaced` 略高于 fp16，这是预期行为，不作为等价性门禁（第 7.4 节）。

### 2.4 数据通路与内存（`P_send_data`，MODE≥1）

在 `cublasSgemm` 产出 `dev_YR_float` 之后、`prepare_len_and_ips` 之前（后者原地覆盖 `dev_ips`，int8 阈值核要读原始 ip）：

| 新核 | 作用 | 规模 (bucket 65536, VECDIM 160) |
| --- | --- | --- |
| `cudaMemsetAsync(dev_absmax,0)` + `kernel_int8_absmax` | 读 `dev_YR_float` 求 max\|yr\|（float4 + shfl + `atomicMax` on float bits，非负浮点的 int 序 = 浮点序） | 读 42 MB，~0.03 ms |
| `kernel_int8_quantize<VECDIM>` | 每线程一个 (panel,row)：16 个 fp32 → 16 个 int8，一次 16 B 存入 panel-major 布局 | 读 42 MB 写 10.5 MB |
| `kernel_int8_prepare_thr` | 读 `dev_len_in`、原始 `dev_ips`、`dev_absmax`，写 `dev_thr_len` / `dev_thr_ips`（int32） | 65536 线程 |

**panel-major 布局**（`dev_Q8`）：`byte(v,c) = Q8[(c/16 · bucketsize + v)·16 + c%16]`。一个 16 行×16 列的 WMMA tile 是 256 字节连续内存；global 读完全 coalesced，shared 内 `load_matrix_sync(ldm=16)` 的 8 行 × 16 B 正好铺满 32 个 bank，无冲突。

每流新增显存：`dev_Q8` VECNUM×VECDIM = 10.5 MB、两个阈值数组 2×256 KB、`dev_absmax` 4 B、shadow 结果缓冲 ~1.3 MB（device）+ ~1.3 MB（pinned）。12 线程 × 1 流 ≈ 160 MB，80 GB 卡可忽略。全 bucket 流经 TC 的操作数由 21 MB(half) 降到 10.5 MB。

`dev_YR_half`、`reorder` 在 MODE=1 时不再执行（B 相 bucketing 核仍用自己的 half 路径，不受影响）。

### 2.5 核结构（`kernel_triple_sieve_int8<VECDIM,TRIPLE>`）

与 fp16 核**逐项对应**（同 tiling、同流水、同结果格式），差异只有：

| | fp16 核 | int8 核 |
| --- | --- | --- |
| 片段类型 | `rowmat_frag_traits<16,16,16,__half>`，half 累加 | `int8_frag_traits`：`matrix_a s8 row_major` / `matrix_b s8 col_major` / `accumulator int`（新增于 `cuda_tensor_wmma.hpp`，仅 typedef + static_assert） |
| 操作数搬运 | 每 k-step 每线程 1 个 a-frag pack + 2 个 b-frag pack（各 16 B，依赖寄存器布局的 `load_pack`） | 每 **2 个** k-step 每线程 1 个 a 行 + 2 个 b 行（各 16 B）：线程 t 负责 a 行 t%128、k-step 偏移 t/128；b 行 t、偏移 i。global→寄存器→shared 原样复制（`uint4`），片段用文档化的 `wmma::load_matrix_sync(…, 16)` 从 shared 加载，**不假设任何操作数寄存器布局** |
| shared | 2×(4 KB+8 KB) | 2×(2 KB+4 KB)（`__align__(128)`）+ 阈值 int32 数组 0.5–3 KB（**`__align__(16)`，因为 epilogue 用 int2 读**）[+8 KB SAFE epilogue 暂存] |
| 流水 | `r += 2`，cache[i]→shared[i^1]，`(r+i+3)%RF` 预取，`r+i+3==RF` 时 `bid += bstep` | 完全相同的索引算术（`a_cache→shared_a[a_koff^1]`，`b_cache[i]→shared_b[i^1]`）；多加一个 prologue 后的 `__syncthreads()`（fp16 核在 prologue 读 shared[0] 与第一轮覆写之间没有栅栏，理论上有竞态） |
| 阈值 | half2 重排后 `__hadd2` | `a_thr_len[16·frag + g]`、`b_thr_len[16·frag + 8s + 2t4]`（int2 读取，偶数偏移 + 16 字节对齐基址），比较 `v > ta + tb.x`；TRIPLE 专用数组与比较全部在 `if constexpr( TRIPLE )` 内 |
| 累加器元素映射 | 隐含假设 `x[2k+e]` ↔ 行 `g+8(k%2)`、列 `2t4+e+8(k/2)` | **同一映射**（FAST）；`-DG6K_P_INT8_SAFE_EPILOGUE` 改为 `store_matrix_sync` 到每 warp 1 KB 暂存再按坐标读回（与布局无关，约慢 10–15%，用于验证） |
| 结果 | `save_result2(cmask, aid+16(4wx+i), bid−bstep+16(4wy+j−1))` | 调用同一函数、同一 cmask 位规则，`kernel_postprocess` 与 host 解析零改动 |
| 实例化 | 32/64/96/128/160 | 64/96/128/160（`static_assert(VECDIM%32==0 && RF>=4)`；VECDIM=32 自动回退 fp16） |

寄存器估算：16 个 int32 累加器片段 128 + A/B 片段 32 + cache 12 + 阈值/掩码 ≈ 200–230 < 255（`__launch_bounds__(256,1)`），可能有少量 spill，以 `-Xptxas -v` 为准。

### 2.6 `kernel_postprocess` / `row_matrix` / `row_data` 需要改什么

**不需要改。** postprocess 只读 `dev_YR_float` 与结果索引；int8 核不使用 `row_matrix`/`row_data`/`row_data_shared`（它们把 fp16 片段寄存器布局硬编码进 `load_pack`、`_adjust_atob`、`global_to_shared_rows` 的 half2 swap 里，对 s8 片段无效且 `afrag_float4_size` 的 static_assert 会直接失败——一个 16×16 int8 tile 每 lane 只有 8 字节，不是 float4）。新增的 `int8_frag_traits` 独立存在。

### 2.7 triple 路径

生产参数是 `gpu_bucketer=bgj1, gpu_triple=True, multi_bucket=4`（`tools/remote_gpu_solver.py`），所以 triple 不能缺。本方案下 triple 判定同样是加法的（`acc < u_x + u_y`），核里按 `TRIPLE` 模板参数对称实现，`kernel_int8_prepare_thr` 用与 fp16 完全相同的公式生成 `u_x`（含 |b|、|<x,b̂>|，松弛方向取"更容易命中"）。验证：`bench_sieving … <triple=1>` 现在能实例化 `<VD,true>`（合成数据的 ips=0.01 使 triple 候选 ≈ 0，但阈值加载、比较与 `save_result2` 负索引路径都被执行）；真实 triple 候选的等价性由真实格 shadow（pair 与 triple 混在同一 key 空间，`missed_by_int8` 同时覆盖二者）与 KAT 覆盖。若要分开统计，在 `P_int8_shadow_compare` 里按 `i1<0` 分桶即可（10 行改动）。

---

## 3. 精确改动清单（`int8_imma.patch`，6 个文件，+666/−4）

| 文件 | 改动 |
| --- | --- |
| `cuda/cuda_tensor_wmma.hpp` | +`struct int8_frag_traits`（`#ifdef G6K_P_INT8`）：s8 A/B 片段与 int 累加器 typedef，`static_assert(tile 256 B / 8 B per lane, cfrag num_elements==8)` |
| `cuda/GPUStreamGeneral.h` | private 段新增成员：`dev_Q8, dev_thr_len, dev_thr_ips, dev_absmax, dev_*_shadow ×3, host_*_shadow ×3, p_lenbound_curr/prev, p_insbound_curr/prev`，方法 `P_launch_int8()`, `P_int8_shadow_compare()`；**public 段**新增 `float p_insert_bound = -1.f`（由 Siever 写入） |
| `cuda/GPUStreamGeneral.cu` | 头部 `#include <cstdlib>/<atomic>/<mutex>/<unordered_set>`；`namespace g6k_int8 { panel_off }`；`kernel_int8_absmax`、`kernel_int8_quantize<VECDIM>`、`kernel_int8_prepare_thr`、`kernel_triple_sieve_int8<VECDIM,TRIPLE>`（插在 `save_result3` 之后、fp16 核之前；阈值数组 `__align__(16)`，TRIPLE 访问 `if constexpr`）；host 侧 env 配置函数 `g6k_p_int8_mode/slack/filter/report_every`（MODE 默认 0）、shadow 统计 `P_int8_shadow_compare`（输出含 `n= VECDIM= … both=`）、`P_launch_int8`（switch 64/96/128/160 + postprocess）；`malloc()/free()` 新缓冲；`P_send_data` 在 Sgemm 后插入量化三核、捕获 lenbound 与 `max(lenbound, p_insert_bound)`、把原 `float_to_half/prepare_len_and_ips/reorder` 包进 `if(p_half_run)`；`P_launch_kernel` 按 MODE 分派（1：int8 替代；2：int8 进 shadow 缓冲 + fp16 照跑）；`P_receive_data` 三处：shadow 比对调用、按可插入界过滤、shadow 结果 D2H |
| `kernel/gpu_sieve.cpp` | `Siever::gpu_processing_task` 开头（`#ifdef G6K_P_INT8`，11 行）：把 `cdb.back().len / REDUCE_LEN_MARGIN_HALF` 写入本线程各流的 `p_insert_bound` |
| `cuda/bench_sieving.cpp` | `n` 从 `argv[3]`（原硬编码 160）、`gpu_triple` 从 `argv[4]`（原硬编码 false）、`lenbound` 从 `argv[5]`（原 1.0）读取；保留原输出行，新增带标签的显式输出行；mode>0 时启用 `bench_results()`（核内 cudaEvent 计时）并打印字段说明 |
| `rebuild.sh` | 新开关 `--p-int8` → `EXTRAFLAGS += -DG6K_P_INT8` |

未触碰：`g6k/`、`Makefile*`、B/E/R 相、dual-hash/lift 路径、`kernel_postprocess`、`kernel/` 下除 `gpu_sieve.cpp` 11 行以外的全部文件。

环境变量（仅编译了 `-DG6K_P_INT8` 时读取，首次 P 相调用在 stderr 打印一行 `[G6K_P_INT8] P-phase mode=… (0=half, 1=int8, 2=shadow) slack=… filter=… report_every=…`——这一行是"int8 库确实被加载"的必需证据）：

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `G6K_P_INT8_MODE` | **0** | 0 = fp16 核（生产路径；未设置或非法值也是 0）；1 = int8 核替代（只允许在第 7 节门禁全部通过后、且只在测试树使用）；2 = shadow（fp16 驱动筛法，int8 并跑比对，P 相约 +60%） |
| `G6K_P_INT8_SLACK` | 2.0 | 阈值松弛 k（σ 单位） |
| `G6K_P_INT8_FILTER` | 1 | MODE=1 时按精确 fp32 长度过滤 `≥ max(lenbound, cdb.back().len/1.001)` 的候选 |
| `G6K_P_INT8_REPORT` | 256 | shadow 统计打印周期（bucket 数，0 关闭） |
| 编译宏 `G6K_P_INT8_SAFE_EPILOGUE` | 关 | 与累加器布局无关的 epilogue |

`bench_sieving` 用法：`./bench_sieving <bucketsize> <mode 0=仅核循环/1=send+核+postprocess> [n=160] [triple=0|1] [lenbound=1.0]`。输出：原始行 `<mode> <bucket> <全平方速率(n, 墙钟)>`；`bench_sieving: mode=… n=… triple=… lenbound=… wall_ms=… wall_rate_TMAC/s(full-square,n)=…`；mode 1 再加一行字段说明和 8 个流各一行 `<全平方 MACs(bucketsize²·VECDIM 累计)> <核 ms(cudaEvent)> <MACs/ms·1e3/2^40>`。核内速率是 fp16/int8 对比的口径（156 ≈ fp16 TC 峰值，312 ≈ int8 峰值，全平方 = 实际三角 MAC 的 2 倍）；mode 0 只有墙钟行（P_receive_data 不被调用，事件计时不累计）。

---

## 4. 量化误差分析（`int8_error_analysis.py`，n=132 / 120 / 144）

模型：yr 坐标各向同性高斯；平方长度服从饱和 db 分布 `P(len≤s) = (s/s_max)^(n/2)`，`s_max = 4/3`，`lenbound = 0.999·s_max`（`cdb[size−max_results].len`）；pair 判定 `<x,y> > (len_x+len_y−lenbound)/2`，典型对的余弦阈值 ≈ 0.50；尾部质量 `P(cos>thr) ≈ 1.3e-10`。fp16 基线按 HMMA 行为模拟：输入舍入到 fp16，16 项乘积在 fp32 内求和，每个 k-step 后累加器舍入到 fp16。

**内积误差（余弦单位 = 除以 |x||y|），cos=0.5 处，n=132：**

| 方案 | 典型 \|q\| | σ | max\|e\| |
| --- | --- | --- | --- |
| A 单位向量×127（固定 1/127，任务书方案） | 11 | 3.21e-3 | 1.4e-2 |
| B 逐向量 absmax（DeepSeek 式） | 38 | 7.9e-4 | 3.2e-3 |
| **C bucket 级 absmax（本方案）** | 23.5 | **1.52e-3** | 7.2e-3 |
| C2 bucket 级 4.5σ 裁剪 | 28 | 1.27e-3 | 6.4e-3 (含裁剪尾) |
| H fp16 现网核 | — | 2.2e-4 | 8.8e-4 |

解析式核对：`σ_C = S/sqrt(6·len) = 5.42/(127·sqrt(6n)) = 1.52e-3` ✓。

**漏检 FN（占真对比例）与误报 FP（占真对比例），按松弛 k，对余弦密度 `(1−c²)^((n−3)/2)` 积分，n=132：**

| 方案 | k=0 FN / FP | k=1 FN / FP | **k=2 FN / FP** | k=2.5 FN / FP | k=3 FN / FP |
| --- | --- | --- | --- | --- | --- |
| A | 9.3% / 12% | 2.0% / 36% | 0.24% / 72% | 0.06% / 93% | 0.01% / 117% |
| B | 2.6% / 2.6% | 0.53% / 7% | 0.05% / 14% | 0.02% / 18% | 0.00% / 22% |
| **C** | 4.8% / 5.4% | 1.0% / 15% | **0.10% / 29%** | 0.02% / 37% | 0.005% / 46% |
| C2 | 3.9% / 4.5% | 0.86% / 13% | 0.09% / 24% | 0.02% / 30% | 0.004% / 37% |
| H (fp16 现网) | **0.73% / 0.8%** | 0.14% / 2% | 0.01% / 4% | — | — |

n=120：C 在 k=2 时 FN 0.11% / FP 27%；n=144：FN 0.11% / FP 32%。fp16 现网核在 k=0（即现状）漏检 0.59–0.76%。

**取舍：** k=2.0 → 漏检 0.1%（满足 <1%，且比现网 fp16 核少漏 ~0.6%），候选 +29%。候选增量的成本：postprocess（每候选读 2×160 float，可忽略）、D2H（可忽略）、host `compute_uid` 预检（~50 ns/候选）；饱和期经 `G6K_P_INT8_FILTER` 过滤后不进入 Qi 相。需要盯的是每块 128 条的**静默上限**与全局 `VECNUM`：shadow 统计里的 `ovf` 字段（`shadow_gate.py` 要求 0）和现网 `Result overflow` 日志（`kat_check.py` 判据 B）会暴露它；若出现，把 k 降到 1.5（FN ~0.3%，FP ~20%）。

---

## 5. 预期收益（数字，估算）

A100：fp16 dense 312 TFLOPS = 156 TMAC/s；int8 624 TOPS = 312 TMAC/s。每 SM 4 个 TC，每 TC fp16 256 MAC/clk、int8 512 MAC/clk；m16n16k16 一条 mma = 4096 MAC → fp16 16 clk、int8 8 clk。

每块 128×256 子块、VECDIM=160（10 个 k-step）、每 warp 16 片段：

| 阶段 | fp16 现网 (clk) | int8 (clk) | 备注 |
| --- | --- | --- | --- |
| Tensor Core（2 warp 共享 1 TC） | 5120 | 2560 | 减半 |
| epilogue（128 元素/线程，2 warp/子分区，16 lane/clk） | ~1280 (≈2.5 指令/元素) | ~1600 (≈3 指令/元素 + 阈值 LDS) | int32 比较不比 half2 便宜 |
| 操作数搬运 + 栅栏 + fill | ~600 | ~500 | 字节减半，指令数相近 |
| 合计 | ~7000 → TC 利用率 73%（实测 70–84%） | ~4660 | **×0.67，≈1.5×** |

对应核内速率：int8 核约 170–200 TMAC/s（= 340–400 TOPS，int8 峰值的 55–64%）vs 现网 108–131。P 相以核为主（Psflops 列 ≈ 110–120 TMAC/s 是整个 P 相的有效值，说明开销小）→ **P 76 s → 48–52 s，迭代 125 s → ~100 s（−20%）**。GPU 空闲（Qi 相）不变。同样的手法用于 B 相的 `kernel_bucketing`（也是 fp16 WMMA 内积核，41 s）预计再省 ~14 s，合计迭代 −30%（第 8 节）。

---

## 6. 风险与未验证假设（诚实清单）

1. **本机未编译**。按模板/签名/对齐逐项核对过（`load_matrix_sync` 指针 256-bit 对齐：shared 面板数组 `__align__(128)`、tile 偏移 256 B 倍数；阈值数组 `__align__(16)` 保证 int2 读取；`ldm=16` 满足 16 B 倍数；`fill_fragment(int)`/`mma_sync(s8,s8,s32)`/`store_matrix_sync(int*)` 均为 sm_72+ 文档化重载；`if constexpr` 需 `-std=c++17`，`kernel/Makefile` 已是；宏 `G6K_P_INT8_LAUNCH` 的续行符完整；括号/`#if` 配平脚本检查通过），但 nvcc 13 + GCC 11 的首次编译仍可能有告警或小错误（最可能：pair-only 实例里 `tb_ips` "set but not used" 告警；`size_t`→`dim3` 窄化告警，与现有代码同类）。`build_int8_tree.sh` 会把含 int8 的告警摘出来。
2. **累加器片段布局**（FAST epilogue）：假设 int32 累加器 `x[idx]` 的 (row,col) 映射与 fp16 累加器相同（二者都是 32 位累加器，底层 `mma.m16n8k16` 的 C 布局一致）。现网 fp16 核已依赖该映射。**`build_int8_tree.sh` 第 6 步自动运行 `probe_int8_frag_layout`；MISMATCH 时脚本退出 3 并打印 `-DG6K_P_INT8_SAFE_EPILOGUE` 的重编命令**（功能等价，慢 10–15%）。
3. **每块 128 条结果上限**：候选 +29% 使密集块更容易触顶而静默丢弃（fp16 核同样存在，只是概率低）。`shadow_gate.py` 的 `ovf`（全局 VECNUM 溢出）和 `kat_check.py` 的 `Result overflow` 计数能看到全局溢出；**块内 128 条的静默截断没有计数器**，只能通过 `missed_by_int8` 间接暴露（被截断的真对会计入漏检）。必要时 k=1.5。
4. **shadow 模式开销**：两套核都跑，P 相约 +60%；DEBUG_BENCHMARK 计时在 MODE=2 下包含 int8 核。shadow 只用于验证，不用于生产计时。
5. **合成 shadow ≠ 真实 shadow**：`bench_sieving` 的 bucket 是独立高斯样本（不是围绕中心聚类的真实 bucket），lenbound=1.2 把判定余弦从 0.5 降到 0.4 以制造足够候选；它验证的是两个模板实例的**算术正确性与候选集一致性**（映射、阈值、索引解码），不是真实长度分布下的漏检率。真实分布下的漏检率由第 7.3 节真实格 shadow 给出（VECDIM=128 便宜；VECDIM=160 需要 n≥129 的层，成本 2–3 h）。
6. **KAT 是概率性的**：dim145/seed300955 的 3016 向量是在 d=120 顶层 pump 命中的；同样参数的 fp16 对照也可能错过（筛法随机）。`kat_check.py` 对"两边都没找到"给 INCONCLUSIVE（退出 3），此时用 `KAT_REPEATS=3` 重跑；只有"对照找到、int8 没找到"才是 FAIL。两次运行各约 3–4 h（12 线程整卡估算；已知的实测是半卡双进程 6 线程 6.14 h）。
7. **迭代数容差**：两次 fp16 运行的逐层迭代数本身有几个百分点的随机差异（bucket 中心由 `seed+1337` 的 RNG 抽取是确定的，但多线程插入顺序不是）。默认容差 `max(1, ceil(0.10·It_ctrl))`；审阅要求的严格 ±1 用 `KAT_IT_REL=0`。边缘 FAIL 时先跑 `kat_int8.sh control`（对照 vs 对照）校准。
8. **VECDIM=144 兄弟补丁**：若 `vecdim144` 落地，本核需要 `case 144`，但 RF=9 为奇数，与 `r+=2` 的双缓冲流水不兼容（fp16 核同样）；需要把最后一个 k-step 对的第二个片段置零或补到 160，本补丁未处理。
9. **继承的覆盖缺口**：`bid_end = aid − aid%256` 使同一 256 对齐块内及奇数块与前一 128 块之间的对不被比较（fp16 原样），不是回归，但做候选集比对时两核一致。
10. **lift / dual-hash 路径未动**；`gpu_triple` 下 `dev_ips` 原地覆盖顺序已处理（int8 阈值核先读原始 ip）。
11. **`absmax` 退化**：bucket 全零不可能发生；`fmaxf(absmax, 1e-30)` 与 `±1e9` 夹断防 int32 溢出。累加器幅度 ≤ 127²·VECDIM = 2.6e6，远小于 int32。
12. **节点树与快照的差异**：patch 以 `cuda/GPUStreamGeneral.cu` 3092 行的快照为基准，新增的 `kernel/gpu_sieve.cpp` hunk 锚在 `gpu_processing_task` 的 `// TODO: divide work dynamically using atomics?` 注释上；若节点树的这几个文件被改过（例如 Gemini 注入的 `shortest_x_np` 只在 `g6k/siever.pyx`，不影响），`git apply --check` 会先失败，`build_int8_tree.sh` 随即中止。生产 `libG6K.so` 里的 THP/madvise 补丁只存在于二进制，重编的测试树没有它——A/B 在同一棵测试树内比较才公平，绝对时间不代表生产。

---

## 7. 节点上的构建与测试步骤（顺序即门禁顺序）

前提：Node 上 `/opt/svp_stack/g6k-gpu` 与本快照同版本，`Makefile.local` 的 EXTRAFLAGS 为生产值（`-DNOYR=1 -DPOPCOUNT=0 -DNDEBUG -DTEMPLATED_DIM -DMAX_SIEVING_DIM=144 -DGPUVECNUM=65536 -DHAVE_CUDA`）。把本目录整体 `scp` 到节点（例如 `/opt/svp_work/int8_imma/`）。**不要直接改生产树；不要把测试树的 .so 覆盖到生产树。** 所有长跑都放 tmux，按 AGENTS.md 2.4 每 3–5 分钟非阻塞轮询。

### 7.1 构建测试树（约 10 分钟）

```bash
bash /opt/svp_work/int8_imma/build_int8_tree.sh /opt/svp_stack/g6k-gpu /opt/svp_stack/g6k-gpu-int8 2>&1 | tee /opt/svp_work/int8_build.out
```

脚本做的事与必须看到的输出：① `cp -a`；② `sed` 把 `kernel/Makefile`（`-L`、`-Wl,-rpath`）、`setup.py`（`library_dirs`）、`Makefile.local` 中的 `/opt/svp_stack/g6k-gpu/kernel` 全部改成新树并校验无残留——否则新树的 `g6k/siever.so` 会经 DT_RPATH 加载**生产**的 fp16 库，`LD_LIBRARY_PATH` 对 DT_RPATH 无效，A/B 会变成 fp16 对 fp16；③ `git apply`（回退 `patch -p1`）并 grep 四个落点；④ `EXTRAFLAGS += -DG6K_P_INT8`，`make -C kernel -j12`，`setup.py build_ext --inplace -j12`；⑤ 验证：`strings libG6K.so` 含 `G6K_P_INT8] P-phase mode`、`readelf -d g6k/siever*.so` 的 RPATH/RUNPATH 指向新树、`import g6k` 后 `/proc/self/maps` 里的 `libG6K.so` 在新树（任一不满足即 `die`）；⑥ 编译运行 `probe_int8_frag_layout` → 必须 `ACC LAYOUT OK`，MISMATCH 则按脚本打印的命令加 `-DG6K_P_INT8_SAFE_EPILOGUE` 重编。

之后所有使用新树的命令都要：`export PYTHONPATH=/opt/svp_stack/g6k-gpu-int8; export LD_LIBRARY_PATH=/opt/svp_stack/g6k-gpu-int8/kernel:$LD_LIBRARY_PATH`，并且 **stderr 第一次 P 相必须出现 `[G6K_P_INT8] P-phase mode=…`**；没有这一行就是加载了生产库，测试作废。

### 7.2 微基准 + 合成 shadow 门禁（约 10–15 分钟）

```bash
bash /opt/svp_work/int8_imma/bench_sieving_sm80.sh /opt/svp_stack/g6k-gpu-int8 2>&1 | tee /opt/svp_work/int8_bench.out
```

- 第 1 部分：bench mode 1，n=120（VECDIM 128）与 132（VECDIM 160）× triple 0/1，fp16 与 int8（MODE=1）各一次。看每个流的 `<MACs> <核 ms> <速率>` 行：**目标 int8 核内速率 ≥ 1.4× fp16**（全平方口径下 fp16 预期 ~110–130，int8 预期 ~170–200）。`wall_rate` 行含 send/receive，仅作参考。
- 第 2 部分：MODE=2、lenbound 1.2、triple=1，n=120 与 132 各跑一遍，`shadow_gate.py --expect-vecdim 128 160 --max-missed 1.0 --max-ovf 0 --min-true 1000`。门禁不过脚本非零退出。这一步验证两个模板实例的候选集一致性（预期 `missed_by_int8` ≈ 0.1%、`gained` ≈ 0.5%、`res_ratio` ≈ 1.3、`ovf` 0）；它不替代真实分布（第 6 节第 5 条）。
- 想量化 SAFE epilogue 的代价：在 `Makefile.local` 加 `-DG6K_P_INT8_SAFE_EPILOGUE` 后重跑（脚本会自动带上）。

### 7.3 真实格 shadow（VECDIM=128：约 30–60 分钟；VECDIM=160：可选，2–3 小时）

shadow 下筛法仍由 fp16 驱动，结果与生产一致，只多了比对统计，所以可以用任何废弃的测试 pump：

```bash
source /opt/svp_stack/activate.sh
export PYTHONPATH=/opt/svp_stack/g6k-gpu-int8 LD_LIBRARY_PATH=/opt/svp_stack/g6k-gpu-int8/kernel:$LD_LIBRARY_PATH
# VECDIM=128：dim145 推到 MSD 112（n≤112 都是 VECDIM 128），工作目录放在 /opt/svp_work 之外（daemon 不扫描）
G6K_P_INT8_MODE=2 G6K_P_INT8_REPORT=128 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id shadow128 \
   --targets 145:3035:112:300955 --threads 12 --top-repeats 1 --work-dir /opt/svp_shadow/d128 \
   --gen-bin /opt/svp_stack/local/bin/svp_gen_ntl930 --ram-limit-gb 148 2>&1 | tee /opt/svp_shadow/shadow128.log
python3 /opt/svp_work/int8_imma/shadow_gate.py /opt/svp_shadow/shadow128.log --expect-vecdim 128
# VECDIM=160（可选）：从 state/basis_pool 的 159 维预处理基 --resume-mat 直推 MSD 130，等 n=129 层出现 ≥20 行
# "[int8-shadow] n=129 VECDIM=160" 后终止这个专用测试进程（不是生产 pump），再
python3 /opt/svp_work/int8_imma/shadow_gate.py /opt/svp_shadow/shadow160.log --expect-vecdim 160 --min-true 1000
```

门禁同 7.2：`missed_by_int8 < 1%`（预期 ~0.1%）、`int8 ovf == 0`、`half_true ≥ 1000`。只要 `kat_check.py`/`shadow_gate.py` 不通过，就不要进入 MODE=1。

### 7.4 已知答案测试 KAT（两次运行，整卡约 6–8 小时）

```bash
# 节点：放进 tmux；结果目录 /opt/svp_kat_int8（不在 /opt/svp_work 下，daemon 不会把 3016 当成新纪录候选去提交）
tmux new -d -s kat_int8 'bash /opt/svp_work/int8_imma/kat_int8.sh run > /opt/svp_kat_int8.out 2>&1'
# 轮询（3–5 分钟一次）：
grep -E '^\[KAT|\[DONE #|WATCHER_RECORD_HIT' /opt/svp_kat_int8.out /opt/svp_kat_int8/mode*/solver.log | tail -n 8
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; free -g | head -2
# 结束后拉回本地并做权威验算（只读 tools/verify_vector.py + 本地官方格基副本）：
scp -r -F cluster/ssh_config Node-xx:/opt/svp_kat_int8 artifacts/kernel_patches/int8_imma/kat_runs/$(date +%Y%m%d)
bash artifacts/kernel_patches/int8_imma/kat_int8.sh verify artifacts/kernel_patches/int8_imma/kat_runs/<日期>
```

`kat_int8.sh run` 做的事：两次 `tools/remote_gpu_solver.py --targets 145:3035:120:300955 --threads 12 --top-repeats 2`（record 用我们破纪录**之前**的 3035，这样 RecordWatcher 会把 3016 记为命中；`record_live.json` 在工作目录及其父目录都不存在，不会被收紧），mode0 = 对照（`G6K_P_INT8_MODE=0`，或 `KAT_CONTROL_TREE=/opt/svp_stack/g6k-gpu` 用生产树），mode1 = `G6K_P_INT8_MODE=1`；每个进程启动 120 s 后记录 `/proc/<pid>/maps` 中的 `libG6K.so` 路径；结束后从 `live_status.json` 取 `best_vector_str`，写 `best_vector.txt`，然后调用 `kat_check.py` 做节点侧检查。`kat_int8.sh verify`（本地）再跑一遍 `kat_check.py`，这次带 `--verify-script tools/verify_vector.py --basis state/lattices/svpchallengedim145seed300955.txt`。

`kat_check.py` 判据（全部满足才 `KAT_INT8_RESULT: PASS`，退出 0）：

| 判据 | 内容 | 不满足 |
| --- | --- | --- |
| A 证据 | int8 日志含且只含 `[G6K_P_INT8] P-phase mode=1`；对照日志是 `mode=0` 或无 banner | FAIL |
| B 健康 | int8 日志无 `CUDA Error`/`Traceback`；`Result overflow` 行数 ≤ 对照 + 5 | FAIL |
| C 进度 | 把两份日志的逐迭代表按 `It==0` 切成筛法调用序列，公共前缀上第 k 次调用的 n 必须相同；n ≥ 100 的每次调用 `|It_int8 − It_ctrl| ≤ max(KAT_IT_TOL=1, ceil(KAT_IT_REL=0.10 · It_ctrl))`。同时报告逐层 `#replaced`、P、T、Qi 之和与 P/T 比值（不门禁） | FAIL |
| D 答案 | int8 运行的最优向量满足精确整数不等式 `4·Σv² < (2·3017−1)²`（即 ‖v‖ < 3016.5，整数范数 ≤ 3016）**且** `tools/verify_vector.py --record 3017` 退出 0（精确格成员） | 对照也没找到 → INCONCLUSIVE（退出 3，`KAT_REPEATS=3` 重跑）；对照找到而 int8 没找到 → FAIL；本地验算未执行 → 退出 4 |

为什么不用 `#replaced` 作门禁：MODE=1 的候选集相对 fp16 是"少 0.1% 漏检 + 多 0.6% 真对 + 未饱和期多出可插入的近尾候选"，所以逐迭代 `#replaced` **预期**略高于 fp16，而一层内的总插入数由饱和判据决定，两边都插到饱和为止。真正衡量"有没有丢归约"的是到饱和所需的迭代数（判据 C）和最终答案（判据 D）；`#replaced`、P、T 列在报告里给出用于计时对比（预期 P 列 ×0.62–0.67）。

### 7.5 n=132 计时（KAT 通过后）

在同一棵测试树上，用 159 维预处理基 `--resume-mat … --direct-msd --start-sieve-dim 132` 分别以 `G6K_P_INT8_MODE=0/1` 跑顶层若干迭代，比较 P 列与 T 列（预期 P 76 → 48–52 s）。这是计时试验，不是生产攻坚；生产树继续用 fp16，直到 KAT 与 n=132 shadow 都通过并由人确认切换。

---

## 8. 后续优化（本补丁未做）

1. **操作数 pack 加载**：用探针打印的 s8 片段寄存器布局，把 `load_matrix_sync` 换成每 lane 一次 `LDS.64` 的预排布局（同 fp16 的 `kernel_reorder`），省掉 shared 读的一半指令；预计 epilogue 外再省 5–8%。
2. **K=32 流水**：一级处理 32 列（2 个 mma），栅栏数减半。
3. **增广列（双编码 A≠B）**：VECDIM=160、n=132 有 28 列冗余，可把 `t_x` 以 7 个 int8 数字 + 常量列编进 A 侧、`t_y` 编进 B 侧，mma 直接输出 `acc − t_x − t_y`，epilogue 退化为 1 条 ISETP + 掩码（≈2 指令/元素），需要两份 int8 缓冲（仍只有 half 的 1×）。n≤146 可用。
4. **B 相 `kernel_bucketing` int8 化**：同样的 fp16 WMMA 内积结构，取 top-MH 时用 int32 比较；B=41 s 是第二大块。
5. **逐向量 2 的幂 scale**：`s_x = S·2^-k_x`，阈值 `A_x·2^k_y + A_y·2^k_x`（IMAD×2），σ 降到 ~1.1e-3，epilogue +1 指令/元素；收益存疑。
6. **块内 128 条结果上限计数器**：给 `save_result2` 的静默丢弃加一个原子计数并随 shadow 统计打印，把第 6 节第 3 条的盲区补上。
