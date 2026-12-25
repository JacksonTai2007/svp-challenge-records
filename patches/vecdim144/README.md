# vecdim144 — 为 G6K-GPU-Tensor 增加 VECDIM=144 内核实例

目标：筛维 n = 129..144（本战役三个节点的顶层筛维 129~134 全在其中）不再被填充到 VECDIM=160，
而使用 144 = 9 个 16 列 wmma 片段的专用内核，省掉 160/144 - 1 = 11.1% 的无效张量核内积、
10% 的 H2D/显存流量和 19% 的 mu_R GEMM。

本机（Windows，无 GPU/nvcc）**未编译、未运行 GPU**。所有结论来自源码阅读、宿主侧调度模拟
（`pipeline_sim.py`，已运行通过）和对补丁可应用性的验证（`git apply --check` 通过，应用结果与
工作副本逐字节一致）。节点上的编译与 A/B 实测步骤见第 6 节。

## 0. 交付物

| 文件 | 说明 |
| --- | --- |
| `./artifacts\kernel_patches\vecdim144\vecdim144.patch` | 统一 diff，路径相对 `g6k-gpu/` 根目录（`git apply` / `patch -p1`），含 3 个改动文件 + 2 个新文件 |
| `...\vecdim144\apply_edits.py` | 生成补丁的脚本：对原树副本做精确锚点替换，锚点数量不符即中止（可复现、可审计） |
| `...\vecdim144\pipeline_sim.py` | 片段流水线调度的宿主侧模拟：证明原调度在奇数片段数下错误、补丁调度对 R=3..12 全部正确 |
| `...\vecdim144\test_vecdim144.cpp` / `test_vecdim144.sh` | 节点上运行的 GPU-vs-CPU 精确参照测试（也随补丁加入 `cuda/`），覆盖 R/B/P 三条路径与 128/144/160 三种 VECDIM |
| 补丁工作副本 | `$TEMP/fable_patch_vecdim144\g6k-gpu`（原树 `...\fable_g6k_src\g6k-gpu` 未改动） |

## 1. 问题定位（为什么现在 n=129..144 在用 160）

- `cuda/GPUStreamGeneral.h:74` `n_to_vecdim(n) = ((n+31)/32)*32`，`kernel/gpu_sieve.cpp:672` 同一公式独立再算一遍
  （用于判断 VECDIM 变化时是否重建全部 `GPUStreamGeneral`）。
- `cuda/GPUStreamGeneral.cu` 中所有 `switch(VECDIM)` 只实例化 32/64/96/128/160。
- 两个主内核 `kernel_bucketing`、`kernel_triple_sieve` 的 K 维软件流水线每次迭代消费 2 个片段、预取 2 个片段，
  **隐含要求片段数 VECDIM/16 为偶数**（见第 3.3 节，144/16 = 9 为奇数，直接加 `case 144` 会产生错误候选并漏掉候选）。
- 四个按 warp 跨步归约的内核（`kernel_postprocess`、`kernel_recompute_len`、`kernel_check_len`、`kernel_recompute_uid`）
  用 `elmts = VECDIM/32` 覆盖坐标，144/32 = 4 会**丢掉坐标 128..143**（长度/uid 错误）。
- 两个 bdgl 分桶内核用 `total_h_stacks = VECDIM/32`，且 2-block 内核的协作 float4 装载要求 `8*VECDIM/8` 是 32 的倍数
  （`static_assert`），144 不满足。

## 2. 设计

1. **VECDIM 选择**（单一事实来源）：`n_to_vecdim` 改为 `n in 129..144 -> 144`，其余不变（64/96/128 向下，≥145 -> 160）；
   `gpu_sieve.cpp` 改为调用同一函数。否则 n=144->145 时 `gpu_sieve.cpp` 算出 160==160 不重建，而流对象仍是 144，会错。
2. **奇数片段流水线尾步**：把 r 循环上界改为 `row_frags_even = (row_frags/B)*B`，循环体一字不改；
   在循环后新增 `if constexpr (row_frags_even < row_frags)` 的尾步，单独消费最后一个片段并恢复循环不变量
   （`frags[0]=F'[0], cache[0]=F'[1], cache[1]=F'[2]`）。偶数 VECDIM（64/96/128/160）该分支不实例化，代码生成不变。
3. **归约内核**：`elmts = ceil(VECDIM/32)`，装载/累加加 `lane` 守卫 `WARP_SIZE*i + lane < VECDIM`；
   对 VECDIM%32==0 的实例守卫在展开后是编译期恒真，代码不变。
4. **bdgl**：`total_h_stacks = ceil(VECDIM/32)`（144 -> 5，2-block 的 `local_h_stacks = 3`，`D = 96`，与 160 相同，
   `kernel_bdgl_subbucketing<96>` 已存在）；2-block 协作装载改为 `cache_regs = ceil(total_float4/32)` + 尾寄存器守卫
   （`static_assert` 放宽为 `VECDIM % 8 == 0`）。1-block 哈希只支持 D ≤ 128（`kernel_bdgl_subbucketing` 的 `static_assert`），
   144 与 160 一样不支持——原来是 NDEBUG 下静默跳过内核启动（会留下陈旧的 `dev_indices`，后续越界写 `bucket[b_index]`），
   现在打印一条 `std::cerr` 错误再 `assert(false)`。
5. **调度点**：20 处 `case 160` 全部对应加 `case 144`（由脚本从 160 行复制生成，杜绝漏项）。
6. **Psflops 列**：`gpu_sieve.cpp` 的 `total_flops` 原用 `((n+31)/32)*32`，改为 `n_to_vecdim(n)`，否则 144 构建会把吞吐虚报 11%。

## 3. 精确改动清单（行号为原快照 `fable_g6k_src/g6k-gpu` 的行号）

### 3.1 `cuda/GPUStreamGeneral.h`
- L74-76 `n_to_vecdim`：`if (n > 128 and n <= 144) return 144;`，其余沿用 `((n+31)/32)*32`。

### 3.2 `kernel/gpu_sieve.cpp`
- L672 `gpu_general_smartInit`：`new_VECDIM = n_to_vecdim(n)`（原 `((n+31)/32)*32`）。
- L958 `total_flops += bsize² * ((n+31)/32)*32` -> `* n_to_vecdim(n)`。

### 3.3 `cuda/GPUStreamGeneral.cu` — 内核模板

| 内核（原行号） | 改动 |
| --- | --- |
| `kernel_postprocess<VECDIM,triple>` (L380-447) | `elmts=ceil(VECDIM/32)`；`B_yr_reg` 预载、pair 循环、triple 循环加 `lane` 守卫 |
| `kernel_recompute_len<VECDIM>` (L499-530) | 同上 |
| `kernel_check_len<VECDIM>` (L531-563，未被调用，保持一致) | 同上 |
| `kernel_recompute_uid<VECDIM>` (L566-607) | `elmts=ceil`；`reg_coeff` 预载守卫（否则读 `uid_coeffs[144..159]` 越界 128 B）；累加守卫（否则末向量读 `dev_X` 越界 15 个 short） |
| `kernel_bdgl_bucketing_1block` (L847-926) | `total_h_stacks=(VECDIM+31)/32`（64/96/128 结果不变；144 不实例化） |
| `kernel_bdgl_bucketing_2block` (L927-1093) | `total_h_stacks=ceil`；`total_float4/cache_regs/cache_tail`，三处装载/存储加 `WARP_SIZE*i+tx < total_float4` 守卫；`static_assert(VECDIM%8==0)` |
| `kernel_bucketing<VECDIM,MH>` (L1097-1380) | 循环上界 `row_frags_even`；循环后奇数尾步（b 侧矩阵 `bucket`） |
| `kernel_triple_sieve<VECDIM,TRIPLE>` (L1417-1700) | 循环上界 `row_frags_even`（`mat_type::row_frags`）；循环后奇数尾步（b 侧矩阵 `matrix`） |

流水线不变量与尾步（R = 片段数）：循环每次迭代 r 消费 F[r],F[r+1]，预取 F[(r+3)%R],F[(r+4)%R]，并在
`r+i+3 == R` 处把 b 块索引 `bid` 推进（R=9 时发生在 r=6,i=0）。偶数部分结束时状态为
`frags[0]=F[8], cache[0]=F'[0], cache[1]=F'[1]`（F' 为下一 b 块）。尾步：cache->shared，`__syncthreads`，
寄存器平移 `cache[0]<-cache[1]`，全局装载 `cache[1]<-F'[2]`（b 侧带 `bid<bid_end` 守卫），对 `frags[0]` 做 16 次
`mma_sync`，`frags[0]<-shared[1]`（=F'[0]），`__syncthreads`。`pipeline_sim.py` 输出：

```
R= 8 (VECDIM=128): orig=OK   patch=OK
R= 9 (VECDIM=144): orig=BAD  patch=OK     # 原调度：块 0 多累加 (F0 x 下一块 F'0)，块 1 起漏 F0、重复 F3
R=10 (VECDIM=160): orig=OK   patch=OK
exit 0
```

### 3.4 `cuda/GPUStreamGeneral.cu` — 20 处 `switch(VECDIM)` 调度点

| 函数 | 原行号 | 新增 |
| --- | --- | --- |
| `reorder()` | L2264-2277 | `case 144: kernel_reorder<144>` |
| `B_launch_kernel()` bgj1，multi_bucket 1/2/4/8/16 | L2396/2412/2428/2444/2460 | `kernel_bucketing<144,MH>` ×5 |
| `B_launch_kernel()` bdgl 1-block，MH 1/2/4/8/16 | L2493/2499/2505/2511/2517 | `case 144: case 160:` 打印错误 + `assert(false)` ×5 |
| `B_launch_kernel()` bdgl 2-block，MH 1/2/4/8/16 | L2527/2533/2539/2545/2551 | `kernel_bdgl_bucketing_2block<144,MH>` ×5 |
| `P_launch_kernel()` 主分支 | L2706-2764 | `kernel_triple_sieve<144,true/false>` + `kernel_postprocess<144,true/false>` |
| `P_launch_kernel()` lift 分支 | L2788-2806 | `kernel_postprocess<144,false>` |
| `E_launch_kernel()` | L2957-2975 | `kernel_recompute_len<144>` + `kernel_recompute_uid<144>` |
| `R_launch_kernel()` | L3036-3054 | 同上 |

新增实例共 18 个内核（bucketing 5、bdgl2 5、triple_sieve 2、postprocess 3、reorder 1、recompute 2），
`GPUStreamGeneral.cu` 的 nvcc 编译时间预计 +15~20%。

### 3.5 逐项核对的 VECDIM 相关约束（144 全部满足）

- `row_matrix<DIM>`：`static_assert(row_frags*16 == DIM)` -> 9×16=144。`afrag_float4_size=1`，16 行块 = 9 个连续片段包。
- `wmma::load_matrix_sync` 要求 ldm 为 8 的倍数（144=18×8）且指针 32 字节对齐：行块偏移 `rowid*288 B`（rowid 为 16 的倍数 -> 4608 的倍数）、片段偏移 `i*32 B`；`cudaMalloc` 基址 256 B 对齐。
- 转换内核（`kernel_X_to_X{half,float}*`、`kernel_float_to_half`）按 float4=8 个 short/half 处理一行 32 个向量：要求 VECDIM%8==0；`k/VECDIM` 的行号推导也只需 8 | VECDIM。
- `kernel_bucketing/kernel_triple_sieve` 的共享内存/寄存器用量与 VECDIM 无关（`shared_afrags[2][256]`、`shared_bfrags[2][512]` float4，`cfrags[4][4]`），`__launch_bounds__(256,1)` 不变。
- cuBLAS `Sgemm(m=k=lda=ldb=ldc=VECDIM)` 任意正整数均可。
- 缓冲区全按 VECDIM 分配（`Xsize=VECDIM*VECNUM`、`Bsize`、`mu_R_size=VECDIM²`）；`global_init` 断言 `VECDIM²+VECDIM <= VECNUM`：20880 ≤ 65536。
- `send_X_range` 从 `Entry::x`（`std::array<ZT,MAX_SIEVING_DIM>`）拷贝 `VECDIM` 个 short：生产标志 `-DMAX_SIEVING_DIM=144` 时 144 刚好不越界；
  （快照里 `Makefile.local` 写的是 160，两种都兼容。）顺带消除了当前 160 构建在 MAX_SIEVING_DIM=144 下每向量越过 `x` 末尾多读 32 字节的未定义行为——
  这些垃圾坐标被 `mu_R`/`uid_coeffs` 的零行乘掉所以没有污染结果，但属于 UB 且多传 32 B/向量。
- Cython/Python 侧（`g6k/*.pyx`、`decl.pxd`、`siever_params.pyx`）不含任何 VECDIM 依赖（grep 仅在已编译 `.so` 里命中字符串）；
  `GPUStreamGeneral.h` 的成员 `const int VECDIM` 由构造函数计算，无需改头文件其它部分。
- `cuda/bench_sieving.cpp`、`bench_quality.cpp` 不自行 `switch(VECDIM)`，经 `GPUStreamGeneral` 调度；`bench_sieving` 硬编码 n=160，不受影响。
- `if constexpr`/`static_assert` 需 C++17：`kernel/Makefile` 对 nvcc 传 `-std=c++17`。`const int B = 2` 可用于常量表达式（原码已有 `static_assert(B==2)`）。
- `Entry::x` 在 `[n, MAX_SIEVING_DIM)` 为 0（`db.inl:112/125`、`control.cpp:330-388` 均 `std::fill`），且即使非零也被 `mu_R` 零行吸收。

## 4. 预期收益（有数字，节点实测前为估计）

设测得的顶层迭代 n=132：B ≈ 41 s，P ≈ 76 s，Qi 4~28 s，T ≈ 125 s；P 相 GPU 在 FP16 张量峰值的 70~84%（MMA 主导）。

| 成分 | 160 -> 144 | 说明 |
| --- | --- | --- |
| `kernel_triple_sieve` MMA 工作量 | -10.0% | 9 个片段 vs 10 个；FP16 累加链更短 |
| 每块 5 个同步阶段不变（4 满 + 1 尾） | 效率约 -1% | 尾步 16 次 mma 要摊同样的 shared/sync 开销；估算 (144+4.75o)/(160+5o)≈0.91，o 为阶段固定开销 |
| mu_R GEMM（VECDIM² /向量） | -19% | P 相和 B 相都有 |
| H2D、`X_to_Xfloat*`、`float_to_half`、`reorder`、主机 memcpy | -10% | 288 B vs 320 B / 向量 |
| `kernel_postprocess`、`prepare_len_and_ips`、CPU 队列插入 | 0 | ceil(144/32)=ceil(160/32)=5 |

- **P 相**：≈ -8~-9%（76 s -> 69~70 s）。
- **B 相**：GPU 部分 -9%，但 B 列还含 CPU 侧 gather/merge；整体 -5~-9%（41 s -> 37~39 s）。
- **T（n=132）**：≈ -6~-8%（125 s -> 115~118 s）；迭代次数不变（候选集几乎相同），即每个 n=132 筛段墙钟 -6~-8%。
- **n=140**：同样 160->144，P 相占比更大，T 预计 -7~-9%。
- n=129..134 的"理论浪费"从 160/n-1 = 18~24% 降到 144/n-1 = 7~12%，剩余是 16 列粒度的必然填充（WMMA 片段宽 16，128 与 160 之间只有 144 一个可选值）。
- Psflops 列：补丁后按真实宽度 144 计，**预期数值与 160 构建持平（108~131 TMAC/s），而 P 时间下降**；若未改公式会显示虚高 +11%。
- 显存：每流缓冲 -10%（80 GB 卡上无关紧要）；主机 RAM 不变。

## 5. 风险与未验证项（诚实清单）

1. **未在本机编译**。最可能的编译风险点：尾步中的 `if constexpr` + `static_assert`（CUDA 13 / C++17 支持）；
   `afrags_cache[0][j].w[0] = afrags_cache[1][j].w[0]` 的 union float4 拷贝（与原码 shared<->reg 写法相同）。
   若 nvcc 报 `row_frags`/`row_frags_even` 相关错误，可改成 `static constexpr`/直接写 `VECDIM/16`。
2. **寄存器/溢出**：144 实例的活跃寄存器与 160 相同；尾步不增加活跃量。节点上用
   `cuobjdump --dump-resource-usage cuda/GPUStreamGeneral.o | grep -A2 kernel_triple_sieveILi144` 确认 spill 为 0。
3. **尾步正确性**只由宿主模拟证明，GPU 上须由 `test_vecdim144` 的 P 测试（暴力参照 + 逐候选长度校验）确认。
4. **bdgl 路径只做了编译级推理**，`test_vecdim144` 只测 bgj1（生产默认 `gpu_bucketer=bgj1`，且 `gpu_triple=true` 只允许 bgj1）。
   若将来用 bdgl，需补 bdgl 测试或跑 `bench_quality`。bdgl 1-block 对 VECDIM≥144 仍不支持，现在会报错而非静默。
5. **行为变化点**：VECDIM 重建边界从 {129} 变为 {129, 145}（pump 跨越 144/145 时多一次几秒的流重建）；
   Psflops 公式语义变化（见第 4 节）。
6. **预存在、未触碰**：VECDIM=32（R=2）的 bid 循环永不推进（GPU 死循环），筛维 ≤32 不会走 GPU；
   `kernel_check_len` 无调用点；bdgl 1-block 在 NDEBUG 下原本静默跳过。
7. 候选集与 160 构建**不是**逐位相同：cuBLAS 对 k=144 与 k=160 可能选择不同分块，YR 的 FP32 舍入会有个别 ulp 差异，
   再经 FP16 后极少数边界候选会翻转；统计量（#Ql/#Q2/#nondup/#replaced）应在噪声内一致。

## 6. 节点编译与测试步骤（Node-06 编译母机，再分发）

```bash
# 0) 备份与应用（树在 /opt/svp_stack/g6k-gpu，kernel/Makefile 的 rpath 写死了该路径）
cd /opt/svp_stack && cp -a g6k-gpu g6k-gpu.bak_vecdim160
cd /opt/svp_stack/g6k-gpu
git apply --check /path/to/vecdim144.patch && git apply /path/to/vecdim144.patch   # 或 patch -p1 < vecdim144.patch
grep -n "n <= 144" cuda/GPUStreamGeneral.h          # 确认 n_to_vecdim 已改
grep -c "case 144" cuda/GPUStreamGeneral.cu          # 应为 20

# 1) 构建（Makefile.local 不改：EXTRAFLAGS 与原生产一致，MAX_SIEVING_DIM=144 或 160 均可）
make -C kernel clean && make -C kernel -j12 2>&1 | tee /tmp/build_vecdim144.log
python setup.py build_ext --inplace -j12
cuobjdump --dump-resource-usage cuda/GPUStreamGeneral.o | grep -A2 -E "kernel_(triple_sieve|bucketing)ILi144" | head -40
#    期望：REG <= 255 且 "spill stores 0 / spill loads 0"，与 ILi160 实例同量级

# 2) 单元测试（GPU vs CPU 精确参照；无 GPU 任务占用时跑，约 1~2 分钟）
cd cuda && chmod +x test_vecdim144.sh && ./test_vecdim144.sh            # 默认 n = 128 132 140 144 150
#    期望每个 n：[R] bad len = 0, bad uid = 0；[B] bad choice/ip value/sign = 0；
#    [P] missing definite = 0, garbage = 0, max rel len error ~1e-6；最后 "TOTAL failed checks: 0"
#    （MAX_SIEVING_DIM=144 时 n=150 显示 skipped）
./test_vecdim144.sh --bench 128 132 144 150
#    期望 P pipeline ms/bucket 大致按 VECDIM 128:144:160 = 8:9:10 变化（n=132 与 n=144 相近）

# 3) 集成 A/B（同一基、同一 seed、n=132、20 次迭代；只改 .so，不改任何参数）
#    - 旧构建：/opt/svp_stack/g6k-gpu.bak_vecdim160 的 g6k/*.so 与 kernel/libG6K.so
#    - 新构建：/opt/svp_stack/g6k-gpu
#    用同一 state/checkpoints 下的约化基各跑 20 次顶层迭代，采集 stderr 中
#    "n It #B Bsize Bvar A/S lenbound s.i.len #Ql #Q2 #Q3 #nondup #replaced | L B P Qi T Psflops" 行：
#    a. 取 It>=2 的 B、P、T 均值：期望 P -8~-9%、B -5~-9%、T -6~-8%；Psflops 与旧构建持平；
#    b. #Ql/#Q2/#nondup/#replaced 与旧构建在 ±5% 噪声内一致（候选不多不少）；
#    c. stderr 不出现 "Result overflow" / "Wrong gpu length" / "Close to overflow"；
#    d. 同时在 n=128（VECDIM 128，代码路径应完全不变）跑 5 次迭代作为回归对照：各列应与旧构建一致。
# 4) 通过后：按 AGENTS.md 流程重新打包 colab_sm80_cuda13_bundle.tar.gz，分发 Node-01/05；
#    把 A/B 数字记入 state/MEMORY.md / state/experiments.jsonl（本补丁未触碰 cluster/ state/ tools/）。
```

回滚：`cd /opt/svp_stack && rm -rf g6k-gpu && mv g6k-gpu.bak_vecdim160 g6k-gpu`（或 `git apply -R vecdim144.patch` 后重编）。

## 7. 本机已做的验证

- `apply_edits.py`：对原树副本应用，所有锚点唯一命中；20 个 `case 160` 调度点全部识别。
- `vecdim144.patch`：对另一份原树副本 `git apply --check` 与 `git apply` 成功，结果与工作副本 `diff -r` 无差异。
- `pipeline_sim.py`：R=3..12 全部 `patch=OK`，奇数 R 的 `orig=BAD` 重现了原调度缺陷（exit 0）。
- `test_vecdim144.cpp`：只做了与头文件 API 的逐项对照（构造函数、`B_init/B_send_data/B_launch_kernel/B_receive_data`、
  `P_*`、`R_*` 签名与调用顺序同 `kernel/gpu_sieve.cpp`、`cuda/bench_sieving.cpp`），未编译；若节点编译报错，
  预期是小的类型/包含问题，不影响补丁本身。
