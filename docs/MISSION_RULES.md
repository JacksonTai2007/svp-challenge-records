# SVP Challenge Hall of Fame Mission Rules (`AGENTS.md`)

## 0. 使命与终极停止条件 (Mission & Terminal Condition)
- **目标**：冲击国际密码学公开基准赛 [SVP Challenge Hall of Fame](https://www.latticechallenge.org/svp-challenge/index.php)。
- **终极停止条件**：只有当本地 `state/hall_of_fame_ready/` 目录下至少产出 **2 个不同维度** 的破纪录向量报告（`WIN_dim{n}_seed{s}_norm{norm}_node{id}.txt`），且全部通过本地只读脚本 `tools/verify_vector.py` 严格数学验算（返回 `exit code 0`），并在生成报告前二次刷新官网榜单确认纪录仍有效后，才允许结束总任务。在此之前必须依靠本地 `state/` 文件状态机持续循环推进。

## 1. 三卡云端算力集群硬件铁律 (Cluster Hardware Specs)
三个独立 Google Colab Python 3 GPU 会话（显存与内存彼此独立不合并；宿主机均为 Intel Xeon @ 2.20GHz, 12 vCPU [6C/12T], NVIDIA Driver 580.82.07, CUDA 13.0）：

| 节点代号 | 角色定位 | GPU 型号与显存 | 系统内存 (RAM) | 磁盘与高速本地盘 | 算力余额与费率 | 核心目标赛道 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Node-01** | 攻坚与配方验证节点 (83.5GiB) | NVIDIA A100-SXM4-40GB (40960 MiB) | 83.5 GiB | 235.7 GB Disk | ~4382 CU (~9.59 CU/h) | **145 ~ 159 维** 对手 `dh_dim=28` 配方攻坚与快攻破榜 (`db_limit = N(125), MSD <= 129`) |
| **Node-05** | 接力与中段节点 (83.5GiB) | NVIDIA A100-SXM4-40GB (40960 MiB) | 83.5 GiB | 235.7 GB Disk | ~2500 CU (~9.59 CU/h) | **151 ~ 163 维** 中段攻坚与 `d <= 124..128` 接力基约化 (`db_limit = N(125)`) |
| **Node-06** | 主力深潜旗舰节点 (167.1GiB) | NVIDIA A100-SXM4-80GB (81920 MiB) | 167.1 GiB | 235.7 GB Disk + 368.0 GB Local Scratch (`/mnt/local-scratch` NVMe) | ~2499 CU (~13.1 CU/h) | **159 ~ 166 维** 高 `Approx. Factor` 前 50 薄弱维度深度 GPU Sieving (`db_limit = N(130), MSD <= 134`) |

## 2. 不可逾越的技术红线 (Non-Negotiable Technical Red Lines)

### 2.1 官方格基一致性红线（NTL < 9.4 PRNG）
- SVP Challenge 官方格基于 **NTL < 9.4**（如 `ntl-9.3.0`）的旧版伪随机数生成器（PRNG）。
- **严禁**使用现代 Linux 发行版默认 `apt` 安装的 NTL 10/11 生成挑战矩阵（会产生完全错误的格基，导致提交作废）。
- 所有格基必须通过 `tools/fetch_lattice.py` 直接请求官网在线生成器 `https://www.latticechallenge.org/svp-challenge/generator.php` 拉取（或由经 `dim=140, seed=0` 官方示例文件 100% 元素级一致性校验通过的 `ntl-9.3.0` 隔离二进制生成）。

### 2.2 防幻觉只读数学审计官 (`tools/verify_vector.py`)
- 必须对候选短向量 $\mathbf{v} \in \mathbb{Z}^n$ 执行三项严格精确检验：
  1. 非零检查与精确维度 $n$ 校验；
  2. Python 大整数精确计算 $\lVert \mathbf{v} \rVert_2^2 = \sum_{i=1}^n v_i^2$，确认按官网整数欧氏范数标准严格破纪录，且满足防舍入争议安全边界 $\sqrt{\sum v_i^2} < \text{record} - 0.5$（等价于 $4\sum v_i^2 < (2\cdot\text{record} - 1)^2$ 的纯大整数不等式）；
  3. 精确有理数/整数线性代数求解 $\mathbf{x}\mathbf{B} = \mathbf{v}$（如 `sympy.Matrix` 精确 `LUsolve` 或整数 HNF/伴随矩阵精确求解，**严禁使用存在浮点舍入误差的 `numpy.linalg.solve`**），验证 $\mathbf{x} \in \mathbb{Z}^n$ 全部分量均为严格整数。
- `tools/verify_vector.py` 自测通过后立即设为只读属性锁死（`chmod 444` / Windows `IsReadOnly = True`），后续任何阶段严禁篡改。

### 2.3 CPU 线程纪律与 CUDA 13.0 + Ampere (`sm_80`) 架构压榨
- **CPU 线程上限**：宿主机为 6C/12T Xeon @ 2.20GHz。所有编译任务固定 `-j12`，运行期 CPU 筛法辅助线程严格限制在 `10 ~ 12` 线程以内，严禁超开线程引发上下文切换抖动；核心内积与归约计算必须全部卸载至 A100 Tensor Core。
- **单母机编译复用**：统一在 **Node-06** 完成 `fplll`、`fpylll` 与 `WvanWoerden/G6K-GPU-Tensor` 编译，修复全部 CUDA 13.0 / 新版 GCC 兼容性问题，强制开启 `-O3 -march=native` 与 `-gencode arch=compute_80,code=sm_80`。
- **持久化打包分发**：Node-06 通过 115 维与 130 维基准测速后，打包为 `colab_sm80_cuda13_bundle.tar.gz` 拉回本地 `artifacts/` 永久备份，并分发至 **Node-01** 与 **Node-05** 的 368GB 高速 Local Scratch 盘运行。

### 2.4 非阻塞监控、防 OOM 守护与 24h 热迁移
- **严禁阻塞 SSH**：所有长耗时筛法与海选任务必须通过远端后台守护（`tmux` / `nohup`）异步执行，本地控制器以非阻塞方式每 3~5 分钟轮询日志、`nvidia-smi` 显存水位与系统 RAM 水位，并追加记录至 `state/experiments.jsonl`。
- **90% RAM 熔断保护**：当 Node-01/05 系统 RAM > 150 GB 或 Node-06 系统 RAM > 75 GB 时，自动下调 `max_sieving_dim` 或切换低内存分桶参数，严防 Linux OOM Killer 杀死长跑进程。
- **22h 检查点热备份**：记录各 Colab 节点启动时间，运行满 22 小时前主动将中间约化基（Reduced Basis `.mat` / G6K dump）拉回本地 `state/checkpoints/` 存档，无缝衔接新会话。

## 3. 目录与状态机契约 (Directory & State Machine Contract)
- `tools/sync_leaderboard.py`：实时抓取 `halloffame.php`，更新 `state/leaderboard_targets.json`。
- `tools/fetch_lattice.py`：官网 `generator.php` 格基拉取与官方样例 100% 元素级对齐校验。
- `tools/verify_vector.py`：**只读锁死**的精确整数格成员与破纪录范数验算器。
- `cluster/bootstrap_colab_node.py` & `cluster/nodes.json`：三节点免注册隧道接入、SSH 密钥管理与异步指令调度。
- `state/leaderboard_targets.json`：130~175 维实时世界纪录靶表。
- `state/priority_seeds.json`：Node-06 几何先知海选产出的高潜力极品 Seed 队列。
- `state/MEMORY.md`：三卡梯度选靶策略、作战日志与参数演化记忆。
- `state/experiments.jsonl`：集群心跳、VRAM/RAM 水位与最短向量范数时序流水。
- `state/hall_of_fame_ready/`：通过 `verify_vector.py` 验算的官网标准提交档案。
