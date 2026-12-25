# qi_overlap：把 Qi（queue-insert）阶段藏进 P 阶段的 GPU 工作后面

目标引擎：WvanWoerden/G6K-GPU-Tensor（`kernel/gpu_sieve.cpp`，`Siever::gpu_sieve()` 的 `while(!saturated)` 主循环）。
本目录交付：

| 文件 | 说明 |
| --- | --- |
| `qi_overlap.patch` | 统一 diff（`git diff --no-index` 生成，路径相对 g6k-gpu 根目录，LF 行尾，`git apply` / `patch -p1` 均可） |
| `patched/kernel/gpu_sieve.cpp`、`patched/kernel/siever.h` | 打完补丁后的完整文件（只读参考，与 patch 等价，本机已做 round-trip 校验） |
| `apply_and_build.sh` | 节点侧：**把生产树复制到独立目录**（默认 `/opt/svp_stack/g6k-gpu-qi`）→ 改写副本里硬编码的 rpath → 应用补丁 → 用现有 `Makefile.local` 重编 → 校验加载的是副本。**不改生产树、不替换生产 `.so`** |
| `bench_qi_overlap.py` | 节点侧 A/B + 已知答案（KAT）驱动：同一基、同一随机种子，`--mode legacy|overlap`（必填）跑一个完整 pump；`--expect-norm-le` 判定结果范数，`--expect-g6k-dir` 保证加载的是测试树，`--param` 拼写错误直接中止 |
| `parse_gpu_sieve_log.py` | `log`：按固定列宽解析逐迭代表格（9 位数字粘连列也能精确切开，解析失败的表格行会被计数并打印）；`compare`：legacy vs overlap 按 n 对比 + 第 9.9 节停止规则；`dmon`：GPU 占空比；`selftest`：解析器自检 |

本机（Windows）没有 nvcc / gcc，**补丁没有被编译过**，编译正确性靠逐条读代码论证（第 7 节）。补丁已在本机做过 round-trip 验证：`qi_overlap.patch` 分别用 `git apply` 与 `patch -p1` 应用到原始快照的干净副本后，与手工编辑副本 `diff -r` 完全一致；`parse_gpu_sieve_log.py selftest` 全部通过，并在真实日志 `state/int8_reg/int8_135_crash_campaign.log` 上解析 243 行、0 行丢弃。

---

## 1. 结论先行

- **做法**：不再在 P 阶段之后单独跑一个纯 CPU 的 Qi 阶段，而是让每个 P 工作线程在收到自己某个 bucket 的 GPU 结果之后，**立刻**把候选向量物化（`compute_x` → `insert_uid` → 精确长度 → otf-lift）并提交进**只属于自己**的 cdb 尾部槽位（残差类 `{cdb.size()-1-t_id - k*threads}`，与原 `gpu_insert_queue()` 的划分完全一样）。此时 GPU 正在算其他 11 个线程的 bucket，所以这部分 CPU 工作被 GPU 工作遮盖。
- **算法语义不变**：lenbound、A、bucket 选择、saturation 判定、排序、lift 逻辑、kernel 代码、Python 接口全部不变；每轮迭代可插入上限（`max_peak_results/threads`）、候选收集上限（`3*max_peak_results`）、批大小（4096）与原来一致。变化只有两点：候选被挑选的**顺序**（原来从每线程队列尾部倒着取，现在按到达顺序）和插入发生的**时间**（P 内而不是 P 后）。
- **安全性**：P 阶段期间没有任何代码读 cdb（P 通过 `bucket.indices` 读 db），每个 cdb 尾槽只有一个线程写；db 条目的并发读写只会产生"撕裂读"，而撕裂读出来的 x 仍是整数向量即仍是格向量，所有候选都从读到的 x 重新算精确长度和 uid 再比较，`lift_and_replace_best_lift` 也会先重算精确长度才记录——所以撕裂读只浪费算力，不会污染 db/cdb/最优 lift。uid 哈希表在 P 内的所有访问改为带锁（`check_uid` 替代 `check_uid_unsafe`），因为 `phmap::flat_hash_set` 插入可能 rehash。
- **预期收益**（n=132 典型迭代 B≈41 s、P≈76 s、Qi 4~28 s、T≈125 s）：Qi 列降到 ≈0，P 列增加 0~30% 的原 Qi 时间，**T 降低 5%~20%，典型 8%~12%**；整轮 GPU 占空比提高约 5~10 个百分点；候选队列峰值内存在 n=132 下从约 1.7 GB 降到 <30 MB。**最坏情况**（P 内 CPU 预算被吃满，见第 6 节）收益趋近 0；"不会变慢"是按预算推出的合理预期，**尚未被实测证明**，第 9.9 节给了明确的停止规则。
- **默认关闭、运行时切换**：`G6K_QI_OVERLAP=1` 才启用新路径；未设置 / `0` / 非数字 → 原路径。同一二进制即可 A/B；A/B 与 KAT 通过之前不建议改默认值。
- **顺手修复**：`gpu_sieve_replace()` 在线程耗尽 cdb 槽位（`i_index < threads`，实践中几乎不会发生）时会丢弃剩余事务却不释放它们已占的 uid，导致哈希表多出不在 db 中的 uid（违反 siever.h 不变量 (e)）；补丁在丢弃前 `erase_uid`。两种模式都受益。
- **部署前置条件（新增，重要）**：生产节点当前部署的 `libG6K.so` 带有**只存在于二进制里**的 hugepage `madvise(MADV_HUGEPAGE)` 补丁（`artifacts/g6k_m144_so.tar.gz`，md5 `f489242dbae9`，`madvise` 引用 2 处）；源码树里没有 `madvise`（快照 `grep -rn madvise kernel cuda` 为空）。任何从源码重编的 `.so`（含本补丁）都会失去 THP（`AnonHugePages=0`）。因此本目录的产物**只用于独立副本里的 A/B / KAT**，不得覆盖生产 `.so`；真正部署需要先把 THP 改动落回源码（见第 8、9.10 节）。

---

## 2. 现状分析（读代码得到的事实）

主循环每轮：

```
L : lenbound = min(cdb[size - max_results].len, max_lenbound)，A = #{len < 1.1*lenbound}      （需要 cdb 已排序）
B : bgj1 选 bucket center（读写 cdb[].bucket_center_count）→ gpu_bucketing：按 cdb 顺序 gather db[cdb[i].i].x 送 GPU
P : gpu_processing：每线程轮流处理 bucket b ≡ t_id (mod threads)，P_send_data 按 bucket.indices（db 下标）gather x/len
    → kernel → P_receive_data 得到 Qtuple(i,j[,b],len,sign) → check_uid_unsafe 去重 → gpu_sieve_lift 处理 lift 候选
Qi: gpu_insert_queue：每线程从自己队列尾部取候选，4096 一批：compute_x / insert_uid / recompute_len(+otf lift) → transaction_db
    → gpu_sieve_replace 写入自己的 cdb 尾槽（残差类划分，线程间无写冲突）；sorted_until = min(min_i_index)
   parallel_sort_cdb()；saturation 判定；打印一行统计
```

Qi 的每条候选成本：`compute_x`（n 次加法，2 次随机 db 读）+ `compute_uid`（n 次 MAC）+ `insert_uid`（锁 + 哈希插入）+ `recompute_data_for_entry<recompute_len|consider_otf_lift>`（n²/2 ≈ 8.7K 次 double MAC，n=132）+ 多数候选还会 `lift_and_compare`（≈(l-ll)·n 次 MAC）+ 一次 370 B 的随机 db 写 + `erase_uid` + deque 分配，合计约 3~8 µs/条。**注意这笔成本由每个通过 `insert_uid` 的候选承担（`#nondup`），而不只是最终被接受的 `#replaced`**：`gpu_sieve_replace_in_db` 比较长度失败的候选同样已经物化完毕。n=132 时 `max_peak_results = 0.1·366M ≈ 36.6M`，按 12 线程算 36.6M × 5 µs / 12 ≈ 15 s，与实测 Qi 4~28 s 一致——这段时间 GPU 完全空闲。

关键观察（任务里要求核实的）：

1. **任何整数向量 x 都是格向量**（x·B）。gather（`send_X_range` 里 `memcpy(db[dbi].x)`）、`compute_x`、`gpu_sieve_lift` 若读到正被替换的条目，得到的是旧/新坐标混合的整数向量，仍是格向量。
2. **每个候选插入前都在 CPU 上从它实际读到的 x 重算精确长度和 uid**（`gpu_sieve_delayed_replace`：`new_entry.x = compute_x(q)`，`uid = compute_uid(new_entry.x)`，`recompute_data_for_entry<recompute_len>` 把 `e.len` 清零后重算），再在 `gpu_sieve_replace_in_db` 里和 `cdb[slot].len` 比较。GPU 给的 `q.len` 只是筛选用的估计值。
3. **lift 记录也有精确重算**：`lift_and_replace_best_lift()`（control.cpp:515）在加锁写 `best_lifts_so_far` 前用 `full_muT/full_rr` 重算 `len_precise`，所以撕裂读不可能让 `goal_r0` 提前误判。
4. **uid 哈希表**是 `phmap::flat_hash_set`（开放寻址），`check_uid_unsafe` 无锁读，和并发 `insert_uid` 的 rehash 撞上会读到已释放内存——原代码 P 与 Qi 串行所以无事，一旦并发必须换成带锁的 `check_uid`。
5. **cdb 在 P 阶段无人读**：P 只用 `buckets[b].indices/ips/b_db_index/b_len`（B 阶段 merge 时已从 cdb 抄出），`cdb[slot].i`（cdb→db 双射）在整个 gpu_sieve 内从不改变。

---

## 3. 设计选型

### 3.1 被否决：跨迭代后台 Qi（迭代 k 的 transaction_db 在迭代 k+1 的 B/P 期间后台提交）

- 迭代 k+1 的 L 阶段（`cdb[cdb.size()-max_results].len`、`lower_bound` 求 A、`max_results = min(1.5·last_nr_results, …)`）和 saturation 判定都要求"迭代 k 的插入已提交且 cdb 已重排"。后台提交意味着 lenbound/A/saturation 要么用一轮之前的陈旧状态（改变收敛行为，saturation 晚一轮发现，每个 pump 步多跑一轮 ≈ 把收益吃掉），要么必须在 L 前 join——那就没有重叠可言。
- B 阶段按 cdb 位置顺序 gather，并读写 `cdb[].bucket_center_count`、读 `cdb[center].len`；后台 Qi 同时写 cdb 尾部的 `len/bucket_center_count`，且提交完成后还要 `parallel_sort_cdb()`——排序会 `cdb.swap(cdb_tmp_copy)`，而 `GPUStreamGeneral::bind()` 持有的是 `cdb.data()` 裸指针（GPUStreamGeneral.h:99，.cu:2049），B 阶段进行中换底层缓冲区会让 GPU 流读到旧缓冲。要安全就得在 B 前 join，于是只能重叠 L（几乎为 0）。
- 一轮之内 A ≈ db.size()（lenbound 不被 max_lenbound 截断时 A/S≈1），插入区与 bucketing 读区重叠，无法用"区间不相交"论证。

### 3.2 采用：Qi 折叠进 P（"materialize-and-commit per bucket"）

- 不跨迭代：每轮的插入在该轮 P 结束时全部完成，`sorted_until`、统计、排序、saturation 判定与原流程在**同一时间点**、用**同一状态**计算。
- 线程/槽位划分与原 `gpu_insert_queue` 完全相同（`threads = min(params.threads, nr_buckets)`，第 t 个 P 线程拥有 `cdb.size()-1-t - k·threads`）。
- 内存有界：每线程 transaction_db ≤ 4096 条（与原来相同）；候选队列随到随清，峰值从最多 `3·max_peak_results` 条降到每线程一个 bucket 的结果量。
- 收益上限 = 整个 Qi；代价 = P 内每线程多做一些 CPU 工作，GPU 是否因此饿死见第 6 节预算。

另一个考虑过的变体——"P 内只物化、P 后统一提交"——被否决：n=132 下物化条目 ≤ 36.6M × 370 B ≈ 13.5 GB，167 GiB 主机在 db=366M 时已接近上限（这正是 db 被钉在 N(130) 的原因）。

---

## 4. 改动清单（精确到函数）

### `kernel/siever.h`

1. 新增 `#include <deque>`（声明里用到 `std::deque<Entry>`，原来靠间接包含）。
2. `class Siever` 私有区新增嵌套结构 `GpuInsertState`：`transaction_db`（deque<Entry>）、`min_i_index`、`insert_cap`、`inserted`、`materialized`、`consumed_pairs`、`consumed_triples`。
3. `gpu_processing_task(...)` / `gpu_processing(...)` 末尾各加一个默认为 `nullptr` 的参数（`GpuInsertState*` / `std::vector<GpuInsertState>*`），为空即原行为。
4. 新增声明 `gpu_insert_queue_overlapped(t_id, threads, queues&, GpuInsertState&)` 与 `gpu_insert_queue_finalize(threads, std::vector<queues>&, std::vector<GpuInsertState>&)`。

### `kernel/gpu_sieve.cpp`

| 位置 | 改动 |
| --- | --- |
| 头部 | `#include <cstdlib>`（`std::getenv/std::atoi`） |
| `gpu_processing_task` | 新参数 `ins`；`locked_check = (ins != nullptr)`；两处去重预过滤改为 `locked_check ? check_uid : check_uid_unsafe`；每个 bucket 在 `gpu_sieve_lift` 之后调用 `gpu_insert_queue_overlapped`；"已收集候选数 > max_results 则 break" 的判据改为"已消费 + 队列剩余"（队列被持续清空，所以要把消费掉的计入，和原判据等价）；末尾 `P_receive_data(true)` 批次的 lift 之后再 drain 一次 |
| `gpu_processing` | 透传 `ins`，lambda 里给第 t 个线程 `&(*ins)[t_id]` |
| `gpu_sieve_replace` | 丢弃剩余事务前 `uid_hash_table.erase_uid(e.uid)`（见第 1 节"顺手修复"） |
| 新增 `GPU_QI_BATCH = 4096` | 与原 `gpu_sieve_queue_to_entry(..., 4096)` 一致 |
| 新增 `gpu_qi_overlap_enabled()` | 读一次 `G6K_QI_OVERLAP`（函数内 `static const bool`）：**未设置 / `atoi` 为 0（含 `0`、空串、非数字）→ OFF（原路径，默认）；非 0 整数 → ON**。本轮审阅后由"默认 ON"改为"默认 OFF（opt-in）" |
| 新增 `gpu_insert_queue_overlapped` | `while 队列非空：若 inserted ≥ insert_cap 则丢弃剩余（计入 consumed）并返回；否则 gpu_sieve_queue_to_entry(…, 4096) → 统计 consumed/materialized → gpu_sieve_replace → inserted = ((size-1-t_id) - min_i_index)/threads` |
| 新增 `gpu_insert_queue_finalize` | 汇总 `gpu_stats_inserted`（= Σ inserted）、`gpu_stats_nonduplicates`（= Σ materialized）、`sorted_until = min(min_i_index)`，清空队列 |
| `gpu_sieve()` | `const bool qi_overlap = gpu_qi_overlap_enabled();`；P 前按线程初始化 `ins_state`（`min_i_index = cdb.size()-1-t_id`，`insert_cap = max_peak_results/threads`）并传给 `gpu_processing`；`#Q2/#Q3` 统计加上 consumed；Qi 位置改为 `qi_overlap ? gpu_insert_queue_finalize : gpu_insert_queue`；每次 gpu_sieve 开始时在表头前打印一行 `gpu_sieve: Qi overlap ON (G6K_QI_OVERLAP=1)` 或 `OFF (legacy path; set G6K_QI_OVERLAP=1 to enable)` |

**不改**：`cuda/*`、bucketing、lenbound/A/saturation/排序、`gpu_sieve_lift`、`gpu_sieve_delayed_replace`、`gpu_sieve_queue_to_entry`、`gpu_sieve_replace_in_db`、原 `gpu_insert_queue`（仍是默认路径）、Python/Cython 接口、`Entry`/`CompressedEntry` 布局（`Siever` 没有新增数据成员，`sizeof(Siever)` 不变，Cython 扩展无需改 ABI）。

日志列语义：`Qi` 列在 overlap 模式下只剩 finalize 的微秒级开销；`P` 列包含了被遮盖的插入工作；`#nondup` 列在 legacy 模式下恒为 0（原代码在 `clear()` 之后求和），overlap 模式下 = 通过 `insert_uid` 的非重复候选数，可用 `#replaced/#nondup` 看接受率。表格由 `std::left << std::setw(w)` 打印、列间无分隔符，9 位数值会与下一列粘连，解析必须按列宽切（`parse_gpu_sieve_log.py` 已实现）。

---

## 5. 依赖的不变量（patch 注释里也写了）

1. P 阶段内 cdb 已排序、大小不变、**无人读 cdb**；`cdb[slot].i` 永不改变；每个尾槽只被其拥有者线程写 `len/bucket_center_count`。
2. `db[cdb[slot].i]` 只被槽位拥有者写；其他线程并发读到的撕裂值仍是格向量；每个候选都从自己读到的 x 重算精确 `len` 与 `uid` 后才与 `cdb[slot].len` 比较；`lift_and_replace_best_lift` 记录前重算精确长度。
3. P 内所有 uid 哈希表访问带锁（`check_uid`/`insert_uid`/`erase_uid`，8191 个子表互斥锁）。
4. `sorted_until = min_t(min_i_index)` 在 `threadpool.run` 返回后（`_threads_busy` 原子计数提供 happens-before）设置，随后 `parallel_sort_cdb()`，与原流程一致；`assert(cdb.size() == uid_hash_table.hash_table_size())` 在非 NDEBUG 构建下仍成立（含上面的 leftover 修复）。
5. 每线程 `transaction_db ≤ 4096` 条，候选队列随到随清：内存峰值不高于原路径。
6. 插入上限、收集上限、批大小与原路径一致，`#replaced` 的期望不变（候选挑选顺序从"队列尾"变为"到达序"，bucket 是随机的，不存在优劣）——这是推断，由第 9 节的 KAT 与 `#replaced` 对比实测。
7. 形式上 db 的并发读写仍是 C++ 数据竞争（原代码同样依赖 `std::atomic` 之外的裸读写模式，例如多线程 lift 读 `lift_bounds`），x86-64 + GCC 11 下实际行为就是"撕裂读"；第 8 节把它列为已知风险。

---

## 6. 预期收益与 CPU 预算（估算，待节点实测）

n=132 顶层迭代的每 bucket 预算（用任务给的实测反推）：

- bgj1：`nr_buckets ≈ sqrt(A·multi_bucket/max_bucket_center_count) ≈ sqrt(366M·4) ≈ 38K`（< max_nr_buckets=65536），`Bsize ≈ 366M·4/38K ≈ 38K`。
- 每 bucket GPU 时间 ≈ 38K² × 160 MAC / 120 TMAC/s ≈ 1.9 ms；38K 个 bucket ≈ 73 s，与 P≈76 s 吻合。
- 12 个线程喂一张卡：每线程每 **≈23 ms** 要交出一个 bucket。当前每 bucket CPU 工作：gather 38K×288 B ≈ 11 MB 随机读（≈5~10 ms）+ 结果处理（≤1 ms）。
- **新增物化工作按 `#nondup`（通过 `insert_uid` 的候选）计，而不是 `#replaced`**：
  - 典型迭代：`#nondup` 与 `#replaced` 同量级（接受率高时 ≈1.0~1.5×），`#replaced ≈ 36.6M` 时每 bucket ≈ 955~1400 条 × ~5 µs ≈ **4.8~7 ms**；轻迭代（几百万）≈ 0.5~1 ms。
  - **最坏迭代**：收集上限 `3·max_peak_results ≈ 110M` 全部通过去重并物化（插入上限之前 `inserted < insert_cap` 的线程不会提前丢弃），每 bucket ≈ 2.9K 条 × ~5 µs ≈ **14.5 ms**。
- 合计：典型 **10~18 ms < 23 ms** 预算，GPU 不会因为新增工作而饿死；最坏 **20~26 ms，贴着预算甚至略超**——这类最重的迭代（恰好是 Qi 最大、本补丁最想省的那些）可能出现 GPU 等 CPU，P 增量吃掉部分甚至全部 Qi 收益。另外宿主是 6C/12T：其余 11 个线程在 `cudaEventSynchronize` 里自旋等待（单 context 下 `cudaDeviceScheduleAuto` 实际为 spin），物化线程与它们争抢超线程，实测可能比上面更差。所以"不会变慢"**只是合理预期，不是结论**，必须靠第 9.9 节的停止规则判定。
- GPU 现有 16~30% 的空转更多来自 H2D/D2H、小 kernel 与尾部效应，这部分不受影响。

| 场景 | T_new（T=125 s） | 相对 | 说明 |
| --- | --- | --- | --- |
| 最好（Qi 全部遮盖） | 125 − Qi = 97~121 s | −3% ~ −22% | Qi 4~28 s 全部消失 |
| **预期** | 125 − (0.7~1.0)·Qi ≈ 100~122 s，典型 Qi≈15 s 时 ≈ 110~114 s | **−8% ~ −12%（典型）** | 按上面预算，P 最多增加 0~30%·Qi |
| 最坏（最重迭代 P 变为 CPU 受限） | ≈125 s ± 数秒 | ≈0，个别迭代可能为正 | CPU 总工作量不变；触发停止规则则保持 legacy，或试 `streams_per_thread=2` |

GPU 占空比（整轮）：现状 ≈ (0.5·41 + 0.77·76)/125 ≈ 62%，典型场景后 ≈ 78/112 ≈ 70%（+8 pt）。
内存：候选队列峰值 legacy ≈ 3·36.6M·16 B ≈ 1.7 GB → overlap ≤ 12·2·65536·16 B ≈ 25 MB（n=132）。
n=120（db ≈ 87M，B≈10 s / P≈18 s / Qi 1~7 s）：同比例，T 约 −5% ~ −15%。

这些数字只用于设定验收预期；真实收益以第 9 节的 A/B 日志为准。

---

## 7. 编译正确性论证（本机无编译器，逐条核对）

- `GpuInsertState` 定义在 `class Siever` 私有区、`struct Entry`（siever.h:342）之后，成员 `std::deque<Entry>` 需要完整类型 ✔；`<deque>` 已显式包含 ✔；默认成员初始化 + 隐式默认构造，`std::vector<GpuInsertState>::resize` 可用 ✔。
- 成员函数声明中 `queues&` 仍是不完整类型引用，与现有 `gpu_processing(..., std::vector<queues>&, ...)` 同款写法 ✔；默认参数只写在声明、不写在定义 ✔。
- `Siever::gpu_processing_task(..., GpuInsertState *ins)` 定义处参数类型在类作用域查找（限定名之后）✔；lambda 在成员函数体内定义，可访问私有嵌套类型 ✔；`cond ? &((*ins)[t_id]) : nullptr` 的公共类型为 `GpuInsertState*` ✔；`qi_overlap ? &ins_state : nullptr` 同理 ✔。
- `locked_check ? uid_hash_table.check_uid(u) : uid_hash_table.check_uid_unsafe(u)` 两分支均为 `bool`，`check_uid` 为公有内联成员（hash_table.inl:70）✔。
- `gpu_sieve_queue_to_entry(queues&, std::deque<Entry>&, const size_t)`、`gpu_sieve_replace(const size_t, const size_t, std::deque<Entry>&, size_t&)` 的实参类型完全匹配（`ins.min_i_index` 是 `size_t` 左值）✔。
- `std::getenv/std::atoi` 来自 `<cstdlib>` ✔；函数内 `static const bool` 的 lambda 初始化在 C++11 起线程安全 ✔；`(s != nullptr) && (std::atoi(s) != 0)` 短路求值，空指针不会被解引用 ✔；`static constexpr size_t GPU_QI_BATCH` 命名空间作用域 ✔（`size_t` 经 siever.h 的 `using std::size_t`）。
- 条件表达式中两个不同长度的字符串字面量退化为 `const char*` ✔。
- `assert` 来自 siever.h 已包含的 `<cassert>`（siever.h:5），在 `-DNDEBUG` 下展开为 `((void)0)`，不会产生未使用变量 ✔；`-Wall -Wextra` 下无新的告警来源（`i_index >= threads` 的有符号/无符号比较是原有代码）。
- 没有调用 `gpu_processing/gpu_processing_task` 的其他翻译单元（`cuda/bench_*.cpp` 不引用），新增参数带默认值，接口向后兼容 ✔。`decl.pxd` 不声明这些私有成员 ✔。
- 不改 `.cu`，但 `siever.h` 变了会触发 nvcc 重编 `GPUStreamGeneral.o`（Makefile 依赖 `$(KERNELHEADERS)`），只是时间成本（数分钟）。

---

## 8. 风险与缓解

| 风险 | 评估 | 缓解 |
| --- | --- | --- |
| **重编产物没有 THP 补丁**：生产 `libG6K.so` 的 `madvise(MADV_HUGEPAGE)` 只在二进制里，源码没有；本补丁重编出的 `.so` 在两种模式下都 `AnonHugePages=0` | A/B 在同一副本内 legacy vs overlap 仍公平；但绝对 B/P 时间不是生产的 TLB 行为，且**若覆盖生产 `.so` 会导致生产退化** | `apply_and_build.sh` 只在独立副本构建并拒绝就地构建；构建前记录生产 `.so` 的 `madvise` 引用数与运行中 pump 的 `AnonHugePages`，构建后打印新 `.so` 的 `madvise` 计数（预期 0）并警告；部署需先把 THP 改动落回源码（第 9.10 节） |
| 新路径默认开启会让其他人启动的 pump 悄悄跑未验证代码 | 已消除 | 默认 OFF（opt-in `G6K_QI_OVERLAP=1`）；`bench_qi_overlap.py --mode` 必填 |
| 加载到的是生产 `.so` 而不是副本（rpath 硬编码 `/opt/svp_stack/g6k-gpu/kernel`） | A/B 结果无意义 | 副本里 `kernel/Makefile`、`setup.py`、`Makefile.local` 的该路径被改写到副本；构建脚本用 `readelf -d` 与 `/proc/self/maps` 校验；`bench_qi_overlap.py --expect-g6k-dir` 不匹配直接退出 2 |
| P 内 CPU 工作变多导致 GPU 饿死，P 变长抵消收益 | 第 6 节：典型有余量，**最坏迭代贴着预算** | `parse_gpu_sieve_log.py compare` 的停止规则（第 9.9 节）；可试 `streams_per_thread=2`（每线程两条 CUDA 流，提高 GPU 队列深度；每流约 +0.2 GB 显存）；保持 legacy |
| 6C/12T 上 gather（访存延迟型）与物化（计算+访存）争抢超线程，等 GPU 的线程在自旋 | 可能吃掉一部分收益 | 实测为准；后续可选：`cudaSetDeviceFlags(cudaDeviceScheduleYield)`（需在 `GPUStreamGeneral` 构造的 `cudaSetDevice` 之前设置，另起补丁评估） |
| 候选挑选顺序变化 / 过期下标候选导致产出或质量悄悄下降 | 第 5 节论证为等价，但未实测 | KAT（第 9.4、9.8 节）：两种模式必须达到同一已知答案；`#replaced` 比 ≥ 0.9 |
| db 并发读写形式上是数据竞争（UB） | x86-64/GCC 实际表现为撕裂读；第 2 节逐项论证撕裂读只浪费算力 | 已接受；验收项"#replaced 不下降、无 crash、非 NDEBUG 构建断言不触发、KAT 通过"覆盖 |
| `check_uid` 加锁开销 | ≤ 3·max_peak 次/迭代 × ~40 ns ≈ 4 s CPU / 12 线程 ≈ 0.3 s | 可忽略；legacy 模式仍走无锁版本，A/B 公平 |
| `#nondup` 列语义变化 | 只影响日志 | 已说明 |
| lift 候选减少？ | 否：处理的 bucket 数量、收集上限与原来一致，`gpu_sieve_lift` 调用点不变 | — |
| Cython 扩展 ABI | `Siever` 无新增数据成员 | 构建脚本仍完整重建副本里的 Python 扩展 |

**未做（刻意）**：达到插入上限后提前 break 省 GPU 时间（会减少 lift 机会，需单独评估）；动态 bucket 分配（代码里的 TODO）；跨迭代流水；把 THP `madvise` 改动移植回源码（不属于本补丁，但它是部署前置条件）。

---

## 9. 节点侧构建与测试步骤

前提：目标生产源码树为 `/opt/svp_stack/g6k-gpu`（`kernel/Makefile` 与 `setup.py` 里 rpath 硬编码了这个路径），`Makefile.local` 即生产 flags（`-DNOYR=1 -DPOPCOUNT=0 -DNDEBUG -DTEMPLATED_DIM -DMAX_SIEVING_DIM=144 -DGPUVECNUM=65536 -DHAVE_CUDA`，快照里是 160，以节点上的为准）。所有步骤都在独立副本 `DST`（默认 `/opt/svp_stack/g6k-gpu-qi`）里进行，**生产树与正在运行的 pump 不受影响**。下文 `$QI` 指本目录在节点上的路径。

### 9.0 先认硬件，不认节点标签

节点标签（Node-01/05/06）与硬件近期发生过互换，**不要按标签选机器**。在准备跑 n=132（db=366M，RSS ≈ 0.45 GiB + 368.6 B × 366M ≈ 126 GiB）的主机上先确认：

```bash
grep MemTotal /proc/meminfo          # 必须 ≈ 167 GiB（≈ 175,000,000 kB 量级）；83.5 GiB 主机只能跑 n ≤ 127（N(125) 上限）
nvidia-smi --query-gpu=name,memory.total --format=csv   # 必须是 A100-SXM4-80GB
```

两项任一不满足，就只在该主机做 n ≤ 120 的步骤（9.3~9.6），n=132 换到满足条件的主机。

### 9.1 上传

把本目录上传到节点（用集群现有通道；本补丁不含任何远程操作）。

### 9.2 在独立副本中应用并编译

```bash
bash $QI/apply_and_build.sh /opt/svp_stack/g6k-gpu /opt/svp_stack/g6k-gpu-qi $QI/qi_overlap.patch 12
```

脚本做的事：记录生产 `.so` 的 `madvise` 引用数和所有已映射 `libG6K.so` 的进程的 `Rss/AnonHugePages`（只读）→ `cp -a` 复制 → 把副本里 `kernel/Makefile`、`setup.py`、`Makefile.local` 的 `/opt/svp_stack/g6k-gpu/kernel` 改写为 `DST/kernel` → 应用补丁 → `make -C kernel -j12`（nvcc 重编 `GPUStreamGeneral.cu`，数分钟）→ 重建 Cython 扩展 → 校验：`nm -DC` 有 `gpu_insert_queue_overlapped`、`readelf -d` 的 RUNPATH/RPATH 指向 `DST/kernel`、`PYTHONPATH=DST` 下 `import g6k` 的包目录和 `/proc/self/maps` 里的 `libG6K.so` 都在 `DST` 下、新 `.so` 的 `madvise` 计数（预期 0，会打印警告）。
任何一步失败脚本即退出且生产树未被碰过；回退只需 `rm -rf /opt/svp_stack/g6k-gpu-qi`。

之后所有测试命令前加：

```bash
export PYTHONPATH=/opt/svp_stack/g6k-gpu-qi
export LD_LIBRARY_PATH=/opt/svp_stack/g6k-gpu-qi/kernel${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
cd /opt/svp_stack/g6k-gpu-qi        # load_svpchallenge_and_randomize 把官网基缓存在 ./svpchallenge/
```

### 9.3 冒烟（几分钟，筛维 ≤ 90）

```bash
python3 $QI/bench_qi_overlap.py --challenge-dim 100 --challenge-seed 0 --blocksize 100 --dim4free 20 --mode overlap \
        --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log smoke_overlap.log
grep -n "Qi overlap" smoke_overlap.log            # 应为 ON (G6K_QI_OVERLAP=1)
python3 $QI/parse_gpu_sieve_log.py log smoke_overlap.log
```

期待：有逐迭代表格、`#replaced>0`、`Qi` 列 ≈ 0.00、`#nondup ≥ #replaced`、"0 table-like lines dropped"、进程正常结束。`--challenge-dim` 走 `load_svpchallenge_and_randomize`，从官网 `generator.php` 取基（符合 AGENTS.md 2.1）；也可用 `--basis <tools/fetch_lattice.py 产出的矩阵文件>`。

### 9.4 KAT-A：廉价已知答案（两种模式各 ~3~5 分钟）

110 维 seed 1，LLL + BKZ-40 → pump `f=12`（筛维 98）带 down-sieve，生产树与 int8 树两次独立运行都得到精确 SVP 范数 **2670.5204**（`state/fable_audit_report.md` §11.4）。两种模式都必须复现：

```bash
for m in legacy overlap; do
  python3 $QI/bench_qi_overlap.py --challenge-dim 110 --challenge-seed 1 --bkz 40 --blocksize 110 --dim4free 12 --down-sieve \
          --mode $m --expect-dim 110 --expect-seed 1 --expect-norm-le 2670.6 \
          --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log kat110_$m.log || echo "KAT-A $m FAILED rc=$?"
done
grep -h '"event": "kat"' kat110_*.log
```

退出码 0 = 通过；1 = 范数超过界（筛法有随机性，单次失败先重跑一次，连续两次失败视为产出/质量回归，停止后续步骤）；2 = 环境守卫失败（加载了错误的树、`--param` 拼写错误、基维/seed 不符）。

### 9.5 正确性加固（可选但建议一次）

再复制一份副本（如 `/opt/svp_stack/g6k-gpu-qi-dbg`，用脚本的 `DST` 参数），构建前手工去掉其 `Makefile.local` 里的 `-DNDEBUG`（断言生效：`parallel_sort_cdb` 的 `is_sorted`、循环末尾 `cdb.size()==hash_table_size()`、finalize 的 `transaction_db.empty()`），用 9.4 的命令换 `--expect-g6k-dir` 跑两种模式，不应触发断言。

### 9.6 A/B @ n=120（基维 150，`blocksize=150, dim4free=30`；两种模式同一 `--seed`）

```bash
nvidia-smi dmon -s u -d 1 -o T > dmon_legacy_120.txt &  DM=$!
python3 $QI/bench_qi_overlap.py --challenge-dim 150 --blocksize 150 --dim4free 30 --mode legacy  --seed 1 \
        --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log ab_legacy_120.log
kill $DM
nvidia-smi dmon -s u -d 1 -o T > dmon_overlap_120.txt & DM=$!
python3 $QI/bench_qi_overlap.py --challenge-dim 150 --blocksize 150 --dim4free 30 --mode overlap --seed 1 \
        --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log ab_overlap_120.log
kill $DM
python3 $QI/parse_gpu_sieve_log.py compare ab_legacy_120.log ab_overlap_120.log --min-n 110
python3 $QI/parse_gpu_sieve_log.py dmon dmon_legacy_120.txt dmon_overlap_120.txt
```

生产配方参数（`db_limit`、`dh_dim`、`multi_bucket`、`max_nr_buckets` 等）用 `--param key=value` 原样传给 `SieverParams`，两种模式保持一致；拼错的键会被 `unknown_attributes()` 捕获并以 rc=2 退出，生效的完整 `params.dict()` 写在日志的 `BENCH {"event":"start"...}` 行里。

### 9.7 A/B @ n=132（仅在 9.0 确认过的 167 GiB / A100-80GB 主机）

基维 160，`blocksize=160, dim4free=28`，带生产配方 `--param db_limit=366000000 --param dh_dim=28 ...`；至少取顶层 n=132 的 ≥10 个迭代做对比，最好跑完整 pump。`BENCH {"event":"done"}` 行里有 `peak_rss_gib`，照常监控 RAM 水位（overlap 模式队列峰值更低，不应更高）；该主机若同时还有别的 pump 在跑，先算清 RSS 总和再启动。

### 9.8 KAT-B：纪录向量已知答案（两种模式各 ~0.5~1 h；可选 KAT-C）

项目 WIN #6：dim 132 seed 500824，精确范数 **2837.607**（`‖v‖²=8052016`），由 132@113 的 blitz 在 d=110 命中（半卡槽位含 BKZ 共 26 分钟）。用 blitz 配方（`remote_fast_blitz.py`：BKZ 24→44→60 各 2 轮、`prefer_left_insert=1.25`、`dh_min=max(86,dim-37)=95`、`dh_dim=20`、`dh_vecs=48`、`dh_acceptance=1e-5`、`dh_dim4free=max(22,dim-msd+6)=25`、`lift_radius=1.8`、`saturation_ratio=0.375`、`multi_bucket=4`、`db_size_factor=2.77`，其余 `gpu_bucketer=bgj1`、`gpu_triple=True`、`saturation_radius=4/3`、`max_nr_buckets=65536` 为默认或按需补 `--param`），`--goal-norm` 让 pump 命中即停：

```bash
for m in legacy overlap; do
  python3 $QI/bench_qi_overlap.py --challenge-dim 132 --challenge-seed 500824 --bkz 24 --bkz 44 --bkz 60 \
          --blocksize 132 --dim4free 19 --down-sieve --prefer-left-insert 1.25 --goal-norm 2838.5 \
          --param dh_min=95 --param dh_dim=20 --param dh_vecs=48 --param dh_acceptance=1e-5 --param dh_dim4free=25 \
          --param lift_radius=1.8 --param saturation_ratio=0.375 --param multi_bucket=4 --param db_size_factor=2.77 \
          --mode $m --expect-dim 132 --expect-seed 500824 --expect-norm-le 2838.5 \
          --expect-g6k-dir /opt/svp_stack/g6k-gpu-qi --log kat132_$m.log || echo "KAT-B $m FAILED rc=$?"
done
```

这是概率性测试（blitz 在 d=110 命中，MSD 113 的 pump 大概率命中但不保证）：某一模式失败而另一模式通过时各重跑一次；overlap 连续两次失败而 legacy 通过 → 视为产出回归。
KAT-C（可选、昂贵）：WIN #5 dim 145 seed 300955，精确范数 **3015.697**（`‖v‖²=9094428`），blitz 145@120 rep2 在半卡上 6.14 h 命中；命令同上改 `--challenge-dim 145 --challenge-seed 300955 --blocksize 145 --dim4free 25 --param dh_min=108 --param dh_dim4free=31 --goal-norm 3016.5 --expect-norm-le 3016.5`，只在 A/B 已经显示收益、准备部署前跑。

### 9.9 验收标准与停止规则

- 两个维度（120、132）的完整 pump（含 pump-down）无 crash、无 `Result overflow`/`Close to overflow` 之外的新异常输出；每个日志 "0 table-like lines dropped"。
- KAT-A 两种模式都通过（2670.5204）；KAT-B 通过或按 9.8 的重跑规则无回归证据。
- overlap 日志 `Qi` 列 ≈ 0；`compare` 输出每个 n 的 `verdict` 为 `OK`，即：`T` 均值低于 legacy；**`P_ovl − P_leg ≤ Qi_leg`**；**Psflops 下降 ≤ 5%**；`#replaced` 均值比 ≥ 0.9（筛法随机，±10% 内为噪声，不要期待逐迭代相等）。
- **停止规则**：任一 n 被 `compare` 标为 `CPU-BOUND`（P 增量超过 legacy 的 Qi，或 Psflops 降 >5%）→ 该设计在此配置下是 CPU 受限的，保持 legacy（默认即是），或仅再试一次 `--streams-per-thread 2`，不再做其他调参；标为 `YIELD`（#replaced 比 <0.9）→ 停止，回到第 5 节重新审视候选挑选顺序。`compare` 在有任何标记时退出码为 1，便于脚本化。
- `nvidia-smi dmon` 的 `sm` 均值（占空比）不低于 legacy；可选 9.5 的非 NDEBUG 构建不触发断言。

### 9.10 回退与部署边界

- 回退：`rm -rf /opt/svp_stack/g6k-gpu-qi`；生产树从未被修改。运行中的 pump 不受任何步骤影响。
- **不要**把副本里的 `kernel/libG6K.so`、`g6k/*.so` 拷进生产树：它们没有 THP 补丁（第 8 节第一行）。部署路径只能是：先把 `madvise(MADV_HUGEPAGE)` 改动落回源码（对 db 大块分配处，需单独补丁并用 `grep AnonHugePages /proc/<pid>/smaps_rollup` 验证），再连同本补丁重编；或在明确接受 THP 损失并实测其代价后再决定。在此之前本补丁的状态是"A/B 工具就绪，默认关闭"。
- 结果（B/P/Qi/T、#replaced、GPU sm%、peak_rss_gib、KAT 结果）由操作者按既有流程记入 `state/experiments.jsonl` / `state/MEMORY.md`；本补丁不碰 `state/`、`cluster/`、`tools/remote_*.py`。

---

## 10. 复现本补丁的生成方式

```
cp -r %TEMP%\fable_g6k_src\g6k-gpu %TEMP%\fable_patch_qi_overlap     # 只改副本
（编辑 kernel/siever.h、kernel/gpu_sieve.cpp）
git -c core.autocrlf=false -c core.safecrlf=false diff --no-index fable_g6k_src/g6k-gpu/kernel fable_patch_qi_overlap/kernel \
  | sed 's/\r$//' | sed 's#a/fable_g6k_src/g6k-gpu/kernel/#a/kernel/#; s#b/fable_patch_qi_overlap/kernel/#b/kernel/#; s#^diff --git a/fable_g6k_src/g6k-gpu/kernel/\(.*\) b/fable_patch_qi_overlap/kernel/\(.*\)$#diff --git a/kernel/\1 b/kernel/\2#' > qi_overlap.patch
# Windows 上 git 的 autocrlf 会把 diff 输出写成 CRLF，必须显式关掉并去掉 \r；最终文件 grep -c $'\r' 应为 0
git -c core.autocrlf=false apply --check qi_overlap.patch（在原始快照干净副本中）→ 应用 → diff -r 与编辑副本一致；patch -p1 同样验证
python -I parse_gpu_sieve_log.py selftest
```

---

## 11. 审阅修复记录（本轮）

| 审阅意见 | 处理 |
| --- | --- |
| `parse_gpu_sieve_log.py` 用空白分列，n=132 下 9 位的 `#Q2/#nondup/#Ql` 粘连到下一列导致整行被静默丢弃，最重的迭代恰好全丢 | 重写为固定列宽切片（偏移 `0,4,8,15,22,29,38,47,56,65,74,83,92,101`，`|` 在 101），时间列按 6×8 切；空白分列只作 `|` 不在 101 时的后备；无法解析的表格行计数并打印前 3 行。新增 `selftest`（含审阅给出的 `1234567891098000003000000` 粘连样例、8 字符时间列、溢出列）全部通过；真实日志 243 行 0 丢弃 |
| `bench_qi_overlap.py` 没有任何已知答案判定，`get_r(0,0)` 忽略 `--kappa` | 新增 `--expect-norm-le`（+`--expect-dim/--expect-seed` 守卫），输出 `BENCH {"event":"kat",...}`，失败 `exit 1`；改用 `get_r(kappa,kappa)`；新增 `--goal-norm`、`--bkz`、`--prefer-left-insert` 以复现 blitz 配方；README 增加 KAT-A（dim110 seed1 → 2670.5204，廉价）、KAT-B（dim132 seed500824 → 2837.607）、KAT-C（dim145 seed300955 → 3015.697） |
| `apply_and_build.sh` 就地重编生产树，重编产物丢失仅存在于二进制里的 THP `madvise` 补丁，且新路径默认 ON | 脚本改为复制到独立 `DST` 构建、拒绝 `DST==SRC`、改写副本 rpath、构建前记录生产 `.so` 的 `madvise` 计数与运行中进程的 `AnonHugePages`、构建后校验加载路径并警告 THP 缺失；C++ 默认改为 opt-in（`G6K_QI_OVERLAP=1`），日志行同步；README 第 8/9.10 节明确"不得覆盖生产 `.so`" |
| README §6 只按 `#replaced` 计物化成本，最坏情况 ~3× 贴着 23 ms 预算；"不会变慢"未证明 | §6 改为按 `#nondup` 计、给出典型/最坏区间（4.8~7 ms / 14.5 ms，合计 10~18 / 20~26 ms），注明超线程自旋争抢；§9.9 加停止规则并在 `compare` 子命令中实现（P 增量 > legacy Qi 或 Psflops 降 >5% → CPU-BOUND） |
| `SieverParams` 接受任意键，`--param` 拼错会被静默吞掉 | 构造后检查 `params.unknown_attributes()`，非空则 rc=2 退出（`--allow-unknown-params` 可覆盖）；`params.dict()` 写入 BENCH start 行 |
| §9 按节点标签指定 n=132 主机，而标签与硬件已互换，可能在 83.5 GiB 主机上触发 OOM | §9.0 改为硬件条件：`grep MemTotal /proc/meminfo` ≈ 167 GiB 且 `nvidia-smi` 为 A100-SXM4-80GB，并给出 RSS 估算（≈126 GiB） |

未在本轮解决、需要单独立项：把 THP `madvise` 改动从二进制还原/重写回源码（部署前置条件）；所有编译与 A/B 仍需在节点上实际执行。
