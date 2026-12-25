# SVP-Challenge 重构后源码级排雷与数学验证报告（Fable 审计）

- 审计时间：2026-12-20 02:00–02:40 (UTC+8)
- 审计对象（本地文件 = 三节点已部署版本，`tools/remote_gpu_solver.py` md5 `a5e6fd23b36df0f911a52b526f7f1bc6` 与 Node-01/05/06 `/opt/svp_stack/tools/remote_gpu_solver.py` 完全一致）：
  `tools/remote_gpu_solver.py`(736 行, mtime 01:53) · `tools/remote_seed_scout.py`(356 行, 01:51) · `cluster/mission_daemon.py`(492 行, 01:39) · `cluster/monitor_tick.py`(638 行, 01:40) · `cluster/bootstrap_colab_node.py` · `tools/verify_vector.py`(只读属性 R，md5 `5238e798…`，未动) · `cluster/nodes.json` · `state/{experiments.jsonl, monitor.log, leaderboard_targets.json, priority_seeds.json, checkpoints/*.mat}` · `artifacts/colab_sm80_cuda13_bundle.tar.gz` 内的 G6K-GPU-Tensor 源码（`g6k/siever.pyx`, `siever_params.pyx`, `algorithms/pump.py`, `kernel/{siever.h,control.cpp,gpu_sieve.cpp,Makefile}`）。
- 远端只读探针（仅 `grep/sed/ps/md5sum/cat /proc/cpuinfo`，未 kill/重启任何进程）：三节点 CPU flags、已部署脚本 md5、注入的 `shortest_x_np` 源码、`Makefile.local`。
- 本地新增只读验证脚本（均不写 `state/`，官方格基缓存在 `%TEMP%\fable_official_bases`）：
  - `tools/fable_checkpoint_audit.py` —— 4 个检查点幺模/成员性精确证明 + GSO 剖面 + Beta 捕获模型重算（代码口径 vs 精确 GH）+ 重复 pump 经济性
  - `tools/fable_verify_watcher.py` —— RecordWatcher Babai 符号/偏移语义在真实 159/161 维检查点基上的数值验证 + 性能基准
  - `tools/fable_submission_drill.py` —— 提交闭环离线演练（真实调用 `verify_vector.py`，全部路径重定向到临时目录）
- `EC21_EXPERT_PLAN.md` 不存在于工作区，未审。

---

## 0. 体检结论速览

| # | 盲区 | 结论 | 级别 |
| :-- | :-- | :-- | :-- |
| 1 | `db_limit` 是否真生效 | **生效**。`siever.pyx:1038-1039 resize_db()` 对每次 `gpu_sieve/bgj1/nv/triple_mt` 做 `N = min(N, db_limit)`；`SieverParams.__init__:158-159` 把 `reserved_db_size` 钳到 `db_limit`；24 个传入参数全在 `known_attributes`（未知键会 `warnings.warn`）。唯一不受钳制的入口 `grow_db()` 无人直接调用。 | ✅ 通过（附加 RAM 守卫补丁见 F1） |
| 2 | RecordWatcher 20k Babai | 语义**正确**（符号/偏移/索引四项测试全过）；性能上 20k 深扫在峰值层之外**基本无效**（pump 结束时 db 已退回低维），峰值层 2048 扫与 `insert_best_lift` 钩子**重复触发**；内核本身已以 `lift_radius=1.8` 对每个新向量做 OTF lift 并在 `goal_r0` 处早停。 | ⚠️ 性能项 P1（附批量 numpy 补丁，实测快 56–62×） |
| 3 | AVX-512 `-march=native` 跨机分发 | `kernel/Makefile:6,19` 确为 `-march=native`；**当前三节点 CPU 完全同构**（均含 `avx512f/bw/cd/dq/vl/_vnni`，GCP A2 Cascade Lake），现阶段不会 SIGILL；重连换卡有风险。 | ⚠️ 预防性补丁 P6 |
| 4 | 159/161/156 纪录阈值 & Node-05 概率 | 阈值**全部正确**（本地 json、官网实时、运行中进程参数、MEMORY.md 四处一致：3296/3344/3219，无 3317/3316 残留）。但 `success_prob` 的 GH 用了 Stirling 近似，**把 hits 放大 ~22×**：Node-05 `dim=159@d=128` 真实单次 P≈**3.3%**（代码报 10.2%），3 次重复 9.6%，期望耗时 60–300 h，**不划算**。 | 🔴 致命 F3 + 调度建议 §三 |
| 5 | 24h 寿命拟合 / `.mat` 无损 / 提交闭环 | 4 个 `.mat` 全部 **det(X)=±1、行向量∈官方格**（无幺模退化）；提交链路离线演练**端到端通过**（7.6 s）。但：增长指数 0.367 与实测 0.20–0.22 差距大；**破纪录向量在本地审计通过前零持久化**，网络步骤 `check=True` 会抛异常——这是"凌晨 4 点丢向量"的真实路径。 | 🔴 致命 F2；调度项 §三 |
| — | 自动调度 CLI | `monitor_tick.py:448,451` 仍向新版求解器传 `--ram-limit-gb/--max-stagnant-pumps`，而 `remote_gpu_solver.py:668-679` 已无这两个参数 → argparse `exit 2` → **任何一次自动拉起都会立即崩溃并每 tick 循环重拉**。当前三卡是 Gemini 手工拉起（`--targets 159:3296:128:111`），所以尚未暴露。 | 🔴 致命 F1 |

---

## 一、致命阻断级 Bug（需立即热修）

### F1. `monitor_tick.try_autolaunch` 与 `remote_gpu_solver.main` 的 CLI 契约断裂（自动拉起必崩）

**证据**
- `cluster/monitor_tick.py:447-451`
  ```
  python /opt/svp_stack/tools/remote_gpu_solver.py --node-id {node_id} --targets {targets_arg} --ram-limit-gb {ram_limit:.1f} --threads {threads} --work-dir /opt/svp_work --priority-json ... --max-stagnant-pumps 3
  ```
- `tools/remote_gpu_solver.py:668-679` 的 `argparse` 只接受 `--node-id --targets --threads --work-dir --priority-json --gen-bin --resume-mat --start-sieve-dim --top-repeats`。
- 结果：`error: unrecognized arguments: --ram-limit-gb 73.0 --max-stagnant-pumps 3` → 进程退出码 2 → `run_solver_guarded.sh` 的 `trap` 删除锁 → tmux 会话结束 → 下一 tick `try_autolaunch` 再次拉起 → 无限循环，`solver.log` 被刷屏，节点永远空转。
- 同时丢失的还有旧版的 90% RAM 熔断语义（AGENTS.md §2.4 红线）：新版只有静态 `db_limit`，没有任何运行期 RSS 守卫。

**修复（在 `remote_gpu_solver.py` 侧补齐两个参数并实现真正的守卫；`monitor_tick.py` 不必改）**

1) `tools/remote_gpu_solver.py:668-679` 的 `argparse` 块追加：
```python
    parser.add_argument("--ram-limit-gb", type=float, default=None,
                        help="System-RAM ceiling in GiB. Before every pump db_limit is tightened so that "
                             "b_per_vec*N + base + RAM-used-by-others stays below it; pump is skipped when "
                             "the safe N would drop under 25%% of N(d).")
    parser.add_argument("--max-stagnant-pumps", type=int, default=0,
                        help="Abort a campaign after this many consecutive pumps at d >= msd-2 that do not "
                             "improve the best norm (0 = off).")
```
2) `run_ec21_campaign(...)` 签名（`:400-412`）替换为（新增最后两个形参），并在 `:713-725` 调用处传入：
```python
def run_ec21_campaign(
    node_id: str,
    dim: int,
    seed: int,
    record_norm: int,
    requested_msd: int,
    threads: int,
    work_dir: Path,
    gen_bin: str,
    start_sieve_dim: int = 76,
    top_repeats: int = 3,
    resume_mat: Optional[Path] = None,
    ram_limit_gb: Optional[float] = None,
    max_stagnant_pumps: int = 0,
) -> bool:
```
```python
        won = run_ec21_campaign(
            node_id=args.node_id,
            dim=dim,
            seed=chosen_seed,
            record_norm=record_norm,
            requested_msd=req_msd,
            threads=threads,
            work_dir=args.work_dir,
            gen_bin=args.gen_bin,
            start_sieve_dim=args.start_sieve_dim,
            top_repeats=args.top_repeats,
            resume_mat=args.resume_mat,
            ram_limit_gb=args.ram_limit_gb,
            max_stagnant_pumps=args.max_stagnant_pumps,
        )
```
3) `:515-517` 的循环前初始化改为：
```python
    rss_samples: List[Tuple[int, int]] = []
    pump_timings: List[Tuple[int, float]] = []
    cur_dh_vecs = 32
    b_per_vec: Optional[float] = None
    base_gib: Optional[float] = None
    stagnant = 0
```
4) 在 `:542 ram_pre, _ = get_system_ram_stats_gib()` 之后、`print(f"[PUMP #...")` 之前插入 RAM 守卫（通过 `params.new(db_limit=...)` 动态收紧，`resize_db` 每次筛都会重新读取 `params.db_limit`，因此立即生效）：
```python
        # ---- runtime RAM guard (restores the 90%-RAM red line removed in the refactor) ----------
        best2_before_pump = watcher.best2
        if ram_limit_gb is not None:
            b_est = b_per_vec if (b_per_vec and b_per_vec > 100.0) else 368.6       # measured slope, MAX_SIEVING_DIM=144
            base_est_gib = base_gib if base_gib is not None else 0.5
            ram_others_gib = max(0.0, ram_pre - proc.memory_info().rss / 1024.0**3)
            n_safe = int(((ram_limit_gb - base_est_gib - ram_others_gib) * 1024.0**3) / b_est)
            n_nominal = min(db_limit, db_size_ec21(sieve_dim))
            if n_safe < n_nominal:
                if n_safe < 0.25 * db_size_ec21(sieve_dim):
                    print(f"[RAM_GUARD] d={sieve_dim}: safe N={n_safe:,} < 25% of N(d)={db_size_ec21(sieve_dim):,} "
                          f"(limit {ram_limit_gb:.1f} GiB, others {ram_others_gib:.1f} GiB). Stopping with .mat saved.", flush=True)
                    break
                print(f"[RAM_GUARD] d={sieve_dim}: db_limit {n_nominal:,} -> {n_safe:,}", flush=True)
                g6k.params = g6k.params.new(db_limit=n_safe)
            elif g6k.params.db_limit != db_limit:
                g6k.params = g6k.params.new(db_limit=db_limit)
```
5) 在 `:574 watcher.check(f"post_pump_d{sieve_dim}", deep_db=True)` 之后插入停滞守卫：
```python
        if max_stagnant_pumps > 0 and sieve_dim >= msd - 2:
            stagnant = 0 if watcher.best2 < best2_before_pump else stagnant + 1
            if stagnant >= max_stagnant_pumps:
                print(f"[STAGNATION] {stagnant} consecutive top pumps without improvement at d={sieve_dim}; "
                      f"leaving dim={dim} seed={seed} (.mat saved).", flush=True)
                break
```

### F2. 破纪录向量本地零持久化 + 审计链路网络步骤 `check=True` 可抛异常（真实的"凌晨 4 点丢向量"路径）

**证据**
- 远端 `RecordWatcher._register_vec`（`remote_gpu_solver.py:237-238`）把向量写进 Colab 盘 `/opt/svp_work/candidates_breaking_record.jsonl`——**随会话消亡**。
- 本地两个控制器都在写 `experiments.jsonl` 前**剥掉** `best_vector_str` 与 `candidate_wins`（`mission_daemon.py:423-428`，`monitor_tick.py:538-542`）；本地唯一的落盘点是审计成功后的 `WIN_*.txt`。
- `mission_daemon.audit_and_package_win`：`:277 subprocess.run([... SYNC_SCRIPT], check=True)` 与 `:283-286 FETCH_SCRIPT ... check=True`——官网 `halloffame.php/generator.php` 任一超时/改版即抛 `CalledProcessError`；`mission_daemon.run_once:469-474` 没有 try/except → 整个 tick 中断；`monitor_tick.run_tick:573-584` 虽有 try/except，但只记一条 `VERIFY_ERR`，**向量没有被保存，下一 tick 也不会重试**（远端 jsonl 还在才有机会；会话一死全无）。
- `:307-313` 验算被拒（含"纪录刚被别人刷新"这种非数学原因）同样直接 `return None` 丢弃。

**修复（`cluster/mission_daemon.py`）**

1) `:46 HOF_READY_DIR = ...` 之后新增：
```python
CANDIDATES_DIR = STATE_DIR / "candidates"


def persist_candidate_raw(node_id: str, cand: Dict[str, Any]) -> Path:
    """Persist the raw candidate (full vector) locally BEFORE any network/verification step. Idempotent."""
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    dim, seed = int(cand["dim"]), int(cand["seed"])
    sq = cand.get("best_sq_norm")
    if sq is None:
        sq = sum(int(t) * int(t) for t in cand["best_vector_str"].strip("[] ").split())
    p = CANDIDATES_DIR / f"CAND_dim{dim}_seed{seed}_sq{sq}_{node_id}.json"
    if not p.exists():
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({**cand, "received_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, indent=1),
                       encoding="utf-8")
        tmp.replace(p)
    return p


def retry_pending_candidates() -> None:
    """Re-audit persisted candidates that have neither a WIN file nor a deterministic math rejection yet."""
    if not CANDIDATES_DIR.exists():
        return
    for cp in sorted(CANDIDATES_DIR.glob("CAND_dim*_seed*_sq*_Node-*.json")):
        m = re.match(r"CAND_dim(\d+)_seed(\d+)_sq(\d+)_(Node-\d+)\.json", cp.name)
        if not m or cp.with_suffix(".rejected.json").exists():
            continue
        dim, seed, node_id = int(m.group(1)), int(m.group(2)), m.group(4)
        if list(HOF_READY_DIR.glob(f"WIN_dim{dim}_seed{seed}_*_node*.txt")):
            continue
        try:
            audit_and_package_win(node_id, json.loads(cp.read_text(encoding="utf-8")), "")
        except Exception as exc:
            print(f"[PHASE6_RETRY_ERR] {cp.name}: {exc}", file=sys.stderr)
```
2) `audit_and_package_win` 的 `:268-286` 替换为（先落盘，网络步骤降级为可恢复）：
```python
    HOF_READY_DIR.mkdir(parents=True, exist_ok=True)
    cand_path = persist_candidate_raw(node_id, cand)            # <-- FIRST: nothing below can lose the vector
    existing_for_dim = list(HOF_READY_DIR.glob(f"WIN_dim{dim}_seed{seed}_*_node*.txt"))
    if existing_for_dim:
        return existing_for_dim[0]

    print(f"\n[PHASE6_AUDIT] Auditing candidate world record from {node_id}: dim={dim}, seed={seed}...")

    # Step 1 (non-fatal): refresh the live Hall of Fame; fall back to the cached JSON on any failure
    try:
        subprocess.run([sys.executable, str(SYNC_SCRIPT)], check=True, timeout=120)
    except Exception as exc:
        print(f"[PHASE6_WARN] leaderboard sync failed ({exc}); using cached {LEADERBOARD_JSON}", file=sys.stderr)
    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    dim_entry = lb["dimensions"][str(dim)]
    live_record = int(dim_entry["record_norm"])

    # Step 2 (deferrable): official basis; if the generator is down keep the candidate and retry next tick
    official_basis = STATE_DIR / "lattices" / f"svpchallengedim{dim}seed{seed}.txt"
    if not official_basis.exists():
        try:
            subprocess.run([sys.executable, str(FETCH_SCRIPT), "--dim", str(dim), "--seed", str(seed)],
                           check=True, timeout=180)
        except Exception as exc:
            print(f"[PHASE6_DEFER] basis fetch failed ({exc}); candidate kept at {cand_path}", file=sys.stderr)
            return None
```
3) `:307-313` 的拒绝分支追加确定性拒绝标记（避免无限重试，同时保留证据）：
```python
    if ver_res.returncode != 0:
        cand_path.with_suffix(".rejected.json").write_text(
            json.dumps({"record_used": live_record, "rc": ver_res.returncode,
                        "stdout": ver_res.stdout, "stderr": ver_res.stderr}, indent=1), encoding="utf-8")
        print(...)  # 原有打印保持不变
        return None
```
4) `run_once:469-474` 替换为：
```python
        for cand in candidates:
            if not cand.get("best_vector_str"):
                continue
            try:
                persist_candidate_raw(nid, cand)
                audit_and_package_win(nid, cand, info.get("gpu_name", ""))
            except Exception as exc:
                print(f"[PHASE6_ERR] {nid} dim={cand.get('dim')} seed={cand.get('seed')}: {exc}", file=sys.stderr)
```
并在 `:476 num_dims, dims_set, files = count_verified_winning_dimensions()` 之前加一行 `retry_pending_candidates()`。
5) `cluster/monitor_tick.py:573-577` 的 `try:` 内第一行加 `md.persist_candidate_raw(nid, cand)`；`:522 lb_dims = load_leaderboard_dims()` 之后加 `md.retry_pending_candidates()`。

### F3. `success_prob` 的 Gaussian Heuristic 用了 Stirling 近似 → 期望向量数放大 ~22×，所有 `p_succ_*`、`race_score_S` 系统性虚高（不崩溃，但误导每一个调度决策）

**证据（`tools/remote_gpu_solver.py:60-63`）**
```python
def gh2_from_rr(rr):
    d = len(rr)
    log_sum = sum(math.log(max(r, 1e-300)) for r in rr)
    return (d / (2.0 * math.pi * math.e)) * math.exp(log_sum / d)     # <- GH^2 ≈ d/(2πe)·det^(2/d)
```
真正的 GH 定义是 vol(B_d(GH)) = det(L)，即 GH² = Γ(d/2+1)^{2/d}/π · det^{2/d}；二者之比为 (πd)^{1/d}：d=159 时 GH 被低估 **1.97%**（实测 `gh_ratio_exact_over_code = 1.0197`）。而 `success_prob:98` 的密度项 `0.5·n·ℓ^(n−1)` 只有在精确 GH 归一化下才等于"范数 ≤ ℓ·GH 的格向量对数"，ℓ 偏大 1.97% 经 `ℓ^159` 放大 **= 22.3×**。用 4 个真实检查点重算（`tools/fable_checkpoint_audit.py`）：

| 检查点 | GH_code | GH_exact | 目标 ℓ_t | 低于纪录的向量对数（代码口径） | （精确） |
| :-- | --: | --: | --: | --: | --: |
| dim151 seed151 | 3042.15 | 3104.89 | 1.00728 | 32.6 | **1.50** |
| dim156 seed84 | 3092.64 | 3154.68 | 1.02023 | 252.1 | **11.4** |
| dim159 seed111 | 3121.51 | 3183.13 | 1.03530 | 2782.0 | **124.3** |
| dim161 seed255 | 3137.88 | 3199.16 | 1.04512 | 13708.6 | **608.9** |

（`gh` 字段本身用的是 `fpylll.util.gaussian_heuristic`，是精确的——所以 `best_approx_factor` 没错，错的只是捕获模型。`race_score_S = r0/gh² − 0.02·ln P` 中 ln(22)·0.02 ≈ 0.062 的偏移对所有 seed 近似相同，排名基本不受影响；绝对值全错。）

**修复（替换 `:60-63`，无需新依赖）**
```python
def gh2_from_rr(rr: List[float]) -> float:
    """Exact Gaussian heuristic: GH(L)^2 = Gamma(d/2+1)^(2/d) / pi * det(L)^(2/d), det(L) = prod ||b*_i||."""
    d = len(rr)
    log_sum = sum(math.log(max(r, 1e-300)) for r in rr)
    return math.exp((2.0 / d) * math.lgamma(d / 2.0 + 1.0) - math.log(math.pi) + log_sum / d)
```
`remote_seed_scout.py:198` 复用同一函数，自动修正。

### F4. `record_norm` 在启动时固化 + `SOLVED_DIM_*.flag` 由远端自写 → 竞争者刷新纪录后会产生"假攻克"并永久放弃该维

**证据**
- 求解器只在 `--targets dim:record:msd` 里拿一次纪录（`remote_gpu_solver.py:688`），`RecordWatcher.rhs_strict`（`:178`）与 `goal_r0`（`:502`）此后固定；dim=159 的纪录 2026-12-19 当天刚从更高值降到 3296，一次 10–20 h 的 campaign 内再被刷新完全可能。
- 命中旧阈值 → `watcher.record_hit=True` → `run_ec21_campaign` 立即 `return True`（`:660-663`）→ `main:728-730` 写 `SOLVED_DIM_{dim}.flag` → `monitor_tick.try_autolaunch:375-379` 永久跳过该维；而本地 `audit_and_package_win` 用实时纪录验算会**拒绝**该向量。结果：节点认为已攻克、控制器认为失败、该维再无人跑。
- 反过来，若纪录被压低，`goal_r0` 偏高会让 pump 在"旧纪录以下、新纪录以上"的向量处提前 `return`（`pump.py:160-162,176-178`），浪费整个 pump。

**修复**
1) `remote_gpu_solver.py` `RecordWatcher` 内新增方法（放在 `:183` 之后）：
```python
    def set_record(self, record_norm: int) -> None:
        self.record_norm = int(record_norm)
        self.rhs_strict = (2 * self.record_norm - 1) ** 2
        self.record_hit = bool(self.best_vec) and (4 * self.best2 < self.rhs_strict)
```
模块级新增：
```python
def read_live_record(work_dir: Path, dim: int) -> Optional[int]:
    """Controller pushes /opt/svp_work/record_live.json = {"159": 3296, ...} every tick."""
    try:
        v = json.loads((work_dir / "record_live.json").read_text(encoding="utf-8")).get(str(dim))
        return int(v) if v else None
    except Exception:
        return None
```
循环顶部（`:521 save_basis_checkpoint(g6k, ckpt_file)` 之后）：
```python
        live_rec = read_live_record(work_dir, dim)
        if live_rec is not None and live_rec < watcher.record_norm:
            print(f"[RECORD_REFRESH] dim={dim}: HoF record {watcher.record_norm} -> {live_rec}; goal tightened", flush=True)
            watcher.set_record(live_rec)
            record_norm = live_rec
            goal_r0 = (record_norm - 0.5) ** 2
```
2) `main:728-730` 改为**不写** flag，只打印；flag 的所有权交给控制器：
```python
        if won:
            print(f"[CANDIDATE] {args.node_id} dim={dim} seed={chosen_seed}: candidate written to "
                  f"{args.work_dir}/candidates_breaking_record.jsonl; awaiting controller verification.", flush=True)
```
3) `cluster/monitor_tick.py` 的 `run_tick`，在 `audit_notes.append(f"VERIFY_PASS({win_path.name})")`（`:580`）之后：
```python
                        bcn.run_ssh_command(nid, f"echo verified_by_controller > /opt/svp_work/SOLVED_DIM_{int(cand['dim'])}.flag", timeout=20)
```
并在每 tick 向在线节点推送实时纪录（放在 `:519 sync_note = ...` 之后）：
```python
    for nid in online_nodes:
        live = {str(d): int(lb_dims[str(d)]["record_norm"]) for d in NODE_TARGET_DIMS.get(nid, []) if str(d) in lb_dims}
        try:
            subprocess.run(["ssh", "-F", str(CLUSTER_DIR / "ssh_config"), "-T", nid,
                            "cat >/opt/svp_work/record_live.json.tmp && mv /opt/svp_work/record_live.json.tmp /opt/svp_work/record_live.json"],
                           input=json.dumps(live).encode("utf-8"), capture_output=True, timeout=20)
        except Exception:
            pass
```
（`lb_dims` 需提前到此处加载：把 `:522 lb_dims = load_leaderboard_dims()` 上移到 `:519` 之前。）

---

## 二、性能拖累项（附加速补丁）

### P1. RecordWatcher：触发频率、单次耗时、冗余度与批量化补丁

**语义核验（通过）**
- `Entry.x` 为 `std::array<ZT=int16_t, MAX_SIEVING_DIM>`，存"当前局部基 `B[l..r)`"的坐标（`kernel/siever.h:344`）；远端注入的 `shortest_x_np(K)`（部署版 `siever.pyx:398-408`）用 `n = self._core.n`、`e = &self._core.db[self._core.cdb[k].i]` 读前 `n` 个分量，返回 `(m, g.n)` int64——**没有读到 144 定长尾部脏数据**；`cdb` 在每轮 `gpu_sieve` 末尾 `parallel_sort_cdb()`（`gpu_sieve.cpp:1083`），所以 `cdb[0..K)` 确是最短 K 条。`X @ B_rows[l:r]` 的列对应关系 `x[j] ↔ b_{l+j}` 正确。
- `best_lifts()` 返回 `(i, len, x)`，`x` 长度 `r`（`siever.pyx:1704-1711`，`control.cpp:580-598`），坐标相对全局基、`j<i` 处为 0——`_full_exact(0, x_arr)`（`len == dim` 走 `enumerate`）正确。
- fpylll `MatGSO.babai(v, start=0, dimension=l)` 的契约是"返回 `w` 使 `‖w·B − v‖` 小"（gso.pyx 文档），调用方应计算 `v − Σ w_j b_j`；`_babai0_exact:204-213` 与 `check:295-303` 的减号方向、`start=0` 下 `B_rows[pos]` 的索引都正确。`tools/fable_verify_watcher.py` 在 `ckpt_dim159_seed111.mat`(l=31) 与 `ckpt_dim161_seed255.mat`(l=27) 上用合成 db 向量验证：T1 残差前 l 个 GS 坐标 ∈[−½,½] 256/256，T2 结果精确仍在格内 256/256，T3 int64 路径 == 大整数路径 256/256，T4 批量 nearest-plane == 逐条 ✔。
- 顺带确认 `pump(...)` 传入的全部关键字（`goal_r0, down_sieve, down_stop, start_up_n, prefer_left_insert, saturation_error, verbose`）与 bundle 中 `pump.py:73-78` 签名一致；`float_type="dd"` 的 `mpz_dd` GSO 在 `babai/from_canonical` 中有实现（`IF HAVE_QD` 分支），Node-05 正以 dim=159 跑在该路径上。

**真实触发频率（按 `pump.py` 流程推导）**
`wrapped_sieve`（`pump.py:21-61`）每层做：`g6k()`（→ `WatchedSiever.__call__` → `check`）**然后** `insert_best_lift(scoring_goal_r0)`（→ `WatchedSiever.insert_best_lift` → 又一次 `check`）。`is_top_layer`（`:265`）在 `l − target ≤ 2` 时成立：上升相 3 层 × 2 次 + 下降相（`down_sieve=True`）约 3 层 × 2 次 ≈ **12 次 2048-扫** + pump 末 1 次 20000-扫 ≈ **4.5 万次** Babai/pump。而 pump 结束时 `g6k.n` 已退到 `down_stop`/3（`pump.py:166-186`），**此时的 20000-深扫扫的是低维小库，对捕获峰值层向量几乎无价值**。

**单次耗时**：本机实测纯 Python 内循环（`:297-304` 的 `for col in range(dim)` + `sum(t*t)`）加 Babai 替身为 0.22–0.24 ms/向量（`fable_verify_watcher.py`）；Colab 2.2 GHz Xeon 单核约慢 2–3×，再加 fpylll dd 版 `M.babai` 的 Python↔dd 转换，估 0.6–1.0 ms/向量 → 2048-扫 1.2–2 s、20000-扫 12–20 s、**每个峰值 pump 合计 25–45 s GPU 空转**；另外 `_basis_rows_int()`（`:184-187`，2.6 万次 `IntegerMatrix.__getitem__`）在**每次** `check` 都重算（含只查 best_lifts 的廉价路径），约 20–40 ms × 每 pump 100+ 次。对 d≥128 的 1–5 h pump 影响 ~1%；对赛马引擎 d=112/122 的 10–20 min pump 影响 5–15%。另 `X @ B_np`（`:279`）是 numpy **整数** matmul（无 BLAS），K=20000 时 4.6e8 次乘加约 1–3 s。

**冗余度（源码依据）**
- 内核对每个新生成向量在 `len < lift_radius(1.8)·gh` 时就做 Babai lift 到所有位置并按 `lift_bounds[i] = min(best_so_far, full_rr[i])` 记录（`siever.h:441`，`gpu_sieve.cpp:515,571`，`control.cpp:515-569`）；`gpu_sieve()` 在 `best_lifts_so_far[ll].len ≤ params.goal_r0` 时立即视为饱和退出（`gpu_sieve.cpp:1085`），`pump` 随即插入并返回。即**破纪录向量只要被筛法"看见"，内核自身就会抓住并停机**，Python 的 `best_lifts()` 扫描是零成本的保险（且立即写 JSONL，值得保留）。
- `NOYR=1` 构建下，插入后 `gso_update_postprocessing` 只对旧 best lifts 重试（`control.cpp:448-459`），**不**对整库重 lift（`control.cpp:411` 被 `if(!NOYR)` 跳过）；因此"插入之后、下一次筛之前"对 db 前 K 条重 lift 有少量非冗余价值——这正是 `l − target ≤ 2` 的下降相窗口。所以正确的策略是：**只在峰值附近的筛后**做一次批量扫描（用下面的 numpy 实现 <0.3 s），而不是逐条 Python。

**补丁：替换 `RecordWatcher.check`（`:250-312`）与 `WatchedSiever`（`:315-327`），并调整 `:573-575`**
```python
    # ------------------------------------------------------------------ fast exact helpers
    def _mul_left(self, coeffs, start: int = 0) -> List[int]:
        """exact  sum_j coeffs[j] * B[start+j]  via fpylll's C-level IntegerMatrix.multiply_left."""
        return [int(t) for t in self.g6k.M.B.multiply_left([int(c) for c in coeffs], start)]

    def _babai0(self, v: List[int], l_idx: int) -> List[int]:
        if l_idx <= 0:
            return v
        c = self.g6k.M.babai(v, 0, l_idx)                  # fplll contract: ||c*B - v|| small
        w = self._mul_left(c[:l_idx], 0)
        return [a - b for a, b in zip(v, w)]

    def check_best_lifts(self, tag: str) -> None:
        """Cheap (<= l+1 vectors, C-level arithmetic). Call after EVERY sieve."""
        g = self.g6k
        if not g.initialized:
            return
        for i_pos, _l2, x_arr in g.best_lifts():
            v_raw = self._mul_left(x_arr.tolist(), 0)
            self._register_vec(self._babai0(v_raw, int(i_pos)), f"{tag}:best_lift_i{i_pos}")
            if self.record_hit:
                return

    def deep_scan(self, tag: str, K: Optional[int] = None) -> None:
        """Batch Babai-lift the K shortest cdb vectors to index 0 (numpy, ~0.2 s for K=20000)."""
        g = self.g6k
        if not g.initialized or g.db_size() == 0 or not hasattr(g, "shortest_x_np"):
            return
        K = self.K if K is None else K
        X = g.shortest_x_np(K)                                            # (m, g.n) int64, local coords
        if X.shape[0] == 0:
            return
        l, r, n = int(g.l), int(g.r), self.dim
        B_rows = self._basis_rows_int()
        Bf = np.array(B_rows, dtype=np.float64)                           # |B| < 2^12 -> exact in float64
        V = X.astype(np.float64) @ Bf[l:r]                                # |x|<=2^15, |B|<2^12, <=144 terms  -> exact (< 2^53)
        if l > 0:
            M = g.M
            mu = np.eye(l)
            for i in range(1, l):
                for j in range(i):
                    mu[i, j] = float(M.get_mu(i, j))
            rr = np.array([float(M.get_r(i, i)) for i in range(l)])
            Bstar = np.linalg.solve(mu, Bf[:l])                            # B[:l] = mu @ B*   (mu unit lower-triangular)
            T = (V @ Bstar.T) / rr[None, :]                                # GS coordinates along b*_0..b*_{l-1}
            C = np.zeros((X.shape[0], l), dtype=np.int64)
            for j in range(l - 1, -1, -1):                                 # nearest plane, vectorised over K
                c = np.rint(T[:, j]).astype(np.int64)
                C[:, j] = c
                if j:
                    T[:, :j] -= c[:, None] * mu[j, :j][None, :]
            VL = V.astype(np.int64) - C @ np.array(B_rows[:l], dtype=np.int64)
        else:
            C = None
            VL = V.astype(np.int64)
        n2 = np.einsum("ij,ij->i", VL, VL)
        thr = min(self.best2, (self.record_norm + 50) ** 2)
        cand = np.where(n2 <= thr)[0]
        if cand.size == 0:
            cand = np.array([int(np.argmin(n2))])
        for idx in cand[:64]:                                             # exact big-int confirmation only for survivors
            v_exact = self._mul_left(X[int(idx)].tolist(), l)
            if C is not None:
                w = self._mul_left(C[int(idx)].tolist(), 0)
                v_exact = [a - b for a, b in zip(v_exact, w)]
            self._register_vec(v_exact, f"{tag}:cdb_k{int(idx)}")
            if self.record_hit:
                return
```
`WatchedSiever` 整类替换（`:315-327`）：
```python
class WatchedSiever(Siever):
    watcher: Optional[RecordWatcher] = None

    def __call__(self, *a, **kw):
        res = super().__call__(*a, **kw)
        w = self.watcher
        if w is not None:
            w.check_best_lifts(f"sieve_l{self.l}_r{self.r}")
            if (self.r - self.l >= 104) and (self.l - w.pump_target_l <= 2):
                w.deep_scan(f"sieve_l{self.l}_r{self.r}")                 # once per high layer, batch, <0.3 s
        return res
    # NOTE: no insert_best_lift hook – best_lifts() is identical right after the sieve that produced them.
```
`:573-575` 改为（pump 末只扫基向量；此时 db 已是低维小库）：
```python
        watcher.scan_basis_rows(f"post_pump_d{sieve_dim}")
        save_basis_checkpoint(g6k, ckpt_file)
```
`remote_seed_scout.py:195` 的 `watcher.check(f"{stage_name}_end", deep_db=True)` 同理删除（保留 `:194` 的 `scan_basis_rows`）。
注：`deep_scan` 里 `mu/rr` 来自 `g.M.get_mu/get_r`（dd 精度转 float64），nearest-plane 在 float64 下对 ‖v‖≤1e5、r_ii≥1e6 的量级绰绰有余；最终入选向量用 `multiply_left` 大整数重算，**不存在任何浮点通过路径**。

### P2. `Siever ⇄ RecordWatcher` 引用环导致 C++ 数据库延迟释放（赛马引擎 20 个实例叠加）

`remote_seed_scout.run_gpu_workout_stage:154-164`（及 `remote_gpu_solver.run_ec21_campaign:488-498`）构造 `g6k.watcher = watcher`、`watcher.g6k = g6k`。Cython `Siever.__dealloc__` 只在引用计数归零时 `del self._core`；引用环只能靠分代 GC 回收，而 C++ `db/cdb` 的 GiB 级内存**不计入** GC 触发阈值。Stage 1 × 16 + Stage 2 × 4 个 Siever（每个 `reserve(N(112)+1e4)` ≈ 8.5 GiB 虚拟、实际 RSS 数 GiB）串行创建，前一个可能滞留数轮。补丁——`run_gpu_workout_stage` 的 `return res` 前（`:238`）与 `run_ec21_campaign` 的 `return` 前（`:665`）加：
```python
    g6k.watcher = None
    watcher.g6k = None
    del g6k, watcher, M, A
    import gc; gc.collect()
```

### P3. `count_verified_winning_dimensions()` 每 tick 对每个 WIN 文件重跑 sympy 验算

`mission_daemon.py:365-404` 在 `run_once` 每次都对所有 `WIN_*.txt` 调 `verify_vector.py`（实测 dim151 单次 7.5 s，dim161 约 10 s）。拿到 2 个纪录后每 tick 多花 ~20 s。补丁：按 `(文件名, mtime, size)` 缓存到 `state/.verified_cache.json`，命中即跳过验算：
```python
VERIFIED_CACHE = STATE_DIR / ".verified_cache.json"

def _cache_key(wf: Path) -> str:
    st = wf.stat()
    return f"{wf.name}|{st.st_mtime_ns}|{st.st_size}"
```
在 `:385` 调用 `subprocess.run` 前检查 `key in cache`，rc==0 后写回。

### P4. 24h 寿命拟合用硬编码指数 0.367，实测低维段仅 0.20–0.22

`remote_gpu_solver.py:525,610` 的 `2**(0.367*(Δd))`。`experiments.jsonl` 实测（旧版求解器，同一硬件）：Node-06 dim159 d=104/108/112：180.7/329.2/624.3 s → 每维 ×1.16（α≈0.215）；Node-05 dim156 108→112：325.5→571.9 s（α≈0.203）；Node-01 dim161 108→112：422.1→733.3 s（α≈0.199）。高维段 GPU 筛法渐近约 2^{0.29–0.33 d}，再叠加 `db_limit` 把库容压到标称 56%（N(124)/N(128)、N(130)/N(134) 均为 0.56）带来的收敛变慢，0.30 是更合理的默认值；0.367 会让 `rem_sec < 2.3·est` 的守卫（`:526`）提前 1–2 个 pump 停机，`est_next_pump_hours` 遥测也系统性偏大。补丁（新增函数并替换两处常数）：
```python
def fit_growth_alpha(pump_timings: List[Tuple[int, float]], default: float = 0.30, lo: float = 0.22, hi: float = 0.40) -> float:
    pts = [(d, t) for d, t in pump_timings if d >= 112 and t > 0][-4:]
    if len({d for d, _ in pts}) < 2:
        return default
    xs = np.array([d for d, _ in pts], dtype=float)
    ys = np.log2(np.array([t for _, t in pts], dtype=float))
    return float(min(hi, max(lo, np.polyfit(xs, ys, 1)[0])))
```
`:525` → `est_sec = ref_t * (2.0 ** (fit_growth_alpha(pump_timings) * (sieve_dim - ref_d)))`；`:610` 同理。

### P5. 检查点回传只在 ≥21.5 h 触发

`mission_daemon.backup_checkpoint_if_needed:248` `if not force and uptime_h < 21.5: return`。Colab Pro 会话可能在任意时刻断连（今天 Node-05 已重建一次），而 d≥124 的单个 pump 要 2–10 h，仅靠 22 h 回传会丢最多一个会话的进度。`.mat` 仅 150 KB，建议每次 `solver.step` 变化且 `current_sieve_dim ≥ 120` 即回传（文件名带 d/step 以免覆盖）。整函数替换 `cluster/mission_daemon.py:242-258`：
```python
def backup_checkpoint_if_needed(node_id: str, info: Dict[str, Any], force: bool = False) -> None:
    uptime_h = info.get("uptime_hours", 0.0)
    solver = info.get("solver", {})
    ckpt_remote = solver.get("checkpoint_mat")
    if not ckpt_remote:
        return
    dim, seed, step = solver.get("dim"), solver.get("seed"), solver.get("step")
    d_now = int(solver.get("current_sieve_dim") or 0)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    marker = CHECKPOINTS_DIR / f".{node_id}_dim{dim}_seed{seed}.laststep"
    step_changed = d_now >= 120 and (not marker.exists() or marker.read_text(encoding="utf-8") != str(step))
    if not force and uptime_h < 21.5 and not step_changed:
        return

    local_ckpt = CHECKPOINTS_DIR / f"{node_id}_dim{dim}_seed{seed}_d{d_now}_step{step}.mat"
    rc, out, _ = bcn.run_ssh_command(node_id, f"cat '{ckpt_remote}' 2>/dev/null", timeout=60)
    if rc == 0 and out.strip().startswith("["):
        local_ckpt.write_text(out, encoding="utf-8")
        marker.write_text(str(step), encoding="utf-8")
        print(f"[CHECKPOINT_SAVED] Backed up {node_id} {ckpt_remote} -> {local_ckpt}")
```

### P6. AVX-512：`-march=native` 跨机分发（当前同构、重连有险）

- `kernel/Makefile:6` `CXXFLAGS += ... -march=native ...`，`:19` `CUDACXXFLAGS = ... -march=native ...`（`-Xcompiler` 透传给 host 端 g++）；`Makefile.local`（部署版）`EXTRAFLAGS= -DNOYR=1 -DPOPCOUNT=0 -DNDEBUG -DTEMPLATED_DIM -DMAX_SIEVING_DIM=144 -DGPUVECNUM=65536 -DHAVE_CUDA`。`libG6K.so / siever.so` 在 Node-06 编译后 17:44–17:45 UTC 分发到 01/05。
- 三节点 `/proc/cpuinfo` 实测：均为 `Intel(R) Xeon(R) CPU @ 2.20GHz`，flags 均含 `avx512f avx512cd avx512bw avx512dq avx512vl avx512_vnni fma avx2 bmi2`（GCP A2 = Cascade Lake）→ **当前不会 SIGILL**。风险只在重连拿到非 A2 平台（T4/N1 Broadwell/Haswell 无 AVX-512）。
- fplll/qd/fpylll 预编译包（`compiled_pkgs/`）的构建标志未在 bundle 中记录，**未核实**。
- 推荐补丁（零性能损失、与现有 `run_solver_guarded.sh` 配合）：编译时记录指令集，拉起前比对，不匹配才就地重编：
```bash
# 编译机（Node-06）rebuild 成功后执行一次：
grep -m1 -oE 'avx512[a-z_0-9]*|avx2|fma|bmi2' /proc/cpuinfo | sort -u > /opt/svp_stack/g6k-gpu/.build_cpu_flags
# monitor_tick.py:440-446 生成的 run_solver_guarded.sh，在 "source /opt/svp_stack/activate.sh" 之后插入：
for f in $(cat /opt/svp_stack/g6k-gpu/.build_cpu_flags 2>/dev/null); do
  if ! grep -qw "$f" /proc/cpuinfo; then
    echo "[CPU_GUARD] host lacks $f but libG6K.so was built with -march=native elsewhere -> rebuilding in place"
    ( cd /opt/svp_stack/g6k-gpu && make -C kernel clean >/dev/null 2>&1; ./rebuild.sh -y -j12 ) || exit 97
    grep -m1 -oE 'avx512[a-z_0-9]*|avx2|fma|bmi2' /proc/cpuinfo | sort -u > /opt/svp_stack/g6k-gpu/.build_cpu_flags
    break
  fi
done
```
  备选（可移植二进制，CPU 端约损失 10–20%）：`kernel/Makefile:6,19` 把 `-march=native` 改为 `-march=x86-64-v3 -mtune=cascadelake`。

### P7. 其他小项
- `remote_seed_scout.py:115` `db_limit = db_size_ec21(124)` 与 `:138 reserved_db_size` 硬编码 83.5 GiB 档；若赛马挪到 Node-01 会白白少用一半库。建议改为 `determine_ec21_tier_limits(dim, get_system_ram_stats_gib()[1], 128)[1]`。
- `remote_seed_scout.py:245` `--record` 默认 3219 硬编码；应改为 `required=True` 或从 `/opt/svp_work/record_live.json` 读取（见 F4）。
- `RecordWatcher._register_vec` 的 JSONL 载荷没有 `total_elapsed_sec/max_sieve_dim`，`audit_and_package_win:265-266` 只能填 `0.0 / ?`，提交文案 "Runtime: 0.0 seconds" 需手工改。建议在 watcher 里记 `t_start` 并写入。
- `mission_daemon.sync_priority_seeds:224-239` 把合并结果推回 Node-06 会与远端 prophet 扫描器写同一文件竞争（pull→merge→push 窗口内的新 seed 会被覆盖，直到下一轮）；`monitor_tick` 的只拉不推是对的，建议 daemon 不推 Node-06。
- `AGENTS.md` §1 表与 `bootstrap_colab_node.NODE_SPECS:76-85` 仍写 Node-05 = A100-80GB/167.1 GB，实际 nvidia-smi/meminfo 为 40GB/83.5 GiB（`MEMORY.md` 已正确）。运行期限额取自 `/proc/meminfo`，不受影响，但文档应修正。

---

## 三、调度与概率精算建议

### 3.1 纪录红线核查（全部一致，无旧值残留）

| 维度 | `state/leaderboard_targets.json`(12-19 14:53Z) | 官网实时（本次 18:18Z，1105 行） | 运行中进程/脚本 | 严格目标 |
| :-- | --: | --: | :-- | --: |
| 156 | 3219 (seed 0, 2021-01-22) | 3219 | `remote_seed_scout.py --record 3219`（Node-06 运行中） | < 3218.5 |
| 159 | 3296 (seed 2, 2026-12-19, Jingzhou Xu) | 3296 | `--targets 159:3296:128:111`（Node-05 运行中） | < 3295.5 |
| 161 | 3344 (seed 0, 2024-05-04) | 3344 | Node-01 dim=161 | < 3343.5 |

全仓 grep `3317|3316` 无命中；`monitor_tick` 从 json 实时读 `record_norm`；`audit_and_package_win` 验算前再同步一次。本次实时同步 130–175 维相对本地 json **无任何变化**。唯一结构性问题是 F4（运行中不刷新）。

### 3.2 Beta 捕获模型重算（精确 GH；`tools/fable_checkpoint_audit.py`，基于各检查点 d=112 阶段的真实 GSO 剖面）

`P_single(d)`：在当前剖面上把筛维推到 d 时，至少捕获一个范数 < 纪录−0.5 向量的概率。`R2` 为有效捕获半径²/GH(tail)²：4/3 = 仅保存库内向量；1.6 = 计入 `lift_radius=1.8` 下被"看见"并 OTF lift 的向量（代码采用值，偏乐观）。括号内为现有代码（Stirling GH）给出的虚高值。

| 检查点 | d=124 | d=126 | d=128 | d=130 | d=132 | d=134 |
| :-- | --: | --: | --: | --: | --: | --: |
| dim151 seed151, R2=1.6 | 0.026 (0.105) | 0.095 (0.390) | **0.266** (0.848) | 0.548 (0.999) | — | — |
| dim156 seed84, R2=1.6 | 0.010 (0.035) | 0.041 (0.148) | **0.151** (0.501) | 0.436 (0.938) | 0.826 | 0.988 |
| dim159 seed111, R2=1.6 | 0.001 (0.004) | 0.007 (0.020) | **0.033** (0.102) | 0.141 (0.405) | 0.479 | 0.928 |
| dim161 seed255, R2=1.6 | 0.000 | 0.001 | 0.008 (0.021) | 0.040 (0.114) | 0.196 (0.499) | **0.659** (0.975) |
| 同上四者 R2=4/3 | ≤2e-5 | ≤1e-4 | ≤6e-4 | ≤3e-3 | ≤5e-5(161) | 2.6e-4(161) |

（R2=4/3 下所有目标在 d≤134 都接近 0，对应 Ducas'18 "dims-for-free" 渐近公式 f≈20；R2=1.6 对应 f≈27。真实值应在两者之间，**排名对 R2 稳健**。）

### 3.3 Node-05 `dim=159 seed=111, MSD=128` 的破局概率与经济性

- 单次 `d=128` 直接撞线：**P = 3.3%**（代码遥测会显示 ~10%）。3 次顶层重复：9.6%；6 次：18.3%。
- 耗时（以 Node-06 对同一 seed 实测 T(112)=624 s 外推）：

| 增长指数 α | T(128)/pump | 到 128 并重复 3 次的总时长 | 期望撞线耗时 E[h]=T/P |
| --: | --: | --: | --: |
| 0.22（低维实测） | 2.0 h | 12.8 h | 60 h |
| 0.30（建议默认） | 4.8 h | **27.4 h > 23.5 h 会话** | 146 h |
| 0.367（代码当前） | 10.2 h | 53.4 h | 307 h |

- 结论：在 Node-05 上对 dim=159 重复 `d=128` **不划算**；在 α≥0.30 时连第一次 128 都要到会话末期（24h 守卫会在 ~126/127 处停机）。
- 对比同档 83.5 GiB 节点在 d=128 的替代目标：`dim=151 seed151` P=**0.266**/pump（3 次 0.60，E≈7–18 h），`dim=156 seed84` P=**0.151**（3 次 0.39，E≈12–30 h）。
- **建议**：Node-05 把 dim=159 推到 **d=126 或 128 各一次**（≈4–9 h，主要价值是烘出接力 `.mat`），立即 `scp` 回本地并交给 Node-01；随后 Node-05 切到 `dim=151 seed151`（或 Node-06 赛马产出的 dim=156 Top-2）在 d=128 做 3 次重复。Node-01 侧：`dim=159` 在 d=133/134 的 P≈0.75–0.93，**高于**它当前 `dim=161@134` 的 0.66；`dim=161` 低于纪录的向量对数最多（609 对），但 n−d 也最大。建议 Node-01 当前 161 跑完 3 次顶层（P3≈0.96 under R2=1.6）后，优先接 159 的 128-基而不是 162/157。
- `determine_ec21_tier_limits:339-342` 对 dim=159 特判 `MSD≤133` 没有 RAM 依据（`db_limit` 已固定为 N(130)），建议去掉特判让 159 也能到 134。

### 3.4 24h 剩余寿命与检查点策略
- `boot_utc.txt` 在 bootstrap 时写入而非 Colab VM 创建时刻（差数分钟，可接受）；Node-05 重建后 `nodes.json.colab_boot_utc` 曾与 Node-01 完全相同（15:35:22Z）——那是 16:52 前后两个 Host 别名短暂指向同一 VM 的残留，当前遥测已分离，无需处理，但 `bootstrap_colab_node.NODE_SPECS` 的 Node-05 规格仍是错的（见 P7）。
- 用 P4 的拟合 α 替换 0.367；配合 P5 把回传从"≥21.5 h"改成"每个 d≥120 的 pump 完成即回传"。
- `.mat` 恢复路径：`load_matrix_file → IntegerMatrix.from_file` 用正则 `\[+([^\]]+) *\]` 逐行读，兼容 `str(IntegerMatrix)` 的无外层括号格式 ✔；恢复时 `doLLL=True` 对已约化基只是快速 LLL ✔；`is_resumed` 时跳过 BKZ 预处理 ✔。

### 3.5 GSO 状态与基矩阵无幺模退化（精确证明）

`tools/fable_checkpoint_audit.py` 对每个 `.mat`：从 `generator.php` 取官方基（下三角 Goldstein–Mayer 结构，`B[0][0]=p`，`B[i][i]=1`），对每一行精确求 `x·B_official = row`（O(n) 大整数），再对系数矩阵 X 做 Bareiss 无分数行列式：

| 检查点 | 行/列 | 行∉格 | det(X) | b₀ 范数 | GH_exact | 结论 |
| :-- | :-- | --: | --: | --: | --: | :-- |
| ckpt_dim151_seed151.mat | 151×151 | 0 | **+1** | 5162 | 3104.89 | 幺模等价基 ✔ |
| ckpt_dim156_seed84.mat | 156×156 | 0 | **−1** | 4554 | 3154.68 | ✔（与遥测 best 4554.48 一致） |
| ckpt_dim159_seed111.mat | 159×159 | 0 | **−1** | 4858 | 3183.13 | ✔（与遥测 best 4858.22 一致） |
| ckpt_dim161_seed255.mat | 161×161 | 0 | **−1** | 5333 | 3199.16 | ✔（与遥测 best 5333.99 一致） |

机制层面：`Siever.insert()`（`siever.pyx:1534-1574`）要求插入向量在筛区间内有 ±1 系数（`lift_unitary_only=True` 由内核 `lift_and_replace_best_lift:519-527` 保证），只用 `row_addmul + move_row` 幺模行变换，不会出现 `create_row/remove_last_row` 的秩退化；`save_basis_checkpoint` 写的 `str(g6k.M.B)` 即该幺模变换后的基。

### 3.6 提交闭环离线演练（`tools/fable_submission_drill.py`，全部重定向到临时目录，真实调用 `verify_vector.py`）
- 候选 = `ckpt_dim151_seed151.mat` 第 0 行（真格向量，‖v‖=5162.34），伪纪录 6000，官方基来自临时缓存；`SYNC_SCRIPT/FETCH_SCRIPT` 以存根替换。
- `audit_and_package_win` → `WIN_dim151_seed151_norm5162_node05.txt`（7.6 s，含 sympy 精确 LUsolve + 大整数构造性校验）；`re.search(r"(\[[-+\d\s]+\])")` 首个匹配 == 向量 ✔；文件名正则 ✔；`count_verified_winning_dimensions` 重新验算 → `1 [151]` ✔。
- JSON 键名 `passed / rounded_int_norm / exact_norm / squared_norm / formatted_submission_vector / improvement_vs_record / nonzero_coeffs_x / max_abs_coeff_x` 与 `verify_vector.py:208-221` 输出一一对应 ✔；`--vec` 以命令行传入（dim161 约 1 KB，远低于 Windows 32 KB 限制）✔；JSON 为纯 ASCII，cp936 控制台无编码风险 ✔。
- 残留问题仅为 F2（持久化/异常）与 P7 的 `Runtime: 0.0`；`rounded_int_norm` 用四舍五入而官网表可能显示截断值，只影响文件名与文案。

---

## 四、复现命令（均只读，不写 `state/`）

```powershell
python -I tools/fable_checkpoint_audit.py
```
```powershell
python -I tools/fable_verify_watcher.py
```
```powershell
python -I tools/fable_submission_drill.py
```
官方基缓存与 JSON 结果位于 `%TEMP%\fable_official_bases\`、`%TEMP%\fable_checkpoint_audit.json`。

---

## 五、GPU 榨取诊断与方案（2026-12-20 06:40–07:10 UTC 实测，代码版本：`remote_gpu_solver.py` 822 行 / md5 `39b00a8c…`）

### 5.1 GPU 到底闲在哪（实测，不是推断）

**(a) 顶层 n=127（Node-01，dim=159 从 `relay_…_d126.mat` 接力，`--targets 159:3296:134:111 --ram-limit-gb 148`）**，64 s 内每 0.4 s 采一次 `nvidia-smi`，并与 `campaign.log` 新增行对齐：

```
util: 100×16s(P) → 0×6s(Qi) → ~90×9s(B) → 100…   均值 76.6%，≥50% 的样本占 79%
"127 16 … | L=0 B=6.3 P=13.1 Qi=6.9 T=28"  恰好打印在 0% 窗口结束时
```
`campaign.log` 全部迭代按维度汇总（kernel 每轮打印 `n It #B Bsize … | L B P Qi T Psflops`）：

| n | 迭代数 | ΣT (s) | B 分桶 | P 处理 | Qi 入库(CPU, GPU=0) | GPU 占空 ≈ (P+0.9B)/T |
| --: | --: | --: | --: | --: | --: | --: |
| 118 | 277 | 2246 | 24% | 51% | 24% | 73% |
| 120 | 261 | 2808 | 25% | 52% | 22% | 74% |
| 122 | 213 | 3117 | 25% | 53% | 21% | 76% |
| 124 | 150 | 3109 | 24% | 56% | 20% | 77% |
| 126 | 71 | 2039 | 24% | 52% | 23% | 73% |

- **P 阶段 GPU 本身不慢**：`Psflops` 107–117 是 `Σ bucket.size²·ceil(n/32)·32 / P`，即 **~110–120 TMAC/s ≈ A100 dense FP16 Tensor 峰值（312 TFLOPS ≈ 156 TMAC/s）的 70–75%**。瓶颈不在 kernel 效率，在占空比。
- **Qi（20–24%，GPU=0）**：`gpu_sieve_queue_to_entry/replace`（`gpu_sieve.cpp:564-660`）对每轮 4–26 M 个新向量在 CPU 上做 `compute_x` + `uid` + `recompute_len`（`NOYR=1` 下需 `y = x·μᵀ`，O(n²)）+ `consider_otf_lift`（Babai，`db.inl:176-219`）+ hash 表删插；每层第 0 轮按 `max_peak_results = 13%·N`（`gpu_sieve.cpp:775,809`）一次性替换 2.6e7 条，Qi 飙到 20 s（该轮 GPU 占空 47%）。
- **B（24–26%，GPU≈90%）**：每轮把整个库按 `cdb` 顺序 gather 到 pinned 内存再 H2D（`GPUStreamGeneral.cu:2142-2163`，`db[cdb[i].i].x` 随机读 2.2e8 × 252 B ≈ 55 GB/轮），分桶 kernel 本身 ≈ 3 s；其余 ~3.5 s 是主机侧 gather（这也是 `MADV_HUGEPAGE` 有效的原因）。
- **`#Ql` 7.6–8.8 M/轮**是每个 pump **自己最顶 3 层**（`pump.py:29-30`：`g6k.l − pump.l ≤ 3` 才开 `dh_dim4free`）的 dual-hash lift 候选，由 GPU 筛出后在 P 阶段由 CPU `lift_and_compare`，与 GPU 流重叠；这是 EC'21 的设计（lift 所有"看见"的向量），不是 bug。
- 层间 CPU 空窗（`extend_left`/`insert` 后对全库 O(N·n²) 重算、`grow_db` 采样）在顶层约 10–20 s/层，占 pump 的 2–4%。

**(b) 低维段（Node-05，dim=135 闪电战 `fast_blitz`，MSD=115，采样时处于 d=100 pump 的下行相 n=94→80 与下一 pump 起爬）**：64 s 均值 **16.2%**，其中连续 **28 s GPU 完全空闲**（下行相 n<80 的逐层 insert + 收尾 Python + 下一 pump 从 n=50 起爬到 80；kernel 只在 n≥80 打印统计，所以日志里看不到这段）。n=80–94 的下行重筛每层 1.3–1.5 s、util 50–65%。

dim=135 每个 seed 的 pump 耗时（三个 seed 完全一致）：

| d | 76 | 82 | 88 | 94 | 100 | 104 | 108 | 110 | 112 | 114 | 115 | 合计 |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| dt (s) | 27 | 34 | 45 | 67 | 130 | 222 | 410 | 553 | 760 | 1075 | 1250 | ≈4640 (78 min) |

65% 的时间在最后三个 pump（112/114/115）；**最后一个 pump 的下行相（约 500 s）对"换 seed 重来"的彩票策略毫无贡献**。

**(c) 顶层 pump 耗时增长**（Node-01 dim=161：d=112→126 的 dt = 1088, 1499, 2059, 2880, 4220, 6128, 8882, 12900 s）：每 2 维 ×1.37–1.47，**α ≈ 0.27/维**（`fit_growth_alpha` 默认 0.30 合理）。24 h 守卫在 d=127 处以 `rem 9.93 h < 2.3 × est 4.62 h` 停机——2.3 倍安全系数过保守（`.mat` 每个 pump 前已存盘，最坏只丢一个 pump）。

**(d) VECDIM 填充**：GPU kernel 以 32 为粒度（`GPUStreamGeneral.cu:854,935 total_h_stacks = VECDIM/32`，`n_to_vecdim`），n∈[129,134] 用 VECDIM=160 → B/P 多做 **~19%** 的无效内积；而 `MAX_SIEVING_DIM=144 < 160` 时 `send_X_range` 的 `memcpy(…, VECDIM*sizeof(int16))` 会越过 `Entry.x` 读 32 字节（被 `mu_R` 零行抵消，结果正确但属 UB）。MSD=133/134 恰好落在最差的填充档；MSD≤128 无填充。

### 5.2 可落地的榨取方案（按收益/风险排序）

| # | 措施 | 预期收益 | 风险 | 位置 |
| :-- | :-- | :-- | :-- | :-- |
| G1 | **最后一个 pump 不做下行重筛**（`down_sieve=False`，仍插入 best lifts 并逐步 shrink） | 闪电战 −500 s/seed（−11%）；重装节点末次 MSD pump −35–40%（≈ −1.5 h） | 无（其后无 pump 依赖该基） | `run_ec21_campaign:603-617` + `pump_ec21` |
| G2 | **中间 pump 只在 n ≥ d−gap 下行重筛**（`down_sieve_min_n`），之后 insert+shrink | 下行相 ≈ 5·T(d)，占 pump 的 45%；保留顶部 gap 层后节省 ≈ 5·1.2^(−gap)/11：gap=12 → −5%，gap=6 → −15%，gap=0 即 G1 → −45% | 基质量随 gap 变小而下降，需 A/B（看下一 pump 的 dt 与 `best_exact_norm`） | 同上 |
| G3 | **低维段双进程共享 GPU**（闪电战 seeds / 赛马 Stage-1，`--threads 6` 各一，RAM 7–15 GB/进程） | GPU 占空 50%→~90%，seeds/h ×1.4–1.7 | CPU 争用；控制器需同时抓两个目录的候选 | 启动脚本 + `monitor_tick` 探针 |
| G4 | **`multi_bucket=4`**（作者默认；现 2） | 迭代数减半 → 每轮固定开销（分桶 gather、cdb 排序）减半，顶层 −8–10% | RAM +5.3 GB（Node-01）/+2.2 GB（83.5 GiB 节点） | 求解器 `:492`、赛马 `:150` |
| G5 | **24 h 守卫系数 2.3 → 1.35** | 每个会话多拿 1–2 个顶层 pump | 会话被杀时最多丢一个 pump（已有 .mat） | `:559` |
| G6 | `start_up_n=80`（d≥100 的 pump） | 每 pump −10–15 s 起爬 | 无 | `pump_ec21` 调用参数 |
| G7 | `dh_vecs` 升档改用日志统计（Qi/T、#Ql/#Q2）而非单次 `nvidia-smi` 快照 | 决策可复现（两次 campaign 都在 d=118 被噪声触发） | 无 | `:655-659` |
| G8 | MSD 落在 129–134 时按 VECDIM=160 计价：要么重编 `MAX_SIEVING_DIM=160`（+32 B/向量，N(130) → 137 GiB 仍 < 148）消除越界读，要么接受 19% 填充 | 正确性/稳定性 | 需重编内核 | `Makefile.local` |
| G9 | 闪电战日程压缩 A/B：[76,85,94,103,110,115] 代替 11 个 pump | −35–40%/seed | 末 pump 在较差基上多几轮迭代；需 A/B `P_msd`/`best` | 远端 blitz 脚本（不在本仓库） |

**不建议**：降 `saturation_ratio`（直接削弱末次 pump 的捕获概率；反而建议末次 MSD pump 升到 0.5 换概率）；`streams_per_thread=2`（Gemini 已确认 `global_init` 只绑流 0）；`threads>12`；GPU 常驻数据库/Qi 与下一轮 B 流水化属 C++ 改造（Qi 20% 是上限收益），不在本轮。

### 5.3 补丁

**G1/G2/G6：`pump_ec21()`** —— 完整代码、CLI 开关、调用点替换与 A/B 流程见 **第六节工单 T1**。

**G4：** `multi_bucket=4` —— 见 **第六节工单 T2**（含 RAM 核算与只在重启时生效的说明）。

**G5：** `remote_gpu_solver.py:559` → `if rem_sec < 1.35 * est_sec:`。

**G7：** 新增解析器并替换 `:655-659` 的触发条件：
```python
_SIEVE_STATS_RE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*\|"
    r"\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")


def read_last_sieve_stats(log_path: Path, n_min: int = 100) -> Optional[Dict[str, float]]:
    """Last gpu_sieve per-iteration line (n It #B Bsize Bvar A/S lenbound s.i.len #Ql #Q2 #Q3 #nondup #replaced | L B P Qi T Psflops)."""
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 65536))
            tail = fh.read().decode("utf-8", "replace")
    except Exception:
        return None
    for line in reversed(tail.splitlines()):
        m = _SIEVE_STATS_RE.match(line)
        if m and int(m.group(1)) >= n_min:
            g = m.groups()
            B, P, Qi, T = (float(g[i]) for i in (14, 15, 16, 17))
            return {"n": int(g[0]), "it": int(g[1]), "Ql": int(g[8]), "Q2": int(g[9]), "replaced": int(g[12]),
                    "B": B, "P": P, "Qi": Qi, "T": T, "tmacs": float(g[18]),
                    "gpu_duty": (P + 0.9 * B) / T if T > 0 else None, "lift_ratio": int(g[8]) / max(1, int(g[9]))}
    return None
```
```python
        sieve_stats = read_last_sieve_stats(work_dir / "campaign.log")
        if (sieve_stats and sieve_dim >= 118 and cur_dh_vecs == 32
                and sieve_stats["lift_ratio"] > 1.0 and sieve_stats["Qi"] / sieve_stats["T"] > 0.25):
            cur_dh_vecs = 48
            print(f"[CPU_RELIEF] dh_vecs 32 -> 48 (Ql/Q2={sieve_stats['lift_ratio']:.2f}, Qi/T={sieve_stats['Qi']/sieve_stats['T']:.2f})", flush=True)
```
并在 `status_payload` 加一项 `"sieve_stats": sieve_stats`，监控端即可按 tick 看到 GPU 占空、TMAC/s 与 Qi 份额（需 `import re`）。

**G3：双进程启动（低维段，RAM 允许时）**
```bash
# Node-05/06 blitz or race Stage-1 only (N(115)*369 B ≈ 7 GiB per process). Two seeds, two work dirs, 6 threads each.
source /opt/svp_stack/activate.sh; export OMP_NUM_THREADS=1
mkdir -p /opt/svp_work/a /opt/svp_work/b
tmux new-session -d -s svp_a "python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-05 --targets 135:2910:115:$SEED_A --threads 6 --work-dir /opt/svp_work/a --ram-limit-gb 36 >> /opt/svp_work/a/campaign.log 2>&1"
tmux new-session -d -s svp_b "python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-05 --targets 135:2910:115:$SEED_B --threads 6 --work-dir /opt/svp_work/b --ram-limit-gb 36 >> /opt/svp_work/b/campaign.log 2>&1"
```
配套：`monitor_tick.REMOTE_PROBE_CMD` 的 `===WINS===` 与 `===LIVE_STATUS===` 要改成 `cat /opt/svp_work/candidates_breaking_record.jsonl /opt/svp_work/*/candidates_breaking_record.jsonl 2>/dev/null` 和逐目录读取，否则子目录里的候选会被漏掉；不要用 `taskset` 把两个进程分到同一物理核的两个超线程上（先看 `/sys/devices/system/cpu/cpu0/topology/thread_siblings_list`）。衡量标准：两个进程 `[DONE …] tot=` 之和 vs 单进程的 seeds/h。

**量化工具：** `python -I tools/fable_gpu_duty.py <campaign.log>` 对任何节点日志输出按维度的 B/P/Qi 份额、GPU 占空、TMAC/s 与 α 拟合（本节表格即由它生成）。


---

## 六、给 Gemini 的热修工单（T1 `pump_ec21` / T2 `multi_bucket=4`）

> 适用版本：`tools/remote_gpu_solver.py` 822 行（md5 `39b00a8ce8db92e343621f679405f874`）、`tools/remote_seed_scout.py` 460 行（md5 `db097423…`）。两者在三节点 `/opt/svp_stack/tools/` 的部署副本应与本地一致，改前先 `md5sum` 核对；行号若有漂移，以锚点代码为准。
> 两项改动都**只在进程（重）启动时生效**：`multi_bucket` 在 `gpu_general_smartInit`（`gpu_sieve.cpp:670-709`）构造 GPU 流时固化；`pump_ec21` 是 Python 层，热替换文件不影响运行中的进程。**不要为了上线而 kill 正在跑的 pump**；在 `[DONE #k]` 打印后的 1–2 分钟内切换（`.mat` 已在 `:624` 存盘，下一 pump 刚起爬，损失可忽略），用 `--resume-mat /opt/svp_work/ckpt_dim{d}_seed{s}.mat --start-sieve-dim <下一 d>` 续跑。

### T1. `pump_ec21`：末次 pump 不做下行重筛 / 中间 pump 只在 n > d−gap 下行重筛 / 起爬从 n=80 开始

**T1-a** `tools/remote_gpu_solver.py:55`（`from g6k.utils.util import load_matrix_file` 之后）追加导入：
```python
from g6k.algorithms.pump import scoring_down, scoring_goal_r0
from g6k.siever import SaturationError
```

**T1-b** 在 `:58 def db_size_ec21` 之前插入（`g6k/algorithms/pump.py` 部署版 md5 `cafd8b98…` 的逐行等价复制，仅增加 `down_sieve_min_n`；`big_steps`/`max_up_time`/`verbose`/`down_stop` 在本项目中均为默认值或无效，已省略）：
```python
class _PumpState:
    """Holds the pump's mutable state (the original pump() stores it on the function object)."""


def _wrapped_sieve_ec21(st) -> bool:
    g6k = st.g6k
    alg = "gauss" if st.phase == "init" else None
    dh_dim4free = 0
    if g6k.l - st.l <= 3:                                   # dual-hash lifting only in a pump's own top 3 layers
        dh_dim4free = min(g6k.params.dh_dim4free, g6k.l - st.insert_left_bound)
    cont = True
    try:
        with g6k.temp_params(saturation_ratio=g6k.params.saturation_ratio * st.sat_factor, dh_dim4free=dh_dim4free):
            g6k(alg=alg, tracer=st.tracer)
    except SaturationError:
        if st.saturation_error == "skip":
            st.down_sieve = False
            cont = False
        elif st.saturation_error == "weaken":
            st.sat_factor /= 2.0
        elif st.saturation_error == "ignore":
            pass
        else:
            raise
    if st.goal_r0 is not None:
        g6k.insert_best_lift(scoring_goal_r0, aux=st)
        if g6k.M.get_r(st.kappa, st.kappa) <= st.goal_r0:
            cont = False
    return cont


def pump_ec21(g6k, tracer, kappa, blocksize, dim4free, *, down_sieve=True, down_sieve_min_n=None,
              goal_r0=None, start_up_n=50, saturation_error="weaken", prefer_left_insert=1.04,
              increasing_insert_index=True):
    """Line-for-line equivalent of G6K-GPU-Tensor pump() (md5 cafd8b98) plus one knob:
    down_sieve_min_n -- during pump-down re-sieve only while g6k.n > down_sieve_min_n (original: 50);
    below it (or when down_sieve=False) each step only inserts the best lift and shrinks the db by 1/base."""
    st = _PumpState()
    st.g6k, st.tracer, st.kappa = g6k, tracer, kappa
    st.r, st.l = kappa + blocksize, kappa + dim4free
    st.goal_r0, st.saturation_error = goal_r0, saturation_error
    st.prefer_left_insert, st.down_sieve = prefer_left_insert, down_sieve
    flast = blocksize

    g6k.shrink_db(0)
    g6k.lll(kappa, st.r)
    g6k.initialize_local(kappa, max(st.r - start_up_n, st.l + 1), st.r)
    st.sat_factor = 1.0
    st.insert_left_bound = kappa
    st.phase = "up" if g6k.params.default_sieve == "gpu" else "init"
    sat_down = g6k.params.saturation_ratio
    ds_min_n = 50 if down_sieve_min_n is None else max(50, int(down_sieve_min_n))
    goal_r0kappa = goal_r0 if goal_r0 is not None else -1.0

    with tracer.context(("pump", "kappa:%d beta:%d f:%d" % (kappa, blocksize, dim4free))):
        with g6k.temp_params(reserved_n=st.r - st.l, goal_r0=goal_r0kappa):
            _wrapped_sieve_ec21(st)                           # first sieve (gauss unless default_sieve == "gpu")
            st.phase = "up"
            while g6k.l > st.l:
                with tracer.context(("pump-step-up", "l:%d r:%d n:%d" % (g6k.l, g6k.r, g6k.n))):
                    g6k.extend_left(1)
                    flast = g6k.l - kappa
                    if not _wrapped_sieve_ec21(st):
                        break
            if goal_r0 is not None and g6k.M.get_r(kappa, kappa) <= goal_r0:
                print("Solution:", str(g6k.M.B[kappa]))
                return flast
            st.phase = "down"
            while g6k.n > 3:
                with tracer.context(("pump-step-down", "l:%d r:%d n:%d" % (g6k.l, g6k.r, g6k.n))):
                    with g6k.temp_params(saturation_ratio=sat_down):
                        ii = g6k.insert_best_lift(scoring_down, aux=st)
                        if ii is not None and increasing_insert_index:
                            st.insert_left_bound = ii + 1
                        else:
                            g6k.shrink_left(1)
                        if goal_r0 is not None and g6k.M.get_r(kappa, kappa) <= goal_r0:
                            print("Solution:", str(g6k.M.B[kappa]))
                            return flast
                        if (not st.down_sieve) or g6k.n <= ds_min_n:
                            g6k.resize_db(max(500, g6k.db_size() / g6k.params.db_size_base))
                        elif not _wrapped_sieve_ec21(st):
                            break
    return flast
```

**T1-c** `main()` 的 argparse（`:748-759` 两个已有参数之后）追加三个开关，便于 A/B 与回滚：
```python
    parser.add_argument("--legacy-pump", action="store_true",
                        help="A/B baseline: call g6k.algorithms.pump.pump exactly as before.")
    parser.add_argument("--skip-final-down-sieve", action="store_true",
                        help="Final pump of each campaign: insert + shrink only, no down re-sieve. Use for fresh-seed "
                             "lotteries (blitz) and the last top repeat; NEVER when the resulting .mat is a handoff basis.")
    parser.add_argument("--down-sieve-min-n-gap", type=int, default=12,
                        help="Intermediate pumps (d >= 100) re-sieve on the way down only while n > d - gap (0 = original).")
```

**T1-d** `run_ec21_campaign` 签名（`:415-429`）整体替换为（新增最后三个形参）：
```python
def run_ec21_campaign(
    node_id: str,
    dim: int,
    seed: int,
    record_norm: int,
    requested_msd: int,
    threads: int,
    work_dir: Path,
    gen_bin: str,
    start_sieve_dim: int = 76,
    top_repeats: int = 3,
    resume_mat: Optional[Path] = None,
    ram_limit_gb: Optional[float] = None,
    max_stagnant_pumps: int = 0,
    legacy_pump: bool = False,
    skip_final_down_sieve: bool = False,
    down_sieve_min_n_gap: int = 12,
) -> bool:
```
`main()` 中 `:794-808` 的调用整体替换为：
```python
        won = run_ec21_campaign(
            node_id=args.node_id,
            dim=dim,
            seed=chosen_seed,
            record_norm=record_norm,
            requested_msd=req_msd,
            threads=threads,
            work_dir=args.work_dir,
            gen_bin=args.gen_bin,
            start_sieve_dim=args.start_sieve_dim,
            top_repeats=args.top_repeats,
            resume_mat=args.resume_mat,
            ram_limit_gb=args.ram_limit_gb,
            max_stagnant_pumps=args.max_stagnant_pumps,
            legacy_pump=args.legacy_pump,
            skip_final_down_sieve=args.skip_final_down_sieve,
            down_sieve_min_n_gap=args.down_sieve_min_n_gap,
        )
```

**T1-e** 替换 `:603-617` 的 pump 调用（`down_stop_d` 变量保留给 `:598` 的打印即可）：
```python
        is_final_pump = step_idx == len(schedule_ds)
        ds_min_n = None if (down_sieve_min_n_gap <= 0 or sieve_dim < 100) else sieve_dim - down_sieve_min_n_gap
        with g6k.temp_params(lift_radius=step_lift_rad, dh_vecs=cur_dh_vecs):
            if legacy_pump:
                pump(g6k, dummy_tracer, 0, dim, f_eff, goal_r0=goal_r0, down_sieve=True, start_up_n=50,
                     prefer_left_insert=pref_left, saturation_error="weaken", verbose=False)
            else:
                pump_ec21(
                    g6k, dummy_tracer, 0, dim, f_eff,
                    goal_r0=goal_r0,
                    down_sieve=not (skip_final_down_sieve and is_final_pump),
                    down_sieve_min_n=None if is_final_pump else ds_min_n,   # a kept final down-sieve runs at full depth
                    start_up_n=80 if sieve_dim >= 100 else 50,
                    prefer_left_insert=pref_left,
                    saturation_error="weaken",
                )
```

**T1-f** `tools/remote_seed_scout.py`：`:54-66` 的 import 列表加入 `pump_ec21`；`:187-201` 替换为（赛马产出的 `.mat` 是交接基，末次 pump 保持全深度下行重筛）：
```python
        with g6k.temp_params(lift_radius=step_lr):
            pump_ec21(
                g6k, dummy_tracer, 0, dim, f_eff,
                goal_r0=goal_r0,
                down_sieve=True,
                down_sieve_min_n=None if d_cur >= target_d else (d_cur - 12 if d_cur >= 100 else None),
                start_up_n=80 if d_cur >= 100 else 50,
                prefer_left_insert=pref_left,
                saturation_error="weaken",
            )
```
（远端独立的 `fast_blitz` 脚本不在本仓库，请对其 pump 调用做同样替换，并传 `down_sieve=False` 给每个 seed 的最后一个 pump。）

### T2. `multi_bucket` 2 → 4（作者默认值）

- `tools/remote_gpu_solver.py:492` 与 `tools/remote_seed_scout.py:150`：`multi_bucket=2,` → `multi_bucket=4,`。
- RAM：分桶缓冲 `bucket_space ≈ 1.2·multi_bucket·N·6 B`（`gpu_sieve.cpp:785-790`）。Node-01 在 `db_limit=N(130)=3.66e8` 时 +5.3 GiB（总 RSS 预计 ≈ 3.66e8×380 B ≈ 139 GiB，仍低于 `--ram-limit-gb 148`）；83.5 GiB 节点在 N(124) 时 +2.2 GiB。`fit_bytes_per_vector` 的斜率会在前两个 pump 后自动包含这部分，RAM 守卫无需改。
- 预期：迭代数约减半（每轮找到的约化对数 ∝ multi_bucket），每轮固定成本（整库 gather 到 pinned 内存、`parallel_sort_cdb`、lenbound）减半，顶层 sieve −8–10%；GPU 处理阶段的 TMAC/s 不变。
- 验证口径：`fable_gpu_duty.py` 输出中同一 n 的 `iters` 应约减半、`ΣT` 下降、`TMAC/s` 不降。

### 部署顺序与验收

1. 本地改完先 `python -m py_compile tools/remote_gpu_solver.py tools/remote_seed_scout.py`，记录新 md5。
2. 先上 **Node-06**（闪电战/赛马，单 seed 78 min 的自然边界）：下一 seed 起用 `--skip-final-down-sieve`（闪电战）或赛马默认；跑完 1 个 seed 对比基线（三个 seed 基线 `tot=4640/4735/4639 s`，各 d 的 `dt` 见 §5.1(b)）。
3. 再上 **Node-05**；**Node-01** 只在下一次（re）launch 或 `[DONE #k]` 边界切换，当前 d=127 pump 不要中断。
4. 验收指标（新旧各至少 1 个完整 seed / 1 个 d≥120 pump）：
   - 时间：`[DONE …] dt=`、`tot=`；`fable_gpu_duty.py` 的 `iters`、`ΣT`、GPU 占空、`TMAC/s`。
   - 质量：同 d 的 `best_exact_norm`、`race_score_S`/`P_msd`、下一 pump 的 `dt`（若基质量下降，下一 pump 会变慢——这是 T1 唯一需要盯的副作用）。
   - 任一节点出现 `SaturationError` 频率上升、`[RAM_GUARD]` 触发或 `pump_wall_sec` 反而变长 → 用 `--legacy-pump` 回滚 T1，或把 `--down-sieve-min-n-gap` 调大到 20。
5. 把前后对比表追加到 `state/MEMORY.md`。

### 给 Gemini 的提示词（可直接粘贴）

```text
任务：按 state/fable_audit_report.md 第六节工单，只做 T1（pump_ec21）和 T2（multi_bucket=4）两项热修。

范围与红线：
- 只改 tools/remote_gpu_solver.py、tools/remote_seed_scout.py 和远端 fast_blitz 脚本中的对应位置；不改 verify_vector.py、mission_daemon.py、monitor_tick.py；不顺手调整 saturation_ratio、db_size_factor、dh_*、lift_radius 等其他参数。
- 不得 kill 正在 pump 中的进程。切换只在 [DONE #k] 打印后 1–2 分钟内进行，用 --resume-mat + --start-sieve-dim 续跑；Node-01 当前 d=127 pump 跑完前不要动它。
- 改前后都记录文件 md5，改后先 python -m py_compile。

步骤：
1. 读第六节 T1-a~T1-f、T2，逐条应用；保留 --legacy-pump 开关作为 A/B 基线。
2. 先部署 Node-06，下一 seed 起使用新代码（闪电战加 --skip-final-down-sieve；赛马默认），跑满 1 个 seed。
3. 用 python tools/fable_gpu_duty.py <campaign.log> 和 [DONE …] 行，产出前后对比表：每个 d 的 dt、tot、同 n 的迭代数/ΣT/GPU 占空/TMAC/s、best_exact_norm、P_msd。
4. 只有 Node-06 的对比表确认“时间下降且 best_exact_norm/P_msd 不劣化”后，才部署 Node-05；Node-01 等下一次 relaunch。
5. 若 pump_wall_sec 变长、SaturationError 变多或 RAM_GUARD 触发：立即用 --legacy-pump 回滚并报告，不要自行再改参数。

汇报格式：改动文件与新 md5；每个节点的部署时间点与所用命令行；前后对比表；未完成项及原因。不要用“预计/应该”代替实测数字。
```

**建议追加到 `AGENTS.md` §2.3 的守则（让 Gemini 的后续迭代自动遵守）**：
```text
- GPU 利用率守则：每个 seed/campaign 的最后一个 pump 不做下行重筛（--skip-final-down-sieve），除非其 .mat 是交接基；中间 pump 用 pump_ec21 的 down_sieve_min_n=d-12；multi_bucket 固定为 4；24h 守卫系数 1.35。
- 任何求解器参数变更都必须先在 Node-06 上以一个完整 seed 做 A/B，用 tools/fable_gpu_duty.py 的迭代数/ΣT/GPU 占空与 best_exact_norm 给出前后对比表，再推广到 Node-05/01；不在 pump 进行中 kill 进程。
```

### 6.4 速推预期（按实测 α≈0.27、下行相≈45% 的 pump 结构推算）

| 场景 | T2 `multi_bucket=4` | T1 末次 pump 关下行 | T1 中间 pump gap=12 | `start_up_n=80` | 合计（单进程） | 再加 G3 双进程 |
| :-- | --: | --: | --: | --: | --: | --: |
| 重装节点中间顶层 pump（d≥124） | −7% | — | −5% | ≈0 | **−12%**，GPU 占空 77%→≈80% | RAM 不允许 |
| 重装节点末次 MSD pump | −7% | −45% | — | ≈0 | **≈ −50%** | RAM 不允许 |
| 闪电战/赛马 seed（MSD 112–122） | −7% | −11%（整 seed） | −5% | −2% | **≈ −23%**（78 → ≈60 min/seed） | ×1.4–1.7 → **≈ 35–40 min/seed 当量**；再做 G9 日程压缩 A/B 可到 25–30 min |

- 单进程顶层的硬天花板是 Qi（CPU 入库 20–24%）与分桶 gather，不改 C++（信任 GPU 长度跳过 `recompute_len`、Qi 与下一轮 B 流水化）就到不了 90%+。
- 对 dim 135 这类“存在性彩票”（每 seed 有解概率 ≈17.5%），seeds/h 直接等比放大成功率，所以 G3 双进程 + G9 日程压缩才是速推主力；对 dim 159/161，决定成败的是末次 MSD pump 的捕获概率，**末次 pump 不要降 `saturation_ratio`、不要缩 gap**，速度留给中间 pump。


---

## 七、继续榨取：第二梯队（GPU 占空已近单进程上限，改榨"每 GPU 小时的有效产出"）

### 7.1 为什么要换目标
单进程顶层 GPU 占空 77%→80% 之后，剩余 20% 是 Qi 入库（CPU 密集，GPU 为 0），只能靠 C++（§7.5）。但 pump 结构与日程里还有 2–5 倍的时间可省，而末次 pump 的几个"概率旋钮"按模型能把捕获概率抬 2–4 倍——这两项的价值远大于再抠 10% 的占空比。

### 7.2 两张决定性的表

**(a) 日程时间模型**（Node-01 dim161 实测 dt(126)=12900 s，每维 ×1.2；从 d=126 的接力基出发，MSD=134）：

| 日程 | 组成 | 总时长 |
| :-- | :-- | --: |
| A 现行：步长 1 + 3 次顶层重复 | 127,128,…,133,134,134,134 | **102 h**（4–5 个会话） |
| B 步长 2 + 3 次重复 | 128,130,132,134,134,134 | 69 h |
| B1 步长 2 + 1 次加强顶层 | 128,130,132,134⁺ | 41 h |
| C 132 → 134⁺ | 132,134⁺ | 28 h |
| D 直跳 134⁺（关下行重筛） | 134⁺ | **17.7 h / 9.7 h**（一个会话内） |

T(d)：126→3.6 h，128→5.2，130→7.4，132→10.7，134→15.4 h。中间 pump 的唯一作用是通过其下行相改善基的 GS 剖面（抬高 γ_MSD），这一贡献可以直接测：每个 pump 结束后记录 `success_prob(g6k, msd, …, R2=4/3)`（比 R2=1.6 敏感）与 `gamma_d(msd)`；若每个中间 pump 只抬 <1%，就该直跳。

**(b) 捕获概率对"有效 lift 半径" R2 的敏感度**（精确 GH，d=134，基于 d=112 检查点剖面；越过 d=126 的基 γ 会更高）：

| R2 | 4/3 | 1.5 | 1.6（代码默认口径） | 1.7 | ≥1.8 |
| :-- | --: | --: | --: | --: | --: |
| dim159 seed111 @134 | 0.001 | 0.21 | **0.93** | 1.00 | 1.00 |
| dim161 seed255 @134 | 0.000 | 0.07 | **0.66** | 1.00 | 1.00 |

R2 不是直接参数，它由末次 pump 顶层实际被 lift 的向量范围决定：`lift_radius`（1.8）、dual-hash 的 `dh_acceptance`（现 5e-6，默认 1e-5，越小筛掉越多候选）、`saturation_ratio`（现 0.375，默认 0.5；库越饱和，目标投影在库中的概率越高）。把这三项在**末次 pump 的最顶 3 层**恢复/放宽（0.5 / 1e-5 / 2.0），按模型相当于 R2 上移 ~0.1，P 抬 2–4 倍；代价是这三层多 50–80% 迭代（约占 pump 的 12–18%）和更多 CPU lift（在 P 阶段与 GPU 重叠，#Ql 从 8.8M 升到 2–3 千万/轮，估计 P 阶段慢 10–20%）。这比 `top_repeats=3`（每次重复 +15.4 h）便宜一个数量级。

### 7.3 第二梯队旋钮

| # | 旋钮 | 预期 | 风险 / A/B 代理指标 |
| :-- | :-- | :-- | :-- |
| H1 | **末次 pump 顶 3 层 boost**：`saturation_ratio=0.5, dh_acceptance=1e-5, lift_radius=2.0`，并把 `top_repeats` 3→1 | 同等 P 下省 30 h/campaign；或同等时间 P ×2–4 | 模型外推；代理：同一 `.mat` 在 Node-06 d=112–116 跑两遍，比 `best_exact_norm`、`#Ql`、`best_lifts()` 最短长度 |
| H2 | **日程**：`--top-step 2`，或从 d≥124 接力基 `--direct-msd` | 102 h → 41 h / 17.7 h | 每个 pump 记录 γ_MSD 与 P(R2=4/3) 的增量，决定是否保留中间 pump |
| H3 | **上升相 big_steps=2**（顶 3 层仍步长 1；作者原生参数） | 上升相 sieve 数减半，每个约慢 1.1–1.2× → pump −20% | 基质量：看下一 pump dt 与 `best_exact_norm` |
| H4 | **下行相每次重筛前插入 2 个**（`down_inserts_per_sieve=2`，第二次用重试后的 best lifts，与 G6K 非重筛模式同机制） | 保留层内重筛减半 → pump −20% | 同上 |
| H5 | **上升相非顶 3 层关 OTF lift**（`lift_radius=0.5`；这些层的 best_lifts 会在下一次 `extend_left`→`initialize_local` 被清空，`control.cpp:181-193`） | 这些层 Qi −20% → pump −2–3% | 无 |
| H6 | **`gpu_bucketer="bdgl"`**（代码已含 `kernel_bdgl_bucketing_2block<160,…>` 实例） | 分桶成本从 ∝N·#B·n 变为 ∝N·n·√#B，B 阶段 25%→~10%，顶层 −15% | 必须 `gpu_triple=False`，每轮约化数减少；A/B 看同 n 的 ΣT |
| H7 | 非顶层 `db_size_factor` 2.77→2.2 | ±10%（更小的库更快但下一层需更多新采样） | A/B |

H3+H4 叠加按结构估算可省 35–40%/中间 pump；与 H2 叠加后，中间 pump 本身就所剩无几，因此**优先级：H1 ≈ H2 ≫ H6 > H3/H4 > H5/H7**。

### 7.4 补丁（在第六节 T1 之上升级；全部是 Python 层，可随时 `--legacy-pump` 回滚）

**T1-b 的 `_PumpState/_wrapped_sieve_ec21/pump_ec21` 整体替换为 v2：**
```python
class _PumpState:
    """Mutable pump state (the original pump() keeps it as attributes on the function object)."""


def _wrapped_sieve_ec21(st) -> bool:
    g6k = st.g6k
    alg = "gauss" if st.phase == "init" else None
    layers_to_top = g6k.l - st.l                                   # 0 at this pump's top layer
    near_top = layers_to_top <= 3
    dh_dim4free = min(g6k.params.dh_dim4free, g6k.l - st.insert_left_bound) if near_top else 0
    tp = {"saturation_ratio": g6k.params.saturation_ratio * st.sat_factor, "dh_dim4free": dh_dim4free}
    if st.up_lift_off and st.phase != "down" and not near_top:
        tp["lift_radius"] = 0.5     # H5: best_lifts of these layers are wiped by the next extend_left -> lifting is wasted CPU
    if st.top_boost and layers_to_top <= 2:
        tp.update(st.top_boost)      # H1: e.g. saturation_ratio=0.5, dh_acceptance=1e-5, lift_radius=2.0
        if "saturation_ratio" in st.top_boost:
            tp["saturation_ratio"] = st.top_boost["saturation_ratio"] * st.sat_factor
    cont = True
    try:
        with g6k.temp_params(**tp):
            g6k(alg=alg, tracer=st.tracer)
    except SaturationError:
        if st.saturation_error == "skip":
            st.down_sieve = False
            cont = False
        elif st.saturation_error == "weaken":
            st.sat_factor /= 2.0
        elif st.saturation_error == "ignore":
            pass
        else:
            raise
    if st.goal_r0 is not None:
        g6k.insert_best_lift(scoring_goal_r0, aux=st)
        if g6k.M.get_r(st.kappa, st.kappa) <= st.goal_r0:
            cont = False
    return cont


def pump_ec21(g6k, tracer, kappa, blocksize, dim4free, *, down_sieve=True, down_sieve_min_n=None,
              goal_r0=None, start_up_n=50, saturation_error="weaken", prefer_left_insert=1.04,
              increasing_insert_index=True, big_steps=1, big_steps_n=20, down_inserts_per_sieve=1,
              up_lift_off=False, top_boost=None):
    """Equivalent of G6K-GPU-Tensor pump() (md5 cafd8b98) with extra knobs:
    down_sieve_min_n       -- pump-down re-sieves only while g6k.n > this (original 50); below: insert + shrink only
    big_steps/big_steps_n  -- original semantics: extend_left(big_steps) while n < big_steps_n, else 1 (H3: big_steps=2, big_steps_n=d-3)
    down_inserts_per_sieve -- inserts between two pump-down re-sieves (H4: 2); the 2nd uses the re-tried best lifts
    up_lift_off            -- H5: lift_radius=0.5 in up-phase layers below the top 3
    top_boost              -- H1: SieverParams overrides applied only in the top 3 layers"""
    st = _PumpState()
    st.g6k, st.tracer, st.kappa = g6k, tracer, kappa
    st.r, st.l = kappa + blocksize, kappa + dim4free
    st.goal_r0, st.saturation_error = goal_r0, saturation_error
    st.prefer_left_insert, st.down_sieve = prefer_left_insert, down_sieve
    st.up_lift_off, st.top_boost = up_lift_off, (dict(top_boost) if top_boost else None)
    flast = blocksize

    g6k.shrink_db(0)
    g6k.lll(kappa, st.r)
    g6k.initialize_local(kappa, max(st.r - start_up_n, st.l + 1), st.r)
    st.sat_factor = 1.0
    st.insert_left_bound = kappa
    st.phase = "up" if g6k.params.default_sieve == "gpu" else "init"
    sat_down = g6k.params.saturation_ratio
    ds_min_n = 50 if down_sieve_min_n is None else max(50, int(down_sieve_min_n))
    n_ins = max(1, int(down_inserts_per_sieve))
    goal_r0kappa = goal_r0 if goal_r0 is not None else -1.0

    with tracer.context(("pump", "kappa:%d beta:%d f:%d" % (kappa, blocksize, dim4free))):
        with g6k.temp_params(reserved_n=st.r - st.l, goal_r0=goal_r0kappa):
            _wrapped_sieve_ec21(st)
            st.phase = "up"
            while g6k.l > st.l:
                with tracer.context(("pump-step-up", "l:%d r:%d n:%d" % (g6k.l, g6k.r, g6k.n))):
                    if g6k.r - g6k.l < big_steps_n:
                        s = (g6k.l - st.l) % big_steps if (g6k.l - st.l) % big_steps else big_steps
                        g6k.extend_left(s)
                    else:
                        g6k.extend_left(1)
                    flast = g6k.l - kappa
                    if not _wrapped_sieve_ec21(st):
                        break
            if goal_r0 is not None and g6k.M.get_r(kappa, kappa) <= goal_r0:
                print("Solution:", str(g6k.M.B[kappa]))
                return flast
            st.phase = "down"
            while g6k.n > 3:
                with tracer.context(("pump-step-down", "l:%d r:%d n:%d" % (g6k.l, g6k.r, g6k.n))):
                    with g6k.temp_params(saturation_ratio=sat_down):
                        k_ins = 0
                        while k_ins < n_ins and g6k.n > 3:
                            ii = g6k.insert_best_lift(scoring_down, aux=st)
                            if ii is not None and increasing_insert_index:
                                st.insert_left_bound = ii + 1
                            else:
                                g6k.shrink_left(1)
                            k_ins += 1
                            if goal_r0 is not None and g6k.M.get_r(kappa, kappa) <= goal_r0:
                                print("Solution:", str(g6k.M.B[kappa]))
                                return flast
                        if (not st.down_sieve) or g6k.n <= ds_min_n:
                            g6k.resize_db(max(500, g6k.db_size() / (g6k.params.db_size_base ** k_ins)))
                        elif not _wrapped_sieve_ec21(st):
                            break
    return flast
```

**日程：`build_ec21_schedule`（`:365-386`）加 `top_step`**：
```python
def build_ec21_schedule(dim: int, start_d: int, msd: int, top_repeats: int = 3, top_step: int = 1) -> List[int]:
    d = max(60, min(start_d, msd))
    seq: List[int] = []
    while d < msd:
        seq.append(d)
        if d < 110:
            d = min(msd, d + 3)
        elif d < 125:
            d = min(msd, d + 2)
        else:
            d = min(msd, d + max(1, top_step))
    for _ in range(max(1, top_repeats)):
        seq.append(msd)
    return seq
```
`run_ec21_campaign` 中 `:525` 改为：
```python
    if direct_msd and is_resumed:
        schedule_ds = [msd] * max(1, top_repeats)        # H2: the relay .mat is already baked (d >= 124) -> go straight to MSD
    else:
        schedule_ds = build_ec21_schedule(dim, eff_start, msd, top_repeats=top_repeats, top_step=top_step)
```

**CLI（`main()` argparse 追加）与形参**（在 T1-c/T1-d 的基础上再加；`run_ec21_campaign` 签名追加同名形参并在调用处传入）：
```python
    parser.add_argument("--final-pump-boost", action="store_true",
                        help="H1: in the top 3 layers of the final pump use saturation_ratio=0.5, dh_acceptance=1e-5, lift_radius=2.0.")
    parser.add_argument("--top-step", type=int, default=1, choices=(1, 2), help="H2: pump step above d=125.")
    parser.add_argument("--direct-msd", action="store_true", help="H2: with --resume-mat, pump straight at MSD (x top-repeats).")
    parser.add_argument("--up-big-steps", type=int, default=1, choices=(1, 2), help="H3: extend_left step below the top 3 layers.")
    parser.add_argument("--down-inserts-per-sieve", type=int, default=1, help="H4: inserts between pump-down re-sieves.")
    parser.add_argument("--up-lift-off", action="store_true", help="H5: disable OTF lifting in up-phase layers below the top 3.")
    parser.add_argument("--gpu-bucketer", type=str, default="bgj1", choices=("bgj1", "bdgl"),
                        help="H6: GPU bucketer (bdgl forces gpu_triple=False).")
```
`SieverParams(...)`（`:478-503`）中：`gpu_bucketer=gpu_bucketer, gpu_triple=(gpu_bucketer == "bgj1"),`。

**T1-e 调用点 v2：**
```python
        is_final_pump = step_idx == len(schedule_ds)
        ds_min_n = None if (down_sieve_min_n_gap <= 0 or sieve_dim < 100) else sieve_dim - down_sieve_min_n_gap
        boost = {"saturation_ratio": 0.5, "dh_acceptance": 1e-5, "lift_radius": 2.0} if (final_pump_boost and is_final_pump) else None
        with g6k.temp_params(lift_radius=step_lift_rad, dh_vecs=cur_dh_vecs):
            if legacy_pump:
                pump(g6k, dummy_tracer, 0, dim, f_eff, goal_r0=goal_r0, down_sieve=True, start_up_n=50,
                     prefer_left_insert=pref_left, saturation_error="weaken", verbose=False)
            else:
                pump_ec21(
                    g6k, dummy_tracer, 0, dim, f_eff,
                    goal_r0=goal_r0,
                    down_sieve=not (skip_final_down_sieve and is_final_pump),
                    down_sieve_min_n=None if is_final_pump else ds_min_n,
                    start_up_n=80 if sieve_dim >= 100 else 50,
                    prefer_left_insert=pref_left,
                    saturation_error="weaken",
                    big_steps=up_big_steps,
                    big_steps_n=(sieve_dim - 3) if up_big_steps > 1 else 20,
                    down_inserts_per_sieve=down_inserts_per_sieve,
                    up_lift_off=up_lift_off,
                    top_boost=boost,
                )
```

速推组合（重装节点，从 ≥d124 的接力基起）：
```text
--resume-mat <relay.mat> --start-sieve-dim <d> --direct-msd --top-repeats 1 --final-pump-boost --skip-final-down-sieve --up-big-steps 2 --up-lift-off --ram-limit-gb 148
```
（`--skip-final-down-sieve` 只在该 `.mat` 不再交接时使用；`--direct-msd` 之前先用 H2 的 γ_MSD 增量确认中间 pump 确实只抬 <1%。）

### 7.5 C++/CUDA 级项目（Gemini 内核工单候选，按性价比）

| # | 项目 | 定位 | 预期 |
| :-- | :-- | :-- | :-- |
| K1 | Qi 中对 transaction_db 的 `recompute_len`（NOYR 下 O(n²)）改走已有 GPU R 路径 `gpu_recompute_task`（`gpu_sieve.cpp:398-420`，上下文切换时已对全库这么做） | `gpu_sieve.cpp:564-575` `gpu_sieve_delayed_replace` | Qi −35% → 顶层 sieve −7% |
| K2 | 分桶 gather 按 `db` 物理顺序顺序扫描（按 `db[i].len < 1.1·lenbound` 过滤）代替按 `cdb` 顺序随机 gather | `GPUStreamGeneral.cu:2142-2163 send_X_range`，`gpu_sieve.cpp:944 gpu_bucketing` | B 的主机侧 3.5 s/轮 → ~1 s，顶层 sieve −8–10% |
| K3 | 修 `global_init`/`dh_init` 只绑流 0 的问题，恢复 `streams_per_thread=2` | `gpu_sieve.cpp:692-699`、`GPUStreamGeneral.cu` 构造/`malloc` | P 阶段 kernel 间隙更小，+2–4% |
| K4 | VECDIM 16 粒度（144）需改 `total_h_stacks = VECDIM/32`（`:854,935`）及 WMMA k 循环 | `GPUStreamGeneral.cu` | n∈[129,134] −10%；工作量大，优先级低 |
| K5 | Qi 与下一轮 B 流水化 | 全局 | 上限 20%，研究级，暂不做 |

### 7.6 概率旋钮的 A/B 代理（直接成功事件太稀少，不能用来评估）
1. 同一 `.mat`、同一 seed，在 Node-06 以 d=112→116 各跑一遍 `--final-pump-boost` 开/关：比较顶层 `best_exact_norm`、`#Ql`、每层 `g6k.best_lifts()` 的最短长度（RecordWatcher 可顺手记录 `min(_l2)`），以及该 pump 的 dt。
2. 每个 pump 结束后额外记录 `success_prob(g6k, msd, record_norm-0.5, R2=4/3)` 与 `gamma_d(msd)`：用 R2=4/3 的高敏感度放大基质量变化，判断中间 pump 是否值得（H2）。
3. H3/H4/H6/H7 用 `tools/fable_gpu_duty.py` 的同 n ΣT 与下一 pump 的 dt 判定。

### 7.7 速推顺序建议
1. 立即：T1+T2（第六节）+ H5（零风险）。
2. 同日：Node-06 用同一 `.mat` 做 H1 的 A/B 代理与 H6 的 ΣT 对比（各一个 d=112–116 的 pump，约 1 h）。
3. 下一次重装节点 relaunch：`--direct-msd --top-repeats 1 --final-pump-boost`（若 H1 代理不劣化），一个会话内完成一次 d=134 顶层尝试，而不是 102 h。
4. H3/H4 在赛马/闪电战上 A/B 后再决定是否用于重装节点。


### 7.8 本轮（第二轮）给 Gemini 的提示词

```text
第二轮任务：按 state/fable_audit_report.md 第七节。第一轮 T1/T2 的 Node-06 对比表出来之前，本轮只改代码、不部署（第 1、4 步是纯代码，可以立刻做）。

按顺序做 5 件事，每件做完先停下汇报，再进下一件：
1. 代码升级，不改默认行为：用 §7.4 的 pump_ec21 v2 替换 T1-b；加 §7.4 列出的 CLI 开关（--final-pump-boost / --top-step / --direct-msd / --up-big-steps / --down-inserts-per-sieve / --up-lift-off / --gpu-bucketer，全部默认关或等价旧行为）；build_ec21_schedule 加 top_step；SieverParams 的 gpu_bucketer/gpu_triple 接 CLI。python -m py_compile，记录新 md5。→ 汇报：改动摘要、md5、每个开关默认值。
2. 双进程，只在 Node-05/06 的低维段（闪电战 / 赛马 Stage-1）：按 §5.3 G3 的脚本，各 --threads 6、独立 work-dir；同时改 monitor_tick.py 的 REMOTE_PROBE_CMD，让 ===LIVE_STATUS=== 与 ===WINS=== 段同时读取 /opt/svp_work/*/live_status.json 与 /opt/svp_work/*/candidates_breaking_record.jsonl；先确认 lscpu 的超线程兄弟关系再决定是否 taskset。先在 Node-06 跑满一个 seed 周期。→ 汇报：两进程 tot= 之和 vs 单进程基线 78 min/seed、RAM 峰值、GPU 占空（tools/fable_gpu_duty.py）。
3. H1 的 A/B 代理（Node-06，同一 .mat、同一 seed，d=112→116）：--final-pump-boost 开/关各跑一遍，记录顶层 best_exact_norm、#Ql、best_lifts() 最短长度、dt。→ 汇报表格。不劣化才允许在重装节点使用。
4. 在 run_ec21_campaign 每个 pump 结束处新增记录：success_prob(g6k, msd, record_norm-0.5, R2=4/3) 与对应 gamma，写进 status_payload（键 p_succ_msd_r43、gamma_msd）。这是判断中间 pump 是否值得（H2）的依据。
5. 重装节点 relaunch 预案，只准备不执行：--resume-mat <relay.mat> --start-sieve-dim <d> --direct-msd --top-repeats 1 --final-pump-boost --skip-final-down-sieve --up-lift-off --ram-limit-gb 148。等 Node-01 当前 d=127 pump 自然结束、且第 3 步通过后，在下一次 relaunch 时使用。

红线同第一轮：不 kill 进行中的 pump；不碰 verify_vector.py；不改 saturation_ratio / db_size_factor / dh_* 的全局默认值（H1 只通过 top_boost 作用在末次 pump 的顶 3 层）；H3/H4/H6/H7 本轮不做；不要把第 2、3 步合并到同一个 seed 上跑，会混淆对比。
汇报格式：每一步一张实测数字表 + 实际命令行 + md5；没做完的写明卡在哪。不要用"预计/应该"。
```

发送要点：一条消息发完整，不要拆；明确"第 1、4 步现在做，第 2、3、5 步等第一轮对比表"；要求它先回 diff 摘要再动节点。第三轮再放 H3/H4/H6。


### 7.9 "部署后立即生效"的切换方案（2026-12-20 ~07:40 UTC 现场：Node-06 在跑 T1/T2 金丝雀 d=108，Node-05 在跑旧版闪电战，Node-01 在 d=127 pump）

原则：代码文件热替换不影响运行中的进程；要立即用上就必须重启，而 `.mat` 在每个 pump 开始前已存盘（`remote_gpu_solver.py:543`），所以**在每个节点的下一条 `[DONE #k]` 后 1–2 分钟内 kill 并用 `--resume-mat` 续跑**，损失只是下一 pump 的起爬段。不要在 pump 中途 kill。

| 节点 | 什么时候切 | 切成什么 | 代价 |
| :-- | :-- | :-- | :-- |
| Node-05（旧版闪电战） | 下一条 `[DONE #k/11]` 后 | 双进程新版（T1+T2+H5）：各 `--threads 6`、独立 work-dir、`--skip-final-down-sieve --up-lift-off`，先改 `monitor_tick.py` 探针读 `/opt/svp_work/*/` | ≤1 个 pump 起爬；之后 Node-05 的 `tot=` 直接与它自己的基线（4640/4735 s）比 |
| Node-06（T1/T2 金丝雀） | 跑完当前 seed（约 1 h，这是唯一干净的逐 d 对比表） | 同 Node-05 双进程 | 无 |
| Node-01（dim159 d=127） | `[DONE #1] d=127` 后立即：先 `scp` 回 `ckpt_dim159_seed111.mat`（d=127 接力基），再 kill 刚起爬的 d=128 | 直跳 MSD=131、只上升、顶层加强（见下）；若新开关尚未部署，用 v1 的等价写法 | 填满本会话剩余 ~7 h，否则守卫拒绝 d=128 后该卡空转到会话结束 |

Node-01 的 relaunch（新开关已部署时）：
```text
--targets 159:3296:131:111 --resume-mat /opt/svp_work/ckpt_dim159_seed111.mat --start-sieve-dim 131 --direct-msd --top-repeats 1 --final-pump-boost --skip-final-down-sieve --up-lift-off --ram-limit-gb 148 --max-stagnant-pumps 3 --threads 12
```
v1 等价写法（没有 `--direct-msd/--final-pump-boost/--up-lift-off` 时）：`--start-sieve-dim 131` 配 MSD=131 本身就让 `build_ec21_schedule` 只产出 `[131]`，再加 `--top-repeats 1 --skip-final-down-sieve` 即可。时间核算：T(131) ≈ 8.9 h，只上升 ×0.55、顶层加强 ×1.15 ≈ 5.6 h；若 `[DONE #1]` 晚于 09:30 UTC 则改 MSD=130（≈4.7 h）。第一个 pump 没有 `pump_timings`，24h 守卫不会拦，必须人工核对剩余小时数 ≥ 1.3 × 估算。

本轮给 Gemini 的提示词（替换"一定要全部部署"）：
```text
现在把已验证的部分立即用上，方式是"下一条 [DONE] 处切换"，不是 kill 进行中的 pump：
1. Node-05：下一条 [DONE #k/11] 后 1–2 分钟内 kill，按 §5.3 G3 起两个新版进程（T1+T2+H5：各 --threads 6、独立 work-dir、--skip-final-down-sieve --up-lift-off），先把 monitor_tick.py 探针改成读 /opt/svp_work/*/live_status.json 与 */candidates_breaking_record.jsonl。之后每个 seed 的 tot= 直接对比它自己的基线 4640/4735 s。
2. Node-06：让当前金丝雀 seed 跑完出逐 d 对比表（约 1 h），然后同样切双进程。
3. Node-01：盯 [DONE #1] d=127。出现后立刻 scp 回 /opt/svp_work/ckpt_dim159_seed111.mat（d=127 接力基），kill 刚起爬的 d=128，用报告 7.9 的命令直跳 MSD=131（只上升、顶层加强、1 次）；若新开关没部署完，用 7.9 的 v1 等价写法。09:30 UTC 之后才 DONE 的话改 MSD=130。启动前人工核对剩余会话小时数 ≥ 1.3 × 估算（5.6 h）。
4. 第二轮第 1、4 步的代码（pump_ec21 v2、开关、p_succ_msd_r43/gamma_msd 记录）继续做，赶在 Node-01 切换前部署最好，赶不上就用 v1 写法，不要为此推迟切换。
红线不变：H3/H4/H6/H7 不上；不碰 verify_vector.py；不改全局默认参数；每个节点切换前后各贴一条命令行和 [DONE] 行。
```

## 八、路线评估（细读 Antigravity 会话 #0–#1398 + 现场核实 @ 2026-12-20 09:25 UTC）

### 8.1 现场事实（全部实测，只读取得）
| 项 | 实测 |
| :-- | :-- |
| 官网 09:22Z | dim133 **#147 Chongyang Wang 2852**（seed 880396，12-20）→ 我方 2884 退居 #148；dim135 #136 我方 2907 仍为该维第 1 |
| 159–166 带 | 159=3296（Jingzhou Xu，**12-19**）；161=3304（Dong Xiaole，**12-20**）；165=3349（Matsuoka，12-12）；162=3325 / 166=3376（Zhao-Ding-Yang，2024-05-04，seed 0）；163=3333（2026-03-15，seed 0） |
| Node-01 | `[DONE #1] d=127 best=3361.62 (AF 1.05608) dt=14596.8s`（上升段 ≈1.9 h，下降筛 ≈2.2 h）；09:19:30Z 起 `--direct-msd` MSD=130 只上升+顶层加强；daemon 估 4.99 h；宿主 24 h 硬墙 **15:20:23Z** |
| Node-05 / 06 | dim162 s13588 / dim163 s25553 均在 d=114（d=112 耗时 805/828 s）；会话剩余 7.35 h / 5.48 h（≈16:40Z / 14:48Z 断） |
| 本地状态 | `daemon_latest.verified_win_dims=[135]`（dim133 已被 verify 剔除）；`state/MEMORY.md §4` 仍写 "2/2 live, dim133 #147"（过期）；Node-05 `last_log` 仍是旧 dim135 blitz 行（多子目录探针读到 a/b 旧日志） |

### 8.2 判断：方向对，节奏与余量不对
1. **方向正确**：总榜按维度排，要进前列只能打 159–166 的高 AF 老纪录；目标对数 159≈190 对、162≈195、163≈186、166≈330，与 Node-01 在 MSD 130–131 的 f=29–32 匹配。放弃 130–140 低维是对的——133 在 7 小时内就被同日对手（2852，AF 0.981）刷掉，说明低维入口是跑步机，不值得回头。
2. **Node-01 本轮是赌注而非"稳"**：估 4.5–5.0 h 对 6.0 h 墙（1.3× 规则按 23.5 h 口径其实没过）。若上升段实测 α=0.27（§五实测）而非 0.20，d=130 ≈ 1.9 h×1.27³×顶层加强 ≈ 4.9–5.3 h → 14:15–14:40Z 收，余量 <1 h。完成概率估 75–85%。d=127 接力基已三份落盘（本地 `Node-01_dim159_seed111_d127_relay.mat`），失败只损失 GPU 时数，不损失进度。
3. **烘焙厂赶不上会话墙**：按 ×1.2/维外推，Node-05 到 d=124 `[DONE]` ≈15:10Z（126 要到 17:30Z+，会话 16:40Z 断）；Node-06 到 d=122 ≈13:10Z（124 在断连之后）。实际交付将是 **d=124 / d=122** 接力基，不是计划里的 126/125。Node-01 从 d=122 直跳与从 126 直跳耗时相近，只是 P 略降，可接受，但计划文字要改。
4. **对手就在同一赛道上**：159（12-19）、161（12-20）、165（12-12）本月全部被刷，至少 3 组在用 GPU 筛 159–166。我方 159 即使 14:00Z 拿下，也可能像 133 一样被快速覆盖；161 今日刷到 3304 后，seed 255 的 d=126 基（3502，AF 1.095）已基本失去价值，Gemini 把它从靶表后移是对的。
5. **P_succ(130)=1.0000 没有验证过**：同一模型对 dim161@d=126（AF 1.095）也打 1.0000；唯一校准点是 dim135 的 P_msd≈0.18×6 颗种子≈1 命中。把它当"高但未知"，不要当确定。
6. **决胜轮带着未 A/B 的开关**：`--final-pump-boost`（顶 3 层 saturation 0.5 / lift_radius 2.0）与 `--up-lift-off` 都没跑过第二轮第 3 步的 A/B（用户 15:39 已明示授权，不算违规），但 saturation 0.5 会让顶层多筛 ~30–50% 迭代，正好压在最紧的时间余量上。
7. **今晚的硬断点没有预案**：三节点 14:48Z–16:40Z（22:48–00:40 北京时间）全部到 24 h 墙，重连需人工（新 cloudflared URL、sshd、bundle 复装）。`mission_daemon` 每条 `[DONE]` 拉 `.mat`，进度不丢，但若无人值守，三卡要黑到次日。

### 8.3 对路线的具体修正（只建议，不改脚本）
- 保持 159 → 162 → 163 → 166 顺序；162/163 现实上需要 MSD 131–132（N(131)=4.22e8×366.65 B≈144 GiB 刚好在 148 GiB 内；N(132)≈167 GiB 超限，须 db_limit 封顶）且多半要 2–3 颗种子轮换 → 以"天"计，不是"今天"。
- 烘焙厂改"宽"不改"深"：每个靶维烘 2–3 颗小行列式种子到 d=122–124，而不是 1 颗到 126；Node-01 每 5–6 h 消耗一个基，种子多样性比最后 2 维更值钱。
- 立即写好 Node-01 新会话首条命令（从 d=127 基或 d=130 收尾基 `--direct-msd` 131 + boost），并安排 22:30–00:40 的重连值守；否则接受三卡夜间停机。
- 日志里把实际 MSD 的 P_succ 与结果逐轮对照后再引用；向用户汇报改为"1 个在榜（135）"，并把 `MEMORY.md §4` 的 dim133 条目标记为已被 2852 覆盖。

### 8.4 给 Gemini 的第三轮修正工单提示词（2026-12-20 09:40 UTC 起草）
```text
第三轮任务：按 state/fable_audit_report.md 第八节（路线评估）做修正。本轮不改筛法参数、不动任何运行中的 pump，重点是在今晚 24h 断连前把预案和交接做完。

按顺序做 6 件事，每件做完先停下汇报，再进下一件：

1. 状态纠偏（只改文档与汇报口径）：官网自 09:07Z 同步起 dim=133 纪录已是 2852（Chongyang Wang, seed 880396, 2026-12-20），我方 2884 退居该维第 2，daemon 的 verified_win_dims 已只剩 [135]。把 state/MEMORY.md §4 的 dim133 条目改为"已被 2852 覆盖，不再回打 133/134"，以后汇报一律写"1 个在榜（135）"。→ 汇报：改动行，以及重新 sync 后 leaderboard_targets.json 中 133/135/159/161/162/163/166 的 record_norm / contestant / subm_date 表。

2. Node-01 预案（只准备、不执行，不碰正在跑的 d=130）：
   a. 用 uptime -s 核对三节点 24h 硬墙时刻（估：Node-06 ≈15:04Z、Node-01 15:20Z、Node-05 ≈16:55Z，即北京 23:04 / 23:20 / 00:55），写进 MEMORY.md。
   b. 写好新会话首条命令，两条都准备，由我决定用哪条：
      A：Node-01 用 Node-05 回传的最新 dim162 seed13588 .mat 直跳 MSD=131（--direct-msd --top-repeats 1 --final-pump-boost --skip-final-down-sieve --up-lift-off --ram-limit-gb 148 --max-stagnant-pumps 3 --threads 12）。注明 N(131)≈4.22e8×366.65 B≈144 GiB，被 148 GiB 上限轻微封顶属预期；MSD=132 必须 db_limit=N(131)。
      B：Node-01 从 state/checkpoints/Node-01_dim159_seed111_d127_relay.mat 直跳 159@MSD=131（--skip-final-down-sieve 下 d=130 收尾基与 d=127 基几乎相同，不要用收尾基）。
      命中时：本会话剩余 <2 h，不再起新 pump，只做验算、提交、备份。
   c. A、B 的墙钟估算：以 d=127 上升段实测 ≈1.9 h 为基，分别按 α=0.20 与 0.27 外推到 131，再乘顶层加强系数，写明每个系数的取值依据。只给公式和数字，不下结论。

3. 烘焙厂改口与交接：按 ×1.2/维外推，Node-05 会话内只能到 d=124 [DONE]（≈15:10Z），Node-06 只能到 d=122（≈13:10Z，124 大概率赶不上）。
   a. 确认 mission_daemon 在每条 [DONE] 后都把两节点最新 .mat 拉回了 state/checkpoints/（列文件名、mtime、字节数）。
   b. 写好两节点新会话续跑命令（--resume-mat 最新基 + --start-sieve-dim 下一档）。
   c. 写"宽不深"方案：下一会话每个靶维（162、163，再加 166）各取 svp_scan_small_p 排名前 3 的种子，按 §5.3 G3 双进程各 --threads 6 跑到 d=118，再转单进程逐颗到 d=124；附 RAM 依据（N(120)×404 B≈33 GiB/进程，双进程 <75 GiB 熔断线）。
   → 汇报：两节点当前 d、最新 [DONE] 行、已回传 .mat 清单、两条续跑命令。

4. 断连值守手册（一页，写入 state/reconnect_runbook.md）：从 Colab 重开 runtime 到三卡重新上线的精确命令：cloudflared 新 URL → 更新 cluster/ssh_config 与 nodes.json → 从 artifacts/colab_sm80_cuda13_bundle.tar.gz 复装 → md5 核对 tools/ 三个脚本 → 按第 2、3 步命令起跑 → monitor_tick --no-launch 验证。每步标注 12-19 晚的实测耗时，并标出必须我亲手点的步骤。

5. P_succ 可信度表（只读日志，不改代码）：把到目前为止每个 pump 的预测 P 与实际结果对照成表：dim135 blitz 各种子的 P_msd 与命中（6 颗约 0.18 → 1 命中）、dim159 d=126/127 的 P 与未命中、dim161 d=126 的 P_succ(130)=1.0；d=130 出结果后补一行。以后汇报引用 P 必须附这张表。

6. 探针修正：daemon_latest.json 里 Node-05 的 last_log 仍是旧 dim135 blitz 行（多子目录探针读到 /opt/svp_work/a|b 旧日志）。把 monitor_tick.py / mission_daemon.py 的选取逻辑改为"取 mtime 最新的 live_status.json / campaign.log"，py_compile，记前后 md5，用 --no-launch 实测一次。

红线：Node-01 的 d=130 pump 在 15:20Z 前无论看起来多慢都不许 kill；不碰 verify_vector.py；不改 saturation_ratio / db_size_factor / dh_* / lift_radius 全局默认值；不回打 133/134；会话剩余时间不够一整轮时不起新顶层 pump；H3/H4/H6/H7 不上。
汇报：每步一张实测数字表 + 实际命令行 + md5；没做完的写明卡在哪；不用"预计/应该"，所有估算附公式与取值。
```

## 九、算力体检：三张 A100 到底卡在哪（只读实测 @ 2026-12-20 15:08–15:16 UTC）

### 9.1 平台没有限频（三卡 nvidia-smi 实测）
| 标签（ssh_config） | 实际硬件 | SM 时钟 / 上限 | 功耗 / 上限 | 限频原因 | MIG / ECC / 模式 | CPU steal |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Node-06（新，15:00Z 开机） | A100-80GB / 167.1 GiB | 1410 / 1410 MHz（满载） | 350–377 / 400 W | 无 | Disabled / Enabled / Default | 0.0% |
| Node-05（旧，16:43Z 到墙） | A100-40GB / 83.5 GiB | 1410 / 1410 MHz（满载时） | 371 / 400 W | 无 | 同上 | 0.0% |
| Node-01（新，14:31Z 开机） | A100-40GB / 83.5 GiB | 210 MHz（**空闲**） | 46 W | 无 | 同上 | 0.0% |

张量相位 P 的吞吐 108–131 TMAC/s = A100 FP16 稠密峰值 156 TMAC/s 的 70–84%。核函数本身不是瓶颈。

### 9.2 容量真正消耗在哪（日志 L/B/P/Qi/T 列实测）
- **内存/向量决定能筛多深，不是显存**：库在系统 RAM，370.65 B/v（d=130 实测 RSS 126.35 GiB，N(130)=3.66e8）。显存只用 2–4 GB，40/80 GB 显存 95% 空着是 G6K-GPU-Tensor 的设计（每批 65,536 向量上卡）。80GB 比 40GB 多出的显存对筛深度无用；167 GiB 比 83.5 GiB 多出的 RAM 才是 d_full 130 vs 124/125 的全部来源。
- **6 核 2.2 GHz 宿主让 GPU 空转 15–30%**：n=127 It29：B 8.12 + P 16.85（GPU）| Qi 3.81（CPU）/ T 29.03 → GPU 86%；每个新 n 的头几轮 Qi 占 33–54%（n=126 It5 10.63/32.12；n=108 It0 2.45/4.50）；整段 pump 的 GPU 占空 68–77%。
- **低维段 GPU 闲一半**（n<110 占空 16–50%）→ 双进程是对的，RAM 允许到 d≈118–120（33 GiB/进程）。
- **空转时间 > 任何内核调优**：今天 80GB 卡 13:58Z 跑完 d=130 后至 15:09Z 新卡起跑，空 1.2 h；原卡因 Delete runtime 丢失槽位；新 Node-01 的 dim159@129 跑 18 分钟被杀改任务；15:09Z 起的两条 blitz 到 15:16Z GPU 仍 0%（在扫 5 万种子/维，CPU 99.8%）。

### 9.3 本次新发现（可立即动）
1. **两台新节点的大页（THP）失效**：旧 Node-05 的 libG6K.so（md5 f489242dbae9，= artifacts/g6k_m144_so.tar.gz 内版本，含 madvise×2）进程 RSS 56.3 GB 中 AnonHugePages 53.1 GB（94%）。新 Node-01 / Node-06 在本机重新编译的 libG6K.so（md5 32179345217f / 7fdb0db02423，kernel/*.cpp 无 madvise 行）→ AnonHugePages = 0（Node-06 pid 5430 RSS 13.4 GB 仍为 0）。THP 模式为 madvise 且 sysfs 不可写，只能靠二进制里的 madvise。修法：用 artifact 的 libG6K.so 覆盖后重启进程（Node-06 刚起 7 分钟，代价最小）。
2. **Node-06 的 schedule=[132,132] 两轮均带下降筛**：d=127 全 pump 4.05 h（上升 1.9 + 下降 2.2），d=130 只上升+加强 4.64 h；按 ×1.25/维外推，132 一轮含下降筛 ≈ 10–13 h，两轮 ≈ 20–26 h，对 23.4 h 会话，第二轮大概率被墙砍掉。--dh-dim 28 的 CPU 代价未测。
3. **P_succ(130)=1.0000 已被证伪**：d=130 结果 3334.63（AF 1.04760），未破 3296；同轮 p_succ_msd_r43（R2=4/3）= 0.0336 与结果一致。以后只用 R2=4/3 口径。
4. **nodes.json 标签与硬件全反**：Node-01/05 写 80GB/167 GiB 实为 40GB/83.5；Node-06 写 40GB 实为 80GB/167。守护进程读实测值不受影响，但人读会错。

### 9.4 能解锁多少（按收益/成本）
| 杠杆 | 预期收益 | 成本 / 风险 |
| :-- | :-- | :-- |
| 补回大页（artifact libG6K.so） | CPU 相位 −10～30%，整体 ≈ −5～10% 墙钟 | 重启一次进程 |
| 对手配方：d_sieve=126–128 + dh_dim 28 / d4f 33（dim161 榜首 6.56 h 实录） | 让 83.5 GiB 卡从"烘焙"变"收割"，等效 +3～5 维 | 已编码未验证；应由 40GB 卡在 dim159 上先验证，而不是刷 136–153 |
| [132,132] → top-repeats 1 或 --skip-final-down-sieve | 保证本会话出结果 | 无 |
| MAX_SIEVING_DIM 144→136 | −16 B/v（−4%）≈ +0.3 维 | 重编译 |
| 坐标 int16→int8（Entry.x 288→144 B） | −39% B/v → +3 维（167 GiB：130→133；83.5 GiB：124→127） | 多日内核改造，需溢出保护；用 dim135 s61484→2907、dim141 s108354→2908 做已知解回归 |
| 显存装库 / NVMe 盘外筛 / 加卡 | — | 前两者要重写筛法（Qi 随机访问会爆），加卡受一账号一会话限制 |

### 9.5 给 Gemini 的第四轮工单提示词（2026-12-20 15:30 UTC 起草；Node-06 的 d=132 已于 15:09Z 起跑，第 1 步时间敏感）
```text
第四轮任务：按 state/fable_audit_report.md 第九节（算力体检）做 3 件立即项 + 2 件收尾。先做第 1 件：Node-06 的 d=132 已起跑，每拖 1 分钟重启代价多 1 分钟。

1. Node-06（80GB/167GiB）：补回大页 + 改 schedule。这是我批准的唯一一次中途 kill（起跑不到 30 分钟）。
   a. 本地解包 artifacts/g6k_m144_so.tar.gz，核对 kernel/libG6K.so md5=f489242dbae9、grep -ac madvise 结果为 2。
   b. Node-06 上先 `ldd /opt/svp_stack/g6k-gpu/g6k/siever.cpython-311-x86_64-linux-gnu.so | grep -i g6k` 确认实际加载路径；把现有 libG6K.so（md5 7fdb0db02423，无 madvise）改名备份，覆盖为 artifact 版并核对 md5。
   c. 重启命令只改两处：--top-repeats 1，加 --skip-final-down-sieve；其余不变（--direct-msd --start-sieve-dim 132 --dh-dim 28 --up-lift-off --ram-limit-gb 148，接力基 Node-01_dim159_seed111_d127_relay.mat）。理由：d=127 全 pump 4.05 h（上升 1.9 + 下降 2.2），d=130 只上升 4.64 h，按 ×1.25/维，132 含下降筛一轮 10–13 h、两轮 20–26 h，超出 23.4 h 会话；只上升一轮约 6–8 h。
      --targets 只留 159 一个：162/163 不许从 d=76 从头跑，等 Node-05 回传的 dim162 d=124 基（约 16:00Z）到了再单独起。
   d. 起跑后等 RSS > 5 GB 读 /proc/<pid>/smaps_rollup 的 Rss 与 AnonHugePages，后者必须 > 0；若为 0 或进程起不来，换回备份并报告，不要试第三种。
   → 汇报：ldd 路径、换前/换后 md5、切换前后命令行、[START_EC21] 行（d_full/db_limit/MSD）、Rss/AnonHugePages 读数、nvidia-smi 功耗与时钟、第一批筛循环行、按上面公式算的预计完成时刻。

2. Node-01（40GB/83.5GiB）：停掉 136–153 blitz，改做对手配方验证。
   a. 两条 blitz 若仍在扫种子（GPU 0%）立即 kill；若已进筛循环，等下一条 [DONE] 再 kill。先按第 1 步方法换 libG6K.so（当前 md5 32179345217f）。
   b. 启动单进程：dim=159 seed=111，--resume-mat /opt/svp_work/Node-01_dim159_seed111_d127_relay.mat --direct-msd --start-sieve-dim 127 --top-repeats 1 --skip-final-down-sieve --dh-dim 28 --up-lift-off --ram-limit-gb 73 --threads 12。这是 161 维榜首备注配方（d_sieve=128 + dh_dim 28 / d4f 33，6.56 h）在我们栈上的第一次验证，f=32。
   c. 汇报 START 行里 db_limit 与 N(127)=2.36e8 的比值（封顶比例），以及 R2=4/3 口径的 p_succ_msd_r43；不要再引用 P_succ(130)。
   d. 以后任何 blitz 的种子预筛必须与上一颗种子的筛法并行，不许 GPU 等扫描（今天 15:09–15:16Z 两条进程 GPU 0%、CPU 99.8% 在扫 5 万种子/维）。
   → 汇报：kill 时刻与当时状态、.so md5、启动命令行、START 行、AnonHugePages 读数、以 d=127 上升 1.9 h 为基的预计完成时刻（写明 40GB 带宽折算与 dh_dim 28 的额外系数取值）、结束后的 [DONE] 行与 best。

3. Node-05（旧卡，16:43Z 到墙）：不碰。等 d=124 [DONE] 落盘并确认 .mat 已回传本地；到墙后我只点 Reconnect，不点 Delete。→ 汇报：[DONE] 行、本地 .mat 文件名/字节数/mtime。

4. 把大页补丁固化进部署链：检查 artifacts/g6k_max144_src_patch.tar.gz 与 bundle 源码里有没有 madvise(MADV_HUGEPAGE)；没有就加进去，并让 bootstrap 优先安装 artifact 的 libG6K.so（md5 核对）而不是现场重编。→ 汇报：改动文件、新 md5、下次新节点起栈时的核对命令。

5. 纠正标签：cluster/nodes.json 的 expected_gpu/expected_ram 与 AGENTS.md 第 1 节硬件表改成实测（Node-06 = 80GB/167.1 GiB + NVMe；Node-01、Node-05 = 40GB/83.5 GiB），不改任何逻辑。→ 汇报：改动行。

红线：除第 1、2 步点名的两次 kill 外不杀任何进程；不碰 verify_vector.py；不改 saturation_ratio / db_size_factor / dh_* 全局默认值（--dh-dim 28 只走命令行）；不加本轮未点名的开关；所有估算附公式与取值；没做完的写明卡在哪，只报实测数字。
```

## 十、接手计划（2026-12-20 23:20 UTC 起，Gemini 停摆后由 Fable 直接值守；用户指令："你来继续吧 / 卡你继续用就行 / 调整正确了开始速推"）

### 10.1 为什么一夜无进展（实测）
- Node-06（167 GiB）159@132 那一发：`--dh-dim 28`，而顶层 n=132 只有 l=27 个自由维。`siever.pyx reset_dual_vecs`：`k=min(dh_dim, dh_d4f, l-ll)`，`k<dh_dim` 时把双哈希向量置零 → **最关键的一层没有库外对提升**，结果 3309.13（差 13.6），模型 p_succ_msd_r43=0.108。
- Node-05/01（83.5 GiB）跑 162@128 / 163@128：p_succ_msd_r43 = 0.000585 / 0.000033，等于纯烤基，烤出的 d=128 基对 f=30–31 的大卡攻击帮助有限。

### 10.2 现行配置（本节是 cron 巡检的依据）
| 节点 | 硬件 | 任务 | 关键参数 | 24h 墙（UTC / 北京） |
| :-- | :-- | :-- | :-- | :-- |
| Node-06 | A100-80GB / 167 GiB | `fable_chain_159.sh`：159 seed111 直跳 MSD=132，连续 2–3 发，每发从上一发的后基 `ckpt_dim159_seed111.mat` 复制续跑 | `--dh-dim 27 --direct-msd --top-repeats 1 --skip-final-down-sieve --up-lift-off --ram-limit-gb 148`；剩余 ≥510 min 用 boost@132，≥400 min 用 132 无 boost，≥300 min 用 130+boost，否则停 | 14:56Z / 22:56 |
| Node-05 | A100-40GB / 83.5 GiB | 双进程闪电战：a=136@116（seed 扫描 100000+），b=139@118（100000+） | `remote_fast_blitz.py --scan-count 5500 --max-seeds-per-dim 40 --top-repeats 2 --skip-final-down-sieve --up-lift-off --final-pump-boost --threads 6`，taskset 0,1,2,6,7,8 / 3,4,5,9,10,11，work-dir a/b | 15:37Z / 23:37 |
| Node-01 | A100-40GB / 83.5 GiB | 双进程闪电战：a=145@121（100000+），b=136@116（200000+，与 Node-05 不重叠） | 同上 | 14:30Z / 22:30 |

- 本地 `cluster/mission_daemon.py --loop --interval 90`（PID 21700）负责：拉 `.mat`、读 `*/candidates_breaking_record.jsonl`、`verify_vector.py` 验算、`submit_hof.py` 自动提交、推 `record_live.json`。不要再起第二个 daemon。
- 闪电战靶点依据（官网 23:05Z）：136=2914（AF 0.9896，2019）、139=2942（0.990）、145=3035（0.996）；期望值/小时按 P_exist≈AF^n、P_catch≈0.3 估：136≈2.5%/h、145≈1.9%/h、139≈1.8%/h。
- 24h 墙处理：到点前 40 min 提醒用户只点 Reconnect（不 Delete），用户贴回 `SVP_TUNNEL|Node-xx|...` 后执行 `register_tokens` → `deploy_node_stack`（优先 artifacts 预编译 .so，THP 补丁）→ 按本表重新起跑；一键命令由 `python cluster/bootstrap_colab_node.py --print-commands` 生成。
- 命中后：daemon 自动验算+提交；大卡链在 `candidates_breaking_record.jsonl` 出现 dim159 后自动停止，改打 162@132（Node-05 的 d=126 基 `relay_dim162_seed13588_latest.mat`，dh_dim 28 合法因 l=30）。

### 10.3 变更记录
- 2026-12-21 00:28Z：**WIN #4 dim=136 seed=200677 norm=2892**（exact 2892.129，AF 0.98382，原纪录 2914，Node-01b 单颗 67.8 min）。verify 通过、已提交、官网 #135 在榜。
- 00:50Z：Node-01b 换打 139@118（种子 200000+，与 Node-05b 的 100000+ 不重叠）；Node-05 置 `SOLVED_DIM_136.flag`，`fable_after_a.sh` 等 Node-05a 当前种子退出后自动起 145@121（种子 200000+，与 Node-01a 不重叠）。现行分配：Node-05 a=145/b=139，Node-01 a=145/b=139，Node-06 159@132 链。
- 07:11Z：159 第一发（MSD132 + boost，dh27，28254.9 s）结果 3309.13 未中；第二发 plain MSD132（dh27）从 `relay_dim159_seed111_pre_attempt2.mat`（md5 697e1825）起跑，按第一发 plain 21035 s 推算 13:15–13:50Z 结束，墙 14:56Z；链脚本余量 <300 min 时自动停止。
- 09:38Z：部署"到墙前尾段填充"（只在种子自然边界切换，不杀进行中的 pump）：`fable_tail_slot.sh`（Node-01 a/b、Node-05 a/b，tmux `svp_tail_*`）按剩余分钟选 134@114 rep2（≥135）/ 132@113 rep2（≥120）/ 132@113 rep1（≥95）/ 132@112 rep1（≥70），无 boost；扫描区间 01a 100000+、01b 300000+、05a 200000+（等 145@118 切换落地后再接）、05b 400000+。`fable_tail_06.sh`（tmux `svp_tail`）在 svp_campaign 结束且 fable_after 未接 162 时，全卡起 134@114 rep1（≥72 min）/ 132@112 rep2（≥64）/ rep1（≥50），种子 500000+，work-dir `/opt/svp_work/a`。
  依据（半卡槽实测，dim136 s200677）：累计到 d=112 为 3394 s，d=112 单层 1222 s，每 +2 维 ×≈1.45；139@118 rep1 整颗 14,100–14,900 s。候选目标按榜单 AF：134=2876（0.98534，12-19 新纪录）、132=2865（0.98687，2022）。
- 10:41Z 榜单实时抓取：我们 135/136/141 三条在榜（#140/#136/#114）；**162 当天被 Youbin He 刷新为 3302（seed 67，原 3325/2024）**，`fable_after.sh` 里的 `162:3325` 已过时——今晚该脚本不会触发（需 159 命中且余量 ≥400 min），不改运行中的脚本；下会话 162 接力目标改为 3302（AF 1.0316）。其余目标维度纪录未变：145=3035、159=3296、134=2876、132=2865。
- 11:21:46Z：**WIN #5 dim=145 seed=300955 norm=3016**（exact 3015.697，AF 0.99437，原纪录 3035/seed 12，Node-01b 双进程 blitz 145@120，顶层 d=120 命中，整颗 22098 s = 6.14 h；此前 d=119 已到 3101）。daemon 11:28:09Z verify 通过、11:28:26Z 提交 `submitted_ok`。145 是 130–150 段最软的靶（AF 0.996），今天共投入 7 颗种子（6 颗 40G 半卡 + 之前 Node-06 一颗）才中。
- 11:51Z：Node-05 放 `SOLVED_DIM_145.flag`，05a/05b 的 145 种子在各自当前 pump 结束后由 blitz 自行 SKIP（不中断进行中的 pump），尾段脚本接管：05a 改为固定目标 `fable_tail_fixed.sh` 132@114 rep2（种子 200000+），05b 仍按剩余时间选（预计 134@114 rep2，400000+）。Node-01b 的尾段 11:22Z 已切到 134@114 rep2（种子 300635，剩 187 min）。
- 12:24Z：用户指令"把所有算力集合起来砸到前 50"（前 50 = 159 维及以上破纪录）。三节点是三台独立 VM，无法合并成一张卡；Node-05 两个 145 槽（145 已拿下）停止并改为：slot a = int8 正确性验证（`/opt/int8_reg/`），slot b = 159 基 pump-and-jump BKZ 预处理实验（`/opt/svp_work/exp/bkz_exp.py`，stages 100:2,110:2,116:3，deadline 14:40Z）。Node-01 剩余 2 h 放不下 159 工作，保留 134/132 尾段（01a 12:22Z 切到 132@113 rep2，种子 100354）。
- 12:34Z：**BKZ 预处理第一阶段实测**（blocksize 100, jump 2，471 s，半卡）：159 基 p_succ_msd_r43 由 MSD132 0.1053→0.1306、MSD134 0.2885→0.3533、MSD136 0.6558→0.7299（+22–24% 相对），基头部 GSO 由 3309 3306 3293 3287 3184… 变为 3309 3301 3244 3256 3193…。预处理是有效杠杆，后续阶段（110、116）结果见下次巡检；产物 `relay159_pre2_pnj100j2.mat` 等在 `/opt/svp_work/exp/`，墙前拉回本地。
- 13:17Z 左右：**Node-05 会话提前终止**（距 15:37Z 墙还有 2h20m）：隧道 HTTP 530、ssh `kex_exchange_identification: Connection closed`、daemon 13:23Z 标记离线。节点上的实验产物（pnj100/110/116 基、b2 对手式 stage A、int8 探针日志）未能拉回，仅第一、二阶段的 p 数值已记录在上；基可在其他节点重算。Node-01 的 132 种子 d=112 到 2917（AF 1.007）、134 种子顶层 2984。
- 13:28–13:48Z：**Node-01 与 Node-06 也相继失联**（距各自的墙 14:30Z / 14:56Z 还有 1 小时左右）：Node-06 隧道 530、Node-01/05 连接无响应，daemon 13:48Z 三节点全部离线；本机到 Google/官网正常。三台在半小时内接连消失，最像 Colab 账号层面的终止（算力单元耗尽或订阅失效），不是 24h 墙。daemon 在 13:34Z 拉回了 Node-06 结束第三发后保存的 `ckpt_dim159_seed111.mat`（见下一条的 b1/p 核验），22:03/22:47 两个依赖节点的定时任务已取消，40 分钟巡检保留用于捕捉重连。
- 15:09–15:13Z：**新会话接入**：用户重连得到两张 A100-SXM4-80GB，均为 167.1 GiB RAM + 369 GB NVMe + 6C/12T（Node-06 boot 15:01:55Z → 墙 ≈14:51Z/22:51 北京；Node-01 boot 15:07:38Z → 墙 ≈14:57Z/22:57 北京；Node-05 保持离线）。部署制品 .so（THP）+ 工具（solver 已含 ≥172 GiB 档）。两卡都从同一条最优基起步（`ckpt_dim159_seed111.mat` md5 a0f8d81e4f36，p132=0.1354）。A 卡（Node-06）`fable_chain_159_v2.sh`：stage 124/24/6 → 159@132（dh27、plain、top-repeats 2）→ 134/26/6 → … ；B 卡（Node-01）：stage 134/26/6 → 142/26/7 → 159@132 连发。每发开始前 `pick_best.py` 在本卡 ckpt 与 `/opt/svp_work/pool_best.mat`（由本地基池推送）之间选 p132 更高者。
- 15:31Z / 16:32Z：**预处理增益实测（在三发 pump 后的基 a0f8d81e 上）**：A 卡 BKZ-124（BSD 100，D4F 24，跳 6）19 min → p132 0.1354→0.1353（无增益）；B 卡 BKZ-134（BSD 108，D4F 26，跳 6）79 min → p132 0.1354→**0.1525**（+13%），p134 0.362→0.386。结论：pump 插入已覆盖 BSD≤100 的效果，BSD 108 起才有增量，BSD 116/124 段值得继续。A 卡第一发 15:31Z 起跑（基 694eed39），B 卡第一发 16:32Z 起跑（基 99813d3b）；B 的基已推到 A 的 `pool_best.mat`，两条基存本地 `state/basis_pool/`。链的实际顺序是「段→发→段→发」交替（B 的 BSD 116 段在第一发之后）。
- 21:50Z：**top-repeats=2 的真实代价**：第一遍顶层饱和后，非最终 pump 会做 132→120 的下行再筛（down_sieve_min_n_gap=12），再从 n=92 重新爬升到 132 做第二遍——一发约 12–13 h 而非估计的 7.5 h（A 卡 21:49Z 已回到 n=131 做下行再筛）。按小时算两遍与两次单发命中率相当，但大块时间不便在墙前排布。处理：两节点各挂 `fable_chain_159_v3.sh`（tmux `svp_chain3`）：等当前求解器自然退出 → 终止 v2 链 → 后续改单遍（ATT_MIN 380）、预处理段只要放得下就跑（为下会话积累）、每发前 pick_best 选基。当前两发不中断：A 预计 05:00Z 结束，B 预计 06:00Z 结束。
- 12-22 00:27Z：**战术调整（用户：先把低维收完，再集中打高维；并批准立刻切换）**：两卡运行中的 159 第一发（各约 9 h，已完成第一遍顶层未中、处于下行再筛）被终止，未写盘的基改进作废。两卡各起双进程低维海选（`fable_lowdim_launch.sh now`）：Node-06a 132→138→143（种子 500000+）、Node-06b 134→137→146（600000+）、Node-01a 133→139→142（700000+）、Node-01b 139→142→146（800000+）；每维最多 6 颗、top-repeats 2、boost、6 线程/槽；135/136/141/145 置 SOLVED 标记跳过。159 的最优基仍在本地基池（a0f8d81e p132 0.135、694eed39 0.1353、99813d3b 0.1525），低维收完后恢复 159 连发。
- 12-22 00:54Z：**WIN #6 dim=132 seed=500824 norm=2838**（exact 2837.607，AF 0.97940，原纪录 2865/seed 4/2022，Node-06a 低维海选第一颗种子，d=110 层命中，仅 26 min）。daemon 00:56:01Z verify 通过、00:56:15Z 提交 `submitted_ok`，官网 #158 在榜。Node-06a 随即转打 138（种子 500479）。
- 12-22 03:20Z：daemon 对 Node-01 的状态探测（40 s 超时）在双进程满载的 12 vCPU 节点上约半数周期超时并误标离线，检查点拉取（75 s）同样频繁超时；把探测超时提到 100 s、拉取提到 120 s 并重启 daemon（新 pid 7468，旧日志按时间戳轮转保留；`cluster/mission_daemon.py` md5 a0dd82e558f9，备份在 %TEMP%）。巡检时同步核对各槽 `candidates_breaking_record.jsonl` 与本地 WIN 文件，防止候选被漏。
- 12-22 04:12Z：**daemon SSH 慢的根因排查**：从交互 shell 用同一 `run_ssh_command` 代码路径拉 100 KB 检查点只要 4 s、三路并发也只 3–5 s，而 daemon 内同样的调用 75–120 s 超时；两张卡的 GPU 1410 MHz 无降频、负载 12/12。差异在 daemon 是 `Start-Process -WindowStyle Hidden` 起的无控制台进程，子进程 ssh 继承了无效的 stdin。修法：`run_ssh_command` 加 `ssh -n -o BatchMode=yes` 且 `stdin=DEVNULL`（`cluster/bootstrap_colab_node.py`，备份在 %TEMP%），重启 daemon（pid 1276）。效果以重启后的周期间隔与 CHECKPOINT_PULL_WARN 计数验证。同轮体检：两卡日志中的 error 命中只是首轮 Bvar 列的 `-nan`，无真实错误；record_live.json 由 daemon 每轮推送且已含 132=2838；榜单上四槽目标纪录均未变。
- 模型口径：当前 159 基各档 p_succ_msd_r43（R2=4/3）：MSD130 0.036、132 0.105、134 0.29、136 0.66、138 0.96；161 基（seed 255，d126）MSD134 0.073、136 0.21；162 基 MSD134 0.017；163 基（d118，未约化好）MSD138 0.024。内存：N(134)×370 B=241 GB，int8 232 B→151 GB；N(136) 需外存引擎。
- **12-22 04:50Z 榜单变动 + 概率重算**：`halloffame.php` 实抓（`state/hof_raw_20261222.html`，备注摘录 `state/hof_top50_notes_20261222_r40_56.txt`）：159 维纪录 3296（Xu）→ **3242**（Pingzhi Li，seed 202612101，AF 1.02211，12-21，无备注）；162 维 3325 → 3302（Youbin He，BGJ-Sieve-GPU，CSD142）。名人堂按"每条提交"排名（#50–#54 全是 159 维），所以前 50 的门槛 = 159 维严格 < 3242（安全 3241.5）或任一 ≥160 维纪录。我们的 132 维 2838 已上榜 #158。
  - `p_succ_msd_r43`（R2=4/3，精确 GH）按 3242 重算：`relay159_pnj134_99813d3b.mat` p130 0.0155 / p132 **0.0426** / p134 **0.1162** / p136 0.2825（对 3296 时为 0.1542/0.3898/0.7538）；`relay159_pnj124_694eed39.mat` p132 0.0379 / p134 0.1092；a0f8d81e p132 0.0379 / p134 0.1082。161 维 seed 255（d126 基）对 3304：p132 0.0231 / p134 0.0735 / p136 0.2172；162 维 seed 13588（d126）对 3302：p134 0.0167。
  - 结论：159@132 单发从 ≈15% 跌到 ≈4%，必须上 **MSD 134**（内存上限，估 8.5–9 h/发，单发 ≈12%，两卡各一发 ≈22%/轮）。今日两卡余量 ≈10 h，四槽当前种子自然结束后再开 159@134 已跨墙（Node-06 ≈08:30Z 才空、Node-01 ≈07:00Z 才空），因此除非现在立刻杀槽，159@134 只能等今晚重连后的新会话首发。收割线照旧：无新候选（最近一次为 00:54Z 的 132 维命中）。
  - 工程工作流 `wf_739bf02a-28e`：4 路构建中 qi_overlap 已交付（2 文件 282 行补丁，`G6K_QI_OVERLAP` 运行时开关，候选队列峰值内存 1.7 GB → <30 MB，预计顶层每轮 −8%～−12%；本机无 nvcc 未编译）并进入对抗审校；vecdim144 / int8_imma / bgj_bench 仍在构建。
- **12-22 05:00Z 决策（用户"你看着选"）**：Node-01 在 133 维第三颗（s705203）最后一遍顶层自然结束后切到 **159@134**，Node-06 两槽继续收割到墙。依据：今天多一发 159 ≈ +12% 前 50 机会并实测 134 层耗时（此前只测过 132：21035 s，134 估 8.4 h），代价是 Node-01 半天约 0.3–0.5 条低维期望；选 Node-01 是因为其在跑工作最少（133 收尾、139 第二颗 d=116）。
  - 实现：`cluster/fable_chain_159_v4.sh`（节点侧 `/opt/svp_work/fable_chain_159_v4.sh`，tmux `svp_chain4`）：`WAIT_FILE/WAIT_PATTERN` 在 blitz 种子边界接管 → 停 `svp_a/svp_b` → `remote_gpu_solver.py --targets 159:3242:134:111 --resume-mat … --direct-msd --top-repeats 1 --skip-final-down-sieve --dh-dim 25 --up-lift-off --ram-limit-gb 148`；`exp/pick_best2.py REC MSD` 按 p_msd 选基（CK=99813d3b p134 0.116，pool_best=694eed39 p134 0.109）。dh-dim 25 = 159−134 的自由维数上限（132 时 28 会关掉双哈希，故按 l−ll 取）。ATT_MIN=560 min；Node-01 墙 14:57Z，05:11Z 起跑余量 ≈586 min。
  - 今晚重连后：两卡首发均 159@134（Node-06 用池中最优基；Node-01 用今天这一发结束后的新 ckpt），之后视余量插 pnj-BKZ 阶段（STAGES_CSV）。
- **12-22 05:10Z 纠错：159 单发耗时被我低估了**。Node-01 本机 12-21 第一发（99813d3b 基，MSD132，dh27，无 boost，独占整卡）的逐层实测（`/opt/svp_work/campaign.log` 第 4–616 行，按 n 汇总 G6K 迭代表的 T 列）：n=125 604 s、126 800 s、127 1012 s、128 1278 s、**129 2189 s（21 轮）、130 5816 s（51 轮）、131 8846 s（73 轮）、132 ≥4311 s（35 轮，被 00:28Z 的切换杀掉时尚未饱和）**；到 131 层末累计 23,203 s，被杀时累计 27,514 s（7.6 h）仍在 132 层。即一发 MSD132 ≈ 8.5–9.5 h（旧 Node-06 带 boost 的那发实测 28,255 s 同量级），此前沿用的「plain 132 pump 21035 s」口径不成立。外推 MSD134：133/134 层各 ≈1.0–1.6 万 s（库被 N(130) 封顶后每轮 ≈125–135 s、每层 80–120 轮）→ **一发 159@134 ≈ 14–19 h**，一张卡一个 24 h 会话只够一发。
  - 对今天 Node-01 这发（05:01Z 起，墙 14:57Z，余 9.9 h）的影响：按同速推进 ≈07:25Z 到 130 层、≈08:35Z 到 131 层、≈11:00Z 到 132 层、≈13:30–14:20Z 才可能进 133 层，到不了 134。Watcher 在每轮 sieve 后检查 best_lifts/shortest_x，命中是即时写 `CANDIDATE_WIN_*.json` 的，所以 131/132 层（近顶 4 层开双哈希）仍有 ≈3–5% 的捕获机会；改开 MSD132 并不会更早结束（同样的层、同样的双哈希层），回收割预期 ≈0.25 条低维。决定：**保留本发跑到墙**——换取 130（无 dh）/131/132（有 dh）层的真实耗时，用来定今晚两卡的首发配置；当前 05:05Z 到 n=111 的逐层耗时与 12-21 那发完全一致（n=111 均为 7 轮 38 s），可直接用旧曲线预报。
  - 今晚两卡首发：159@134 各一发（≈14–19 h，必须在重连后 1 h 内起跑），结果窗口预计 12-23 13:00–18:00Z（21:00–02:00 北京）；若实测 133 层超过 1.6 万 s 再评估改 MSD132 两发（4×0.043≈16%/天）与 MSD134 一发（2×0.116≈22%/天）的取舍。
- **12-22 05:20Z 战术再调整（用户："机会低的就没必要跑了 我要收割榜单 那些老旧记录全都捡漏"）**：停掉 Node-01 的 159@134（跑到 n=119）与 Node-06a 的 138 维第二颗，全部四槽转去收老纪录。筛选表（`state/harvest_scan_20261222.json`，口径：P(存在)=1−exp(−((rec−0.5)/GH)^dim/2)，半槽单颗成本 1.6 h×1.2^(MSD−113)，捕获 0.7）按每命中槽时排序：**129（2818，Miyagi/Fujisaki 2019）25 h、122（2704，J. Johnson 2022）27 h、124（2743，2021）29 h、125（2753，2022）29 h、126（2775，2022）31 h、127（2790，Tateiwa 2020）35 h、134 42 h、139 60 h、133 63 h、130 66 h**；原队列里的 137/138/142/143/146 分别要 150–700 槽时，全部撤掉。小 p 预筛（`SMALL_P_SCAN`，取 p/2^(10n−1)≤1.015 的种子）让 GH 比纪录持有者的种子小约 0.3%，单颗概率再乘约 1.4–1.5。
  - 新队列（`cluster/fable_harvest_launch.sh`，节点侧同名，每维最多 40 颗、top-repeats 2、boost）：Node-06a 129→127→130（seeds 510000+）；Node-06b 在当前 134 颗自然结束后 134→126→133（610000+，waiter `svp_waitb`）；Node-01a 122→124→129（710000+）；Node-01b 125→139→127（810000+）。预期：4 槽×约 9 h ≈ 36 槽时 → 约 1.2–1.5 条/天（原队列约 0.4）。
  - 配套修改：`tools/sync_leaderboard.py` 默认范围 130..175 → **118..175**（daemon 与 `submit_hof.py` 都无参调用它，否则 130 维以下的候选会在 `lb["dimensions"][dim]` 处 KeyError）；已重新同步，122/124/125/126/127/129 的纪录已进 `state/leaderboard_targets.json`。
- **12-22 05:25–05:56Z 工作流收官 + qi_overlap 上卡（用户："等这个好了直接用这个助力" / "编译好了直接换库，别等太久"）**：工作流 `wf_739bf02a-28e` 完成（11 个代理，3.37M token，77 min）：vecdim144 审校通过（仅文档 nit，只影响筛维 129–144，留给 159）；qi_overlap 审校 3 major 已修；bgj_bench 1 major（dh 命中行含 \b 未解析）已修；int8_imma 审校发现共享内存 8 字节对齐缺陷（首次 launch 即 cudaErrorMisalignedAddress）等问题，修复轮已跑完但仍是原型，不上生产。
  - 收割维度的动机数据（Node-01 slot 日志，n=80–101）：每轮 **Qi/T = 36–55%**（例 n=94：B 1.0 s / P 4.4 s / Qi 5.9 s / T 11.5 s，14 轮合计），即一半时间 GPU 在等 CPU 插入。
  - 构建：节点源码已含 THP（`control.cpp` md5 709d18c91539 带 `thp_madvise_range`，与 `artifacts/g6k_max144_src_patch.tar.gz` 一致；此前记忆"源码无 madvise"已纠正），补丁 `git apply --check` 干净；`apply_and_build.sh` 在 `/mnt/local-scratch/svp_stack/g6k-gpu-qi`（= `/opt/svp_stack/g6k-gpu-qi`）nice 15 编译 11 min 成功，`libG6K.so` 6.04 MB 含 `Siever::gpu_insert_queue_overlapped`、3 处 `G6K_QI_OVERLAP`；脚本第 5 步报"new symbol missing"是 `set -o pipefail` + `grep -q` 的 SIGPIPE 假阴性。构建包回拉 `artifacts/g6k_gpu_qi_overlap_sm80_20261222.tar.gz`（20 MB），已解到 Node-01 同路径并验证 import/RUNPATH 指向新树。
  - 验证：`bench_qi_overlap.py` 在本版 g6k 上 `params.unknown_attributes` 是属性不是方法（TypeError）→ 已改为兼容写法；KAT-A（110 维 seed 1，overlap，6 线程 nice 5）运行中，日志 Qi 列全为 0.00。按用户要求不做独立 A/B，改为切库后用生产日志按 n 对比 legacy/overlap 的每轮 T；换库脚本 `cluster/fable_harvest_relaunch_qi.sh NODE SLOT boundary`（同目标表、`--skip-seeds` 跳过已跑种子、`G6K_QI_OVERLAP=1`）。Node-06b 的旧等待器已换成新库版（在 134 s605194 自然结束时切）。
- **12-22 06:00–06:25Z qi_overlap 验证结论与切库**：工作流自带的 `bench_qi_overlap.py` KAT-A 不可靠——overlap 两次 2723.58/2760.53，新树 legacy 2822.35，**生产树 legacy 也只有 2723.58**（与 overlap 第一次完全相同），原因是它用 `load_svpchallenge_and_randomize` 随机化基 + G6K 默认参数，与 §11.4 得出 2670.5204 的探针不是一套配方。改用原始探针（`/tmp/fable_exp/int8_exact.py` = 节点 `/opt/svp_work/qi/kat_probe.py`：`svp_gen_ntl930` 官方基、FPLLL 种子 20261221、BKZ-40 两轮、生产筛参数、pump f=12 down-sieve）：**新树 legacy 2670.5204（Node-01，190.5 s）、新树 overlap 2670.5204（Node-06，462.2 s，GPU 被收割占满、不可比速度）**，overlap 路径正确性通过。
  - 06:23Z 起按用户指令在四槽种子边界切到 `/mnt/local-scratch/svp_stack/g6k-gpu-qi`（`G6K_QI_OVERLAP=1`，`fable_harvest_relaunch_qi.sh NODE SLOT boundary`，跳过已起跑种子）。速度判定改在生产日志里做：同槽同维同 MSD 下按 n 比 legacy/overlap 的每轮 T 与 #replaced；若 overlap 更慢或产出下降则回滚（TREE 换回生产树重跑同脚本）。
- **12-22 06:25–06:52Z qi_overlap 生产实测：慢 2 倍，已回滚**。三槽（Node-06a 129、Node-01a 122、Node-01b 125）切到 overlap 库后，同槽同维按筛维对比（`cluster/qi_speed.sh`）：n=92 T/轮 0.68→1.13 s，n=97 1.33→2.83 s，n=100 2.07→4.70 s，n=103 3.04→7.34 s（三槽一致，**每轮慢 100–150%**）；Qi 列确为 0，但 P 阶段增量远超原 Qi；每轮 #replaced 少 25–30%（797K→596K @n=100），GPU 利用率 Node-01 由 ~50% 跌到 11%。即审校预警的 CPU-bound 情形：双槽布局下 12 vCPU（6 物理核）已被两个进程占满，P 线程内的物化把 GPU 饿死，重叠没有可用的 CPU 余量。122 维一颗纯筛 741–872 s → overlap 一颗到顶层已 1119 s。
  - 06:51Z 回滚：Node-06a 立即（now）、Node-01a/b 与 Node-06b 在种子边界，全部用 `fable_harvest_relaunch_qi.sh` 以 `TREE=/opt/svp_stack/g6k-gpu` 重启（同目标表、跳过已起跑种子）；Node-06b 的 134 s605194 一直在生产库上（2913 vs 2876，最后两遍顶层）。损失约 3 槽×25 min 的半速运行。
  - 结论：qi_overlap 在"两进程共享 6 核"的收割布局下不可用；只可能在单进程整卡（159 直冲，12 线程、P 阶段有 CPU 余量）再测，且需先解决每线程插入上限按到达顺序丢弃最短候选的问题（#replaced 下降）。工程线剩余可用项：vecdim144（审校通过、未编译）留给 159 阶段。
- **12-22 07:14Z 回滚完成 + 顶层改单遍**：四槽全部回到生产库（06a 06:50Z、01a 06:53Z、01b 07:13Z 立即；06b 从未切过，134 s605194 跑完最后一遍后在边界换新表）。同时把收割改为 `--top-repeats 1`（`cluster/fable_harvest_relaunch2.sh`，`TOP_REPEATS` 环境变量）：122 维一颗里第二遍顶层 dt≈155 s 占纯筛 741 s 的 21%，捕获增益按 0.70→0.77 估，每小时命中效率单遍高约 10%；01b 已生效，其余三槽在各自种子边界生效。注意：隧道会掐断 >30 s 无输出的 ssh 会话（两次 exit 255），远端命令里不要再放长 sleep。
- **12-22 08:12Z WIN #7：125 维 seed 812226，范数 2730（精确 2729.714，AF 0.96742），打破 Jim Johnson 2022-02-12 的 2753**。Node-01b 收割（125@106，单遍顶层，小 p 预筛 p_ratio 1.00213）第 3 颗种子，纯筛 766.6 s（12.8 min）在顶层 d=106 命中；daemon 08:14:16Z 验算通过、08:14:30Z 自动提交，官网 #194（Jackson Tai，2026-12-22）。新目标表启用后约 11 槽时出第一条，与模型（122/125 约 27–29 槽时一条）相符。Node-01b 随后按表进了 139，08:20Z 改为 127→124→139（便宜且无人占的维度优先，`fable_harvest_relaunch3.sh` 的 `TG_OVERRIDE`）。在榜：125/132/135/136/141/145 共 6 条。
- **12-22 10:35Z 诊断"接近纪录却破不了"（用户问）**：按理论 λ1/GH 分布（Poisson 对数模型，n≈122–134 时中位数 1.0025、p90 1.012、p99 1.018），各槽已完成种子的最终 best/GH：122@103 中位 1.020、23 颗中 12 颗超过 p99；127@108 中位 1.022、8 颗中 7 颗超 p99；129@110 中位 1.016；134@114 中位 1.010；125@106 中位 1.002（正常）。即浅筛（f=19）在 122/127/129 多数种子里根本没抓到 λ1。用项目自己的捕获模型（`fable_checkpoint_audit.success_prob`，R2=4/3）在我们的 ckpt 上按 MSD 扫：122 对 2703.5：d103 0.007 / d105 0.010 / d107 0.011（103 捕获 ≈64%）；127 对 2789.5：d108 0.011 / d110 0.022 / d112 0.036 / d114 0.043（108 仅 ≈25%）；129 对 2817.5：d110 0.012 / d112 0.026 / d114 0.045 / d116 0.055（110 仅 ≈20%）；134 对 2875.5：d114 0.011 / d117 0.026 / d119 0.049 / d121 0.065（114 仅 ≈15%）；139 对 2941.5：d118 0.001 / d122 0.018 / d126 0.100（118 ≈1%，之前两颗 139 等于白跑）；133：d113 ≈0.008 / d118 0.033。
  - 每小时命中最优 MSD（p(d)/1.2^d）：122@103–105、127@112（+58%）、129@114（+80%）、134@119（+79%，今日墙前改 117）、133@116–118、139 需 ≥126（不列入）。10:35Z 起重定目标：Node-01a 122@104→124@106；Node-01b 127@112→126@110；Node-06a 129@114→130@115（立即）；Node-06b 134@117→133@116（边界）。同时在 Node-01/06 各跑一颗深筛探针（122 s711868 f=12、127 s815366 f=13）实测这些"1.03 GH"种子的真实 λ1，以校准模型。
- **12-22 11:45Z 深筛探针校准结果**：122 s711868（浅筛 2884.5 = 1.034 GH）用 f=12 深筛（筛维 110，带下筛，1168 s）只得 2888.0——没有更短向量，说明这颗格的 λ1 本就 ≈1.035 GH，浅筛没有漏抓；也说明 Poisson/GH 模型给出的 λ1/GH p99=1.018 对这些格偏紧，实际分布宽到 1.00–1.035。127 s815366 的 f=13 探针无效（3845.6：探针脚本 db_limit 40M 对 N(114)=36.6M 太贴，顶层饱和失败被跳过），不再重跑。结论：近失多数是"格本身不够短"，浅筛对破纪录向量的捕获率介于模型（15–25%）与经验（6 条命中全在浅筛）之间，无法进一步分辨。
  - 取折中深度（成本 ×1.44 而非 ×2，模型下 +40%，若浅筛已足够则 −22%）：Node-06a 129@113→130@113→127@111（边界）；Node-01b 127@111→126@109（边界）；Node-06b 134@117→133@116、Node-01a 122@104→124@106 不变。今晚启动脚本 `cluster/fable_harvest_launch_v2.sh` 同步改为 122@104/124@105 | 127@111/126@109/129@113 | 129@113/130@113/127@111 | 134@118/133@116。
- **12-22 11:50Z 墙前冲刺（用户："尽可能的在卡到期之前刷多几个记录"）**：余 3 h，按每槽时命中率排序 122@104 3.3%/h > 124@106 2.7%/h > 126@109 2.1%/h > 129@113 1.5%/h > 127@111 1.3%/h > 134@117 0.8%/h，四槽全部改到便宜维：Node-01a 122@104（续）、Node-01b 124@106→126（立即）、Node-06b 124@106→126（立即，放弃 2985 的 134 颗）、Node-06a 当前 129 颗（d=110 到 2878.9）结束后 122@104→124。墙前期望约 0.3 条。
  - 新发现（榜单重抓，除我们的 125 外无变化）：151–157 维纪录很软——151 Matsuoka 12-11 AF 1.0102、153 Cheng Peng 12-20 AF 1.0077、154 AF 1.009、156 Hasegawa 2021 AF 1.0199、157 Matsuoka AF 1.0204：随机种子的 λ1 几乎必然低于纪录，难点只在捕获深度。整卡 151@130（f=21）按 159 的分层实测约 4–5 h/发，捕获估 0.4–0.6 → 约 10 卡时/条（低维收割约 15 卡时/条），名次 ≈#70。正在 Node-01 后台做 151/153 seed 1 的 BKZ-60 基（`cluster/prep_basis.py`），拉回后用 success_prob 定捕获率，作为今晚 Node-06 整卡任务的依据。
- **12-22 12:05Z 151/153 捕获率评估受限**：`prep_basis.py` 做出的 seed 1 BKZ-60 基（151：b1=6596，153：b1=6359）离 pump workout 后的基太远，`success_prob` 在 d≤130 全为 0、d134 仅 0.013/0.001，不能代表最终 pump 前的捕获率（159 的 0.04–0.28 是在 pnj-BKZ-134 后、b1≈1.04 GH 的基上算的）。墙前没有 GPU 余量做 151@120 的 workout 基，改为今晚整卡首发即实测：`state/reconnect_plan_20261222.txt`（Node-06 整卡 blitz `151:3128:130,153:3137:130`，12 线程，约 6 h/发；Node-01 双槽低维 `fable_harvest_launch_v2.sh`）。
- **12-22 ~14:12Z WIN #8：122 维 seed 511739，范数 2690，打破 Jim Johnson 2022-02-12 的 2704**。Node-06a 收割（122@104 单遍顶层）第 27 颗左右的小 p 种子命中；daemon 自动验算提交，官网 #212（Jackson Tai）。122 维累计约 85 颗种子才中（单颗 1.1% 的模型期望 ≈0.9 条），符合预期。Node-01a 已改 124@106→126@109；在榜 7 条：122/125/132/135/136/141/145。
- **12-22 14:33Z–16:10Z 墙与重连**：Node-06 在 VM uptime ≈24.0 h（14:33Z）断连，比"boot_utc+24h"早 28 min——Colab 的 24 h 按 VM uptime 算；用户随后手动断 Node-01 一起重连。断前已拉回全部日志/候选/qi 产物（`state/checkpoints/wall_20261222/`）。16:0xZ 新会话：**Node-06 = A100-SXM4-40GB（83.5 GiB RAM，12 vCPU，AVX-512，无 NVMe，uptime 1.32 h → 墙 ≈12-23 14:45Z/22:45 北京）；Node-01 = L4 23 GB（53.0 GiB RAM，12 vCPU，uptime 0.13 h → 墙 ≈12-23 16:00Z/00:00 北京）**。隧道注册后 ssh 先报 banner exchange 超时（Cloudflare 快速隧道传播约 1 min），稍后正常。
  - 分工：Node-06 整卡 blitz `151:3128:128,153:3137:128`（83.5 GiB 档 d_full 125、MSD≤129；12 线程，单遍顶层，估 4–5 h/发，捕获未测）；Node-01（L4）双槽低维 `fable_harvest_launch_v2.sh`（124@105 | 127@111→126@109→129@113；53 GiB 档 MSD≤125 够用）。
- **12-22 17:55Z 151 改直冲**：blitz 渐进日程在 151 维每段 pump 的 dt 按 ×1.47/2 维增长（d112 738 s、114 1055 s、116 1608 s），118→128 还要约 16 h，一天只够一发。改为从 blitz 的 d=114/116 检查点（`blitz_dim151/ckpt_dim151_seed530272.mat`）用 `remote_gpu_solver.py --direct-msd` 单发 pump 到 128（dh-dim 23，ram-limit 74 G，估 ≈4.5 h）。后续种子：blitz 只做到 d≈112 当预处理（≈45 min），再直冲 128（约 5.5 h/发，一天 3–4 发）。
- **12-22 20:13Z 151 首发结果：未中，且说明这张卡打不动 151**。seed 530272 从 d=116 检查点直冲 MSD 128（dh 23，库 1.78 亿封顶，RSS 61.9 GB），8469 s 后 best 3258.43 = **1.053 GH**（纪录 3128 = 1.011 GH；solver 自报 P_succ(130)=0.93 是 R2=1.6 口径不可信）。f=23 的筛深在 151 维典型只能到 1.05 GH，要摸到 1.01 GH 需 MSD 132–134，83.5 GiB 主机上限 129 做不到；156/157（AF 1.02）同理。链 v1 另有 skip 列表拼接 bug（v2 已修）。20:2xZ 起 Node-06 改为双槽收割（129@113→130@113 | 134@118→133@116），151 留给 80 GB 卡。
- **12-22 ~20:30Z Node-01（L4）失联**：20:18Z 巡检正常（uptime 4.32 h，124 第 7 颗 / 127 第 4 颗在跑），20:49Z ssh 255、Cloudflare 隧道 HTTP 530（源站不可达）、daemon 连续两轮 OFFLINE，离墙还有 19 h，应是会话被 Colab 回收或隧道进程死亡；无法远程恢复，需用户重跑 Node-01 一键命令换新 token。Node-06（A100-40）双槽收割正常（129 首颗 d=108 到 2902、134 首颗 d=108）。
- **12-23 ~02:53Z WIN #9：134 维 seed 623194，范数 2872，打破 Yufeng Zou 12-19 的 2876**。Node-06b（A100-40）收割 134@118 单遍顶层第 3 颗小 p 种子，在 d=112 时还是 2973，顶层 114–118 压到 2872（差纪录仅 4）；daemon 自动验算提交。加深到 118 的决定（原 114 捕获模型仅 15%）在这条上兑现。在榜 8 条：122/125/132/134/135/136/141/145。
- **12-23 06:30Z Node-01 换成 A100-SXM4-80GB（167.1 GiB，12 vCPU，NVMe 350G，uptime 0.2 h → 墙 ≈12-24 06:15Z/14:15 北京）**：用户重连 L4 时改选高内存 A100 分到的。部署 52 s；起 151 接力链 v2（`DIM=151 REC=3128 MSD=132 PRE=118 DH=19 ATT_MIN=640 SS=540000`）：每发 = blitz 预处理一颗小 p 种子到 118（估 1.5 h）+ solver 直冲 132（f=19，库 N(130)=3.66 亿，估 8–9 h）；首发即捕获率实测，若仍 ≥1.03 GH 则改回双槽收割。Node-06（A100-40）继续双槽收割。
- **12-23 12:33Z WIN #10：124 维 seed 512116，范数 2740（精确 2740.05，AF 0.9709），打破 Jim Johnson 2021-10-21 的 2743**。Node-06a 收割 124@106 第 8 颗小 p 种子，在 d=100 层就命中（308 s）。daemon 因对 Node-06 的状态探针连续 100 s 超时（12:43Z 起每轮判 OFFLINE）没有自动拉取候选，12:55Z 由我手动调用 `mission_daemon.audit_and_package_win` + `auto_submit_verified_win` 验算提交，官网 #202。在榜 9 条：122/124/125/132/134/135/136/141/145。探针超时原因待查。
- **12-23 14:05Z Node-06 到墙前拉取 + 124 命中延迟复盘**：Node-06 uptime 23.2 h（墙 ≈14:49Z），已把 a/b/main campaign.log、两槽候选、fable_chain.log、qi/、状态 json 拉回 `state/checkpoints/wall_20261223/Node-06/`。墙前已扫种子：126 四颗（511323..514980，无命中，d=100 层最好 2993）、127 七颗（610269..614969）、129 十四颗（520423..525277）、133 三颗（622277..624344）。写好 `cluster/fable_harvest_launch_v3.sh`（去掉已解 122/124/134，改用全新 scan-start 530000/630000 避开已扫区间，深度 126@109/129@113 | 127@111/130@113/133@116，TA/SA/TB/SB 可环境变量覆盖）和 `state/reconnect_plan_20261223.txt`。124 命中复盘（回答用户）：向量 12:32:58Z 在 d=100 层由节点 watcher 当场判定（a 槽日志 32516 行），候选行（含 124 坐标）使 daemon 单条 ssh 探针输出过大而卡死 → 12:43Z 起误判 OFFLINE → 未自动拉取；12:49Z 巡检直读节点发现，12:53:48Z 手动验算提交 #202，延迟 21 min，记录本身不受影响。
- **12-23 15:18Z Node-06 重连并启动 v3 收割**：旧 VM 过 24.0 h 后于 ~14:50Z 被回收（最后一次探针 14:49Z uptime 24.01 h，126 第 5 颗 d=94、127 第 8 颗 d=108 未跑完，无候选）。新 VM：A100-SXM4-40GB / 83 GiB / 12 vCPU，boot ≈14:53Z（墙 ≈12-24 14:53Z = 22:53 北京），token `state/tokens_20261223c.txt`，`deploy_node_stack` 56 s（MD5 全对，MADVISE_COUNT=2）。`fable_harvest_launch_v3.sh Node-06`：a 槽 126@109→129@113（seeds 530000+，核 0,1,2,6,7,8），b 槽 127@111→130@113→133@116（seeds 630000+，核 3,4,5,9,10,11），flags 122/124/125/132/134/135/136/141/145。预扫：126 在 1500 颗里找到 32 颗 p≤1.015（最好 531070 p=1.000036），127 找到 14 颗（最好 630309 p=1.000136）。daemon 通过 ssh_config 自动接入新隧道，无需重启。
- **12-23 15:08Z Node-01 151 第 1 次尝试结束（未破）**：seed 540483 直筛 MSD 132（f=19，db_limit 366M，RAM 139 GB，顶层 n=132 跑了约 35 轮迭代）6.2 h 后结束，best=3171.04（AF 1.0251，纪录 3128 = 1.0112 GH），链自估 P_succ(130)=0.927，说明这颗格基里大概率不存在 <3128 的向量。链自动开始第 2 次尝试（seed 540918，blitz 预处理到 118，15:23Z 在 d=104），预计 ~00:30Z 12-24 出结果；之后 left≈5.5 h < ATT_MIN 640 min，链会停，Node-01 墙前将空闲约 5.5 h。经济性：151 每次 8.4 h、单颗命中率估计 15–25%（42–56 h/命中）；双槽收割约 25–35 槽时/命中，且用户战术是"先收完低维"。建议：现在就把 Node-01 切到 `fable_harvest_launch_v3.sh Node-01`（126/129 + 127/130/133，seeds 730000/830000），待用户确认；默认继续第 2 次尝试。
- **12-23 15:29Z Node-01 切到双槽收割（用户选择"切到收割"）**：停掉 151 链第 2 次尝试（seed 540918 预处理到 d=104/118，仅 12 min 投入；tmux svp_chain151 连同 blitz 一起结束）。`fable_harvest_launch_v3.sh Node-01`：a 槽 126@109→129@113（seeds 730000+，预扫 1500 颗得 26 颗小 p，最好 730413 p=1.000536），b 槽 127@111→130@113→133@116（seeds 830000+，21 颗，最好 830672 p=1.000368），9 个 SOLVED flag。现在四槽全在 126/127/129/130/133 上，四个种子区间互不重叠（Node-06 530000/630000，Node-01 730000/830000）。Node-01 墙 ≈06:15Z 12-24，剩约 14.7 h ≈ 29 槽时。教训复现：在 ssh 单行里 `pgrep -f "fable_chain_151_v2.sh"` 匹配到了远端 shell 自己的命令行，第一条 kill 把会话杀了（后续 launch 未执行）；以后一律用 `[f]able_…` 形式或脚本文件。
- **12-23 15:34Z WIN #11：127 维 seed 630309，范数 2785（精确 2784.97，AF 0.9795），打破 seed 3 的 2790（AF 0.9757，2020 年）**。Node-06b（新会话 A100-40）127@111 列表第 1 颗（预扫 1500 颗里 p 最小的 1.00014），第 7 泵 d=108 层命中，从开跑到命中 917 s。daemon 全自动：15:34:01Z 候选落盘 → PHASE6 审计（verify_vector 退出码 0）→ 15:34:35Z 打包 → 15:34:49Z 提交 submitted_ok，官网 #185。在榜 10 条：122/124/125/127/132/134/135/136/141/145。Node-06b 按列表转 130@113→133@116；Node-01b 当时也在跑 127（s830672 d=94），已补 SOLVED_DIM_127.flag 并用 relaunch3 改为 133@116→130@113（seeds 830000+）。
- **12-23 19:20Z daemon 随会话重启一起死亡，已改用 WMI 拉起**：Claude Code 进程在 ~18:57Z 重启，之前用 PowerShell `Start-Process` 起的 daemon（pid 46108）作为其子进程被一并结束，`daemon_latest.json` 停在 18:56:55Z，19:18Z 巡检发现（陈旧 1300 s）。两节点四槽全程正常（Node-06 126 第 9 颗 / 130 第 5 颗，Node-01 126 第 9 颗 / 133 第 2 颗 d=115），空窗 23 min 内无候选产生，未漏。重启方式改为 `Invoke-CimMethod Win32_Process Create`（cmd.exe /c … `>>` 追加到 state/daemon_stdout.log），由 WmiPrvSE 托管、不在工具进程的 job 里，且继承用户环境（无 NO_COLOR），新 pid 61332，19:20:14Z 首次心跳两节点在线。本地命中监视器与 Node-01 墙提醒（05:35Z）也随会话重启丢失，已重新布防。
- **12-23 ~20:06Z 我们的 135 维纪录被打破**：daemon 的榜单复核把 135 从在榜列表里移除（心跳 9/2），官网 135 现为 Guohao Long 2026-12-23 提交的 2893（AF 0.9875，seed 710300，备注 "G6K-GPU-Tensor, fpylll BKZ-50"），我们 12-20 的 2907（AF 0.9932）降为第 2。在榜 9 个维度：122/124/125/127/132/134/136/141/145。榜单 15:34Z→20:12Z 新增 3 条，说明有同工具链的对手（Guohao Long；133 的 Chongyang Wang 用 Colab L4 + G6K-GPU-Tensor）也在收割软纪录。注意：`sync_leaderboard.py --min-dim 130` 会把 118–129 从 leaderboard_targets.json 里删掉，已用 `--min-dim 118` 重新同步。
- **12-23 20:22Z b 槽改投 129（实测成本重排）**：用墙前日志实测每颗耗时 + 泊松 P(exist) 重排槽时/命中：126@109 12 h、129@113 19 h（AF 0.9836，P 5.7%，1.08 h/颗）、134@118 60 h、133@116 60 h（2.24 h/颗）、130@113 ≈55 h（AF 0.975，P 1.9%，~1.05 h/颗）、135@119（新纪录 2893，AF ≈0.988，P ≈9%，~4 h/颗）≈46 h。b 槽原列表 130/133 比 129 差 3 倍，故两节点 b 槽改为 `129:2818:113,135:2893:119,133:2852:116`：Node-01b 立即切（133 第 4 颗 s833756 仅投入 22 min，skip=[830672,830864,833356,833756]，seeds 830000+，预扫 1500 颗得 20 颗小 p，最好 830365 p=1.000484）；Node-06b 等 130 s633127 跑完后在种子边界切（tmux svp_relb，seeds 630000+）。两节点删除 SOLVED_DIM_135.flag（135 已不是我们的）。a 槽维持 126@109→129@113。四槽 129 的种子区间两两不同（530000/630000/730000/830000）。
- **12-23 22:52Z 提速工作流结论与 A/B 基准启动**：10 代理工作流（剖析/参数/文献 → 3 角度提案 → 2 评审 → 合成 → 对抗校验，结果存 `state/optimization_workflow_20261223.json`，计划 `state/bench_plan_20261224.md`）。剖析（188 颗种子、1299 泵、11.4 万迭代行）：一颗 129@113 的时间 = P（GPU 分桶处理+CPU 提升）37.8%、Qi（纯 CPU 入库，GPU 空转）26.9%、B（分桶）10.7%、泵外 CPU（extend_left/插入/深扫）21.0%、BKZ 2.6%；CPU 独占阶段占 51.5%，两槽各 48.5% GPU 占空比 → 预测 GPU 忙 73%（实测 71–77%）。顶部三泵占种子时间 67%。5 次命中有 4 次发生在末泵之前（f≥19）。段错误（GPUStreamGeneral::send_X_range）占 3.7% 种子、损失约 2 h。**关键发现 P1**：`dh_dim=20` 而 l=dim−msd=16/17 时 `reset_dual_vecs` 令 k=min(dh_dim,l)<dh_dim → 双哈希提升在决定纪录的顶层被静默关闭（日志 126 末泵 n=107–109 共 143 次迭代 #Ql=0）；改 dh_dim=16 可在每泵顶部 4 层打开提升。**S1**：MSD 降到 dim−19（126@107）省 37% 种子时间（去掉 108/109 两泵 973 s/1675 s），捕获风险用对照种子 735047（仅在 d=109 找到 2808.29）检验。**S2**：顶部泵步长 3 + 关 EARLY_ROTATE，129/133/135 每颗省 27–42%。基准：Node-01 a 槽核组串行 C → V3(msd107) → V1(dh16) → V4(栈) → V2(step3)，同一颗种子，由 `tools/bench/bench_driver.sh`（tmux svp_bench）在种子边界停 a 槽、跑完自动按生产配置重启 a 槽，约 2.3 h；判读规则与 rollout（`cluster/fable_harvest_relaunch4.sh`，pgrep -o 锚定）见计划文件。评审补充：KPI = 命中数 ÷ ΣP_msd（历史 4/5.12≈0.8），上线后按维滚动监控，<0.5 回退 MSD=dim−18。
- **12-24 00:46Z A/B 基准结果（Node-01 a 槽核组，126 seed 735047，同一颗种子）**：C 生产配置 @109：1614.5 s，2808.29（AF 0.9914，仅末泵 d=109 找到）。V3 仅降深 @107：998.7 s（−38%），best 2905 → 丢捕获。V1 仅 dh_dim=16 @109：1721.8 s（+6.6%，时间门 ≤1.08×T0 通过），末泵 DH-active n=106..109（激活确认），但 best 2875 未复现 2808（筛法随机性）。**V4 栈 = @107 + dh_dim 16 + step3 日程：980.8 s（−39%），在第 6 泵 d=104 就找到 2808.29**（DH-active n=101..104，k=16），末泵 d=107 DH-active n=104..107。判读：V4 强 PASS（≤0.75×T0、激活、捕获、无 Traceback）；V3 miss + V4 命中 → 按决策映射整套上线（不单独上 S1）。此种子上 2808 向量 4 臂中 2 中 2 不中（C@109、V4@104 中；V3、V1 不中），说明 AF 0.991 的边缘向量在这两种深度捕获都约五成，而 V4 每颗省 39% 时间 → 单位时间命中期望约 +65%。V2（step3 @109）在跑，约 01:12Z 结束后驱动器自动按生产配置恢复 a 槽；随后用 relaunch4 在种子边界把四槽切到 V4 配置：a `126:2775:107,129:2818:110`，b `129:2818:110,135:2893:116,133:2852:114`。上线后 KPI = 命中数 ÷ ΣP_msd，按维滚动。
- **12-24 01:13Z V4 配置上线四槽**：V2（step3 日程 @109）结果 1486 s（−8% vs C），在 d=109 捕获 2808.29 → S2 通过。生产脚本 `tools/remote_fast_blitz.py` 改为 v4（md5 0d8997b3；dh_dim 16、BLITZ_TOP_STEP=3 日程、EARLY_ROTATE 默认关；旧版备份 `.bak_20261224`），原子替换两节点 `/opt/svp_stack/tools/remote_fast_blitz.py`（deploy 的 MD5 校验按本地文件计算，不受影响）。relaunch4 在种子边界切换：Node-06a 01:07Z → `126:2775:107,129:2818:110`（跳过已跑 22 颗），Node-06b 01:13Z → `129:2818:110,135:2893:116,133:2852:114`，Node-01a 01:12Z（基准结束、驱动器恢复后立即切）→ 126@107，Node-01b 等当前 129@113 种子（s833577 d=110）跑完后切。`cluster/fable_harvest_launch_v3.sh` 默认列表改为新深度（SA/SB 540000/640000、740000/840000），flag 列表更新为 122/124/125/127/132/134/136/141/145。基准日志拉回 `state/checkpoints/bench_20261224_node01_{c,v3,v1,v4,v2}.log` + `bench_20261224_summary.txt`，节点上无候选的 bench 目录移到 `/opt/svp_bench_done/`。
- **12-24 02:36Z WIN #12：129 维 seed 634779，范数 2815（精确 2815.44，AF 0.9827），打破 seed 1 的 2818（AF 0.9816）**。Node-06b 在新配置（129@110，dh_dim 16，step3 日程）的第 2 颗种子，末泵 d=110 命中，整颗 1535 s（旧配置 129@113 一颗 3832 s）。daemon 全自动：02:35:37Z 候选 → 审计 → 02:37:01Z 提交 submitted_ok，官网 #175。在榜 10 维：122/124/125/127/129/132/134/136/141/145。上线新配置 1.4 h 即出第一条。Node-06 flag 由 daemon 写入，Node-01 手动补 SOLVED_DIM_129.flag（其 b 槽正在跑 129 s833723 末泵，跑完后转 135@116）。两节点 a 槽用 relaunch4 在边界把列表改为 `126:2775:107,130:2812:111`（130 作为 126 之后的接续，dim−19 深度）。
- **12-24 02:51Z blitz 的 SOLVED flag 处理缺陷与修复**：129 被 Node-06 攻破后给 Node-01 补了 flag，但 Node-01b 的 blitz 只在 `blitz_single_seed` 的泵循环里检查 flag（`[SKIP_MID_SEED] … advancing!`），跳的是"下一颗种子"而不是"下一个维度"：每颗仍做格生成 + BKZ-60（~100 s）再跳过，会把剩余 37 颗 129 种子空转约 1 h。已用 relaunch4 `now` 把 Node-01b 改为 `135:2893:116,133:2852:114`（02:51Z，135 预扫 1500 颗得 24 颗小 p）。代码修复：`main()` 的种子循环顶部增加 flag 检查并 `break` 到下一维度（`[SKIP_DIM]`），本地 `tools/remote_fast_blitz.py` 新 md5 见下一条心跳，已原子上传两节点（运行中进程不受影响，下次 relaunch 生效；Node-01a 的边界切换器会直接用新代码）。
- **12-24 05:48Z WIN #13：126 维 seed 734052，范数 2763（精确 2762.97，AF 0.9754），打破 2775（AF 0.9797）**。Node-01a 在新配置 126@107 的第 11 颗（本会话第 34 颗 126，两节点累计第 50+ 颗），第 6 泵 d=104 由双哈希提升命中（tag `sieve_l22_r126:best_lift_i0`，l=22，正是 dh_dim=16 打开的那一层），整颗 530 s。daemon 全自动：05:48:38Z 候选 → 审计 → 05:49:42Z 提交 submitted_ok，官网 #192。在榜 11 维：122/124/125/126/127/129/132/134/136/141/145。新配置上线 4.6 h 已出 2 条（129、126）。处理：Node-01a 自动转 130@111；Node-06 补 SOLVED_DIM_126.flag 并用 relaunch4 `now` 把 a 槽改为 `130:2812:111,133:2852:114`（其旧进程无 SKIP_DIM 修复，避免空转）；launch_v3 默认改为 TA `130:2812:111,133:2852:114`、flag 加 126。Node-01 墙 ≈06:21Z（uptime 23.5 h），已提醒用户。
- **12-24 06:19Z Node-01 到墙前抢存 135 希望种子**：Node-01b 的 135 第 3 颗 s833372（p=1.00018）在 d=110 已到 2905.65（AF 0.9920，纪录 2893 需 <2892.5），还差 113、116 两泵（约 45 min），但 Node-01 uptime 23.97 h 即将回收。已在 06:19:29Z 把节点上 06:11:39Z 写出的 d=110 后检查点拉回 `state/checkpoints/wall_20261224/Node-01/ckpt_dim135_seed833372.mat`（105,570 B，与节点文件同大小）。重连后在新 Node-01 b 槽用 `--targets 135:2893:116,133:2852:114 --explicit-first-seeds 833372:1.00018 --resume-mat <ckpt> --start-sieve-dim 113` 续跑（日程 [113,116]），之后接正常预扫列表。墙前日志已二次刷新（06:18Z 任务）。
- **12-24 07:16Z Node-01 重连（第 3 个 VM）并续跑 135 希望种子**：旧 VM 06:21Z 到墙回收。新 VM：A100-SXM4-40GB / 83 GiB / 12 vCPU，boot ≈06:52Z（墙 ≈12-25 06:52Z = 14:52 北京），token `state/tokens_20261224.txt`。第一次 `deploy_node_stack` 在解包时隧道断开（"closed by remote host"，可能与并行 scp 上传有关），重试成功（318 s，blitz md5 24713b12 = v4+SKIP_DIM）。`cluster/fable_node01_launch_20261224.sh`：b 槽 `--resume-mat /opt/svp_work/resume/ckpt_dim135_seed833372.mat --start-sieve-dim 113` 续跑 s833372（init_best=2905.65 被正确载入，GH 2929.11），之后接 `135:2893:116,133:2852:114`（seeds 840000+）；a 槽 `130:2812:111,133:2852:114`（seeds 740000+，预扫 1500 颗得 17 颗）。11 个 SOLVED flag。注意：S2 日程函数对 resume 的 start_d 只过滤低段，顶部仍从 msd 逐步减 3 生成，所以续跑日程是 [107,110,113,116] 而非 [113,116]，多花约 20 min 的 107/110 泵（基已约化到 110 级，会快速饱和），可接受，待改进。
- **12-24 08:17Z Node-01（第 3 个 VM）仅 1.4 h 后失联**：最后一次正常心跳 08:15:56Z（a 槽 130 s745317 d=108，b 槽续跑的 135 s833372 已完成 113 泵仍 2905.65，正在末泵 116），08:17:20Z 起 OFFLINE，隧道 HTTP 530（源站不可达），ssh 255 → VM 或 Colab 会话被终止，非 24 h 墙（boot 06:52Z）。与 12-22 L4 的 4.3 h 失联同类，疑为 Colab 会话断开/回收，需用户重连。daemon 对该续跑种子备份的是 `/opt/svp_work/resume/` 里的源检查点（d=110 版，105,705 B），113 泵后的新检查点未被备份（daemon 只备份匹配到的第一个路径），故本地仍只有 d=110 版（`state/checkpoints/wall_20261224/Node-01/ckpt_dim135_seed833372.mat`）。修复 `build_blitz_schedule`：resume 时顶部日程只保留 ≥ start_d 的泵（start 113 → [113,116]；start 116 → [116]），已部署 Node-06，Node-01 回来时随 deploy 带上。待 Node-01 重连后再从 d=110 续跑（约 50 min）。
- **12-24 09:12Z Node-01（第 4 个 VM，A100-SXM4-80GB / 167 GiB / NVMe 350G）上线**：token `state/tokens_20261224b.txt`，boot ≈08:22Z（墙 ≈12-25 08:22Z = 16:22 北京）。标准 `deploy_node_stack` 两次都在第 1 步（40 MB bundle 经 ssh stdin 流式 `tar -xzf -`）被隧道掐断（"closed by remote host"），只留下半个 g6k-gpu 目录、无 venv。新写 `cluster/fable_deploy_robust.py NODE`：先 scp 全部工件到 /tmp/svp_deploy（带重试；本次 bundle 第 1 次 scp 也断、第 2 次成功，上传共 577 s，此隧道很慢），解包/restore_env/psutil 在节点 tmux `svp_deploy` 里跑并轮询 done 标记，再做 src patch + ISA 检查（ISA_OK）、预编译 .so 安装（三个 MD5 全对、MADVISE_COUNT=2）、工具安装（MD5 核对），总计约 10 min。随后 `fable_node01_launch_20261224.sh`：b 槽续跑 135 s833372，日程修复生效 sched=[113,116]（init_best 2905.65 载入正确）；a 槽 130@111→133@114（预扫 17 颗）。blitz md5 e2219bc2（v4 + SKIP_DIM + resume 日程修复）。以后重连一律用 robust 脚本。
- **12-24 09:38Z 榜单复核与 139 入列**：HoF 1160 条，自 12-23 20:12Z 以来只新增我们的 129、126，无对手新纪录，在榜 11 维完好。按新配置实测种子耗时重算槽时/命中：135@116（AF 0.9875，P≈8.7%，1.34 h/颗）≈15 h；139@120（AF 0.9901，P≈11.8%，估 2.8 h/颗）≈24 h；133@114（AF 0.9808，≈0.9 h/颗）≈25 h；130@111（AF 0.9751，0.56 h/颗，6 颗未中）≈30 h；142@123 ≈98 h、138@119 ≈60 h、137@118 ≈76 h。139 的 2942 是 2026-10-25 的记录、AF 最高，之前因 60 h/hit 的旧估算被排除，现按 dim−19 深度成本重算后优于 130。Node-01a（167 GiB）在种子边界改为 `139:2942:120,130:2812:111,133:2852:114`（relaunch4 boundary，seeds 740000+）；Node-06a 维持 130→133。
- **12-24 12:24Z WIN #14：139 维 seed 740106，范数 2920（精确 2919.94，AF 0.9828），打破 seed 159 的 2942（AF 0.9901，Imaizumi & Y. 2026-10-25）**。Node-01a（A100-80 / 167 GiB）139@120 的**第 1 颗**种子（09:38Z 榜单复核后才把 139 排到列表首位），末泵 d=120 命中（tag blitz_d120），整颗 9341 s（2.6 h，泵 114/117/120 各 31/52/30 min）。daemon 全自动：12:24:37Z 候选 → 审计 → 12:25:18Z 提交 submitted_ok，官网 **#123**（我们目前排名最高的一条）。在榜 12 维：122/124/125/126/127/129/132/134/136/139/141/145。新配置上线 11.5 h 已出 4 条（129、126、139 + 之前的 127 是旧配置）。Node-01a 自动转 130@111；Node-01 已有 flag。launch_v3 flag 列表补 139。
- **12-24 13:19Z daemon 第 2 次无声死亡，加装看门狗**：WMI 拉起的 daemon（pid 61332）在 12:51:57Z 最后一次心跳后消失，日志无 Traceback（最后几轮全是正常心跳 + 检查点备份），原因未知（非会话重启：本地后台任务仍在）。13:19Z 巡检发现（心跳陈旧 1626 s），再次经 WMI 拉起（pid 44284）。空窗 27 min 内两节点无新候选（Node-06 cand 2 = 127/129 旧，Node-01 cand 1 = 139 已处理），未漏。新增 `cluster/daemon_watchdog.ps1` + Windows 计划任务 `SVP_DaemonWatchdog`（每 5 min）：daemon 进程不存在或 `state/daemon_latest.json` 超过 420 s 未更新则（必要时先杀）用 WMI 重启，记录到 `state/daemon_watchdog.log`。
- **12-24 19:50Z WIN #15：130 维 seed 743945，范数 2798（精确 2797.65，AF 0.9728），打破 seed 52 的 2812（AF 0.9751，Zhao/Ding/Yang 2024-05）**。Node-01a 130@111 第 15 颗（两节点累计约第 32 颗 130），d=108 时 2903，末泵 d=111 命中（tag blitz_d111），整颗 1860 s。daemon 全自动：19:49:54Z 候选 → 审计 → 19:50:55Z 提交 submitted_ok，官网 #171。在榜 13 维：122/124/125/126/127/129/130/132/134/136/139/141/145。新配置上线 18.5 h 已出 4 条（129、126、139、130）。处理：Node-01a 用 relaunch4 `now` 改为 `133:2852:114,138:2915:119,137:2897:118`（138@119 ≈60 h/命中、137@118 ≈76 h 为 133 之后的接续）；launch_v3 TA 同步、flag 加 130。
- **12-24 23:05Z 133 维极近未中**：Node-01a 133@114 第 3 颗 s743733 在 d=111 泵得到 ||v||²=8131069，精确范数 2851.502937，末泵 114 未再改进。官网纪录 2852（Chongyang Wang 12-20），项目红线要求 < 2851.5（AGENTS.md 2.2 防舍入争议边界），差 0.0029，blitz watcher 与 verify_vector 均不判命中，daemon 未打包。按真实比较，现纪录精确范数落在 [2851.5, 2852.5)，我们的向量比它短的概率约 99.7%，但官网比较精度未知（若按四舍五入整数比较则为平手）。向量已存 `state/ckpt_tmp/near_miss_dim133_seed743733.txt`（来自末泵后检查点 `ckpt_dim133_seed743733_final.mat`），是否绕过红线手工提交交用户决定。
- **12-24 23:3xZ 133 近失向量手工提交被拒（用户授权尝试）**：先用官方生成器拉 seed 743733 格基，`verify_vector.py --record 2853` 走通精确成员检查（x∈Z^133，||v||²=8131069，exact 2851.502937），再按 submit_hof.py 的表单字段直接 POST submission.php。官网回复："Euclidean norm of submitted vector is 2852 … Your vector is not short enough, sorry! (Norm to beat in dimension 133 is 2852)"。**结论：官网把范数四舍五入成整数后比较，平手即拒**，项目红线 sqrt < record−0.5 与官网规则完全一致，不是保守冗余。响应存 `state/ckpt_tmp/submit_133_response.html`。133 纪录仍为 Chongyang Wang 2852。
- **12-24 23:39Z Node-06 重连（第 3 个 VM，A100-SXM4-40GB / 83 GiB）**：旧 VM 14:53Z 到墙回收，离线约 8.8 h（用户夜间）。token `state/tokens_20261225.txt`。`fable_deploy_robust.py Node-06` 95 s 完成（本隧道快，bundle 一次传完；.so MD5 全对，venv import OK）。`fable_harvest_launch_v3.sh Node-06`：a 槽 `133:2852:114,138:2915:119,137:2897:118`（seeds 540000+，预扫 17 颗），b 槽 `135:2893:116,133:2852:114`（seeds 640000+，18 颗），13 个 SOLVED flag。Node-06 墙 ≈12-25 23:2xZ（07:2x 北京 12-26）；Node-01 墙 ≈12-25 08:22Z（16:22 北京）。
- **12-25 10:40Z–11:25Z 收尾（用户指令："现在收手"）**：Node-01（第 4 个 VM）08:23Z 到墙后按退役处理，不再重连；最后两颗：133 第 12 颗 s744514 末泵 2950.73、135 第 16 颗 s844588 末泵后无命中。Node-06 两槽装 `cluster/fable_stop_at_boundary.sh`（10:40:53Z），当前种子跑完即停、不起新种子：b 槽 135 第 8 颗 s641601 11:04:42Z 筛到底 2975.67（AF 1.0159）停；a 槽 133 第 11 颗 s542949 在指令前已筛完（2929.86），第 12 颗 s541688 已开跑故按"跑完即停"处理，11:20:00Z 筛到底 2943.11（AF 1.0121）停。期间无候选。11:2xZ 停本地 daemon（pid 44284）、禁用计划任务 SVP_DaemonWatchdog、停本地命中监视器与墙提醒。state/、检查点、在榜记录全部保留。最终在榜 13 维：122/124/125/126/127/129/130/132/134/136/139/141/145；累计 15 条验证提交（含被重新打破的 135、已被打破的 133 旧记录？否——133 从未是我们的；135 于 12-23 被 Guohao Long 打破）。Node-06 VM（A100-40GB）保持在线但空闲（隧道会话 svp_cf/svp_wst 仍在），其墙 ≈23:27Z。
- **12-25 ~13:0xZ 开源发布**：用户指令「改成开源出去 … 以保送大学的方向去写文章和开源」「不要用子代理了」。五份底稿（本会话/早期会话/Antigravity 时间线、facts_repo、inventory）由代理读出，文档由主会话亲自撰写：主页文章（约 4400 字）、README（中英）、SHOWCASE 一页纸 + 10 页提纲、docs/{STRATEGY,RESULTS,TIMELINE,OPERATIONS}.md，RESULTS 表由提交包程序化生成。`state/opensource_prep/export/export_public.py` 组装公开树（198 文件 4.25 MB）：脚本、工具、kernel_patches 以 diff 形式（上游 WvanWoerden/G6K-GPU-Tensor python3 分支 b974e221，无 LICENSE 故不含上游完整文件/二进制）、恢复的 svp_scan_small_p.cpp、15 个 WIN 包 + candidates + 官方格基 + 榜单快照 + 基准日志、审计报告与 MEMORY（脱敏）；提交身份改环境变量；安全门（口令/隧道域名/密钥/邮箱/本机路径/base64 一键命令）零命中；文档数字与提交包逐条核对一致。许可证：MIT + GPL-2.0-or-later（patches、g6k 派生脚本、NTL 工具）。发布：`gh repo create`（全新历史；首发名 colab-harvest，随后按用户要求 13:4xZ 改名为 **svp-challenge-records**，README/LICENSE/CITATION 的作者统一只写 Jackson Tai，重新导出并以单条提交 force-push；旧名 301 重定向到新名）；主页仓库新增 posts/svp-challenge-hall-of-fame.md + index.json 条目 + static/img/svp-challenge/ 两图，feed/sitemap 重生成并推送。私有树未改动；隧道口令与密钥仍在本地，建议下次使用前轮换。

## 十一、int8 坐标存储内核改造（2026-12-21 05:35Z 起，隔离树 `/opt/svp_stack/g6k-int8`，库名 `libG6K8.so`）

### 11.1 目标与收益
- `Entry.x` 由 `int16[144]`（288 B）改为 `int8[144]`（144 B）：Entry 336 B → 192 B，加 cdb 40 B 后每向量 376 → 232 B（−38%）。
- 库容上限：167 GiB（限 148）：d_full 130 → **134**；83.5 GiB（限 73）：124/125 → **129**。159 维可在 f=25 全库筛；小卡可自行攻 151–157。

### 11.2 设计（最小风险路径）
- 新增存储类型 `XT`（`-DG6K_X_INT8` 时为 `int8_t`，否则等于 `ZT`），**所有坐标算术仍在 `ZT=int16`** 中进行；写入 Entry 前做范围检查：筛法插入/替换路径（sieving ×2、bgj1、triple ×2、gpu_sieve delayed_replace、insert_in_db_and_uid、sample 重组）**越界即拒绝该候选**；基变换（gso_update）与 best-lift 复制路径**截断并计数**（之后 `gpu_recompute` 会由 x 重算 len/uid/c，截断后的 x 仍是合法格向量，不会产生伪短向量）。
- GPU 侧不改核函数：上传时由 `memcpy` 改为 int8→int16 逐元素拷贝（顺带修掉 VECDIM>MAX_SIEVING_DIM 时越过 x 数组读取的旧问题）；`E_receive_data` 回写 Babai 系数时做检查+截断。
- `UidHashTable::compute_uid` 模板化（int8/int16 数组给出相同哈希）；Cython `decl.pxd` 的 Entry 布局同步为 `vector[XT]`；新增 `Siever.xt_overflow_count()` 供验证统计。
- 改动文件 12 个：kernel/{siever.h, siever.inl, db.inl, hash_table.inl, sieving.cpp, bgj1_sieve.cpp, triple_sieve.cpp, gpu_sieve.cpp, control.cpp}、cuda/GPUStreamGeneral.cu、g6k/{decl.pxd, siever.pyx}；生成器与补丁包在 `%TEMP%\fable_g6k_src\{gen_int8_patch.py, int8_patch.tgz}`。

### 11.4 验证结果（2026-12-21 12:24–12:37Z，Node-05 半卡）—— **int8 树暂不可用，两处缺陷**
1. **崩溃**：`remote_fast_blitz.py` 用 int8 树跑 dim135 seed61484 @MSD114，在 d=100 这一层（dh_min=99，即双哈希首次开启的筛层）GPU 筛线程报 `caught error: invalid argument`，`Siever.gpu_sieve` → `RuntimeError: Aborted`（日志已拉回 `state/int8_reg/int8_135_crash_campaign.log`）。同一棵树在 110 维探针（筛维 98，VECDIM 128，dh_min=120 即双哈希关闭）正常跑完 → 怀疑点是双哈希路径里仍按 int16 读取/上传 `Entry.x` 的代码（patch 只模板化了 `compute_uid`，未动 dh 上传），下会话先读 `gpu_sieve.cpp`/`GPUStreamGeneral.cu` 的 dh 分支。
2. **溢出拒绝量异常大**：110 维 seed1 探针（LLL+BKZ-40 → pump f=12，down-sieve）：生产树 min_norm 2670.5204 / 160.6 s；int8 树 **同样 2670.5204**（结果一致）/ 179.6 s（+12%），但 `xt_overflows=57,616,459`。即大量候选向量因坐标超出 int8 范围被丢弃；若顶层库的相当比例被丢，命中率会下降。需要先测生产库中 max|x_i| 的分布（按 n 分层），再决定是换参考基（对局部基重新 LLL 后重表达）还是仅在顶层禁用 int8。
结论：**下会话的 159 计划不能依赖 int8**；大卡仍按 MSD132（预处理后 p≈0.13/发）连打，int8 修复作为并行工程项。

### 11.3 验证计划
1. 编译（Node-05 后台 `nice -n 19`，tmux `fable_build`，日志 `/tmp/int8_build.log`）；`sizeof(Entry)` 必须为 192。
2. 冒烟：`fable_smoke.py` 在 90 维随机 q-ary 格上 pump（f=20），对比生产树与 int8 树的 r0、db 大小、耗时与 `xt_overflows`（GPU 占用约 1 分钟）。
3. 已知解回归（约 1 GPU 小时，放到空闲槽或新会话首小时）：dim135 seed61484 @MSD114 必须复现 2907；记录 `xt_overflows`，要求为 0 或 ≤1e-6 比例。
4. 通过后才替换生产部署（更新 bundle/部署链），并把 `determine_ec21_tier_limits` 的 d_full 表按新字节/向量重算。

## 十二、前沿引擎评估：BGJ-Sieve-GPU（2026-12-21 05:50–06:55Z，Node-05 隔离目录 `/opt/svp_stack/bgj-gpu/BGJ-Sieve-GPU`）
- 来源：Zhao/Ding/Yang 的 BGJ 多层过滤筛（"Sieving with Streamed Memory Access"，NIST 2025：过滤后桶体积逐层缩小几个数量级，只有第一层流式扫主库；数据库可放 SSD；GPU 版打出 200 维纪录，160 维渐进筛约 8 h）；Matsuoka 的分支 perf/a100-4gpu（GPL-3）拿下 150–160/165/175 维。
- 本地构建：缺 NTL 头 → `apt install libntl-dev` 后 `make -C src -j4 && make -C app hd_sieve` 通过（约 15 min）。默认配置 `gpu_num=4, gpu_id_list={0,1,2,3}, ssd_num=2`，改为 `gpu_num=1,{0}` 重编成功；`.pool/.bucket/.sol/.uid` 各需 0、1 两个子目录（ssd_num=2，可同盘）。
- 每向量存储：`POOL_HOST_VEC_SLOT_NBYTES = 144 + 14 = 158 B`（int8 坐标 + 14 B 元数据），对比我们 G6K 的 370 B/v。
- 功能试跑：120 维 seed 0（ntl930 生成 + fplll LLL），`--task sieve --TSD 100 --MLD 90`，单卡运行正常进入分桶/归约循环（goal_norm 持续下降），200 s 超时主动结束。注意：启动即预占约 42.7 GiB 主机内存（默认缓存档 PWC 14 + BWC 24 + SWC 4 GB），在跑着闪电战的 83.5 GiB 节点上只剩 1.8 GiB 可用——正式评估必须在 167 GiB 节点上做，或先改小 `*_DRAM_SLIMIT`/`HD_PWC_CACHE_GB`。`get_mempolicy: Operation not permitted` 为容器内 NUMA 警告，无害。
- 下一步（新会话、大卡空闲时）：用 138–145 维官方格、TSD 120–128 做与 G6K 的同格对比（墙钟、RSS、找到的范数），再决定是否把 159–166 维主攻换到它 + NVMe 库。CLI：`sieve --TSD/--CSD/--MLD`，`pump --ind_l/--ind_r/--MSD/--SSD/--DH/--DS`，`bkz --BSD/--JUMP/--D4F/--BDH/--STI/--STOP_INDEX`。

## 十三、名人堂前 50 名的打法（2026-12-21 12:45Z 抓取，全文备注存 `state/hof_top50_notes_20261221.txt`，原始页 `state/hof_raw_20261221.html`）
- **#50 159（Jingzhou Xu，12-19）**：BGJ-Sieve-AMX（CPU AMX-INT8），2×Xeon Gold 6530（64 核）+ **1008 GB RAM**；预处理 LLL + pruned BKZ-70（8 loops）+ progressive pump-and-jump BKZ-134（1 tour）；筛 CSD 60→132 共 4h47m，**在 CSD 132 以 488.2M 向量（全库）命中**，零落盘。对比我们：132 层库被截到 N(130)=366M，且无 BKZ 预处理。
- **#46 161（Dong Xiaole，12-20）**：**Colab G4**（RTX PRO 6000 Blackwell 96 GB，48 核 EPYC 9B45），6.56 h；BKZ-50 预约化 + G6K-GPU-Tensor NOYR workout，d_sieve 128、dh_dim 28、dh_vecs 32、dh_d4f 33。**#43 162（Youbin He，12-21）**：同类 Blackwell 96 GB + 48 核，G6K-GPU-Tensor BGJ1 + dual-hash workout f=30，11.7 h。→ 本周 159–162 三条新纪录里两条来自 Colab G4 级机器。
- **#48 160（Matsuoka，08-21）**：BGJ-Sieve-GPU，PotLLL + pruned BKZ-70，预处理 1h17m、筛 3h23m，在 **CSD 142** 命中；4×A100 80GB + 512 GB。**#38 165（12-12）**：2×H200，LLL + BKZ-60 + 单轮 GPU pnj-BKZ 三段（BSD 100/108/116，D4F 24/26/26，jump 6–7，合计 1h35m），筛 CSD 60→138 2h36m，再 138→140 各 1–2 h，最后对 1.78B 向量的池做 dh_final 提升（D4F 25）。**#21 177（12-19）**：2×A100 PCIe 40GB + **1 TB RAM**，pnj-BKZ 到 BSD 132（jump 9），CSD 146 零落盘。**#41 164（10-06）**：模拟器指导的渐进 pnj-BKZ，jump 9，D4F 26，各级单轮：BSD 100 25 min、112 49 min、120 2h45m、128 5h39m、138 23h、143 30h。
- **#42 163（Hashimoto，03-15）**：6×A100 80GB，Asynchronous Hybrid BKZ + 反复 G6K pump，MSD 131，14.84 h，峰值 595 GiB。**#35 167**：2×A100，692 GB，MSD 128。**Zhao/Ding/Yang 2024-05（#31/36/39/44/47）**：bgj3-epi8 + lsf-dualhash 纯 CPU，0.25–0.5 TB：165 维 MSD 125 仅 1.05 天、166 维 MSD 138 3.1 天、169 维 MSD 136 3.4 天。
- **对我们的含义**：(1) 前 50 没有人用"直接从 workout 基打最终 pump"的方式，全部是 pruned BKZ-60/70 + 单轮大跳 pnj-BKZ（BSD 100→116/132，jump 6–9，预处理期间关 dual hash）再筛；我们今晚实测一轮 blocksize-100 tour 已让 p 提升 22%。(2) 159 的纪录在 CSD 132 全库命中，我们在 132 只有 75% 的库；int8/BGJ 的每向量字节数决定能否全库。(3) 除 Colab G4 两例外，前 50 全部 ≥250 GB RAM；G4 机器 48 核 + 大内存 + Blackwell，是 Colab 内唯一能对齐对手的机型，需确认用户账号能否选到。(4) BGJ 引擎的 dh_final（对整池做 dual-hash 提升，D4F 25）与 lsf-dualhash 的提升能力明显强于我们 G6K 的 dh 参数（Zhao 组 165 维在 MSD 125 命中），是 p 的另一个倍数杠杆。
- **下会话建议顺序**：① 查 Colab 是否有 G4 运行时；② 在 40G 卡上用我们自己的已知答案（145 维 seed 300955 → 3016，G6K 半卡 6.1 h @120）做 BGJ-Sieve-GPU 全流程基准（预处理→筛→dh_final）；③ 大卡先做 pnj-BKZ 三段预处理（BSD 100/108/116，jump 6–9）再连打 159@132；若 ② 显示 BGJ 更快/更低 CSD 命中，把 159 主攻切到 BGJ（158 B/v → 167 GiB 可全库到 CSD 136，p_r43≈0.7）。

## 十四、"抄作业"作战方案：三卡流水线冲前 50（用户 2026-12-21 20:5x 指令"抓紧抄了 速推前50"）
**今晚已落地**（墙前）：
- Node-06：`svp_tail_bkz`（`fable_tail_06_bkz.sh`）在 159 第三发结束后，对结束时的 `ckpt_dim159_seed111.mat` 跑对手式单轮 pnj-BKZ stage A = blocksize 124 / D4F 24 / jump 6（BSD 100，全卡 12 线程），之后若 14:00Z 前仍有时间再跑 stage B = 134/26/6（BSD 108）；产物 `/opt/svp_work/exp/relay159_post_attempt2_pnj124j6d24.mat`。
- Node-05：默认 d4f 的三段实验（100:2 → 110:2 → 116:3）跑完后，`svp_b2` 自动在最优基上接 stage A（124/24/6，半卡）。
- 22:47 北京一次性任务（cron fbe40791）：拉回两节点 `exp/*.mat` 与日志，用 r43 模型选 p 最高的基；22:03 任务（8c3021e4）负责常规 .mat/候选/日志。
**下会话三卡分工**（接入顺序：Reconnect → `bootstrap_colab_node.py --print-commands` 一键命令 → `register_tokens()` + `deploy_node_stack()`；先 `nvidia-smi` + MemTotal 认机型）：
1. 大卡（167 GiB）：把 p 最高的预处理基推到 `/opt/svp_work/relay_dim159_seed111_best.mat`，立即连发 159@132：`taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-06 --targets 159:3296:132:111 --resume-mat <best.mat> --direct-msd --start-sieve-dim 132 --top-repeats 1 --skip-final-down-sieve --dh-dim 27 --up-lift-off --ram-limit-gb 148.0 --max-stagnant-pumps 3 --threads 12 --work-dir /opt/svp_work`（每发约 5.8 h；每发开始前换成小卡刚产出的更优基；链脚本改为按墙余量循环）。
2. 小卡 A（Node-01，83.5 GiB）：**预处理流水线**（筛维 ≤124，内存 ≤25 GB，小卡全速可跑）：对同一 159 基依次 stage B 134/26/6（BSD 108）→ C 142/26/7（BSD 116）→ D 150/26/9（BSD 124），每段结束保存 + 算 p + 拉回本地 + 推给大卡作下一发起点。对手 165 维在 2×H200 上 B/C 段各 30/44 min，我们单 A100-40G 预计 ×3–4。
3. 小卡 B（Node-05）：**BGJ-Sieve-GPU 全流程已知答案基准**：145 维 seed 300955（我们已知 3016，G6K 半卡 6.1 h @MSD120）：LLL + pruned BKZ-60 + pnj 段 → `hd_sieve --task sieve` 到 CSD 118–122 → `--task dh` 提升；比墙钟、RSS、是否找到 ≤3016。通过 → 159 主攻切到 BGJ（158 B/v，167 GiB 可全库到 CSD 136，p_r43≈0.7）；不通过 → Node-05 也加入预处理/159@128 连发。
4. 若账号能选 **Colab G4**（RTX PRO 6000 96 GB、176 GiB、48 核、≈10 CU/h）：大卡角色换到 G4——159@132 全库（488M×370 B≈181 GB，刚好放下）或 BGJ CSD 136；6 核 CPU 瓶颈随之消失。
5. 159 命中后同流程转 161（seed 255 基 b1=3503 未约化好，需先完整预处理；或换 seed 扫描）。
**不做的事**：int8 树（dh 路径崩溃 + 大量坐标溢出，114 维探针慢 4.5 倍）不进入任何正式流程；低维海选只在小卡确实空闲且墙前放不下上述任务时作为填充。

### 14.1 G4 换卡预案（用户 2026-12-21 21:2x 决定：放弃一张 A100-40G 换 Colab G4）
- 时机：Node-01 22:30 到墙时，该笔记本 Reconnect 前在"更改运行时类型"选 G4（RTX PRO 6000）。拿不到就退回 A100，三卡方案不变。
- 接入后顺序：① 一键命令 → `register_tokens()`（不校验 GPU 型号）→ `deploy_node_stack("Node-01")`（装的是 sm_80 二进制，在 sm_120 上不能用）→ ② 本地运行 `bash cluster/fable_g4_deploy.sh Node-01`：在节点上 `make -C kernel -j48 SMS=120` 重编内核（源码已含 MAX_SIEVING_DIM=144 + MADV_HUGEPAGE 补丁）、`setup.py build_ext --inplace`、1 分钟 GPU 冒烟（对照 A100-40G：100 维 f=20 → 67578，55.6 s）。
- 求解器分层：`determine_ec21_tier_limits` 新增 ≥172 GiB 档：d_full 131、db_limit N(131)=423M（约 146 GiB）、MSD ≤135（本地 `tools/remote_gpu_solver.py` md5 c8a5920875a9，随下次 deploy 下发；对现有 83.5/167 GiB 节点无影响）。
- 线程：48 核机器上 `--threads 44`，不要 `taskset -c 0-11`；`OMP_NUM_THREADS=1` 保留。
- G4 上 159 的打法：从最优预处理基连发 159@132（库 N(131)，接近 Xu 命中时的全库条件；GPU 快 2–3 倍 + 48 核，每发预计 2–2.5 h，约 10 发/天）；BGJ-Sieve-GPU 若要上 G4 也需按 sm_120 重编（其 CMake/Makefile 的 arch 标志待改）。
- 未验证项：WMMA FP16 核在 sm_120 的编译与性能（Dong Xiaole 的 161 维记录提到改用 PTX mma.sync），冒烟测试出结果前不要排任务。

### 14.2 两张 A100-80G 的"双流 + 共享基池"方案（2026-12-21 22:4x，用户要求用全部算力设计最优打法）
- **共享基池**：所有产出的 159 基（每发结束的 ckpt、每段 pnj-BKZ 的输出）拉回本地，用 r43 模型给每条基打分（MSD 132/134/136 的 p），任何一张卡开新一发前都从池里取 p 最高的基。打分只要几秒，是对手备注里没有的做法；今天的数据表明 pump 本身也在改善基（0.105→0.135）。
- **流 1（A 卡，G6K）**：`fable_chain_159_v2.sh`：对手式预处理 stage A（124/24/6）→ 159@132 连发，`--top-repeats 2`（顶层第二遍只花 1.5–2 h，按小时算命中率优于重新爬升），发与发之间视余量穿插下一段预处理。
- **流 2（B 卡）**：先跑 stage B/C（134/26/6、142/26/7，约 2.5 h）喂给基池；随后做 BGJ-Sieve-GPU 已知答案验证（145 维 seed 300955 → 3016，约 3–4 h，需重新编译，Node-05 的构建已随会话丢失）；验证通过 → B 卡用 BGJ 直接吃我们的预处理基，筛到 CSD 136（158 B/v，137 GB，167 GiB 放得下；NVMe 可溢出到 138），模型 p≈0.75/发，这是"一发定胜负"的路径；验证失败 → B 卡加入流 1 从 stage-C 基连发。
- **期望**：仅流 1 约 55%/天；两流并行（B 卡 G6K）约 70%/天；BGJ 路径成立则单发 ≈0.75。159 命中后目标转 161（B 卡在空档先把 seed 255 基做完整预处理）。
- **第三张卡（若有）**：161 预处理 + 连发，或 G4 替换 A 卡角色。

## 十五、G6K-GPU-Tensor 源码级调优点（2026-12-21 22:5x 读本地源码快照 `%TEMP%/fable_g6k_src/g6k-gpu`）
1. **VECDIM 粒度 32 → 16（约 −8% 顶层迭代时间）**：`gpu_sieve.cpp gpu_general_smartInit`：`new_VECDIM = ((n+31)/32)*32`，内核模板只实例化 64/96/128/160；n=129–144 全部按 160 算，内积 FLOPs 多付 11–24%。WMMA 片是 16 宽（`rowmat_frag_traits<16,16,16,__half>`），加一档 144 在数学上成立；需在 `GPUStreamGeneral.cu` 所有 `switch(VECDIM)` 补 `case 144` 并实例化（bucketing/triple_sieve/postprocess/dh 等），然后检查有无 `%32` 假设。验收：n=132 短筛与 160 版饱和度/候选对数一致、找到向量均为合法格向量（CPU 复核天然保证）。
2. **插入阶段与 GPU 搜索重叠（隐藏 Qi 的 8–27%）**：每次迭代 = B（GPU 分桶）→ P（GPU 内积 + CPU 去重/提升）→ Qi（`gpu_insert_queue`：CPU 把 transaction_db 写回 db，GPU 空转）。DB 不常驻显存、按桶流式上传，替换过程中读到"撕裂"的 x 只会得到另一条合法格向量（任意整数组合都在格中），长度由 CPU 重算把关，因此把第 k 轮的插入放到后台线程、与第 k+1 轮的 B/P 并行在正确性上是安全的；难点是 cdb 有序性（`sorted_until`/`min_i_index`）与 lenbound 统计的时序。中等工作量（一天 + 回归）。
3. **P 阶段 INT8 张量核（P 阶段 ×2，整轮约 −30%）**：`kernel_triple_sieve<VECDIM,TRIPLE>` 全程 half（输入 `a`、`len`、`ips` 都是 half）。改为每向量归一化 + 单缩放因子量化到 int8，`wmma m16n16k16 s8→int32` 累加，阈值按 `len_i+len_j−lenbound` 在 int32 域逐对比较；需要 `row_matrix/row_data` 的 int8 变体与上传路径配合。大工作量（数天），验收是 110–120 维候选对集合与 half 版一致（漏报 <1%）。
4. **参数级 A/B（无需改码，B 卡首小时可做）**：`--bucketer bdgl`（需 `gpu_triple=false`、VECDIM 160 走 2block 核）vs bgj1 在 n≈120–126 的每轮时间与饱和速度；`multi_bucket` 2/4/8；`streams_per_thread` 1/2；`threads` 12/10/6。论文称 BDGL 在 GPU 上高维才划算，正是我们的区间，值得测。
顺序：先启动两张卡的 159 任务（第 0 层），B 卡预处理窗口内做第 4 项 A/B 与第 1 项编译验证；第 2、3 项在隔离树开发，回归通过后才进生产。
