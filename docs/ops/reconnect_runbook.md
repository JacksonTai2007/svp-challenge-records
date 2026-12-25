# 三节点 24h 断连重连值守手册 (`state/reconnect_runbook.md`)

**今晚断连窗口（按 `uptime -s + 24h` 硬墙 → `boot_utc + 24h`）**：
- **Node-06 (40GB / 83.5GiB)**：`14:37:03Z ~ 15:03:51Z`（**北京时间 `22:37 ~ 23:04`**）
- **Node-01 (80GB / 167.1GiB)**：`15:20:24Z ~ 15:35:22Z`（**北京时间 `23:20 ~ 23:35`**）
- **Node-05 (40GB / 83.5GiB)**：`16:43:35Z ~ 16:54:59Z`（**北京时间次日 `00:43 ~ 00:55`**）
- **单节点重连全流程总耗时（`2026-12-19` 晚 `Node-05` `16:54:59Z → 17:00:43Z` 实测）**：**约 `5 分 44 秒`**（三卡可并行复装）。

---

## Step 1：【必须人工亲手点】Colab 重建 Runtime 并拉起 `cloudflared` 隧道
> **12-19 晚实测耗时**：约 **`60 ~ 90 秒` / 节点**（安装 `openssh-server` + `cloudflared` Quick Tunnel 握手）。

1. 本地生成三节点粘贴命令（若已生成可直接复用）：
   ```powershell
   python cluster/bootstrap_colab_node.py --print-commands
   ```
2. **【必须人工亲手点】** 在对应 Colab 浏览器页面：
   - 点击菜单 `Runtime -> Disconnect and delete runtime`（或断连弹窗点击 `Reconnect`），确认机型（**Node-01** 必选 `A100 80GB + High-RAM 167GB`；**Node-05 / Node-06** 选 `A100 40GB + High-RAM 83.5GB`）；
   - 新建代码单元格，粘贴对应 `Node-01` / `Node-05` / `Node-06` 的单行 `!bash -c "..."`（终端里去掉开头的 `!`）并点击运行；
   - **【必须人工亲手复制】** 等待终端打印 `SVP_TUNNEL|Node-XX|wss://....trycloudflare.com|svp_nodeXX_...` 行并复制回本地。

---

## Step 2：更新 `cluster/ssh_config` 与 `cluster/nodes.json` 并验明硬件
> **12-19 晚实测耗时**：**`44 秒`**（`16:54:59Z → 16:55:43Z`，含 WebSocket SSH 握手与 `nvidia-smi / lscpu / free -m` 并发审计）。

```powershell
# 可单台注册，也可将多行 SVP_TUNNEL|... 拼在同一字符串一次性注册：
python cluster/bootstrap_colab_node.py --register "SVP_TUNNEL|Node-06|wss://<subdomain>.trycloudflare.com|<SECRET>
python cluster/bootstrap_colab_node.py --register "SVP_TUNNEL|Node-01|wss://<subdomain>.trycloudflare.com|<SECRET>
python cluster/bootstrap_colab_node.py --register "SVP_TUNNEL|Node-05|wss://<subdomain>.trycloudflare.com|<SECRET>
```

---

## Step 3：从 `artifacts/` 复装 `sm_80 + CUDA 13` 求解栈（优先安装含 `MADV_HUGEPAGE` 的预编译 `g6k_m144_so.tar.gz`）
> **实测耗时**：`bcn.deploy_node_stack(nid)` 全程约 **`90 ~ 120 秒`**（自动识别 `/mnt/local-scratch`、校验 CPU 指令集后直装预编译 `libG6K.so` `md5=f489242dbae9176b34b3df82aca9419e` 并核对 `madvise=2`，免去现场 `nvcc` 重编；仅当宿主指令集不兼容时回退编译已含 `MADV_HUGEPAGE` 补丁的 `control.cpp`）。

```powershell
@'
import sys
sys.path.insert(0, "cluster")
import bootstrap_colab_node as bcn

for nid in ["Node-06", "Node-01", "Node-05"]:  # 按实际重连节点增删
    bcn.deploy_node_stack(nid)
'@ | python -
```

**起栈与进程启动后核对命令（验证实际加载路径、`libG6K.so` MD5、`madvise=2` 与 `Rss > 5 GB` 后的 `AnonHugePages > 0`）**：
```powershell
python cluster/bootstrap_colab_node.py --node Node-06 --cmd "ldd /opt/svp_stack/g6k-gpu/g6k/siever.cpython-311-x86_64-linux-gnu.so | grep -i g6k && md5sum /opt/svp_stack/g6k-gpu/kernel/libG6K.so && grep -ac madvise /opt/svp_stack/g6k-gpu/kernel/libG6K.so && PID=\$(pgrep -f remote_gpu_solver.py | head -n1) && grep -E '^(Rss|AnonHugePages):' /proc/\$PID/smaps_rollup"
```

---

## Step 4：推送 `tools/` 三个远端脚本 + `.mat` 检查点并强制核对 MD5
> **12-19 晚实测耗时**：**`12 ~ 18 秒`**。期望脚本 MD5：
> - `remote_gpu_solver.py` : `f2de847093ca7a624bd34ffccfefd024`
> - `remote_seed_scout.py` : `67725d0f1f94bdb2dd914c51c216ba66`
> - `remote_fast_blitz.py` : `d464bdbab8fde23bcf3f2e965beb0c28`

```powershell
@'
import subprocess, sys
sys.path.insert(0, "cluster")
import bootstrap_colab_node as bcn

EXPECTED = {
    "remote_gpu_solver.py": "f2de847093ca7a624bd34ffccfefd024",
    "remote_seed_scout.py": "67725d0f1f94bdb2dd914c51c216ba66",
    "remote_fast_blitz.py": "d464bdbab8fde23bcf3f2e965beb0c28",
}
CKPT_STAGE = {
    "Node-01": [
        ("state/checkpoints/Node-05_dim162_seed13588.mat", "/opt/svp_work/relay_dim162_seed13588.mat"),
        ("state/checkpoints/Node-01_dim159_seed111_d127_relay.mat", "/opt/svp_work/Node-01_dim159_seed111_d127_relay.mat"),
    ],
    "Node-05": [("state/checkpoints/Node-05_dim162_seed13588.mat", "/opt/svp_work/ckpt_dim162_seed13588.mat")],
    "Node-06": [("state/checkpoints/Node-06_dim163_seed25553.mat", "/opt/svp_work/ckpt_dim163_seed25553.mat")],
}

for nid in ("Node-06", "Node-01", "Node-05"):
    bcn.run_ssh_command(nid, "mkdir -p /opt/svp_stack/tools /opt/svp_work", 15)
    for fn, exp_md5 in EXPECTED.items():
        r = subprocess.run(
            ["ssh", "-F", str(bcn.SSH_CONFIG_PATH), "-T", nid,
             f"cat > /opt/svp_stack/tools/{fn} && md5sum /opt/svp_stack/tools/{fn}"],
            input=open(f"tools/{fn}", "rb").read(), capture_output=True, timeout=25,
        )
        out = r.stdout.decode("utf-8", "replace").strip()
        assert out.startswith(exp_md5), f"{nid} {fn} MD5 mismatch: {out}"
        print(f"[{nid}] OK {out}")
    for src, dst in CKPT_STAGE[nid]:
        subprocess.run(
            ["ssh", "-F", str(bcn.SSH_CONFIG_PATH), "-T", nid, f"cat > {dst}"],
            input=open(src, "rb").read(), check=True, timeout=30,
        )
'@ | python -
```

---

## Step 5：【必须人工拍板 A 或 B】拉起三节点求解任务
> **实测耗时**：**`5 秒`**。

- **Node-01（二选一，【必须人工拍板】选 A 冲 `162` 或选 B 续冲 `159`）**：
  ```powershell
  # 方案 A（冲 dim=162 seed=13588 @ MSD=131）：
  python cluster/bootstrap_colab_node.py --node Node-01 --cmd "tmux new-session -d -s svp_campaign \"bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-01 --targets 162:3325:131:13588 --resume-mat /opt/svp_work/relay_dim162_seed13588.mat --start-sieve-dim 131 --direct-msd --top-repeats 1 --final-pump-boost --skip-final-down-sieve --up-lift-off --ram-limit-gb 148.0 --max-stagnant-pumps 3 --threads 12 --work-dir /opt/svp_work >> /opt/svp_work/campaign.log 2>&1'\""

  # 方案 B（从 d=127 接力基续冲 dim=159 seed=111 @ MSD=131）：
  python cluster/bootstrap_colab_node.py --node Node-01 --cmd "tmux new-session -d -s svp_campaign \"bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-01 --targets 159:3296:131:111 --resume-mat /opt/svp_work/Node-01_dim159_seed111_d127_relay.mat --start-sieve-dim 131 --direct-msd --top-repeats 1 --final-pump-boost --skip-final-down-sieve --up-lift-off --ram-limit-gb 148.0 --max-stagnant-pumps 3 --threads 12 --work-dir /opt/svp_work >> /opt/svp_work/campaign.log 2>&1'\""
  ```
- **Node-05 / Node-06（单种子续烘至 `126/124`，或切 `MEMORY.md §7`“宽不深”双进程方案）**：
  ```powershell
  python cluster/bootstrap_colab_node.py --node Node-05 --cmd "tmux new-session -d -s svp_campaign \"bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-05 --targets 162:3325:126:13588 --resume-mat /opt/svp_work/ckpt_dim162_seed13588.mat --start-sieve-dim 125 --top-repeats 1 --down-sieve-min-n-gap 12 --up-lift-off --ram-limit-gb 73.0 --max-stagnant-pumps 4 --threads 12 --work-dir /opt/svp_work >> /opt/svp_work/campaign.log 2>&1'\""
  python cluster/bootstrap_colab_node.py --node Node-06 --cmd "tmux new-session -d -s svp_campaign \"bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-06 --targets 163:3333:124:25553 --resume-mat /opt/svp_work/ckpt_dim163_seed25553.mat --start-sieve-dim 124 --top-repeats 1 --down-sieve-min-n-gap 12 --up-lift-off --ram-limit-gb 73.0 --max-stagnant-pumps 4 --threads 12 --work-dir /opt/svp_work >> /opt/svp_work/campaign.log 2>&1'\""
  ```

---

## Step 6：只读联调验证
> **实测耗时**：**`6 ~ 10 秒`**（确认三节点 `STACK=READY`、`svp_campaign` 存活、GPU/RAM 遥测与最新 `mtime` 日志正常）。

```powershell
python cluster/monitor_tick.py --no-launch
```
