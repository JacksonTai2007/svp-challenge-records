# Operations runbook

<!-- Sources: cluster/*.py, cluster/*.sh, cluster/daemon_watchdog.ps1, tools/*.py, state/fable_audit_report.md §10.3, facts_repo.md §6. No secrets: tokens, tunnel hosts, keys and e-mail addresses are replaced by placeholders. -->

## 中文摘要

- 接入：Colab VM 里起只监听本机的 sshd，套 wstunnel，再用 cloudflared 开临时隧道；VM 打印一行令牌，贴回本地，本地 ssh 用 `ProxyCommand` 直连。
- 部署：预编译的 sm_80 包按 MD5 校验安装，一到两分钟就绪；慢隧道下改用"先 scp、在节点 tmux 里解包、逐项校验"的稳健流程。
- 运行：每卡两个 6 线程槽绑定超线程对；目标列表写成 `维度:纪录:最大筛维`；只在种子边界切换；已解维度用 flag 共享。
- 守护进程：每 90 秒巡检，候选先落盘，再拉官方格基、精确验算、打包、自动提交；进程独立于任何编辑器会话，由每 5 分钟一次的看门狗保活。
- 24 小时墙：按 `/proc/uptime` 计算，提前 40 分钟提醒，提前拉日志；只 Reconnect，不 Delete runtime。
- 故障与修复表：十几种我们真的踩过的坑，每条给出原因和改法。

## 1. The shape of the system

```
 Google Colab VM (one per node label)                     Local Windows controller
 ┌──────────────────────────────────────────┐             ┌──────────────────────────────────┐
 │ sshd 127.0.0.1:2222 (Ed25519 only)       │             │ cluster/bootstrap_colab_node.py   │
 │   ▲                                      │             │   register token → ssh_config     │
 │ wstunnel server ──► cloudflared quick     │ ◄── wss ──► │ ssh -F cluster/ssh_config Node-06 │
 │   tunnel  wss://<subdomain>.trycloudflare │             │   ProxyCommand wstunnel client …  │
 │ prints: SVP_TUNNEL|Node-06|wss://<subdomain>.trycloudflare.com|<SECRET>            │                                   │
 │                                          │             │ cluster/mission_daemon.py --loop  │
 │ /opt/svp_stack  (toolchain, g6k-gpu)     │             │   every 90 s: probe, pull WINS,   │
 │ /opt/svp_work/a, /opt/svp_work/b (slots) │             │   checkpoints, verify, submit     │
 │   tmux svp_a / svp_b: remote_fast_blitz  │             │ Windows task SVP_DaemonWatchdog   │
 └──────────────────────────────────────────┘             └──────────────┬───────────────────┘
                                                                          ▼
                                                       latticechallenge.org generator.php / submission.php
```

## 2. Bootstrapping a Colab GPU session

1. Open a Colab notebook with the GPU you want, open its **terminal** (not a code cell), and paste the node's bootstrap one-liner. The one-liner (generated locally by `bootstrap_colab_node.py --print-commands`) is a gzip+base64 bash script that installs an isolated OpenSSH daemon on `127.0.0.1:2222` accepting only the controller's Ed25519 key, starts `wstunnel server` restricted to that port with a per-node secret, starts `cloudflared tunnel --url http://127.0.0.1:18080`, records the boot time, and prints

   ```
   [Node-06 ONLINE] GPU: NVIDIA A100-SXM4-40GB, 40960 MiB
   SVP_TUNNEL|Node-06|wss://<subdomain>.trycloudflare.com|<SECRET>
   ```

   Why a tunnel at all: Colab exposes no ports; the quick tunnel carries WebSocket, so ssh is wrapped in WebSocket by wstunnel. Pitfalls we hit: a `!` in the pasted line is expanded by bash history in the terminal (paste without the `!bash -c` wrapper); single lines over ~2,000 characters are truncated by the terminal (use a wrapped heredoc); a quick tunnel returns HTTP 530 if the tab sleeps.
2. Paste the `SVP_TUNNEL` line back to the controller: `python cluster/bootstrap_colab_node.py --register "SVP_TUNNEL|…"`. This rewrites `cluster/ssh_config` with a `ProxyCommand` using the local `wstunnel.exe` in stdio mode (no local daemon), and `cluster/nodes.json`. From now on `ssh -F cluster/ssh_config Node-06 <cmd>` works, and every script uses `run_ssh_command(node, cmd, timeout)`.
3. The **24-hour wall**: Colab recycles the VM 24.0 hours after boot as reported by `/proc/uptime` (the bootstrap's own timestamp is 10–25 minutes later and will mislead you). We kept a reminder 40 minutes before each wall, pulled logs and candidates twice before it, and after the wall pressed **Reconnect** in Colab, never **Delete runtime** — deleting the runtime on 20 December lost an 80 GB session and left only an L4 on offer.

Hardware labels lie: the same label (Node-01, Node-06) was attached to a 40 GB card one day and an 80 GB card the next. Trust `nvidia-smi` and `free -g` after every reconnect.

## 3. Deploying the solver stack

What goes on a node: a Python 3.11 venv, fplll/fpylll, NTL 9.3.0 with the official generator, G6K-GPU-Tensor built for CUDA 13 / sm_80 with `MAX_SIEVING_DIM=144` and the huge-page patch (see `patches/`), the small-prime seed scanner, and our three solver scripts.

- **Standard path** (`deploy_node_stack`): stream the 40 MB pre-built bundle through ssh stdin and untar; apply the source patch; check the host's CPU flags against the flags the `.so` files were built with (`-march=native`); install the pre-built `libG6K.so` and the two Cython modules and assert their MD5s and that `libG6K.so` contains two `madvise` references; install the tools and compare MD5s. Typical time: 52–95 s. If the CPU flags differ, fall back to a source build (`make -C kernel -j12`, about 9 minutes).
- **Robust path** (`cluster/fable_deploy_robust.py`), written after the standard path was cut twice mid-stream by a slow tunnel: scp every artefact first (with retries), run the unpack/restore inside a node-side `tmux` session and poll for a done marker, then the same patch/ISA/MD5 steps. 95 s on a normal tunnel, about 10 minutes on a bad one, but it finishes.
- Never recompile ad hoc on a node: on 20 December freshly compiled libraries lacked the huge-page patch for a day while the patched build sat in `artifacts/`. Install by MD5.

## 4. Running the harvest

- **Slots.** Two processes per GPU, six threads each, pinned to hyper-thread pairs: slot a `taskset -c 0,1,2,6,7,8`, slot b `taskset -c 3,4,5,9,10,11`, `OMP_NUM_THREADS=1`. Each slot has its own work directory (`/opt/svp_work/a`, `/b`), log, candidates file and checkpoints. A third slot only fights for CPU.
- **Targets.** `--targets 133:2852:114,138:2915:119,137:2897:118` means: dimension 133, record to beat 2852, maximum sieving dimension 114; then 138; then 137. Each slot gets a disjoint seed range (`--scan-start 540000` vs `640000`) so two slots never sieve the same seed.
- **Per dimension**: the scanner prescans 1,500 seeds in about 40 s (and the remaining 4,000 in the background) and keeps those with p/2^(10n−1) ≤ 1.015; up to 40 seeds are sieved in order of that ratio. Per seed: LLL + progressive BKZ (24/44/60, about 90 s), pumps on the schedule (76 82 88 94 100 104 then strides of 3 to the target), boosted final pump without down-sieve, a `.mat` checkpoint after each pump, and the record watcher. A hit writes a line to `candidates_breaking_record.jsonl`, stops the seed and moves to the next dimension.
- **SOLVED flags.** When a dimension is verified, the controller writes `/opt/svp_work/SOLVED_DIM_<n>.flag` on every node; a slot checks it before each pump and before each new seed and skips the whole dimension (the original code skipped seed by seed and burned ~100 s of BKZ per remaining seed — fixed on 24 December).
- **Changing a slot** (`cluster/fable_harvest_relaunch4.sh NODE SLOT CORES SCANSTART "TARGETS" boundary`): waits until the slot's log shows the current seed finished (a `[DONE #N/N]`, early-rotate or candidate line newer than the last `START_BLITZ`), terminates the slot by its exact command line (`pgrep -o -f "^python -u … --node-id Node-06a "`, never `pkill -f pattern`, which once killed the ssh session running it), rebuilds `--skip-seeds` from the log, and relaunches. Run it detached in tmux so an ssh drop cannot interrupt the wait.
- **Stopping for good** (`cluster/fable_stop_at_boundary.sh NODE SLOT`): same wait, then stop without relaunch.
- **Resuming a seed across a wall**: pull its latest `.mat`, upload it to the new VM and start with `--explicit-first-seeds <seed>:<ratio> --resume-mat <file> --start-sieve-dim <d>`. The schedule builder must honour the start dimension (fixed on 24 December; before the fix a resume at 113 re-ran 107 and 110 first).
- **Fresh VM** (`cluster/fable_harvest_launch_v3.sh NODE`): writes all solved flags, then launches slots a and b with the node's default target lists and seed ranges.

## 5. The mission daemon

`python cluster/mission_daemon.py --loop --interval 90` on the controller. Each cycle:

1. **Probe** every node over ssh (status: `nvidia-smi`, RAM, uptime, `live_status.json`, log tails; timeout 100 s) and append a heartbeat to `state/experiments.jsonl` and `state/daemon_latest.json`. The candidates file is pulled in a **separate** ssh call: on 23 December a candidate line made the combined probe output large enough to stall the channel, the node was marked offline, and record 124 waited 21 minutes until a human noticed.
2. **Checkpoints**: copy the newest `.mat` per slot to `state/checkpoints/` (timeout 120 s).
3. **Candidates**: persist each new candidate to `state/candidates/CAND_*.json` before anything else.
4. **Audit**: refresh the Hall of Fame (`tools/sync_leaderboard.py --min-dim 118`, default range 118–175 — a run with `--min-dim 130` once deleted the sub-130 dims from the targets file); fetch the official basis for that dimension and seed (`tools/fetch_lattice.py`, from `generator.php`, with the parity check); run `tools/verify_vector.py --basis … --vec … --dim … --record <live record> --json` (exact dimension/non-zero check, 4·Σvᵢ² < (2·record − 1)² in big integers, exact rational solve of x·B = v with integer x); on success write `state/hall_of_fame_ready/WIN_dim<n>_seed<s>_norm<norm>_node<id>.txt`.
5. **Submit**: `tools/submit_hof.py <WIN file>` re-verifies against the live record and posts the form (`vector, dimension, seed, name, email, algorithm checkboxes, notes`) to `submission.php`; the response is stored next to the WIN file as `.submitted.json`. Candidate-to-listed took 48–120 s in practice.
6. **Flags and records**: write `SOLVED_DIM_<n>.flag` on all nodes and push `record_live.json` (current records) so running slots tighten their goal.

Keeping it alive: a daemon started from an editor's tool shell dies with that shell (it did, on 23 December). Start it detached (`Invoke-CimMethod Win32_Process Create` on Windows) and register `cluster/daemon_watchdog.ps1` as a scheduled task every 5 minutes: if no daemon process exists or `daemon_latest.json` is older than 420 s, (kill and) restart. Clear `NO_COLOR` from the environment first — `wstunnel.exe` treats `NO_COLOR=1` as an invalid `--no-color` value and the ssh ProxyCommand fails.

## 6. The 24-hour wall playbook

1. T−40 min: remind the operator; the running seeds usually finish before the wall, do not kill them early.
2. T−25 min and T−5 min: pull both slot logs, the candidates files, `fable_chain.log`, `record_live.json`, the solved-flag list and uptime to `state/checkpoints/wall_<date>/<node>/`; pull the `.mat` of any promising seed (one at 2905.65 against a record of 2893 was carried across two walls this way).
3. After the wall: Reconnect in Colab, paste the one-liner, register the new token (wait ~40 s for the tunnel), deploy (robust path), upload the launcher and any checkpoint, launch, verify both slots are sieving, confirm the daemon sees the node.

## 7. Failure modes we hit, and the fixes

| symptom | cause | fix |
|---|---|---|
| Node marked OFFLINE while GPUs are at 100% | daemon's ssh probe timed out at 40 s on a fully loaded 12-vCPU host | probe timeout 100 s, checkpoint pull 120 s |
| ssh calls hang 75–120 s from the daemon but take 4 s interactively | hidden-window process passes an invalid stdin to ssh | `ssh -n -o BatchMode=yes`, `stdin=DEVNULL` |
| Record found but not submitted for 21 min | candidate line enlarged the probe output; channel stalled; false offline | WINS pulled in a separate ssh call |
| `wstunnel.exe` fails: `invalid value '1' for '--no-color'` | `NO_COLOR=1` in the tool environment | unset `NO_COLOR` before starting the daemon |
| Daemon vanished without a traceback | child of a restarted editor process; once unexplained | detached start via WMI + 5-minute watchdog task |
| Deploy stops half-way, no venv on the node | 40 MB tar streamed through ssh cut by the tunnel | robust deploy: scp with retries, unpack in node tmux, poll, MD5 |
| Remote shell killed by our own command | `pkill -f pattern` / `pgrep -f pattern` matched the ssh shell's own command line; `tmux kill-session -t svp_a` prefix-matched `svp_after_a` | anchored `pgrep -o -f "^python -u …"`, `tmux -t =exact` |
| Slot keeps cycling through seeds of a dimension already solved | SOLVED flag checked only inside the pump loop | check the flag before each new seed and skip the dimension |
| Resume from checkpoint re-runs lower pumps | schedule builder ignored the start dimension | filter the top pumps by `>= start_d` |
| A 5.8 h top-layer run ends exactly at its starting norm | `dh_dim 28` with 27 free dimensions disables the dual hash | keep `dh_dim ≤ dim − MSD`; later `dh_dim = 16` |
| "P = 100%" runs that never hit | Stirling-approximation GH 1.97% low, raised to the n-th power | exact log-gamma GH; quote only the conservative probability |
| Freshly compiled kernel 10–15% slower, no huge pages | rebuilt on the node without the `madvise` patch; `rebuild.sh` reset `MAX_SIEVING_DIM` | install artefacts by MD5, assert `MADVISE_COUNT=2` |
| Segfault in `GPUStreamGeneral::send_X_range` (3.7% of seeds) | not root-caused (bucket/db size mismatch suspected) | supervised restart; the seed list continues |
| Colab session gone 1–19 h before its wall | account/runtime-level termination; never confirmed | pull artefacts as they are produced; reconnect |
| Generated basis differs from the site's | modern NTL random generator | NTL 9.3.0 build of the official generator, parity-checked |
| Verifier would accept a tie | integer rounding on the site | exact norm < record − 0.5 (4·Σvᵢ² < (2·record − 1)²) — the site itself rejected a 2851.503 vector against a 2852 record |

## 8. Reproduce checklist

1. Generate a controller key pair and the per-node one-liners: `python cluster/bootstrap_colab_node.py --print-commands` (keys under `cluster/keys/`, never committed).
2. Start a Colab GPU session, open the terminal, paste the one-liner, copy back the `SVP_TUNNEL` line; `--register` it; `ssh -F cluster/ssh_config Node-06 nvidia-smi`.
3. Deploy: `python cluster/fable_deploy_robust.py Node-06` (needs `artifacts/` built from `patches/` — see `patches/README.md` — or your own bundle).
4. Edit the target lists and seed ranges in `cluster/fable_harvest_launch_v3.sh`, upload it, run `bash /opt/svp_work/fable_harvest_launch_v3.sh Node-06`.
5. Set `SVP_PARTICIPANT_NAME`, `SVP_PARTICIPANT_EMAIL`, `SVP_PARTICIPANT_URL` in the controller's environment; start `cluster/mission_daemon.py --loop --interval 90` detached and register the watchdog task.
6. Watch `state/daemon_latest.json`; before each 24 h wall pull logs; after it, reconnect and repeat from step 2.

What we would automate next: the reconnect itself (Colab offers no API for it), pulling every new `.mat` and candidate as it appears rather than on the daemon's cycle, computing the hits ÷ ΣP_msd capture metric per dimension, and a root cause for the `send_X_range` segfault.
