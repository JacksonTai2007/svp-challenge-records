# SVP Challenge Cluster Strategy & Runtime State (`state/MEMORY.md`)

- **Last Leaderboard Sync**: `2026-12-20T09:32:15Z` (`1121` entries from `halloffame.php`, stored in `state/leaderboard_targets.json`).
- **Stopping Criterion**: At least **2 distinct dimensions** with verified record-breaking submission reports in `state/hall_of_fame_ready/` (`tools/verify_vector.py` exit code `0`, strict norm `< record - 0.5`).

## 1. Verified Cluster Hardware & Resource Limits

| Node | GPU / CUDA | vCPU | System RAM | OOM Guard (90%) | Storage | Assigned Role & Dimensions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Node-01** | A100-SXM4-80GB (CUDA 13.0) | 12 (6C/12T) | 167.1 GiB | 150.0 GB | 236G + 369G NVMe (`/mnt/local-scratch`) | Deep GPU Sieve: `dim=161`, `dim=159`, `dim=162` |
| **Node-05** | A100-SXM4-40GB (CUDA 13.0) | 12 (6C/12T) | 83.5 GiB | 75.0 GB | 236G Disk | Mid-Range PnJ + Lucky Seeds: `dim=153`, `dim=151`, `dim=156` |
| **Node-06** | A100-SXM4-40GB (CUDA 13.0) | 12 (6C/12T) | 83.5 GiB | 75.0 GB | 236G Disk | Build Host + Seed Screening + `dim=145`, `dim=150` |

## 2. Quantitative Target Selection

1. **Node-06 (`142..150`)**:
   - `dim=145`: Current record `3035` (`AF = 0.99602`, `seed=12`). Highest AF in `142..150` (cf. `dim=144` at `AF = 0.96536`). With `sieve_dim = 124..126` + Dual-Hash lifting (`dh_vecs=32`) on top-scoring seeds (minimizing projected tail Gaussian Heuristic $\text{GH}(\pi_k(L))$), expected $\lambda_1 < 3015 < 3034.5$.
   - `dim=150`: Current record `3078` (`AF = 0.99465`, `seed=1`). Secondary target at `sieve_dim = 126..128`.
2. **Node-05 (`151..158`)**:
   - `dim=153`: Current record `3173` (`AF = 1.01477`, `seed=0`, 2024-05-04). Significant positive AF anomaly (`3173` exceeds both `dim=154` [`3156`] and `dim=155` [`3148`]). `sieve_dim = 128..130` + Dual-Hash lifting (`dh_dim4free=26`) achieves `AF <= 1.005` (`norm <= 3145 < 3172.5`) well within 75 GB RAM.
   - `dim=151`: Current record `3128` (`AF = 1.01021`, `seed=0`). Fast turnaround at `sieve_dim = 126..128`.
   - `dim=156`: Current record `3219` (`AF = 1.01986`, `seed=0`, 2021-01-22).
3. **Node-01 (`157..165`)**:
   - `dim=161`: Current record `3344` (`AF = 1.04345`, `seed=0`, 2024-05-04). Largest AF anomaly below dim 175 (`3344` exceeds `dim=162..164`). Progressive workout through `sieve_dim = 128..136` + Dual-Hash lifting reaches `AF ~ 1.015..1.028` (`norm ~ 3260..3300 < 3343.5`) within 150 GB RAM.
   - `dim=159`: Current record `3296` (`AF = 1.03813`, `seed=2`). Secondary high-AF target.


## 4. Verified Hall of Fame Conquests & T1+T2 Empirical Canary (2026-12-20)

- **Identity & GitHub Metadata**:
  - `Name of Participant`: `Jackson Tai`
  - `Contact Email`: `<contact-email-redacted>`
  - `Optional Notes` Line 1: `https://github.com/JacksonTai2007` (enforced by `cluster/mission_daemon.py` and `tools/submit_hof.py`).
- **Live Hall of Fame Record Status（1 个在榜：`135`）**:
  1. **`dim = 133`, `seed = 65444`**（已被 `2852` 覆盖，不再回打 `133/134`）：我方 `||v||_2^2 = 8,316,146`，精确范数 `2883.772876`（`2884`, `AF = 0.99169`）已被 `Chongyang Wang`（`norm = 2852`, `seed = 880396`, `2026-12-20`, `Position #147`）覆盖，退居该维第 2（`Position #148`），不再回打 `133/134`。
  2. **`dim = 135`, `seed = 61484`**（当前在榜该维第 1）：`||v||_2^2 = 8,453,492`，精确范数 `2907.488951`（**`2907`**, `AF = 0.99261`），破原纪录 `2910`（`-2.51`），在榜 `halloffame.php` `Position #136`（首行备注 `https://github.com/JacksonTai2007`）。
- **Node-06 `T1 (pump_ec21) + T2 (multi_bucket=4)` Empirical Canary (`dim=135`, `d=104..114`)**:
  - Baseline (`seed=60513`, legacy pump, `multi_bucket=2`, `d=104..114` sum `3893.4s` / full `tot=4305.5s`): `d=104: 225.2s, d=108: 402.3s, d=110: 553.1s, d=112: 774.2s, d=113: 910.1s, d=114: 1028.5s`; `fable_gpu_duty.py` `ALL T=3281s, B=19.2%, P=51.6%, Qi=27.8%, GPU duty=68.8%, best=2956.10`.
  - `T1+T2` (`seed=61484`, `pump_ec21`, `multi_bucket=4`, `d=104..114` sum `2812.0s`, **-27.8% wall time**): `d=104: 196.4s (-12.8%), d=108: 371.9s (-7.6%), d=110: 515.5s (-6.8%), d=112: 710.0s (-8.3%), d=113: 849.3s (-6.7%), d=114: 168.9s (down_sieve=False + record hit!)`; `fable_gpu_duty.py` `ALL T=2270s, B=13.1% (-6.1pp bucketing share!), P=56.7%, Qi=28.9%, GPU duty=68.5%, best=2907.49 (WORLD RECORD)`.

## 5. Phase-2 Top-Ranks Two-Stage Rocket Pipeline (Active @ 08:20 UTC)

- **`Node-01` (`167.1 GiB RAM`, empirical `363–367 B/v`)**: Finishing `d=127` on **`dim=159, seed=111`** (`rec=3296`, **Global `Position #49`**); post-`[DONE #1]` direct-MSD jump (`MSD=131/130`, `--direct-msd --final-pump-boost --skip-final-down-sieve --up-lift-off`).
- **`Node-05` (`83.5 GiB RAM`)**: Pivoted from conquered `dim=135` to **`dim=162`** (`rec=3325, AF=1.03751, seed=0`, **Global `Position #43`**) — `svp_scan_small_p` (6,600 seeds) + `d=76..126` relay `.mat` baking (`db_limit=N(124)`).
- **`Node-06` (`83.5 GiB RAM`)**: Pivoted from conquered `dim=135` to **`dim=163`** (`rec=3333, AF=1.03698, seed=0`, **Global `Position #42`**) — `svp_scan_small_p` (6,600 seeds) + `d=76..125` relay `.mat` baking (`db_limit=N(124)`).
- Note: Competitor updated `dim=161` on `2026-12-20` to `norm=3304 (AF=1.03512, seed=32)`, making `dim=159 (1.03813)`, `dim=162 (1.03751)`, `dim=163 (1.03698)`, and `dim=166 (1.03988, Pos #36)` higher-AF priority targets.


## 6. 24h Session Hard Walls & Node-01 Next-Session Pre-Plans (2026-12-20 09:35 UTC)

### 6.1 Three-Node 24h Hard Wall Timestamps (`uptime -s` & `boot_utc.txt`)

| Node | `uptime -s` (VM Boot UTC) | VM 24h Hard Wall (UTC / CST `UTC+8`) | `boot_utc.txt` (Init UTC) | Init + 24h (UTC / CST `UTC+8`) | Remaining to VM Wall @ `09:35:08Z` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Node-06** | `2026-12-19 14:37:03` | **`2026-12-20 14:37:03Z` / `22:37:03`** | `2026-12-19T15:03:51Z` | `15:03:51Z` / `23:03:51` | `5.03 h` (`5.48 h` to init+24h) |
| **Node-01** | `2026-12-19 15:20:24` | **`2026-12-20 15:20:24Z` / `23:20:24`** | `2026-12-19T15:35:22Z` | `15:35:22Z` / `23:35:22` | `5.75 h` (`6.00 h` to init+24h) |
| **Node-05** | `2026-12-19 16:43:35` | **`2026-12-20 16:43:35Z` / `2026-12-21 00:43:35`** | `2026-12-19T16:54:59Z` | `16:54:59Z` / `00:54:59 (+1d)` | `7.14 h` (`7.33 h` to init+24h) |

### 6.2 Node-01 Next-Session Launch Commands (Prepared Only — Do Not Kill Current `d=130`)

- **Current-Session Early-Hit Rule**: If the active `dim=159 @ d=130` hits a record-breaking vector with `< 2 h` remaining in the current session, **do NOT start any new pump** — only run `tools/verify_vector.py`, submit via `tools/submit_hof.py`, and back up `.mat` / candidates.
- **Plan A (`dim=162, seed=13588 @ MSD=131`, resuming from latest `Node-05` relay `.mat`)**:
  - Stage local `state/checkpoints/Node-05_dim162_seed13588.mat` to `Node-01:/opt/svp_work/relay_dim162_seed13588.mat`, then run:
    ```bash
    tmux new-session -d -s svp_campaign "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-01 --targets 162:3325:131:13588 --resume-mat /opt/svp_work/relay_dim162_seed13588.mat --start-sieve-dim 131 --direct-msd --top-repeats 1 --final-pump-boost --skip-final-down-sieve --up-lift-off --ram-limit-gb 148.0 --max-stagnant-pumps 3 --threads 12 --work-dir /opt/svp_work >> /opt/svp_work/campaign.log 2>&1'"
    ```
  - **RAM & `db_limit` Note**: Uncapped $N(131) = \lfloor 2.77 \cdot (4/3)^{131/2} \rfloor = 422,636,574 \times 366.65\text{ B} / 2^{30} = 144.30\text{ GiB}$ (mildly capped by `--ram-limit-gb 148` once fixed/OS overhead $> 3.7\text{ GiB}$ is expected; note also `determine_ec21_tier_limits` in current `remote_gpu_solver.py:488` caps `db_limit = N(130) = 366,013,959 ≈ 124.97 GiB` unless raised). For **`MSD = 132`**, uncapped $N(132) \times 366.65\text{ B} = 166.62\text{ GiB}$, so `db_limit = N(131)` (or `N(130)`) is mandatory.
- **Plan B (`dim=159, seed=111 @ MSD=131`, resuming from `Node-01_dim159_seed111_d127_relay.mat`)**:
  - Stage local `state/checkpoints/Node-01_dim159_seed111_d127_relay.mat` (`150,573 B`; do NOT use the `d=130` end-of-run `.mat`, which skipped final `down_sieve` and is nearly identical to the `d=127` basis) to `Node-01:/opt/svp_work/Node-01_dim159_seed111_d127_relay.mat`, then run:
    ```bash
    tmux new-session -d -s svp_campaign "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-01 --targets 159:3296:131:111 --resume-mat /opt/svp_work/Node-01_dim159_seed111_d127_relay.mat --start-sieve-dim 131 --direct-msd --top-repeats 1 --final-pump-boost --skip-final-down-sieve --up-lift-off --ram-limit-gb 148.0 --max-stagnant-pumps 3 --threads 12 --work-dir /opt/svp_work >> /opt/svp_work/campaign.log 2>&1'"
    ```

### 6.3 Wall-Clock Extrapolation Formulas for Plans A & B (`d=127` Up-Phase $\to$ `MSD=131`)

- Formula: $T_{\text{est}}(131) = T_{\text{up}}(127) \cdot 2^{\alpha \cdot (131 - 127)} \cdot k_{\text{boost}} \cdot k_{\text{pad}} \cdot k_{\text{t2h5}}$, with $T_{\text{up}}(127) = 1.903\text{ h}$ (`14596.8s × 6311.5 / 13446.9`), $\alpha \in \{0.20, 0.27\}$ ($2^{4\alpha} = 1.74110$ vs $2.11404$), $k_{\text{boost}} \in \{1.15, 1.25\}$ (§7.9 / §7.2b), $k_{\text{pad}} \in \{1.00, 1.08\}$ (`VECDIM` `128→160` on `n=129..131`, §5.1d), $k_{\text{t2h5}} \in \{0.91, 1.00\}$ (`multi_bucket=4` + `--up-lift-off`, §6.4/§7.3).


## 7. Bakery Session Ceiling, Continuation & "Wide-Not-Deep" Relay Plan (Step 3)

- **Current-Session Delivery Ceiling (`×1.20/dim` from measured `dt(114) = 1222s = 0.339h`)**:
  - **Node-05 (`dim=162, seed=13588`)**: Reaches `[DONE] d=124` around **`~15:10 UTC`** (before `16:43:35Z` VM wall; `d=125/126` cannot finish inside this session).
  - **Node-06 (`dim=163, seed=25553`)**: Reaches `[DONE] d=122` around **`~13:06 UTC`** (before `14:37:03Z` VM wall; `d=124` at `~15:12Z` exceeds `14:37:03Z` wall).
- **Next-Session Direct Continuation Commands (if finishing single-seed `124→126` / `122→124`)**:
  - **Node-05 (`dim=162, seed=13588`, resume `d=124` `.mat` $\to$ `--start-sieve-dim 125`)**:
    ```bash
    tmux new-session -d -s svp_campaign "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-05 --targets 162:3325:126:13588 --resume-mat /opt/svp_work/ckpt_dim162_seed13588.mat --start-sieve-dim 125 --top-repeats 1 --down-sieve-min-n-gap 12 --up-lift-off --ram-limit-gb 73.0 --max-stagnant-pumps 4 --threads 12 --work-dir /opt/svp_work >> /opt/svp_work/campaign.log 2>&1'"
    ```
  - **Node-06 (`dim=163, seed=25553`, resume `d=122` `.mat` $\to$ `--start-sieve-dim 124`)**:
    ```bash
    tmux new-session -d -s svp_campaign "bash -lc 'source /opt/svp_stack/activate.sh && export OMP_NUM_THREADS=1 && exec taskset -c 0-11 python -u /opt/svp_stack/tools/remote_gpu_solver.py --node-id Node-06 --targets 163:3333:124:25553 --resume-mat /opt/svp_work/ckpt_dim163_seed25553.mat --start-sieve-dim 124 --top-repeats 1 --down-sieve-min-n-gap 12 --up-lift-off --ram-limit-gb 73.0 --max-stagnant-pumps 4 --threads 12 --work-dir /opt/svp_work >> /opt/svp_work/campaign.log 2>&1'"
    ```
- **"Wide-Not-Deep" Next-Session Bakery Architecture (`dim = 162, 163, 166` × Top-3 Small-$p$ Seeds)**:
  1. **Seed Pre-Filter**: Per target dim (`162:3325`, `163:3333`, `166:3376`), scan `50,000` NTL-9.3.0 seeds via `/opt/svp_stack/local/bin/svp_scan_small_p` (`11` workers, `~5 min`) and take Top-3 smallest-$p$ seeds $(s_1, s_2, s_3)$.
  2. **Stage W1 — Dual-Process (§5.3 G3) to `d = 118`**:
     - `svp_a`: `taskset -c 0,1,2,6,7,8` (`--threads 6 --work-dir /opt/svp_work/a --ram-limit-gb 36.0`), baking `MSD=118` (`--top-repeats 1 --down-sieve-min-n-gap 12 --up-lift-off`).
     - `svp_b`: `taskset -c 3,4,5,9,10,11` (`--threads 6 --work-dir /opt/svp_work/b --ram-limit-gb 36.0`), baking `MSD=118` in parallel.
  3. **Stage W2 — Single-Process Sequential `d = 120 → 124`**:
     - Stop dual workers after `d=118` `[DONE]`; run single-process `taskset -c 0-11` (`--threads 12 --resume-mat <d118.mat> --start-sieve-dim 120 --targets <dim>:<rec>:124:<seed> --top-repeats 1 --down-sieve-min-n-gap 12 --up-lift-off --ram-limit-gb 73.0`) sequentially across `s_1, s_2, s_3`.
  4. **RAM Budget Proof (`83.47 GiB` Host, `75.0 GiB` 90% OOM Guard)**:
     - At `d=118`: $N(118) = 65,017,058 \times 404.3\text{ B} / 2^{30} = 24.48\text{ GiB/proc}$ (`2 procs = 48.96 GiB < 75 GiB`).
     - Even at `d=120`: $N(120) = 86,689,411 \times 404.3\text{ B} / 2^{30} = 32.64\text{ GiB/proc}$ (`2 procs = 65.28 GiB + ~3 GiB OS = 68.3 GiB < 75 GiB` OOM guard).
     - Single-process `d=124`: $N(124) = 154,114,509 \times 404.3\text{ B} / 2^{30} = 58.02\text{ GiB}$ (empirical `53.35 GiB` at `365.8 B/v`), safely `< 73.0 GiB` `--ram-limit-gb`.

## 8. Empirical `P_succ` Credibility Audit Table (Step 5 — Mandatory Reference Whenever Quoting `P`)

| Campaign / Node | `dim` (`rec`) | `seed` | Max `d` Reached | Logged `P` (`R2=1.6`) | `P` Formula Note | Empirical `best_exact_norm` (`AF`) | Outcome |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| `Node-06` blitz | `133` (`2905`) | `65444` | `113/114` | `P_msd = 1.000` | Pre-`lgamma` Stirling GH | **`2883.77`** (`0.99169`) | **HIT** (`<2904.5`; later superseded by `2852`) |
| `Node-06` blitz | `135` (`2910`) | `62852` | `115/115` | `P_msd = 0.984` | Pre-`lgamma` Stirling GH (`MSD=115`) | `2945.38` (`1.00555`) | MISS |
| `Node-05` blitz | `135` (`2910`) | `73670` | `115/115` | `P_msd = 0.182` | Exact `lgamma` GH | `2942.78` (`1.00467`) | MISS |
| `Node-05` blitz | `135` (`2910`) | `73504` | `115/115` | `P_msd = 0.182` | Exact `lgamma` GH | `2956.68` (`1.00941`) | MISS |
| `Node-05` blitz | `135` (`2910`) | `71337` | `115/115` | `P_msd = 0.182` | Exact `lgamma` GH | `2963.71` (`1.01181`) | MISS |
| `Node-06` blitz (base) | `135` (`2910`) | `60513` | `114/114` | `P_msd = 0.182` | Exact `lgamma` GH | `2956.10` (`1.00921`) | MISS |
| `Node-06` blitz (`T1+T2`) | `135` (`2910`) | `61484` | `114/114` | `P_msd = 0.182` | Exact `lgamma` GH | **`2907.49`** (`0.99261`) | **HIT** (`<2909.5`, live `#136`; 1/5 exact-GH seeds @ `0.182`, 1/6 total `dim=135` full seeds) |
| `Node-05` relay | `159` (`3296`) | `111` | `126` | `P_succ(130) = 1.0000` | Pre-`lgamma` Stirling (`fable` exact `@126 = 0.007`, `@130 = 0.141`) | `3421.28` (`1.07482`) | MISS (relay basis) |
| `Node-01` pre-switch | `159` (`3296`) | `111` | `127` | `P_succ(130) = 1.0000` | Pre-`lgamma` Stirling | `3361.62` (`1.05608`) | MISS (`d=127` relay saved) |
| `Node-01` direct-MSD | `159` (`3296`) | `111` | `130` | `P(130)=1.0000` (`R2=4/3: 0.0336`) | Exact `lgamma` GH (`dt=16722.6s, RSS=126.35GiB, b=370.65B/v, gamma=0.71343`) | `3334.63` (`1.04760`) | MISS (`+39.1` above `3295.5`; needs `MSD=131/132` in next 24h session) |
| `Node-01` deep | `161` (`3344`) | `255` | `126` | `P_succ(130) = 1.0000` | Pre-`lgamma` Stirling (`fable` exact `@130 = 0.040`, `@134 = 0.659`; HoF now `3304`) | `3502.70` (`1.09488`) | MISS (paused at `d=126`) |
| `Node-01` R4-dh28 (`40GB`) | `159` (`3296`) | `111` | `127` (`f=32`) | `p_succ_msd_r43 = 0.006875` | Exact `lgamma` GH, `R2=4/3` (`dt=6465.7s, RSS=61.82GiB, b=372.29B/v, gamma=0.68729, db_limit=N(125)=75% N(127)`) | `3361.6242` (`1.05608`) | MISS (auto-chained `4s` later to `MSD=128, f=31, dh_dim=28`) |
| `Node-01` AutoChain-A (`40GB`) | `159` (`3296`) | `111` | `128` (`f=31`) | `p_succ_msd_r43 = 0.010730` | Exact `lgamma` GH, `R2=4/3` (`dt=7961.7s, RSS=61.73GiB, b=371.73B/v, gamma=0.69523, db_limit=N(125)=65% N(128)`) | `3361.6242` (`1.05608`) | MISS (auto-chained immediately at `19:25:12Z` to `dim=163` `Pos #42`) |
