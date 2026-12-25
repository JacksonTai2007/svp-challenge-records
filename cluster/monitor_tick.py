#!/usr/bin/env python3
"""
Periodic monitor & auto-dispatch tick for Node-01, Node-05, Node-06.

Per tick:
  1. Concurrently checks SSH liveness, nvidia-smi VRAM/power/util/temp, RAM,
     tmux sessions, active solver/scout processes, stack readiness, and latest
     shortest norm from /opt/svp_work/live_status.json (+ solver.log fallback).
  2. Syncs priority_seeds.json from Node-06 -> local -> Node-01 & Node-05.
  3. Appends human-readable status lines to state/monitor.log and compact JSON
     telemetry to state/experiments.jsonl.
  4. If any node reports a candidate record-breaking vector, calls
     mission_daemon.audit_and_package_win() (re-syncs leaderboard, fetches
     official basis, runs read-only tools/verify_vector.py, archives WIN_*.txt).
  5. If a node's GPU is idle, its stack is ready, no solver/build is running,
     and priority_seeds.json has seeds for its unconquered target dimensions,
     launches remote_gpu_solver.py in detached tmux session `svp_solver`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "cluster"))
import bootstrap_colab_node as bcn
import mission_daemon as md

STATE_DIR = ROOT_DIR / "state"
CLUSTER_DIR = ROOT_DIR / "cluster"
MONITOR_LOG = STATE_DIR / "monitor.log"
EXPERIMENTS_JSONL = STATE_DIR / "experiments.jsonl"
PRIORITY_SEEDS_JSON = STATE_DIR / "priority_seeds.json"
LEADERBOARD_JSON = STATE_DIR / "leaderboard_targets.json"
HOF_READY_DIR = STATE_DIR / "hall_of_fame_ready"
# Grace window so a brief GPU dip between two sieving rounds / seed rotations never triggers double-dispatch.
RECENT_ACTIVITY_GRACE_SEC = 180.0
LOCAL_LOCK_PATTERNS = ("mission_daemon*.lock", "dispatch*.lock", "cluster*.lock")

NODES = ("Node-01", "Node-05", "Node-06")

# Target ordering follows state/MEMORY.md; record_norm is loaded live from leaderboard_targets.json.
NODE_TARGET_DIMS: Dict[str, List[int]] = {
    "Node-01": [161, 159, 162, 157],
    "Node-05": [153, 151, 156],
    "Node-06": [145, 150],
}

NORM_LOG_RE = re.compile(
    r"(?:norm=([0-9]+(?:\.[0-9]+)?)|best=([0-9]+(?:\.[0-9]+)?))"
)
WIN_FILE_RE = re.compile(r"WIN_dim(\d+)_seed(\d+)_norm(\d+)_node")

REMOTE_PROBE_CMD = r"""
echo "===BOOT==="
cat /opt/svp_node/boot_utc.txt 2>/dev/null || echo ""
echo "===GPU==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo ""
echo "===MEM==="
awk '/MemTotal/ {t=$2} /MemAvailable/ {a=$2} END {printf "%.2f %.2f\n", (t-a)/1048576.0, t/1048576.0}' /proc/meminfo
echo "===STACK==="
if [ -f /opt/svp_stack/activate.sh ] && [ -f /opt/svp_stack/tools/remote_gpu_solver.py ] && [ -x /opt/svp_stack/local/bin/svp_gen_ntl930 ]; then
    echo "READY"
else
    echo "MISSING"
fi
echo "===TMUX==="
tmux ls 2>/dev/null || echo "NO_TMUX"
echo "===PROCS==="
ps -eo pid,comm,args | awk '$2 ~ /^(python|python3|bash|sh|pigz|nvcc|g\+\+|cc1plus|make|ninja|cmake|svp_gen_ntl930)$/ {print}' | grep -E 'python|pigz|nvcc|g\+\+|cc1plus|make|ninja|cmake|svp_gen|run_campaign|svp_solver' | grep -v 'grep' | head -n 40
echo "===LOCKS==="
for lf in /opt/svp_work/*.lock /opt/svp_work/.*.lock /tmp/svp_*.lock; do
    [ -e "$lf" ] || continue
    if [ "$lf" = "/opt/svp_work/svp_solver.lock" ]; then
        lpid=$(head -n 1 "$lf" 2>/dev/null | tr -d '[:space:]')
        if [ -n "$lpid" ] && kill -0 "$lpid" 2>/dev/null; then
            echo "ALIVE:$lf:$lpid"
        else
            echo "STALE:$lf:${lpid:-empty}"
        fi
    else
        echo "EXT:$lf"
    fi
done
echo "===SOLVED_FLAGS==="
ls -1 /opt/svp_work/SOLVED_DIM_*.flag 2>/dev/null || true
echo "===LIVE_STATUS==="
for sf in $(ls -1t /opt/svp_work/live_status.json /opt/svp_work/*/live_status.json 2>/dev/null); do
    [ -f "$sf" ] || continue
    echo "---STATUS_FILE:$(stat -c '%Y' "$sf" 2>/dev/null || echo 0):$sf---"
    cat "$sf" 2>/dev/null || true
    echo ""
done
echo "===SOLVER_LOG_TAIL==="
NEWEST_SLOG=$(ls -1t /opt/svp_work/solver.log /opt/svp_work/*/solver.log 2>/dev/null | head -n 1)
[ -n "$NEWEST_SLOG" ] && tail -n 20 "$NEWEST_SLOG" 2>/dev/null || true
echo "===CAMPAIGN_LOG_TAIL==="
NEWEST_CLOG=$(ls -1t /opt/svp_work/campaign.log /opt/svp_work/*/campaign.log 2>/dev/null | head -n 1)
[ -n "$NEWEST_CLOG" ] && tail -n 10 "$NEWEST_CLOG" 2>/dev/null || true
echo "===SCOUT_LOG_TAIL==="
tail -n 5 /opt/svp_work/scout.log 2>/dev/null || true
echo "===WINS==="
cat /opt/svp_work/candidates_breaking_record.jsonl /opt/svp_work/*/candidates_breaking_record.jsonl 2>/dev/null || true
"""


def parse_multi_live_status(raw: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if not raw or not raw.strip():
        return {}, []
    if "---STATUS_FILE:" not in raw:
        try:
            obj = json.loads(raw)
            return (obj, [obj]) if isinstance(obj, dict) and obj else ({}, [])
        except Exception:
            return {}, []
    paired: List[Tuple[int, Dict[str, Any]]] = []
    for chunk in raw.split("---STATUS_FILE:")[1:]:
        nl = chunk.find("\n")
        if nl < 0:
            continue
        hdr = chunk[:nl].strip().rstrip("-")
        mtime_ep = 0
        if ":" in hdr:
            first_tok = hdr.split(":", 1)[0]
            if first_tok.isdigit():
                mtime_ep = int(first_tok)
        body = chunk[nl + 1 :].strip()
        if not body:
            continue
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and obj:
                paired.append((mtime_ep, obj))
        except Exception:
            pass
    if not paired:
        return {}, []
    paired.sort(key=lambda t: (t[0], str(t[1].get("updated_at_utc") or "")), reverse=True)
    items = [t[1] for t in paired]
    return items[0], items


def parse_sections(text: str) -> Dict[str, str]:
    sections: Dict[str, str] = {}
    cur_key: Optional[str] = None
    buf: List[str] = []
    for line in text.splitlines():
        if line.startswith("===") and line.endswith("==="):
            if cur_key is not None:
                sections[cur_key] = "\n".join(buf).strip()
            cur_key = line.strip("=")
            buf = []
        else:
            buf.append(line)
    if cur_key is not None:
        sections[cur_key] = "\n".join(buf).strip()
    return sections


def _safe_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val)
    except Exception:
        return default


def poll_node(node_id: str) -> Tuple[str, Dict[str, Any]]:
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    try:
        rc, out, err = bcn.run_ssh_command(node_id, REMOTE_PROBE_CMD, timeout=35)
        if rc != 0:
            return node_id, {
                "timestamp_utc": now_utc,
                "node_id": node_id,
                "online": False,
                "error": (err or out).strip().splitlines()[-1] if (err or out).strip() else f"rc={rc}",
            }

        sec = parse_sections(out)
        gpu_raw = sec.get("GPU", "")
        gp = [p.strip() for p in gpu_raw.split(",")] if gpu_raw else []
        gpu_name = gp[0] if len(gp) >= 1 else ""
        gpu_util = _safe_float(gp[1]) if len(gp) >= 2 else 0.0
        vram_used = _safe_float(gp[2]) if len(gp) >= 3 else 0.0
        vram_total = _safe_float(gp[3]) if len(gp) >= 4 else 0.0
        pwr_draw = _safe_float(gp[4]) if len(gp) >= 5 else 0.0
        pwr_limit = _safe_float(gp[5]) if len(gp) >= 6 else 0.0
        gpu_temp = _safe_float(gp[6]) if len(gp) >= 7 else 0.0

        mem_parts = sec.get("MEM", "0 0").split()
        ram_used_gb = _safe_float(mem_parts[0]) if len(mem_parts) >= 1 else 0.0
        ram_total_gb = _safe_float(mem_parts[1]) if len(mem_parts) >= 2 else 0.0

        live_status, sub_solvers = parse_multi_live_status(sec.get("LIVE_STATUS") or "")

        wins_list: List[Dict[str, Any]] = []
        for wline in sec.get("WINS", "").splitlines():
            wline = wline.strip()
            if wline:
                try:
                    wins_list.append(json.loads(wline))
                except Exception:
                    pass

        solved_dims: Set[int] = set()
        for line in sec.get("SOLVED_FLAGS", "").splitlines():
            m = re.search(r"SOLVED_DIM_(\d+)\.flag", line)
            if m:
                solved_dims.add(int(m.group(1)))

        boot_str = sec.get("BOOT", "").strip()
        uptime_hours = 0.0
        if boot_str:
            try:
                boot_dt = dt.datetime.fromisoformat(boot_str.replace("Z", "+00:00"))
                uptime_hours = round(
                    (dt.datetime.now(dt.timezone.utc) - boot_dt).total_seconds() / 3600.0, 2
                )
            except Exception:
                pass

        procs = sec.get("PROCS", "")
        locks_raw = [ln.strip() for ln in sec.get("LOCKS", "").splitlines() if ln.strip()]
        active_locks = [ln for ln in locks_raw if not ln.startswith("STALE:")]
        tmux_txt = sec.get("TMUX", "")
        solver_log_tail = sec.get("SOLVER_LOG_TAIL", "")
        campaign_log_tail = sec.get("CAMPAIGN_LOG_TAIL", "")
        scout_log_tail = sec.get("SCOUT_LOG_TAIL", "")

        solver_running = ("remote_gpu_solver.py" in procs) or ("remote_fast_blitz.py" in procs) or bool(
            re.search(r"^(svp_solver|svp_a|svp_b):", tmux_txt, re.MULTILINE)
        )
        campaign_running = ("run_campaign.sh" in procs) or bool(
            re.search(r"^(svp_campaign|svp_a|svp_b):", tmux_txt, re.MULTILINE)
        )
        remote_daemon_running = "mission_daemon.py" in procs
        scout_running = ("remote_seed_scout.py" in procs) or bool(
            re.search(r"^svp_scout:", tmux_txt, re.MULTILINE)
        )
        packing_running = ("pigz" in procs) or ("colab_sm80_cuda13_bundle" in procs)
        build_running = any(tok in procs for tok in ("nvcc", "cc1plus", "g++", "make", "ninja", "cmake"))

        # Check live_status.json freshness to avoid firing between two consecutive sieve rounds.
        status_age_sec: Optional[float] = None
        upd_str = live_status.get("updated_at_utc")
        if isinstance(upd_str, str) and upd_str.strip():
            try:
                upd_dt = dt.datetime.fromisoformat(upd_str.replace("Z", "+00:00"))
                status_age_sec = round(
                    (dt.datetime.now(dt.timezone.utc) - upd_dt).total_seconds(), 1
                )
            except Exception:
                pass

        log_best_norm: Optional[str] = None
        for line in reversed((solver_log_tail + "\n" + campaign_log_tail).splitlines()):
            m = NORM_LOG_RE.search(line)
            if m:
                log_best_norm = m.group(1) or m.group(2)
                break
        scout_display = scout_log_tail.splitlines()[-1].strip() if scout_log_tail.strip() else (
            campaign_log_tail.splitlines()[-1].strip() if campaign_log_tail.strip() else ""
        )

        return node_id, {
            "timestamp_utc": now_utc,
            "node_id": node_id,
            "online": True,
            "uptime_hours": uptime_hours,
            "gpu_name": gpu_name,
            "gpu_util_pct": gpu_util,
            "vram_used_mib": vram_used,
            "vram_total_mib": vram_total,
            "gpu_power_w": pwr_draw,
            "gpu_power_limit_w": pwr_limit,
            "gpu_temp_c": gpu_temp,
            "ram_used_gb": ram_used_gb,
            "ram_total_gb": ram_total_gb,
            "ram_pct": round(100.0 * ram_used_gb / ram_total_gb, 1) if ram_total_gb > 0 else 0.0,
            "stack_ready": sec.get("STACK", "") == "READY",
            "tmux_sessions": tmux_txt,
            "solver_running": solver_running,
            "campaign_running": campaign_running,
            "remote_daemon_running": remote_daemon_running,
            "active_locks": active_locks,
            "status_age_sec": status_age_sec,
            "scout_running": scout_running,
            "packing_running": packing_running,
            "build_running": build_running,
            "solved_dims_remote": sorted(solved_dims),
            "solver": live_status,
            "sub_solvers": sub_solvers,
            "solver_log_best_norm": log_best_norm,
            "scout_last_line": scout_display,
            "candidate_wins": wins_list,
        }
    except subprocess.TimeoutExpired as exc:
        return node_id, {
            "timestamp_utc": now_utc,
            "node_id": node_id,
            "online": False,
            "error": f"ssh_timeout_{int(exc.timeout)}s",
        }
    except Exception as exc:
        return node_id, {"timestamp_utc": now_utc, "node_id": node_id, "online": False, "error": str(exc)[:160]}


def load_verified_dims_fast() -> Set[int]:
    dims: Set[int] = set()
    if HOF_READY_DIR.exists():
        for wf in HOF_READY_DIR.glob("WIN_dim*_seed*_norm*_node*.txt"):
            m = WIN_FILE_RE.match(wf.name)
            if m:
                dims.add(int(m.group(1)))
    return dims


def load_leaderboard_dims() -> Dict[str, Any]:
    if not LEADERBOARD_JSON.exists():
        return {}
    try:
        return json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8")).get("dimensions", {})
    except Exception:
        return {}


def load_priority_seeds() -> Dict[str, List[Dict[str, Any]]]:
    if not PRIORITY_SEEDS_JSON.exists():
        return {}
    try:
        return json.loads(PRIORITY_SEEDS_JSON.read_text(encoding="utf-8")).get("seeds_by_dim", {})
    except Exception:
        return {}


def suggested_max_sieve(dim: int, vram_total_mib: float, ram_total_gb: float) -> int:
    if vram_total_mib >= 70000 and ram_total_gb >= 150:
        return min(dim - 14, 136 if dim >= 160 else 134)
    return min(dim - 14, 128 if dim >= 150 else 124)


def detect_local_daemon_guard() -> Optional[str]:
    """Return reason string if a local mission_daemon.py process or dispatch lock file is active."""
    for base in (STATE_DIR, CLUSTER_DIR):
        if base.exists():
            for pat in LOCAL_LOCK_PATTERNS:
                hits = sorted(p.name for p in base.glob(pat))
                if hits:
                    return f"LOCAL_LOCK({','.join(hits)})"
    ps_cmd = (
        "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" "
        "| Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode == 0 and res.stdout.strip():
            raw = json.loads(res.stdout)
            rows = raw if isinstance(raw, list) else [raw]
            for row in rows:
                cmdline = str(row.get("CommandLine") or "")
                if "mission_daemon.py" in cmdline:
                    return f"LOCAL_DAEMON(pid={row.get('ProcessId')})"
    except Exception as exc:
        # Fail closed on inspection error? Log warning only if strictly needed; here we defer safely.
        return f"LOCAL_GUARD_ERR({str(exc)[:40]})"
    return None


def try_autolaunch(
    node_id: str,
    info: Dict[str, Any],
    seeds_by_dim: Dict[str, List[Dict[str, Any]]],
    lb_dims: Dict[str, Any],
    verified_dims: Set[int],
    local_daemon_guard: Optional[str],
    cluster_build_active: bool = False,
) -> str:
    if info["solver_running"]:
        return "SOLVER_ACTIVE"
    if info.get("campaign_running"):
        return "DEFER_CAMPAIGN_ACTIVE"
    if info.get("remote_daemon_running"):
        return "DEFER_REMOTE_DAEMON"
    if local_daemon_guard:
        return f"DEFER_{local_daemon_guard}"
    if info.get("active_locks"):
        return f"DEFER_LOCK({','.join(info['active_locks'])})"
    if info["build_running"] or info["packing_running"]:
        return "BUILD_OR_PACK_ACTIVE"
    if cluster_build_active:
        return "DEFER_CLUSTER_BUILD_ACTIVE"
    age = info.get("status_age_sec")
    if age is not None and 0 <= age < RECENT_ACTIVITY_GRACE_SEC:
        return f"DEFER_RECENT_TICK({age:.0f}s<{RECENT_ACTIVITY_GRACE_SEC:.0f}s)"
    if info["gpu_util_pct"] >= 5.0 or info["vram_used_mib"] >= 500.0:
        return f"GPU_BUSY({info['gpu_util_pct']:.0f}%/{info['vram_used_mib']:.0f}MiB)"
    if not info["stack_ready"]:
        return "IDLE_WAIT_STACK"

    remote_solved = set(info.get("solved_dims_remote", []))
    target_specs: List[str] = []
    for dim in NODE_TARGET_DIMS.get(node_id, []):
        if dim in verified_dims or dim in remote_solved:
            continue
        dim_key = str(dim)
        if not seeds_by_dim.get(dim_key):
            continue
        rec_entry = lb_dims.get(dim_key)
        if not rec_entry or "record_norm" not in rec_entry:
            continue
        rec_norm = int(rec_entry["record_norm"])
        ms = suggested_max_sieve(dim, info["vram_total_mib"], info["ram_total_gb"])
        target_specs.append(f"{dim}:{rec_norm}:{ms}")

    if not target_specs:
        return "IDLE_WAIT_SCOUT_BUSY" if info["scout_running"] else "IDLE_WAIT_SEEDS"

    is_heavy = info["ram_total_gb"] >= 150.0
    if info["scout_running"]:
        # Node-06 scout uses 10 workers; cap solver to 2 threads (<=12 total) and conservative RAM.
        threads = 2
        ram_limit = 55.0
    else:
        threads = 11
        ram_limit = 145.0 if is_heavy else 73.0

    # Ensure target node has latest local priority_seeds.json via stdin (avoids Windows CreateProcess 32KB cmdline cap).
    if PRIORITY_SEEDS_JSON.exists():
        payload_bytes = PRIORITY_SEEDS_JSON.read_bytes()
        ssh_cmd = [
            "ssh",
            "-F",
            str(CLUSTER_DIR / "ssh_config"),
            "-T",
            node_id,
            "mkdir -p /opt/svp_work && cat >/opt/svp_work/priority_seeds.json.tmp && mv /opt/svp_work/priority_seeds.json.tmp /opt/svp_work/priority_seeds.json",
        ]
        try:
            subprocess.run(ssh_cmd, input=payload_bytes, capture_output=True, timeout=30, check=True)
        except Exception as exc:
            return f"PUSH_SEEDS_ERR({type(exc).__name__})"

    targets_arg = ",".join(target_specs)
    # Two-step launch so the race-check shell cmdline never contains the literal solver/campaign filenames.
    check_cmd = (
        "if tmux has-session -t svp_solver 2>/dev/null || tmux has-session -t svp_campaign 2>/dev/null || "
        "ps -eo comm,args | awk '$1 ~ /^(python|python3)$/ && $0 ~ /remote_gpu_solver[.]py/ {f=1} "
        "$1 ~ /^(bash|sh)$/ && $0 ~ /\\/opt\\/svp_work\\/run_campaign[.]sh/ {f=1} END {exit !f}'; then "
        "  echo 'RACE_ABORT_RUNNING'; exit 42; "
        "fi; "
        "if [ -e /opt/svp_work/svp_solver.lock ]; then "
        "  lpid=$(head -n 1 /opt/svp_work/svp_solver.lock 2>/dev/null | tr -d '[:space:]'); "
        "  if [ -n \"$lpid\" ] && kill -0 \"$lpid\" 2>/dev/null; then echo 'RACE_ABORT_LOCK'; exit 43; fi; "
        "  rm -f /opt/svp_work/svp_solver.lock; "
        "fi"
    )
    crc, cout, cerr = bcn.run_ssh_command(node_id, check_cmd, timeout=20)
    if crc in (42, 43):
        return f"DEFER_RACE({cout.strip()})"
    if crc != 0:
        return f"LAUNCH_ERR(check_rc={crc}:{cerr.strip()[:60]})"

    launch_cmd = (
        "mkdir -p /opt/svp_work && "
        "cat >/opt/svp_work/run_solver_guarded.sh <<'LEOF'\n"
        "#!/usr/bin/env bash\n"
        "set -o noclobber\n"
        "echo $$ > /opt/svp_work/svp_solver.lock || exit 0\n"
        "trap 'rm -f /opt/svp_work/svp_solver.lock' EXIT\n"
        "source /opt/svp_stack/activate.sh\n"
        "for f in $(cat /opt/svp_stack/g6k-gpu/.build_cpu_flags 2>/dev/null); do\n"
        "  if ! grep -qw \"$f\" /proc/cpuinfo; then\n"
        "    echo \"[CPU_GUARD] host lacks $f -> rebuilding libG6K.so in place\"\n"
        "    ( cd /opt/svp_stack/g6k-gpu && make -C kernel clean >/dev/null 2>&1; ./rebuild.sh -f -y -j 12 -m 144 --gpuvecnum 65536 ) || exit 97\n"
        "    grep -m1 -oE 'avx512[a-z_0-9]*|avx2|fma|bmi2' /proc/cpuinfo | sort -u > /opt/svp_stack/g6k-gpu/.build_cpu_flags\n"
        "    break\n"
        "  fi\n"
        "done\n"
        "cd /opt/svp_stack/g6k-gpu\n"
        f"python /opt/svp_stack/tools/remote_gpu_solver.py "
        f"--node-id {node_id} --targets {targets_arg} --ram-limit-gb {ram_limit:.1f} "
        f"--threads {threads} --work-dir /opt/svp_work "
        f"--priority-json /opt/svp_work/priority_seeds.json "
        f"--max-stagnant-pumps 3 >> /opt/svp_work/solver.log 2>&1\n"
        "LEOF\n"
        "chmod +x /opt/svp_work/run_solver_guarded.sh && "
        "tmux new-session -d -s svp_solver '/opt/svp_work/run_solver_guarded.sh'"
    )
    rc, out, err = bcn.run_ssh_command(node_id, launch_cmd, timeout=30)
    if rc == 0:
        return f"AUTO_LAUNCHED({targets_arg},thr={threads},ram={ram_limit:.0f}G)"
    if rc in (42, 43):
        return f"DEFER_RACE({out.strip()})"
    return f"LAUNCH_ERR(rc={rc}:{err.strip()[:80]})"


def pull_merge_priority_seeds(online_nodes: List[str]) -> str:
    """Read-only pull & merge of priority_seeds.json from online nodes into local state (never clobbers running scouts)."""
    if not online_nodes:
        return " | seed_sync=skip_all_offline"
    if PRIORITY_SEEDS_JSON.exists():
        try:
            local_db = json.loads(PRIORITY_SEEDS_JSON.read_text(encoding="utf-8"))
        except Exception:
            local_db = {"seeds_by_dim": {}}
    else:
        local_db = {"seeds_by_dim": {}}
    merged_by_dim = local_db.get("seeds_by_dim", {})
    changed = False
    for nid in online_nodes:
        try:
            rc, out, _ = bcn.run_ssh_command(
                nid, "cat /opt/svp_work/priority_seeds.json 2>/dev/null || echo '{}'", timeout=20
            )
            if rc != 0 or not out.strip():
                continue
            remote_db = json.loads(out)
            for dim_k, items in (remote_db.get("seeds_by_dim") or {}).items():
                if not items:
                    continue
                by_seed = {int(x["seed"]): x for x in merged_by_dim.get(dim_k, [])}
                before_n = len(by_seed)
                for it in items:
                    s_id = int(it["seed"])
                    if s_id not in by_seed or it.get("prophet_score", -1e9) > by_seed[s_id].get("prophet_score", -1e9):
                        by_seed[s_id] = it
                        changed = True
                merged_by_dim[dim_k] = sorted(
                    by_seed.values(), key=lambda x: (-x["prophet_score"], x["pre_bkz_min_norm"])
                )[:30]
                if len(merged_by_dim[dim_k]) != before_n:
                    changed = True
        except Exception:
            continue
    if changed:
        local_db["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        local_db["seeds_by_dim"] = merged_by_dim
        PRIORITY_SEEDS_JSON.write_text(json.dumps(local_db, indent=2), encoding="utf-8")
        return " | seed_sync=merged"
    return ""


def run_tick(no_launch: bool = False) -> int:
    results: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(poll_node, nid) for nid in NODES]
        for fut in concurrent.futures.as_completed(futs):
            nid, data = fut.result()
            results[nid] = data

    online_nodes = [nid for nid in NODES if results.get(nid, {}).get("online")]
    sync_note = pull_merge_priority_seeds(online_nodes)

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    lb_dims = load_leaderboard_dims()
    md.push_live_records(online_nodes)
    md.retry_pending_candidates()
    seeds_by_dim = load_priority_seeds()
    verified_dims = load_verified_dims_fast()
    local_daemon_guard = detect_local_daemon_guard()
    cluster_build_active = any(
        results.get(n, {}).get("build_running") or results.get(n, {}).get("packing_running")
        for n in NODES
    )

    local_ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    guard_tag = local_daemon_guard or "clear"
    log_lines: List[str] = [f"=== MONITOR TICK @ {local_ts} | daemon_guard={guard_tag}{sync_note} ==="]

    with open(EXPERIMENTS_JSONL, "a", encoding="utf-8") as efh:
        for nid in NODES:
            info = results[nid]
            compact = json.loads(json.dumps(info))
            compact.pop("candidate_wins", None)
            compact.pop("sub_solvers", None)
            if isinstance(compact.get("solver"), dict):
                compact["solver"].pop("best_vector_str", None)
            efh.write(json.dumps(compact, ensure_ascii=False) + "\n")

            if not info.get("online"):
                log_lines.append(f"[{nid}] SSH=OFFLINE | err={info.get('error', 'unknown')}")
                continue

            sol = info.get("solver") or {}
            best_norm = sol.get("best_exact_norm")
            if best_norm is None:
                best_norm = info.get("solver_log_best_norm") or "-"

            # Check for any candidate record-breaking vectors across root + all subdirs (/opt/svp_work/*/).
            candidates: List[Dict[str, Any]] = list(info.get("candidate_wins") or [])
            for sub_sol in (info.get("sub_solvers") or [sol]):
                if not isinstance(sub_sol, dict) or not sub_sol.get("best_vector_str"):
                    continue
                sol_dim = sub_sol.get("dim")
                sol_sq = sub_sol.get("best_sq_norm")
                rec_entry = lb_dims.get(str(sol_dim)) if sol_dim is not None else None
                beats_lb = False
                if sol_sq is not None and rec_entry and "record_norm" in rec_entry:
                    rec_n = int(rec_entry["record_norm"])
                    beats_lb = (4 * int(sol_sq)) < ((2 * rec_n - 1) ** 2)
                if sub_sol.get("record_broken") or beats_lb:
                    if not any(
                        c.get("dim") == sub_sol.get("dim")
                        and c.get("seed") == sub_sol.get("seed")
                        and c.get("best_sq_norm") == sub_sol.get("best_sq_norm")
                        for c in candidates
                    ):
                        candidates.append(sub_sol)

            audit_notes: List[str] = []
            for cand in candidates:
                if not cand.get("best_vector_str"):
                    continue
                try:
                    md.persist_candidate_raw(nid, cand)
                    win_path = md.audit_and_package_win(nid, cand, info.get("gpu_name", ""))
                    if win_path:
                        verified_dims.add(int(cand["dim"]))
                        audit_notes.append(f"VERIFY_PASS({win_path.name})")
                    else:
                        audit_notes.append(f"VERIFY_FAIL(dim={cand.get('dim')},seed={cand.get('seed')})")
                except Exception as exc:
                    audit_notes.append(f"VERIFY_ERR(dim={cand.get('dim')}:{exc})")

            # 22h proactive checkpoint backup (no-op below 21.5h).
            md.backup_checkpoint_if_needed(nid, info, force=False)

            ram_limit_warn = 150.0 if info["ram_total_gb"] >= 150.0 else 75.0
            flags: List[str] = []
            if info["ram_used_gb"] > ram_limit_warn:
                flags.append(f"OOM_WARN({info['ram_used_gb']:.1f}>{ram_limit_warn:.0f}GB)")
            if info["uptime_hours"] >= 21.5:
                flags.append(f"UPTIME_WARN({info['uptime_hours']:.1f}h)")
            if info["scout_running"]:
                flags.append("SCOUT_ACTIVE")
            if audit_notes:
                flags.extend(audit_notes)

            action = "NO_LAUNCH" if no_launch else try_autolaunch(
                nid, info, seeds_by_dim, lb_dims, verified_dims, local_daemon_guard, cluster_build_active
            )
            flag_str = (" | flags=" + ",".join(flags)) if flags else ""
            scout_str = f" | scout='{info['scout_last_line']}'" if info.get("scout_last_line") else ""
            log_lines.append(
                f"[{nid}] SSH=ONLINE | {info['gpu_name']} util={info['gpu_util_pct']:.0f}% "
                f"vram={info['vram_used_mib']:.0f}/{info['vram_total_mib']:.0f}MiB "
                f"pwr={info['gpu_power_w']:.1f}/{info['gpu_power_limit_w']:.0f}W "
                f"temp={info['gpu_temp_c']:.0f}C | ram={info['ram_used_gb']:.1f}/{info['ram_total_gb']:.1f}GB "
                f"({info['ram_pct']:.1f}%) | up={info['uptime_hours']:.2f}h | "
                f"stack={'READY' if info['stack_ready'] else 'MISSING'} | "
                f"dim={sol.get('dim','-')} seed={sol.get('seed','-')} sieve={sol.get('current_sieve_dim','-')} "
                f"best_norm={best_norm} (rec={sol.get('record_norm','-')}, AF={sol.get('best_approx_factor','-')}) | "
                f"action={action}{flag_str}{scout_str}"
            )

    seeded_summary = {k: len(v) for k, v in sorted(seeds_by_dim.items()) if v}
    log_lines.append(
        f"[SUMMARY] verified_dims={len(verified_dims)}/2 {sorted(verified_dims)} | "
        f"priority_seeds_counts={seeded_summary}"
    )

    block = "\n".join(log_lines) + "\n"
    with open(MONITOR_LOG, "a", encoding="utf-8", newline="\n") as mfh:
        mfh.write(block)
    sys.stdout.write(block)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Single monitor & auto-dispatch tick.")
    parser.add_argument("--no-launch", action="store_true", help="Observe only without launching solvers.")
    args = parser.parse_args()
    return run_tick(no_launch=args.no_launch)


if __name__ == "__main__":
    sys.exit(main())
