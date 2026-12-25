#!/usr/bin/env python3
"""
Phase 5 & Phase 6 Non-Blocking Cluster Monitor, Seed Sync, OOM/22h Guardian,
and Immutable Record Verification & Submission Packager (cluster/mission_daemon.py).

Responsibilities per poll cycle:
  1. Concurrently query Node-01, Node-05, Node-06 for:
       - nvidia-smi GPU utilization & VRAM MiB
       - /proc/meminfo System RAM GB (90% OOM guard monitoring)
       - Colab boot_utc age (22h proactive .mat checkpoint pull to state/checkpoints/)
       - /opt/svp_work/live_status.json (current dim, seed, sieve_dim, best_norm, AF)
       - /opt/svp_work/candidates_breaking_record.jsonl
  2. Append structured telemetry line for each node to state/experiments.jsonl.
  3. Pull /opt/svp_work/priority_seeds.json from Node-06 -> state/priority_seeds.json
     and push merged Top-1% Lucky Seeds to Node-01 and Node-05.
  4. When any node reports `record_broken == true` (or candidate squared norm beats record - 0.5):
       - Fetch official ground-truth basis directly via tools/fetch_lattice.py (generator.php)
       - Re-sync live leaderboard via tools/sync_leaderboard.py to ensure record wasn't just beaten
       - Invoke read-only auditor `python tools/verify_vector.py --basis ... --vec ... --dim ... --record ...`
       - ONLY if exit code == 0: generate official submission archive:
           state/hall_of_fame_ready/WIN_dim{n}_seed{s}_norm{norm}_node{id}.txt
  5. Report count of unique conquered dimensions in state/hall_of_fame_ready/ (terminal condition >= 2).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "cluster"))
import bootstrap_colab_node as bcn

STATE_DIR = ROOT_DIR / "state"
EXPERIMENTS_JSONL = STATE_DIR / "experiments.jsonl"
PRIORITY_SEEDS_JSON = STATE_DIR / "priority_seeds.json"
LEADERBOARD_JSON = STATE_DIR / "leaderboard_targets.json"
CHECKPOINTS_DIR = STATE_DIR / "checkpoints"
HOF_READY_DIR = STATE_DIR / "hall_of_fame_ready"
CANDIDATES_DIR = STATE_DIR / "candidates"
VERIFIED_CACHE = STATE_DIR / ".verified_cache.json"
LATEST_STATUS_JSON = STATE_DIR / "daemon_latest.json"
DAEMON_LOG_PATH = STATE_DIR / "daemon.log"

_REMOTE_CKPT_MTIMES: Dict[str, str] = {}
_REJECTED_CAND_KEYS: Set[Tuple[int, int, Any]] = set()

VERIFY_SCRIPT = ROOT_DIR / "tools" / "verify_vector.py"
FETCH_SCRIPT = ROOT_DIR / "tools" / "fetch_lattice.py"
SYNC_SCRIPT = ROOT_DIR / "tools" / "sync_leaderboard.py"
SUBMIT_SCRIPT = ROOT_DIR / "tools" / "submit_hof.py"


def poll_node_telemetry(node_id: str) -> Tuple[str, Dict[str, Any]]:
    remote_cmd = r"""
echo "===BOOT==="
cat /opt/svp_node/boot_utc.txt 2>/dev/null || echo ""
echo "===GPU==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo ""
echo "===MEM==="
awk '/MemTotal/ {t=$2} /MemAvailable/ {a=$2} END {printf "%.2f %.2f\n", (t-a)/1048576.0, t/1048576.0}' /proc/meminfo
echo "===TMUX==="
tmux ls 2>/dev/null || echo "NO_TMUX"
echo "===LIVE_STATUS==="
for sf in $(ls -1t /opt/svp_work/live_status.json /opt/svp_work/*/live_status.json 2>/dev/null); do
    [ -f "$sf" ] || continue
    echo "---STATUS_FILE:$(stat -c '%Y' "$sf" 2>/dev/null || echo 0):$sf---"
    cat "$sf" 2>/dev/null || true
    echo ""
done
echo "===CAMPAIGN_TAIL==="
NEWEST_CLOG=$(ls -1t /opt/svp_work/campaign.log /opt/svp_work/*/campaign.log 2>/dev/null | head -n 1)
if [ -n "$NEWEST_CLOG" ]; then
    grep -h -aE '\[START|\[PUMP|\[DONE|\[RACE|\[STAGE|RECORD' "$NEWEST_CLOG" 2>/dev/null | tail -n 4 || tail -n 3 "$NEWEST_CLOG" 2>/dev/null || true
fi
echo ""
echo "===RACE==="
cat /opt/svp_work/race_results.json 2>/dev/null || echo "{}"
echo ""
echo "===CKPT_MTIMES==="
stat -c '%Y %s %n' /opt/svp_work/*.mat /opt/svp_work/*/*.mat 2>/dev/null || true
echo ""
"""
    now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    try:
        rc, out, err = -1, "", ""
        # fable 2026-12-23: the WINS (candidates) section is fetched in a separate ssh call. With LIVE_STATUS and WINS in one
        # probe the ssh channel to Node-06 stalled after ~5.7 KB and never closed (100 s timeouts -> false OFFLINE, candidates
        # not pulled); either section alone returns in ~1 s.
        wins_cmd = 'echo "===WINS==="\ncat /opt/svp_work/candidates_breaking_record.jsonl /opt/svp_work/*/candidates_breaking_record.jsonl 2>/dev/null || true\necho ""\n'
        for _attempt in range(2):
            try:
                rc, out, err = bcn.run_ssh_command(node_id, remote_cmd, timeout=100)  # fable: 40 s false-offlines on fully loaded 12-vCPU nodes
                if rc == 0:
                    try:
                        rc_w, out_w, _err_w = bcn.run_ssh_command(node_id, wins_cmd, timeout=60)
                        if rc_w == 0:
                            out = out + "\n" + out_w
                    except Exception as wins_exc:
                        print(f"[WINS_PULL_WARN] {node_id}: {wins_exc}", file=sys.stderr, flush=True)
                    break
            except Exception as inner_exc:
                err = str(inner_exc)
        if rc != 0:
            return node_id, {"timestamp_utc": now_utc, "node_id": node_id, "online": False, "error": err.strip()}

        sections: Dict[str, str] = {}
        cur_key = None
        buf: List[str] = []
        for line in out.splitlines():
            sline = line.strip()
            if sline.startswith("===") and sline.endswith("===") and len(sline) > 6:
                if cur_key is not None:
                    sections[cur_key] = "\n".join(buf).strip()
                cur_key = sline.strip("=")
                buf = []
            else:
                buf.append(line)
        if cur_key is not None:
            sections[cur_key] = "\n".join(buf).strip()

        gpu_parts = [p.strip() for p in sections.get("GPU", "").split(",")]
        gpu_name = gpu_parts[0] if len(gpu_parts) >= 1 else ""
        gpu_util = float(gpu_parts[1]) if len(gpu_parts) >= 2 and gpu_parts[1] else 0.0
        vram_used_mib = float(gpu_parts[2]) if len(gpu_parts) >= 3 and gpu_parts[2] else 0.0
        vram_total_mib = float(gpu_parts[3]) if len(gpu_parts) >= 4 and gpu_parts[3] else 0.0
        gpu_temp_c = float(gpu_parts[4]) if len(gpu_parts) >= 5 and gpu_parts[4] else 0.0

        mem_parts = sections.get("MEM", "0 0").split()
        ram_used_gb = float(mem_parts[0]) if len(mem_parts) >= 1 else 0.0
        ram_total_gb = float(mem_parts[1]) if len(mem_parts) >= 2 else 0.0

        raw_ls = sections.get("LIVE_STATUS") or ""
        sub_solvers: List[Dict[str, Any]] = []
        if "---STATUS_FILE:" in raw_ls:
            paired_ls: List[Tuple[int, Dict[str, Any]]] = []
            for chunk in raw_ls.split("---STATUS_FILE:")[1:]:
                nl = chunk.find("\n")
                if nl >= 0:
                    hdr = chunk[:nl].strip().rstrip("-")
                    mtime_ep = 0
                    if ":" in hdr:
                        first_tok = hdr.split(":", 1)[0]
                        if first_tok.isdigit():
                            mtime_ep = int(first_tok)
                    body = chunk[nl + 1 :].strip()
                    if body:
                        try:
                            obj = json.loads(body)
                            if isinstance(obj, dict) and obj:
                                paired_ls.append((mtime_ep, obj))
                        except Exception:
                            pass
            paired_ls.sort(key=lambda t: (t[0], str(t[1].get("updated_at_utc") or "")), reverse=True)
            sub_solvers = [t[1] for t in paired_ls]
            live_status = sub_solvers[0] if sub_solvers else {}
        else:
            try:
                live_status = json.loads(raw_ls or "{}")
                if isinstance(live_status, dict) and live_status:
                    sub_solvers = [live_status]
            except Exception:
                live_status = {}

        wins_list = []
        for wline in sections.get("WINS", "").splitlines():
            wline = wline.strip()
            if wline:
                try:
                    wins_list.append(json.loads(wline))
                except Exception:
                    pass

        boot_str = sections.get("BOOT", "").strip()
        uptime_hours = 0.0
        if boot_str:
            try:
                boot_dt = dt.datetime.fromisoformat(boot_str.replace("Z", "+00:00"))
                uptime_hours = round(
                    (dt.datetime.now(dt.timezone.utc) - boot_dt).total_seconds() / 3600.0, 2
                )
            except Exception:
                pass

        try:
            race_data = json.loads(sections.get("RACE") or "{}")
        except Exception:
            race_data = {}

        ckpt_meta: Dict[str, str] = {}
        for mline in sections.get("CKPT_MTIMES", "").splitlines():
            mparts = mline.strip().split(maxsplit=2)
            if len(mparts) == 3:
                ckpt_meta[mparts[2]] = f"{mparts[0]}:{mparts[1]}"

        return node_id, {
            "timestamp_utc": now_utc,
            "node_id": node_id,
            "online": True,
            "uptime_hours": uptime_hours,
            "gpu_name": gpu_name,
            "gpu_util_pct": gpu_util,
            "vram_used_mib": vram_used_mib,
            "vram_total_mib": vram_total_mib,
            "gpu_temp_c": gpu_temp_c,
            "ram_used_gb": ram_used_gb,
            "ram_total_gb": ram_total_gb,
            "ram_pct": round(100.0 * ram_used_gb / ram_total_gb, 1) if ram_total_gb > 0 else 0.0,
            "tmux_sessions": sections.get("TMUX", ""),
            "campaign_tail": sections.get("CAMPAIGN_TAIL", ""),
            "solver": live_status,
            "sub_solvers": sub_solvers,
            "race": race_data,
            "ckpt_meta": ckpt_meta,
            "candidate_wins": wins_list,
        }
    except Exception as exc:
        return node_id, {"timestamp_utc": now_utc, "node_id": node_id, "online": False, "error": str(exc)}


def sync_priority_seeds() -> None:
    """Pull priority_seeds.json from ALL 3 nodes, union-merge with local, and distribute back."""
    if PRIORITY_SEEDS_JSON.exists():
        try:
            local_db = json.loads(PRIORITY_SEEDS_JSON.read_text(encoding="utf-8"))
        except Exception:
            local_db = {"seeds_by_dim": {}}
    else:
        local_db = {"seeds_by_dim": {}}

    merged_by_dim: Dict[str, List[Dict[str, Any]]] = local_db.get("seeds_by_dim", {})
    scanned_counts: Dict[str, int] = local_db.get("total_scanned_by_dim", {})
    any_remote = False

    def pull_seed_file(src_node: str) -> str:
        try:
            rc, out, _ = bcn.run_ssh_command(
                src_node, "cat /opt/svp_work/priority_seeds.json 2>/dev/null || echo '{}'", timeout=10
            )
            return out if rc == 0 else "{}"
        except Exception:
            return "{}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        pulled_texts = list(pool.map(pull_seed_file, ("Node-01", "Node-05", "Node-06")))

    for out in pulled_texts:
        if not out.strip():
            continue
        try:
            remote_db = json.loads(out)
        except Exception:
            continue
        if not remote_db.get("seeds_by_dim"):
            continue
        any_remote = True
        for dim_k, items in remote_db.get("seeds_by_dim", {}).items():
            by_seed = {int(x["seed"]): x for x in merged_by_dim.get(dim_k, [])}
            for it in items:
                by_seed[int(it["seed"])] = it
            merged_by_dim[dim_k] = sorted(
                by_seed.values(), key=lambda x: (-x["prophet_score"], x["pre_bkz_min_norm"])
            )[:30]
        for dim_k, cnt in remote_db.get("total_scanned_by_dim", {}).items():
            scanned_counts[dim_k] = max(int(cnt), int(scanned_counts.get(dim_k, 0)))

    if not any_remote:
        return

    local_db["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    local_db["seeds_by_dim"] = merged_by_dim
    local_db["total_scanned_by_dim"] = scanned_counts
    PRIORITY_SEEDS_JSON.write_text(json.dumps(local_db, indent=2), encoding="utf-8")

    payload_bytes = json.dumps(local_db, indent=2).encode("utf-8")

    def push_seed_file(dst_node: str) -> None:
        cmd = [
            "ssh",
            "-F",
            str(bcn.SSH_CONFIG_PATH),
            "-T",
            dst_node,
            "mkdir -p /opt/svp_work && cat >/opt/svp_work/priority_seeds.json.sync && mv /opt/svp_work/priority_seeds.json.sync /opt/svp_work/priority_seeds.json",
        ]
        try:
            subprocess.run(cmd, input=payload_bytes, capture_output=True, timeout=20)
        except Exception:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        # Never push back onto Node-06 so running scouts are never clobbered mid-write (P7)
        list(pool.map(push_seed_file, ("Node-01", "Node-05")))


def push_live_records(online_nodes: List[str]) -> None:
    """Push /opt/svp_work/record_live.json from local leaderboard_targets.json to all online nodes (F4)."""
    if not online_nodes or not LEADERBOARD_JSON.exists():
        return
    try:
        lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
        dims_map = lb.get("dimensions", {})
        live = {
            str(d): int(entry["record_norm"])
            for d, entry in dims_map.items()
            if isinstance(entry, dict) and entry.get("record_norm") is not None
        }
        payload = json.dumps(live).encode("utf-8")
    except Exception:
        return

    def _push_one(nid: str) -> None:
        cmd = [
            "ssh",
            "-F",
            str(bcn.SSH_CONFIG_PATH),
            "-T",
            nid,
            "mkdir -p /opt/svp_work && cat >/opt/svp_work/record_live.json.tmp && mv /opt/svp_work/record_live.json.tmp /opt/svp_work/record_live.json",
        ]
        try:
            subprocess.run(cmd, input=payload, capture_output=True, timeout=20)
        except Exception:
            pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(_push_one, online_nodes))


def backup_checkpoint_if_needed(
    node_id: str,
    info: Dict[str, Any],
    force: bool = False,
    auto_sync_changed: bool = True,
) -> None:
    uptime_h = info.get("uptime_hours", 0.0)
    solver = info.get("solver", {})
    ckpt_meta = info.get("ckpt_meta", {})

    remote_candidates: List[str] = []
    if solver.get("checkpoint_mat"):
        remote_candidates.append(str(solver["checkpoint_mat"]))
    for rp in sorted(ckpt_meta.keys()):
        base = Path(rp).name
        if (base.startswith("ckpt_dim") or base.startswith("race_winner_dim")) and rp not in remote_candidates:
            remote_candidates.append(rp)

    if not remote_candidates:
        return

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    for ckpt_remote in remote_candidates:
        canonical_ckpt = CHECKPOINTS_DIR / Path(ckpt_remote).name
        m = re.search(r"dim(\d+)_seed(\d+)", canonical_ckpt.name)
        if m:
            local_ckpt = CHECKPOINTS_DIR / f"{node_id}_dim{m.group(1)}_seed{m.group(2)}.mat"
        else:
            local_ckpt = canonical_ckpt

        remote_sig = ckpt_meta.get(ckpt_remote)
        cache_key = f"{node_id}:{ckpt_remote}"
        changed = bool(remote_sig and _REMOTE_CKPT_MTIMES.get(cache_key) != remote_sig)
        missing_local = not local_ckpt.exists() or not canonical_ckpt.exists()

        should_pull = force or (uptime_h >= 21.5) or (auto_sync_changed and (changed or missing_local))
        if not should_pull:
            continue

        try:
            rc, out, _ = bcn.run_ssh_command(node_id, f"cat '{ckpt_remote}' 2>/dev/null", timeout=120)
        except Exception as pull_exc:  # fable: one slow/hung pull must not abort the whole cycle
            print(f"[CHECKPOINT_PULL_WARN] {node_id} {ckpt_remote}: {pull_exc}", file=sys.stderr, flush=True)
            continue
        if rc == 0 and out.strip().startswith("["):
            tmp_ckpt = local_ckpt.with_suffix(".mat.tmp")
            tmp_ckpt.write_text(out, encoding="utf-8")
            tmp_ckpt.replace(local_ckpt)
            if canonical_ckpt != local_ckpt:
                tmp_can = canonical_ckpt.with_suffix(".mat.tmp")
                tmp_can.write_text(out, encoding="utf-8")
                tmp_can.replace(canonical_ckpt)
            # Also archive versioned d>=120 step snapshots so historical reduced bases are never overwritten (P5)
            d_now = int(solver.get("current_sieve_dim") or 0)
            step_now = solver.get("step")
            if ckpt_remote == solver.get("checkpoint_mat") and d_now >= 120 and step_now is not None:
                ver_ckpt = CHECKPOINTS_DIR / f"{node_id}_dim{solver.get('dim')}_seed{solver.get('seed')}_d{d_now}_step{step_now}.mat"
                if not ver_ckpt.exists():
                    tmp_ver = ver_ckpt.with_suffix(".mat.tmp")
                    tmp_ver.write_text(out, encoding="utf-8")
                    tmp_ver.replace(ver_ckpt)
            if remote_sig:
                _REMOTE_CKPT_MTIMES[cache_key] = remote_sig
            print(f"[CHECKPOINT_SAVED] Backed up {node_id} {ckpt_remote} -> {local_ckpt}", flush=True)
            # Mirror-stage baked 40GB relay bases directly onto flagship 80GB Node-06 for zero-idle d=132 handoff
            relay_dst = None
            if node_id == "Node-05" and "dim162_seed13588" in local_ckpt.name:
                relay_dst = "/opt/svp_work/relay_dim162_seed13588_latest.mat"
            elif node_id == "Node-01" and "dim163_seed25553" in local_ckpt.name:
                relay_dst = "/opt/svp_work/relay_dim163_seed25553_latest.mat"
            if relay_dst:
                try:
                    subprocess.run(
                        [
                            "ssh",
                            "-F",
                            str(bcn.SSH_CONFIG_PATH),
                            "-T",
                            "Node-06",
                            f"mkdir -p /opt/svp_work && cat > {relay_dst}.tmp && mv {relay_dst}.tmp {relay_dst}",
                        ],
                        input=out.encode("utf-8"),
                        capture_output=True,
                        timeout=40,
                    )
                    print(f"[RELAY_MIRRORED] {local_ckpt.name} -> Node-06:{relay_dst}", flush=True)
                except Exception as m_exc:
                    print(f"[RELAY_MIRROR_WARN] {local_ckpt.name}: {m_exc}", file=sys.stderr, flush=True)


def persist_candidate_raw(node_id: str, cand: Dict[str, Any]) -> Path:
    """Persist the raw candidate (full vector) locally BEFORE any network/verification step (F2). Idempotent."""
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    dim, seed = int(cand["dim"]), int(cand["seed"])
    sq = cand.get("best_sq_norm")
    if sq is None:
        sq = sum(int(t) * int(t) for t in cand["best_vector_str"].strip("[] ").split())
    clean_nid = node_id if node_id.startswith("Node-") else f"Node-{node_id}"
    p = CANDIDATES_DIR / f"CAND_dim{dim}_seed{seed}_sq{sq}_{clean_nid}.json"
    if not p.exists():
        tmp = p.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {**cand, "node_id": clean_nid, "received_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()},
                indent=1,
            ),
            encoding="utf-8",
        )
        tmp.replace(p)
    return p


def retry_pending_candidates() -> None:
    """Re-audit persisted candidates that have neither a WIN file nor a deterministic math rejection yet (F2)."""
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
            print(f"[PHASE6_RETRY_ERR] {cp.name}: {exc}", file=sys.stderr, flush=True)


def audit_and_package_win(node_id: str, cand: Dict[str, Any], gpu_name: str) -> Path | None:
    dim = int(cand["dim"])
    seed = int(cand["seed"])
    vec_str = cand["best_vector_str"]
    elapsed_sec = float(cand.get("total_elapsed_sec", 0.0))
    max_sieve_dim = cand.get("max_sieve_dim", "?")

    HOF_READY_DIR.mkdir(parents=True, exist_ok=True)
    cand_path = persist_candidate_raw(node_id, cand)  # FIRST: persist locally before any network/subprocess call (F2)
    sq_cand = cand.get("best_sq_norm")
    cand_key = (dim, seed, sq_cand)
    if cand_key in _REJECTED_CAND_KEYS or cand_path.with_suffix(".rejected.json").exists():
        return None
    # Check if we already generated a verified WIN report for this exact (dim, seed)
    existing_for_dim = list(HOF_READY_DIR.glob(f"WIN_dim{dim}_seed{seed}_*_node*.txt"))
    if existing_for_dim:
        return existing_for_dim[0]

    print(f"\n[PHASE6_AUDIT] Auditing candidate world record from {node_id}: dim={dim}, seed={seed}...", flush=True)

    # Step 1 (non-fatal): Re-sync live Hall of Fame leaderboard right now to confirm record is still valid!
    try:
        subprocess.run([sys.executable, str(SYNC_SCRIPT)], check=True, timeout=120)
    except Exception as sync_exc:
        print(f"[PHASE6_WARN] Live leaderboard sync warning (using cached JSON): {sync_exc}", file=sys.stderr, flush=True)
    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    dim_entry = lb["dimensions"][str(dim)]
    live_record = int(dim_entry["record_norm"])

    # Step 2 (deferrable): Fetch official lattice basis directly from latticechallenge.org/svp-challenge/generator.php
    official_basis = STATE_DIR / "lattices" / f"svpchallengedim{dim}seed{seed}.txt"
    if not official_basis.exists() or official_basis.stat().st_size < 1000:
        try:
            subprocess.run(
                [sys.executable, str(FETCH_SCRIPT), "--dim", str(dim), "--seed", str(seed)],
                check=True,
                timeout=180,
            )
        except Exception as fetch_exc:
            print(
                f"[PHASE6_DEFER] Official basis fetch failed ({fetch_exc}); candidate preserved at {cand_path} for retry.",
                file=sys.stderr,
                flush=True,
            )
            return None

    # Step 3: Invoke READ-ONLY mathematical verifier tools/verify_vector.py!
    ver_res = subprocess.run(
        [
            sys.executable,
            str(VERIFY_SCRIPT),
            "--basis",
            str(official_basis),
            "--vec",
            vec_str,
            "--dim",
            str(dim),
            "--record",
            str(live_record),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if ver_res.returncode != 0:
        _REJECTED_CAND_KEYS.add(cand_key)
        cand_path.with_suffix(".rejected.json").write_text(
            json.dumps(
                {
                    "rejected_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "record_used": live_record,
                    "rc": ver_res.returncode,
                    "stdout": ver_res.stdout,
                    "stderr": ver_res.stderr,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        print(
            f"[PHASE6_REJECT] Candidate dim={dim} seed={seed} rejected by verify_vector.py (rc={ver_res.returncode}):\n"
            f"{ver_res.stdout}\n{ver_res.stderr}",
            file=sys.stderr,
            flush=True,
        )
        return None

    ver_data = json.loads(ver_res.stdout)
    assert ver_data.get("passed") is True
    official_int_norm = int(ver_data["rounded_int_norm"])
    exact_norm_str = ver_data["exact_norm"]
    sq_norm = ver_data["squared_norm"]
    clean_node = node_id.replace("Node-", "")

    win_path = HOF_READY_DIR / f"WIN_dim{dim}_seed{seed}_norm{official_int_norm}_node{clean_node}.txt"
    gpu_desc = gpu_name or ("NVIDIA A100-SXM4-80GB" if node_id == "Node-06" else "NVIDIA A100-SXM4-40GB")

    report_text = f"""================================================================================
SVP CHALLENGE HALL OF FAME — VERIFIED RECORD-BREAKING SUBMISSION ARCHIVE
================================================================================
Audit Status         : PASSED (tools/verify_vector.py exit code 0, exact Q/Z proof)
Verified Timestamp   : {dt.datetime.now(dt.timezone.utc).isoformat()}
Leaderboard Checked  : https://www.latticechallenge.org/svp-challenge/halloffame.php
Submission Endpoint  : https://www.latticechallenge.org/svp-challenge/submission.php

--------------------------------------------------------------------------------
1. OFFICIAL SUBMISSION FORM FIELDS (Direct Copy-Paste)
--------------------------------------------------------------------------------
Dimension            : {dim}
Random Seed          : {seed}
Name of Participant  : Jackson Tai
Contact Email        : <contact-email-redacted>
Algorithm Checkboxes : [x] sieving   [x] BKZ

Optional Notes       :
https://github.com/JacksonTai2007
Platform: {gpu_desc} (CUDA 13.0, Driver 580.82.07, 6C/12T Intel Xeon @ 2.20GHz).
Algorithm: WvanWoerden/G6K-GPU-Tensor (sm_80 FP16 WMMA Tensor Core Triple-Sieve + Dual-Hash Lifting, custom progressive Pump-and-Jump & Geometric Lucky Seed selection, max sieving dimension {max_sieve_dim}).
Runtime: {elapsed_sec:.1f} seconds ({elapsed_sec/60.0:.2f} minutes) on {node_id}.
Previous Record: {live_record} (seed={dim_entry['seed']}, AF={dim_entry['approx_factor']}).
New Euclidean Norm: {official_int_norm} (exact={exact_norm_str}, ||v||_2^2={sq_norm}).

Vector (copy single line below into 'Vector' input box):
{ver_data['formatted_submission_vector']}

--------------------------------------------------------------------------------
2. MATHEMATICAL AUDIT SUMMARY (Read-Only tools/verify_vector.py)
--------------------------------------------------------------------------------
Squared Norm (Z)     : {sq_norm}
Exact Euclidean Norm : {exact_norm_str}
Safety Bound         : < {live_record - 0.5} (Previous HoF Record: {live_record})
Improvement          : -{ver_data['improvement_vs_record']:.6f}
Integer Basis Proof  : x * B == v over Z^{dim} verified (nonzero_x={ver_data['nonzero_coeffs_x']}, max|x|={ver_data['max_abs_coeff_x']})
================================================================================
"""
    win_path.write_text(report_text, encoding="utf-8", newline="\n")
    print(f"\n[HALL_OF_FAME_READY] Generated verified submission package: {win_path}", flush=True)
    # Controller-owned SOLVED_DIM flag (F4): mark solved on winning node ONLY after verify_vector.py passes
    if node_id.startswith("Node-"):
        try:
            bcn.run_ssh_command(
                node_id,
                f"mkdir -p /opt/svp_work && echo verified_by_controller > /opt/svp_work/SOLVED_DIM_{dim}.flag",
                timeout=20,
            )
        except Exception:
            pass
    auto_submit_verified_win(win_path)
    return win_path


def auto_submit_verified_win(win_path: Path) -> bool:
    """Automatically submit any newly verified world-record WIN_*.txt package via tools/submit_hof.py."""
    receipt_path = win_path.with_suffix(".submitted.json")
    if receipt_path.exists():
        return True
    m = re.match(r"WIN_dim(\d+)_seed(\d+)_norm(\d+)_node", win_path.name)
    if not m or not LEADERBOARD_JSON.exists():
        return False
    dim, seed, norm_int = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
        live_entry = lb.get("dimensions", {}).get(str(dim), {})
        live_rec = int(live_entry.get("record_norm", 999999))
        if norm_int >= live_rec:
            receipt_path.write_text(
                json.dumps(
                    {
                        "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "status": "already_live_or_superseded",
                        "win_norm": norm_int,
                        "live_record": live_rec,
                        "live_contestant": live_entry.get("contestant"),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return False
        print(f"\n[AUTO_SUBMIT] Submitting verified world record {win_path.name} (dim={dim}, norm={norm_int} < {live_rec})...", flush=True)
        res = subprocess.run(
            [sys.executable, str(SUBMIT_SCRIPT), str(win_path)],
            capture_output=True,
            text=True,
            timeout=240,
        )
        if res.returncode == 0:
            try:
                subprocess.run([sys.executable, str(SYNC_SCRIPT)], check=True, timeout=90, capture_output=True)
            except Exception:
                pass
            lb_after = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8")).get("dimensions", {}).get(str(dim), {})
            receipt_path.write_text(
                json.dumps(
                    {
                        "submitted_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "status": "submitted_ok",
                        "dim": dim,
                        "seed": seed,
                        "norm": norm_int,
                        "stdout": res.stdout.strip(),
                        "live_after": lb_after,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print(
                f"[AUTO_SUBMIT_OK] dim={dim} live Pos=#{lb_after.get('position','?')} "
                f"rec={lb_after.get('record_norm')} holder={lb_after.get('contestant')}",
                flush=True,
            )
            return True
        print(f"[AUTO_SUBMIT_ERR] rc={res.returncode}: {res.stdout}\n{res.stderr}", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"[AUTO_SUBMIT_EXC] {win_path.name}: {exc}", file=sys.stderr, flush=True)
    return False


def _verified_cache_key(wf: Path, rec: int) -> str:
    st = wf.stat()
    return f"{wf.name}|{st.st_mtime_ns}|{st.st_size}|rec={rec}"


def count_verified_winning_dimensions() -> Tuple[int, Set[int], List[Path]]:
    HOF_READY_DIR.mkdir(parents=True, exist_ok=True)
    win_files = sorted(HOF_READY_DIR.glob("WIN_dim*_seed*_norm*_node*.txt"))
    verified_dims: Set[int] = set()
    valid_files: List[Path] = []

    try:
        cache_set: Set[str] = set(json.loads(VERIFIED_CACHE.read_text(encoding="utf-8")))
    except Exception:
        cache_set = set()
    cache_dirty = False

    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    for wf in win_files:
        m = re.match(r"WIN_dim(\d+)_seed(\d+)_norm(\d+)_node", wf.name)
        if not m:
            continue
        dim, seed = int(m.group(1)), int(m.group(2))
        dim_info = lb["dimensions"][str(dim)]
        rec = int(dim_info["record_norm"])
        text = wf.read_text(encoding="utf-8")
        # If our own submission is already live on halloffame.php ("Jackson Tai"), verify against the pre-submission record recorded in WIN_*.txt!
        if "jackson tai" in str(dim_info.get("contestant", "")).lower():
            pm = re.search(r"Previous HoF Record:\s*(\d+)", text)
            if pm:
                rec = int(pm.group(1))
        ckey = _verified_cache_key(wf, rec)
        if ckey in cache_set:
            verified_dims.add(dim)
            valid_files.append(wf)
            continue

        vm = re.search(r"(\[[-+\d\s]+\])", text)
        if not vm:
            continue
        basis_path = STATE_DIR / "lattices" / f"svpchallengedim{dim}seed{seed}.txt"
        if not basis_path.exists():
            subprocess.run([sys.executable, str(FETCH_SCRIPT), "--dim", str(dim), "--seed", str(seed)], check=True)
        rc = subprocess.run(
            [
                sys.executable,
                str(VERIFY_SCRIPT),
                "--basis",
                str(basis_path),
                "--vec",
                vm.group(1),
                "--dim",
                str(dim),
                "--record",
                str(rec),
            ],
            capture_output=True,
        ).returncode
        if rc == 0:
            verified_dims.add(dim)
            valid_files.append(wf)
            cache_set.add(ckey)
            cache_dirty = True

    if cache_dirty:
        try:
            VERIFIED_CACHE.write_text(json.dumps(sorted(cache_set), indent=1), encoding="utf-8")
        except Exception:
            pass

    return len(verified_dims), verified_dims, valid_files


def run_once(force_checkpoint: bool = False, skip_seed_sync: bool = False) -> int:
    if not skip_seed_sync:
        try:
            subprocess.run([sys.executable, str(SYNC_SCRIPT)], check=True, timeout=60, capture_output=True)
        except Exception:
            pass
        sync_priority_seeds()

    nodes = ["Node-01", "Node-05", "Node-06"]
    results: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(poll_node_telemetry, nid) for nid in nodes]
        for fut in concurrent.futures.as_completed(futs):
            nid, data = fut.result()
            results[nid] = data

    online_nodes = [nid for nid in nodes if results.get(nid, {}).get("online")]
    push_live_records(online_nodes)

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXPERIMENTS_JSONL, "a", encoding="utf-8") as efh:
        for nid in nodes:
            info = results[nid]
            # Strip huge vector string from heartbeat jsonl line to keep log compact
            compact = json.loads(json.dumps(info))
            compact.pop("candidate_wins", None)
            compact.pop("sub_solvers", None)
            if "solver" in compact and isinstance(compact["solver"], dict):
                compact["solver"].pop("best_vector_str", None)
            efh.write(json.dumps(compact, ensure_ascii=False) + "\n")

    print(f"=== CLUSTER HEARTBEAT @ {dt.datetime.now(dt.timezone.utc).isoformat()} ===")
    for nid in nodes:
        info = results[nid]
        if not info.get("online"):
            print(f"  [{nid}] OFFLINE / ERR: {info.get('error')}")
            continue
        sol = info.get("solver", {})
        b_vec = sol.get("bytes_per_vector_est")
        b_str = f"{b_vec:.0f}B/v" if isinstance(b_vec, (int, float)) else "-"
        ps130 = sol.get("p_succ_d130")
        ps_str = f"{ps130:.3f}" if isinstance(ps130, (int, float)) else "-"
        est_h = sol.get("est_next_pump_hours")
        rem_h = sol.get("remaining_session_hours", round(23.5 - info["uptime_hours"], 1))
        eta_str = f"nxt={est_h:.2f}h/rem={rem_h:.1f}h" if isinstance(est_h, (int, float)) else f"rem={rem_h:.1f}h"
        print(
            f"  [{nid}] GPU={info['gpu_util_pct']:3.0f}% VRAM={info['vram_used_mib']:4.0f}M | "
            f"RAM={info['ram_used_gb']:5.1f}/{info['ram_total_gb']:.1f}GiB ({b_str}) | "
            f"{eta_str} | dim={sol.get('dim','-')} s={sol.get('seed','-')} "
            f"d={sol.get('current_sieve_dim','-')}/{sol.get('max_sieve_dim','-')} "
            f"best={sol.get('best_exact_norm','-')} (rec={sol.get('record_norm','-')}, "
            f"AF={sol.get('best_approx_factor','-')}, P130={ps_str})"
        )
        race = info.get("race", {})
        if race.get("top2_handoff_mats"):
            CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
            for rmat in race["top2_handoff_mats"]:
                lname = CHECKPOINTS_DIR / Path(rmat).name
                if not lname.exists():
                    rc_r, out_r, _ = bcn.run_ssh_command(nid, f"cat '{rmat}' 2>/dev/null", timeout=45)
                    if rc_r == 0 and out_r.strip().startswith("["):
                        lname.write_text(out_r, encoding="utf-8")
                        print(f"       [RACE_WINNER_PULLED] {rmat} -> {lname}")
        if info.get("campaign_tail"):
            last_line = [l.strip() for l in info["campaign_tail"].splitlines() if l.strip()][-1:]
            if last_line:
                print(f"       log: {last_line[0]}")
        try:
            backup_checkpoint_if_needed(nid, info, force=force_checkpoint)
        except Exception as bk_exc:  # fable: never let checkpoint backup block candidate verification/submission
            print(f"[CHECKPOINT_STEP_WARN] {nid}: {bk_exc}", file=sys.stderr, flush=True)

        # Check live_status + sub_solvers + candidate_wins for record-breaking vectors (persist locally first: F2)
        candidates = list(info.get("candidate_wins", []))
        for sub_s in (info.get("sub_solvers") or [sol]):
            if isinstance(sub_s, dict) and sub_s.get("record_broken") and sub_s.get("best_vector_str"):
                candidates.append(sub_s)
        for cand in candidates:
            if not cand.get("best_vector_str"):
                continue
            try:
                persist_candidate_raw(nid, cand)
                audit_and_package_win(nid, cand, info.get("gpu_name", ""))
            except Exception as exc:
                print(
                    f"[PHASE6_ERR] {nid} dim={cand.get('dim')} seed={cand.get('seed')}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    retry_pending_candidates()
    if HOF_READY_DIR.exists():
        for wf_pending in sorted(HOF_READY_DIR.glob("WIN_dim*_seed*_norm*_node*.txt")):
            if not wf_pending.with_suffix(".submitted.json").exists():
                auto_submit_verified_win(wf_pending)
    num_dims, dims_set, files = count_verified_winning_dimensions()
    print(f"[MISSION_PROGRESS] Verified Record-Breaking Dimensions: {num_dims}/2 {sorted(dims_set)}", flush=True)
    for f in files:
        print(f"  -> {f}", flush=True)

    # Write compact snapshot to state/daemon_latest.json for low-token 25m LLM cruise reads
    latest_nodes: Dict[str, Any] = {}
    for nid in nodes:
        info = results[nid]
        sol = info.get("solver", {})
        last_log = ""
        if info.get("campaign_tail"):
            lines = [l.strip() for l in info["campaign_tail"].splitlines() if l.strip()]
            if lines:
                last_log = lines[-1]
        latest_nodes[nid] = {
            "online": bool(info.get("online")),
            "error": info.get("error"),
            "uptime_hours": info.get("uptime_hours"),
            "remaining_session_hours": sol.get(
                "remaining_session_hours",
                round(23.5 - float(info.get("uptime_hours") or 0.0), 2) if info.get("online") else None,
            ),
            "gpu_util_pct": info.get("gpu_util_pct"),
            "vram_used_mib": info.get("vram_used_mib"),
            "ram_used_gb": info.get("ram_used_gb"),
            "ram_total_gb": info.get("ram_total_gb"),
            "mode": sol.get("mode", "ec21_pump"),
            "dim": sol.get("dim"),
            "seed": sol.get("seed"),
            "step": sol.get("step"),
            "total_steps_planned": sol.get("total_steps_planned"),
            "current_sieve_dim": sol.get("current_sieve_dim"),
            "max_sieve_dim": sol.get("max_sieve_dim"),
            "best_exact_norm": sol.get("best_exact_norm"),
            "record_norm": sol.get("record_norm"),
            "best_approx_factor": sol.get("best_approx_factor"),
            "p_succ_d130": sol.get("p_succ_d130"),
            "p_succ_msd_r43": sol.get("p_succ_msd_r43"),
            "gamma_msd": sol.get("gamma_msd"),
            "race_score_S": sol.get("race_score_S"),
            "bytes_per_vector_est": sol.get("bytes_per_vector_est"),
            "est_next_pump_hours": sol.get("est_next_pump_hours"),
            "record_broken": sol.get("record_broken", False),
            "last_log": last_log,
            "race_stage": info.get("race", {}).get("stage"),
            "race_top2": info.get("race", {}).get("top2_handoff_mats"),
        }

    snapshot = {
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "daemon_pid": os.getpid(),
        "verified_win_count": num_dims,
        "verified_win_dims": sorted(dims_set),
        "verified_win_files": [str(f) for f in files],
        "local_checkpoints": sorted(p.name for p in CHECKPOINTS_DIR.glob("*.mat")) if CHECKPOINTS_DIR.exists() else [],
        "nodes": latest_nodes,
    }
    tmp_snap = LATEST_STATUS_JSON.with_suffix(".json.tmp")
    tmp_snap.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_snap.replace(LATEST_STATUS_JSON)
    return 0


def run_daemon_loop(interval_sec: int = 240, force_first_ckpt: bool = False) -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    cycle = 0
    print(
        f"[DAEMON_START] pid={os.getpid()} interval={interval_sec}s log={LATEST_STATUS_JSON}",
        flush=True,
    )
    while True:
        cycle += 1
        t0 = time.time()
        try:
            # Sync priority seeds once every 5 cycles (~20 min), fast poll + auto .mat backup every cycle (4 min)
            do_seed_sync = (cycle % 5 == 1)
            run_once(
                force_checkpoint=(force_first_ckpt and cycle == 1),
                skip_seed_sync=not do_seed_sync,
            )
        except KeyboardInterrupt:
            print("[DAEMON_STOP] Interrupted.", flush=True)
            return 0
        except Exception as exc:
            print(f"[DAEMON_ERR] cycle={cycle} err={exc}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        elapsed = time.time() - t0
        sleep_s = max(15.0, float(interval_sec) - elapsed)
        time.sleep(sleep_s)


def main() -> int:
    parser = argparse.ArgumentParser(description="SVP Challenge Cluster Heartbeat & Phase 6 Auditor.")
    parser.add_argument("--force-checkpoint", action="store_true", help="Pull .mat checkpoints immediately")
    parser.add_argument("--skip-seed-sync", action="store_true", help="Fast 2s telemetry poll without re-pushing static seed DB")
    parser.add_argument("--loop", action="store_true", help="Run continuously as a local background daemon")
    parser.add_argument("--interval", type=int, default=240, help="Poll interval in seconds when --loop is set (default: 240)")
    args = parser.parse_args()
    if args.loop:
        return run_daemon_loop(interval_sec=args.interval, force_first_ckpt=args.force_checkpoint)
    return run_once(force_checkpoint=args.force_checkpoint, skip_seed_sync=args.skip_seed_sync)


if __name__ == "__main__":
    sys.exit(main())
