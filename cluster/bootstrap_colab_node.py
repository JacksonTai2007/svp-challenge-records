#!/usr/bin/env python3
"""
Zero-Registration 3-Node Google Colab SSH Tunnel Bootstrap & Cluster Controller
(cluster/bootstrap_colab_node.py)

Architecture:
  - Colab side (Node-01, Node-05, Node-06):
      1. Isolated OpenSSH daemon (/usr/sbin/sshd on 127.0.0.1:2222, Ed25519 pubkey-only, StrictModes no)
      2. wstunnel v11.1.0 server on ws://127.0.0.1:18080 (--restrict-to 127.0.0.1:2222 -r <SECRET>)
         running inside detached tmux session `svp_wst`
      3. cloudflared Quick Tunnel (--url http://127.0.0.1:18080) inside detached tmux session `svp_cf`
      4. Emits single-line connection token:
           SVP_TUNNEL|<Node-ID>|wss://<subdomain>.trycloudflare.com|<SECRET>
      5. Entire bootstrap script is pure Base64-wrapped (`!bash -c "echo <B64> | base64 -d | bash"`)
         so IPython/Colab `!` magic never corrupts `$` variables or quotes.

  - Local Windows Controller side:
      1. Auto-generates cluster/keys/id_ed25519 & cluster/bin/wstunnel.exe
      2. Parses returned SVP_TUNNEL tokens -> updates cluster/nodes.json & cluster/ssh_config
         using OpenSSH `ProxyCommand ".../wstunnel.exe client --log-lvl OFF -P <SECRET> -L stdio://127.0.0.1:2222 wss://..."`
         (100%% stateless on Windows: no local background proxy daemon required, full native ssh/scp/sftp!)
      3. Concurrently audits all 3 nodes (`nvidia-smi`, `lscpu`, `df -h`, `free -m`) to verify hardware specs.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime as dt
import gzip
import io
import json
import re
import secrets
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
CLUSTER_DIR = ROOT_DIR / "cluster"
KEYS_DIR = CLUSTER_DIR / "keys"
BIN_DIR = CLUSTER_DIR / "bin"
NODES_JSON = CLUSTER_DIR / "nodes.json"
SSH_CONFIG_PATH = CLUSTER_DIR / "ssh_config"
SECRETS_JSON = CLUSTER_DIR / "tunnel_secrets.json"

WSTUNNEL_VERSION = "11.1.0"
WSTUNNEL_WIN_URL = (
    f"https://github.com/erebe/wstunnel/releases/download/v{WSTUNNEL_VERSION}/"
    f"wstunnel_{WSTUNNEL_VERSION}_windows_amd64.tar.gz"
)
WSTUNNEL_LINUX_URL = (
    f"https://github.com/erebe/wstunnel/releases/download/v{WSTUNNEL_VERSION}/"
    f"wstunnel_{WSTUNNEL_VERSION}_linux_amd64.tar.gz"
)
CLOUDFLARED_LINUX_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)

NODE_SPECS: Dict[str, Dict[str, Any]] = {
    "Node-01": {
        "alias": "攻坚一号 (40GB / 83.5GiB)",
        "expected_gpu": "A100-SXM4-40GB",
        "expected_vram_mib": 40960,
        "expected_ram_gb": 83.5,
        "expected_scratch_gb": 0.0,
        "cu_balance_est": 4382,
        "cu_rate_per_hr": 9.59,
        "target_dims": "145-159 (MSD<=129)",
    },
    "Node-05": {
        "alias": "接力二号 (40GB / 83.5GiB)",
        "expected_gpu": "A100-SXM4-40GB",
        "expected_vram_mib": 40960,
        "expected_ram_gb": 83.5,
        "expected_scratch_gb": 0.0,
        "cu_balance_est": 2500,
        "cu_rate_per_hr": 9.59,
        "target_dims": "151-163 (MSD<=129)",
    },
    "Node-06": {
        "alias": "主力旗舰 (Heavy-06 167.1GiB + NVMe)",
        "expected_gpu": "A100-SXM4-80GB",
        "expected_vram_mib": 81920,
        "expected_ram_gb": 167.1,
        "expected_scratch_gb": 368.0,
        "cu_balance_est": 2499,
        "cu_rate_per_hr": 13.1,
        "target_dims": "159-166 (MSD<=134)",
    },
}

EXPECTED_M144_SO_MD5: Dict[str, str] = {
    "kernel/libG6K.so": "f489242dbae9176b34b3df82aca9419e",
    "g6k/siever.cpython-311-x86_64-linux-gnu.so": "2335fbbe98d73ba77202b0789b7aae47",
    "g6k/siever_params.cpython-311-x86_64-linux-gnu.so": "993e2c9915246998ecffa94a15cf2676",
}

TOKEN_RE = re.compile(
    r"SVP_TUNNEL\|(Node-0[156])\|(wss?://[a-zA-Z0-9.-]+\.trycloudflare\.com)\|([a-zA-Z0-9_-]+)"
)


def ensure_local_ed25519_key() -> Tuple[Path, str]:
    KEYS_DIR.mkdir(parents=True, exist_ok=True)
    priv = KEYS_DIR / "id_ed25519"
    pub = KEYS_DIR / "id_ed25519.pub"
    if not priv.exists() or not pub.exists():
        subprocess.run(
            [
                "ssh-keygen",
                "-q",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                "svp-challenge-controller",
                "-f",
                str(priv),
            ],
            check=True,
        )
    return priv, pub.read_text(encoding="utf-8").strip()


def ensure_local_wstunnel() -> Path:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    exe = BIN_DIR / ("wstunnel.exe" if sys.platform.startswith("win") else "wstunnel")
    if exe.exists():
        return exe

    resp = requests.get(WSTUNNEL_WIN_URL, timeout=45)
    resp.raise_for_status()
    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
        for member in tf.getmembers():
            if member.name.endswith(exe.name):
                exe.write_bytes(tf.extractfile(member).read())
                return exe
    raise RuntimeError("Could not extract wstunnel binary from release archive")


def load_or_create_secrets() -> Dict[str, str]:
    if SECRETS_JSON.exists():
        data = json.loads(SECRETS_JSON.read_text(encoding="utf-8"))
    else:
        data = {}
    changed = False
    for node_id in NODE_SPECS:
        if node_id not in data:
            data[node_id] = f"svp_{node_id.lower().replace('-', '')}_{secrets.token_hex(12)}"
            changed = True
    if changed:
        SECRETS_JSON.parent.mkdir(parents=True, exist_ok=True)
        SECRETS_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def build_remote_bash_script(node_id: str, pubkey: str, secret: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
NODE_ID="{node_id}"
SECRET="{secret}"
PUBKEY='{pubkey}'

echo "[1/4] Preparing OpenSSH + tmux on ${{NODE_ID}}..."
if ! command -v /usr/sbin/sshd >/dev/null 2>&1 || ! command -v tmux >/dev/null 2>&1; then
  apt-get update -qq >/dev/null 2>&1
  apt-get install -y -qq openssh-server tmux curl ca-certificates >/dev/null 2>&1
fi

mkdir -p /run/sshd /root/.ssh /opt/svp_node
chmod 700 /root/.ssh
touch /root/.ssh/authorized_keys
grep -qxF "$PUBKEY" /root/.ssh/authorized_keys || echo "$PUBKEY" >> /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A >/dev/null 2>&1 || true

# Record Colab session boot timestamp if not yet recorded
if [ ! -f /opt/svp_node/boot_utc.txt ]; then
  date -u +"%Y-%m-%dT%H:%M:%SZ" > /opt/svp_node/boot_utc.txt
fi
echo "$NODE_ID" > /opt/svp_node/node_id.txt

cat >/tmp/svp_sshd_config <<'EOF'
Port 2222
ListenAddress 127.0.0.1
HostKey /etc/ssh/ssh_host_ed25519_key
PermitRootLogin prohibit-password
PubkeyAuthentication yes
AuthorizedKeysFile /root/.ssh/authorized_keys
PasswordAuthentication no
KbdInteractiveAuthentication no
UsePAM no
StrictModes no
TCPKeepAlive yes
ClientAliveInterval 30
ClientAliveCountMax 20
MaxSessions 32
MaxStartups 32:30:64
PidFile /tmp/svp_sshd.pid
Subsystem sftp /usr/lib/openssh/sftp-server
EOF

if [ -f /tmp/svp_sshd.pid ] && kill -0 "$(cat /tmp/svp_sshd.pid)" 2>/dev/null; then
  kill "$(cat /tmp/svp_sshd.pid)" 2>/dev/null || true
  sleep 0.3
fi
/usr/sbin/sshd -f /tmp/svp_sshd_config

echo "[2/4] Installing static wstunnel + cloudflared binaries..."
if [ ! -x /usr/local/bin/wstunnel ]; then
  curl -fsSL --retry 3 "{WSTUNNEL_LINUX_URL}" -o /tmp/wstunnel.tar.gz
  tar -xzf /tmp/wstunnel.tar.gz -C /usr/local/bin wstunnel
  chmod +x /usr/local/bin/wstunnel
  rm -f /tmp/wstunnel.tar.gz
fi
if [ ! -x /usr/local/bin/cloudflared ]; then
  curl -fsSL --retry 3 "{CLOUDFLARED_LINUX_URL}" -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

echo "[3/4] Launching detached tmux WebSocket + Quick Tunnel daemons..."
tmux kill-session -t svp_wst 2>/dev/null || true
tmux kill-session -t svp_cf 2>/dev/null || true
rm -f /tmp/svp_cf.log /tmp/svp_wst.log

tmux new-session -d -s svp_wst "/usr/local/bin/wstunnel server --log-lvl WARN --restrict-to 127.0.0.1:2222 -r '${{SECRET}}' ws://127.0.0.1:18080 >/tmp/svp_wst.log 2>&1"
tmux new-session -d -s svp_cf "/usr/local/bin/cloudflared tunnel --no-autoupdate --url http://127.0.0.1:18080 >/tmp/svp_cf.log 2>&1"

echo "[4/4] Waiting for Cloudflare Quick Tunnel URL..."
CF_URL=""
for i in $(seq 1 30); do
  if [ -f /tmp/svp_cf.log ]; then
    CF_URL=$(grep -oE 'https://[a-zA-Z0-9-]+\\.trycloudflare\\.com' /tmp/svp_cf.log | head -n1 || true)
    if [ -n "$CF_URL" ]; then
      break
    fi
  fi
  sleep 1
done

if [ -z "$CF_URL" ]; then
  echo "[ERROR] Failed to obtain trycloudflare.com URL. Log:"
  cat /tmp/svp_cf.log || true
  exit 1
fi

WSS_URL="wss://${{CF_URL#https://}}"
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1 || echo "NO_GPU")
echo "======================================================================"
echo "[${{NODE_ID}} ONLINE] GPU: ${{GPU_INFO}}"
echo "COPY & PASTE THE FOLLOWING LINE BACK TO LOCAL CONTROLLER:"
echo "SVP_TUNNEL|${{NODE_ID}}|${{WSS_URL}}|${{SECRET}}"
echo "======================================================================"
"""


def generate_oneliners() -> Dict[str, str]:
    _, pubkey = ensure_local_ed25519_key()
    ensure_local_wstunnel()
    secrets_map = load_or_create_secrets()

    commands: Dict[str, str] = {}
    for node_id in ["Node-01", "Node-05", "Node-06"]:
        script = build_remote_bash_script(node_id, pubkey=pubkey, secret=secrets_map[node_id])
        gz_bytes = gzip.compress(script.encode("utf-8"), compresslevel=9, mtime=0)
        b64 = base64.b64encode(gz_bytes).decode("ascii")
        commands[node_id] = f'echo {b64} | base64 -d | gunzip | bash'

    # Initialize cluster/nodes.json if absent
    if not NODES_JSON.exists():
        init_state = {
            "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "ssh_config_path": str(SSH_CONFIG_PATH),
            "identity_file": str(KEYS_DIR / "id_ed25519"),
            "nodes": {
                nid: {
                    **spec,
                    "status": "awaiting_tunnel_token",
                    "wss_url": None,
                    "secret": secrets_map[nid],
                }
                for nid, spec in NODE_SPECS.items()
            },
        }
        NODES_JSON.write_text(json.dumps(init_state, indent=2, ensure_ascii=False), encoding="utf-8")
    return commands


def write_ssh_config(nodes_state: Dict[str, Any]) -> None:
    wst_exe = ensure_local_wstunnel().resolve().as_posix()
    id_file = (KEYS_DIR / "id_ed25519").resolve().as_posix()

    blocks: List[str] = [
        "# Auto-generated by cluster/bootstrap_colab_node.py",
        "Host Node-01 Node-05 Node-06",
        "    User root",
        f'    IdentityFile "{id_file}"',
        "    IdentitiesOnly yes",
        "    StrictHostKeyChecking no",
        "    UserKnownHostsFile /dev/null",
        "    LogLevel ERROR",
        "    ServerAliveInterval 20",
        "    ServerAliveCountMax 6",
        "    ConnectTimeout 20",
        "",
    ]
    for nid, info in nodes_state["nodes"].items():
        wss_url = info.get("wss_url")
        secret = info.get("secret")
        if not wss_url or not secret:
            continue
        proxy_cmd = (
            f'"{wst_exe}" client --log-lvl OFF '
            f'--dns-resolver "dns+https://1.1.1.1?sni=cloudflare-dns.com" '
            f'--dns-resolver "system://0.0.0.0" '
            f"-P {secret} -L stdio://127.0.0.1:2222 {wss_url}"
        )
        blocks.extend(
            [
                f"Host {nid}",
                "    HostName 127.0.0.1",
                "    Port 2222",
                f"    ProxyCommand {proxy_cmd}",
                "",
            ]
        )
    SSH_CONFIG_PATH.write_text("\n".join(blocks), encoding="utf-8", newline="\n")


def run_ssh_command(node_id: str, remote_cmd: str, timeout: int = 45) -> Tuple[int, str, str]:
    clean_cmd = remote_cmd.replace("\r\n", "\n").replace("\r", "\n")
    cmd = [
        "ssh",
        "-n",  # fable: never read the (possibly invalid) inherited stdin of a detached daemon
        "-o", "BatchMode=yes",
        "-F",
        str(SSH_CONFIG_PATH),
        "-T",
        node_id,
        clean_cmd,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    return res.returncode, res.stdout, res.stderr


def deploy_node_stack(node_id: str) -> None:
    """
    Restore /opt/svp_stack on a reconnected Colab node, preferring precompiled
    artifacts/g6k_m144_so.tar.gz (with MADV_HUGEPAGE madvise x2 + MD5 verification)
    over on-site nvcc/g++ recompilation whenever host CPU ISA flags match.
    """
    import hashlib

    artifacts_dir = ROOT_DIR / "artifacts"
    tools_dir = ROOT_DIR / "tools"

    print(f"[{node_id}] 1/4 Unpacking colab_sm80_cuda13_bundle.tar.gz + restore_env.sh + psutil/scipy...", flush=True)
    init_cmd = (
        "if [ -d /mnt/local-scratch ]; then "
        "mkdir -p /mnt/local-scratch/svp_stack /mnt/local-scratch/svp_work && "
        "ln -sfn /mnt/local-scratch/svp_stack /opt/svp_stack && "
        "ln -sfn /mnt/local-scratch/svp_work /opt/svp_work; "
        "else mkdir -p /opt/svp_stack /opt/svp_work; fi && "
        "if [ ! -x /usr/local/bin/uv ]; then "
        "curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh >/dev/null 2>&1; fi && "
        "export PATH=/usr/local/bin:$PATH && export DEBIAN_FRONTEND=noninteractive && "
        "apt-get update -qq >/dev/null 2>&1 && "
        "apt-get install -y -qq libgmp-dev libmpfr-dev libqd-dev >/dev/null 2>&1 && "
        "tar -xzf - -C /opt/svp_stack && bash /opt/svp_stack/restore_env.sh && "
        "uv pip install --python /opt/svp_stack/venv/bin/python psutil scipy >/dev/null 2>&1"
    )
    subprocess.run(
        ["ssh", "-F", str(SSH_CONFIG_PATH), "-T", node_id, init_cmd],
        input=(artifacts_dir / "colab_sm80_cuda13_bundle.tar.gz").read_bytes(),
        check=True,
        timeout=360,
    )

    print(f"[{node_id}] 2/4 Applying g6k_max144_src_patch.tar.gz (MAX_SIEVING_DIM=144 + MADV_HUGEPAGE)...", flush=True)
    rc_isa = subprocess.run(
        [
            "ssh",
            "-F",
            str(SSH_CONFIG_PATH),
            "-T",
            node_id,
            "tar -xzf - -C /opt/svp_stack && "
            "grep -m1 -oE 'avx512[a-z_0-9]*|avx2|fma|bmi2' /proc/cpuinfo | sort -u > /tmp/host_cpu_flags && "
            "if comm -23 /opt/svp_stack/g6k-gpu/.build_cpu_flags /tmp/host_cpu_flags | grep -q .; then "
            "echo ISA_MISMATCH; else echo ISA_OK; fi",
        ],
        input=(artifacts_dir / "g6k_max144_src_patch.tar.gz").read_bytes(),
        capture_output=True,
        check=True,
        timeout=60,
    )
    isa_status = rc_isa.stdout.decode("utf-8", "replace").strip().splitlines()[-1]

    if isa_status == "ISA_OK" and (artifacts_dir / "g6k_m144_so.tar.gz").exists():
        print(f"[{node_id}] 3/4 Installing precompiled g6k_m144_so.tar.gz (THP madvise=2) & verifying MD5...", flush=True)
        r_so = subprocess.run(
            [
                "ssh",
                "-F",
                str(SSH_CONFIG_PATH),
                "-T",
                node_id,
                "tar -xzf - -C /opt/svp_stack/g6k-gpu && cd /opt/svp_stack/g6k-gpu && "
                "md5sum kernel/libG6K.so g6k/siever.cpython-311-x86_64-linux-gnu.so "
                "g6k/siever_params.cpython-311-x86_64-linux-gnu.so && "
                "echo MADVISE_COUNT=$(grep -ac madvise kernel/libG6K.so)",
            ],
            input=(artifacts_dir / "g6k_m144_so.tar.gz").read_bytes(),
            capture_output=True,
            check=True,
            timeout=90,
        )
        so_out = r_so.stdout.decode("utf-8", "replace")
        for rel_p, exp_md5 in EXPECTED_M144_SO_MD5.items():
            assert exp_md5 in so_out, f"[{node_id}] {rel_p} MD5 mismatch:\n{so_out}"
        assert "MADVISE_COUNT=2" in so_out, f"[{node_id}] libG6K.so missing madvise:\n{so_out}"
        print(f"[{node_id}] Verified precompiled THP binaries:\n{so_out.strip()}", flush=True)
    else:
        print(f"[{node_id}] 3/4 CPU ISA mismatch ({isa_status}); compiling patched MADV_HUGEPAGE source (-j12)...", flush=True)
        rc_b, out_b, err_b = run_ssh_command(
            node_id,
            "bash -lc 'source /opt/svp_stack/activate.sh && cd /opt/svp_stack/g6k-gpu && "
            "make -C kernel clean >/dev/null 2>&1 && make -C kernel -j12 && "
            "python setup.py build_ext --inplace >/dev/null && "
            "cp -f /tmp/host_cpu_flags .build_cpu_flags && "
            "echo MADVISE_COUNT=$(grep -ac madvise kernel/libG6K.so)'",
            timeout=360,
        )
        if rc_b != 0 or "MADVISE_COUNT=0" in out_b:
            raise RuntimeError(f"[{node_id}] Fallback source build failed: {out_b}\n{err_b}")

    print(f"[{node_id}] 4/4 Installing svp_scan_small_p & remote solver tools (MD5 verified)...", flush=True)
    subprocess.run(
        [
            "ssh",
            "-F",
            str(SSH_CONFIG_PATH),
            "-T",
            node_id,
            "mkdir -p /opt/svp_stack/local/bin /opt/svp_stack/tools /opt/svp_work && "
            "cat > /opt/svp_stack/local/bin/svp_scan_small_p && chmod +x /opt/svp_stack/local/bin/svp_scan_small_p",
        ],
        input=(artifacts_dir / "svp_scan_small_p").read_bytes(),
        check=True,
        timeout=60,
    )
    for fn in ("remote_gpu_solver.py", "remote_seed_scout.py", "remote_fast_blitz.py"):
        raw = (tools_dir / fn).read_bytes()
        exp = hashlib.md5(raw).hexdigest()
        r_t = subprocess.run(
            [
                "ssh",
                "-F",
                str(SSH_CONFIG_PATH),
                "-T",
                node_id,
                f"cat > /opt/svp_stack/tools/{fn} && md5sum /opt/svp_stack/tools/{fn}",
            ],
            input=raw,
            capture_output=True,
            check=True,
            timeout=30,
        )
        got = r_t.stdout.decode("utf-8", "replace").strip()
        assert got.startswith(exp), f"[{node_id}] {fn} MD5 mismatch: {got} != {exp}"
        print(f"[{node_id}] OK {got}", flush=True)


def audit_single_node(node_id: str) -> Tuple[str, Dict[str, Any]]:
    probe_script = (
        "echo '===BOOT_UTC==='; cat /opt/svp_node/boot_utc.txt 2>/dev/null || date -u +'%Y-%m-%dT%H:%M:%SZ'; "
        "echo '===GPU==='; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader; "
        "nvidia-smi | head -n 4; "
        "echo '===CPU==='; lscpu | grep -E 'Model name|CPU\\(s\\)|Thread|Core|Socket'; "
        "echo '===RAM_MB==='; free -m; "
        "echo '===DISK==='; df -h"
    )
    try:
        rc, out, err = run_ssh_command(node_id, probe_script, timeout=45)
        return node_id, {
            "ok": rc == 0,
            "returncode": rc,
            "stdout": out.strip(),
            "stderr": err.strip(),
            "verified_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
    except Exception as exc:
        return node_id, {
            "ok": False,
            "returncode": -1,
            "stdout": "",
            "stderr": str(exc),
            "verified_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }


def register_tokens(raw_text: str, verify: bool = True) -> int:
    ensure_local_ed25519_key()
    ensure_local_wstunnel()
    secrets_map = load_or_create_secrets()

    if NODES_JSON.exists():
        state = json.loads(NODES_JSON.read_text(encoding="utf-8"))
    else:
        generate_oneliners()
        state = json.loads(NODES_JSON.read_text(encoding="utf-8"))

    matches = TOKEN_RE.findall(raw_text)
    if not matches:
        print("[ERROR] No valid SVP_TUNNEL|Node-XX|wss://...|secret tokens found in input!", file=sys.stderr)
        return 1

    registered_ids: List[str] = []
    for node_id, wss_url, secret in matches:
        if wss_url.startswith("http://"):
            wss_url = "ws://" + wss_url[len("http://") :]
        elif wss_url.startswith("https://"):
            wss_url = "wss://" + wss_url[len("https://") :]
        state["nodes"][node_id]["wss_url"] = wss_url
        state["nodes"][node_id]["secret"] = secret
        state["nodes"][node_id]["status"] = "tunnel_registered"
        state["nodes"][node_id]["registered_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        secrets_map[node_id] = secret
        registered_ids.append(node_id)

    SECRETS_JSON.write_text(json.dumps(secrets_map, indent=2), encoding="utf-8")
    state["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    NODES_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    write_ssh_config(state)
    print(f"[OK] Registered {len(registered_ids)} node(s): {', '.join(registered_ids)} -> {NODES_JSON}")

    if not verify:
        return 0

    return verify_nodes(registered_ids)


def verify_nodes(target_nodes: List[str] | None = None) -> int:
    state = json.loads(NODES_JSON.read_text(encoding="utf-8"))
    if target_nodes is None:
        target_nodes = [
            nid for nid, info in state["nodes"].items() if info.get("wss_url")
        ]
    if not target_nodes:
        print("[WARN] No nodes have wss_url configured yet.", file=sys.stderr)
        return 1

    print(f"[INFO] Auditing {len(target_nodes)} node(s) concurrently via SSH over WebSocket...")
    all_ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(audit_single_node, nid) for nid in target_nodes]
        for fut in concurrent.futures.as_completed(futures):
            nid, res = fut.result()
            print(f"\n==================== {nid} (ok={res['ok']}) ====================")
            if res["ok"]:
                print(res["stdout"])
                state["nodes"][nid]["status"] = "online_verified"
                state["nodes"][nid]["last_hardware_audit"] = res["stdout"]
                state["nodes"][nid]["verified_at_utc"] = res["verified_at_utc"]
                # Extract boot_utc if present
                m_boot = re.search(r"===BOOT_UTC===\s*(\S+)", res["stdout"])
                if m_boot:
                    state["nodes"][nid]["colab_boot_utc"] = m_boot.group(1)
            else:
                all_ok = False
                state["nodes"][nid]["status"] = "connection_failed"
                print(res["stderr"], file=sys.stderr)

    state["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    NODES_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="SVP Challenge 3-Node Colab SSH Tunnel Controller.")
    parser.add_argument("--print-commands", action="store_true", help="Generate 3 single-line Colab paste commands")
    parser.add_argument("--register", type=str, default=None, help="Register pasted SVP_TUNNEL token line(s)")
    parser.add_argument("--verify-all", action="store_true", help="Concurrently audit all registered nodes")
    parser.add_argument("--node", type=str, default=None, help="Target node ID (Node-01 / Node-05 / Node-06)")
    parser.add_argument("--cmd", type=str, default=None, help="Execute non-interactive SSH command on --node")
    parser.add_argument("--timeout", type=int, default=60, help="SSH command timeout in seconds")
    args = parser.parse_args()

    if args.print_commands:
        cmds = generate_oneliners()
        for nid in ["Node-01", "Node-05", "Node-06"]:
            print(f"### {nid} ({NODE_SPECS[nid]['alias']} - {NODE_SPECS[nid]['expected_gpu']})")
            print(cmds[nid])
            print()
        return 0

    if args.register:
        return register_tokens(args.register, verify=True)

    if args.verify_all:
        return verify_nodes()

    if args.node and args.cmd:
        rc, out, err = run_ssh_command(args.node, args.cmd, timeout=args.timeout)
        if out:
            sys.stdout.write(out)
        if err:
            sys.stderr.write(err)
        return rc

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
