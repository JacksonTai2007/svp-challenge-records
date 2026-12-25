#!/usr/bin/env python3
"""fable_deploy_robust.py NODE -- drop-in for bootstrap_colab_node.deploy_node_stack that survives tunnel drops:
   artifacts go up with scp (retried), the long unpack/restore runs inside tmux on the node and is polled for a done
   marker, then the src patch, precompiled .so (MD5 verified, MADVISE_COUNT=2) and the solver tools are installed."""
import hashlib, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SSHCFG = str(ROOT / "cluster" / "ssh_config")
node = sys.argv[1]
def ssh(cmd, timeout=120):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "-F", SSHCFG, "-T", node, cmd],
                       capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout, r.stderr
def scp(local, remote, tries=4):
    for i in range(tries):
        r = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "-F", SSHCFG, str(local), f"{node}:{remote}"],
                           capture_output=True, text=True, timeout=600)
        if r.returncode == 0:
            return
        print(f"  scp {Path(local).name} attempt {i+1} failed: {r.stderr.strip()[:120]}", flush=True); time.sleep(15)
    raise SystemExit(f"scp failed for {local}")
def md5(p): return hashlib.md5(Path(p).read_bytes()).hexdigest()
art = ROOT / "artifacts"; tools = ROOT / "tools"
t0 = time.time()
print(f"[{node}] 0/4 layout + uploads", flush=True)
rc, out, err = ssh("if [ -d /mnt/local-scratch ]; then mkdir -p /mnt/local-scratch/svp_stack /mnt/local-scratch/svp_work && ln -sfn /mnt/local-scratch/svp_stack /opt/svp_stack && ln -sfn /mnt/local-scratch/svp_work /opt/svp_work; else mkdir -p /opt/svp_stack /opt/svp_work; fi; mkdir -p /tmp/svp_deploy; readlink -f /opt/svp_stack")
assert rc == 0, err; print("  stack dir:", out.strip(), flush=True)
scp(art / "colab_sm80_cuda13_bundle.tar.gz", "/tmp/svp_deploy/bundle.tgz")
scp(art / "g6k_max144_src_patch.tar.gz", "/tmp/svp_deploy/srcpatch.tgz")
scp(art / "g6k_m144_so.tar.gz", "/tmp/svp_deploy/m144so.tgz")
scp(art / "svp_scan_small_p", "/tmp/svp_deploy/svp_scan_small_p")
for fn in ("remote_gpu_solver.py", "remote_seed_scout.py", "remote_fast_blitz.py"):
    scp(tools / fn, f"/tmp/svp_deploy/{fn}")
print(f"  uploads done in {time.time()-t0:.0f} s", flush=True)
print(f"[{node}] 1/4 unpack bundle + restore_env + psutil/scipy (inside tmux, polled)", flush=True)
step1 = ("export PATH=/usr/local/bin:$PATH; export DEBIAN_FRONTEND=noninteractive; "
         "if [ ! -x /usr/local/bin/uv ]; then curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh >/dev/null 2>&1; fi; "
         "apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq libgmp-dev libmpfr-dev libqd-dev >/dev/null 2>&1; "
         "tar -xzf /tmp/svp_deploy/bundle.tgz -C /opt/svp_stack && bash /opt/svp_stack/restore_env.sh && "
         "uv pip install --python /opt/svp_stack/venv/bin/python psutil scipy >/dev/null 2>&1 && touch /tmp/svp_deploy/step1.done || touch /tmp/svp_deploy/step1.failed")
rc, out, err = ssh("rm -f /tmp/svp_deploy/step1.done /tmp/svp_deploy/step1.failed; tmux kill-session -t =svp_deploy 2>/dev/null; "
                   f"tmux new-session -d -s svp_deploy \"bash -c '{step1}' > /tmp/svp_deploy/step1.log 2>&1\"; echo started")
assert rc == 0 and "started" in out, (out, err)
for i in range(60):
    time.sleep(10)
    rc, out, err = ssh("ls /tmp/svp_deploy/step1.done /tmp/svp_deploy/step1.failed 2>/dev/null; tail -c 300 /tmp/svp_deploy/step1.log 2>/dev/null", timeout=40)
    if "step1.done" in out: break
    if "step1.failed" in out: raise SystemExit("step1 failed:\n" + out)
else:
    raise SystemExit("step1 timeout")
print(f"  step1 done at {time.time()-t0:.0f} s", flush=True)
print(f"[{node}] 2/4 src patch + ISA check", flush=True)
rc, out, err = ssh("tar -xzf /tmp/svp_deploy/srcpatch.tgz -C /opt/svp_stack && grep -m1 -oE 'avx512[a-z_0-9]*|avx2|fma|bmi2' /proc/cpuinfo | sort -u > /tmp/host_cpu_flags && "
                   "if comm -23 /opt/svp_stack/g6k-gpu/.build_cpu_flags /tmp/host_cpu_flags | grep -q .; then echo ISA_MISMATCH; else echo ISA_OK; fi")
isa = out.strip().splitlines()[-1] if out.strip() else "?"
print("  ISA:", isa, flush=True)
assert isa == "ISA_OK", f"ISA mismatch -> needs source build: {out} {err}"
print(f"[{node}] 3/4 precompiled m144 .so + MD5", flush=True)
rc, out, err = ssh("tar -xzf /tmp/svp_deploy/m144so.tgz -C /opt/svp_stack/g6k-gpu && cd /opt/svp_stack/g6k-gpu && "
                   "md5sum kernel/libG6K.so g6k/siever.cpython-311-x86_64-linux-gnu.so g6k/siever_params.cpython-311-x86_64-linux-gnu.so && echo MADVISE_COUNT=$(grep -ac madvise kernel/libG6K.so)")
for exp in ("f489242dbae9176b34b3df82aca9419e", "2335fbbe98d73ba77202b0789b7aae47", "993e2c9915246998ecffa94a15cf2676"):
    assert exp in out, f".so MD5 mismatch:\n{out}\n{err}"
assert "MADVISE_COUNT=2" in out, out
print("  " + out.strip().replace("\n", " | "), flush=True)
print(f"[{node}] 4/4 tools", flush=True)
rc, out, err = ssh("mkdir -p /opt/svp_stack/local/bin /opt/svp_stack/tools /opt/svp_work && cp -f /tmp/svp_deploy/svp_scan_small_p /opt/svp_stack/local/bin/ && chmod +x /opt/svp_stack/local/bin/svp_scan_small_p && "
                   "cp -f /tmp/svp_deploy/remote_gpu_solver.py /tmp/svp_deploy/remote_seed_scout.py /tmp/svp_deploy/remote_fast_blitz.py /opt/svp_stack/tools/ && "
                   "md5sum /opt/svp_stack/tools/remote_gpu_solver.py /opt/svp_stack/tools/remote_seed_scout.py /opt/svp_stack/tools/remote_fast_blitz.py /opt/svp_stack/local/bin/svp_scan_small_p")
for fn in ("remote_gpu_solver.py", "remote_seed_scout.py", "remote_fast_blitz.py"):
    assert md5(tools / fn) in out, f"{fn} md5 mismatch: {out} {err}"
assert md5(art / "svp_scan_small_p") in out, out
print("  tools OK", flush=True)
rc, out, err = ssh("source /opt/svp_stack/activate.sh && python -c 'import g6k, fpylll, numpy; print(\"import OK\", g6k.__file__)' 2>&1 | tail -n 1")
print("  venv check:", out.strip()[:160], err.strip()[:120], flush=True)
print(f"[{node}] DEPLOY OK in {time.time()-t0:.0f} s", flush=True)
