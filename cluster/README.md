# cluster/

Controller-side scripts (Windows/PowerShell + Python 3.12+, OpenSSH client).

| file | purpose |
|---|---|
| `bootstrap_colab_node.py` | generate the per-node Colab one-liner, register `SVP_TUNNEL` tokens into `ssh_config`/`nodes.json`, run remote commands, deploy the stack |
| `fable_deploy_robust.py` | tunnel-drop-tolerant deployment (scp with retries, unpack inside node tmux, MD5-verified binaries) |
| `fable_harvest_launch_v3.sh` | fresh-VM launcher: writes SOLVED flags, starts slots a/b with default target lists |
| `fable_harvest_relaunch4.sh` | retarget one slot at a true seed boundary |
| `fable_stop_at_boundary.sh` | let the running seed finish, then stop a slot |
| `fable_node01_launch_20261224.sh` | example: resume a checkpointed seed with `--resume-mat`, then continue a list |
| `mission_daemon.py` | controller loop: probe, pull candidates/checkpoints, verify, submit, flags |
| `daemon_watchdog.ps1` | Windows scheduled-task body that restarts the daemon when its heartbeat is stale |
| `monitor_tick.py`, other `fable_*` | monitoring and one-off helpers used during the campaign |

Not included (secrets): `nodes.json`, `ssh_config`, `tunnel_secrets.json`, `keys/`. Templates: `nodes.example.json`, `ssh_config.example`.
Binaries not vendored: `wstunnel` v11.1.0 (BSD-3, https://github.com/erebe/wstunnel) and `cloudflared` are downloaded by the bootstrap.
Submission identity comes from the environment: `SVP_PARTICIPANT_NAME`, `SVP_PARTICIPANT_EMAIL`, `SVP_PARTICIPANT_URL`.
