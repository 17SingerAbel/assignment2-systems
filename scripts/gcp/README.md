# GCP GPU box for CS336 a2

One VM, created once, **stopped whenever unused**. A stopped VM bills only its
disk (100GB balanced); GPU/CPU billing stops. Starting it again keeps the
installed environment, so day-to-day use is `up` → work → `down`.

```
scripts/gcp/
  config.sh          # all knobs: project, zone, machine, GPU, spot, caps
  gcp.sh             # entry point (runs on your laptop)
  vm_bootstrap.sh    # runs on the VM once: driver check, uv env, idle guard
  idle_shutdown.sh   # runs on the VM every 5 min: power off when idle
```

## Cost guards (three layers)

| Layer | What stops the VM | Covers |
|---|---|---|
| `gcp.sh down` | you / the agent at end of session | normal case |
| idle guard (systemd timer on VM) | no ssh connection, GPU < 5%, no repo process for `IDLE_MINUTES` (30) | forgot to stop |
| `--max-run-duration` (`MAX_RUN`, 4h) | GCP itself, per start | guard broken / runaway job |
| Billing budget alert | **does not stop anything**, only emails | visibility |

Spot VMs are cheaper but may be preempted (stopped, disk kept). Benchmarks
are short and rerunnable, so that's fine; set `PROVISIONING=STANDARD` if spot
capacity is never available.

## One-time setup (you)

1. Install gcloud CLI: https://cloud.google.com/sdk/docs/install (Debian/Ubuntu apt repo).
2. `gcloud init` → log in, create/select a project.
3. Billing: link a billing account. **Free-trial accounts can't use GPUs** —
   activate the full (paid) account; trial credit still applies.
4. `gcloud services enable compute.googleapis.com`
5. Budget: Console → Billing → Budgets & alerts → $400, alerts at 25/50/75/90%.
6. GPU quota: Console → IAM & Admin → Quotas, request
   - `GPUs (all regions)` ≥ 2
   - in your region: `NVIDIA L4 GPUs` ≥ 2 (or `Preemptible NVIDIA L4 GPUs` for spot)
   Approval can take minutes to days.
7. Edit `config.sh`: set `PROJECT`. Then
   - `./scripts/gcp/gcp.sh zones`  → pick a ZONE that has the GPU
   - `./scripts/gcp/gcp.sh images` → set `IMAGE_FAMILY` (driver ≥ 580 for torch 2.11/cu130)

## Create + bootstrap (agent, after you confirm)

```bash
./scripts/gcp/gcp.sh create      # creates VM, writes ssh alias, waits for ssh
./scripts/gcp/gcp.sh bootstrap   # syncs code, uv sync, checks GPU, installs idle guard
./scripts/gcp/gcp.sh down
```

## Day to day

```bash
./scripts/gcp/gcp.sh up                       # start, refresh ssh alias, sync code, show GPUs
./scripts/gcp/gcp.sh run "uv run python -m cs336_systems.allreduce_benchmark --backend nccl --world-sizes 2"
./scripts/gcp/gcp.sh pull                     # VM reports/ -> local reports/remote/
./scripts/gcp/gcp.sh down                     # pull + stop
./scripts/gcp/gcp.sh status
```

VS Code: after `up`, connect Remote-SSH to host `cs336-gpu.<zone>.<project>`
(alias written by `gcloud compute config-ssh`).

`sync` pushes the local working tree (uncommitted edits included) with rsync;
it never touches `reports/` on the VM, and `pull` writes VM results to
`reports/remote/` so local results are never overwritten.

## Rules for the agent

- `create`, `delete`, changing machine/GPU type: ask the user every time.
- `up` / `down` / `run` / `pull`: allowed if the user granted standing permission.
- Always end a GPU session with `down` and state that the VM is stopped.
