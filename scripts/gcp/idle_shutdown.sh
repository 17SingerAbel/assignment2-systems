#!/usr/bin/env bash
# Runs ON the VM every 5 min (systemd timer). Powers off when nothing has
# been happening for IDLE_MINUTES. A guest poweroff puts a GCE VM in
# TERMINATED (= stopped): GPU/CPU billing ends, disk is kept.
#
# "Busy" means any of:
#   * an interactive ssh session (you or VS Code Remote-SSH is connected)
#   * any GPU above 5% utilization
#   * a process started from the repo (e.g. a nohup'd benchmark, no ssh attached).
#     (Not "any python": DLVM images run Jupyter etc. as python services.)
set -euo pipefail
IDLE_MINUTES="${IDLE_MINUTES:-30}"
STAMP=/run/last_activity   # tmpfs: cleared on boot, so a stale stamp can't kill a fresh start

busy=0
# established TCP on :22 covers both terminals and VS Code Remote-SSH (which
# has no tty, so `who` would miss it)
ss -Htn state established '( sport = :22 )' | grep -q . && busy=1
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits \
    | awk '$1 > 5 {f=1} END {exit !f}' && busy=1
fi
pgrep -f 'assignment2-systems' >/dev/null 2>&1 && busy=1 || true

now=$(date +%s)
if (( busy )) || [[ ! -f $STAMP ]]; then
  echo "$now" > "$STAMP"
  exit 0
fi

idle_min=$(( (now - $(cat "$STAMP")) / 60 ))
logger -t idle-shutdown "idle for ${idle_min} min (limit ${IDLE_MINUTES})"
if (( idle_min >= IDLE_MINUTES )); then
  logger -t idle-shutdown "powering off"
  rm -f "$STAMP"
  /sbin/shutdown -h now
fi
