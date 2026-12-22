#!/usr/bin/env bash
# One entry point for the cloud GPU box. Run from the repo root.
#
#   Day-to-day:   up | ssh | sync | run "<cmd>" | pull | down | status
#   One-time:     images | zones | create | bootstrap
#   Danger:       delete   (removes VM *and* disk; asks for confirmation)
#
# Cost model: a STOPPED VM costs only its disk. `down` (or the idle guard,
# or MAX_RUN) stops it; `up` starts it again with everything still installed.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=config.sh
source "$HERE/config.sh"

G=(gcloud --project "$PROJECT")
SSH_HOST="$VM.$ZONE.$PROJECT"   # alias written by `gcloud compute config-ssh`

die() { echo "error: $*" >&2; exit 1; }
need_config() {
  [[ "$PROJECT" != CHANGE_ME ]] || die "set PROJECT in scripts/gcp/config.sh"
}

vm_status() {
  "${G[@]}" compute instances describe "$VM" --zone "$ZONE" --format='value(status)' 2>/dev/null || echo "NOT_FOUND"
}

wait_ssh() {
  echo "waiting for ssh..."
  for _ in $(seq 1 40); do
    if ssh -o ConnectTimeout=5 -o BatchMode=yes "$SSH_HOST" true 2>/dev/null; then
      echo "ssh ready"; return 0
    fi
    sleep 5
  done
  die "ssh not ready after ~200s"
}

cmd_images() {
  need_config
  gcloud compute images list --project "$IMAGE_PROJECT" --no-standard-images \
    --filter="family~cu1" --format="table(family, creationTimestamp.date('%Y-%m-%d'))" \
    | sort -u -k1,1 | head -40
  echo "Pick a family whose name mentions a driver >= 580 (e.g. ...-nvidia-580), set IMAGE_FAMILY."
}

cmd_zones() {
  need_config
  "${G[@]}" compute accelerator-types list --filter="name=$GPU_TYPE" --format="value(zone)" | sort
}

cmd_create() {
  need_config
  [[ "$IMAGE_FAMILY" != CHANGE_ME ]] || die "set IMAGE_FAMILY (see: gcp.sh images)"
  [[ "$(vm_status)" == NOT_FOUND ]] || die "VM $VM already exists"
  local extra=()
  if [[ "$PROVISIONING" == SPOT ]]; then
    extra+=(--provisioning-model=SPOT)
  fi
  # GPU VMs can't live-migrate -> maintenance policy must be TERMINATE.
  # termination-action=STOP: preemption / MAX_RUN stop the VM, never delete it.
  "${G[@]}" compute instances create "$VM" \
    --zone "$ZONE" \
    --machine-type "$MACHINE" \
    --accelerator "type=$GPU_TYPE,count=$GPU_COUNT" \
    --maintenance-policy TERMINATE \
    --instance-termination-action STOP \
    --max-run-duration "$MAX_RUN" \
    --image-project "$IMAGE_PROJECT" --image-family "$IMAGE_FAMILY" \
    --boot-disk-size "${DISK_GB}GB" --boot-disk-type "$DISK_TYPE" \
    --metadata install-nvidia-driver=True \
    "${extra[@]}"
  "${G[@]}" compute config-ssh --quiet
  wait_ssh
  echo "created. next: ./scripts/gcp/gcp.sh bootstrap"
}

cmd_up() {
  need_config
  local s; s="$(vm_status)"
  case "$s" in
    RUNNING) echo "already running" ;;
    TERMINATED|STOPPED|SUSPENDED) "${G[@]}" compute instances start "$VM" --zone "$ZONE" ;;
    NOT_FOUND) die "no VM yet: run create" ;;
    *) echo "status $s, trying start anyway"; "${G[@]}" compute instances start "$VM" --zone "$ZONE" ;;
  esac
  # External IP changes on every start -> refresh ~/.ssh/config alias.
  "${G[@]}" compute config-ssh --quiet
  wait_ssh
  cmd_sync
  ssh "$SSH_HOST" nvidia-smi --query-gpu=index,name,memory.total --format=csv
}

cmd_down() {
  need_config
  [[ "$(vm_status)" == RUNNING ]] || { echo "not running ($(vm_status))"; return 0; }
  cmd_pull || echo "warning: pull failed, stopping anyway"
  "${G[@]}" compute instances stop "$VM" --zone "$ZONE"
  echo "stopped. now paying only for the ${DISK_GB}GB disk."
}

cmd_status() {
  need_config
  echo "VM $VM ($ZONE): $(vm_status)"
  "${G[@]}" compute instances describe "$VM" --zone "$ZONE" \
    --format='value(machineType.basename(), scheduling.provisioningModel, lastStartTimestamp)' 2>/dev/null || true
}

# Push local working tree (incl. uncommitted edits) to the VM. Code only:
# no venv, no big artifacts, and don't clobber results the VM produced.
cmd_sync() {
  rsync -az --delete \
    --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' \
    --exclude '*.pickle' --exclude '*.pdf' --exclude '*.png' --exclude '*.nsys-rep' \
    --exclude 'reports/' --exclude '336_a2_test_venv/' \
    "$REPO/" "$SSH_HOST:$REMOTE_DIR/"
  echo "synced code -> $SSH_HOST:$REMOTE_DIR"
}

# Bring results back. VM files go to reports/remote/ so they never overwrite
# local results with the same name.
cmd_pull() {
  mkdir -p "$REPO/reports/remote"
  rsync -az "$SSH_HOST:$REMOTE_DIR/reports/" "$REPO/reports/remote/" || true
  echo "pulled -> reports/remote/"
}

cmd_run() {
  [[ $# -gt 0 ]] || die 'usage: gcp.sh run "<command>"'
  cmd_sync
  # tmux-free and simple: run in the repo dir, stream output, keep a log.
  ssh -t "$SSH_HOST" "cd $REMOTE_DIR && mkdir -p reports && \
    export PATH=\$HOME/.local/bin:\$PATH && ( $* ) 2>&1 | tee -a reports/run.log"
}

cmd_ssh() { ssh "$SSH_HOST" "$@"; }

cmd_bootstrap() {
  cmd_sync
  scp "$HERE/vm_bootstrap.sh" "$HERE/idle_shutdown.sh" "$SSH_HOST:/tmp/"
  ssh -t "$SSH_HOST" "IDLE_MINUTES=$IDLE_MINUTES REMOTE_DIR=$REMOTE_DIR bash /tmp/vm_bootstrap.sh"
}

cmd_delete() {
  need_config
  read -r -p "DELETE VM $VM and its disk? everything on it is lost. type the VM name: " ans
  [[ "$ans" == "$VM" ]] || die "aborted"
  cmd_pull || true
  "${G[@]}" compute instances delete "$VM" --zone "$ZONE" --quiet
}

sub="${1:-}"; shift || true
case "$sub" in
  images|zones|create|up|down|status|sync|pull|run|ssh|bootstrap|delete) "cmd_$sub" "$@" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
