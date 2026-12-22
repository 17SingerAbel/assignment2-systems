#!/usr/bin/env bash
# Runs ON the VM once (via `gcp.sh bootstrap`). Idempotent: safe to rerun.
set -euo pipefail
REMOTE_DIR="${REMOTE_DIR:-~/assignment2-systems}"
REMOTE_DIR="${REMOTE_DIR/#\~/$HOME}"
IDLE_MINUTES="${IDLE_MINUTES:-30}"

echo "== GPU / driver check"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if (( drv < 580 )); then
  echo "WARNING: driver $drv < 580; torch 2.11 cu130 wheels will not see the GPU."
  echo "         Recreate with a newer IMAGE_FAMILY or pin a cu12x torch build."
fi

echo "== uv"
if ! command -v uv >/dev/null && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "== python env"
cd "$REMOTE_DIR"
uv sync
uv run python -c "import torch; print('torch', torch.__version__, 'cuda ok:', torch.cuda.is_available(), 'gpus:', torch.cuda.device_count())"

echo "== idle guard (stop VM after ${IDLE_MINUTES} idle minutes)"
sudo install -m 755 /tmp/idle_shutdown.sh /usr/local/bin/idle_shutdown.sh
sudo tee /etc/systemd/system/idle-shutdown.service >/dev/null <<EOF
[Unit]
Description=Stop VM when idle
[Service]
Type=oneshot
Environment=IDLE_MINUTES=${IDLE_MINUTES}
ExecStart=/usr/local/bin/idle_shutdown.sh
EOF
sudo tee /etc/systemd/system/idle-shutdown.timer >/dev/null <<'EOF'
[Unit]
Description=Check idleness every 5 minutes
[Timer]
OnBootSec=10min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now idle-shutdown.timer
systemctl list-timers idle-shutdown.timer --no-pager
echo "bootstrap done"
