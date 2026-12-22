# GCP settings for the CS336 a2 GPU box. Sourced by gcp.sh.
# Edit these once; everything else reads from here.

PROJECT="${GCP_PROJECT:-CHANGE_ME}"     # gcloud projects list
ZONE="${GCP_ZONE:-us-central1-a}"       # must have the GPU type below (gcp.sh zones)
VM="${GCP_VM:-cs336-gpu}"

# --- Hardware -------------------------------------------------------------
# Option A (default): G2 + 2x L4 (24GB each, Ada, native bf16). GPU count is
#   fixed by the machine type: g2-standard-24 = 2 GPUs, g2-standard-48 = 4.
# Option B (cheaper, older): N1 + T4 (16GB, Turing, no fast bf16):
#   MACHINE=n1-standard-8; GPU_TYPE=nvidia-tesla-t4; GPU_COUNT=2
MACHINE="${GCP_MACHINE:-g2-standard-24}"
GPU_TYPE="${GCP_GPU_TYPE:-nvidia-l4}"
GPU_COUNT="${GCP_GPU_COUNT:-2}"

# SPOT = much cheaper, can be preempted (VM is STOPPED, disk kept). Fine for
# short benchmarks. Set to STANDARD if spot capacity is never available.
PROVISIONING="${GCP_PROVISIONING:-SPOT}"

# Hard cap per start: the VM stops itself after this long no matter what.
MAX_RUN="${GCP_MAX_RUN:-4h}"

# Idle guard (installed on the VM): stop after this many idle minutes.
IDLE_MINUTES="${GCP_IDLE_MINUTES:-30}"

# --- Disk / image ---------------------------------------------------------
# Stopped VM still pays for its disk. 100GB balanced is enough for uv env +
# CUDA image; don't grow it unless needed.
DISK_GB="${GCP_DISK_GB:-100}"
DISK_TYPE="pd-balanced"
# Deep Learning VM image with NVIDIA driver. torch 2.11 (cu130 wheels) needs
# driver >= 580. Check current families with:  ./scripts/gcp/gcp.sh images
IMAGE_PROJECT="deeplearning-platform-release"
IMAGE_FAMILY="${GCP_IMAGE_FAMILY:-CHANGE_ME}"

# --- Sync -----------------------------------------------------------------
REMOTE_DIR="~/assignment2-systems"
