#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=24:00:00

# Dreamer 4 training through cluv; same setup as train_vision_lewm.sbatch.
#   cluv submit mila scripts/cluv/train_dreamer4.sbatch --gpus=a100l:1 -- \
#     --config=dreamer4_lewm_tokenizer \
#     --dataset=overhead_rgb_noisy_replay_100k.lance.tar.gz \
#     --run-name=d4_lewm_tok <hydra overrides...>
# Stage 2: --config=dreamer4_lewm ... tokenizer_ckpt=<stage-1 run>_<job>/weights_epoch_20.pt
# The recipe lives in the config (scripts/train/config/dreamer4_lewm*.yaml).
# --script=robojepa trains scripts/train/robojepa.py instead (config
# robojepa_lewm; its encoder_ckpt defaults to
# $SCRATCH/le-wm/vjepa2_1_vitb_dist_vitG_384.pt).
# The run lands in $SCRATCH/le-wm/checkpoints/<run-name>_<job id>.

set -euo pipefail

DATASET_ARCHIVE=""
RUN_NAME="dreamer4"
CONFIG_NAME="dreamer4_lewm"
SCRIPT="dreamer4"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config=*) CONFIG_NAME="${1#*=}"; shift ;;
    --dataset=*) DATASET_ARCHIVE="${1#*=}"; shift ;;
    --run-name=*) RUN_NAME="${1#*=}"; shift ;;
    --script=*) SCRIPT="${1#*=}"; shift ;;
    *) break ;;
  esac
done
DATASET_ARCHIVE="${DATASET_ARCHIVE:?Pass --dataset=<archive in \$SCRATCH/le-wm/cluv_data>}"
DATASET_SOURCE="$SCRATCH/le-wm/cluv_data/$DATASET_ARCHIVE"

mkdir -p "$SLURM_TMPDIR/datasets"
tar -xf "$DATASET_SOURCE" -C "$SLURM_TMPDIR/datasets"
DATASET_NAME="${DATASET_ARCHIVE%.tar.gz}"

export LOCAL_DATASET_DIR="$SLURM_TMPDIR"
export WANDB_DIR="$SCRATCH"
export HF_HOME="$SCRATCH/huggingface"
# LPIPS loads torchvision's AlexNet weights from here (download once if offline).
export TORCH_HOME="$SCRATCH/torch_cache"
export SPT_CACHE_DIR="$SCRATCH/le-wm"
export STABLEWM_HOME="$SCRATCH/le-wm"

RUN_NAME="${RUN_NAME}_${SLURM_JOB_ID}"
# Private venv per job (see train_vision_lewm.sbatch).
export UV_PROJECT_ENVIRONMENT="${SLURM_TMPDIR:?}/venv"
# Python of the job venv: uv prefers its own managed interpreters (e.g. a 3.10 in
# ~/.local/share/uv/python) over the system 3.11 the shared .venv and the offline uv cache use;
# without the pin, offline nodes (rorqual) fail to find e.g. the cp310 torch wheel.
export UV_PYTHON="${UV_PYTHON:-3.11}"
uv run --extra train --extra data python "scripts/train/${SCRIPT}.py" \
  --config-name="$CONFIG_NAME" \
  data.dataset.name="$DATASET_NAME" \
  output_model_name="$RUN_NAME" \
  subdir="$RUN_NAME" \
  ckpt_path="${CKPT_PATH:-null}" \
  wandb.enabled=true \
  "$@"
