#!/usr/bin/env bash
#SBATCH --job-name=extract_pusht_bboxes
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=6:00:00
set -euo pipefail

# Per-object bounding boxes (+ optional masks) from saved states
# (scripts/data/extract_pusht_bboxes.py). Args: <source .lance> <output name> [options].
# Writes on $SLURM_TMPDIR, then copies the .lance table and JSON to DEST_DIR.
#   cluv submit mila scripts/cluv/extract_pusht_bboxes.sbatch -- \
#     /network/scratch/o/ozgur.aslan/le-wm/datasets/overhead_rgb_noisy_replay_100k.lance \
#     overhead_rgb_noisy_replay_100k_bboxes --limit 20000
SOURCE="${1:?Pass the source .lance dataset as the first argument}"
NAME="${2:?Pass the output name (no .lance) as the second argument}"
shift 2
DEST_DIR=/network/scratch/o/ozgur.aslan/le-wm/datasets
PROJECT_DIR="$PWD"
[[ ! -e "$DEST_DIR/$NAME.lance" ]] || { echo "$DEST_DIR/$NAME.lance exists" >&2; exit 1; }

module load cuda/12.6.0/cudnn/9.3
module load anaconda/3
VENV_PATH=/network/scratch/o/ozgur.aslan/le-wm/.swm
source "$VENV_PATH/bin/activate"
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="$HOME/git/mani-exps/.local-vulkan/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json

cd "$SLURM_TMPDIR"
"$VENV_PATH/bin/python" -u "$PROJECT_DIR/scripts/data/extract_pusht_bboxes.py" \
  --source "$SOURCE" --output "$NAME.lance" "$@"

cp -r "$NAME.lance" "$NAME.json" "$DEST_DIR/"
echo "Copied $NAME to $DEST_DIR"
