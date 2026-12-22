#!/usr/bin/env bash
#SBATCH --job-name=extract_pusht_objmask
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=6:00:00
set -euo pipefail

# Copy of a dataset with per-object segmentation masks + boxes added
# (scripts/data/extract_pusht_bboxes.py). Args: <source .lance> <output name> [options].
# Writes and archives on $SLURM_TMPDIR, then copies the .tar.gz and collection JSON to DEST_DIR.
#   cluv submit mila scripts/cluv/extract_pusht_bboxes.sbatch -- \
#     /network/scratch/o/ozgur.aslan/le-wm/datasets/overhead_rgb_noisy_replay_100k.lance \
#     overhead_rgb_noisy_replay_100k_objmask
# Also saves $DEST_DIR/$NAME.png (scripts/visualization/show_object_masks.py, VIZ_ROWS frames, default 8).
SOURCE="${1:?Pass the source .lance dataset as the first argument}"
NAME="${2:?Pass the output dataset name (no .lance) as the second argument}"
shift 2
DEST_DIR=/network/scratch/o/ozgur.aslan/le-wm/datasets
PROJECT_DIR="$PWD"
[[ ! -e "$DEST_DIR/$NAME.lance.tar.gz" ]] || { echo "$DEST_DIR/$NAME.lance.tar.gz exists" >&2; exit 1; }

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

"$VENV_PATH/bin/python" "$PROJECT_DIR/scripts/visualization/show_object_masks.py" \
  --dataset "$NAME.lance" --out "$NAME.png" --rows "${VIZ_ROWS:-8}"

tar -czf "$NAME.lance.tar.gz" "$NAME.lance" "${NAME}_episodes.lance"
cp "$NAME.collection.json" "$NAME.lance.tar.gz" "$NAME.png" "$DEST_DIR/"
echo "Copied $NAME to $DEST_DIR"
