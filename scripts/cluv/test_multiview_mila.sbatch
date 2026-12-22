#!/usr/bin/env bash
#SBATCH --job-name=test_multiview
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=0:45:00
set -euo pipefail

# Multi-view pipeline check on Mila (real ManiSkill + GPU rendering):
#   1. pytest: multi-view model, extra_views wrapper, rerender --add-column, object masks
#   2. rerender --add-column pixels_base on the first ROWS rows of the overhead dataset
#   3. scripts/plan/smoke_multiview.py: real env with extra_views, tiny model + planning
#      cost on real frames, and the step-2 dataset re-checked against its saved states
# Outputs (env_views.png, dataset_views.png, the small dataset) go to
# $SCRATCH/le-wm/multiview_smoke/<job id>/.
#   cluv submit mila scripts/cluv/test_multiview_mila.sbatch
SOURCE="${SOURCE:-/network/scratch/o/ozgur.aslan/le-wm/datasets/overhead_rgb_noisy_replay_100k.lance}"
ROWS="${ROWS:-200}"
OUT="/network/scratch/o/ozgur.aslan/le-wm/multiview_smoke/${SLURM_JOB_ID}"
PROJECT_DIR="$PWD"

module load cuda/12.6.0/cudnn/9.3
module load anaconda/3
VENV_PATH="${VENV_PATH:-/network/scratch/o/ozgur.aslan/le-wm/.swm}"
source "$VENV_PATH/bin/activate"
export OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="$HOME/git/mani-exps/.local-vulkan/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export STABLEWM_HOME=/network/scratch/o/ozgur.aslan/le-wm
PY="$VENV_PATH/bin/python"
# pytest goes to a job-local dir if the venv lacks it (the shared venv is left as is).
if ! "$PY" -c 'import pytest' 2>/dev/null; then
  "$PY" -m pip install -q --target "$SLURM_TMPDIR/pylib" pytest
  export PYTHONPATH="$SLURM_TMPDIR/pylib:${PYTHONPATH:-}"
fi
mkdir -p "$OUT"

echo "== 1. pytest"
"$PY" -m pytest -q -p no:cacheprovider \
  tests/wm/test_lewm_multiview.py tests/envs/test_maniskill_extra_views.py \
  tests/data/test_rerender_pusht_dataset.py tests/data/test_objects.py \
  tests/wm/test_lewm.py tests/wm/test_lewm_proprio.py

echo "== 2. rerender --add-column pixels_base ($ROWS rows)"
cd "$SLURM_TMPDIR"
"$PY" -u "$PROJECT_DIR/scripts/data/rerender_pusht_dataset.py" \
  --source "$SOURCE" --output mv_test.lance --camera-fov 1.0 \
  --add-column pixels_base --limit "$ROWS"

echo "== 3. smoke_multiview"
cd "$PROJECT_DIR"
# Separate processes: GPU PhysX (dataset) cannot start after CPU PhysX (env).
"$PY" -u scripts/plan/smoke_multiview.py --out "$OUT" --checks env,model
"$PY" -u scripts/plan/smoke_multiview.py --out "$OUT" --checks dataset \
  --dataset "$SLURM_TMPDIR/mv_test.lance"

cp -r "$SLURM_TMPDIR"/mv_test.lance "$SLURM_TMPDIR"/mv_test_episodes.lance \
  "$SLURM_TMPDIR"/mv_test.collection.json "$OUT/"
echo "All multi-view checks passed; outputs in $OUT"
