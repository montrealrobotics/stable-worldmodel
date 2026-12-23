#!/usr/bin/env bash
# h2 evals of the multi-view ablation (scripts/cluv/submit_multiview_ablation.sh) on Mila; run on a
# login node:  RUNS="<run dir names>" bash scripts/cluv/eval_multiview_ablation_mila.sh
# Planning horizon 2 (10 env steps), goal offsets 10/15/20/25 = one 4-task array per run, results
# in $L/evals/sched_n100_h2 like every earlier eval. Arrays are chained (afterany) so at most 4 eval
# tasks run at once; EVAL_AFTER=<job id> starts the chain after an existing eval job.
# Multi-view runs use EVAL_CONFIG=maniskill_overhead_multiview (renders the base camera too) and
# the overhead expert goal cache; single-view runs the plain overhead eval.
#   Finished runs (default): each run's latest weights_epoch_N.pt (refuses N < EPOCHS unless FORCE=1).
#   PENDING=1: queue the evals of runs that are still training (submit_multiview_ablation.sh does
#     this): run names end in _<train job id>; each eval waits for its training job (afterok) and
#     uses weights_epoch_$EPOCHS.pt, planning history HISTORY_LEN (default 1 = the training
#     sbatch's wm.history_size). A failed training job cancels its eval (kill_invalid_depend).
#   EPOCH=N: eval weights_epoch_N.pt of every run instead of the latest (must exist unless PENDING),
#     e.g. compare all arms at the same epoch of the same schedule.
set -euo pipefail
cd "$(dirname "$0")/../.."
L=${L:-/network/scratch/o/ozgur.aslan/le-wm}
export L
EPOCHS=${EPOCHS:-10}
MV_DATASET=${MV_DATASET:-mv_overhead_basecam_noisy_replay_100k}
SV_DATASET=${SV_DATASET:-overhead_rgb_noisy_replay_100k}
after=${EVAL_AFTER:-}
for run in ${RUNS:?Set RUNS to the run dir names printed by submit_multiview_ablation.sh}; do
  dir=$L/checkpoints/$run
  dependency=${after:+afterany:$after}
  if [[ -n "${PENDING:-}" ]]; then
    train_job=${run##*_}
    [[ "$train_job" =~ ^[0-9]+$ ]] || { echo "$run: no _<train job id> suffix" >&2; exit 1; }
    epoch=${EPOCH:-$EPOCHS}
    dependency=afterok:$train_job${dependency:+,$dependency}
    export HISTORY_LEN=${HISTORY_LEN:-1}
    [[ "$run" == *_base_* ]] && multiview="" || multiview=1
  else
    if [[ -n "${EPOCH:-}" ]]; then
      epoch=$EPOCH
      [[ -f "$dir/weights_epoch_$epoch.pt" ]] || { echo "$run: no weights_epoch_$epoch.pt in $dir" >&2; exit 1; }
    else
      epoch=$(ls "$dir"/weights_epoch_*.pt 2>/dev/null | sed -E 's/.*weights_epoch_([0-9]+)\.pt/\1/' | sort -n | tail -1)
      [[ -n "$epoch" ]] || { echo "$run: no weights_epoch_*.pt in $dir" >&2; exit 1; }
    fi
    if [[ -z "${EPOCH:-}" ]] && (( epoch < EPOCHS )) && [[ -z "${FORCE:-}" ]]; then
      echo "$run: latest checkpoint is epoch $epoch < $EPOCHS (still training?); FORCE=1 to eval it" >&2; exit 1
    fi
    grep -q 'MultiView' "$dir/config.yaml" && multiview=1 || multiview=""
  fi
  if [[ -n "$multiview" ]]; then
    cfg=maniskill_overhead_multiview; data=$MV_DATASET
  else
    cfg=maniskill_overhead; data=$SV_DATASET
  fi
  after=$(EVAL_DEPENDENCY=$dependency EVAL_CONFIG=$cfg DATASET=$data EVAL_HORIZON_STEPS=10 \
    bash scripts/cluv/eval_checkpoint_mila.sh "$dir" "$epoch")
  echo "$run epoch $epoch ($cfg): eval job $after${dependency:+ (after $dependency)}"
done
