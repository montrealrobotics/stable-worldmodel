#!/usr/bin/env bash
# h2 evals of the multi-view ablation (scripts/cluv/submit_multiview_ablation.sh) on Mila; run on a
# login node:  RUNS="<run dir names>" bash scripts/cluv/eval_multiview_ablation_mila.sh
# Each run's latest weights_epoch_N.pt (refuses N < EPOCHS unless FORCE=1), planning horizon 2
# (10 env steps), goal offsets 10/15/20/25 = one 4-task array per run, results in
# $L/evals/sched_n100_h2 like every earlier eval. Arrays are chained (afterany) so at most 4 eval
# tasks run at once; EVAL_AFTER=<job id> starts the chain after an existing eval job.
# Multi-view runs use EVAL_CONFIG=maniskill_overhead_multiview (renders the base camera too) and
# the overhead expert goal cache; single-view runs the plain overhead eval.
set -euo pipefail
cd "$(dirname "$0")/../.."
L=/network/scratch/o/ozgur.aslan/le-wm
EPOCHS=${EPOCHS:-10}
MV_DATASET=${MV_DATASET:-mv_overhead_basecam_noisy_replay_100k}
SV_DATASET=${SV_DATASET:-overhead_rgb_noisy_replay_100k}
after=${EVAL_AFTER:-}
for run in ${RUNS:?Set RUNS to the run dir names printed by submit_multiview_ablation.sh}; do
  dir=$L/checkpoints/$run
  epoch=$(ls "$dir"/weights_epoch_*.pt 2>/dev/null | sed -E 's/.*weights_epoch_([0-9]+)\.pt/\1/' | sort -n | tail -1)
  [[ -n "$epoch" ]] || { echo "$run: no weights_epoch_*.pt in $dir" >&2; exit 1; }
  if (( epoch < EPOCHS )) && [[ -z "${FORCE:-}" ]]; then
    echo "$run: latest checkpoint is epoch $epoch < $EPOCHS (still training?); FORCE=1 to eval it" >&2; exit 1
  fi
  if grep -q 'MultiView' "$dir/config.yaml"; then
    cfg=maniskill_overhead_multiview; data=$MV_DATASET
  else
    cfg=maniskill_overhead; data=$SV_DATASET
  fi
  after=$(EVAL_AFTER=$after EVAL_CONFIG=$cfg DATASET=$data EVAL_HORIZON_STEPS=10 \
    bash scripts/cluv/eval_checkpoint_mila.sh "$dir" "$epoch")
  echo "$run epoch $epoch ($cfg): eval job $after"
done
