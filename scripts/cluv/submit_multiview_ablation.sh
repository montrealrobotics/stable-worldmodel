#!/usr/bin/env bash
# Multi-view ablation, fast version: 10-epoch runs on Mila (cluv), same recipe as base_s1
# (ResLeWM, no projector/predictor norm, seed 1) but a 10-epoch cosine schedule, so a fresh
# single-view arm is the baseline. Run from the laptop:  bash scripts/cluv/submit_multiview_ablation.sh
# Arms (ARMS="..." to pick):
#   base        single view (overhead), lewm,                     latent 192, SIGReg 0.009
#   mv          two views, lewm_multiview,                        latent 192, SIGReg 0.009
#   mv384       two views, lewm_multiview latent_dim=384,         latent 384, SIGReg 0.009
#   xview384    + cross-view loss, lewm_multiview_xview, 384,     SIGReg 0.009 + cross-view
#   concat      lewm_multiview_xview_concat: latent = per-view embeddings (384), cross-view only
# Compare: mv vs base (second view), xview384 vs mv384 (cross-view loss), concat vs xview384
# (no projector / no SIGReg on the latent). Needs both archives in $L/cluv_data.
# Evals (h2, epoch $EPOCHS) are queued on Mila right after the training jobs (over ssh): each waits
# for its training job (afterok) and the eval arrays are chained (at most 4 eval tasks at once).
# EVALS=0 skips that and prints the command for later; EVAL_AFTER=<job id> chains the evals after
# eval jobs already in the queue.
# AFTER=<job id>: the multi-view arms start only if that job succeeds (afterok), e.g. the rerender
# job that writes the two-view archive; base (overhead data) starts right away. If that job fails,
# Mila's Slurm (DependencyParameters=kill_invalid_depend) cancels the dependent jobs.
set -euo pipefail
cd "$(dirname "$0")/../.."
SEED=${SEED:-1}
EPOCHS=${EPOCHS:-10}
MV_DATA=${MV_DATA:-mv_overhead_basecam_noisy_replay_100k.lance.tar.gz}
SV_DATA=${SV_DATA:-overhead_rgb_noisy_replay_100k.lance.tar.gz}
# GPU type (same as the evals); GPU= (empty) takes any GPU, which on Mila can be an RTX 8000
# (no native bf16: ~2x slower with the bf16-mixed default).
GPU=${GPU-l40s}
GRES=${GPU:+--gpus=$GPU:1}
NORM="model.projector.norm_fn=null model.pred_proj.norm_fn=null"
COMMON="$NORM trainer.max_epochs=$EPOCHS save_epoch_interval=5 seed=$SEED"
MV=model._target_=stable_worldmodel.wm.lewm.LeWMMultiViewRes
declare -A CFG=(
  [base]="--dataset=$SV_DATA --config=lewm model._target_=stable_worldmodel.wm.lewm.ResLeWM loss.sigreg.weight=0.009"
  [mv]="--dataset=$MV_DATA --config=lewm_multiview $MV loss.sigreg.weight=0.009"
  [mv384]="--dataset=$MV_DATA --config=lewm_multiview $MV loss.sigreg.weight=0.009 latent_dim=384"
  [xview384]="--dataset=$MV_DATA --config=lewm_multiview_xview $MV loss.sigreg.weight=0.009 latent_dim=384"
  [concat]="--dataset=$MV_DATA --config=lewm_multiview_xview_concat $MV"
)
RUNS=""
for arm in ${ARMS:-base mv mv384 xview384 concat}; do
  [[ -n "${CFG[$arm]:-}" ]] || { echo "unknown arm $arm" >&2; exit 1; }
  read -ra args <<< "${CFG[$arm]}"
  NAME=mvab${EPOCHS}_${arm}_s$SEED
  DEP=""
  [[ -n "${AFTER:-}" && "${args[0]}" == "--dataset=$MV_DATA" ]] && DEP="--dependency=afterok:$AFTER"
  OUT=$(cluv submit mila scripts/cluv/train_vision_lewm.sbatch --parsable $GRES $DEP \
    --job-name=mvab_$arm -- "${args[0]}" "${args[1]}" --run-name=$NAME "${args[@]:2}" $COMMON | tail -1)
  [[ "$OUT" =~ ^[0-9]+$ ]] || { echo "could not read the job id: $OUT" >&2; exit 1; }
  RUNS+="${NAME}_$OUT "
  echo "$arm ${NAME}_$OUT"
done
EVAL_ENV="RUNS=\"${RUNS% }\" EPOCHS=$EPOCHS"
EVAL_SCRIPT="bash scripts/cluv/eval_multiview_ablation_mila.sh"
if [[ "${EVALS:-1}" == 1 ]]; then
  echo "Queueing the evals on Mila (each after its training job):"
  # cluv submit above synced Mila's checkout to this commit, so the eval scripts are there.
  ${SSH:-ssh} mila "cd ~/git/stable-worldmodel && PENDING=1 ${EVAL_AFTER:+EVAL_AFTER=$EVAL_AFTER }$EVAL_ENV $EVAL_SCRIPT"
else
  EVAL_CMD="cd ~/git/stable-worldmodel && $EVAL_ENV $EVAL_SCRIPT"
  echo "When training has finished, on a Mila login node:"
  echo "  $EVAL_CMD"
fi
