#!/usr/bin/env bash
# Submit the sched_n100 eval of one checkpoint on Mila (run on a login node; used by
# scripts/cluv/watch_evals_mila.sh):  bash scripts/cluv/eval_checkpoint_mila.sh <run dir> <epoch>
# Submits one sched_n100 eval array for that checkpoint: goal offsets 10/15/20/25 (one task each,
# horizons 1-5 in parallel), CEM, n=100, same settings as the earlier chained evals.
# Optional: EVAL_DIR=<name> (folder under $L/evals, default sched_n100) and extra Hydra overrides
# for eval_wm.py after the epoch, e.g. the oracle planning cost (scripts/plan/pose_probe.py):
#   EVAL_DIR=oracle_cost bash scripts/cluv/eval_checkpoint_mila.sh <run dir> 20 \
#     objective=pose_probe objective.probe_path=$L/pose_probes/<run>/<label>_both.pt
# EVAL_AFTER=<job id>: start only after that job has ended (afterany). Chain arrays with it so at
# most 4 eval tasks run at once (each array has <= 4 tasks); the job id is printed on stdout.
# EVAL_DEPENDENCY=<slurm dependency>: used instead of EVAL_AFTER's, e.g. afterok:<train job>,afterany:<eval>
# to queue the eval of a run that is still training (pass HISTORY_LEN then: no config.yaml yet).
set -euo pipefail
RUN_DIR=$1
EPOCH=$2
shift 2
L=${L:-/network/scratch/o/ozgur.aslan/le-wm}
GPU=${EVAL_GPU:-l40s}
# Camera variant: DATASET (training dataset name, no .lance) and EVAL_CONFIG. Runs trained on
# basecam_* datasets: DATASET=basecam_fov1_noisy_replay_100k EVAL_CONFIG=maniskill_basecam.
DATASET=${DATASET:-overhead_rgb_noisy_replay_100k}
EVAL_CONFIG=${EVAL_CONFIG:-maniskill_overhead}
# Expert goals: a frozen cache tar (top-level expert_goal_cache/) is copied to each job;
# without one, goals are built in a shared per-config dir (the cache key includes the camera,
# so caches never mix). Freeze a complete dir with:
#   tar -cf $L/expert_goal_cache_<config>.tar -C $L --transform 's,^expert_goal_cache_<config>,expert_goal_cache,' expert_goal_cache_<config>
CACHE_TAR=$L/expert_goal_cache_$EVAL_CONFIG.tar
# Multi-view overhead evals share the overhead goals: extra camera views are kept out of the
# goal cache key (ManiSkillSWMEnv.goal_cache_env_kwargs).
[[ "$EVAL_CONFIG" == maniskill_overhead || "$EVAL_CONFIG" == maniskill_overhead_multiview ]] && CACHE_TAR=$L/expert_goal_cache.tar
if [[ -f "$CACHE_TAR" ]]; then
  export EXPERT_CACHE_TAR=$CACHE_TAR
else
  export EXPERT_CACHE_DIR=$L/expert_goal_cache_$EVAL_CONFIG; mkdir -p "$EXPERT_CACHE_DIR"
fi
# Planning history = the run's training history (wm.history_size in its config.yaml), unless set.
HISTORY_LEN=${HISTORY_LEN:-$(awk '/^wm:/{w=1;next} w&&/^[^ ]/{exit} w&&$1=="history_size:"{print $2;exit}' "$RUN_DIR/config.yaml" 2>/dev/null || true)}
export HISTORY_LEN=${HISTORY_LEN:-1}
# Action block = the run's training frameskip (data.dataset.frameskip). The planning lookahead
# (5..25 env steps) and the replanning interval (every 5 env steps) stay the same in env steps:
# frameskip 5 -> horizons 1..5 blocks, replan every block; frameskip 1 -> horizons 5..25, replan every 5.
FRAMESKIP=$(grep -m1 -E '^[[:space:]]+frameskip:[[:space:]]*[0-9]+' "$RUN_DIR/config.yaml" 2>/dev/null | awk '{print $2}' || true)
FRAMESKIP=${FRAMESKIP:-5}
(( 25 % FRAMESKIP == 0 && 5 % FRAMESKIP == 0 )) || { echo "unsupported frameskip $FRAMESKIP" >&2; exit 1; }
# Subsets (e.g. to rerun cells that timed out): EVAL_HORIZON_STEPS (lookahead in env steps, multiples
# of 5), EVAL_GOALS (goal offsets; one array task each), EVAL_TIME (per task).
EVAL_HORIZON_STEPS=${EVAL_HORIZON_STEPS:-5 10 15 20 25}
EVAL_GOALS=${EVAL_GOALS:-10 15 20 25}
read -ra _goals <<< "$EVAL_GOALS"
for st in $EVAL_HORIZON_STEPS; do (( st % 5 == 0 )) || { echo "horizon $st is not a multiple of 5 env steps" >&2; exit 1; }; done
HORIZONS=$(for st in $EVAL_HORIZON_STEPS; do printf '%d ' $(( st / FRAMESKIP )); done)
PLAN_ARGS=(plan_config.action_block="$FRAMESKIP" plan_config.receding_horizon=$(( 5 / FRAMESKIP )))
# Results go to <eval dir>_h<horizon in blocks>: keep other frameskips out of sched_n100_h*.
DEFAULT_EVAL_DIR=sched_n100; (( FRAMESKIP == 5 )) || DEFAULT_EVAL_DIR=sched_n100_fs$FRAMESKIP
cd "$(dirname "$0")/../.."
DEPENDENCY=${EVAL_DEPENDENCY:-${EVAL_AFTER:+afterany:$EVAL_AFTER}}
CHECKPOINTS="$RUN_DIR/weights_epoch_$EPOCH.pt" GOAL_OFFSETS="$EVAL_GOALS" \
VENV_TAR=$L/swm_venv.tar DATASET_TAR=$L/datasets/$DATASET.lance.tar.gz \
EVAL_SAVE_DIR=$L/evals/${EVAL_DIR:-$DEFAULT_EVAL_DIR} HORIZON="${HORIZONS% }" CEM_ONLY=1 NUM_EVAL=100 PARALLEL_HORIZONS=1 \
EVAL_CONFIG=$EVAL_CONFIG DATASET_NAME=$DATASET.lance \
sbatch --parsable ${DEPENDENCY:+--dependency=$DEPENDENCY} --array=0-$(( ${#_goals[@]} - 1 )) --partition=long --gres=gpu:$GPU:1 --cpus-per-task=10 --mem=32G --time=${EVAL_TIME:-3:00:00} \
  --job-name="eval-${EVAL_DIR:+$EVAL_DIR-}$(basename "$RUN_DIR")-e$EPOCH" \
  slurm_scripts/eval_vision_lewm.sbatch solver.batch_size=100 ++save_videos=false "${PLAN_ARGS[@]}" "$@"  # Mila copy (gitignored, not synced)
