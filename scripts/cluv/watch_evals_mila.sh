#!/usr/bin/env bash
# Submit evals of training runs' epoch checkpoints as soon as they are saved.
# Run on a Mila login node, in tmux, from the repository root:
#   bash scripts/cluv/watch_evals_mila.sh <train job id> [<train job id> ...]
#   EPOCHS="5 10 15 16 17 18 19 20" (default)  POLL_SECONDS=120
#   Runs trained on basecam_fov1_* data: DATASET=basecam_fov1_noisy_replay_100k EVAL_CONFIG=maniskill_basecam
#   (passed through to eval_checkpoint_mila.sh)
#   EVAL_SPLITS="5 10;15;20 25": one eval array per ';'-separated group of horizons (env steps,
#   EVAL_HORIZON_STEPS of each submission); empty (default) = one array with the script's default horizons.
#   Every eval array is chained (afterany) on the previous one, so at most one 4-task array runs at a
#   time; EVAL_AFTER=<job id> chains the first one on an existing job (e.g. after a watcher restart).
#   EVAL_AFTER=auto: every submission waits for the newest eval-* job in your queue at that moment, so a
#   second watcher (or a manual eval loop) joins the existing chain instead of starting a parallel one.
# For each job, the run dir is $L/checkpoints/*_<job id>. Each listed weights_epoch_N.pt is
# handed to scripts/cluv/eval_checkpoint_mila.sh once complete (size unchanged for 30 s;
# torch.save is not atomic). A marker .eval_submitted_N in the run dir prevents repeats, also
# when the watcher is restarted. A job is done when all its epochs are submitted, or when it
# has left the queue (after a last pass). The watcher exits when every job is done.
set -euo pipefail
cd "$(dirname "$0")/../.."
L=${LEWM_ROOT:-/network/scratch/o/ozgur.aslan/le-wm}
EPOCHS=${EPOCHS:-5 10 15 16 17 18 19 20}
POLL_SECONDS=${POLL_SECONDS:-120}
(( $# )) || { echo "usage: $0 <train job id> [...]" >&2; exit 1; }

log() { echo "$(date '+%F %T') $*"; }

# Id of the last eval array submitted (the next one waits for it). A file, because
# submit_ready runs in a command-substitution subshell.
LAST_FILE=$(mktemp); trap 'rm -f "$LAST_FILE"' EXIT
AUTO_AFTER=0
if [[ "${EVAL_AFTER:-}" == auto ]]; then AUTO_AFTER=1; EVAL_AFTER=; fi
echo "${EVAL_AFTER:-}" > "$LAST_FILE"

# Newest eval array job of this user still in the queue (empty if none). %F is the array job id:
# running array tasks get their own, newer job ids (%A), which are not the end of the chain.
newest_eval() {
  squeue -u "$USER" -h -o '%F %j' 2>/dev/null | awk '$2 ~ /^eval-/ {print $1}' | sort -n | tail -1
}
IFS=';' read -r -a SPLITS <<< "${EVAL_SPLITS:-}"
(( ${#SPLITS[@]} )) || SPLITS=("")

# Submits one eval array of epoch $2 of run $1 with horizons $3 (empty: default), chained.
submit_eval() {
  local id after
  after=$(cat "$LAST_FILE")
  if (( AUTO_AFTER )); then
    local newest; newest=$(newest_eval)
    [[ -n "$newest" ]] && after=$newest
  fi
  id=$(EVAL_AFTER="$after" EVAL_HORIZON_STEPS="${3:-${EVAL_HORIZON_STEPS:-}}" \
       bash scripts/cluv/eval_checkpoint_mila.sh "$1" "$2") || return 1
  echo "$id" > "$LAST_FILE"
  echo "$id"
}

# Prints the run dir of a job (empty until the job has created it).
run_dir() { compgen -G "$L/checkpoints/*_$1" | head -1 || true; }

# Submits ready epochs of one run; prints how many listed epochs are still unsubmitted.
submit_ready() {
  local dir=$1 e f size left=0 id
  for e in $EPOCHS; do
    [[ -e "$dir/.eval_submitted_$e" ]] && continue
    f="$dir/weights_epoch_$e.pt"
    if [[ -s "$f" ]] && size=$(stat -c %s "$f") && sleep "${SETTLE_SECONDS:-30}" && [[ "$(stat -c %s "$f")" == "$size" ]]; then
      local i ok=1 marker
      for i in "${!SPLITS[@]}"; do
        marker="$dir/.eval_submitted_${e}_$i"
        (( ${#SPLITS[@]} == 1 )) && marker="$dir/.eval_submitted_$e"
        [[ -e "$marker" ]] && continue
        if id=$(submit_eval "$dir" "$e" "${SPLITS[$i]}"); then
          touch "$marker"
          log "$(basename "$dir") epoch $e horizons ${SPLITS[$i]:-default} -> eval $id" >&2
        else
          ok=0; break
        fi
      done
      if (( ok )); then
        touch "$dir/.eval_submitted_$e"
        continue
      fi
      log "$(basename "$dir") epoch $e: eval submission failed, retrying" >&2
    fi
    left=$((left + 1))
  done
  echo "$left"
}

job_queued() {  # a failed squeue (controller timeout) counts as still queued
  local out
  out=$(squeue -h -j "$1" -o %i 2>/dev/null) || return 0
  [[ -n "$out" ]]
}

declare -A DONE=()
while (( ${#DONE[@]} < $# )); do
  for job in "$@"; do
    [[ -n "${DONE[$job]:-}" ]] && continue
    queued=0; job_queued "$job" && queued=1  # before the pass, so a last pass follows the job's end
    dir=$(run_dir "$job")
    left=all  # no run dir yet
    [[ -n "$dir" ]] && left=$(submit_ready "$dir")
    if [[ -n "$dir" && "$left" == 0 ]]; then
      DONE[$job]=1; log "job $job: all epochs submitted"
    elif (( ! queued )); then
      DONE[$job]=1; log "job $job left the queue; $left listed epoch(s) never saved or submitted"
    fi
  done
  (( ${#DONE[@]} < $# )) && sleep "$POLL_SECONDS"
done
log "done"
