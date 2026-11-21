#!/bin/bash
# Sourced by both state-conditioned submission entry points.
init_state_submission_guard() {
  submission_lock="$1"
  if ! mkdir "$submission_lock" 2>/dev/null; then
    echo "Refusing duplicate submission: $submission_lock (inspect jobs.tsv and queue)" >&2
    return 1
  fi
  submission_jobs="$submission_lock/jobs.tsv"
  printf 'stage\tjob_id\n' > "$submission_jobs"
  printf 'reserved=%s\n' "$(date --iso-8601=seconds)" > "$submission_lock/status.txt"
}

submit_state_stage() {
  local stage="$1" job_id
  shift
  if ! job_id="$("$@")"; then
    printf 'submission_failed=%s\n' "$stage" >> "$submission_lock/status.txt"
    echo "Stopped submitting; retain lock and inspect $submission_jobs before retrying" >&2
    return 1
  fi
  job_id="${job_id%%;*}"
  if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
    printf 'ambiguous_sbatch=%s\n' "$job_id" >> "$submission_lock/status.txt"
    return 1
  fi
  printf '%s\t%s\n' "$stage" "$job_id" >> "$submission_jobs"
  printf '%s' "$job_id"
}
