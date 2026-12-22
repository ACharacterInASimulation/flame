#!/usr/bin/env bash
# Run four E0 trials from one calibration stage. Launch with one GPU per task.
set -euo pipefail

data=${1:?Expected a packed data directory}
root=${2:?Expected an output directory}
stage=${3:-depth}
if [[ "$stage" != depth && "$stage" != rate ]]; then
    echo "Expected calibration stage depth or rate" >&2
    exit 1
fi
rank=${SLURM_PROCID:?Launch with srun}
python=${PYTHON:-python3}
if [[ ${SLURM_NTASKS} != 4 || "$rank" -ge 4 ]]; then
    echo "Expected four tasks with one GPU each" >&2
    exit 1
fi

mapfile -t trials < <("$python" -m experiments.prefix_lm.plan_individual --calibration | awk -F '\t' -v stage="$stage" '$1 == stage')
[[ ${#trials[@]} == 4 ]]
IFS=$'\t' read -r _ run width depth hidden ffn residual lr seed steps rest <<< "${trials[$rank]}"
out="$root/$run"
mkdir "$out"
printf '%s\n' "${trials[$rank]}" > "$out/row.tsv"
printf 'start=%s job=%s.%s task=%s host=%s run=%s\n' "$(date -Iseconds)" \
    "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$rank" "$HOSTNAME" "$run" | tee "$out/start.txt"
nvidia-smi --query-gpu=uuid,name --format=csv,noheader > "$out/gpu.txt"
common=(-u -m experiments.prefix_lm.tune_depth --data "$data" --individual --depth "$depth"
    --width "$width" --residual "$residual" --lr "$lr" --seed "$seed")
"$python" "${common[@]}" --steps "$steps" --output "$out/2.5B" > "$out/2.5B.log" 2>&1
printf 'finished 2.5B %s %s\n' "$run" "$(date -Iseconds)"
"$python" "${common[@]}" --steps 19073 --extend-from "$out/2.5B" --output "$out/5B" > "$out/5B.log" 2>&1
printf 'finished 5B %s %s\n' "$run" "$(date -Iseconds)"
