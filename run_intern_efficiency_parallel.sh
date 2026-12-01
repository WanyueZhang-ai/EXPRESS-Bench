#!/usr/bin/env bash
# Start the three Intern-Decision conditions not covered by the running GPU 0 job.
set -Eeuo pipefail

cd "$(dirname "$0")"
source /ssd/wyzhang/miniconda3/etc/profile.d/conda.sh
conda activate express-intern

MODE="${1:---start}"
case "$MODE" in
  --start|--resume|--dry-run) ;;
  *) echo "Usage: bash $0 [--start|--resume|--dry-run]" >&2; exit 2 ;;
esac

GPU_VLM="${GPU_VLM:-1}"
GPU_OBJECTS="${GPU_OBJECTS:-2}"
GPU_DIRECT="${GPU_DIRECT:-3}"
INDICES="experiment_result/eff_image10_detailed/selected_indices.json"
LOG_DIR="experiment_result/parallel_launcher_logs"

[[ -f "$INDICES" ]] || { echo "Missing $INDICES" >&2; exit 1; }
[[ -d data/hm3d && -d data/episode ]] || {
  echo "Missing data/hm3d or data/episode" >&2; exit 1;
}
for gpu in "$GPU_VLM" "$GPU_OBJECTS" "$GPU_DIRECT"; do
  [[ "$gpu" =~ ^[0-9]+$ ]] || { echo "Invalid GPU id: $gpu" >&2; exit 2; }
done
[[ "$GPU_VLM" != "$GPU_OBJECTS" && "$GPU_VLM" != "$GPU_DIRECT" &&
   "$GPU_OBJECTS" != "$GPU_DIRECT" ]] || {
  echo "Each condition needs a different GPU" >&2; exit 2;
}

names=(vlm_state decision_objects direct_actions)
configs=(config_vlm_state config_decision_objects config_direct_actions)
gpus=("$GPU_VLM" "$GPU_OBJECTS" "$GPU_DIRECT")
outputs=(
  experiment_result/eff_vlm_state10_detailed
  experiment_result/eff_objects10_detailed
  experiment_result/eff_direct_actions10_detailed
)

# Validate all three outputs before launching any worker.
for i in 0 1 2; do
  if [[ "$MODE" == --resume ]]; then
    [[ -f "${outputs[$i]}/manifest.json" ]] || {
      echo "Cannot resume ${names[$i]}: missing ${outputs[$i]}/manifest.json" >&2
      exit 1
    }
  elif [[ "$MODE" == --start && -e "${outputs[$i]}" ]]; then
    echo "Output already exists: ${outputs[$i]}; use --resume after its worker stops" >&2
    exit 1
  fi
done

if [[ "$MODE" != --dry-run ]]; then
  python -c 'import habitat_sim, quaternion; from transformers import Qwen3_5ForConditionalGeneration'
  mkdir -p "$LOG_DIR"
fi

pids=()
for i in 0 1 2; do
  args=(
    python -u Jev_scripts/run_parallel.py
    --cfg-file "InternDecision_scripts/${configs[$i]}.yaml"
    --num-gpus 1 --gpus "${gpus[$i]}"
    --indices-file "$INDICES"
    --efficiency-mode detailed
    --output-dir "${outputs[$i]}"
  )
  [[ "$MODE" == --resume ]] && args+=(--resume)
  printf '%s on GPU %s: ' "${names[$i]}" "${gpus[$i]}"
  printf '%q ' "${args[@]}"
  printf '\n'
  if [[ "$MODE" != --dry-run ]]; then
    PYTHONUNBUFFERED=1 "${args[@]}" >"$LOG_DIR/${names[$i]}.log" 2>&1 &
    pids+=("$!")
  fi
done

[[ "$MODE" == --dry-run ]] && exit 0

failed=0
for i in 0 1 2; do
  if wait "${pids[$i]}"; then
    echo "${names[$i]} completed"
  else
    echo "${names[$i]} failed; see $LOG_DIR/${names[$i]}.log" >&2
    failed=1
  fi
done
exit "$failed"
