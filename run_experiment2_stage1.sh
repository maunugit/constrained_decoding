#!/usr/bin/env bash
# Experiment 2, Stage 1 (Qwen2.5-7B, laptop): the final overnight runs.
#
#   - each requested level (L1 and/or L2) on the five flat puzzles  (~8-9 h each)
#   - then L0 (valid-action list + feedback) on hard_planning_flat     (~1.5-2 h),
#     only if it has not been run before
#   All levels include environment feedback after failed attempts.
#
# Usage (plugged in, lid open):   ./run_experiment2_stage1.sh L1 L2
#                                  ./run_experiment2_stage1.sh L1       (one level only)
# Requires a clean Git worktree (final-run provenance) and the pinned 7B GGUF.
# Outputs go to logs/ (gitignored) so the worktree stays clean for the second
# run; afterwards copy logs/final_experiment2 into artifacts/ (manifests use
# relative paths, so the folders can be moved).
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL_LOCAL_PATH:-models/Qwen2.5-7B-Instruct-Q4_K_M.gguf}"
EXPECTED_SHA="65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423"
OUT="logs/final_experiment2"
NOTE="${EXPERIMENT_HARDWARE_NOTE:-MacBook Air M4, 10-core CPU / 8-core GPU, 16 GB, Metal}"

[ -f "$MODEL" ] || { echo "Model not found: $MODEL"; exit 1; }
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  echo "Git worktree is not clean. Commit (or ignore) all changes first:"; git status --short; exit 1
fi
echo "Verifying model checksum..."
[ "$(shasum -a 256 "$MODEL" | cut -d' ' -f1)" = "$EXPECTED_SHA" ] || { echo "Model SHA-256 mismatch"; exit 1; }

LEVELS=("$@")
[ ${#LEVELS[@]} -gt 0 ] || { echo "Give the levels to run, e.g.: $0 L1 L2"; exit 1; }
for lvl in "${LEVELS[@]}"; do
  [[ "$lvl" == L1 || "$lvl" == L2 ]] || { echo "Unknown level: $lvl (use L1 and/or L2)"; exit 1; }
done
# L0 (hard_planning_flat) runs only once; skip it if it already exists in logs/ or artifacts/.
RUN_L0=1
[ -e "$OUT/stage1_qwen2.5_7b_L0" ] || [ -e "artifacts/final_experiment2/stage1_qwen2.5_7b_L0" ] && RUN_L0=0
for lvl in "${LEVELS[@]}"; do
  for d in "$OUT/stage1_qwen2.5_7b_$lvl" "artifacts/final_experiment2/stage1_qwen2.5_7b_$lvl"; do
    [ -e "$d" ] && { echo "Refusing to overwrite existing $d"; exit 1; }
  done
done
mkdir -p "$OUT"
LOG="$OUT/stage1_console_$(date -u +%Y%m%dT%H%M%SZ).log"
echo "Commit: $(git rev-parse HEAD)  |  console log: $LOG"

run() {  # $1 = variant, $2 = puzzle selection, $3 = output dir
  MODEL_LOCAL_PATH="$MODEL" EXPERIMENT_HARDWARE_NOTE="$NOTE" \
  caffeinate -ims .venv/bin/python run_experiment.py \
    --prompt-variant "$1" --puzzle "$2" --episodes 20 --model-seed 10000 \
    --output-dir "$3" --require-clean --hardware-note "$NOTE"
}

{
  for lvl in "${LEVELS[@]}"; do
    echo "=== $(date) | $lvl, all five flat puzzles ==="
    run "$lvl" all_flat "$OUT/stage1_qwen2.5_7b_$lvl"
  done
  if [ "$RUN_L0" = 1 ]; then
    echo "=== $(date) | L0, hard_planning_flat ==="
    run L0 hard_planning_flat "$OUT/stage1_qwen2.5_7b_L0"
  else
    echo "=== L0 already exists; skipped ==="
  fi
  echo "=== $(date) | Stage 1 finished. Next: cp -R $OUT artifacts/ ==="
} 2>&1 | grep --line-buffered -v -E "^(llama|ggml|load|print_info|init|graph|sched|set_)" | tee "$LOG"
