#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/_cfg.sh"
echo "Config: $CONFIG | runs dir: $RUNS_DIR | teacher: T_$BEST_TEACHER_MODE"

TEACHER_F0="${RUNS_DIR}/T_${BEST_TEACHER_MODE}_fold0_seed42/final.pt"
if [[ ! -f "$TEACHER_F0" ]]; then
  echo "ERROR: Missing teacher checkpoint ${TEACHER_F0}. Run scripts/run_week1.sh first." >&2
  exit 1
fi

echo "=== Week 3: Augmentation Severity Ablation (Fold 0) ==="
for SEV in light strong; do
  RUN_NAME="E4_fold0_seed42_sev-${SEV}"
  if ! skip_if_done "$RUN_NAME"; then
    python scripts/train_student.py --config "$CONFIG" --exp E4 --fold 0 --seed 42 --teacher-ckpt "$TEACHER_F0" --aug-severity "$SEV"
  fi
done

echo "=== Week 3: Efficiency Profiling & Pointing Game ==="
if [[ ! -f "${RUNS_DIR}/efficiency_profile.json" ]]; then
  python scripts/profile_efficiency.py --config "$CONFIG" --out "${RUNS_DIR}/efficiency_profile.json"
fi

if [[ ! -f "${RUNS_DIR}/pointing_game_fold0.json" ]]; then
  python scripts/eval_pointing_game.py \
    --config "$CONFIG" \
    --student-ckpt "${RUNS_DIR}/E4_fold0_seed42/final.pt" \
    --teacher-ckpt "$TEACHER_F0" \
    --fold 0 \
    --out "${RUNS_DIR}/pointing_game_fold0.json"
fi

python scripts/aggregate_results.py --config "$CONFIG" --runs-dir "$RUNS_DIR"
echo "Week 3 complete!"
