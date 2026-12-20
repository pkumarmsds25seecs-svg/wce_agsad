#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/_cfg.sh"
echo "Config: $CONFIG | runs dir: $RUNS_DIR | teacher: T_$BEST_TEACHER_MODE"

echo "=== Week 1: Teachers (T_frozen vs T_lpft) ==="
for FOLD in "${FOLDS[@]}"; do
  for MODE in frozen lpft; do
    RUN_NAME="T_${MODE}_fold${FOLD}_seed42"
    if ! skip_if_done "$RUN_NAME"; then
      python scripts/train_teacher.py --config "$CONFIG" --mode "$MODE" --fold "$FOLD" --seed 42
    fi
  done
done

echo "=== Week 1: Student Baselines (E0, E1) ==="
for FOLD in "${FOLDS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    for EXP in E0 E1; do
      RUN_NAME="${EXP}_fold${FOLD}_seed${SEED}"
      if ! skip_if_done "$RUN_NAME"; then
        python scripts/train_student.py --config "$CONFIG" --exp "$EXP" --fold "$FOLD" --seed "$SEED"
      fi
    done
  done
done

echo ""
echo "Week 1 complete. Week 2 will distil from T_${BEST_TEACHER_MODE} (training.teacher_mode) on both folds."
echo "teacher_selection.json files report clean/shifted internal-val scores for reference only."
