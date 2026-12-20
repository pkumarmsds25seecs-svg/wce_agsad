#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/_cfg.sh"
echo "Config: $CONFIG | runs dir: $RUNS_DIR | teacher: T_$BEST_TEACHER_MODE"

echo "=== Week 2: Distillation Matrix (E2, E3, E4) using T_${BEST_TEACHER_MODE} ==="
for FOLD in "${FOLDS[@]}"; do
  TEACHER_CKPT="${RUNS_DIR}/T_${BEST_TEACHER_MODE}_fold${FOLD}_seed42/final.pt"
  if [[ ! -f "$TEACHER_CKPT" ]]; then
    echo "ERROR: Missing teacher checkpoint ${TEACHER_CKPT}. Run scripts/run_week1.sh first." >&2
    exit 1
  fi
  for SEED in "${SEEDS[@]}"; do
    for EXP in E2 E3 E4; do
      RUN_NAME="${EXP}_fold${FOLD}_seed${SEED}"
      if ! skip_if_done "$RUN_NAME"; then
        python scripts/train_student.py --config "$CONFIG" --exp "$EXP" --fold "$FOLD" --seed "$SEED" --teacher-ckpt "$TEACHER_CKPT"
      fi
    done
  done
done

echo "=== Week 2: Fold-0 Component Ablations (E4_no_attn, E4_no_cbkl) ==="
TEACHER_F0="${RUNS_DIR}/T_${BEST_TEACHER_MODE}_fold0_seed42/final.pt"
for EXP in E4_no_attn E4_no_cbkl; do
  RUN_NAME="${EXP}_fold0_seed42"
  if ! skip_if_done "$RUN_NAME"; then
    python scripts/train_student.py --config "$CONFIG" --exp "$EXP" --fold 0 --seed 42 --teacher-ckpt "$TEACHER_F0"
  fi
done

python scripts/aggregate_results.py --config "$CONFIG" --runs-dir "$RUNS_DIR"
echo "Week 2 complete!"
