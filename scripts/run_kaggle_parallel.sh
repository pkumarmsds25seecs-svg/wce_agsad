#!/usr/bin/env bash
set -euo pipefail

WEEK=""
CONFIG_ARG="configs/experiments.yaml"
PRUNE_INTERMEDIATE=0
FOLD_MODE="both"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --week)
      WEEK="$2"
      shift 2
      ;;
    --config)
      CONFIG_ARG="$2"
      shift 2
      ;;
    --prune-intermediate)
      PRUNE_INTERMEDIATE=1
      shift
      ;;
    --fold)
      FOLD_MODE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$WEEK" != "1" && "$WEEK" != "2" && "$WEEK" != "3" ]]; then
  echo "Usage: bash scripts/run_kaggle_parallel.sh --week <1|2|3> [--config path.yaml] [--fold 0|1|both] [--prune-intermediate]" >&2
  exit 1
fi

if [[ "$FOLD_MODE" != "both" && "$FOLD_MODE" != "0" && "$FOLD_MODE" != "1" ]]; then
  echo "ERROR: --fold must be 0, 1, or both (got '$FOLD_MODE')" >&2
  exit 1
fi

export CONFIG="$CONFIG_ARG"
source "$(dirname "$0")/_cfg.sh"

mkdir -p "${RUNS_DIR}/_logs"
GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")
echo "=== WCE-AGSAD Runner | Week ${WEEK} | GPUs: ${GPU_COUNT} | Fold mode: ${FOLD_MODE} | Teacher: T_${BEST_TEACHER_MODE} ==="

prune_run() {
  local run_name="$1"
  if [[ "$PRUNE_INTERMEDIATE" -eq 1 ]]; then
    local d="${RUNS_DIR}/${run_name}"
    if [[ -f "${d}/eval_results.json" && -f "${d}/final.pt" ]]; then
      rm -f "${d}/best_lp.pt" "${d}/last_lp.pt" "${d}/best_ft.pt" "${d}/last_ft.pt" \
            "${d}/best_int_val.pt" "${d}/last.pt"
    fi
  fi
}

run_week1_fold() {
  local fold="$1"
  local gpu="$2"
  export CUDA_VISIBLE_DEVICES="$gpu"
  echo "[GPU${gpu}] Week 1 Fold ${fold}: starting teachers T_frozen, T_lpft"
  for MODE in frozen lpft; do
    local run_name="T_${MODE}_fold${fold}_seed42"
    if ! skip_if_done "$run_name"; then
      echo "[GPU${gpu}] Running ${run_name}..."
      python scripts/train_teacher.py --config "$CONFIG" --mode "$MODE" --fold "$fold" --seed 42
    fi
    prune_run "$run_name"
  done

  echo "[GPU${gpu}] Week 1 Fold ${fold}: starting student baselines E0, E1"
  for SEED in "${SEEDS[@]}"; do
    for EXP in E0 E1; do
      local run_name="${EXP}_fold${fold}_seed${SEED}"
      if ! skip_if_done "$run_name"; then
        echo "[GPU${gpu}] Running ${run_name}..."
        python scripts/train_student.py --config "$CONFIG" --exp "$EXP" --fold "$fold" --seed "$SEED"
      fi
      prune_run "$run_name"
    done
  done
  echo "[GPU${gpu}] Week 1 Fold ${fold}: COMPLETE"
}

run_week2_fold() {
  local fold="$1"
  local gpu="$2"
  local include_ablations="$3"
  export CUDA_VISIBLE_DEVICES="$gpu"

  local teacher_ckpt="${RUNS_DIR}/T_${BEST_TEACHER_MODE}_fold${fold}_seed42/final.pt"
  if [[ ! -f "$teacher_ckpt" ]]; then
    echo "ERROR: Missing teacher checkpoint ${teacher_ckpt}. Run Week 1 first." >&2
    return 1
  fi

  echo "[GPU${gpu}] Week 2 Fold ${fold}: starting E2, E3, E4"
  for SEED in "${SEEDS[@]}"; do
    for EXP in E2 E3 E4; do
      local run_name="${EXP}_fold${fold}_seed${SEED}"
      if ! skip_if_done "$run_name"; then
        echo "[GPU${gpu}] Running ${run_name}..."
        python scripts/train_student.py --config "$CONFIG" --exp "$EXP" --fold "$fold" --seed "$SEED" --teacher-ckpt "$teacher_ckpt"
      fi
      prune_run "$run_name"
    done
  done

  if [[ "$include_ablations" -eq 1 && "$fold" -eq 0 ]]; then
    echo "[GPU${gpu}] Week 2 Fold 0: starting component ablations (E4_no_attn, E4_no_cbkl)"
    for EXP in E4_no_attn E4_no_cbkl; do
      local run_name="${EXP}_fold0_seed42"
      if ! skip_if_done "$run_name"; then
        echo "[GPU${gpu}] Running ${run_name}..."
        python scripts/train_student.py --config "$CONFIG" --exp "$EXP" --fold 0 --seed 42 --teacher-ckpt "$teacher_ckpt"
      fi
      prune_run "$run_name"
    done
  fi
  echo "[GPU${gpu}] Week 2 Fold ${fold}: COMPLETE"
}

run_week3_severities() {
  local gpu="$1"
  export CUDA_VISIBLE_DEVICES="$gpu"
  local teacher_f0="${RUNS_DIR}/T_${BEST_TEACHER_MODE}_fold0_seed42/final.pt"
  if [[ ! -f "$teacher_f0" ]]; then
    echo "ERROR: Missing teacher checkpoint ${teacher_f0}." >&2
    return 1
  fi
  for SEV in light strong; do
    local run_name="E4_fold0_seed42_sev-${SEV}"
    if ! skip_if_done "$run_name"; then
      echo "[GPU${gpu}] Running ${run_name}..."
      python scripts/train_student.py --config "$CONFIG" --exp E4 --fold 0 --seed 42 --teacher-ckpt "$teacher_f0" --aug-severity "$SEV"
    fi
    prune_run "$run_name"
  done
  echo "[GPU${gpu}] Week 3 severity ablations: COMPLETE"
}

run_week3_eval_tools() {
  local gpu="$1"
  export CUDA_VISIBLE_DEVICES="$gpu"
  local teacher_f0="${RUNS_DIR}/T_${BEST_TEACHER_MODE}_fold0_seed42/final.pt"
  local student_f0="${RUNS_DIR}/E4_fold0_seed42/final.pt"
  if [[ ! -f "$teacher_f0" ]]; then
    echo "ERROR: Missing teacher checkpoint ${teacher_f0}." >&2
    return 1
  fi
  if [[ ! -f "$student_f0" ]]; then
    echo "ERROR: Missing student checkpoint ${student_f0}. Run Week 2 first." >&2
    return 1
  fi
  if [[ ! -f "${RUNS_DIR}/efficiency_profile.json" ]]; then
    echo "[GPU${gpu}] Running profile_efficiency.py..."
    python scripts/profile_efficiency.py --config "$CONFIG" --out "${RUNS_DIR}/efficiency_profile.json"
  fi
  if [[ ! -f "${RUNS_DIR}/pointing_game_fold0.json" ]]; then
    echo "[GPU${gpu}] Running eval_pointing_game.py..."
    python scripts/eval_pointing_game.py \
      --config "$CONFIG" \
      --student-ckpt "$student_f0" \
      --teacher-ckpt "$teacher_f0" \
      --fold 0 \
      --out "${RUNS_DIR}/pointing_game_fold0.json"
  fi
  echo "[GPU${gpu}] Week 3 efficiency & pointing game: COMPLETE"
}

wait_two_workers() {
  local pid0="$1" log0="$2" pid1="$3" log1="$4"
  while kill -0 "$pid0" 2>/dev/null || kill -0 "$pid1" 2>/dev/null; do
    sleep 120
    local s0 s1
    s0=$(grep -E "Running |\[LP |\[FT |\[Ep |COMPLETE" "$log0" 2>/dev/null | tail -n 1 || echo "initializing...")
    s1=$(grep -E "Running |\[LP |\[FT |\[Ep |COMPLETE" "$log1" 2>/dev/null | tail -n 1 || echo "initializing...")
    echo "[$(date +%H:%M:%S)] GPU0: ${s0} | GPU1: ${s1}"
  done
  local rc0=0 rc1=0
  wait "$pid0" || rc0=$?
  wait "$pid1" || rc1=$?
  if [[ "$rc0" -ne 0 ]]; then
    echo "=== GPU 0 FAILED (exit ${rc0}). Last 60 lines of ${log0}: ===" >&2
    tail -n 60 "$log0" >&2 || true
  fi
  if [[ "$rc1" -ne 0 ]]; then
    echo "=== GPU 1 FAILED (exit ${rc1}). Last 60 lines of ${log1}: ===" >&2
    tail -n 60 "$log1" >&2 || true
  fi
  if [[ "$rc0" -ne 0 || "$rc1" -ne 0 ]]; then
    exit 1
  fi
}

if [[ "$WEEK" == "1" ]]; then
  if [[ "$FOLD_MODE" == "both" && "$GPU_COUNT" -ge 2 ]]; then
    log0="${RUNS_DIR}/_logs/week1_gpu0.log"
    log1="${RUNS_DIR}/_logs/week1_gpu1.log"
    echo "Launching Fold 0 on GPU 0 and Fold 1 on GPU 1 in parallel..."
    echo "Logs: ${log0} | ${log1}"
    run_week1_fold 0 0 > "$log0" 2>&1 &
    pid0=$!
    run_week1_fold 1 1 > "$log1" 2>&1 &
    pid1=$!
    wait_two_workers "$pid0" "$log0" "$pid1" "$log1"
    echo "=== GPU 0 & GPU 1 finished Week 1! ==="
    grep -E "^\[GPU|^  \[|Finished\.|Done\.|macro_f1=" "$log0" || true
    grep -E "^\[GPU|^  \[|Finished\.|Done\.|macro_f1=" "$log1" || true
  elif [[ "$FOLD_MODE" == "both" ]]; then
    run_week1_fold 0 0
    run_week1_fold 1 0
  else
    run_week1_fold "$FOLD_MODE" 0
  fi

elif [[ "$WEEK" == "2" ]]; then
  if [[ "$FOLD_MODE" == "both" && "$GPU_COUNT" -ge 2 ]]; then
    log0="${RUNS_DIR}/_logs/week2_gpu0.log"
    log1="${RUNS_DIR}/_logs/week2_gpu1.log"
    echo "Launching Fold 0 (+ ablations) on GPU 0 and Fold 1 on GPU 1 in parallel..."
    echo "Logs: ${log0} | ${log1}"
    run_week2_fold 0 0 1 > "$log0" 2>&1 &
    pid0=$!
    run_week2_fold 1 1 0 > "$log1" 2>&1 &
    pid1=$!
    wait_two_workers "$pid0" "$log0" "$pid1" "$log1"
    echo "=== GPU 0 & GPU 1 finished Week 2! ==="
    grep -E "^\[GPU|Done\.|macro_f1=" "$log0" || true
    grep -E "^\[GPU|Done\.|macro_f1=" "$log1" || true
  elif [[ "$FOLD_MODE" == "both" ]]; then
    run_week2_fold 0 0 1
    run_week2_fold 1 0 0
  else
    run_week2_fold "$FOLD_MODE" 0 1
  fi
  python scripts/aggregate_results.py --config "$CONFIG" --runs-dir "$RUNS_DIR"

elif [[ "$WEEK" == "3" ]]; then
  if [[ "$GPU_COUNT" -ge 2 ]]; then
    log0="${RUNS_DIR}/_logs/week3_gpu0.log"
    log1="${RUNS_DIR}/_logs/week3_gpu1.log"
    echo "Launching severity ablations on GPU 0 and efficiency+pointing on GPU 1 in parallel..."
    run_week3_severities 0 > "$log0" 2>&1 &
    pid0=$!
    run_week3_eval_tools 1 > "$log1" 2>&1 &
    pid1=$!
    wait_two_workers "$pid0" "$log0" "$pid1" "$log1"
    cat "$log0"
    cat "$log1"
  else
    run_week3_severities 0
    run_week3_eval_tools 0
  fi
  python scripts/aggregate_results.py --config "$CONFIG" --runs-dir "$RUNS_DIR"
fi
