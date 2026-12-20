#!/usr/bin/env bash
# Shared settings for run_week*.sh. RUNS_DIR and BEST_TEACHER_MODE are read from the config
# so the skip-if-done check always looks where train_*.py actually write.
CONFIG="${CONFIG:-configs/experiments.yaml}"

_cfg_get() {
  python - "$CONFIG" "$1" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
node = cfg
for k in sys.argv[2].split("."):
    node = node[k]
print(node)
PY
}

RUNS_DIR="${RUNS_DIR:-$(_cfg_get paths.output_dir)}"
BEST_TEACHER_MODE="${BEST_TEACHER_MODE:-$(_cfg_get training.teacher_mode)}"
if [[ "$BEST_TEACHER_MODE" != "lpft" && "$BEST_TEACHER_MODE" != "frozen" ]]; then
  echo "ERROR: teacher mode must be 'lpft' or 'frozen', got '$BEST_TEACHER_MODE'" >&2
  exit 1
fi
SEEDS=(42 123)
FOLDS=(0 1)

skip_if_done() {
  local run_name="$1"
  if [[ -f "${RUNS_DIR}/${run_name}/eval_results.json" ]]; then
    echo "[SKIP] ${run_name} already completed."
    return 0
  fi
  return 1
}
