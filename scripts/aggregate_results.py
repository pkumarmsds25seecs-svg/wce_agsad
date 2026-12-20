"""Collect every run's eval_results.json into report-ready tables.

Outputs (in the runs directory):
  - results_long.csv : one row per run x evaluation target
  - results_summary.csv : one row per experiment x target x fold-scope

Averaging rules:
  - kvasir11_all, see_ai_7, cv2024_8: mean and std over all folds and seeds ("both folds"),
    plus per-fold means. These test sets contain the same classes on every fold.
  - kvasir11_disjoint: reported PER FOLD ONLY. Removing the 7 shared videos leaves
    different classes on each fold (fold 1 has no Erythema, Foreign body or
    Lymphangiectasia frames), so a cross-fold average would mix different class sets.

Usage:
  python scripts/aggregate_results.py --config configs/experiments.yaml
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_yaml  # noqa: E402

RUN_RE = re.compile(r"^(?P<exp>.+)_fold(?P<fold>[01])_seed(?P<seed>\d+)(?:_sev-(?P<sev>\w+))?$")
TARGETS = ["kvasir11_all", "kvasir11_disjoint", "see_ai_7", "cv2024_8"]
METRICS = ["macro_f1", "mcc", "balanced_acc", "mauroc", "rare_recall_mean"]
PER_FOLD_ONLY = {"kvasir11_disjoint"}


def collect(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for res_path in sorted(runs_dir.glob("*/eval_results.json")):
        m = RUN_RE.match(res_path.parent.name)
        if not m:
            continue
        exp = m["exp"] + (f"_sev-{m['sev']}" if m["sev"] else "")
        with open(res_path, encoding="utf-8") as f:
            res = json.load(f)
        meta = res.get("_meta", {})
        for target in TARGETS:
            if target not in res:
                continue
            r = res[target]
            row = {
                "run": res_path.parent.name,
                "exp": exp,
                "fold": int(m["fold"]),
                "seed": int(m["seed"]),
                "target": target,
                "n": r.get("num_samples"),
                "num_classes_evaluated": r.get("num_classes_evaluated"),
                "classes_without_support": ";".join(r.get("classes_without_support") or []),
                "checkpoint_selection": meta.get("checkpoint_selection"),
            }
            for k in METRICS:
                row[k] = r.get(k)
            for k, v in r.items():
                if k.startswith("retention_") and not isinstance(v, list):
                    row[k] = v
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(long_df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (exp, target), g in long_df.groupby(["exp", "target"], sort=True):
        scopes = [(f"fold{f}", gf) for f, gf in g.groupby("fold")]
        if target not in PER_FOLD_ONLY and g["fold"].nunique() > 1:
            scopes.append(("both folds", g))
        for scope, gs in scopes:
            row = {
                "exp": exp,
                "target": target,
                "scope": scope,
                "runs": len(gs),
                "classes_without_support": ";".join(sorted({c for c in gs["classes_without_support"] if c})),
            }
            for k in METRICS:
                vals = pd.to_numeric(gs[k], errors="coerce").dropna()
                row[f"{k}_mean"] = round(vals.mean(), 4) if len(vals) else None
                row[f"{k}_std"] = round(vals.std(ddof=1), 4) if len(vals) > 1 else None
            out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--runs-dir", default=None, help="Defaults to paths.output_dir in the config.")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir or load_yaml(args.config)["paths"]["output_dir"])
    long_df = collect(runs_dir)
    if long_df.empty:
        print(f"No eval_results.json found under {runs_dir}")
        return
    summary = summarize(long_df)
    long_df.to_csv(runs_dir / "results_long.csv", index=False)
    summary.to_csv(runs_dir / "results_summary.csv", index=False)

    cols = ["exp", "target", "scope", "runs", "macro_f1_mean", "macro_f1_std", "mcc_mean", "mcc_std",
            "classes_without_support"]
    print(summary[cols].to_string(index=False))
    print(f"\nWrote {runs_dir / 'results_long.csv'} and {runs_dir / 'results_summary.csv'}")
    print("Note: kvasir11_disjoint is per fold only; folds evaluate different class sets.")


if __name__ == "__main__":
    main()
