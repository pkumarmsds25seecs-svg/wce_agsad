"""Auto-discover Kaggle input datasets, restore prior runs, verify records, and pre-cache weights.

Usage on Kaggle:
  python scripts/prepare_kaggle_config.py \
    --base-config configs/experiments.yaml \
    --out-config /kaggle/working/experiments_kaggle.yaml \
    --output-dir /kaggle/working/runs

Supports restoring prior week outputs attached as a Kaggle Input dataset (auto-detected
under `/kaggle/input/**/runs`) and pre-downloads `timm` pretrained weights sequentially so
parallel dual-GPU (`T4 x2`) workers never race on the model cache.
"""

from __future__ import annotations

import argparse
import copy
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.class_mapping import CV2024_TO_KVASIR, assert_cv2024_test_only_path
from src.datasets import (
    IMAGE_EXTS,
    load_cv2024_test_records,
    load_kvasir_fold_records,
    load_see_ai_records,
)
from src.utils import load_yaml


def _find_files_by_name(root: Path, filename: str) -> List[Path]:
    matches: List[Path] = []
    if not root.exists():
        return matches
    for dirpath, _, filenames in os.walk(root):
        if filename in filenames:
            matches.append(Path(dirpath) / filename)
    return sorted(matches)


def _dir_has_images(d: Path, max_depth: int = 3) -> bool:
    base_depth = len(d.parts)
    for dirpath, _, filenames in os.walk(d):
        if len(Path(dirpath).parts) - base_depth > max_depth:
            continue
        if any(Path(fn).suffix.lower() in IMAGE_EXTS for fn in filenames):
            return True
    return False


def discover_kvasir(input_root: Path) -> Dict[str, Optional[str]]:
    split0_hits = _find_files_by_name(input_root, "split_0.csv")
    split1_hits = _find_files_by_name(input_root, "split_1.csv")
    if not split0_hits or not split1_hits:
        raise FileNotFoundError(
            f"Could not find Kvasir-Capsule split_0.csv / split_1.csv under {input_root}."
        )

    # Prefer split_0.csv and split_1.csv sharing the same parent directory
    split0_path = split0_hits[0]
    split1_path = split1_hits[0]
    for s0 in split0_hits:
        sibling = s0.parent / "split_1.csv"
        if sibling.is_file():
            split0_path, split1_path = s0, sibling
            break

    kv_base = split0_path.parent
    # Search up one level if split CSVs live in a subfolder like `official_splits/`
    search_root = kv_base.parent if (kv_base.parent / "labelled_images").exists() else kv_base
    if not (search_root / "metadata.csv").exists() and kv_base.parent.parent != input_root.parent:
        # Walk within the top-level Kaggle dataset folder containing split_0.csv
        rel_parts = split0_path.relative_to(input_root).parts
        if rel_parts:
            search_root = input_root / rel_parts[0]

    meta_hits = _find_files_by_name(search_root, "metadata.csv")
    if not meta_hits:
        meta_hits = _find_files_by_name(input_root, "metadata.csv")
    metadata_csv = str(meta_hits[0]) if meta_hits else None

    # Prefer `labelled_images` directory with image files inside
    img_root: Optional[Path] = None
    for scan_base in (search_root, input_root):
        for dirpath, dirnames, _ in os.walk(scan_base):
            if "labelled_images" in dirnames:
                cand = Path(dirpath) / "labelled_images"
                # Handle double-nested labelled_images/labelled_images if extracted from zip
                if (cand / "labelled_images").is_dir() and _dir_has_images(cand / "labelled_images"):
                    cand = cand / "labelled_images"
                if _dir_has_images(cand):
                    img_root = cand
                    break
        if img_root is not None:
            break
    if img_root is None and _dir_has_images(search_root):
        img_root = search_root
    if img_root is None:
        raise FileNotFoundError(
            f"Found Kvasir splits at {split0_path.parent}, but could not locate labelled images under {search_root}."
        )

    return {
        "root_dir": str(img_root),
        "metadata_csv": metadata_csv,
        "split_0_csv": str(split0_path),
        "split_1_csv": str(split1_path),
    }


def _is_see_ai_yaml(yaml_path: Path) -> bool:
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "names" not in data:
            return False
        names = data["names"]
        if isinstance(names, dict):
            vals = {str(v).strip().lower() for v in names.values()}
        elif isinstance(names, list):
            vals = {str(v).strip().lower() for v in names}
        else:
            return False
        return bool(vals & {"bleeding", "erosion", "angiodysplasia", "erythema", "lymphangiectasia"})
    except Exception:
        return False


def _parse_see_ai_all_annotation_csv(csv_path: Path) -> Optional[List[str]]:
    """Extract ordered YOLO class names (0..N-1) from kyucapsule's all_annotation.csv."""
    import csv

    try:
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            num_row = next(reader, None)
        if not header or not num_row or len(header) != len(num_row):
            return None
        id_to_name: Dict[int, str] = {}
        for col_name, col_val in zip(header, num_row):
            col_val_s = col_val.strip()
            if col_val_s.isdigit():
                id_to_name[int(col_val_s)] = col_name.strip()
        if not id_to_name:
            return None
        expected_ids = list(range(max(id_to_name.keys()) + 1))
        if sorted(id_to_name.keys()) != expected_ids:
            return None
        names = [id_to_name[i] for i in expected_ids]
        lowered = {n.lower() for n in names}
        if not (lowered & {"bleeding", "erosion", "angiodysplasia", "erythema", "lymphangiectasia"}):
            return None
        return names
    except Exception:
        return None


def _find_subdir_with_images(base: Path, names: Tuple[str, ...]) -> Optional[Path]:
    for dirpath, dirnames, _ in os.walk(base):
        for name in names:
            if name in dirnames:
                cand = Path(dirpath) / name
                if (cand / name).is_dir() and _dir_has_images(cand / name):
                    return cand / name
                if _dir_has_images(cand):
                    return cand
    return None


def _find_subdir(base: Path, names: Tuple[str, ...]) -> Optional[Path]:
    for dirpath, dirnames, _ in os.walk(base):
        for name in names:
            if name in dirnames:
                cand = Path(dirpath) / name
                if (cand / name).is_dir():
                    return cand / name
                return cand
    return None


def discover_see_ai(input_root: Path, generated_classes_out: Optional[Path] = None) -> Dict[str, str]:
    yaml_hits = _find_files_by_name(input_root, "data.yaml")
    classes_file: Optional[Path] = next((p for p in yaml_hits if _is_see_ai_yaml(p)), None)
    base: Optional[Path] = classes_file.parent if classes_file is not None else None

    if classes_file is None:
        txt_hits = _find_files_by_name(input_root, "classes.txt")
        if txt_hits:
            classes_file = txt_hits[0]
            base = classes_file.parent

    if classes_file is None:
        ann_hits = _find_files_by_name(input_root, "all_annotation.csv")
        for ann_csv in ann_hits:
            names = _parse_see_ai_all_annotation_csv(ann_csv)
            if names is not None:
                base = ann_csv.parent
                if generated_classes_out is None:
                    generated_classes_out = Path("/kaggle/working/see_ai_classes.txt")
                generated_classes_out.parent.mkdir(parents=True, exist_ok=True)
                generated_classes_out.write_text("\n".join(names) + "\n", encoding="utf-8")
                classes_file = generated_classes_out
                break

    if classes_file is None or base is None:
        raise FileNotFoundError(
            f"Could not find SEE-AI data.yaml, classes.txt, or all_annotation.csv under {input_root}. "
            "Attach the Kaggle `kyucapsule` dataset or pass --see-ai-dir."
        )

    images_dir = base / "images" if (base / "images").is_dir() else None
    labels_dir = base / "labels" if (base / "labels").is_dir() else None
    if images_dir is None:
        images_dir = _find_subdir_with_images(base, ("images", "SEE_AI_project_all_images"))
    if labels_dir is None:
        labels_dir = _find_subdir(base, ("labels", "SEE_AI_project_all_txt"))

    if images_dir is None or labels_dir is None:
        raise FileNotFoundError(
            f"Found SEE-AI classes file at {classes_file}, but missing images/ or labels/ directory under {base}."
        )
    return {
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "classes_file": str(classes_file),
    }


def discover_cv2024_test(input_root: Path, exclude_roots: Tuple[Path, ...]) -> Dict[str, Optional[str]]:
    cv_keys = set(CV2024_TO_KVASIR.keys())
    excluded_resolved = {p.resolve() for p in exclude_roots}

    def _is_excluded(p: Path) -> bool:
        rp = p.resolve()
        return any(rp == ex or ex in rp.parents or rp in ex.parents for ex in excluded_resolved)

    candidates: List[Tuple[int, Path, Optional[Path]]] = []
    for dirpath, dirnames, filenames in os.walk(input_root):
        cur = Path(dirpath)
        if cur == input_root:
            continue
        # Never evaluate on forbidden train/val directories
        try:
            assert_cv2024_test_only_path(str(cur))
        except ValueError:
            dirnames[:] = []
            continue

        # Check ImageFolder structure (subdirectories matching CV2024 class names)
        sub_matches = sum(
            1 for d in dirnames if " ".join(d.strip().lower().split()) in cv_keys
        )
        if sub_matches >= 3 and not _is_excluded(cur):
            score = 10 + sub_matches + (5 if "test" in cur.name.lower() else 0)
            candidates.append((score, cur, None))

        # Check CSV-based test split
        for fn in filenames:
            if fn.lower().endswith(".csv") and "test" in fn.lower() and not _is_excluded(cur):
                csv_path = cur / fn
                if _dir_has_images(cur):
                    candidates.append((5, cur, csv_path))

    if not candidates:
        raise FileNotFoundError(
            f"Could not find held-out CV2024 AIIMS test split under {input_root}. "
            "Upload the 4,385-frame test split as a Kaggle dataset (with 'test' in the folder name) "
            "or pass --cv2024-test-dir."
        )
    candidates.sort(key=lambda t: t[0], reverse=True)
    _, best_dir, best_csv = candidates[0]
    assert_cv2024_test_only_path(str(best_dir))
    return {
        "root_dir": str(best_dir),
        "labels_csv": str(best_csv) if best_csv else None,
    }


def restore_previous_runs(input_root: Path, output_dir: Path, explicit_prev_runs: Optional[str] = None) -> int:
    """Copy completed run artifacts (JSON/CSV + final.pt) from attached Kaggle dataset outputs."""
    sources: List[Path] = []
    if explicit_prev_runs:
        p = Path(explicit_prev_runs)
        if p.is_dir():
            sources.append(p)
    else:
        for dirpath, dirnames, _ in os.walk(input_root):
            if "runs" in dirnames:
                cand = Path(dirpath) / "runs"
                if any(cand.glob("*/eval_results.json")):
                    sources.append(cand)
            # Also support direct attachment of run folders at dataset root
            if any(Path(dirpath).glob("*/eval_results.json")) and Path(dirpath).name != "runs":
                sources.append(Path(dirpath))

    if not sources:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    restored_runs = 0
    keep_exts = {".json", ".csv", ".yaml", ".yml"}
    for src_root in sources:
        for item in sorted(src_root.iterdir()):
            if item.is_file() and item.suffix.lower() in keep_exts:
                dst = output_dir / item.name
                if not dst.exists():
                    shutil.copy2(item, dst)
            elif item.is_dir():
                eval_json = item / "eval_results.json"
                if not eval_json.is_file():
                    continue
                dst_run = output_dir / item.name
                dst_run.mkdir(parents=True, exist_ok=True)
                for f in item.iterdir():
                    if not f.is_file():
                        continue
                    if f.name == "final.pt" or f.suffix.lower() in keep_exts:
                        dst_f = dst_run / f.name
                        if not dst_f.exists():
                            shutil.copy2(f, dst_f)
                restored_runs += 1
    return restored_runs


def precache_timm_weights(teacher_name: str, student_name: str) -> None:
    import timm

    print(f"[Pre-cache] Downloading/verifying teacher weights: {teacher_name}")
    timm.create_model(teacher_name, pretrained=True, num_classes=0)
    print(f"[Pre-cache] Downloading/verifying student weights: {student_name}")
    timm.create_model(student_name, pretrained=True, num_classes=11)
    print("[Pre-cache] Weights ready.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Kaggle YAML config and verify datasets.")
    parser.add_argument("--base-config", default="configs/experiments.yaml")
    parser.add_argument("--out-config", default="/kaggle/working/experiments_kaggle.yaml")
    parser.add_argument("--input-root", default="/kaggle/input")
    parser.add_argument("--output-dir", default="/kaggle/working/runs")
    parser.add_argument("--prev-runs-dir", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--kvasir-root", default=None)
    parser.add_argument("--see-ai-dir", default=None)
    parser.add_argument("--cv2024-test-dir", default=None)
    parser.add_argument("--cv2024-labels-csv", default=None)
    parser.add_argument("--skip-precache", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = copy.deepcopy(load_yaml(args.base_config))
    input_root = Path(args.input_root)

    kv_cfg = discover_kvasir(Path(args.kvasir_root) if args.kvasir_root else input_root)
    generated_classes_out = Path(args.out_config).parent / "see_ai_classes.txt"
    see_cfg = discover_see_ai(
        Path(args.see_ai_dir) if args.see_ai_dir else input_root,
        generated_classes_out=generated_classes_out,
    )

    if args.cv2024_test_dir:
        assert_cv2024_test_only_path(args.cv2024_test_dir)
        cv_cfg = {"root_dir": args.cv2024_test_dir, "labels_csv": args.cv2024_labels_csv}
    else:
        exclude = (
            Path(kv_cfg["root_dir"]),
            Path(kv_cfg["split_0_csv"]).parent,
            Path(see_cfg["images_dir"]),
            Path(see_cfg["labels_dir"]),
        )
        cv_cfg = discover_cv2024_test(input_root, exclude_roots=exclude)

    cfg["paths"]["output_dir"] = args.output_dir
    cfg["paths"]["kvasir"] = kv_cfg
    cfg["paths"]["see_ai"] = see_cfg
    cfg["paths"]["cv2024_test"] = cv_cfg

    # Tune num_workers for dual-GPU parallel execution on 4-vCPU Kaggle VMs
    if args.num_workers is not None:
        cfg["training"]["num_workers"] = args.num_workers
    else:
        try:
            import torch

            n_gpus = torch.cuda.device_count()
        except Exception:
            n_gpus = 1
        cfg["training"]["num_workers"] = 2 if n_gpus >= 2 else 4

    if not args.dry_run:
        out_path = Path(args.out_config)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"[Config] Wrote {out_path}")

    # Verify dataset loading & record counts before training
    tr0, te0 = load_kvasir_fold_records(
        root_dir=kv_cfg["root_dir"],
        metadata_csv=kv_cfg.get("metadata_csv"),
        split_0_csv=kv_cfg["split_0_csv"],
        split_1_csv=kv_cfg["split_1_csv"],
        val_fold=0,
    )
    see_recs = load_see_ai_records(
        images_dir=see_cfg["images_dir"],
        labels_dir=see_cfg["labels_dir"],
        classes_file=see_cfg["classes_file"],
    )
    cv_recs = load_cv2024_test_records(
        root_dir=cv_cfg["root_dir"],
        labels_csv=cv_cfg.get("labels_csv"),
    )
    print(f"[Verified] Kvasir fold 0: train={len(tr0)}, test={len(te0)} (disjoint={sum(not r.is_shared_video for r in te0)})")
    print(f"[Verified] SEE-AI 7-class: {len(see_recs)} frames (classes_file={see_cfg['classes_file']})")
    print(f"[Verified] CV2024 AIIMS test 8-class: {len(cv_recs)} frames (root={cv_cfg['root_dir']})")

    if not args.dry_run:
        n_restored = restore_previous_runs(
            input_root, Path(args.output_dir), explicit_prev_runs=args.prev_runs_dir
        )
        print(f"[Restore] Restored {n_restored} completed run(s) into {args.output_dir}")

    if not args.skip_precache and not args.dry_run:
        precache_timm_weights(cfg["models"]["teacher_name"], cfg["models"]["student_name"])


if __name__ == "__main__":
    main()
