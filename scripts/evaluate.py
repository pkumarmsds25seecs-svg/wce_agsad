"""Unified evaluation engine for Kvasir-11 (all & video-disjoint), SEE-AI-7, and CV2024-test-8.

Reports in-domain Kvasir-Capsule results twice:
  - `kvasir11_all`: all frames in the official held-out fold (comparable to published papers)
  - `kvasir11_disjoint`: only frames from non-shared source videos (strictly video-disjoint)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.augmentations import PairedWCETransform
from src.class_mapping import (
    KVASIR_11_CLASSES,
    KVASIR_RARE_CLASSES,
    get_shared_class_indices,
    restrict_logits_to_shared_classes,
)
from src.datasets import (
    WCEPairedDataset,
    load_cv2024_test_records,
    load_kvasir_fold_records,
    load_see_ai_records,
)
from src.metrics import compute_classification_metrics, compute_robustness_retention
from src.models import DINOv2RegTeacher, TinyViTStudent
from src.utils import load_yaml, save_json


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference and return (logits_11, targets)."""
    model.eval()
    all_logits = []
    all_targets = []
    for _, s_img, targets in loader:
        s_img = s_img.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
            out = model(s_img, return_distill_features=False)
        all_logits.append(out["logits"].float().cpu().numpy())
        all_targets.append(targets.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


def evaluate_target(
    model: torch.nn.Module,
    loader: DataLoader,
    target_name: str,
    device: torch.device,
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Evaluate a Kvasir-11 checkpoint on 'kvasir11', 'see_ai_7', or 'cv2024_8'."""
    logits_11, y_true = predict_logits(model, loader, device, use_amp=use_amp)
    class_names, shared_indices = get_shared_class_indices(target_name)
    probs, _ = restrict_logits_to_shared_classes(logits_11, shared_indices)
    rare = [c for c in KVASIR_RARE_CLASSES if c in class_names]
    return compute_classification_metrics(
        y_true=y_true,
        probs=probs,
        class_names=class_names,
        rare_class_names=rare,
    )



def _retention_block(
    ext_metrics: Dict[str, Any],
    logits_kv: np.ndarray,
    y_kv: np.ndarray,
    disjoint_mask: np.ndarray,
    names: list,
    idx: list,
) -> Dict[str, Any]:
    """Retention ratios of an external result vs in-domain Kvasir on the same shared classes."""
    out: Dict[str, Any] = {}
    remap = {old_i: new_i for new_i, old_i in enumerate(idx)}
    for ref_name, ref_mask in (
        ("all", np.ones(len(y_kv), dtype=bool)),
        ("disjoint", disjoint_mask),
    ):
        mask = ref_mask & np.isin(y_kv, idx)
        if not mask.any():
            continue
        y_ref = np.array([remap[int(v)] for v in y_kv[mask]])
        probs_ref, _ = restrict_logits_to_shared_classes(logits_kv[mask], idx)
        ref = compute_classification_metrics(y_ref, probs_ref, names)
        out[f"retention_mcc_vs_kvasir_{ref_name}"] = compute_robustness_retention(ext_metrics["mcc"], ref["mcc"])
        out[f"retention_f1_vs_kvasir_{ref_name}"] = compute_robustness_retention(ext_metrics["macro_f1"], ref["macro_f1"])
        out[f"retention_{ref_name}_reference_missing_classes"] = ref["classes_without_support"]
    return out


def evaluate_all_targets(
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    val_fold: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate on Kvasir-11 (all + video-disjoint), SEE-AI-7, and CV2024-test-8."""
    img_size = int(cfg["models"]["img_size"])
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["training"]["num_workers"])
    use_amp = bool(cfg["training"]["amp"])
    eval_tf = PairedWCETransform(img_size=img_size, is_train=False)

    results: Dict[str, Any] = {}

    # 1. Kvasir-Capsule official held-out fold (report both ALL and VIDEO-DISJOINT)
    kv = cfg["paths"]["kvasir"]
    _, test_recs = load_kvasir_fold_records(
        root_dir=kv["root_dir"],
        metadata_csv=kv.get("metadata_csv"),
        split_0_csv=kv["split_0_csv"],
        split_1_csv=kv["split_1_csv"],
        val_fold=val_fold,
    )
    kv_loader = DataLoader(
        WCEPairedDataset(test_recs, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    logits_kv, y_kv = predict_logits(model, kv_loader, device, use_amp)
    names_11, idx_11 = get_shared_class_indices("kvasir11")
    probs_kv_11, _ = restrict_logits_to_shared_classes(logits_kv, idx_11)

    results["kvasir11_all"] = compute_classification_metrics(
        y_true=y_kv,
        probs=probs_kv_11,
        class_names=names_11,
        rare_class_names=KVASIR_RARE_CLASSES,
    )

    disjoint_mask = np.array([not r.is_shared_video for r in test_recs], dtype=bool)
    if disjoint_mask.any():
        results["kvasir11_disjoint"] = compute_classification_metrics(
            y_true=y_kv[disjoint_mask],
            probs=probs_kv_11[disjoint_mask],
            class_names=names_11,
            rare_class_names=KVASIR_RARE_CLASSES,
        )

    # 2. External Target 1: SEE-AI (7 shared classes)
    see_cfg = cfg["paths"]["see_ai"]
    if os.path.isdir(see_cfg["images_dir"]):
        see_recs = load_see_ai_records(
            images_dir=see_cfg["images_dir"],
            labels_dir=see_cfg["labels_dir"],
            classes_file=see_cfg.get("classes_file"),
        )
        if see_recs:
            see_loader = DataLoader(
                WCEPairedDataset(see_recs, eval_tf),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )
            see_metrics = evaluate_target(model, see_loader, "see_ai_7", device, use_amp)
            # Retention = external score / in-domain Kvasir score on the SAME shared classes.
            # Reported against both the full held-out fold and its video-disjoint subset; the
            # disjoint reference may lack classes on fold 1 (see `*_reference_missing_classes`).
            names_7, idx_7 = get_shared_class_indices("see_ai_7")
            see_metrics.update(
                _retention_block(see_metrics, logits_kv, y_kv, disjoint_mask, names_7, idx_7)
            )
            results["see_ai_7"] = see_metrics

    # 3. External Target 2: CV2024 held-out AIIMS Delhi test split (8 shared classes)
    cv_cfg = cfg["paths"]["cv2024_test"]
    if os.path.isdir(cv_cfg["root_dir"]):
        cv_recs = load_cv2024_test_records(
            root_dir=cv_cfg["root_dir"],
            labels_csv=cv_cfg.get("labels_csv"),
        )
        if cv_recs:
            cv_loader = DataLoader(
                WCEPairedDataset(cv_recs, eval_tf),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )
            cv_metrics = evaluate_target(model, cv_loader, "cv2024_8", device, use_amp)
            names_8, idx_8 = get_shared_class_indices("cv2024_8")
            cv_metrics.update(
                _retention_block(cv_metrics, logits_kv, y_kv, disjoint_mask, names_8, idx_8)
            )
            results["cv2024_8"] = cv_metrics

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained teacher or student checkpoint.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--arch", type=str, choices=["student", "teacher"], default="student")
    parser.add_argument("--fold", type=int, choices=[0, 1], required=True)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.arch == "teacher":
        model = DINOv2RegTeacher(
            model_name=cfg["models"]["teacher_name"],
            num_classes=len(KVASIR_11_CLASSES),
            img_size=int(cfg["models"]["img_size"]),
            pretrained=False,
        )
    else:
        model = TinyViTStudent(
            model_name=cfg["models"]["student_name"],
            num_classes=len(KVASIR_11_CLASSES),
            pretrained=False,
        )

    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.to(device)

    results = evaluate_all_targets(model, cfg, val_fold=args.fold, device=device)
    for k, v in results.items():
        print(
            f"[{k}] macro_f1={v['macro_f1']:.4f} | bal_acc={v['balanced_acc']:.4f} | "
            f"mcc={v['mcc']:.4f} | mAUROC={v['mauroc']:.4f} | n={v['num_samples']}"
        )
    if args.out:
        save_json(results, args.out)
        print(f"Saved evaluation results to {args.out}")


if __name__ == "__main__":
    main()
