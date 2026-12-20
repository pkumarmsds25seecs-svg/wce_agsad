"""Unified Student Trainer for E0, E1, E2, E3, E4, E4_no_attn, and E4_no_cbkl.

Fixes applied from audit:
  1. Uses a video-disjoint internal validation split carved from the training fold
     for epoch-by-epoch checkpoint selection (never peeks at the held-out official test fold).
  2. Uses `make_worker_init_fn` so DataLoader workers and epochs never repeat augmentations.
  3. Runs the frozen DINOv2-reg teacher live in FP16 (`torch.no_grad()`) to avoid 14 GB/fold caching.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate import evaluate_all_targets, evaluate_target
from src.augmentations import PairedWCETransform
from src.class_mapping import KVASIR_11_CLASSES
from src.datasets import (
    WCEPairedDataset,
    compute_class_counts,
    load_kvasir_fold_records,
    split_train_internal_val,
)
from src.losses import WCEExperimentLoss
from src.models import DINOv2RegTeacher, TinyViTStudent
from src.utils import ensure_dir, load_yaml, make_worker_init_fn, save_json, set_seed


def build_cosine_with_warmup(optimizer, warmup_epochs: int, total_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(warmup_epochs, 1))
        progress = float(epoch - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    student: TinyViTStudent,
    teacher: Optional[DINOv2RegTeacher],
    loader: DataLoader,
    criterion: WCEExperimentLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
) -> dict[str, float]:
    student.train()
    if teacher is not None:
        teacher.eval()

    totals = {"loss_total": 0.0, "loss_ce": 0.0, "loss_kl": 0.0, "loss_feat": 0.0}
    n_samples = 0

    for t_img, s_img, targets in tqdm(loader, leave=False):
        s_img = s_img.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        teacher_out = None
        if teacher is not None:
            t_img = t_img.to(device, non_blocking=True)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
                teacher_out = teacher(t_img, return_distill_features=True, target_grid_size=7)

        with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
            student_out = student(s_img, return_distill_features=(teacher is not None))
            loss_dict = criterion(student_out, targets, teacher_out=teacher_out)
            loss = loss_dict["loss"]

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        bs = targets.size(0)
        n_samples += bs
        for k in totals:
            if k in loss_dict:
                totals[k] += float(loss_dict[k].item()) * bs

    return {k: v / max(n_samples, 1) for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyViT-5M student (E0..E4 + ablations).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--exp",
        type=str,
        choices=["E0", "E1", "E2", "E3", "E4", "E4_no_attn", "E4_no_cbkl"],
        required=True,
    )
    parser.add_argument("--fold", type=int, choices=[0, 1], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--teacher-ckpt",
        type=str,
        default=None,
        help="Path to best teacher checkpoint (required for E2/E3/E4/ablations).",
    )
    parser.add_argument(
        "--aug-severity",
        type=str,
        choices=["light", "medium", "strong"],
        default=None,
        help="Override device-shift augmentation severity (for Week-3 ablation).",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    exp_cfg = cfg["experiments"][args.exp]
    tr_cfg = cfg["training"]
    severity = args.aug_severity or str(tr_cfg["aug_severity"])

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sev_suffix = f"_sev-{severity}" if args.aug_severity else ""
    run_name = f"{args.exp}_fold{args.fold}_seed{args.seed}{sev_suffix}"
    run_dir = ensure_dir(os.path.join(cfg["paths"]["output_dir"], run_name))

    kv = cfg["paths"]["kvasir"]
    full_train_recs, _ = load_kvasir_fold_records(
        root_dir=kv["root_dir"],
        metadata_csv=kv.get("metadata_csv"),
        split_0_csv=kv["split_0_csv"],
        split_1_csv=kv["split_1_csv"],
        val_fold=args.fold,
    )
    # Video-disjoint internal val carved from training fold (official test fold untouched)
    train_recs, internal_val_recs = split_train_internal_val(
        full_train_recs,
        val_video_fraction=float(tr_cfg.get("internal_val_video_fraction", 0.15)),
        seed=42,  # Fixed internal split across all experiments & seeds for fair comparison
    )
    class_counts = compute_class_counts(train_recs, len(KVASIR_11_CLASSES))

    img_size = int(cfg["models"]["img_size"])
    train_tf = PairedWCETransform(
        img_size=img_size,
        is_train=True,
        use_device_aug=bool(exp_cfg["use_device_aug"]),
        asymmetric_views=bool(exp_cfg["asymmetric_views"]),
        severity=severity,
    )
    val_tf = PairedWCETransform(img_size=img_size, is_train=False)

    train_loader = DataLoader(
        WCEPairedDataset(train_recs, train_tf),
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(tr_cfg["num_workers"]),
        pin_memory=True,
        drop_last=True,
        worker_init_fn=make_worker_init_fn(args.seed),
    )
    internal_val_loader = DataLoader(
        WCEPairedDataset(internal_val_recs, val_tf),
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(tr_cfg["num_workers"]),
        pin_memory=True,
    )

    teacher: Optional[DINOv2RegTeacher] = None
    if bool(exp_cfg["use_teacher"]):
        if not args.teacher_ckpt or not os.path.isfile(args.teacher_ckpt):
            raise FileNotFoundError(
                f"Experiment {args.exp} requires --teacher-ckpt pointing to a trained teacher."
            )
        teacher = DINOv2RegTeacher(
            model_name=cfg["models"]["teacher_name"],
            num_classes=len(KVASIR_11_CLASSES),
            img_size=img_size,
            pretrained=False,
        )
        t_state = torch.load(args.teacher_ckpt, map_location="cpu")
        teacher.load_state_dict(t_state["model_state_dict"], strict=True)
        teacher.freeze_backbone()
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval().to(device)

    student = TinyViTStudent(
        model_name=cfg["models"]["student_name"],
        num_classes=len(KVASIR_11_CLASSES),
        teacher_dim=teacher.embed_dim if teacher is not None else 768,
        pretrained=True,
    ).to(device)

    criterion = WCEExperimentLoss(
        class_counts=class_counts,
        use_logit_adj=bool(exp_cfg["use_logit_adj"]),
        use_teacher=bool(exp_cfg["use_teacher"]),
        spatial_patch_kd=bool(exp_cfg["spatial_patch_kd"]),
        use_attention_weights=bool(exp_cfg["use_attention_weights"]),
        use_class_balanced_kl=bool(exp_cfg["use_class_balanced_kl"]),
        tau=float(tr_cfg["logit_adj_tau"]),
        temperature=float(tr_cfg["kd_temperature"]),
        cb_kl_gamma=float(tr_cfg["cb_kl_gamma"]),
        lambda_ce=float(tr_cfg["lambda_ce"]),
        lambda_kl=float(tr_cfg["lambda_kl"]),
        lambda_feat=float(tr_cfg["lambda_feat"]),
    ).to(device)

    total_epochs = int(tr_cfg["student_epochs"])
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(tr_cfg["student_lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scheduler = build_cosine_with_warmup(
        optimizer, warmup_epochs=int(tr_cfg["warmup_epochs"]), total_epochs=total_epochs
    )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(tr_cfg["amp"]) and device.type == "cuda")

    # Checkpoint policy (see README "Checkpoint selection"):
    #   "last"         -> evaluate the final epoch of the fixed schedule (default). The internal
    #                     val split misses 5-6 of the 11 classes on the real folds, so selecting
    #                     epochs on it would ignore most rare lesions.
    #   "internal_val" -> evaluate the epoch with the best internal-val macro-F1 (reference only).
    ckpt_policy = str(tr_cfg.get("checkpoint_selection", "last"))
    if ckpt_policy not in ("last", "internal_val"):
        raise ValueError(f"training.checkpoint_selection must be 'last' or 'internal_val', got {ckpt_policy!r}")
    best_score = -1.0
    best_ckpt = os.path.join(run_dir, "best_int_val.pt")
    last_ckpt = os.path.join(run_dir, "last.pt")
    final_ckpt = os.path.join(run_dir, "final.pt")
    history = []

    print(
        f"[{run_name}] {exp_cfg['description']} | severity={severity} | "
        f"train={len(train_recs)}, int_val={len(internal_val_recs)} | checkpoint={ckpt_policy}"
    )
    print(
        f"  internal-val classes present: {sorted({r.class_name for r in internal_val_recs})} "
        f"(monitoring only unless checkpoint_selection=internal_val)"
    )
    for epoch in range(1, total_epochs + 1):
        tr_stats = train_one_epoch(
            student, teacher, train_loader, criterion, optimizer, scaler,
            device, bool(tr_cfg["amp"]), float(tr_cfg["grad_clip"]),
        )
        scheduler.step()
        val_m = evaluate_target(student, internal_val_loader, "kvasir11", device, bool(tr_cfg["amp"]))
        score = val_m["macro_f1"]
        history.append({"epoch": epoch, **tr_stats, "int_val_macro_f1": score, "int_val_mcc": val_m["mcc"]})
        print(
            f"  [Ep {epoch:02d}/{total_epochs}] loss={tr_stats['loss_total']:.4f} "
            f"(ce={tr_stats['loss_ce']:.3f}, kl={tr_stats['loss_kl']:.3f}, feat={tr_stats['loss_feat']:.3f}) | "
            f"int_val_f1={score:.4f} | int_val_mcc={val_m['mcc']:.4f}"
        )
        state = {
            "model_state_dict": student.state_dict(),
            "exp": args.exp,
            "fold": args.fold,
            "seed": args.seed,
            "severity": severity,
            "epoch": epoch,
            "int_val_metrics": val_m,
        }
        if score > best_score:
            best_score = score
            torch.save(state, best_ckpt)
        if epoch == total_epochs:
            torch.save(state, last_ckpt)

    save_json(
        {"history": history, "checkpoint_selection": ckpt_policy},
        os.path.join(run_dir, "train_history.json"),
    )

    # Final evaluation on untouched Kvasir-11 (all + disjoint), SEE-AI-7, and CV2024-test-8
    chosen = last_ckpt if ckpt_policy == "last" else best_ckpt
    final_state = torch.load(chosen, map_location="cpu")
    final_state["checkpoint_selection"] = ckpt_policy
    torch.save(final_state, final_ckpt)
    student.load_state_dict(final_state["model_state_dict"])
    print(f"[{run_name}] Evaluating {os.path.basename(chosen)} (epoch {final_state['epoch']}) -> final.pt")
    all_results = evaluate_all_targets(student, cfg, val_fold=args.fold, device=device)
    all_results["_meta"] = {"checkpoint_selection": ckpt_policy, "epoch": final_state["epoch"]}
    save_json(all_results, os.path.join(run_dir, "eval_results.json"))
    print(f"[{run_name}] Done. Test Summary:")
    for k, v in all_results.items():
        if k.startswith("_"):
            continue
        missing = v.get("classes_without_support") or []
        note = f" | NO SUPPORT: {missing}" if missing else ""
        print(f"  {k}: macro_f1={v['macro_f1']:.4f}, mcc={v['mcc']:.4f}, bal_acc={v['balanced_acc']:.4f}{note}")


if __name__ == "__main__":
    main()
