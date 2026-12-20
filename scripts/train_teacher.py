"""Week-1 Teacher Trainer: Frozen Linear Probe (T_frozen) vs. LP-FT (T_lpft).

Design:
  1. A video-disjoint internal validation split carved from the training fold is used for
     MONITORING; by default the final epoch of each stage is used (`checkpoint_selection: last`)
     because the internal split misses 5-6 of the 11 classes on the real folds.
  2. Each stage saves its own checkpoints (`last_lp.pt`/`best_lp.pt`, `last_ft.pt`/`best_ft.pt`),
     so `T_lpft` can never silently revert to the frozen probe. `final.pt` is what students use.
  3. Writes `teacher_selection.json` (clean & device-shifted internal val) as a REFERENCE only;
     the distillation teacher is pre-declared via `training.teacher_mode` for both folds.
  4. Uses `make_worker_init_fn` so DataLoader workers & epochs never repeat augmentations.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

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
from src.losses import LogitAdjustedCrossEntropy
from src.models import DINOv2RegTeacher
from src.utils import ensure_dir, load_yaml, make_worker_init_fn, save_json, set_seed


def run_epoch(
    model: DINOv2RegTeacher,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
    train_backbone: bool,
) -> float:
    if train_backbone:
        model.train()
    else:
        model.backbone.eval()
        model.head.train()

    running_loss = 0.0
    n_samples = 0
    for t_img, _, targets in tqdm(loader, leave=False):
        t_img = t_img.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
            out = model(t_img, return_distill_features=False)
            loss = criterion(out["logits"], targets)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        bs = targets.size(0)
        running_loss += float(loss.item()) * bs
        n_samples += bs

    return running_loss / max(n_samples, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DINOv2-reg teacher (frozen or LP-FT).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mode", type=str, choices=["frozen", "lpft"], required=True)
    parser.add_argument("--fold", type=int, choices=[0, 1], required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = f"T_{args.mode}_fold{args.fold}_seed{args.seed}"
    run_dir = ensure_dir(os.path.join(cfg["paths"]["output_dir"], run_name))

    kv = cfg["paths"]["kvasir"]
    full_train_recs, _ = load_kvasir_fold_records(
        root_dir=kv["root_dir"],
        metadata_csv=kv.get("metadata_csv"),
        split_0_csv=kv["split_0_csv"],
        split_1_csv=kv["split_1_csv"],
        val_fold=args.fold,
    )
    # Video-disjoint internal val carved from training fold (never touches official test fold)
    tr_cfg = cfg["training"]
    train_recs, internal_val_recs = split_train_internal_val(
        full_train_recs,
        val_video_fraction=float(tr_cfg.get("internal_val_video_fraction", 0.15)),
        seed=args.seed,
    )
    class_counts = compute_class_counts(train_recs, len(KVASIR_11_CLASSES))

    img_size = int(cfg["models"]["img_size"])
    train_tf = PairedWCETransform(img_size=img_size, is_train=True, use_device_aug=False)
    val_clean_tf = PairedWCETransform(img_size=img_size, is_train=False)
    # Fixed-seed shifted internal val for leakage-free teacher selection (never peeks at SEE-AI)
    val_shifted_tf = PairedWCETransform(
        img_size=img_size,
        is_train=False,
        eval_device_shift=True,
        severity=str(tr_cfg["aug_severity"]),
        deterministic_seed=2026,
    )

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
        WCEPairedDataset(internal_val_recs, val_clean_tf),
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(tr_cfg["num_workers"]),
        pin_memory=True,
    )
    internal_val_shifted_loader = DataLoader(
        WCEPairedDataset(internal_val_recs, val_shifted_tf),
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=False,
        num_workers=0,  # Deterministic sequential order for identical shifted-val comparison
    )

    model = DINOv2RegTeacher(
        model_name=cfg["models"]["teacher_name"],
        num_classes=len(KVASIR_11_CLASSES),
        img_size=img_size,
        pretrained=True,
    ).to(device)

    criterion = LogitAdjustedCrossEntropy(
        class_counts=class_counts, tau=float(tr_cfg["logit_adj_tau"])
    ).to(device)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(tr_cfg["amp"]) and device.type == "cuda")

    # Checkpoint policy (see README "Checkpoint selection"): "last" (default) uses the final
    # epoch of each stage; "internal_val" uses the best internal-val macro-F1 epoch. The
    # internal val split misses 5-6 of the 11 classes on the real folds, so it is
    # monitoring-only by default.
    ckpt_policy = str(tr_cfg.get("checkpoint_selection", "last"))
    if ckpt_policy not in ("last", "internal_val"):
        raise ValueError(f"training.checkpoint_selection must be 'last' or 'internal_val', got {ckpt_policy!r}")
    print(
        f"[{run_name}] checkpoint={ckpt_policy} | internal-val classes present: "
        f"{sorted({r.class_name for r in internal_val_recs})}"
    )

    def _run_stage(stage: str, n_epochs: int, opt, sched, train_backbone: bool) -> str:
        """Train one stage; save best_<stage>.pt and last_<stage>.pt; return the chosen path."""
        best_path = os.path.join(run_dir, f"best_{stage}.pt")
        last_path = os.path.join(run_dir, f"last_{stage}.pt")
        best_score = -1.0
        for epoch in range(1, n_epochs + 1):
            tr_loss = run_epoch(
                model, train_loader, criterion, opt, scaler, device,
                bool(tr_cfg["amp"]), float(tr_cfg["grad_clip"]), train_backbone=train_backbone,
            )
            sched.step()
            val_m = evaluate_target(model, internal_val_loader, "kvasir11", device, bool(tr_cfg["amp"]))
            score = val_m["macro_f1"]
            print(
                f"  [{stage.upper()} {epoch}/{n_epochs}] loss={tr_loss:.4f} | "
                f"int_val_f1={score:.4f} | int_val_mcc={val_m['mcc']:.4f}"
            )
            state = {"model_state_dict": model.state_dict(), "stage": stage, "epoch": epoch, "val_metrics": val_m}
            if score > best_score:
                best_score = score
                torch.save(state, best_path)
            if epoch == n_epochs:
                torch.save(state, last_path)
        return last_path if ckpt_policy == "last" else best_path

    # Stage 1: Linear Probe (frozen backbone)
    model.freeze_backbone()
    lp_epochs = int(tr_cfg["teacher_lp_epochs"])
    lp_opt = torch.optim.AdamW(
        model.head.parameters(),
        lr=float(tr_cfg["teacher_lp_lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    lp_sched = torch.optim.lr_scheduler.CosineAnnealingLR(lp_opt, T_max=lp_epochs)
    print(f"[{run_name}] Stage 1: Linear Probe ({lp_epochs} epochs) | train={len(train_recs)}, int_val={len(internal_val_recs)}")
    selected_ckpt = _run_stage("lp", lp_epochs, lp_opt, lp_sched, train_backbone=False)

    # Stage 2 (LP-FT only): low-LR full fine-tuning from the chosen LP checkpoint, saved separately
    if args.mode == "lpft":
        state = torch.load(selected_ckpt, map_location="cpu")
        model.load_state_dict(state["model_state_dict"])
        model.unfreeze_backbone()
        ft_epochs = int(tr_cfg["teacher_ft_epochs"])
        ft_opt = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": float(tr_cfg["teacher_ft_backbone_lr"])},
                {"params": model.head.parameters(), "lr": float(tr_cfg["teacher_ft_head_lr"])},
            ],
            weight_decay=float(tr_cfg["weight_decay"]),
        )
        ft_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=ft_epochs)
        print(f"[{run_name}] Stage 2: Fine-Tune ({ft_epochs} epochs)")
        selected_ckpt = _run_stage("ft", ft_epochs, ft_opt, ft_sched, train_backbone=True)

    # final.pt = the checkpoint students distil from (always from this mode's own last stage)
    final_state = torch.load(selected_ckpt, map_location="cpu")
    final_state["checkpoint_selection"] = ckpt_policy
    torch.save(final_state, os.path.join(run_dir, "final.pt"))
    model.load_state_dict(final_state["model_state_dict"])
    print(f"[{run_name}] Using {os.path.basename(selected_ckpt)} -> final.pt")

    # Reference numbers only: the teacher mode used for distillation is pre-declared in
    # configs/experiments.yaml (training.teacher_mode) and applied to BOTH folds.
    clean_int = evaluate_target(model, internal_val_loader, "kvasir11", device, bool(tr_cfg["amp"]))
    shifted_int = evaluate_target(model, internal_val_shifted_loader, "kvasir11", device, bool(tr_cfg["amp"]))
    selection_info = {
        "mode": args.mode,
        "fold": args.fold,
        "checkpoint_selection": ckpt_policy,
        "internal_val_classes_present": sorted({r.class_name for r in internal_val_recs}),
        "internal_val_clean_macro_f1": clean_int["macro_f1"],
        "internal_val_clean_mcc": clean_int["mcc"],
        "internal_val_shifted_macro_f1": shifted_int["macro_f1"],
        "internal_val_shifted_mcc": shifted_int["mcc"],
        "note": (
            "Reference only. The distillation teacher is pre-declared via training.teacher_mode "
            "and used for both folds; internal val covers only part of the 11 classes."
        ),
    }
    save_json(selection_info, os.path.join(run_dir, "teacher_selection.json"))
    print(
        f"[{run_name}] Kvasir internal val (shifted, reference only): "
        f"macro_f1={shifted_int['macro_f1']:.4f}, mcc={shifted_int['mcc']:.4f}"
    )

    # Final untouched test evaluation on Kvasir-11 (all + disjoint), SEE-AI-7, CV2024-test-8
    all_results = evaluate_all_targets(model, cfg, val_fold=args.fold, device=device)
    all_results["_meta"] = {"checkpoint_selection": ckpt_policy, "stage": final_state["stage"], "epoch": final_state["epoch"]}
    save_json(all_results, os.path.join(run_dir, "eval_results.json"))
    print(f"[{run_name}] Finished. Test Summary:")
    for k, v in all_results.items():
        if k.startswith("_"):
            continue
        missing = v.get("classes_without_support") or []
        note = f" | NO SUPPORT: {missing}" if missing else ""
        print(f"  {k}: macro_f1={v['macro_f1']:.4f}, mcc={v['mcc']:.4f}, bal_acc={v['balanced_acc']:.4f}{note}")


if __name__ == "__main__":
    main()
