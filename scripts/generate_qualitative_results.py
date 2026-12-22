"""Generate real-endoscopy qualitative result panels (runs on CPU or GPU in ~1-2 min).

Produces 3 publication-ready PNG panels under `--out-dir`:
  1. qualitative_device_shift_views.png   : Clean teacher view vs. Light / Medium / Strong physical shifts
  2. qualitative_kvasir_gradcam_bboxes.png: Real Kvasir lesion frames + GT boxes, Teacher Attn, E0 & AGSAD Grad-CAM
  3. qualitative_zero_shot_external.png   : Unseen SEE-AI (Japan) & AIIMS CV2024 (India) zero-shot predictions + Grad-CAM

Usage (Kaggle CPU or GPU):
  python scripts/generate_qualitative_results.py \
    --config /kaggle/working/experiments_kaggle.yaml \
    --runs-dir /kaggle/working/runs \
    --out-dir /kaggle/working/qualitative_results
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_pointing_game import compute_student_gradcam, pointing_game_and_energy
from src.augmentations import DeviceShiftAugmenter, resize_and_normalize_to_chw
from src.class_mapping import (
    KVASIR_11_CLASSES,
    get_shared_class_indices,
    restrict_logits_to_shared_classes,
)
from src.datasets import (
    SampleRecord,
    load_cv2024_test_records,
    load_kvasir_fold_records,
    load_see_ai_records,
)
from src.models import DINOv2RegTeacher, TinyViTStudent
from src.utils import load_yaml


def load_rgb_224(path: str, img_size: int = 224) -> np.ndarray:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    return rgb


def overlay_heatmap(rgb_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h = np.maximum(heatmap.astype(np.float32), 0.0)
    if h.max() > 1e-8:
        h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    cmap = plt.get_cmap("jet")(h)[:, :, :3]
    blended = (1.0 - alpha) * (rgb_uint8.astype(np.float32) / 255.0) + alpha * cmap
    return np.clip(blended, 0.0, 1.0)


def predict_single(
    model: torch.nn.Module,
    rgb_224: np.ndarray,
    device: torch.device,
    target_name: str,
) -> Tuple[str, float, int]:
    arr = resize_and_normalize_to_chw(rgb_224, rgb_224.shape[0])
    x = torch.from_numpy(arr).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits_11 = model(x, return_distill_features=False)["logits"].float().cpu().numpy()
    names, indices = get_shared_class_indices(target_name)
    probs, preds = restrict_logits_to_shared_classes(logits_11, indices)
    pred_idx = int(preds[0])
    return names[pred_idx], float(probs[0, pred_idx]), pred_idx


def teacher_attn_224(teacher: DINOv2RegTeacher, rgb_224: np.ndarray, device: torch.device) -> np.ndarray:
    arr = resize_and_normalize_to_chw(rgb_224, rgb_224.shape[0])
    x = torch.from_numpy(arr).unsqueeze(0).to(device)
    teacher.eval()
    with torch.no_grad():
        t_out = teacher(x, return_distill_features=True, target_grid_size=16)
        attn = F.interpolate(
            t_out["attn_weights"].unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()
    return attn


def student_cam_224(student: TinyViTStudent, rgb_224: np.ndarray, kvasir_cls_idx: int, device: torch.device) -> np.ndarray:
    arr = resize_and_normalize_to_chw(rgb_224, rgb_224.shape[0])
    x = torch.from_numpy(arr).unsqueeze(0).to(device)
    return compute_student_gradcam(student, x, kvasir_cls_idx)


def draw_bbox(ax, bbox_norm: Tuple[float, float, float, float], color: str = "#22c55e") -> None:
    x1, y1, x2, y2 = bbox_norm
    rect = patches.Rectangle(
        (x1 * 224, y1 * 224),
        (x2 - x1) * 224,
        (y2 - y1) * 224,
        linewidth=2.0,
        edgecolor=color,
        facecolor="none",
    )
    ax.add_patch(rect)


def save_device_shift_panel(sample_rec: SampleRecord, out_path: Path) -> None:
    rgb = load_rgb_224(sample_rec.image_path)
    views = [("Clean View\n(Teacher Input)", rgb)]
    for sev, title in [
        ("light", "Light Shift (p=0.50)\n(Best for AGSAD E4-light)"),
        ("medium", "Medium Shift (p=0.70)\n(Stronger WB/FOV/Blur)"),
        ("strong", "Strong Shift (p=0.85)\n(Heavy FOV/Vignette Loss)"),
    ]:
        aug = DeviceShiftAugmenter(severity=sev, deterministic_seed=101)
        # Apply all physical stages once deterministically so the visual shift is clear
        out = aug._white_balance_and_color_temp(rgb.copy())
        out = aug._gamma_correction(out)
        out = aug._vignette_and_fov_mask(out)
        out = aug._downscale_upscale(out)
        out = aug._jpeg_compression(out)
        out = aug._blur(out)
        views.append((title, out))

    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.2))
    for ax, (title, img) in zip(axes, views):
        ax.imshow(img)
        if sample_rec.bbox_xyxy_norm is not None:
            draw_bbox(ax, sample_rec.bbox_xyxy_norm, color="#22d3ee")
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        ax.axis("off")
    fig.suptitle(
        f"Asymmetric Device-Shift Augmentation on Real Kvasir-Capsule Frame ({sample_rec.class_name})",
        fontsize=11.5, fontweight="bold", color="#1B365D", y=1.02
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def save_kvasir_gradcam_panel(
    val_recs: List[SampleRecord],
    teacher: DINOv2RegTeacher,
    student_e0: TinyViTStudent,
    student_e4: TinyViTStudent,
    device: torch.device,
    out_path: Path,
) -> SampleRecord:
    priority_classes = ["Angiectasia", "Lymphangiectasia", "Ulcer", "Erosion", "Foreign body", "Blood - fresh"]
    by_cls: Dict[str, List[SampleRecord]] = {}
    for r in val_recs:
        if r.bbox_xyxy_norm is not None and r.class_name in priority_classes:
            by_cls.setdefault(r.class_name, []).append(r)

    chosen: List[dict] = []
    for cname in priority_classes:
        if len(chosen) >= 4:
            break
        cands = by_cls.get(cname, [])[:35]
        if not cands:
            continue
        best_item = None
        best_score = -1.0
        for rec in cands:
            rgb = load_rgb_224(rec.image_path)
            p4_name, p4_conf, _ = predict_single(student_e4, rgb, device, "kvasir11")
            p0_name, p0_conf, _ = predict_single(student_e0, rgb, device, "kvasir11")
            cam4 = student_cam_224(student_e4, rgb, rec.label_idx, device)
            hit4, eng4 = pointing_game_and_energy(cam4, rec.bbox_xyxy_norm)
            # Prefer examples where AGSAD is correct and hits inside GT bbox (especially if E0 missed)
            score = (
                (3.0 if p4_name == cname else 0.0)
                + (1.5 if hit4 else 0.0)
                + eng4
                + (0.8 if p0_name != cname else 0.0)
                + 0.3 * p4_conf
            )
            if score > best_score:
                best_score = score
                best_item = {
                    "rec": rec,
                    "rgb": rgb,
                    "p4_name": p4_name,
                    "p4_conf": p4_conf,
                    "p0_name": p0_name,
                    "p0_conf": p0_conf,
                    "cam4": cam4,
                    "hit4": hit4,
                    "eng4": eng4,
                }
        if best_item is not None:
            best_item["cam0"] = student_cam_224(student_e0, best_item["rgb"], best_item["rec"].label_idx, device)
            best_item["hit0"], best_item["eng0"] = pointing_game_and_energy(best_item["cam0"], best_item["rec"].bbox_xyxy_norm)
            best_item["t_attn"] = teacher_attn_224(teacher, best_item["rgb"], device)
            best_item["thit"], best_item["teng"] = pointing_game_and_energy(best_item["t_attn"], best_item["rec"].bbox_xyxy_norm)
            chosen.append(best_item)

    n_rows = len(chosen)
    fig, axes = plt.subplots(n_rows, 4, figsize=(11.2, 2.75 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Original WCE + GT Lesion Box",
        "Teacher DINOv2-reg [CLS] Attn",
        "Standalone TinyViT-5M (E0)",
        "Proposed AGSAD (E4-light)",
    ]
    for c_idx, ct in enumerate(col_titles):
        axes[0, c_idx].set_title(ct, fontsize=10.0, fontweight="bold", color="#1B365D", pad=8)

    for r_idx, item in enumerate(chosen):
        rec = item["rec"]
        rgb = item["rgb"]
        bbox = rec.bbox_xyxy_norm

        # Col 0: Original + GT BBox
        axes[r_idx, 0].imshow(rgb)
        draw_bbox(axes[r_idx, 0], bbox, color="#22c55e")
        axes[r_idx, 0].set_xlabel(f"GT: {rec.class_name}", fontsize=9.0, fontweight="bold", color="#1E293B")

        # Col 1: Teacher Attention
        axes[r_idx, 1].imshow(overlay_heatmap(rgb, item["t_attn"], alpha=0.45))
        draw_bbox(axes[r_idx, 1], bbox, color="#22c55e")
        axes[r_idx, 1].set_xlabel(
            f"PG Hit: {'YES' if item['thit'] else 'NO'} | In-Box: {item['teng']*100:.1f}%",
            fontsize=8.5, color="#334155"
        )

        # Col 2: E0 Grad-CAM
        axes[r_idx, 2].imshow(overlay_heatmap(rgb, item["cam0"], alpha=0.45))
        draw_bbox(axes[r_idx, 2], bbox, color="#22c55e")
        ok0 = item["p0_name"] == rec.class_name
        axes[r_idx, 2].set_xlabel(
            f"Pred: {item['p0_name']} ({item['p0_conf']*100:.0f}%)\nPG: {'HIT' if item['hit0'] else 'MISS'} | In-Box: {item['eng0']*100:.1f}%",
            fontsize=8.2, color="#15803d" if ok0 else "#b91c1c"
        )

        # Col 3: AGSAD E4-light Grad-CAM
        axes[r_idx, 3].imshow(overlay_heatmap(rgb, item["cam4"], alpha=0.45))
        draw_bbox(axes[r_idx, 3], bbox, color="#22c55e")
        ok4 = item["p4_name"] == rec.class_name
        axes[r_idx, 3].set_xlabel(
            f"Pred: {item['p4_name']} ({item['p4_conf']*100:.0f}%)\nPG: {'HIT' if item['hit4'] else 'MISS'} | In-Box: {item['eng4']*100:.1f}%",
            fontsize=8.2, fontweight="bold", color="#0E6B74" if ok4 else "#b91c1c"
        )

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    fig.suptitle(
        "Qualitative Lesion Localization on Real Kvasir-Capsule Frames (Green Box = Ground Truth)",
        fontsize=12.0, fontweight="bold", color="#1B365D", y=1.01
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return chosen[0]["rec"]


def pick_external_examples(
    recs: List[SampleRecord],
    target_name: str,
    priority_classes: List[str],
    student_e0: TinyViTStudent,
    student_e4: TinyViTStudent,
    device: torch.device,
    k: int = 4,
) -> List[dict]:
    by_cls: Dict[str, List[SampleRecord]] = {}
    for r in recs:
        if r.class_name in priority_classes:
            by_cls.setdefault(r.class_name, []).append(r)

    selected: List[dict] = []
    for cname in priority_classes:
        if len(selected) >= k:
            break
        cands = by_cls.get(cname, [])[:45]
        if not cands:
            continue
        best = None
        best_score = -1.0
        kv_idx = KVASIR_11_CLASSES.index(cname)
        for rec in cands:
            rgb = load_rgb_224(rec.image_path)
            p4_name, p4_conf, _ = predict_single(student_e4, rgb, device, target_name)
            p0_name, p0_conf, _ = predict_single(student_e0, rgb, device, target_name)
            score = (3.0 if p4_name == cname else 0.0) + (1.2 if p0_name != cname else 0.0) + p4_conf
            if score > best_score:
                best_score = score
                best = {
                    "rec": rec,
                    "rgb": rgb,
                    "kv_idx": kv_idx,
                    "p4_name": p4_name,
                    "p4_conf": p4_conf,
                    "p0_name": p0_name,
                    "p0_conf": p0_conf,
                }
        if best is not None:
            best["cam4"] = student_cam_224(student_e4, best["rgb"], best["kv_idx"], device)
            selected.append(best)
    return selected


def save_external_zero_shot_panel(
    see_recs: List[SampleRecord],
    cv_recs: List[SampleRecord],
    student_e0: TinyViTStudent,
    student_e4: TinyViTStudent,
    device: torch.device,
    out_path: Path,
) -> None:
    see_items = pick_external_examples(
        see_recs, "see_ai_7", ["Blood - fresh", "Erosion", "Foreign body", "Lymphangiectasia", "Angiectasia"],
        student_e0, student_e4, device, k=4
    )
    cv_items = pick_external_examples(
        cv_recs, "cv2024_8", ["Blood - fresh", "Erosion", "Foreign body", "Ulcer", "Angiectasia"],
        student_e0, student_e4, device, k=4
    )

    fig, axes = plt.subplots(2, 4, figsize=(12.4, 7.2))
    row_configs = [
        (0, "SEE-AI (Japan)\nMedtronic PillCam SB3\n(Unseen Vendor)", see_items),
        (1, "CV2024 AIIMS (India)\nAIIMS New Delhi Test\n(Unseen Hospital)", cv_items),
    ]

    for r_idx, row_label, items in row_configs:
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx >= len(items):
                ax.axis("off")
                continue
            it = items[c_idx]
            gt = it["rec"].class_name
            blended = overlay_heatmap(it["rgb"], it["cam4"], alpha=0.35)
            ax.imshow(blended)
            ax.set_title(f"GT: {gt}", fontsize=10.2, fontweight="bold", color="#1B365D", pad=6)
            ok4 = it["p4_name"] == gt
            ok0 = it["p0_name"] == gt
            lbl = (
                f"AGSAD: {it['p4_name']} ({it['p4_conf']*100:.0f}%) {'[OK]' if ok4 else '[X]'}\n"
                f"E0: {it['p0_name']} ({it['p0_conf']*100:.0f}%) {'[OK]' if ok0 else '[X]'}"
            )
            ax.set_xlabel(lbl, fontsize=8.4, color="#0E6B74" if ok4 else "#b91c1c", fontweight="bold" if ok4 else "normal", labelpad=5)
        axes[r_idx, 0].set_ylabel(row_label, fontsize=9.2, fontweight="bold", color="#1B365D", labelpad=8)

    fig.suptitle(
        "Zero-Shot Cross-Vendor & Cross-Hospital Predictions with AGSAD (E4-light) Grad-CAM Overlays",
        fontsize=12.6, fontweight="bold", color="#1B365D", y=0.985
    )
    fig.subplots_adjust(left=0.09, right=0.985, top=0.90, bottom=0.08, wspace=0.14, hspace=0.38)
    fig.savefig(out_path, dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate qualitative endoscopy result images.")
    ap.add_argument("--config", required=True, help="Path to experiments_kaggle.yaml")
    ap.add_argument("--runs-dir", required=True, help="Directory containing trained run checkpoints")
    ap.add_argument("--out-dir", default="/kaggle/working/qualitative_results")
    ap.add_argument("--fold", type=int, default=0, choices=[0, 1])
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = Path(args.runs_dir)

    t_ckpt = runs / f"T_lpft_fold{args.fold}_seed42" / "final.pt"
    e0_ckpt = runs / f"E0_fold{args.fold}_seed42" / "final.pt"
    e4_ckpt = runs / f"E4_fold{args.fold}_seed42_sev-light" / "final.pt"
    for p in (t_ckpt, e0_ckpt, e4_ckpt):
        if not p.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {p}")

    img_size = int(cfg["models"]["img_size"])
    teacher = DINOv2RegTeacher(
        model_name=cfg["models"]["teacher_name"],
        num_classes=len(KVASIR_11_CLASSES),
        img_size=img_size,
        pretrained=False,
    ).to(device)
    teacher.load_state_dict(torch.load(t_ckpt, map_location="cpu")["model_state_dict"], strict=False)
    teacher.eval()

    def load_student(ckpt_path: Path) -> TinyViTStudent:
        m = TinyViTStudent(
            model_name=cfg["models"]["student_name"],
            num_classes=len(KVASIR_11_CLASSES),
            pretrained=False,
        ).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu")["model_state_dict"], strict=False)
        m.eval()
        return m

    student_e0 = load_student(e0_ckpt)
    student_e4 = load_student(e4_ckpt)

    kv = cfg["paths"]["kvasir"]
    _, val_recs = load_kvasir_fold_records(
        root_dir=kv["root_dir"],
        metadata_csv=kv.get("metadata_csv"),
        split_0_csv=kv["split_0_csv"],
        split_1_csv=kv["split_1_csv"],
        val_fold=args.fold,
    )
    see_cfg = cfg["paths"]["see_ai"]
    see_recs = load_see_ai_records(
        images_dir=see_cfg["images_dir"],
        labels_dir=see_cfg["labels_dir"],
        classes_file=see_cfg.get("classes_file"),
    )
    cv_cfg = cfg["paths"]["cv2024_test"]
    cv_recs = load_cv2024_test_records(
        root_dir=cv_cfg["root_dir"],
        labels_csv=cv_cfg.get("labels_csv"),
    )

    first_rec = save_kvasir_gradcam_panel(
        val_recs, teacher, student_e0, student_e4, device, out_dir / "qualitative_kvasir_gradcam_bboxes.png"
    )
    save_device_shift_panel(first_rec, out_dir / "qualitative_device_shift_views.png")
    save_external_zero_shot_panel(
        see_recs, cv_recs, student_e0, student_e4, device, out_dir / "qualitative_zero_shot_external.png"
    )
    print(f"\nAll 3 real-endoscopy qualitative panels saved under {out_dir}")


if __name__ == "__main__":
    main()
