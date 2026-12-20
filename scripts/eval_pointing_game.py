"""Week-3 Stretch Goal: Bounding-Box Pointing Game & Energy-Inside-Box Evaluation.

Evaluates whether TinyViT-5M's Grad-CAM heatmaps and DINOv2-reg's [CLS] attention
maps focus inside Kvasir-Capsule's ground-truth lesion bounding boxes
(Chung et al., arXiv:2503.09535).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.augmentations import PairedWCETransform
from src.class_mapping import KVASIR_11_CLASSES
from src.datasets import WCEPairedDataset, load_kvasir_fold_records
from src.models import DINOv2RegTeacher, TinyViTStudent
from src.utils import load_yaml, save_json


def pointing_game_and_energy(
    saliency_map: np.ndarray,
    bbox_xyxy_norm: Tuple[float, float, float, float],
) -> Tuple[bool, float]:
    """Compute (pointing_game_hit, inside_box_energy_ratio) on a 2D non-negative map.

    Args:
        saliency_map: 2D array of shape (H, W), values >= 0.
        bbox_xyxy_norm: Normalized (x1, y1, x2, y2) in [0, 1].
    """
    h, w = saliency_map.shape
    s = np.maximum(saliency_map.astype(np.float64), 0.0)
    x1, y1, x2, y2 = bbox_xyxy_norm

    # Peak location (y, x) -> normalized center coordinate in [0, 1]
    peak_idx = int(np.argmax(s))
    py, px = divmod(peak_idx, w)
    norm_x = (px + 0.5) / w
    norm_y = (py + 0.5) / h
    hit = (x1 <= norm_x <= x2) and (y1 <= norm_y <= y2)

    # Energy ratio inside bounding box
    ix1 = max(0, int(np.floor(x1 * w)))
    iy1 = max(0, int(np.floor(y1 * h)))
    ix2 = min(w, int(np.ceil(x2 * w)))
    iy2 = min(h, int(np.ceil(y2 * h)))
    total_energy = float(s.sum())
    if total_energy <= 1e-12 or ix2 <= ix1 or iy2 <= iy1:
        return hit, 0.0
    inside_energy = float(s[iy1:iy2, ix1:ix2].sum())
    return hit, inside_energy / total_energy


def compute_student_gradcam(
    student: TinyViTStudent, x: torch.Tensor, target_class: int
) -> np.ndarray:
    """Compute Grad-CAM map on TinyViT-5M's 7x7 final spatial feature map."""
    student.eval()
    x = x.requires_grad_(True)
    out = student(x, return_distill_features=False)
    feat = out["spatial_raw"]  # (1, 320, 7, 7)
    feat.retain_grad()
    score = out["logits"][0, target_class]
    student.zero_grad()
    score.backward()

    grads = feat.grad[0]            # (320, 7, 7)
    acts = feat.detach()[0]         # (320, 7, 7)
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=0))  # (7, 7)
    cam_up = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
    )[0, 0]
    return cam_up.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pointing game on Kvasir-Capsule bboxes.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--student-ckpt", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, default=None)
    parser.add_argument("--fold", type=int, choices=[0, 1], required=True)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--out", type=str, default="runs/pointing_game.json")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = int(cfg["models"]["img_size"])

    kv = cfg["paths"]["kvasir"]
    _, val_recs = load_kvasir_fold_records(
        root_dir=kv["root_dir"],
        metadata_csv=kv["metadata_csv"],
        split_0_csv=kv["split_0_csv"],
        split_1_csv=kv["split_1_csv"],
        val_fold=args.fold,
    )
    bbox_recs = [r for r in val_recs if r.bbox_xyxy_norm is not None][: args.max_samples]
    if not bbox_recs:
        print("No bounding-box annotations found in Kvasir-Capsule validation metadata.")
        return

    loader = DataLoader(
        WCEPairedDataset(bbox_recs, PairedWCETransform(img_size=img_size, is_train=False), return_bbox=True),
        batch_size=1,
        shuffle=False,
    )

    student = TinyViTStudent(
        model_name=cfg["models"]["student_name"],
        num_classes=len(KVASIR_11_CLASSES),
        pretrained=False,
    ).to(device)
    student.load_state_dict(torch.load(args.student_ckpt, map_location="cpu")["model_state_dict"], strict=False)

    teacher = None
    if args.teacher_ckpt:
        teacher = DINOv2RegTeacher(
            model_name=cfg["models"]["teacher_name"],
            num_classes=len(KVASIR_11_CLASSES),
            img_size=img_size,
            pretrained=False,
        ).to(device)
        teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location="cpu")["model_state_dict"], strict=False)
        teacher.eval()

    s_hits, s_energies = [], []
    t_hits, t_energies = [], []

    for t_img, s_img, label, bbox in loader:
        bbox_tuple = tuple(float(v) for v in bbox[0].tolist())
        cam = compute_student_gradcam(student, s_img.to(device), int(label.item()))
        hit, energy = pointing_game_and_energy(cam, bbox_tuple)
        s_hits.append(hit)
        s_energies.append(energy)

        if teacher is not None:
            with torch.no_grad():
                t_out = teacher(t_img.to(device), return_distill_features=True, target_grid_size=16)
                attn_map = F.interpolate(
                    t_out["attn_weights"].unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False
                )[0, 0].cpu().numpy()
            th, te = pointing_game_and_energy(attn_map, bbox_tuple)
            t_hits.append(th)
            t_energies.append(te)

    summary: Dict[str, object] = {
        "num_bbox_samples": len(s_hits),
        "student_pointing_acc": float(np.mean(s_hits)),
        "student_energy_in_box": float(np.mean(s_energies)),
    }
    if t_hits:
        summary["teacher_pointing_acc"] = float(np.mean(t_hits))
        summary["teacher_energy_in_box"] = float(np.mean(t_energies))

    print(summary)
    save_json(summary, args.out)


if __name__ == "__main__":
    main()
