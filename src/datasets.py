"""Dataset parsers and PyTorch Dataset wrappers for Kvasir-Capsule, SEE-AI, and CV2024.

Fixes applied from real-data audit:
  1. Kvasir-Capsule official folds share 7 of 43 videos (arXiv:2611.13245).
     Instead of crashing, we warn clearly, keep the official split for comparability,
     and tag each test-fold record with `is_shared_video` so evaluation reports BOTH:
       - `kvasir11_all` (all official fold frames)
       - `kvasir11_disjoint` (strictly non-shared-video frames)
  2. Reads authoritative labels directly from `split_0.csv` / `split_1.csv` (matching
     real GitHub split strings like 'Normal', 'Erythematous', 'Blood', 'Foreign Bodies',
     'Ileo-cecal valve'), merging `video_id` and bounding boxes from `metadata.csv`.
  3. Supports BOTH `x1..y4` (real OSF metadata.csv) and `bx1..by4` bbox column names.
  4. Provides `split_train_internal_val` to carve out a video-disjoint internal
     validation set from the training fold so the official held-out test fold is
     NEVER used for checkpoint selection.
  5. Requires explicit `classes_file` (SEE-AI's Kaggle `data.yaml`) for SEE-AI
     unless `allow_default_names=True` is explicitly set (unit tests only).
"""

from __future__ import annotations

import os
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from src.augmentations import PairedWCETransform
from src.class_mapping import (
    CV2024_TO_KVASIR,
    KVASIR_11_CLASSES,
    KVASIR_CLASS_TO_IDX,
    KVASIR_EXCLUDED_CLASSES,
    SEE_AI_TEST_ONLY_YOLO_NAMES,
    SEE_AI_TO_KVASIR,
    SHARED_7_SEE_AI_CLASSES,
    SHARED_8_CV2024_CLASSES,
    assert_cv2024_test_only_path,
    normalize_kvasir_label,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SampleRecord:
    image_path: str
    label_idx: int
    class_name: str
    video_id: Optional[str] = None
    is_shared_video: bool = False
    # Optional normalized [x1, y1, x2, y2] in [0, 1] for pointing-game evaluation
    bbox_xyxy_norm: Optional[Tuple[float, float, float, float]] = None


def _build_filename_index(root_dir: str) -> Dict[str, str]:
    """Recursively index image filenames -> full path under root_dir."""
    index: Dict[str, str] = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if Path(fn).suffix.lower() in IMAGE_EXTS:
                index[fn] = os.path.join(dirpath, fn)
    return index


def _parse_kvasir_bbox(row: pd.Series) -> Optional[Tuple[float, float, float, float]]:
    """Extract normalized [x1, y1, x2, y2] from Kvasir-Capsule metadata row.

    Supports both `x1..x4, y1..y4` (real OSF metadata.csv) and `bx1..bx4, by1..by4`.
    """
    for prefix in ("", "b"):
        x_cols = [f"{prefix}x{i}" for i in (1, 2, 3, 4)]
        y_cols = [f"{prefix}y{i}" for i in (1, 2, 3, 4)]
        if all(c in row.index for c in x_cols + y_cols):
            xs = [row[c] for c in x_cols]
            ys = [row[c] for c in y_cols]
            if all(pd.notna(v) for v in xs + ys):
                x1, x2 = float(min(xs)), float(max(xs))
                y1, y2 = float(min(ys)), float(max(ys))
                # Kvasir-Capsule images are 336x336; normalize if coordinates are in pixels
                if max(x2, y2) > 1.5:
                    x1, x2 = x1 / 336.0, x2 / 336.0
                    y1, y2 = y1 / 336.0, y2 / 336.0
                if x2 > x1 and y2 > y1:
                    return (
                        max(0.0, min(1.0, x1)),
                        max(0.0, min(1.0, y1)),
                        max(0.0, min(1.0, x2)),
                        max(0.0, min(1.0, y2)),
                    )
    return None


def _infer_video_prefix(filename: str) -> str:
    """Kvasir filenames follow `<video_prefix>_<frame>.jpg` (e.g. `04a78ef00c5245e0_1234.jpg`)."""
    stem = Path(filename).stem
    return stem.split("_")[0] if "_" in stem else stem


def _parse_split_df(split_csv: str) -> pd.DataFrame:
    df = pd.read_csv(split_csv, sep=None, engine="python")
    df.columns = [c.strip().lower() for c in df.columns]
    fn_col = next(
        (c for c in ("filename", "file", "image", "img") if c in df.columns),
        df.columns[0],
    )
    lbl_col = next(
        (c for c in ("label", "finding_class", "class", "category") if c in df.columns),
        None,
    )
    out = pd.DataFrame()
    out["filename"] = df[fn_col].astype(str).map(lambda s: os.path.basename(s.strip()))
    if lbl_col is not None:
        out["split_label"] = df[lbl_col].astype(str).str.strip()
    else:
        out["split_label"] = None
    return out


def load_kvasir_fold_records(
    root_dir: str,
    metadata_csv: Optional[str],
    split_0_csv: str,
    split_1_csv: str,
    val_fold: int = 0,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    """Load official 2-fold Kvasir-Capsule train and held-out test-fold records.

    - Uses labels directly from the official split CSVs (falling back to metadata.csv
      only if the split CSV has no label column).
    - Drops the 3 excluded classes (Blood - hematin, Polyp, Ampulla of Vater).
    - Warns (rather than crashing) on the 7 videos shared between official folds and
      sets `is_shared_video=True` on affected held-out records so evaluation reports
      both `kvasir11_all` and `kvasir11_disjoint`.
    """
    if val_fold not in (0, 1):
        raise ValueError(f"val_fold must be 0 or 1, got {val_fold}")

    s0 = _parse_split_df(split_0_csv)
    s1 = _parse_split_df(split_1_csv)

    overlap_files = set(s0["filename"]) & set(s1["filename"])
    if overlap_files:
        raise ValueError(
            f"Official Kvasir folds share {len(overlap_files)} identical filenames!"
        )

    test_df = s0 if val_fold == 0 else s1
    train_df = s1 if val_fold == 0 else s0

    # Build metadata lookup for video_id, fallback label, and bounding boxes
    meta_by_fn: Dict[str, dict] = {}
    if metadata_csv and os.path.isfile(metadata_csv):
        meta = pd.read_csv(metadata_csv, sep=None, engine="python")
        meta.columns = [c.strip().lower() for c in meta.columns]
        m_fn_col = "filename" if "filename" in meta.columns else meta.columns[0]
        m_lbl_col = next(
            (c for c in ("finding_class", "label", "class") if c in meta.columns), None
        )
        m_vid_col = "video_id" if "video_id" in meta.columns else None
        for _, row in meta.iterrows():
            fn = os.path.basename(str(row[m_fn_col]).strip())
            meta_by_fn[fn] = {
                "label": str(row[m_lbl_col]).strip() if m_lbl_col and pd.notna(row[m_lbl_col]) else None,
                "video_id": str(row[m_vid_col]).strip() if m_vid_col and pd.notna(row[m_vid_col]) else None,
                "bbox": _parse_kvasir_bbox(row),
            }

    fn_index = _build_filename_index(root_dir)

    def _build_records(df: pd.DataFrame) -> List[SampleRecord]:
        recs: List[SampleRecord] = []
        for _, row in df.iterrows():
            fn = row["filename"]
            if fn not in fn_index:
                continue
            m = meta_by_fn.get(fn, {})
            raw_lbl = row["split_label"] if pd.notna(row["split_label"]) and row["split_label"] else m.get("label")
            if not raw_lbl:
                continue
            canon = normalize_kvasir_label(str(raw_lbl))
            if canon in KVASIR_EXCLUDED_CLASSES:
                continue
            vid = m.get("video_id") or _infer_video_prefix(fn)
            recs.append(
                SampleRecord(
                    image_path=fn_index[fn],
                    label_idx=KVASIR_CLASS_TO_IDX[canon],
                    class_name=canon,
                    video_id=vid,
                    is_shared_video=False,
                    bbox_xyxy_norm=m.get("bbox"),
                )
            )
        return recs

    train_records = _build_records(train_df)
    test_records = _build_records(test_df)

    train_videos = {r.video_id for r in train_records if r.video_id}
    test_videos = {r.video_id for r in test_records if r.video_id}
    shared_videos = train_videos & test_videos

    if shared_videos:
        n_shared_test = 0
        for r in test_records:
            if r.video_id in shared_videos:
                r.is_shared_video = True
                n_shared_test += 1
        warnings.warn(
            f"Official Kvasir-Capsule folds share {len(shared_videos)} source videos "
            f"({n_shared_test}/{len(test_records)} held-out fold frames). Keeping official "
            f"splits for comparability and tagging shared-video frames so evaluation "
            f"reports both `kvasir11_all` and `kvasir11_disjoint`.",
            UserWarning,
            stacklevel=2,
        )

    return train_records, test_records


def split_train_internal_val(
    train_records: Sequence[SampleRecord],
    val_video_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    """Carve out a video-disjoint internal validation split from training records.

    Prevents test-fold peeking during epoch checkpoint selection and teacher selection.
    Ensures every class present in `train_records` keeps at least one video in train.
    """
    by_video: Dict[str, List[SampleRecord]] = defaultdict(list)
    for r in train_records:
        vid = r.video_id or _infer_video_prefix(os.path.basename(r.image_path))
        by_video[vid].append(r)

    videos = sorted(by_video.keys())
    if len(videos) < 2:
        return list(train_records), list(train_records)

    # Track how many videos contain each class so we never remove all videos of a class from train
    class_video_counts: Dict[int, int] = defaultdict(int)
    video_classes: Dict[str, set] = {}
    for v, recs in by_video.items():
        cs = {r.label_idx for r in recs}
        video_classes[v] = cs
        for c in cs:
            class_video_counts[c] += 1

    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(videos))
    target_val_vids = max(1, int(round(len(videos) * val_video_fraction)))

    val_vids: set = set()
    for v in perm:
        if len(val_vids) >= target_val_vids:
            break
        # Only move video to internal val if every class in it still has >= 1 video left in train
        if all(class_video_counts[c] > 1 for c in video_classes[v]):
            val_vids.add(v)
            for c in video_classes[v]:
                class_video_counts[c] -= 1

    if not val_vids:
        # Fallback: frame-level stratified 15% if dataset is tiny (e.g. unit tests)
        val_vids.add(perm[0])

    tr_out = [r for v in videos if v not in val_vids for r in by_video[v]]
    va_out = [r for v in videos if v in val_vids for r in by_video[v]]
    return tr_out, va_out


def _load_see_ai_class_names(
    classes_file: Optional[str], allow_default_names: bool = False
) -> List[str]:
    if classes_file is None:
        if not allow_default_names:
            raise ValueError(
                "SEE-AI `classes_file` (pointing to Kaggle SEE-AI's data.yaml or classes.txt) "
                "is REQUIRED so YOLO class IDs are never silently misaligned. "
                "Set `paths.see_ai.classes_file` in configs/experiments.yaml."
            )
        return list(SEE_AI_TEST_ONLY_YOLO_NAMES)
    p = Path(classes_file)
    if not p.is_file():
        raise FileNotFoundError(f"SEE-AI classes_file not found: {classes_file!r}")
    if p.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        with open(p, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        names = cfg.get("names")
        if names is None:
            raise ValueError(f"YAML file {classes_file!r} has no 'names' field.")
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
        return [str(x) for x in names]
    with open(p, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_see_ai_records(
    images_dir: str,
    labels_dir: str,
    classes_file: Optional[str],
    allow_default_names: bool = False,
) -> List[SampleRecord]:
    """Parse SEE-AI YOLO annotations into single-label 7-class external test records."""
    yolo_names = _load_see_ai_class_names(classes_file, allow_default_names=allow_default_names)
    shared_to_idx = {name: idx for idx, name in enumerate(SHARED_7_SEE_AI_CLASSES)}

    label_index: Dict[str, str] = {}
    if os.path.isdir(labels_dir):
        for dirpath, _, filenames in os.walk(labels_dir):
            for fn in filenames:
                if fn.lower().endswith(".txt"):
                    label_index[Path(fn).stem] = os.path.join(dirpath, fn)

    records: List[SampleRecord] = []
    for dirpath, _, filenames in os.walk(images_dir):
        for fn in sorted(filenames):
            if Path(fn).suffix.lower() not in IMAGE_EXTS:
                continue
            img_path = os.path.join(dirpath, fn)
            stem = Path(fn).stem
            lbl_path = label_index.get(stem)

            raw_classes: set = set()
            if lbl_path and os.path.isfile(lbl_path):
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        cls_id = int(float(parts[0]))
                        if 0 <= cls_id < len(yolo_names):
                            raw_classes.add(" ".join(yolo_names[cls_id].strip().lower().split()))

            if len(raw_classes) == 0:
                canon = "Normal clean mucosa"
            elif len(raw_classes) == 1:
                raw_name = next(iter(raw_classes))
                canon = SEE_AI_TO_KVASIR.get(raw_name)
                if canon is None:
                    continue
            else:
                continue

            records.append(
                SampleRecord(
                    image_path=img_path,
                    label_idx=shared_to_idx[canon],
                    class_name=canon,
                )
            )
    return records


def load_cv2024_test_records(
    root_dir: str,
    labels_csv: Optional[str] = None,
) -> List[SampleRecord]:
    """Load ONLY the held-out AIIMS Delhi Capsule Vision 2024 test split (8 shared classes)."""
    assert_cv2024_test_only_path(root_dir)
    if labels_csv:
        assert_cv2024_test_only_path(labels_csv)

    shared_to_idx = {name: idx for idx, name in enumerate(SHARED_8_CV2024_CLASSES)}
    records: List[SampleRecord] = []

    if labels_csv and os.path.isfile(labels_csv):
        df = pd.read_csv(labels_csv)
        df.columns = [c.strip().lower() for c in df.columns]
        fn_col = next(c for c in ("filename", "image", "image_path", "path") if c in df.columns)
        lbl_col = next(c for c in ("label", "class", "finding_class", "predicted_class") if c in df.columns)
        fn_index = _build_filename_index(root_dir)
        for _, row in df.iterrows():
            fn = os.path.basename(str(row[fn_col]).strip())
            if fn not in fn_index:
                continue
            raw = " ".join(str(row[lbl_col]).strip().lower().split())
            canon = CV2024_TO_KVASIR.get(raw)
            if canon is None:
                continue
            records.append(
                SampleRecord(
                    image_path=fn_index[fn],
                    label_idx=shared_to_idx[canon],
                    class_name=canon,
                )
            )
    else:
        for entry in sorted(os.scandir(root_dir), key=lambda e: e.name):
            if not entry.is_dir():
                continue
            canon = CV2024_TO_KVASIR.get(" ".join(entry.name.strip().lower().split()))
            if canon is None:
                continue
            for dirpath, _, filenames in os.walk(entry.path):
                for fn in sorted(filenames):
                    if Path(fn).suffix.lower() in IMAGE_EXTS:
                        records.append(
                            SampleRecord(
                                image_path=os.path.join(dirpath, fn),
                                label_idx=shared_to_idx[canon],
                                class_name=canon,
                            )
                        )
    return records


def compute_class_counts(records: Sequence[SampleRecord], num_classes: int) -> np.ndarray:
    """Return integer per-class sample counts of shape (num_classes,)."""
    counts = np.zeros(num_classes, dtype=np.int64)
    for r in records:
        counts[r.label_idx] += 1
    return counts


class WCEPairedDataset:
    """PyTorch-compatible Dataset returning (teacher_tensor, student_tensor, label)."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        transform: PairedWCETransform,
        return_bbox: bool = False,
    ) -> None:
        self.records = list(records)
        self.transform = transform
        self.return_bbox = return_bbox

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        import torch

        rec = self.records[idx]
        with Image.open(rec.image_path) as im:
            img_rgb = np.asarray(im.convert("RGB"))

        t_arr, s_arr = self.transform(img_rgb)
        t_tensor = torch.from_numpy(t_arr)
        s_tensor = torch.from_numpy(s_arr)
        label = torch.tensor(rec.label_idx, dtype=torch.long)

        if self.return_bbox:
            bbox = rec.bbox_xyxy_norm if rec.bbox_xyxy_norm is not None else (-1.0, -1.0, -1.0, -1.0)
            return t_tensor, s_tensor, label, torch.tensor(bbox, dtype=torch.float32)
        return t_tensor, s_tensor, label
