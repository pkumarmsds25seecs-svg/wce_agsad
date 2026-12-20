"""Canonical class taxonomies, cross-dataset mappings, and leakage guards.

Kvasir-Capsule (Smedsrud et al., Sci. Data 2021) has 14 raw classes.
Its official 2-fold classification benchmark excludes 3 tiny/zero-support classes:
  - Blood - hematin (12 frames)
  - Ampulla of Vater (10 frames)
  - Polyp (55 frames)
leaving 11 evaluable classes.

Cross-dataset zero-shot evaluation uses restricted logit masking (arXiv:2607.22736):
  1. SEE-AI (PillCam SB3, Kyushu Univ., PMC10288072): 7 shared classes
     (SEE-AI has no Ulcer class, and Kvasir's Polyp is excluded from official folds).
  2. Capsule Vision 2024 held-out AIIMS test set (4,385 frames, arXiv:2408.04940):
     8 shared classes.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np

# Official 11 evaluable Kvasir-Capsule classes (alphabetical canonical order)
KVASIR_11_CLASSES: List[str] = [
    "Angiectasia",
    "Blood - fresh",
    "Erosion",
    "Erythema",
    "Foreign body",
    "Ileocecal valve",
    "Lymphangiectasia",
    "Normal clean mucosa",
    "Pylorus",
    "Reduced mucosal view",
    "Ulcer",
]

KVASIR_EXCLUDED_CLASSES: Tuple[str, ...] = (
    "Ampulla of Vater",
    "Blood - hematin",
    "Polyp",
)

# Rare pathological classes tracked separately for recall reporting
KVASIR_RARE_CLASSES: List[str] = [
    "Erythema",
    "Blood - fresh",
    "Erosion",
    "Lymphangiectasia",
    "Foreign body",
    "Ulcer",
    "Angiectasia",
]

KVASIR_CLASS_TO_IDX: Dict[str, int] = {
    name: idx for idx, name in enumerate(KVASIR_11_CLASSES)
}

# Normalize all real Kvasir-Capsule GitHub split CSV & metadata.csv label strings
KVASIR_ALIAS_MAP: Dict[str, str] = {
    # Angiectasia
    "angiectasia": "Angiectasia",
    "angioectasia": "Angiectasia",
    # Blood - fresh (official split CSVs use "Blood")
    "blood": "Blood - fresh",
    "blood - fresh": "Blood - fresh",
    "blood-fresh": "Blood - fresh",
    "blood_fresh": "Blood - fresh",
    "fresh blood": "Blood - fresh",
    # Erosion
    "erosion": "Erosion",
    # Erythema (official split CSVs use "Erythematous")
    "erythema": "Erythema",
    "erythematous": "Erythema",
    # Foreign body (official split CSVs use "Foreign Bodies")
    "foreign body": "Foreign body",
    "foreign_body": "Foreign body",
    "foreign bodies": "Foreign body",
    "foreign_bodies": "Foreign body",
    # Ileocecal valve (official split CSVs use "Ileo-cecal valve")
    "ileocecal valve": "Ileocecal valve",
    "ileocecal_valve": "Ileocecal valve",
    "ileo-cecal valve": "Ileocecal valve",
    "ileo cecal valve": "Ileocecal valve",
    # Lymphangiectasia
    "lymphangiectasia": "Lymphangiectasia",
    # Normal clean mucosa (official split CSVs use "Normal")
    "normal": "Normal clean mucosa",
    "normal clean mucosa": "Normal clean mucosa",
    "normal_clean_mucosa": "Normal clean mucosa",
    "normal mucosa": "Normal clean mucosa",
    # Pylorus
    "pylorus": "Pylorus",
    # Reduced mucosal view
    "reduced mucosal view": "Reduced mucosal view",
    "reduced_mucosal_view": "Reduced mucosal view",
    # Ulcer
    "ulcer": "Ulcer",
    # Excluded classes (mapped so loader can explicitly drop them)
    "ampulla of vater": "Ampulla of Vater",
    "ampulla_of_vater": "Ampulla of Vater",
    "blood - hematin": "Blood - hematin",
    "blood-hematin": "Blood - hematin",
    "blood_hematin": "Blood - hematin",
    "hematin": "Blood - hematin",
    "polyp": "Polyp",
}

# ---------------------------------------------------------------------------
# External Target 1: SEE-AI (PillCam SB3) -> 7 Shared Classes
# ---------------------------------------------------------------------------
# Fallback list ONLY for unit tests; real runs MUST pass Kaggle SEE-AI's data.yaml
SEE_AI_TEST_ONLY_YOLO_NAMES: List[str] = [
    "angiodysplasia",
    "erosion",
    "stenosis",
    "lymphangiectasia",
    "lymph follicle",
    "SMT",
    "polyp-like",
    "bleeding",
    "diverticulum",
    "erythema",
    "foreign body",
    "vein",
]

SHARED_7_SEE_AI_CLASSES: List[str] = [
    "Angiectasia",
    "Blood - fresh",
    "Erosion",
    "Erythema",
    "Foreign body",
    "Lymphangiectasia",
    "Normal clean mucosa",
]

# Maps normalized SEE-AI class name -> canonical Kvasir-11 class name
SEE_AI_TO_KVASIR: Dict[str, str] = {
    "angiodysplasia": "Angiectasia",
    "angiectasia": "Angiectasia",
    "angioectasia": "Angiectasia",
    "bleeding": "Blood - fresh",
    "blood": "Blood - fresh",
    "fresh blood": "Blood - fresh",
    "erosion": "Erosion",
    "erythema": "Erythema",
    "erythematous": "Erythema",
    "foreign body": "Foreign body",
    "foreign_body": "Foreign body",
    "foreign bodies": "Foreign body",
    "lymphangiectasia": "Lymphangiectasia",
    "normal": "Normal clean mucosa",
    "normal mucosa": "Normal clean mucosa",
    "normal clean mucosa": "Normal clean mucosa",
}

# ---------------------------------------------------------------------------
# External Target 2: Capsule Vision 2024 Held-Out AIIMS Test -> 8 Shared Classes
# ---------------------------------------------------------------------------
SHARED_8_CV2024_CLASSES: List[str] = [
    "Angiectasia",
    "Blood - fresh",
    "Erosion",
    "Erythema",
    "Foreign body",
    "Lymphangiectasia",
    "Normal clean mucosa",
    "Ulcer",
]

# Maps normalized CV2024 label -> canonical Kvasir-11 class name
CV2024_TO_KVASIR: Dict[str, str] = {
    "angioectasia": "Angiectasia",
    "angiectasia": "Angiectasia",
    "bleeding": "Blood - fresh",
    "blood - fresh": "Blood - fresh",
    "erosion": "Erosion",
    "erythema": "Erythema",
    "foreign body": "Foreign body",
    "foreign_body": "Foreign body",
    "lymphangiectasia": "Lymphangiectasia",
    "normal": "Normal clean mucosa",
    "normal clean mucosa": "Normal clean mucosa",
    "ulcer": "Ulcer",
}


def normalize_kvasir_label(raw_label: str) -> str:
    """Normalize a raw Kvasir-Capsule class string to canonical form."""
    key = " ".join(raw_label.strip().lower().split())
    if key in KVASIR_ALIAS_MAP:
        return KVASIR_ALIAS_MAP[key]
    raise ValueError(f"Unrecognized Kvasir-Capsule label: {raw_label!r}")


def get_shared_class_indices(target: str) -> Tuple[List[str], List[int]]:
    """Return (shared_class_names, kvasir_11_indices) for a given evaluation target.

    Args:
        target: One of 'kvasir11', 'see_ai_7', 'cv2024_8'.
    """
    t = target.lower()
    if t == "kvasir11":
        names = list(KVASIR_11_CLASSES)
    elif t == "see_ai_7":
        names = list(SHARED_7_SEE_AI_CLASSES)
    elif t == "cv2024_8":
        names = list(SHARED_8_CV2024_CLASSES)
    else:
        raise ValueError(f"Unknown evaluation target: {target!r}")
    indices = [KVASIR_CLASS_TO_IDX[n] for n in names]
    return names, indices


def restrict_logits_to_shared_classes(
    logits_11: np.ndarray,
    shared_kvasir_indices: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Mask Kvasir-11 logits to a shared class subset and renormalize via softmax.

    Follows the exact shared-label restriction protocol of arXiv:2607.22736.
    """
    if logits_11.ndim != 2 or logits_11.shape[1] != len(KVASIR_11_CLASSES):
        raise ValueError(
            f"Expected logits of shape (N, {len(KVASIR_11_CLASSES)}), got {logits_11.shape}"
        )
    sub = logits_11[:, list(shared_kvasir_indices)].astype(np.float64)
    sub = sub - np.max(sub, axis=1, keepdims=True)
    exp_sub = np.exp(sub)
    probs = exp_sub / np.sum(exp_sub, axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    return probs.astype(np.float32), preds


def assert_cv2024_test_only_path(path_str: str) -> None:
    """Hard guardrail preventing accidental evaluation on CV2024 train/val splits."""
    lowered = path_str.replace("\\", "/").lower()
    parts = [p for p in lowered.split("/") if p]
    forbidden = {"train", "training", "val", "valid", "validation"}
    for part in parts[-3:]:
        tokens = set(part.replace("-", "_").split("_"))
        if tokens & forbidden:
            raise ValueError(
                f"LEAKAGE GUARD TRIGGERED: CV2024 path {path_str!r} appears to point to "
                f"a train/validation split ({part!r}). Only the held-out AIIMS Delhi "
                f"test split (4,385 frames) may be used for external evaluation."
            )
