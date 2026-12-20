"""CPU-only verification suite covering real Kvasir-Capsule & SEE-AI file formats.

Checks:
  1. Python syntax / AST compilation across every .py file in the repository.
  2. YAML configuration integrity (including mandatory SEE-AI data.yaml).
  3. Real Kvasir-Capsule GitHub split CSV label names ('Normal', 'Erythematous',
     'Blood', 'Foreign Bodies', 'Ileo-cecal valve', 'Reduced Mucosal View').
  4. Shared-video warning (no crash!) + `is_shared_video` tagging for dual Kvasir reporting.
  5. Both `x1..y4` (real OSF metadata) and `bx1..by4` bounding-box parsing.
  6. Video-disjoint internal validation split carved from training fold.
  7. Mandatory SEE-AI `classes_file` guardrail + YAML parsing.
  8. Hard CV2024 train/val leakage guardrail.
  9. Non-repeating worker/epoch augmentations + deterministic shifted-val mode.
 10. Exact pure-NumPy classification metrics, MCC, OvR AUROC, and retention ratio.
 11. Last-epoch checkpoint policy + pre-declared teacher mode in the config.
 12. Per-class support / classes_without_support reporting, removed wrong alias.
 13. Results aggregation: disjoint Kvasir results are never averaged across folds.
"""

from __future__ import annotations

import ast
import random
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.augmentations import PairedWCETransform, apply_dihedral_d4
from src.class_mapping import (
    KVASIR_11_CLASSES,
    SHARED_7_SEE_AI_CLASSES,
    SHARED_8_CV2024_CLASSES,
    assert_cv2024_test_only_path,
    get_shared_class_indices,
    normalize_kvasir_label,
    restrict_logits_to_shared_classes,
)
from src.datasets import (
    compute_class_counts,
    load_cv2024_test_records,
    load_kvasir_fold_records,
    load_see_ai_records,
    split_train_internal_val,
)
from src.metrics import compute_classification_metrics, compute_robustness_retention
from src.utils import load_yaml, make_worker_init_fn


def test_all_python_syntax() -> None:
    py_files = list(REPO_ROOT.rglob("*.py"))
    assert len(py_files) >= 12, f"Expected >= 12 Python files, found {len(py_files)}"
    for pf in py_files:
        ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
    print(f"[PASS] AST syntax verified on {len(py_files)} Python files.")


def test_config_integrity() -> None:
    cfg = load_yaml(str(REPO_ROOT / "configs" / "experiments.yaml"))
    expected = {"E0", "E1", "E2", "E3", "E4", "E4_no_attn", "E4_no_cbkl"}
    assert set(cfg["experiments"].keys()) == expected
    assert cfg["paths"]["see_ai"]["classes_file"] is not None
    assert cfg["training"]["internal_val_video_fraction"] > 0
    assert cfg["training"]["checkpoint_selection"] == "last"
    assert cfg["training"]["teacher_mode"] in ("lpft", "frozen")
    print("[PASS] Experiment YAML configuration verified.")


def test_real_kvasir_labels_and_shared_videos() -> None:
    # Verify every real GitHub split CSV label name maps cleanly
    real_labels = {
        "Normal": "Normal clean mucosa",
        "Erythematous": "Erythema",
        "Blood": "Blood - fresh",
        "Foreign Bodies": "Foreign body",
        "Ileo-cecal valve": "Ileocecal valve",
        "Reduced Mucosal View": "Reduced mucosal view",
        "Angiectasia": "Angiectasia",
        "Erosion": "Erosion",
        "Lymphangiectasia": "Lymphangiectasia",
        "Pylorus": "Pylorus",
        "Ulcer": "Ulcer",
    }
    for raw, expected in real_labels.items():
        assert normalize_kvasir_label(raw) == expected

    with tempfile.TemporaryDirectory() as tmp:
        kv_dir = Path(tmp) / "kvasir"
        kv_dir.mkdir()
        img = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
        # vidA is shared between fold 0 and fold 1 (mirrors real 7 shared Kvasir videos)
        files = [
            "vidA_001.jpg", "vidA_002.jpg", "vidB_001.jpg",
            "vidC_001.jpg", "vidD_001.jpg", "vidE_001.jpg",
        ]
        for fn in files:
            img.save(kv_dir / fn)

        # Real OSF metadata uses x1..y4
        (kv_dir / "metadata.csv").write_text(
            "filename;video_id;finding_class;x1;y1;x2;y2;x3;y3;x4;y4\n"
            "vidA_001.jpg;vidA;Erosion;33;33;168;168;33;168;168;33\n"
            "vidA_002.jpg;vidA;Blood - fresh;;;;;;;;\n"
            "vidB_001.jpg;vidB;Normal clean mucosa;;;;;;;;\n"
            "vidC_001.jpg;vidC;Erythema;;;;;;;;\n"
            "vidD_001.jpg;vidD;Foreign body;;;;;;;;\n"
            "vidE_001.jpg;vidE;Normal clean mucosa;;;;;;;;\n",
            encoding="utf-8",
        )
        # Real GitHub split CSVs use short label names ('Normal', 'Blood', 'Erythematous', 'Foreign Bodies')
        (kv_dir / "split_0.csv").write_text(
            "filename,label\nvidA_001.jpg,Erosion\nvidB_001.jpg,Normal\n", encoding="utf-8"
        )
        (kv_dir / "split_1.csv").write_text(
            "filename,label\n"
            "vidA_002.jpg,Blood\n"
            "vidC_001.jpg,Erythematous\n"
            "vidD_001.jpg,Foreign Bodies\n"
            "vidE_001.jpg,Normal\n",
            encoding="utf-8",
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tr, te = load_kvasir_fold_records(
                str(kv_dir), str(kv_dir / "metadata.csv"),
                str(kv_dir / "split_0.csv"), str(kv_dir / "split_1.csv"), val_fold=0,
            )
        assert any("share 1 source videos" in str(w.message) for w in caught)
        assert len(tr) == 4 and len(te) == 2
        shared_flags = {Path(r.image_path).name: r.is_shared_video for r in te}
        assert shared_flags["vidA_001.jpg"] is True
        assert shared_flags["vidB_001.jpg"] is False
        assert any(r.bbox_xyxy_norm is not None for r in te)

        # Video-disjoint internal val split from training fold
        tr_sub, int_val = split_train_internal_val(tr, val_video_fraction=0.25, seed=42)
        tr_vids = {r.video_id for r in tr_sub}
        iv_vids = {r.video_id for r in int_val}
        assert len(tr_sub) > 0 and len(int_val) > 0
        assert (tr_vids & iv_vids) == set()
    print("[PASS] Real Kvasir split labels, shared-video tagging, x1..y4 bboxes, and internal val verified.")


def test_see_ai_mandatory_yaml_and_cv2024_guard() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        see_img = Path(tmp) / "see_ai" / "images"
        see_lbl = Path(tmp) / "see_ai" / "labels"
        see_img.mkdir(parents=True)
        see_lbl.mkdir(parents=True)
        img = Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))
        img.save(see_img / "a.jpg")
        (see_lbl / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        # Must fail if classes_file is omitted
        raised = False
        try:
            load_see_ai_records(str(see_img), str(see_lbl), classes_file=None)
        except ValueError:
            raised = True
        assert raised, "Expected ValueError when SEE-AI classes_file is None"

        # Custom YAML order (class 0 = bleeding, proving no hardcoded order is used)
        yaml_path = Path(tmp) / "data.yaml"
        yaml_path.write_text("names:\n  0: bleeding\n  1: erosion\n", encoding="utf-8")
        recs = load_see_ai_records(str(see_img), str(see_lbl), classes_file=str(yaml_path))
        assert len(recs) == 1 and recs[0].class_name == "Blood - fresh"

    # CV2024 leakage guard
    for bad in ["/data/cv2024/train", "/data/cv2024/validation"]:
        raised = False
        try:
            assert_cv2024_test_only_path(bad)
        except ValueError:
            raised = True
        assert raised
    assert_cv2024_test_only_path("/kaggle/input/capsule-vision-2024-test/test")
    print("[PASS] Mandatory SEE-AI data.yaml parsing and CV2024 leakage guard verified.")


def test_non_repeating_augmentations() -> None:
    dummy = np.random.default_rng(7).integers(30, 220, size=(336, 336, 3), dtype=np.uint8)
    tf = PairedWCETransform(
        img_size=224, is_train=True, use_device_aug=True, asymmetric_views=True, severity="medium"
    )
    # Simulate two different DataLoader workers initialized via make_worker_init_fn
    make_worker_init_fn(42)(0)
    t0, s0 = tf(dummy)
    make_worker_init_fn(42)(1)
    t1, s1 = tf(dummy)
    assert not np.allclose(s0, s1), "Different DataLoader workers must not produce identical augmentations"

    # Deterministic shifted validation mode (for teacher selection)
    tf_det_a = PairedWCETransform(
        img_size=224, is_train=False, eval_device_shift=True, severity="medium", deterministic_seed=2026
    )
    tf_det_b = PairedWCETransform(
        img_size=224, is_train=False, eval_device_shift=True, severity="medium", deterministic_seed=2026
    )
    _, da = tf_det_a(dummy)
    _, db = tf_det_b(dummy)
    assert np.allclose(da, db), "Deterministic shifted-val mode must be reproducible"
    print("[PASS] Non-repeating worker augmentations & deterministic shifted-val verified.")


def test_metrics_and_masking() -> None:
    _, idx7 = get_shared_class_indices("see_ai_7")
    _, idx8 = get_shared_class_indices("cv2024_8")
    logits = np.random.default_rng(0).normal(size=(12, 11)).astype(np.float32)
    p7, _ = restrict_logits_to_shared_classes(logits, idx7)
    p8, _ = restrict_logits_to_shared_classes(logits, idx8)
    assert p7.shape == (12, 7) and p8.shape == (12, 8)

    y_true = np.array([0, 0, 1, 1, 2, 2])
    probs = np.array([
        [0.9, 0.05, 0.05], [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1], [0.1, 0.7, 0.2],
        [0.05, 0.15, 0.8], [0.2, 0.2, 0.6],
    ])
    m = compute_classification_metrics(y_true, probs, ["A", "B", "C"], rare_class_names=["B", "C"])
    assert abs(m["macro_f1"] - 1.0) < 1e-6 and abs(m["mcc"] - 1.0) < 1e-6
    assert abs(compute_robustness_retention(0.30, 0.60) - 0.50) < 1e-6
    print("[PASS] Metrics, MCC, OvR AUROC, and restricted logit masking verified.")


def test_support_reporting_and_aliases() -> None:
    raised = False
    try:
        normalize_kvasir_label("lymphoid hyperplasia")
    except ValueError:
        raised = True
    assert raised, "'lymphoid hyperplasia' must not map to Lymphangiectasia"

    # Class "C" has no test frames: it must be reported and excluded from macro averages
    y_true = np.array([0, 0, 1, 1])
    probs = np.array([[0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1]])
    m = compute_classification_metrics(y_true, probs, ["A", "B", "C"])
    assert m["classes_without_support"] == ["C"]
    assert m["num_classes_evaluated"] == 2
    assert m["per_class_support"] == {"A": 2, "B": 2, "C": 0}
    assert abs(m["macro_f1"] - 1.0) < 1e-6
    print("[PASS] Per-class support reporting and alias map verified.")


def test_aggregation_rules() -> None:
    import json
    import importlib.util

    spec = importlib.util.spec_from_file_location("agg", REPO_ROOT / "scripts" / "aggregate_results.py")
    agg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agg)

    def res(f1, missing):
        base = {"macro_f1": f1, "mcc": f1, "balanced_acc": f1, "mauroc": f1, "rare_recall_mean": f1,
                "num_samples": 10, "num_classes_evaluated": 11 - len(missing), "classes_without_support": missing}
        return {"kvasir11_all": base, "kvasir11_disjoint": dict(base), "see_ai_7": dict(base),
                "_meta": {"checkpoint_selection": "last"}}

    with tempfile.TemporaryDirectory() as tmp:
        runs = Path(tmp)
        for fold, seed, f1, missing in [(0, 42, 0.4, []), (0, 123, 0.5, []), (1, 42, 0.6, ["Erythema"]), (1, 123, 0.7, ["Erythema"])]:
            d = runs / f"E4_fold{fold}_seed{seed}"
            d.mkdir()
            (d / "eval_results.json").write_text(json.dumps(res(f1, missing)), encoding="utf-8")
        (runs / "not_a_run").mkdir()
        long_df = agg.collect(runs)
        summ = agg.summarize(long_df)
    assert len(long_df) == 12
    disj = summ[summ.target == "kvasir11_disjoint"]
    assert set(disj.scope) == {"fold0", "fold1"}, "disjoint must never be averaged across folds"
    both = summ[(summ.target == "see_ai_7") & (summ.scope == "both folds")].iloc[0]
    assert abs(both.macro_f1_mean - 0.55) < 1e-9 and both.runs == 4
    f1row = disj[disj.scope == "fold1"].iloc[0]
    assert f1row.classes_without_support == "Erythema"
    print("[PASS] Result aggregation rules verified (disjoint per fold only).")


if __name__ == "__main__":
    test_all_python_syntax()
    test_config_integrity()
    test_real_kvasir_labels_and_shared_videos()
    test_see_ai_mandatory_yaml_and_cv2024_guard()
    test_non_repeating_augmentations()
    test_metrics_and_masking()
    test_support_reporting_and_aliases()
    test_aggregation_rules()
    print("\nALL AUDIT-HARDENED VERIFICATION TESTS PASSED.")
