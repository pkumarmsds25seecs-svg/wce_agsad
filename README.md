# Device-Shift-Aware Spatial Distillation: DINOv2-reg → TinyViT-5M for Wireless Capsule Endoscopy (CS867)

A complete, modular PyTorch + `timm` implementation of **Attention-Guided Spatial Asymmetric Distillation (AGSAD)** for cross-device Wireless Capsule Endoscopy (WCE) classification.

## Changes in this version (v3)
- Models are evaluated at the **last epoch** (`training.checkpoint_selection: last`); the internal validation split is monitoring-only because it covers just 5–6 of the 11 classes. Evaluated checkpoints are saved as `final.pt`.
- Teacher for distillation is **pre-declared** (`training.teacher_mode: lpft`) and used for both folds; `teacher_selection.json` is reference-only.
- Every result lists `per_class_support` and `classes_without_support`; retention ratios are given against both the full and the video-disjoint Kvasir fold.
- New `scripts/aggregate_results.py` builds mean ± std tables and never averages `kvasir11_disjoint` across folds.
- Week scripts read `paths.output_dir` and `training.teacher_mode` from the config (shared `scripts/_cfg.sh`).
- Profiler reports both GFLOPs and GMACs; removed the incorrect `lymphoid hyperplasia` → Lymphangiectasia alias.

## Research Design Summary
- **Training Source**: [Kvasir-Capsule](https://pmc.ncbi.nlm.nih.gov/articles/PMC8160146/) (Olympus Endocapsule EC-S10) — official 2-fold split, 11 evaluable classes (`Blood - hematin`, `Polyp`, and `Ampulla of Vater` dropped per official protocol). Because 7 of 43 videos overlap between the official splits ([arXiv:2611.13245](https://arxiv.org/abs/2611.13245)), evaluation reports both **`kvasir11_all`** (comparable to published papers) and **`kvasir11_disjoint`** (strictly non-shared-video frames). A video-disjoint **internal validation split** carved from the training fold is used for monitoring; models are evaluated at the **last epoch** of a fixed schedule (see *Checkpoint selection* below), so the held-out fold is never used to pick checkpoints.
- **External Test 1 (Cross-Vendor, 7 Shared Classes)**: [SEE-AI](https://pmc.ncbi.nlm.nih.gov/articles/PMC10288072/) (Medtronic PillCam SB3, Kyushu University; DEN Open 2023) — single-label frames parsed using SEE-AI's own Kaggle `data.yaml` + normal frames (`Angiectasia`, `Blood - fresh`, `Erosion`, `Erythema`, `Foreign body`, `Lymphangiectasia`, `Normal`).
- **External Test 2 (Cross-Hospital, 8 Shared Classes)**: [Capsule Vision 2024](https://arxiv.org/abs/2408.04940) — **ONLY the held-out AIIMS Delhi test split (4,385 frames)**. Train/val splits are strictly blocked in code because they contain Kvasir-Capsule frames.
- **Teacher**: `vit_base_patch14_reg4_dinov2.lvd142m` (DINOv2 ViT-B/14 with 4 register tokens; [Darcet et al., ICLR 2024](https://arxiv.org/abs/2309.16588)). Week 1 trains both `T_frozen` (linear probe) and `T_lpft` ([Kumar et al., ICLR 2022](https://arxiv.org/abs/2202.10054)) with separate per-stage checkpoints. The teacher used for distillation is **pre-declared** in the config (`training.teacher_mode: lpft`) and used for both folds; both external test sets stay untouched. Run live in FP16 during student training.
- **Student**: `tiny_vit_5m_224.dist_in22k_ft_in1k` (**5.08M parameters** with the 11-class head; 5.4M is the ImageNet-1k head; [Wu et al., ECCV 2022](https://arxiv.org/abs/2207.10666)).

## Experiment Matrix (20 Student Runs + 2 Fold-0 Ablations + Teachers)

| ID | Description | Folds × Seeds | Purpose |
| :--- | :--- | :--- | :--- |
| `E0` | TinyViT-5M + Cross-Entropy | 2 × 2 = 4 | Baseline |
| `E1` | Logit-Adjusted CE + Device-Shift Aug (no teacher) | 2 × 2 = 4 | Control (same loss & aug as KD runs) |
| `T_frozen` / `T_lpft` | DINOv2-reg frozen linear probe vs. LP-FT | 2 × 1 = 4 | Teacher references; `T_lpft` distils by default (`training.teacher_mode`) |
| `E2` | Symmetric KD (both see shifted view, global cosine + KL) | 2 × 2 = 4 | Standard distillation |
| `E3` | Asymmetric KD (teacher clean, student shifted, global cosine + KL) | 2 × 2 = 4 | Isolates clean-vs-shifted view transfer |
| `E4` | **AGSAD (Full)**: `E3` + attention-weighted 7×7 patch cosine + class-balanced KL | 2 × 2 = 4 | Proposed full method |
| `E4_no_attn` | `E4` with uniform 7×7 patch weights (no attention) | Fold 0 × 1 | Isolates attention weighting |
| `E4_no_cbkl` | `E4` with standard unweighted KL | Fold 0 × 1 | Isolates class-balanced KL |

## Quick Start (Google Colab / Kaggle GPU)

```bash
pip install -r requirements.txt
```

1. **Update paths in `configs/experiments.yaml`** (especially `paths.see_ai.classes_file` pointing to SEE-AI's Kaggle `data.yaml`). The week scripts read `paths.output_dir` and `training.teacher_mode` from this file, so resume checks always look in the right folder.
2. **Run by week** (each script skips runs that already have `eval_results.json`, so you can resume across Kaggle/Colab sessions):
```bash
bash scripts/run_week1.sh   # Teachers (T_frozen, T_lpft) + baselines (E0, E1)
bash scripts/run_week2.sh   # Distillation (E2, E3, E4) + fold-0 ablations, from T_<teacher_mode>
bash scripts/run_week3.sh   # Severity ablation + efficiency profiler + pointing game
```
Use another config with `CONFIG=path/to.yaml bash scripts/run_week1.sh`.
3. **Collect results** (also run automatically at the end of weeks 2 and 3):
```bash
python scripts/aggregate_results.py --config configs/experiments.yaml
```
Writes `results_long.csv` (one row per run × test set) and `results_summary.csv` (mean ± std).
4. **Run CPU unit tests**:
```bash
python tests/test_pipeline_no_torch.py
```

## Checkpoint selection
- Default `training.checkpoint_selection: last`: every model is evaluated at the final epoch of its fixed schedule (teacher: the final epoch of each stage). The checkpoint evaluated is saved as `final.pt`; students distil from the teacher's `final.pt`.
- Why not pick the best epoch on the internal validation split? On the real Kvasir-Capsule folds it contains only 5–6 of the 11 classes (rare lesions appear in only one or two videos, and a class's only training video is never moved out). Selecting epochs on it would ignore most rare lesions. Its scores are still logged every epoch in `train_history.json`, and `best_int_val.pt` / `best_lp.pt` / `best_ft.pt` are kept for reference. Set `checkpoint_selection: internal_val` to evaluate those instead.
- `teacher_selection.json` reports each teacher's clean and device-shifted internal-val scores for reference only.

## Reading the Kvasir results
- `kvasir11_all`: all frames of the official held-out fold — comparable to published papers.
- `kvasir11_disjoint`: only frames from videos that are not in both official folds. Class coverage differs by fold (fold 1 has **no** Erythema, Foreign body or Lymphangiectasia frames; fold 0 keeps 108 of 771 Angiectasia frames). Each result lists `classes_without_support` and `per_class_support`; macro-F1 and balanced accuracy average over the classes that are present. **Report disjoint results per fold; do not average them across folds.** `aggregate_results.py` follows this rule.
- Retention ratios (external ÷ in-domain on the same shared classes) are given against both references: `retention_*_vs_kvasir_all` and `retention_*_vs_kvasir_disjoint`, with `retention_*_reference_missing_classes` listing classes absent from the reference.

## Efficiency numbers
`profile_efficiency.py` uses PyTorch's `FlopCounterMode`, which counts a multiply-add as 2 FLOPs. It reports both `GFLOPs` and `GMACs` (= GFLOPs / 2); compare `GMACs` with papers and timm model cards (TinyViT-5M ≈ 1.3 GMACs).
