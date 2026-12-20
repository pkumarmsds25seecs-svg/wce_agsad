# Running WCE-AGSAD Free on Kaggle (`GPU T4 x2`)

## 1. Datasets to Attach
Create or attach 4 Kaggle Input Datasets to your notebook:
1. **Codebase:** Upload `wce_agsad_code.zip` as a private Kaggle dataset (or upload the `wce_agsad/` folder).
2. **Kvasir-Capsule:** Kaggle dataset containing `labelled_images/`, `metadata.csv`, `split_0.csv`, `split_1.csv`.
3. **SEE-AI (`kyucapsule`):** Kaggle dataset containing `images/`, `labels/`, `data.yaml`.
4. **Capsule Vision 2024 (AIIMS Delhi test split ONLY):** Upload only the 4,385-frame held-out test split as a private Kaggle dataset (keep `test` in the folder name; never upload `train` or `validation`).

## 2. Notebook Settings (Same for Weeks 1, 2, 3)
- **Accelerator:** `GPU T4 x2` (2× 16 GB T4; counts as 1 quota-hour per wall-hour)
- **Internet:** **ON** (needed for `pip install timm>=1.0.9` and downloading `DINOv2-reg` + `TinyViT-5M` weights)
- **Execution mode:** **Save Version → Save & Run All (Commit)** so sessions run unattended up to 12 hours.

## 3. Chaining Week 1 → Week 2 → Week 3
1. **Week 1 (`notebooks/kaggle_week1.ipynb`):** Attach the 4 datasets above and **Save & Run All**. Outputs land in `/kaggle/working/runs`.
2. **Week 2 (`notebooks/kaggle_week2.ipynb`):** Duplicate/upload Week 2 notebook, attach the same 4 datasets **plus** the **Week 1 Notebook Output** (`+ Add Input` → `Notebook Output`). `prepare_kaggle_config.py` automatically restores completed runs and teacher `final.pt` checkpoints into `/kaggle/working/runs`.
3. **Week 3 (`notebooks/kaggle_week3.ipynb`):** Attach the 4 datasets **plus** the **Week 2 Notebook Output** and run. Download `/kaggle/working/runs/results_summary.csv`, `results_long.csv`, `efficiency_profile.json`, `pointing_game_fold0.json`, and `final.pt` checkpoints.

## 4. Optional: Splitting Across 2 Teammate Accounts
If you want to split Fold 0 and Fold 1 across two Kaggle accounts (60 GPU-hrs/week combined):
- Teammate A runs `--fold 0` (`bash scripts/run_kaggle_parallel.sh --week 1 --config /kaggle/working/experiments_kaggle.yaml --fold 0 --prune-intermediate`)
- Teammate B runs `--fold 1` (`--fold 1`)
- Combine both `runs/` folders before running `python scripts/aggregate_results.py`.
