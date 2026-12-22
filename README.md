# WCE-AGSAD: Device-Shift-Aware Spatial Knowledge Distillation for Wireless Capsule Endoscopy

PyTorch + `timm` implementation of **Attention-Guided Spatial Asymmetric Distillation (AGSAD)** (`DINOv2 ViT-B/14-reg` $\rightarrow$ `TinyViT-5M`) for cross-vendor Wireless Capsule Endoscopy (WCE) classification.

## 1. Installation

Requires Python 3.10+ and PyTorch >= 2.1 (a 16 GB CUDA GPU such as NVIDIA T4 fits all runs at `batch_size=64` with FP16 AMP).

```bash
git clone https://github.com/pkumarmsds25seecs-svg/wce_agsad.git
cd wce_agsad
pip install -r requirements.txt
```

Run the CPU-only verification suite (no GPU or datasets required):
```bash
python tests/test_pipeline_no_torch.py
```

## 2. Datasets

1. **Kvasir-Capsule** (training & in-domain evaluation):
   - Images & `metadata.csv`: https://datasets.simula.no/kvasir-capsule/ (OSF: https://osf.io/dv2ag/)
   - Official `split_0.csv` & `split_1.csv`: https://github.com/simula/kvasir-capsule (`official_splits/`)
2. **SEE-AI (`kyucapsule`)** (external zero-shot test 1):
   - https://www.kaggle.com/datasets/capsuleyolo/kyucapsule (`SEE_AI_project_all_images/`, `SEE_AI_project_all_txt/`, `all_annotation.csv`)
3. **Capsule Vision 2024 — AIIMS Delhi Test Split ONLY** (external zero-shot test 2):
   - Figshare DOI: https://doi.org/10.6084/m9.figshare.27200664
   - Do **not** point to CV2024 `train` or `validation` splits (blocked in code to prevent Kvasir leakage).

## 3. Running the Project

### Option A: Local / Linux GPU
1. Set your dataset paths and `paths.output_dir` in `configs/experiments.yaml`.
2. Run the pipeline scripts in order (completed runs with `eval_results.json` are skipped automatically):
   ```bash
   bash scripts/run_week1.sh   # Teachers (T_frozen, T_lpft) + baselines (E0, E1)
   bash scripts/run_week2.sh   # Distillation (E2, E3, E4) + Fold-0 ablations
   bash scripts/run_week3.sh   # Severity ablations + efficiency profiler + Pointing Game
   ```
3. Run the 2-fold `light`-severity distillation suite (`E2`, `E3`, `E4`):
   ```bash
   for FOLD in 0 1; do
     for SEED in 42 123; do
       for EXP in E2 E3 E4; do
         python scripts/train_student.py \
           --config configs/experiments.yaml \
           --exp "$EXP" --fold "$FOLD" --seed "$SEED" \
           --teacher-ckpt "runs/T_lpft_fold${FOLD}_seed42/final.pt" \
           --aug-severity light
       done
     done
   done
   ```
4. Collect all results into CSV tables (`runs/results_long.csv` and `runs/results_summary.csv`):
   ```bash
   python scripts/aggregate_results.py --config configs/experiments.yaml
   ```
5. Generate the qualitative figures (CPU or GPU; needs all three datasets and the trained checkpoints):
   ```bash
   python scripts/generate_qualitative_results.py \
     --config configs/experiments.yaml \
     --runs-dir runs \
     --out-dir qualitative_results
   ```
   See [Section 4](#4-qualitative-results) for the required checkpoints and outputs.

### Option B: Kaggle (`GPU T4 x2`)
1. Attach 4 Kaggle Input Datasets: this repository, Kvasir-Capsule, `capsuleyolo/kyucapsule`, and the held-out AIIMS CV2024 test split.
2. Enable **Accelerator: `GPU T4 x2`** and **Internet: ON**.
3. Run the notebooks in order via **Save Version → Save & Run All (Commit)**, attaching each notebook's Output to the next:
   - `notebooks/kaggle_week1.ipynb`
   - `notebooks/kaggle_week2.ipynb`
   - `notebooks/kaggle_week3.ipynb`
   - `notebooks/cv-project-paper-extras.ipynb` (light-severity controls, Pointing Game comparison & `MobileNetV3-Large` baseline)

See `notebooks/KAGGLE_RUN_GUIDE.md` for full Kaggle setup steps.

## 4. Qualitative Results

`scripts/generate_qualitative_results.py` saves three PNG panels to `--out-dir`:

| File | Shows |
|---|---|
| `qualitative_device_shift_views.png` | One Kvasir frame: clean view vs. light, medium and strong device shift |
| `qualitative_kvasir_gradcam_bboxes.png` | Kvasir lesions with ground-truth boxes: teacher attention vs. E0 and AGSAD (E4-light) Grad-CAM |
| `qualitative_zero_shot_external.png` | SEE-AI and AIIMS CV2024 zero-shot predictions (E0 vs. AGSAD) with AGSAD Grad-CAM |

Required checkpoints in `--runs-dir` (`<F>` is `--fold`, `0` by default):
- `T_lpft_fold<F>_seed42/final.pt`
- `E0_fold<F>_seed42/final.pt`
- `E4_fold<F>_seed42_sev-light/final.pt`

On Kaggle, run it after the notebooks with the generated config:
```bash
python scripts/generate_qualitative_results.py \
  --config /kaggle/working/experiments_kaggle.yaml \
  --runs-dir /kaggle/working/runs \
  --out-dir /kaggle/working/qualitative_results
```

> **Note:** The Grad-CAM and zero-shot examples are not random samples. The script favors frames that AGSAD classifies correctly and E0 misses, so use the tables from `aggregate_results.py` to compare the models.
