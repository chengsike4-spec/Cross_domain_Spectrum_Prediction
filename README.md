# CRAFT-Style Cross-Location Spectrum Forecasting (PyTorch)

This project implements a **3-stage CRAFT-like modular pipeline** for **cross-domain spectrum time-series forecasting**:

1. **Stage A (Alignment / GFA analogue)**
   - Pretrains `E_align` on source locations only.
   - Uses:
     - domain-adversarial alignment (DANN + GRL),
     - behavior-preserving metric loss (TFA analogue).

2. **Stage B (Retrieval / RCA analogue)**
   - Builds a frozen source-only memory bank of `(z_k, y_fut_k)` pairs.
   - Retrieval uses cosine similarity + top-K weighted aggregation.
   - Optional same-hour filtering with `--time_filter`.

3. **Stage C (Conditional Diffusion / DDPM)**
   - Trains conditional DDPM on source locations only.
   - Condition fusion is strict CRAFT-like:
     - `c = MLP(concat(z_align, e_his, e_prior, temb))`
   - Generates future spectrum `(10, 250)` from history `(50, 250)`.

The system is evaluated **zero-shot** on an unseen target location via **LOLO**.

## Data

Expected local file in project root:

- `merged_power_data_sub6GHz_avg_per_minute.csv` (shape `6839 x 750`)

Interpretation:

- reshape to `(T, L, F) = (6839, 3, 250)`

## Project Structure

- `train.py` - runs Stage A/B/C and evaluates target split
- `evaluate.py` - zero-shot evaluation pipeline (stride concat stitching)
- `eval.py` - compatibility launcher to `evaluate.py`
- `dataset.py` - top-level dataset/split utilities
- `model.py` - top-level model bundle assembly/loaders
- `utils_normalization.py` - normalization/inverse helpers
- `visualize.py` - long-curve and heatmap plotting
- `models/domain_adapter.py` - history-driven affine domain adapter
- `data/dataset.py` - core CSV loading, cleaning, normalization, LOLO datasets
- `models/align.py` - alignment encoder, DANN, TFA loss
- `models/retrieval.py` - memory bank and retrieval aggregation
- `models/encoders.py` - history/prior encoders and time embeddings
- `models/diffusion.py` - conditional denoiser + DDPM/DDIM
- `utils/metrics.py` - MSE/MAE/RMSE
- `utils/plotting.py` - prediction plots
- `utils/seed.py` - reproducibility
- `utils/io.py` - filesystem/json helpers

## Install

```bash
pip install torch numpy matplotlib
```

## Train (Stage A/B/C + Zero-Shot Eval)

For `target_loc=0`:

```bash
python train.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0 --history 50 --horizon 10 --epochs_align 20 --epochs_diff 50
```

Repeat for other LOLO splits:

```bash
python train.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 1 --history 50 --horizon 10 --epochs_align 20 --epochs_diff 50
python train.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 2 --history 50 --horizon 10 --epochs_align 20 --epochs_diff 50
```

Artifacts are saved under `outputs/<run_id>/` (default run id: `target_<loc>`).

## Visualization Output

During target evaluation, the pipeline automatically creates:

- Long-curve stitched plot (3x1, GT vs Pred_raw):
  - `outputs/<run_id>/viz/target<loc>_longcurve_stride10_raw.png`
- Full stitched heatmap (1x3 GT / Pred_raw / Error):
  - `outputs/<run_id>/viz/target<loc>_heatmap_full_stride10_raw.png`
- Optional smoothed long-curve stitched plot (3x1, GT_smooth vs Pred_smooth):
  - `outputs/<run_id>/viz/target<loc>_longcurve_stride10_smoothw25.png`
- Optional smoothed full stitched heatmap (1x3 GT_smooth / Pred_smooth / Error_smooth):
  - `outputs/<run_id>/viz/target<loc>_heatmap_full_stride10_smoothw25.png`

Controls:

```bash
--eval_stride 10
--cover_tail
--viz_bins 50,85,180
--plot_smooth 25
--eval_smooth 25
--no_domain_adapter
```

Evaluation metrics are saved to `outputs/<run_id>/metrics.json` with:

- `window_level`
- `stitched`
- `window_level_smoothed` when `--eval_smooth > 1`
- `stitched_smoothed` when `--eval_smooth > 1`

## Ablations

Disable retrieval:

```bash
python train.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0 --no_retrieval
```

Disable alignment losses:

```bash
python train.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0 --no_align_loss
```

Fine-tune alignment during Stage C:

```bash
python train.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0 --finetune_align
```

Disable domain adapter:

```bash
python train.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0 --no_domain_adapter
```

Enable retrieval time filtering:

```bash
python train.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0 --time_filter --period 1440
```

## Evaluate Existing Run

```bash
python evaluate.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0 --run_dir outputs/target_0
```

Use DDIM sampling for faster evaluation:

```bash
python evaluate.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0 --run_dir outputs/target_0 --sampling ddim
```

Generate smoothed metrics and smoothed plots:

```bash
python evaluate.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0 --run_dir outputs/target_0 --eval_smooth 25 --plot_smooth 25
```

## Notes

- Uses source-only normalization statistics per split.
- Missing values are handled by linear interpolation along time; fallback forward/backward fill.
- Runs on CPU by default; uses CUDA automatically when available.
