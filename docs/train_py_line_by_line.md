# `train.py` Line-by-Line Guide

This document explains [`train.py`](/home/csk/PycharmProjects/Cross_Domain_Spectrum_Prediction/train.py) from top to bottom.

It is written to help you read the file in code order while still keeping the big picture clear:

- Stage A: learn an alignment encoder on source locations only
- Stage B: build a frozen retrieval memory bank from source windows
- Stage C: train a conditional diffusion forecaster on source windows
- Final step: evaluate zero-shot on the held-out target location

## High-Level Execution Path

When you run:

```bash
python train.py --csv merged_power_data_sub6GHz_avg_per_minute.csv --target_loc 0
```

the real path is:

1. `parse_args()` parses CLI arguments.
2. `main()` builds the split and output directory.
3. `stage_a_alignment_pretrain()` trains the alignment encoder.
4. `build_memory_bank()` constructs source-only retrieval memory.
5. `stage_c_train_diffusion()` trains the diffusion forecaster.
6. `evaluate_zero_shot()` evaluates on the unseen target location.
7. Metrics and plots are written to `outputs/<run_id>/`.

Current split assumption:

- In the current codebase, `build_lolo_split(...)` always picks the two non-target locations as sources.
- For example, `--target_loc 0` means the source domains are `[1, 2]`.
- The Stage A DANN branch is therefore implemented as a fixed 2-way classifier.

## Lines 1-26: Imports

These lines import:

- standard library modules: `argparse`, `os`, and typing helpers
- external libraries: `numpy`, `torch`, `DataLoader`
- project modules for datasets, model parts, metrics, plotting, IO, and seeding

Important idea:

- `train.py` is an orchestration script.
- It does not implement every model itself.
- It wires together modules from `data/`, `models/`, `utils/`, and `visualize.py`.

## Lines 29-35: `inverse_3d(...)`

```python
def inverse_3d(normalizer: SpectrumNormalizer, arr: np.ndarray, loc_id: int) -> np.ndarray:
```

Purpose:

- Convert a normalized `(N, H, F)` array back to original scale for one location.

Line notes:

- Line 33 extracts shape components `n, h, f`.
- Line 34 reshapes from 3D to 2D so it can reuse `normalizer.inverse_transform_loc(...)`.
- Line 34 then reshapes back to `(N, H, F)`.
- Line 35 returns the restored array.

Observation:

- In the current file, this helper is not used elsewhere.
- It is still useful as a small utility for inverse normalization.

## Lines 38-47: `parse_viz_bins(...)`

Purpose:

- Parse `--viz_bins`, which is a comma-separated string like `"50,85,180"`.

Line notes:

- Line 39 splits the string and converts each item to `int`.
- Lines 40-41 reject an empty list.
- Lines 42-43 require exactly three bins.
- Lines 44-46 validate that every index is inside `[0, freq - 1]`.
- Line 47 returns the validated list.

Why this matters:

- The plotting code draws long-curve figures for three chosen frequency bins.

## Lines 50-80: `apply_source_scale_augmentation(...)`

Purpose:

- Apply a random affine transform `x <- a*x + b` to source history and future windows during Stage C training.

This is source-only augmentation. It tries to make the model less brittle to amplitude and offset shifts.

Line notes:

- Lines 62-63: if augmentation probability is zero, return original tensors.
- Lines 64-67: validate augmentation ranges.
- Line 69: get batch size.
- Line 70: sample a Boolean mask that decides which batch items will be augmented.
- Lines 71-72: if no sample is selected, return inputs unchanged.
- Lines 74-75: sample per-example `a` and `b`.
- Lines 77-78: build augmented versions.
- Line 79 reshapes the mask for broadcasting.
- Line 80 uses `torch.where(...)` to mix augmented and original samples.

Why this is done:

- The model trains only on source locations.
- Mild affine changes can improve robustness to target-domain scale differences.

## Lines 83-202: `evaluate_zero_shot(...)`

This function is the evaluation pipeline used at the end of training.

It does not train anything.
It takes trained modules and runs inference on the held-out target location.

### Lines 98-105: switch modules to eval mode

- `align_encoder.eval()`
- `ddpm.eval()`
- `e_hist.eval()`
- `e_prior.eval()`
- `time_embedder.eval()`
- `cond_fusion.eval()`
- optional `domain_adapter.eval()`

Why:

- Evaluation mode disables training behavior like dropout updates.

### Lines 107-112: prepare collectors and inverse-normalization stats

- `preds_raw`, `gts`, `t_indices_all` collect batch outputs.
- `center` and `scale` are the target location's normalization stats moved to the current device.

Important subtlety:

- Even though normalization is source-only by construction, the normalizer stores a row per location for a uniform interface.

### Lines 114-157: iterate over target windows

For each batch:

- Lines 116-119 move `x_his`, `y_fut`, and `t_index` to device.
- Lines 121-122 run the alignment encoder and extract latent `z`.

Retrieval branch:

- Lines 124-125: if `--no_retrieval`, use all-zero prior `r`.
- Line 127 computes hour-bin indices from `t_index`.
- Lines 128-135 retrieve a prior future pattern from the memory bank.

Condition building:

- Line 137: encode history to `e_h`.
- Line 138: encode retrieval prior to `e_p`.
- Line 139: encode time index to `t_e`.
- Line 140: fuse all condition parts into a single vector `cond`.

Generation:

- Lines 142-147 sample a future from the diffusion model.
- Lines 148-149 optionally adapt the output with the domain adapter.

Back to original scale:

- Lines 151-153 convert prediction and ground truth from normalized scale to original scale.
- Lines 155-157 append NumPy copies to running lists.

### Lines 159-172: compute metrics

- Lines 159-161 concatenate all batches.
- Line 164 computes window-level metrics on `(N, H, F)`.
- Lines 167-169 sort windows by time index.
- Lines 170-171 flatten windows into one long stitched timeline.
- Line 172 computes stitched metrics on the flattened sequences.

Interpretation:

- `window_level` asks: how good is each forecast window?
- `stitched` asks: how good is the full reconstructed long sequence?

### Lines 174-197: plot outputs

- Line 174 validates the chosen visualization bins.
- Lines 175-176 create `run_dir/viz`.
- Lines 177-187 write the long-curve plot.
- Lines 188-197 write the full heatmap plot.

### Lines 199-202: return a metrics dictionary

The returned structure is:

```python
{
    "window_level": ...,
    "stitched": ...,
}
```

## Lines 205-297: `stage_a_alignment_pretrain(...)`

This function trains the Stage A alignment encoder using source locations only.

The goal is not final forecasting yet.
The goal is to learn a representation `z` that is:

- useful across source locations
- harder to identify by source domain
- still faithful to behavior patterns in the input history

### Lines 212-221: create Stage A modules

- Lines 212-219 build `AlignmentEncoder(...)`.
- Line 221 builds `DomainClassifier(...)`.

Roles:

- `AlignmentEncoder` maps `(B, 50, 250)` history windows to latent vectors `z`.
- `DomainClassifier` tries to tell which source location a latent came from.
- In the current implementation it is explicitly 2-way, because LOLO training always uses the other two locations as sources.

Because the classifier uses gradient reversal, the encoder learns to hide domain-specific information.

### Lines 223-227: choose trainable parameters and optimizer

- Line 223 starts with alignment encoder parameters.
- Lines 224-225 add domain classifier parameters unless `--no_align_loss`.
- Line 227 creates an Adam optimizer.

Why the ablation exists:

- With `--no_align_loss`, Stage A falls back to a reconstruction-style objective instead of DANN plus TFA.

### Lines 229-230: checkpoint bookkeeping

- `best_loss` tracks the best epoch loss seen so far.
- `best_path` stores the checkpoint location.

### Lines 232-291: epoch loop

#### Lines 233-235: training mode

- Both encoder and domain classifier are set to training mode.

#### Lines 237-273: batch loop

For each source batch:

- Lines 241-243 unpack and move data.
- Lines 244-246 assert that the target location never appears in Stage A training.
- Lines 248-249 run the encoder and get `z`.

Two training modes exist:

1. `--no_align_loss` ablation:
   - Line 253 reconstruct patchified input history.
   - Lines 254-255 set diagnostic losses to zero.

2. Normal alignment training:
   - Lines 257-263 compute DANN loss.
   - Line 264 computes behavior signature `s`.
   - Line 265 computes TFA-style metric loss.
   - Line 266 combines them with weights `lambda_dann` and `lambda_tfa`.

Important constraint:

- This DANN path assumes there are exactly two source locations.
- If you want a single-source experiment, you must change both the split construction and the 2-way domain mapping in `models/align.py`.

Optimization:

- Line 268 clears old gradients.
- Line 269 backpropagates.
- Line 270 updates parameters.
- Lines 272-273 accumulate statistics.

#### Lines 275-280: epoch logging

- `mean_loss` is printed with the last observed `loss_d` and `loss_t`.

Note:

- The displayed `DANN` and `TFA` values are from the last batch of the epoch, not epoch averages.

#### Lines 282-291: save best checkpoint

- If this epoch beats the current best loss, save:
  - alignment encoder weights
  - domain classifier weights
  - best loss value

### Lines 293-297: restore the best checkpoint and return

- Reload best weights from disk.
- Print checkpoint summary.
- Return `(align_encoder, domain_clf)`.

## Lines 300-497: `stage_c_train_diffusion(...)`

This function trains the final forecasting model on source data.

It uses:

- the Stage A encoder to produce `z`
- the Stage B memory bank to produce retrieval prior `r`
- history and prior encoders
- periodic time embedding
- condition fusion
- DDPM denoiser
- optional domain adapter

### Lines 308-339: build Stage C modules

- Lines 308-309 create `HistoryEncoder` and `PriorEncoder`.
- Line 310 creates `PeriodicTimeEmbedding`.
- Lines 312-318 create `ConditionFusion`.
- Lines 320-325 create `ConditionalDenoiser1D`.
- Lines 327-332 wrap the denoiser in `DDPM`.
- Lines 333-339 optionally create `DomainAdapter`.

This is the main forecasting stack.

### Lines 341-348: decide whether to freeze Stage A

Two modes:

- `--freeze_align`:
  - lines 342-344 set encoder to eval mode and disable gradients.
- `--finetune_align`:
  - lines 346-348 keep encoder trainable.

Default:

- `freeze_align=True`

Meaning:

- By default, Stage C treats Stage A as fixed feature extraction.

### Lines 350-368: build optimizer parameter groups

- Lines 350-356 gather trainable Stage C modules.
- Lines 357-358 add domain adapter parameters if enabled.

Optimizer setup:

- Lines 360-361: one learning rate if alignment is frozen.
- Lines 363-367: two parameter groups if alignment is being fine-tuned.

Why separate LRs:

- Fine-tuning the pretrained alignment encoder usually needs a smaller learning rate than training fresh Stage C layers.

### Lines 370-373: checkpoint path and device placement

- `best_loss` tracks the best training loss.
- `best_path` points to `stageC_diff_best.pt`.
- `memory_bank.to(device)` moves retrieval memory to GPU or CPU.

### Lines 375-483: epoch loop

#### Lines 376-386: switch modules to training mode

- Stage C modules go to training mode.
- `align_encoder` is either kept in eval mode or train mode depending on `freeze_align`.

#### Lines 388-391: initialize running statistics

Three meters are tracked:

- total loss
- diffusion loss
- adapter regularization loss

#### Lines 393-459: batch loop

For each source batch:

- Lines 394-399 unpack and move tensors.
- Lines 400-402 assert target leakage does not happen.

Optional augmentation:

- Lines 404-413 apply source-only affine augmentation.

Alignment latent:

- Lines 415-419 compute `z`.
- If alignment is frozen, it is wrapped in `torch.no_grad()`.

Retrieval:

- Lines 421-422: zero prior if retrieval is disabled.
- Lines 424-432: otherwise retrieve top-K similar source futures.
- `exclude_sample_ids=sample_id` avoids retrieving the exact same sample during training.

Condition construction:

- Line 434 encodes history into `e_h`.
- Line 435 encodes prior into `e_p`.
- Line 436 creates periodic time embedding `t_e`.
- Line 437 fuses them with `z` into `cond`.

Optional domain adapter regularization:

- Lines 439-442 predict per-frequency `gamma` and `beta`.
- Line 441 regularizes them toward near-identity behavior.
- Line 442 applies the affine transform to `y_fut` for training.

If no adapter:

- Lines 443-445 use zero regularization and raw `y_fut`.

Diffusion loss:

- Line 447 computes DDPM training loss.
- Line 449 adds regularization.

Optimization:

- Line 451 zeroes gradients.
- Line 452 backpropagates.
- Line 453 clips gradient norm to `1.0`.
- Line 454 updates parameters.
- Lines 456-459 accumulate logging stats.

#### Lines 461-467: epoch logging

The script prints:

- total loss
- diffusion loss
- regularization loss

#### Lines 469-483: save best Stage C checkpoint

The checkpoint stores:

- DDPM weights
- history encoder weights
- prior encoder weights
- time embedding weights
- condition fusion weights
- alignment encoder weights
- optional domain adapter weights
- best loss value

Even though Stage A already saved a checkpoint, Stage C saves a full forecasting checkpoint because the final system depends on all these parts together.

### Lines 485-497: restore best checkpoint and return modules

- Reload the best saved Stage C model state.
- Restore optional domain adapter if present.
- Return the trained modules needed for evaluation.

## Lines 500-599: `parse_args()`

This function defines the full CLI for training and evaluation-related behavior.

### Lines 503-509: data and split arguments

- `--csv`: required CSV path
- `--target_loc`: which location is held out for zero-shot testing
- `--history`: history length, default `50`
- `--horizon`: forecast horizon, default `10`
- `--freq`: frequency dimension, default `250`
- `--norm`: normalization mode, `zscore` or `robust`

### Lines 511-513: dataloader arguments

- `--batch_size`
- `--num_workers`

### Lines 515-525: Stage A arguments

- number of epochs
- learning rate
- DANN and TFA weights
- GRL strength
- patch size
- transformer dimensions and dropout

### Lines 527-531: retrieval arguments

- `--topk`
- `--retrieval_alpha`
- `--period`
- `--time_filter`

`period=1440` suggests the code treats one step as one minute, so 1440 steps correspond to one day.

### Lines 533-549: Stage C diffusion arguments

These configure:

- diffusion training length and learning rates
- noise schedule
- denoiser width
- history/prior/time embedding dimensions
- fused condition dimension
- optional disabling of time embeddings

### Lines 551-553: ablations

- `--no_align_loss`
- `--no_retrieval`

These are useful for experiments that isolate the value of each component.

### Lines 555-558: freeze or fine-tune alignment

This mutually exclusive group exposes:

- `--freeze_align`
- `--finetune_align`

Default is frozen alignment.

### Lines 560-581: evaluation and adapter settings

These arguments influence:

- sampling method: `ddpm` or `ddim`
- target eval stride and tail coverage
- plot bins
- whether to disable the domain adapter
- domain adapter hyperparameters and regularization weights

### Lines 583-592: augmentation settings

These define the source-only affine augmentation behavior:

- enable/disable switch
- probability
- scale range `a`
- shift range `b`

### Lines 594-599: misc settings

- `--seed`
- `--output_dir`
- `--run_id`

Line 599 returns the parsed namespace.

## Lines 602-761: `main()`

This is the real execution entry point.

If you only want to understand what the script actually does when run, this is the first function you should read.

### Lines 603-605: startup checks

- Line 603 parses CLI args.
- Line 604 runs a code-guard check.
- Line 605 fixes random seeds for reproducibility.

### Lines 607-616: device and output directory setup

- Line 607 picks CUDA if available, else CPU.
- Line 608 prints the chosen device.
- Lines 610-611 build `run_id` and `run_dir`.
- Line 612 ensures the run directory exists.
- Lines 613-616 validate `eval_stride`.

Note:

- `eval_stride` defaults to `10`, which matches the default horizon.
- That means non-overlapping target evaluation windows by default.

### Lines 618-619: save config

- The entire argument namespace is serialized to `config.json`.

This is important because:

- `evaluate.py` later reloads this config when evaluating an existing run.

### Lines 621-629: build LOLO split

- The script calls `build_lolo_split(...)`.
- This creates:
  - source dataset from two locations
  - target dataset from the held-out location
  - source-only normalization statistics

Concrete example:

- If `target_loc=0`, then the source dataset is the concatenation of locations `1` and `2`.

LOLO means leave-one-location-out.

### Line 631: save normalizer state

- `normalizer.npz` is written into the run directory.

This allows future evaluation to inverse-transform predictions correctly.

### Lines 633-648: build source dataloaders

Two source loaders are created:

- Lines 633-639: shuffled loader for training
- Lines 642-648: non-shuffled loader for deterministic memory bank construction

Why two loaders:

- Training benefits from shuffling.
- Memory bank building should be stable and reproducible.

### Lines 650-668: inverse-normalization sanity check

Before evaluation, the script checks whether:

- normalize -> inverse-transform

can faithfully reconstruct sampled target windows.

If this fails:

- lines 663-667 print a warning
- line 668 raises `RuntimeError`

This is a defensive correctness check.

### Lines 670-685: build explicit target evaluation windows

The target dataset used for final evaluation is not the generic training dataset.
It is explicitly built with:

- custom stride
- optional tail coverage

Line notes:

- Line 671 gets the target series length.
- Lines 672-678 compute valid target forecast start indices.
- Lines 679-685 wrap those indices in `ExplicitTIndexSpectrumDataset`.

### Lines 687-693: build target dataloader

- No shuffling.
- Full chronological evaluation.

### Lines 695-699: print split summary

This log gives a compact summary of:

- source locations
- target location
- windows per source location
- number of target eval windows
- stride and tail settings

### Lines 701-708: Stage A training

- Call `stage_a_alignment_pretrain(...)`.
- Get back trained alignment encoder and domain classifier.

Only the encoder is needed downstream for forecasting, which is why the return value is stored as:

```python
align_encoder, _domain_clf = ...
```

### Lines 710-720: Stage B memory bank

- Build source-only retrieval memory with `build_memory_bank(...)`.
- Save it to `memory_bank.pt`.
- Print how many keys were stored.

The memory bank contains:

- latent keys `z`
- future values `y_fut`
- time bins
- sample ids

### Lines 722-730: Stage C training

- Call `stage_c_train_diffusion(...)`.
- Receive all trained Stage C modules plus optional adapter.

These objects are immediately reused for final evaluation in the same process.

### Lines 732-747: zero-shot evaluation

- Call `evaluate_zero_shot(...)` on the held-out target loader.
- No target training happens here.

This is the core claim of the pipeline:

- train on source locations
- test directly on the unseen target location

### Lines 749-757: print and save metrics

- Window-level metrics are printed first.
- Stitched metrics are printed second.
- Line 757 saves them to `metrics.json`.

## Lines 760-761: script entry point

```python
if __name__ == "__main__":
    main()
```

Meaning:

- if `train.py` is executed directly, run `main()`
- if it is imported from somewhere else, do not run training automatically

## Reading Advice

If you want to understand `train.py` efficiently, use this order:

1. Read [`train.py`](/home/csk/PycharmProjects/Cross_Domain_Spectrum_Prediction/train.py) `main()` first.
2. Then read `stage_a_alignment_pretrain(...)`.
3. Then read `stage_c_train_diffusion(...)`.
4. Then read `evaluate_zero_shot(...)`.
5. Only after that, jump into the model modules in `models/`.

## Related Files To Read Next

- [`data/dataset.py`](/home/csk/PycharmProjects/Cross_Domain_Spectrum_Prediction/data/dataset.py)
- [`models/align.py`](/home/csk/PycharmProjects/Cross_Domain_Spectrum_Prediction/models/align.py)
- [`models/retrieval.py`](/home/csk/PycharmProjects/Cross_Domain_Spectrum_Prediction/models/retrieval.py)
- [`models/diffusion.py`](/home/csk/PycharmProjects/Cross_Domain_Spectrum_Prediction/models/diffusion.py)
- [`models/domain_adapter.py`](/home/csk/PycharmProjects/Cross_Domain_Spectrum_Prediction/models/domain_adapter.py)
- [`evaluate.py`](/home/csk/PycharmProjects/Cross_Domain_Spectrum_Prediction/evaluate.py)

## One-Sentence Summary

`train.py` is the experiment driver that builds the LOLO split, trains the alignment encoder, builds retrieval memory, trains the diffusion forecaster, and then evaluates zero-shot on the held-out target location.
