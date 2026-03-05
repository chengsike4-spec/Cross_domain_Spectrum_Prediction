import json
import os
from typing import Dict, Sequence

import matplotlib.pyplot as plt
import numpy as np


def stitch_by_horizon_concatenation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Direct horizon concatenation stitching.

    Inputs (already ordered by chronological window starts):
      y_true: (N, H, F)
      y_pred: (N, H, F)

    Outputs:
      gt_long: (N*H, F)
      pred_long: (N*H, F)
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}")
    if y_true.ndim != 3:
        raise ValueError(f"Expected (N,H,F), got {y_true.shape}")

    n, h, f = y_true.shape
    gt_long = y_true.reshape(n * h, f)
    pred_long = y_pred.reshape(n * h, f)
    return {
        "gt_long": gt_long,
        "pred_long": pred_long,
    }


def plot_longcurve_3x1(
    gt_long: np.ndarray,
    pred_long: np.ndarray,
    viz_bins: Sequence[int],
    target_loc: int,
    eval_stride: int,
    save_path: str,
) -> None:
    if len(viz_bins) != 3:
        raise ValueError(f"viz_bins must contain exactly 3 bins, got {len(viz_bins)}")

    x = np.arange(gt_long.shape[0], dtype=np.int64)
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    for i, f_idx in enumerate(viz_bins):
        ax = axes[i]
        ax.plot(x, gt_long[:, f_idx], label="GT", linewidth=1.5)
        ax.plot(x, pred_long[:, f_idx], label="Pred", linewidth=1.5, linestyle="--")
        ax.set_ylabel("Power/RSS")
        ax.set_title(f"Target {target_loc} | Bin {f_idx} | Stride={eval_stride}")
        ax.legend(loc="best")
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Stitched Time Index")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_full_heatmap_1x3(
    gt_long: np.ndarray,
    pred_long: np.ndarray,
    target_loc: int,
    eval_stride: int,
    save_path: str,
) -> None:
    err = np.abs(pred_long - gt_long)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    mats = [gt_long, pred_long, err]
    titles = ["GT", "Pred", "Abs Error"]

    for ax, mat, title in zip(axes, mats, titles):
        im = ax.imshow(mat, aspect="auto", origin="lower")
        ax.set_title(f"{title} | Target {target_loc} | Stride={eval_stride}")
        ax.set_xlabel("Frequency Bin")
        ax.set_ylabel("Stitched Time Index")
        plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def generate_stride_evaluation_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    t_indices: np.ndarray,
    target_loc: int,
    eval_stride: int,
    viz_bins: Sequence[int],
    cover_tail: bool,
    viz_dir: str,
) -> Dict[str, object]:
    """
    Generate required long-curve and full-horizon heatmap plots.

    Inputs must already be on ORIGINAL scale.
    """
    os.makedirs(viz_dir, exist_ok=True)

    order = np.argsort(t_indices)
    y_true = y_true[order]
    y_pred = y_pred[order]
    t_sorted = t_indices[order]

    stitched = stitch_by_horizon_concatenation(y_true=y_true, y_pred=y_pred)
    gt_long = stitched["gt_long"]
    pred_long = stitched["pred_long"]

    bins_tag = "-".join(str(v) for v in viz_bins)
    longcurve_path = os.path.join(
        viz_dir,
        f"target{target_loc}_longcurve_stride{eval_stride}_concat_bins{bins_tag}.png",
    )
    heatmap_path = os.path.join(
        viz_dir,
        f"target{target_loc}_heatmap_full_stride{eval_stride}_concat_gt_pred_err.png",
    )

    plot_longcurve_3x1(
        gt_long=gt_long,
        pred_long=pred_long,
        viz_bins=viz_bins,
        target_loc=target_loc,
        eval_stride=eval_stride,
        save_path=longcurve_path,
    )

    plot_full_heatmap_1x3(
        gt_long=gt_long,
        pred_long=pred_long,
        target_loc=target_loc,
        eval_stride=eval_stride,
        save_path=heatmap_path,
    )

    gt_long_path = os.path.join(viz_dir, f"target{target_loc}_stitched_gt_long.npy")
    pred_long_path = os.path.join(viz_dir, f"target{target_loc}_stitched_pred_long.npy")
    np.save(gt_long_path, gt_long)
    np.save(pred_long_path, pred_long)

    meta = {
        "target_loc": int(target_loc),
        "eval_stride": int(eval_stride),
        "cover_tail": bool(cover_tail),
        "num_windows": int(y_true.shape[0]),
        "horizon": int(y_true.shape[1]),
        "freq": int(y_true.shape[2]),
        "stitched_length": int(gt_long.shape[0]),
        "viz_bins": [int(v) for v in viz_bins],
        "t_indices": t_sorted.astype(int).tolist(),
        "outputs": {
            "longcurve_png": longcurve_path,
            "heatmap_png": heatmap_path,
            "gt_long_npy": gt_long_path,
            "pred_long_npy": pred_long_path,
        },
    }

    with open(os.path.join(viz_dir, f"target{target_loc}_viz_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return {
        "meta": meta,
        "gt_long": gt_long,
        "pred_long": pred_long,
    }
