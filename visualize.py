import os
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from utils.smoothing import moving_average_1d, smooth_array_along_axis


def plot_longcurve_raw(
    gt_long_orig: np.ndarray,
    pred_long_raw: np.ndarray,
    viz_bins: Sequence[int],
    target_loc: int,
    eval_stride: int,
    save_path: str,
    plot_smooth: int = 0,
    gt_label: str = "GT",
    pred_label: str = "Pred_raw",
) -> None:
    """
    3x1 long-curve plot for selected bins.

    Arrays are stitched long sequences in original scale: (L, F).
    """
    if len(viz_bins) != 3:
        raise ValueError(f"viz_bins must contain exactly 3 bins, got {len(viz_bins)}")

    x = np.arange(gt_long_orig.shape[0], dtype=np.int64)
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    for i, f_idx in enumerate(viz_bins):
        ax = axes[i]
        if int(plot_smooth) > 1:
            gt_plot = moving_average_1d(gt_long_orig[:, f_idx], window=int(plot_smooth))
            pred_plot = moving_average_1d(pred_long_raw[:, f_idx], window=int(plot_smooth))
            gt_curve_label = f"{gt_label} (smoothed)"
            pred_curve_label = f"{pred_label} (smoothed)"
        else:
            gt_plot = gt_long_orig[:, f_idx]
            pred_plot = pred_long_raw[:, f_idx]
            gt_curve_label = gt_label
            pred_curve_label = pred_label
        ax.plot(x, gt_plot, label=gt_curve_label, linewidth=1.5)
        ax.plot(x, pred_plot, label=pred_curve_label, linewidth=1.5, linestyle="--")
        ax.set_ylabel("Power/RSS")
        ax.set_title(f"Target {target_loc} | Bin {f_idx} | stride={eval_stride}")
        ax.legend(loc="best")
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Stitched Time Index")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_full_heatmap_raw(
    gt_long_orig: np.ndarray,
    pred_long_raw: np.ndarray,
    target_loc: int,
    eval_stride: int,
    save_path: str,
    plot_smooth: int = 0,
    gt_label: str = "GT",
    pred_label: str = "Pred_raw",
) -> None:
    """
    1x3 heatmap plot: GT / Pred_raw / Error.

    Inputs shape: (L, F)
    """
    if int(plot_smooth) > 1:
        gt_mat = smooth_array_along_axis(gt_long_orig, window=int(plot_smooth), axis=0)
        pred_mat = smooth_array_along_axis(pred_long_raw, window=int(plot_smooth), axis=0)
        gt_title = f"{gt_label} (smoothed)"
        pred_title = f"{pred_label} (smoothed)"
        err_title = "Error (smoothed)"
    else:
        gt_mat = gt_long_orig
        pred_mat = pred_long_raw
        gt_title = gt_label
        pred_title = pred_label
        err_title = "Error"

    err = np.abs(pred_mat - gt_mat)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    mats = [gt_mat, pred_mat, err]
    titles = [gt_title, pred_title, err_title]

    for ax, mat, title in zip(axes, mats, titles):
        im = ax.imshow(mat, aspect="auto", origin="lower")
        ax.set_title(f"{title} | target={target_loc} | stride={eval_stride}")
        ax.set_xlabel("Frequency Bin")
        ax.set_ylabel("Stitched Time Index")
        plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=160)
    plt.close(fig)
