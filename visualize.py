import os
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


def plot_longcurve_raw(
    gt_long_orig: np.ndarray,
    pred_long_raw: np.ndarray,
    viz_bins: Sequence[int],
    target_loc: int,
    eval_stride: int,
    save_path: str,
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
        ax.plot(x, gt_long_orig[:, f_idx], label="GT", linewidth=1.5)
        ax.plot(x, pred_long_raw[:, f_idx], label="Pred_raw", linewidth=1.5, linestyle="--")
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
) -> None:
    """
    1x3 heatmap plot: GT / Pred_raw / Error.

    Inputs shape: (L, F)
    """
    err = np.abs(pred_long_raw - gt_long_orig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    mats = [gt_long_orig, pred_long_raw, err]
    titles = ["GT", "Pred_raw", "Error"]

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
