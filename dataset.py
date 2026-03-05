"""
Top-level dataset utilities for spectrum forecasting.
"""

from typing import Tuple

import numpy as np

from data.dataset import (
    ExplicitTIndexSpectrumDataset,
    SpectrumNormalizer,
    SplitData,
    build_lolo_split,
    load_clean_reshape_csv,
)
from utils.eval_protocol import build_target_eval_t_indices


def load_spectrum_csv(csv_path: str) -> np.ndarray:
    """Load and reshape CSV into (T,3,250)."""
    return load_clean_reshape_csv(csv_path=csv_path, num_locs=3, num_freq=250)


def build_lolo_data(
    csv_path: str,
    target_loc: int,
    history: int,
    horizon: int,
    norm_method: str,
    normalizer_state=None,
) -> SplitData:
    return build_lolo_split(
        csv_path=csv_path,
        target_loc=target_loc,
        history=history,
        horizon=horizon,
        norm_method=norm_method,
        normalizer_state=normalizer_state,
    )


def build_target_eval_dataset(
    target_series_norm: np.ndarray,
    target_loc: int,
    history: int,
    horizon: int,
    eval_stride: int,
    cover_tail: bool,
) -> Tuple[ExplicitTIndexSpectrumDataset, np.ndarray]:
    """
    Build explicit target eval dataset with stride/horizon and optional tail coverage.

    target_series_norm: (T,250)
    returns dataset and sorted t_indices.
    """
    t_total = int(target_series_norm.shape[0])
    t_eval = build_target_eval_t_indices(
        t_total=t_total,
        history=history,
        horizon=horizon,
        eval_stride=eval_stride,
        cover_tail=cover_tail,
    )
    ds = ExplicitTIndexSpectrumDataset(
        series_loc=target_series_norm,
        loc_id=target_loc,
        history=history,
        horizon=horizon,
        t_indices=t_eval,
    )
    return ds, t_eval
