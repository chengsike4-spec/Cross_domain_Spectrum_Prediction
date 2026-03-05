"""
Normalization helpers for source-only statistics and inverse checks.
"""

from typing import Dict, List

import numpy as np

from data.dataset import SpectrumNormalizer


def fit_source_only_normalizer(
    x_tlf: np.ndarray,
    source_locs: List[int],
    method: str = "zscore",
    eps: float = 1e-6,
) -> SpectrumNormalizer:
    norm = SpectrumNormalizer(method=method, eps=eps, num_locs=3, freq_dim=250)
    norm.fit_from_tlf_source_only(x_tlf=x_tlf, source_locs=source_locs)
    return norm


def normalize(x: np.ndarray, normalizer: SpectrumNormalizer) -> np.ndarray:
    return normalizer.transform(x)


def inverse_transform(x_norm: np.ndarray, normalizer: SpectrumNormalizer) -> np.ndarray:
    return normalizer.inverse_transform(x_norm)


def inverse_transform_loc(x_norm_loc: np.ndarray, normalizer: SpectrumNormalizer, loc_id: int) -> np.ndarray:
    return normalizer.inverse_transform_loc(x_norm_loc, loc_id=loc_id)


def sanity_check_inverse_roundtrip(
    raw_values: np.ndarray,
    loc_id: int,
    normalizer: SpectrumNormalizer,
    tol: float = 1e-4,
) -> Dict[str, float]:
    """
    raw_values: (N,F) original-scale values.
    """
    x_norm = normalizer.transform_loc(raw_values, loc_id=loc_id)
    x_rec = normalizer.inverse_transform_loc(x_norm, loc_id=loc_id)
    abs_err = np.abs(raw_values - x_rec)
    max_err = float(abs_err.max())
    return {
        "max_abs_error": max_err,
        "mean_abs_error": float(abs_err.mean()),
        "tol": float(tol),
        "passed": bool(max_err <= tol),
    }
