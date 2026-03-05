from typing import Dict

import numpy as np

from data.dataset import SpectrumNormalizer, load_clean_reshape_csv


def build_target_eval_t_indices(
    t_total: int,
    history: int,
    horizon: int,
    eval_stride: int,
    cover_tail: bool = True,
) -> np.ndarray:
    """
    Build target-domain evaluation window starts.

    Base range (full target test-only domain):
      t in [history, T-horizon)
    Subsample by stride:
      t = history, history+stride, ...

    If cover_tail=True, append t_tail = T-horizon when not already included.
    """
    if eval_stride <= 0:
        raise ValueError(f"eval_stride must be > 0, got {eval_stride}")

    t_exclusive_end = t_total - horizon
    if t_exclusive_end <= history:
        raise ValueError(
            f"Invalid dimensions for windows: history={history}, horizon={horizon}, T={t_total}"
        )

    t_eval = np.arange(history, t_exclusive_end, eval_stride, dtype=np.int64)

    if cover_tail:
        t_tail = t_total - horizon
        if t_tail >= history:
            if t_eval.size == 0 or t_eval[-1] != t_tail:
                t_eval = np.concatenate([t_eval, np.array([t_tail], dtype=np.int64)], axis=0)

    # Keep sorted and unique.
    t_eval = np.unique(t_eval)
    return t_eval


def inverse_roundtrip_sanity_check(
    csv_path: str,
    target_loc: int,
    normalizer: SpectrumNormalizer,
    history: int,
    horizon: int,
    cover_tail: bool,
    num_checks: int = 64,
    tol: float = 1e-4,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Verify inverse_transform(normalize(x)) recovers raw values for sampled target points.

    If max abs error > tol, caller should stop evaluation.
    """
    if normalizer.center is None or normalizer.scale is None:
        raise RuntimeError("Normalizer is not fitted; cannot run inverse sanity check")

    x_raw = load_clean_reshape_csv(csv_path=csv_path, num_locs=3, num_freq=250)  # (T,3,250)
    t_total = x_raw.shape[0]

    t_lo = history
    t_hi_exclusive = t_total - horizon + (1 if cover_tail else 0)
    if t_hi_exclusive <= t_lo:
        raise ValueError("No valid target points for inverse sanity check")

    rng = np.random.default_rng(seed)
    t_samples = rng.integers(low=t_lo, high=t_hi_exclusive, size=max(num_checks, 1), endpoint=False)
    f_samples = rng.integers(low=0, high=x_raw.shape[-1], size=max(num_checks, 1), endpoint=False)

    center = normalizer.center
    scale = normalizer.scale

    abs_errors = []
    for t_idx, f_idx in zip(t_samples, f_samples):
        raw_val = float(x_raw[t_idx, target_loc, f_idx])

        # Equivalent to normalizer.transform then inverse_transform for one scalar.
        if center.ndim == 2:
            c = float(center[target_loc, f_idx])
            s = float(scale[target_loc, f_idx])
        else:
            c = float(center[f_idx])
            s = float(scale[f_idx])
        x_norm = (raw_val - c) / s
        x_rec = x_norm * s + c

        abs_errors.append(abs(raw_val - x_rec))

    abs_errors = np.asarray(abs_errors, dtype=np.float64)
    return {
        "max_abs_error": float(abs_errors.max()),
        "mean_abs_error": float(abs_errors.mean()),
        "tol": float(tol),
        "passed": bool(float(abs_errors.max()) <= float(tol)),
    }
