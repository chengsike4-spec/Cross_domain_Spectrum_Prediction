import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset


@dataclass
class SplitData:
    source_dataset: Dataset
    target_dataset: Dataset
    source_locs: List[int]
    target_loc: int
    normalizer: "SpectrumNormalizer"
    n_windows: int


class SpectrumNormalizer:
    """
    Per-frequency normalizer shared across all locations.

    Stats are fit using source-location data only.
    """

    def __init__(self, method: str = "zscore", eps: float = 1e-6, num_locs: int = 3, freq_dim: int = 250):
        if method not in {"zscore", "robust"}:
            raise ValueError(f"Unsupported normalization method: {method}")
        self.method = method
        self.eps = eps
        self.num_locs = int(num_locs)
        self.freq_dim = int(freq_dim)
        self.center: Optional[np.ndarray] = None  # shape: (3, 250)
        self.scale: Optional[np.ndarray] = None   # shape: (3, 250)

    def fit(self, source_data: np.ndarray) -> None:
        """
        Backward-compatible fit from pooled source data (N, F).
        It repeats pooled stats for all locations.
        """
        if source_data.ndim != 2:
            raise ValueError(f"source_data must be 2D, got {source_data.shape}")

        if self.method == "zscore":
            center = source_data.mean(axis=0)
            scale = source_data.std(axis=0)
        else:
            center = np.median(source_data, axis=0)
            q75 = np.percentile(source_data, 75, axis=0)
            q25 = np.percentile(source_data, 25, axis=0)
            scale = q75 - q25

        center = center.astype(np.float32)
        scale = np.maximum(scale.astype(np.float32), self.eps)
        self.center = np.repeat(center[None, :], self.num_locs, axis=0).astype(np.float32)
        self.scale = np.repeat(scale[None, :], self.num_locs, axis=0).astype(np.float32)

    def fit_from_tlf_source_only(self, x_tlf: np.ndarray, source_locs: List[int]) -> None:
        """
        Fit stats using source locations only.

        x_tlf: (T, 3, 250)
        source_locs: two source location ids.

        Stores center/scale with shape (3,250). Target location row is filled with
        pooled-source stats so target values are never used to fit statistics.
        """
        if x_tlf.ndim != 3:
            raise ValueError(f"x_tlf must be (T,L,F), got {x_tlf.shape}")
        if x_tlf.shape[1] != self.num_locs or x_tlf.shape[2] != self.freq_dim:
            raise ValueError(
                f"x_tlf shape mismatch, expected (*,{self.num_locs},{self.freq_dim}), got {x_tlf.shape}"
            )

        pooled = x_tlf[:, source_locs, :].reshape(-1, self.freq_dim)  # source-only

        if self.method == "zscore":
            pooled_center = pooled.mean(axis=0)
            pooled_scale = pooled.std(axis=0)
        else:
            pooled_center = np.median(pooled, axis=0)
            q75 = np.percentile(pooled, 75, axis=0)
            q25 = np.percentile(pooled, 25, axis=0)
            pooled_scale = q75 - q25

        center = np.repeat(pooled_center[None, :], self.num_locs, axis=0).astype(np.float32)
        scale = np.repeat(np.maximum(pooled_scale, self.eps)[None, :], self.num_locs, axis=0).astype(np.float32)

        # For source locations, keep loc-specific source stats.
        for loc in source_locs:
            loc_data = x_tlf[:, loc, :]  # (T,F)
            if self.method == "zscore":
                loc_center = loc_data.mean(axis=0)
                loc_scale = loc_data.std(axis=0)
            else:
                loc_center = np.median(loc_data, axis=0)
                q75 = np.percentile(loc_data, 75, axis=0)
                q25 = np.percentile(loc_data, 25, axis=0)
                loc_scale = q75 - q25
            center[loc] = loc_center.astype(np.float32)
            scale[loc] = np.maximum(loc_scale.astype(np.float32), self.eps)

        self.center = center
        self.scale = scale

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.center is None or self.scale is None:
            raise RuntimeError("Normalizer must be fit before transform")
        if x.ndim == 3 and x.shape[1] == self.num_locs and x.shape[2] == self.freq_dim:
            return ((x - self.center[None, :, :]) / self.scale[None, :, :]).astype(np.float32)
        if x.ndim == 2 and x.shape[1] == self.freq_dim:
            # Backward-compatible path for pooled data.
            pooled_center = self.center.mean(axis=0)
            pooled_scale = self.scale.mean(axis=0)
            return ((x - pooled_center) / pooled_scale).astype(np.float32)
        raise ValueError(f"Unsupported shape for transform: {x.shape}")

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        if self.center is None or self.scale is None:
            raise RuntimeError("Normalizer must be fit before inverse_transform")
        if x.ndim == 3 and x.shape[1] == self.num_locs and x.shape[2] == self.freq_dim:
            return (x * self.scale[None, :, :] + self.center[None, :, :]).astype(np.float32)
        if x.ndim == 2 and x.shape[1] == self.freq_dim:
            pooled_center = self.center.mean(axis=0)
            pooled_scale = self.scale.mean(axis=0)
            return (x * pooled_scale + pooled_center).astype(np.float32)
        raise ValueError(f"Unsupported shape for inverse_transform: {x.shape}")

    def transform_loc(self, x_loc: np.ndarray, loc_id: int) -> np.ndarray:
        if self.center is None or self.scale is None:
            raise RuntimeError("Normalizer must be fit before transform_loc")
        return ((x_loc - self.center[loc_id]) / self.scale[loc_id]).astype(np.float32)

    def inverse_transform_loc(self, x_loc_norm: np.ndarray, loc_id: int) -> np.ndarray:
        if self.center is None or self.scale is None:
            raise RuntimeError("Normalizer must be fit before inverse_transform_loc")
        return (x_loc_norm * self.scale[loc_id] + self.center[loc_id]).astype(np.float32)

    def state_dict(self) -> Dict[str, np.ndarray]:
        if self.center is None or self.scale is None:
            raise RuntimeError("Normalizer must be fit before state_dict")
        return {
            "method": np.array(self.method),
            "center": self.center,
            "scale": self.scale,
            "eps": np.array(self.eps, dtype=np.float32),
            "num_locs": np.array(self.num_locs, dtype=np.int64),
            "freq_dim": np.array(self.freq_dim, dtype=np.int64),
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, np.ndarray]) -> "SpectrumNormalizer":
        method = str(state["method"].item()) if isinstance(state["method"], np.ndarray) else str(state["method"])
        eps_val = state.get("eps", np.array(1e-6, dtype=np.float32))
        eps = float(eps_val.item()) if isinstance(eps_val, np.ndarray) else float(eps_val)
        num_locs_val = state.get("num_locs", np.array(3, dtype=np.int64))
        freq_dim_val = state.get("freq_dim", np.array(250, dtype=np.int64))
        num_locs = int(num_locs_val.item()) if isinstance(num_locs_val, np.ndarray) else int(num_locs_val)
        freq_dim = int(freq_dim_val.item()) if isinstance(freq_dim_val, np.ndarray) else int(freq_dim_val)

        obj = cls(method=method, eps=eps, num_locs=num_locs, freq_dim=freq_dim)
        center = state["center"].astype(np.float32)
        scale = state["scale"].astype(np.float32)
        # Backward compatibility for old checkpoints with shape (250,).
        if center.ndim == 1:
            center = np.repeat(center[None, :], obj.num_locs, axis=0).astype(np.float32)
        if scale.ndim == 1:
            scale = np.repeat(scale[None, :], obj.num_locs, axis=0).astype(np.float32)
        obj.center = center
        obj.scale = np.maximum(scale, obj.eps)
        return obj


class PerLocationSpectrumDataset(Dataset):
    """
    Yields per-location spectrum windows.

    For each item:
      x_his_loc: (history, freq) = (50, 250)
      y_fut_loc: (horizon, freq) = (10, 250)
      loc_id: scalar int
      t_index: scalar int (window forecast start index in global timeline)
      sample_id: scalar int (unique id used for retrieval self-exclusion)
    """

    def __init__(
        self,
        series_loc: np.ndarray,
        loc_id: int,
        history: int,
        horizon: int,
    ):
        """
        series_loc: (T, F) normalized float32.
        """
        if series_loc.ndim != 2:
            raise ValueError(f"series_loc must be (T, F), got {series_loc.shape}")

        self.series_loc = series_loc.astype(np.float32)
        self.loc_id = int(loc_id)
        self.history = int(history)
        self.horizon = int(horizon)

        # t in [history, T-horizon)
        t_start = history
        t_end = series_loc.shape[0] - horizon
        if t_end <= t_start:
            raise ValueError(
                f"Not enough time steps for history={history}, horizon={horizon}, T={series_loc.shape[0]}"
            )
        self.t_indices = np.arange(t_start, t_end, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.t_indices.shape[0])

    def __getitem__(self, idx: int):
        t = int(self.t_indices[idx])

        # x_his_loc: (history, F)
        x_his = self.series_loc[t - self.history: t]

        # y_fut_loc: (horizon, F)
        y_fut = self.series_loc[t: t + self.horizon]

        # globally unique id for this location-time window
        sample_id = self.loc_id * 10_000_000 + t

        return (
            torch.from_numpy(x_his),
            torch.from_numpy(y_fut),
            torch.tensor(self.loc_id, dtype=torch.long),
            torch.tensor(t, dtype=torch.long),
            torch.tensor(sample_id, dtype=torch.long),
        )


class ExplicitTIndexSpectrumDataset(Dataset):
    """
    Per-location dataset with explicit window start indices.

    This is used for target-domain evaluation with custom stride and tail coverage.
    """

    def __init__(
        self,
        series_loc: np.ndarray,
        loc_id: int,
        history: int,
        horizon: int,
        t_indices: Sequence[int],
    ):
        if series_loc.ndim != 2:
            raise ValueError(f"series_loc must be (T, F), got {series_loc.shape}")

        self.series_loc = series_loc.astype(np.float32)
        self.loc_id = int(loc_id)
        self.history = int(history)
        self.horizon = int(horizon)
        self.t_indices = np.asarray(t_indices, dtype=np.int64)

        if self.t_indices.ndim != 1:
            raise ValueError("t_indices must be 1D")
        if self.t_indices.size == 0:
            raise ValueError("t_indices must not be empty")

        t_total = int(self.series_loc.shape[0])
        t_min = int(self.t_indices.min())
        t_max = int(self.t_indices.max())
        if t_min < self.history:
            raise ValueError(f"Found t < history ({self.history})")
        # Allow inclusive tail t = T-horizon.
        if t_max > (t_total - self.horizon):
            raise ValueError(f"Found t > T-horizon ({t_total - self.horizon})")

    def __len__(self) -> int:
        return int(self.t_indices.shape[0])

    def __getitem__(self, idx: int):
        t = int(self.t_indices[idx])

        # x_his_loc: (history, F)
        x_his = self.series_loc[t - self.history: t]

        # y_fut_loc: (horizon, F)
        y_fut = self.series_loc[t: t + self.horizon]

        sample_id = self.loc_id * 10_000_000 + t
        return (
            torch.from_numpy(x_his),
            torch.from_numpy(y_fut),
            torch.tensor(self.loc_id, dtype=torch.long),
            torch.tensor(t, dtype=torch.long),
            torch.tensor(sample_id, dtype=torch.long),
        )


def _interpolate_nan_per_column(data: np.ndarray) -> np.ndarray:
    """
    Fill NaNs by linear interpolation along time axis for each column.
    Remaining NaNs are forward-filled then backward-filled.

    data: (T, D)
    """
    x = data.copy()
    t = np.arange(x.shape[0])

    for col in range(x.shape[1]):
        col_vals = x[:, col]
        nan_mask = np.isnan(col_vals)
        if not nan_mask.any():
            continue

        valid_mask = ~nan_mask
        if valid_mask.sum() == 0:
            # Entire column is NaN; fill with zeros.
            x[:, col] = 0.0
            continue

        # Linear interpolation for interior NaNs.
        x[nan_mask, col] = np.interp(t[nan_mask], t[valid_mask], col_vals[valid_mask])

        # Safety ffill/bfill in case interpolation still leaves NaN.
        col_vals = x[:, col]
        nan_mask = np.isnan(col_vals)
        if nan_mask.any():
            # forward fill
            for i in range(1, len(col_vals)):
                if np.isnan(col_vals[i]):
                    col_vals[i] = col_vals[i - 1]
            # backward fill
            for i in range(len(col_vals) - 2, -1, -1):
                if np.isnan(col_vals[i]):
                    col_vals[i] = col_vals[i + 1]
            x[:, col] = col_vals

    return x.astype(np.float32)


def load_clean_reshape_csv(
    csv_path: str,
    num_locs: int = 3,
    num_freq: int = 250,
) -> np.ndarray:
    """
    Load CSV and reshape into X with shape (T, L, F).

    Raw CSV shape expected: (T, L*F) = (6839, 750)
    Reshaped output: (T, 3, 250)
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError(f"CSV must be 2D, got shape {raw.shape}")

    expected_cols = num_locs * num_freq
    if raw.shape[1] != expected_cols:
        raise ValueError(
            f"Expected {expected_cols} columns for {num_locs}x{num_freq}, got {raw.shape[1]}"
        )

    cleaned = _interpolate_nan_per_column(raw)
    x_tlf = cleaned.reshape(cleaned.shape[0], num_locs, num_freq).astype(np.float32)
    return x_tlf


def build_lolo_split(
    csv_path: str,
    target_loc: int,
    history: int = 50,
    horizon: int = 10,
    norm_method: str = "zscore",
    normalizer_state: Optional[Dict[str, np.ndarray]] = None,
) -> SplitData:
    """
    Build Leave-One-Location-Out split.

    target_loc in {0,1,2}; source_locs are the other two.

    Returns normalized per-location datasets:
      - source_dataset: concat of 2 source location datasets
      - target_dataset: target location dataset (for zero-shot testing)
    """
    x = load_clean_reshape_csv(csv_path=csv_path, num_locs=3, num_freq=250)  # (T, 3, 250)
    t_total = x.shape[0]

    if target_loc not in {0, 1, 2}:
        raise ValueError(f"target_loc must be one of 0,1,2; got {target_loc}")

    # In this 3-location LOLO setup, the source pool is always the two non-target locations.
    source_locs = [loc for loc in [0, 1, 2] if loc != target_loc]

    # Fit normalizer using source locations only.
    if normalizer_state is None:
        normalizer = SpectrumNormalizer(method=norm_method)
        normalizer.fit_from_tlf_source_only(x_tlf=x, source_locs=source_locs)
    else:
        normalizer = SpectrumNormalizer.from_state_dict(normalizer_state)

    x_norm = normalizer.transform(x)  # broadcasting center/scale over last dim

    # Build lazy datasets per location.
    source_ds_list = [
        PerLocationSpectrumDataset(
            series_loc=x_norm[:, loc, :],  # (T, 250)
            loc_id=loc,
            history=history,
            horizon=horizon,
        )
        for loc in source_locs
    ]

    source_dataset = ConcatDataset(source_ds_list)

    target_dataset = PerLocationSpectrumDataset(
        series_loc=x_norm[:, target_loc, :],
        loc_id=target_loc,
        history=history,
        horizon=horizon,
    )

    n_windows = t_total - history - horizon
    return SplitData(
        source_dataset=source_dataset,
        target_dataset=target_dataset,
        source_locs=source_locs,
        target_loc=target_loc,
        normalizer=normalizer,
        n_windows=n_windows,
    )
