from typing import Dict

import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "MSE": mse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
    }


def compute_window_level_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Window-level metrics averaged across windows.

    y_true/y_pred: (N, H, F)
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}")
    if y_true.ndim != 3:
        raise ValueError(f"Expected (N,H,F), got {y_true.shape}")

    per_window_mse = np.mean((y_true - y_pred) ** 2, axis=(1, 2))
    per_window_mae = np.mean(np.abs(y_true - y_pred), axis=(1, 2))
    per_window_rmse = np.sqrt(per_window_mse)

    return {
        "MSE": float(np.mean(per_window_mse)),
        "MAE": float(np.mean(per_window_mae)),
        "RMSE": float(np.mean(per_window_rmse)),
    }
