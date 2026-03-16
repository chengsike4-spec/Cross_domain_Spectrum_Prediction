import numpy as np


def moving_average_1d(x: np.ndarray, window: int) -> np.ndarray:
    """
    Centered moving average with edge padding and same-length output.
    """
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")

    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError(f"moving_average_1d expects 1D input, got shape {x.shape}")
    if window <= 1:
        return x.copy()

    left_pad = window // 2
    right_pad = window - 1 - left_pad
    x_pad = np.pad(x.astype(np.float64, copy=False), (left_pad, right_pad), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    y = np.convolve(x_pad, kernel, mode="valid")
    return y.astype(x.dtype, copy=False)


def smooth_array_along_axis(arr: np.ndarray, window: int, axis: int) -> np.ndarray:
    """
    Apply the centered moving average independently along one axis.
    """
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")

    arr = np.asarray(arr)
    if window <= 1:
        return arr.copy()

    return np.apply_along_axis(moving_average_1d, axis=axis, arr=arr, window=window)
