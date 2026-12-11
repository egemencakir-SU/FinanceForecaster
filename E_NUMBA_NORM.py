import numpy as np
from numba import njit, prange
##################################################################################
@njit
def hysteresis(p, lo=0.4, hi=0.6, init=0):  # Applies two-threshold hysteresis so the previous state is preserved inside the neutral probability band.
    y = np.empty(p.size, dtype=np.int8)
    state = init
    for i in range(p.size):
        v = p[i]
        if   v < lo: state = 0  # Switches to class 0 only after probability falls below the lower threshold.
        elif v > hi: state = 1  # Switches to class 1 only after probability rises above the upper threshold.
        y[i] = state
    return y
##################################################################################
@njit(parallel=True, fastmath=True)
def normalize_colwise(arr_):  # Standardizes each feature column independently using its own mean and standard deviation.
    arr = arr_.copy()
    rows, cols = arr.shape
    for j in prange(cols):
        mean_val = 0.0
        for i in range(rows): mean_val += arr[i, j]
        mean_val /= rows

        std_val = 0.0
        for i in range(rows):
            diff = arr[i, j] - mean_val
            std_val += diff * diff
        std_val = (std_val / rows) ** 0.5  # Computes the population standard deviation for the current column.
        if std_val == 0.0: std_val = 1e-5

        for i in range(rows): arr[i, j] = (arr[i, j] - mean_val) / std_val
    return arr
##################################################################################
@njit(parallel=True, fastmath=True)
def normalize_rowwise_centered(arr_):  # Centers each row around 0.5 and rescales it to the [-1, 1] range.
    arr = arr_.copy()
    rows, cols = arr.shape
    for i in prange(rows):
        max_abs_val = 0.0
        for j in range(cols):
            v = arr[i, j] - 0.5
            arr[i, j] = v
            abs_v = v if v >= 0 else -v
            if abs_v > max_abs_val: max_abs_val = abs_v
        if max_abs_val == 0.0: max_abs_val = 1e-5
        inv_max = 1.0 / max_abs_val  # Uses the maximum absolute centered value as the row scaling factor.
        for j in range(cols): arr[i, j] *= inv_max
    return arr
##################################################################################
@njit(parallel=True, fastmath=True)
def normalize_colwise_centered(arr_):  # Centers each column around 0.5 and rescales it by its maximum absolute deviation.
    arr = arr_.copy()
    rows, cols = arr.shape
    for j in prange(cols):
        max_abs_val = 0.0
        for i in range(rows):
            v = arr[i, j] - 0.5
            arr[i, j] = v
            abs_v = v if v >= 0 else -v
            if abs_v > max_abs_val: max_abs_val = abs_v
        if max_abs_val == 0.0: max_abs_val = 1e-5
        inv_max = 1.0 / max_abs_val  # Uses the maximum absolute centered value as the row scaling factor.
        for i in range(rows): arr[i, j] *= inv_max
    return arr
##################################################################################
@njit(parallel=True, fastmath=True)
def normalize_rowwise(arr_):  # Standardizes each sample row independently.
    arr = arr_.copy()
    rows, cols = arr.shape
    for i in prange(rows):
        mean_val = 0.0
        for j in range(cols): mean_val += arr[i, j]
        mean_val /= cols

        std_val = 0.0
        for j in range(cols):
            diff = arr[i, j] - mean_val
            std_val += diff * diff
        std_val = (std_val / cols) ** 0.5
        if std_val == 0.0: std_val = 1e-5

        for j in range(cols): arr[i, j] = (arr[i, j] - mean_val) / std_val
    return arr
##################################################################################
@njit(parallel=True, fastmath=True)
def minmax_colwise(arr_):  # Applies independent min-max scaling to each feature column.
    arr = arr_.copy()
    rows, cols = arr.shape
    for j in prange(cols):
        col_min = arr[0, j]
        col_max = arr[0, j]
        for i in range(1, rows):
            v = arr[i, j]
            if v < col_min: col_min = v
            elif v > col_max: col_max = v

        denom = col_max - col_min  # Computes the feature range used for min-max scaling.
        if denom == 0.0: denom = 1e-5
        for i in range(rows): arr[i, j] = (arr[i, j] - col_min) / denom
    return arr
##################################################################################
@njit(parallel=True, fastmath=True)
def minmax_rowwise(arr_):  # Applies independent min-max scaling to each sample row.
    arr = arr_.copy()
    rows, cols = arr.shape
    for i in prange(rows):
        row_min = arr[i, 0]
        row_max = arr[i, 0]
        for j in range(1, cols):
            v = arr[i, j]
            if v < row_min: row_min = v
            elif v > row_max: row_max = v

        denom = row_max - row_min  # Computes the sample range used for row-wise min-max scaling.
        if denom == 0.0: denom = 1e-5
        for j in range(cols): arr[i, j] = (arr[i, j] - row_min) / denom
    return arr
##################################################################################
