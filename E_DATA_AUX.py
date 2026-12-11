style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def sigmoid_aux(x, temperature=2.0, clip_z=20.0, centered=True):  # Applies a numerically stable sigmoid transformation with optional centering to [-1, 1].
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom sigmoid_aux in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    if temperature <= 0.0: raise ValueError("temperature must be positive")
    x        = np.asarray(x, dtype=np.float32)
    x        = np.clip(x / temperature, -clip_z, clip_z)
    out      = np.empty_like(x)
    pos      = x >= 0.0
    neg      = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex       = np.exp(x[neg])
    out[neg] = ex / (1.0 + ex)

    if centered: out = 2.0 * out - 1.0
    return out
##################################################################################
def roll_sigmoid_aux(s_, WIN=512, eps=1e-8):  # Performs rolling robust scaling before the sigmoid transformation.
    import pandas as pd
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom roll_sigmoid_aux in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    s = s_.copy()
    med = s.rolling(WIN, min_periods=1).median()
    mad = (s - med).abs().rolling(WIN, min_periods=1).median()
    z   = (s - med) / (mad + eps)
    return pd.Series(sigmoid_aux(z), index=s.index)
##################################################################################
def roll_minmax_aux(s_, WIN=512, eps = 1e-8):  # Applies rolling min-max normalization using the local historical window.
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom roll_minmax_aux in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    s = s_.copy()
    rmin = s.rolling(WIN, min_periods=1).min()
    rmax = s.rolling(WIN, min_periods=1).max()
    return (s - rmin) / (rmax - rmin + eps)
##################################################################################
def normalize_rowwise_centered(arr_):  # Centers each row around 0.5 and rescales it by its maximum absolute deviation.
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom normalize_rowwise_centered in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    arr = arr_.copy()
    arr = arr.astype(np.float32, copy=False)
    np.subtract(arr, 0.5, out=arr)
    row_max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
    zero_rows = (row_max_abs < 1e-12)
    if np.any(zero_rows): row_max_abs[zero_rows] = 1e-5
    np.divide(arr, row_max_abs, out=arr)
    return arr
##################################################################################
def normalize_colwise_centered(arr_):  # Centers each column around 0.5 and rescales it by its maximum absolute deviation.
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom normalize_colwise_centered in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    arr = arr_.copy()
    arr = arr.astype(np.float32, copy=False)
    np.subtract(arr, 0.5, out=arr)
    col_max_abs = np.max(np.abs(arr), axis=0, keepdims=True)
    zero_cols = (col_max_abs < 1e-12)
    if np.any(zero_cols): col_max_abs[zero_cols] = 1e-5
    np.divide(arr, col_max_abs, out=arr)
    return arr
##################################################################################
def normalize_rowwise(arr_):  # Standardizes each row independently using its own mean and standard deviation.
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom normalize_rowwise in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    arr = arr_.copy()
    arr  = arr.astype(np.float32, copy=False)  # ensures no extra copy, forces float32
    mean = np.mean(arr, axis=1, keepdims=True)
    std  = np.std (arr, axis=1, keepdims=True)
    std[std == 0] = 1e-5  # avoid division by zero
    np.subtract(arr, mean, out=arr)
    np.divide(arr, std, out=arr)
    return arr
##################################################################################
def normalize_colwise(arr_):  # Standardizes each feature column independently.
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom normalize_colwise in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    arr = arr_.copy()
    arr  = arr.astype(np.float32, copy=False)  # ensures no extra copy, forces float32
    mean = np.mean(arr, axis=0, keepdims=True)
    std  = np.std (arr, axis=0, keepdims=True)
    std[std == 0] = 1e-5
    np.subtract(arr, mean, out=arr)
    np.divide(arr, std, out=arr)
    return arr
##################################################################################
def minmax_rowwise(arr_):  # Applies independent min-max normalization to every row.
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom minmax_rowwise in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    arr     = arr_.copy()
    arr     = arr.astype(np.float32, copy=False)
    row_min = np.min(arr, axis=1, keepdims=True)
    row_max = np.max(arr, axis=1, keepdims=True)
    denom   = row_max - row_min
    denom[denom == 0] = 1e-5
    np.subtract(arr, row_min, out=arr)
    np.divide(arr, denom, out=arr)
    return arr
##################################################################################
def minmax_colwise(arr_):  # Applies independent min-max normalization to every column.
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom minmax_colwise in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    arr     = arr_.copy()
    arr     = arr.astype(np.float32, copy=False)
    col_min = np.min(arr, axis=0, keepdims=True)
    col_max = np.max(arr, axis=0, keepdims=True)
    denom   = col_max - col_min
    denom[denom == 0] = 1e-5  # avoid division by zero
    np.subtract(arr, col_min, out=arr)
    np.divide(arr, denom, out=arr)
    return arr
##################################################################################
def resize_2d(Xn_,resize,resize_mode): # Xn is (T,F) -> returns (T2,F); supports PAA, decimation, and linear resampling.
    import sys
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom resize_2d in E_DATA_AUX.py function:'
    console.print(Text(msg0,style=style3))
    
    minmax_colwise
    Xn = Xn_.copy()
    T  = Xn.shape[0]
    F  = Xn.shape[1]
    if resize == 1: return Xn
    if resize_mode == 'paa':
        T2 = T // resize
        if T2 < 2: sys.exit('ValueError: resize too large: resulting T2 < 2')
        T_use = T2 * resize
        Xc = Xn[:T_use]  # truncate tail if not divisible
        Xc = Xc.reshape(T2, resize, F).mean(axis=1)
        return Xc

    if resize_mode == 'decimate':
        T2 = T // resize
        if T2 < 2: sys.exit ('ValueError: resize too large: resulting T2 < 2')
        idx = np.arange(0, T2 * resize, resize)
        return Xn[idx]

    if resize_mode == 'linear':
        T2 = max(2, int(round(T / resize)))
        t_old = np.linspace(0.0, 1.0, T)
        t_new = np.linspace(0.0, 1.0, T2)
        # interpolate each feature
        out = np.empty((T2, F), dtype=Xn.dtype)
        for j in range(F): out[:, j] = np.interp(t_new, t_old, Xn[:, j])
        return out
    sys.exit('ValueError: resize_mode must be one of: paa/decimate/linear')
##################################################################################
def resize_1d(x_, new_len, resize_mode='linear'):  # Resamples a 1D sequence using the selected interpolation or aggregation rule.
    import sys
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
#    msg0    = '\nfrom resize_1d in E_DATA_AUX.py function:'
#    console.print(Text(msg0,style=style3))
    
    x = x_.copy()
    x = np.asarray(x, dtype=np.float64)
    old_len = x.shape[0]

    if new_len < 1: sys.exit('ValueError: new_len must be >= 1')

    if old_len == new_len: return x.copy()

    if resize_mode == 'linear':
        old_idx = np.arange(old_len, dtype=np.float64)
        new_idx = np.linspace(0.0, old_len - 1.0, new_len, dtype=np.float64)
        return np.interp(new_idx, old_idx, x)

    elif resize_mode == 'nearest':
        new_idx = np.linspace(0.0, old_len - 1.0, new_len, dtype=np.float64)
        idx = np.rint(new_idx).astype(np.int64)
        idx = np.clip(idx, 0, old_len - 1)
        return x[idx]

    elif resize_mode == 'mean':
        out = np.empty(new_len, dtype=np.float64)
        edges = np.linspace(0, old_len, new_len + 1)
        for i in range(new_len):
            a = int(np.floor(edges[i]))
            b = int(np.floor(edges[i + 1]))
            if b <= a:
                a = min(a, old_len - 1)
                b = min(a + 1, old_len)
            seg = x[a:b]
            out[i] = np.mean(seg) if seg.size > 0 else x[min(a, old_len - 1)]
        return out

    elif resize_mode == 'median':
        out = np.empty(new_len, dtype=np.float64)
        edges = np.linspace(0, old_len, new_len + 1)
        for i in range(new_len):
            a = int(np.floor(edges[i]))
            b = int(np.floor(edges[i + 1]))
            if b <= a:
                a = min(a, old_len - 1)
                b = min(a + 1, old_len)
            seg = x[a:b]
            out[i] = np.median(seg) if seg.size > 0 else x[min(a, old_len - 1)]
        return out

    elif resize_mode == 'first':
        out = np.empty(new_len, dtype=np.float64)
        edges = np.linspace(0, old_len, new_len + 1)
        for i in range(new_len):
            a = int(np.floor(edges[i]))
            a = min(a, old_len - 1)
            out[i] = x[a]
        return out

    elif resize_mode == 'last':
        out = np.empty(new_len, dtype=np.float64)
        edges = np.linspace(0, old_len, new_len + 1)
        for i in range(new_len):
            b = int(np.floor(edges[i + 1])) - 1
            b = max(0, min(b, old_len - 1))
            out[i] = x[b]
        return out

    else:
        sys.exit('ValueError: resize_mode must be one of: linear/nearest/mean/median/first/last')
##################################################################################
def scale_to_unit_interval(x_, norm_mode='minmax', clip=True, eps=1e-8):  # Scales a vector to the bounded [-1, 1] range using the selected normalization method.
    import sys
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
#    msg0    = '\nfrom scale_to_unit_interval in E_DATA_AUX.py function:'
#    console.print(Text(msg0,style=style3))
    
    x = x_.copy()
    x = np.asarray(x, dtype=np.float64)
    if norm_mode == 'minmax':
        xmin = np.min(x)
        xmax = np.max(x)
        if xmax - xmin <= eps: z = np.zeros_like(x)
        else: z = 2.0 * (x - xmin) / (xmax - xmin) - 1.0

    elif norm_mode == 'zscore':
        mu = np.mean(x)
        sd = np.std(x)
        if sd <= eps: z = np.zeros_like(x)
        else:
            z = (x - mu) / sd
            m = np.max(np.abs(z))
            if m > eps: z = z / m
            else: z = np.zeros_like(x)

    elif norm_mode == 'maxabs':
        m = np.max(np.abs(x))
        if m <= eps: z = np.zeros_like(x)
        else: z = x / m

    elif norm_mode == 'robust':
        q1 = np.percentile(x, 25.0)
        q3 = np.percentile(x, 75.0)
        iqr = q3 - q1
        med = np.median(x)
        if iqr <= eps: z = np.zeros_like(x)
        else:
            z = (x - med) / iqr
            m = np.max(np.abs(z))
            if m > eps: z = z / m
            else: z = np.zeros_like(x)

    elif norm_mode == 'none': z = x.copy()
    else:
        sys.exit('ValueError: norm_mode must be one of: minmax/zscore/maxabs/robust/none')

    if clip: z = np.clip(z, -1.0, 1.0)
    return z
##################################################################################
def EXPAND_2D(CL, CR, RU, RD, MAT):  # Pads a 2D feature matrix using mirrored boundary values.
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
#    msg0    = '\nfrom EXPAND_2D in E_DATA_AUX.py function:'
#    console.print(Text(msg0,style=style3))
    
    nR, nC = MAT.shape
    newR, newC = nR+RU+RD, nC+CL+CR
    newMAT = np.zeros((newR, newC), dtype=MAT.dtype)
    newMAT[RU:RU+nR, CL:CL+nC] = MAT # Insert original matrix
    if CL > 0: newMAT[RU:RU+nR,     :CL] = np.fliplr(MAT[:,   :CL])  # L reflection
    if CR > 0: newMAT[RU:RU+nR,CL+nC:  ] = np.fliplr(MAT[:,-CR:  ])  # R reflection
    if RU > 0: newMAT[     :RU,:] = np.flipud(newMAT[RU      :2*RU ,:])  # Top reflection
    if RD > 0: newMAT[nR+RU:  ,:] = np.flipud(newMAT[nR+RU-RD:nR+RU,:])
    return newMAT
##################################################################################
