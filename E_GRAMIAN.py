style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def GET_GA(X_file='TI.csv', Fname='GA_ARR.h5', nR=32, Rup=0, Rdown=0, Cleft=0, Cright=0, TIP=3, LIVE=False, to_uint8=False, resize=1, resize_mode='linear', merge=False, tile=False, grid_cols=72, pad_value=0,chunk_size=None, verbose=True):  # Builds and caches Gramian Angular Field representations from rolling feature windows.
    import E_FILE
    import E_DATA
    import E_DATA_AUX
    import sys
    import os
    import gc
    import time
    import numpy as np
    from tqdm               import tqdm
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import as_completed
    from rich.console import Console
    from rich.text   import Text
    console = Console()
    msg0    = '\nfrom GET_GA function in E_GRAMIAN.py:'
    console.print(Text(msg0,style=style3))
    
    COND = E_FILE.should_Write(file1=X_file, file2=Fname, recent_sec=600000)
    if os.path.exists(Fname) and not COND: return E_FILE.read1_h5(Fname)  # Reuses the cached GAF tensor when the source features have not changed.

    out_dtype = np.uint8 if to_uint8 else np.float32
    pad_value = np.array(pad_value, dtype=out_dtype).item()
    ###########################################
    DATA_args = {'nR': nR, 'Rup': Rup, 'Rdown': Rdown, 'Cleft': Cleft, 'Cright': Cright, 'TIP':TIP, 'LIVE':LIVE,}

    if os.path.exists('auxGA.csv'): os.remove('auxGA.csv')
    X_ARR  = E_DATA.GET_XY(X_file=X_file, Fname='auxGA.csv', **DATA_args, drop_cols=None)  # Creates the rolling time-feature windows used as GAF input.
#    X_ARR  = E_DATA.GET_XY(X_file=X_file, Fname='auxGA.csv', **DATA_args, drop_cols=[-1,-2])
    nROW   = X_ARR.shape[0]
    '''
    df_X   = E_FILE.readX_csv(X_file)
    if df_X.shape[0] < nR:
        msg = f'\t Size error: {df_X.shape[0]} < {nR}'
        console.print(Text(msg,style=style1))
        sys.exit()
    df_X   = df_X[:,:-2]
    nROW   = df_X.shape[0]
    nCOL   = df_X.shape[1]
    nC     = nCOL
    newR   = nR + Rup + Rdown
    newC   = nC + Cleft + Cright
    X_ARR  = np.zeros((nROW, newR, newC), dtype=np.float32)
    window = np.arange(nR) - (nR - 1)

    for i in range(nR, nROW):
        inds = window + i
        TMP  = df_X[inds]
        X_ARR[i] = E_DATA_AUX.EXPAND_2D(Cleft, Cright, Rup, Rdown, TMP)
    '''
    ###########################################
    assert X_ARR.ndim == 3, 'X_ARR must be (N,T,F)'  # Enforces the expected sample-by-time-by-feature input layout.
    N, T, F = X_ARR.shape

    resize = int(resize)
    assert resize >= 1, 'resize must be >= 1'
    T2 = T if resize == 1 else T // resize

    if merge:  # Precomputes upper and lower triangle indices used to combine GASF and GADF.
        iu = np.triu_indices(T2, k=0)
        il = np.tril_indices(T2, k=-1)
    
    if  tile:
        grid_cols = int(grid_cols)
        assert grid_cols >= 1, 'grid_cols must be >= 1'

        grid_rows = int(np.ceil(F / grid_cols))  # Determines the number of feature-image rows required by the tiling grid.
        H         = grid_rows * T2
        W         = grid_cols * T2
        row0 = (np.arange(F) // grid_cols) * T2
        col0 = (np.arange(F) %  grid_cols) * T2

        if merge: GA_ARR = np.full((nROW,     H, W), pad_value, dtype=out_dtype)
        else:     GA_ARR = np.full((nROW, 2 * H, W), pad_value, dtype=out_dtype)
    
    TYPE = 1 # Neither merge nor tile: preserve separate GADF and GASF feature channels.
    TYPE = 2 if not merge and     tile else TYPE
    TYPE = 3 if     merge and not tile else TYPE
    TYPE = 4 if     merge and     tile else TYPE

    if   TYPE == 1: GA_ARR = np.full((nROW, T2, T2, 2*F), pad_value, dtype=out_dtype)  # Stores GADF and GASF as separate channels for each feature.
    elif TYPE == 3: GA_ARR = np.full((nROW, T2, T2,   F), pad_value, dtype=out_dtype)  # Stores one merged Gramian matrix channel per feature.
    elif TYPE == 2: GA_ARR = np.full((nROW, 2*H, W), pad_value, dtype=out_dtype)  # Stores tiled GADF and GASF images stacked vertically.
    elif TYPE == 4: GA_ARR = np.full((nROW,   H, W), pad_value, dtype=out_dtype)  # Stores tiled merged Gramian feature images.
    else:
        msg = f'\t ValueError:  Unknown TYPE: {TYPE}'
        console.print(Text(msg,style=style1))
        sys.exit()
    if verbose:
        msg1 = f'\t Input:  {X_ARR.shape} (N,T,F) with T={T}'
        msg2 = f'\t resize={resize}, resize_mode={resize_mode} -> T2={T2}'
        msg3 = f''
        msg4 = f'\t File: {Fname}'
        if TYPE == 1: msg3 = f'\t Shape: ({T2},{T2},{2*F}) [GADF;GASF]'
        if TYPE == 3: msg3 = f'\t Shape: ({T2},{T2},{F}) [GADF/GASF]'
        if TYPE == 2: msg3 = f'\t Shape: ({2*H},{W}) [GADF;GASF stacked] grid_cols={grid_cols}'
        if TYPE == 4: msg3 = f'\t Shape: ({H},{W}) [GADF/GASF stacked] grid_cols={grid_cols}'
        console.print(Text(msg1,style=style2))
        console.print(Text(msg2,style=style2))
        console.print(Text(msg3,style=style2))
        console.print(Text(msg4,style=style2))
    '''
    for i in range(nR, nROW):
        gadf_i, gasf_i = calc_gadf_gasf(X_ARR[i], resize=resize, resize_mode=resize_mode, norm_mode='minmax', clip=True, out_dtype=out_dtype)

        if TYPE == 1:
            GA_ARR[i, :, :, :F] = gadf_i
            GA_ARR[i, :, :, F:] = gasf_i
        if TYPE == 3:
            GA_ARR[i, iu[0], iu[1], :] = gasf_i[iu[0], iu[1], :]
            GA_ARR[i, il[0], il[1], :] = gadf_i[il[0], il[1], :]
        if TYPE == 2: # not merge tile
            for k in range(F):
                r = row0[k]
                c = col0[k]
                GA_ARR[i,      r:r + T2, c:c + T2]    = gadf_i[:, :, k]
                GA_ARR[i, H + r:H + r + T2, c:c + T2] = gasf_i[:, :, k]
        if TYPE == 4: # merge tile
            merged_i = np.empty((T2, T2, F), dtype=out_dtype)
            merged_i[iu[0], iu[1], :] = gasf_i[iu[0], iu[1], :]
            merged_i[il[0], il[1], :] = gadf_i[il[0], il[1], :]
            for k in range(F):
                r = row0[k]
                c = col0[k]
                GA_ARR[i, r:r + T2, c:c + T2] = merged_i[:, :, k]
    '''
    if chunk_size is None:
        chunk_size = max(1, nROW // (4*(os.cpu_count() or 1)))  # Chooses a CPU-scaled default chunk size for parallel GAF generation.
    else:
        chunk_size = max(1, int(chunk_size))
    chunks = [(i0, min(i0 + chunk_size, nROW)) for i0 in range(nR, nROW, chunk_size)]

    def process_chunk(i0, i1):
        nS = i1 - i0
        if   TYPE == 1: buf = np.full((nS, T2, T2, 2 * F), pad_value, dtype=out_dtype)
        elif TYPE == 3: buf = np.full((nS, T2, T2, F), pad_value, dtype=out_dtype)
        elif TYPE == 2: buf = np.full((nS, 2 * H, W), pad_value, dtype=out_dtype)
        elif TYPE == 4: buf = np.full((nS, H, W), pad_value, dtype=out_dtype)
        else:
            msg = f'\t ValueError: Unknown TYPE: {TYPE}'
            console.print(Text(msg,style=style1))
            sys.exit()
        for k, n in enumerate(range(i0, i1)):
            gadf_i, gasf_i = calc_gadf_gasf(X_ARR[n], resize=resize, resize_mode=resize_mode, norm_mode='minmax', clip=True, out_dtype=out_dtype)
            if TYPE == 1:
                buf[k, :, :, :F] = gadf_i
                buf[k, :, :, F:] = gasf_i
            elif TYPE == 3:
                buf[k, iu[0], iu[1], :] = gasf_i[iu[0], iu[1], :]
                buf[k, il[0], il[1], :] = gadf_i[il[0], il[1], :]
            elif TYPE == 2:   # Tile GADF and GASF separately into vertically stacked image grids.
                for j in range(F):
                    r = row0[j]
                    c = col0[j]
                    buf[k,     r:r + T2,     c:c + T2] = gadf_i[:, :, j]
                    buf[k, H + r:H + r + T2, c:c + T2] = gasf_i[:, :, j]
            elif TYPE == 4:   # Merge GADF/GASF triangles first, then tile features into one image grid.
                merged_i = np.empty((T2, T2, F), dtype=out_dtype)
                merged_i[iu[0], iu[1], :] = gasf_i[iu[0], iu[1], :]
                merged_i[il[0], il[1], :] = gadf_i[il[0], il[1], :]

                for j in range(F):
                    r = row0[j]
                    c = col0[j]
                    buf[k, r:r + T2, c:c + T2] = merged_i[:, :, j]
        return i0, i1, buf

    t0 = time.time()

    if len(chunks) == 0: pass
    elif len(chunks) == 1:
        i0, i1, buf = process_chunk(chunks[0][0], chunks[0][1])
        GA_ARR[i0:i1] = buf
    else:
        max_workers = min(len(chunks), os.cpu_count() or 1)  # Limits parallel workers to both available chunks and logical CPU count.

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(process_chunk, i0, i1) for i0, i1 in chunks]
            it = as_completed(futures)
            if verbose:
                it = tqdm(it, total=len(futures), desc='Calculating chunks', unit='chunk')

            for fut in it:
                i0, i1, buf = fut.result()
                GA_ARR[i0:i1] = buf
    
    del X_ARR
    gc.collect()
    if verbose:
        msg = f'\t Calculation time: {time.time() - t0:.2f} seconds'
        console.print(Text(msg,style=style2))
    E_FILE.write1_h5(Fname, GA_ARR, verbose=1, chunk_size=2048, force_dtype=out_dtype)  # Caches the generated Gramian tensor in compressed HDF5 format.
    return GA_ARR
##################################################################################
def GET_GADF_GASF(df_X, nR=32, Rup=0, Rdown=0, Cleft=0, Cright=0, to_uint8=True, resize=1, resize_mode='linear',):  # Generates separate GADF and GASF tensors for all samples.
    import E_FILE
    import E_DATA
    import E_DATA_AUX
    import sys
    import os
    import gc
    import numpy  as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom GET_GADF_GASF function in E_GRAMIAN.py:'
    console.print(Text(msg0,style=style3))
    
    GADF_name =  'GADF_ARR.h5'
    GASF_name =  'GASF_ARR.h5'
    COND1      = E_FILE.should_Write(file1='2D_dataset.h5', file2=GADF_name, recent_sec=60)
    COND2      = E_FILE.should_Write(file1='2D_dataset.h5', file2=GASF_name, recent_sec=60)
    if (os.path.exists(GADF_name)and not COND1) and (os.path.exists(GASF_name)and not COND2):
        return E_FILE.read1_h5(GADF_name), E_FILE.read1_h5(GASF_name)
    out_dtype = np.uint8 if to_uint8 else np.float32
    
    if df_X.shape[0] < nR:
        msg = f'\t Size error: {df_X.shape[0]} < {nR}'
        console.print(Text(msg,style=style1))
        sys.exit()
    ###########################################
    nROW   = df_X.shape[0]
    nCOL   = df_X.shape[1]
    nC     = nCOL
    newR   = nR + Rup + Rdown
    newC   = nC + Cleft + Cright
    X_ARR  = np.zeros((nROW, newR, newC), dtype=np.float32)
    TMP    = np.empty((nR, nC), dtype=np.float32)
    window = np.arange(nR) - (nR - 1)  # [... -4 -3 -2 -1 0]
        
    for i in range(nR, nROW):
        inds = window + i
        TMP  = df_X[inds]
        X_ARR[i] = E_DATA_AUX.EXPAND_2D(Cleft, Cright, Rup, Rdown, TMP)
    ###########################################
    assert X_ARR.ndim == 3, 'X_ARR must be (N,T,F)'  # Enforces the expected sample-by-time-by-feature input layout.
    N, T, F = X_ARR.shape

    resize = int(resize)
    assert resize >= 1, 'resize must be >= 1'
    if resize == 1: T2 = T
    else: T2 = T // resize

    GADF_ARR = np.zeros((nROW, T2, T2, newC), dtype=np.float32)
    GASF_ARR = np.zeros((nROW, T2, T2, newC), dtype=np.float32)

    for i in range(nR, nROW):
        GADF_ARR[i], GASF_ARR[i] = calc_gadf_gasf(X_ARR[i], resize=resize, resize_mode=resize_mode,  norm_mode='minmax', clip=True, out_dtype=out_dtype)
    del X_ARR
    gc.collect()
    E_FILE.write1_h5(GADF_name, GADF_ARR, verbose=1, chunk_size=2048,force_dtype = out_dtype)
    E_FILE.write1_h5(GASF_name, GASF_ARR, verbose=1, chunk_size=2048,force_dtype = out_dtype)
    return GADF_ARR, GASF_ARR
##################################################################################
def GET_GADF_GASF_TILED(df_X, nR=32, Rup=0, Rdown=0, Cleft=0, Cright=0, to_uint8=True, resize=1, resize_mode='paa', grid_cols=74, pad_value=0.0, chunk_size=2048, verbose=1,): # 'paa' 'decimate' 'linear'
    import E_FILE
    import E_DATA
    import E_DATA_AUX
    import sys
    import os
    import gc
    import time
    import numpy as np
    from tqdm         import tqdm
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom GET_GADF_GASF_TILED function in E_GRAMIAN.py:'
    console.print(Text(msg0,style=style3))
    
    GADF_name =  'GADF_ARR_TILED.h5'
    GASF_name =  'GASF_ARR_TILED.h5'
    COND1      = E_FILE.should_Write(file1='2D_dataset.h5', file2=GADF_name, recent_sec=60)
    COND2      = E_FILE.should_Write(file1='2D_dataset.h5', file2=GASF_name, recent_sec=60)
    need_dif = COND1
    need_sum = COND2
    if (not need_sum) and (not need_dif):
        return E_FILE.read1_h5(GADF_name), E_FILE.read1_h5(GASF_name)
    out_dtype = np.uint8 if to_uint8 else np.float32
    
    if df_X.shape[0] < nR:
        msg = f'\t Size error: {df_X.shape[0]} < {nR}'
        console.print(Text(msg,style=style1))
        sys.exit()
    ###########################################
    nROW   = df_X.shape[0]
    nCOL   = df_X.shape[1]
    nC     = nCOL
    newR   = nR + Rup + Rdown
    newC   = nC + Cleft + Cright
    X_ARR  = np.zeros((nROW, newR, newC), dtype=np.float32)
    TMP    = np.empty((nR, nC), dtype=np.float32)
    window = np.arange(nR) - (nR - 1)  # [... -4 -3 -2 -1 0]
        
    for i in range(nR, nROW):
        inds = window + i
        TMP  = df_X[inds]
        X_ARR[i] = E_DATA_AUX.EXPAND_2D(Cleft, Cright, Rup, Rdown, TMP)
    ###########################################
    assert X_ARR.ndim == 3, 'X_ARR must be (N,T,F)'  # Enforces the expected sample-by-time-by-feature input layout.
    N, T, F = X_ARR.shape

    resize = int(resize)
    assert resize >= 1, 'resize must be >= 1'
    if resize == 1: T2 = T
    else:
        if resize_mode in ('paa', 'decimate'): T2 = T // resize
        else: T2 = max(2, int(round(T / resize)))

    grid_cols = int(grid_cols)
    grid_rows = int(np.ceil(F / grid_cols))
    H         = grid_rows * T2
    W         = grid_cols * T2
    GASF_ARR  = np.empty((N, H, W), dtype=out_dtype) if need_sum else None
    GADF_ARR  = np.empty((N, H, W), dtype=out_dtype) if need_dif else None
    
    if verbose:
        msg1 = f'\t Input:  {X_ARR.shape} (N,T,F) with T={T}'
        msg2 = f'\t resize={resize}, resize_mode={resize_mode} -> T2={T2}'
        msg3 = f'\t Output per sample: ({H},{W}) with grid_cols={grid_cols}'
        msg4 = f'\t Files: {GASF_name}, {GADF_name}'
        console.print(Text(msg1,style=style2))
        console.print(Text(msg2,style=style2))
        console.print(Text(msg3,style=style2))
        console.print(Text(msg4,style=style2))

    t0 = time.time()
    it = range(0, N, chunk_size)
    if verbose:
        it = tqdm(it, total=(N // chunk_size) + 1, desc='Calculating chunks', unit='chunk')

    for i0 in it:
        i1 = min(i0 + chunk_size, N)
        buf_sum = np.empty((i1 - i0, H, W), dtype=out_dtype) if need_sum else None
        buf_dif = np.empty((i1 - i0, H, W), dtype=out_dtype) if need_dif else None
        for k, n in enumerate(range(i0, i1)):
            t_dif, t_sum = calc_gadf_gasf_one_sample(X_ARR[n],grid_cols,resize,resize_mode)
            if need_sum: buf_sum[k] = t_sum
            if need_dif: buf_dif[k] = t_dif

        if need_sum: GASF_ARR[i0:i1] = buf_sum
        if need_dif: GADF_ARR[i0:i1] = buf_dif

    if verbose:
        msg = f'\t Calculation time: {time.time() - t0:.2f} seconds'
        console.print(Text(msg,style=style2))
    del X_ARR
    gc.collect()
    E_FILE.write1_h5(GADF_name, GADF_ARR, verbose=1, chunk_size=2048,force_dtype = out_dtype)
    E_FILE.write1_h5(GASF_name, GASF_ARR, verbose=1, chunk_size=2048,force_dtype = out_dtype)
    return GADF_ARR, GASF_ARR
##################################################################################
def GET_GA_ARR3_TILED(df_X, nR=32, Rup=0, Rdown=0, Cleft=0, Cright=0, to_uint8=True, resize=1, resize_mode='paa', grid_cols=74, pad_value=0.0, chunk_size=2048, verbose=1):  # Builds a single image per sample by vertically stacking tiled GADF and GASF representations.
    import E_FILE
    import E_DATA
    import E_DATA_AUX
    import sys
    import os
    import gc
    import time
    import numpy as np
    from tqdm         import tqdm
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom GET_GA_ARR3_TILED function in E_GRAMIAN.py:'
    console.print(Text(msg0,style=style3))
    
    GA_name = 'GA_ARR3_TILED.h5'
    COND    = E_FILE.should_Write(file1='2D_dataset.h5', file2=GA_name, recent_sec=60)
    if os.path.exists(GA_name) and not COND: return E_FILE.read1_h5(GA_name)
    out_dtype = np.uint8 if to_uint8 else np.float32
    
    if df_X.shape[0] < nR:
        msg = f'\t Size error: {df_X.shape[0]} < {nR}'
        console.print(Text(msg,style=style1))
        sys.exit()
    ###########################################
    nROW   = df_X.shape[0]
    nCOL   = df_X.shape[1]
    nC     = nCOL
    newR   = nR + Rup + Rdown
    newC   = nC + Cleft + Cright
    X_ARR  = np.zeros((nROW, newR, newC), dtype=np.float32)
    window = np.arange(nR) - (nR - 1)

    for i in range(nR, nROW):
        inds = window + i
        TMP  = df_X[inds]
        X_ARR[i] = E_DATA_AUX.EXPAND_2D(Cleft, Cright, Rup, Rdown, TMP)
    ###########################################
    assert X_ARR.ndim == 3, 'X_ARR must be (N,T,F)'  # Enforces the expected sample-by-time-by-feature input layout.
    N, T, F = X_ARR.shape

    resize = int(resize)
    assert resize >= 1, 'resize must be >= 1'
    if resize == 1: T2 = T
    else:
        if resize_mode in ('paa', 'decimate'): T2 = T // resize
        else: T2 = max(2, int(round(T / resize)))

    grid_cols = int(grid_cols)
    grid_rows = int(np.ceil(F / grid_cols))
    H         = grid_rows * T2
    W         = grid_cols * T2
    H2        = 2 * H   # stack GADF and GASF vertically
    GA_ARR    = np.empty((N, H2, W), dtype=out_dtype)

    if verbose:
        msg1 = f'\t Input:  {X_ARR.shape} (N,T,F) with T={T}'
        msg2 = f'\t resize={resize}, resize_mode={resize_mode} -> T2={T2}'
        msg3 = f'\t Output per sample: ({H2},{W}) [GADF;GASF stacked] with grid_cols={grid_cols}'
        msg4 = f'\t File: {GA_name}'
        console.print(Text(msg1,style=style2))
        console.print(Text(msg2,style=style2))
        console.print(Text(msg3,style=style2))
        console.print(Text(msg4,style=style2))

    t0 = time.time()
    it = range(0, N, chunk_size)
    if verbose:
        it = tqdm(it, total=(N + chunk_size - 1) // chunk_size, desc='Calculating chunks', unit='chunk')

    for i0 in it:
        i1 = min(i0 + chunk_size, N)
        buf = np.empty((i1 - i0, H2, W), dtype=out_dtype)

        for k, n in enumerate(range(i0, i1)):
            t_dif, t_sum = calc_gadf_gasf_one_sample(X_ARR[n], grid_cols, resize, resize_mode)
            buf[k, :H, :] = t_dif
            buf[k, H:, :] = t_sum

        GA_ARR[i0:i1] = buf

    if verbose:
        msg = f'\t Calculation time: {time.time() - t0:.2f} seconds'
        console.print(Text(msg,style=style2))
    E_FILE.write1_h5(GA_name, GA_ARR, verbose=1, chunk_size=2048, force_dtype=out_dtype)
    return GA_ARR
##################################################################################
def calc_gadf_gasf(TMP, resize=1, resize_mode='linear', norm_mode='minmax', clip=True, out_dtype=None):  # Computes per-feature Gramian Angular Difference and Summation Fields.
    import E_DATA
    import E_DATA_AUX
    import sys
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
#   msg0    = '\nfrom calc_gadf_gasf function in E_GRAMIAN.py:'
#   console.print(Text(msg0,style=style3))
    
    if out_dtype is None: out_dtype = np.float32
    X = np.asarray(TMP, dtype=np.float64)
    
    if X.ndim != 2:
        msg = f'\t ValueError: TMP must be 2D: (time_line, n_features)'
        console.print(Text(msg,style=style1))
        sys.exit()
    
    if not isinstance(resize, (int, np.integer)):
        msg = f'\t TypeError: resize must be integer'
        console.print(Text(msg,style=style1))
        sys.exit()
    
    if resize <= 0:
        msg = f'\t ValueError: resize must be >= 1'
        console.print(Text(msg,style=style1))
        sys.exit()

    out_dtype = np.dtype(out_dtype).type
    if out_dtype not in (np.float32, np.uint8):
        msg = f'\t ValueError: out_dtype must be np.float32 or np.uint8'
        console.print(Text(msg,style=style1))
        sys.exit()

    T, F = X.shape
    T2 = T // resize
    if T2 < 1:
        msg = f'\t ValueError: (time_line // resize) must be >= 1'
        console.print(Text(msg,style=style1))
        sys.exit()

    if out_dtype == np.float32:
        DIF = np.empty((T2, T2, F), dtype=np.float32)
        SUM = np.empty((T2, T2, F), dtype=np.float32)
    else:
        DIF = np.empty((T2, T2, F), dtype=np.uint8)
        SUM = np.empty((T2, T2, F), dtype=np.uint8)

    for k in range(F):
        col  = X[:, k]
        y    = E_DATA_AUX.resize_1d(col, T2, resize_mode=resize_mode)
        z    = E_DATA_AUX.scale_to_unit_interval(y, norm_mode=norm_mode, clip=clip)  # Maps the resampled feature into the valid angular encoding interval [-1, 1].
        c    = z
        s    = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        gasf = np.outer(c, c) - np.outer(s, s)  # Computes the Gramian Angular Summation Field.
        gadf = np.outer(s, c) - np.outer(c, s)  # Computes the Gramian Angular Difference Field.

        if out_dtype == np.float32:
            SUM[:, :, k] = gasf.astype(np.float32)
            DIF[:, :, k] = gadf.astype(np.float32)
        else:  # Map Gramian values from [-1, 1] to uint8 [0, 255].
            us           = np.clip((gasf + 1.0) * 0.5, 0.0, 1.0)
            ud           = np.clip((gadf + 1.0) * 0.5, 0.0, 1.0)
            SUM[:, :, k] = (us * 255.0 + 0.5).astype(np.uint8)
            DIF[:, :, k] = (ud * 255.0 + 0.5).astype(np.uint8)

    return DIF, SUM
##################################################################################
def calc_gadf_gasf_one_sample(Xn, grid_cols, resize, resize_mode, to_uint8=True, pad_value=0.0):  # Vectorizes GADF/GASF construction for one sample and tiles all feature matrices.
    import E_DATA_AUX
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = f'\nfrom calc_gadf_gasf_one_sample function in E_DATA.py:'
#   console.print(Text(msg0,style=style3))
    
    T, F = Xn.shape
    if resize == 1: T2 = T
    else:
        if resize_mode in ('paa', 'decimate'): T2 = T // resize
        else: T2 = max(2, int(round(T / resize)))
        
    grid_rows = int(np.ceil(F / grid_cols))
    H    = grid_rows * T2
    W    = grid_cols * T2

    eps  = 1e-12
    Xn2  = E_DATA_AUX.resize_2d(Xn,resize,resize_mode) # (T2,F)
    A    = Xn2.T.astype(np.float64, copy=False)  # (F,T2)
    amin = A.min(axis=1, keepdims=True)
    amax = A.max(axis=1, keepdims=True)
    den  = np.maximum(amax - amin, eps)
    x    = 2.0 * ((A - amin) / den) - 1.0
    x    = np.clip(x, -1.0, 1.0)

    const_mask = (amax - amin) < eps  # (F,1)
    s = np.sqrt(np.maximum(1.0 - x * x, 0.0))  # (F,T2)
    G_sum = (x[:, :, None] * x[:, None, :]) - (s[:, :, None] * s[:, None, :])  # Computes all feature-wise GASF matrices in one vectorized operation.
    G_dif = (s[:, :, None] * x[:, None, :]) - (x[:, :, None] * s[:, None, :])  # Computes all feature-wise GADF matrices in one vectorized operation.

    if np.any(const_mask):
        mask = const_mask[:, 0]
        G_sum[mask, :, :] = 0.0
        G_dif[mask, :, :] = 0.0

    tile_SUM = np.full((H, W), pad_value, dtype=np.float64)
    tile_DIF = np.full((H, W), pad_value, dtype=np.float64)

    for fidx in range(F):
        r = fidx // grid_cols
        c = fidx % grid_cols
        y0, y1 = r * T2, (r + 1) * T2
        x0, x1 = c * T2, (c + 1) * T2
        tile_SUM[y0:y1, x0:x1] = G_sum[fidx]
        tile_DIF[y0:y1, x0:x1] = G_dif[fidx]

    if to_uint8 == False:
        tile_SUM = tile_SUM.astype(np.float32)
        tile_DIF = tile_DIF.astype(np.float32)
    else:  # Map tiled Gramian values from [-1, 1] to uint8 [0, 255].
        us       = np.clip((tile_SUM + 1.0) * 0.5, 0.0, 1.0)
        ud       = np.clip((tile_DIF + 1.0) * 0.5, 0.0, 1.0)
        tile_SUM = (us * 255.0 + 0.5).astype(np.uint8)
        tile_DIF = (ud * 255.0 + 0.5).astype(np.uint8)

    return tile_DIF, tile_SUM
##################################################################################
def tile_gaf_layers(X4, grid_cols, pad_value=0.0, dtype=None):  # Tiles a 4D stack of per-feature Gramian matrices into one 2D image per sample.
#   X4        : shape (nROW, T2, T2, F)
#   X3        : shape (nROW, H, W)
#   grid_cols : number of sub images on the single line
    import sys
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom tile_gaf_layers function in E_GRAMIAN.py:'
    console.print(Text(msg0,style=style3))
    
    X4 = np.asarray(X4)
    if X4.ndim != 4:
        msg = f'\t ValueError: X4 must be 4D with shape (nROW, T2, T2, F)'
        console.print(Text(msg,style=style1))
        sys.exit()
        
    if not isinstance(grid_cols, (int, np.integer)) or grid_cols <= 0:
        msg = f'\t ValueError: grid_cols must be a positive integer'
        console.print(Text(msg,style=style1))
        sys.exit()
        
    out_dtype = X4.dtype if dtype is None else dtype
    
    nROW, T2, T2b, F = X4.shape
    if T2 != T2b:
        msg = f'\t ValueError: X4 shape must be (nROW, T2, T2, F), so dims 1 and 2 must be equal'
        console.print(Text(msg,style=style1))
        sys.exit()
    
    grid_rows = (F + grid_cols - 1) // grid_cols   # ceil(F / grid_cols)
    H    = grid_rows * T2
    W    = grid_cols * T2
    
    X3 = np.full((nROW, H, W), pad_value, dtype=out_dtype)
    for s in range(nROW):
        for k in range(F):
            r  = k // grid_cols
            c  = k  % grid_cols
            r0 = r  * T2
            r1 = r0 + T2
            c0 = c  * T2
            c1 = c0 + T2
            X3[s, r0:r1, c0:c1] = X4[s, :, :, k]
    return X3
##################################################################################
