
style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
style4  = 'underline bold rgb(255,0,0) on rgb(255,255,0)'
##################################################################################
def PAR_CONTROL(NORM,MODE,USE,TIP,verbose=1):  # Validates model/input compatibility and returns dataset naming, model extension, and shape parameters.
    import E_CONSTANTS as C
    C.ensure_dirs()
    import sys
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom PAR_CONTROL function in E_MASTER_AUX.py:'
    if verbose == 1: console.print(Text(msg0,style=style3))

    if NORM not in C.valid_norm:
        msg = f'\tUnsupported normalization "{NORM}". Supported types are: {[str(v) for v in valid_norm]}.'
        if verbose == 1: console.print(Text(msg,style=style1))
        sys.exit()
        
    if MODE not in C.valid_mode:
        msg = f'\tUnsupported model "{MODE}". Supported types are: {[str(v) for v in valid_mode]}.'
        if verbose == 1: console.print(Text(msg,style=style1))
        sys.exit()

    if MODE in{'XGB','CAT','LGB','RFT','ADA','DTR','cDTR','LVQ','RBF'} and not (USE == C.USE.D1 or USE == C.USE.IN):
        msg = '\tFor {MODE}, either D1 or IN must be True'
        if verbose == 1: console.print(Text(msg,style=style1))
        return -1, -1, -1

    if USE < C.USE.IN or USE > C.USE.GA31:
        msg = '\tExactly one dataset type must be selected'
        if verbose == 1: console.print(Text(msg, style=style1))
        return -1, -1, -1
        
    ARGS = {'nR': 24, 'Rup': 0, 'Rdown': 4, 'Cleft': 2, 'Cright': 2, 'TIP':TIP, 'LIVE':False,}
    if USE == C.USE.D2:
        if MODE in{'GRU', 'LSTM', 'DEEP'} : ARGS = {**ARGS, 'nR': 16, 'Rup': 0, 'Rdown': 0, 'Cleft': 0, 'Cright': 0}
        if MODE in{'TCN','TRANS'} : ARGS = {**ARGS, 'nR': 12, 'Rup': 0, 'Rdown': 4, 'Cleft': 0, 'Cright': 0}
        if MODE in{'CNN' ,'RES'}  : ARGS = {**ARGS, 'nR': 12, 'Rup': 0, 'Rdown': 4, 'Cleft': 2, 'Cright': 2}
    if USE == C.USE.GA20 or USE == C.USE.GA30:
        ARGS = {**ARGS, 'nR': 12, 'Rup': 0, 'Rdown': 0, 'Cleft': 0, 'Cright': 0}
    if USE == C.USE.GA21 or USE == C.USE.GA31:
        ARGS = {**ARGS, 'nR': 16, 'Rup': 0, 'Rdown': 0, 'Cleft': 0, 'Cright': 0}
    
    if   MODE == 'XGB' : ext = '.json'
    elif MODE == 'CAT' : ext = '.cbm'
    elif MODE == 'LGB' : ext = '.lgb'
    elif MODE == 'RFT' : ext = '.rft'
    elif MODE == 'ADA' : ext = '.ada'
    elif MODE == 'DTR' : ext = '.dtr'
    elif MODE == 'cDTR': ext = '.cdtr'
    elif MODE == 'LVQ' : ext = '.LVQ'
    elif MODE == 'RBF' : ext = '.keras'
    else: ext = '.keras'

    if   USE == C.USE.D1  : X_name = f'dataset_1D'
    elif USE == C.USE.D2  : X_name = f'dataset_2D_{MODE}'
    elif USE == C.USE.GA20: X_name = f'dataset_GA'
    elif USE == C.USE.GA21: X_name = f'dataset_GA'
    elif USE == C.USE.GA30: X_name = f'dataset_GA'
    elif USE == C.USE.GA31: X_name = f'dataset_GA'
    elif USE == C.USE.IN  : X_name = f'dataset_IN'
    return X_name, ext, ARGS  # Returns the canonical input dataset name, model extension, and input-generation arguments.
##################################################################################
def GET_X_FROM_NAME(MODEL_NAME, IMAGE=False):  # Reconstructs the correct input representation directly from a model filename.
    import E_CONSTANTS as C
    C.ensure_dirs()
    import E_MODEL_AUX
    import E_FILE
    import E_DATA
    import E_GRAMIAN
    from rich.console import Console
    from rich.text    import Text
    
    console = Console()
    msg0    = '\nfrom WRITE_PROB function in E_MASTER_AUX.py:'
#    console.print(Text(msg0,style=style3))
    n_prev     = 2
#   INPUT DATA PREPARATION (cols_to_use)
#   n = 56 # 72 56 ->128
#   rng  = np.random.default_rng(123)
#   USE1 = np.arange(0, n)
#   USE2 = np.arange(56, 56+n)
#   USE3 = np.sort(rng.choice(128, size=n, replace=False))

    base_path, MODE, USE, TIP, NORM, SUBTYPE, ext = E_MODEL_AUX.parse_model_name(MODEL_NAME)  # Parses model metadata encoded in the filename.
    X_name, _, ARGS = PAR_CONTROL(NORM,MODE,USE,TIP)
    conf_name  = f'_U{int(USE)}_TIP{int(TIP)}_{NORM}'
    Fname      = C.data_path / f'{X_name}_U{int(USE)}_TIP{int(TIP)}.h5'
    iname      = C.data_path / f'{X_name}_U{int(USE)}_TIP{int(TIP)}.png'
    MODEL_BASE = C.mode_path / f'CNN{conf_name}.keras'

# U1 D1   (384,1)
# U2 D2   ( 16,128)  ( 16,132)
# U3 GA20 (192,192)
# U4 GA21 (128,256)
# U5 GA30 (12 ,12,256)
# U6 GA31 (16 ,16,128)

    if USE == C.USE.D1  : X = E_FILE.readX_csv  (X_file=C.X_file, n_prev = n_prev, cols_to_use=None, normalize = False)  # Builds flat 1D inputs by concatenating current and lagged feature vectors.
    if USE == C.USE.D2  : X = E_DATA.GET_XY     (X_file=C.X_file, Fname=Fname, **ARGS)  # Builds rolling time-by-feature matrices.
    if USE == C.USE.GA20: X = E_GRAMIAN.GET_GA  (X_file=C.X_file, Fname=Fname, **ARGS, grid_cols=16, merge=False, tile=True)  # Builds tiled GADF/GASF image representations without triangle merging.
    if USE == C.USE.GA21: X = E_GRAMIAN.GET_GA  (X_file=C.X_file, Fname=Fname, **ARGS, grid_cols=16, merge=True , tile=True)  # Builds tiled Gramian images with GADF/GASF triangle merging.
    if USE == C.USE.GA30: X = E_GRAMIAN.GET_GA  (X_file=C.X_file, Fname=Fname, **ARGS, grid_cols=16, merge=False, tile=False)  # Builds untiled multi-channel GADF/GASF tensors.
    if USE == C.USE.GA31: X = E_GRAMIAN.GET_GA  (X_file=C.X_file, Fname=Fname, **ARGS, grid_cols=16, merge=True , tile=False)  # Builds untiled merged Gramian tensors.
    if USE == C.USE.IN  : X = E_DATA.LOAD_INTER (X_file=C.X_file, Fname=Fname, **ARGS, MODEL_BASE=MODEL_BASE)  # Loads intermediate CNN feature representations.
    
    DIM      = X.ndim
    nDATA    = X.shape[0] if DIM > 0 else 0
    nROW     = X.shape[1] if DIM > 1 else 0
    nCOL     = X.shape[2] if DIM > 2 else 0
    nCHANNEL = X.shape[3] if DIM > 3 else 1
    console.print(Text(f'X DATA: {X.shape} ({X.dtype})',style=style2))
    if IMAGE:
        idx = min(1100, len(X) - 1)
        if   USE == C.USE.GA20 or USE == C.USE.GA21 or USE == C.USE.D2: img = X[idx,:,:]
        elif USE == C.USE.GA30 or USE == C.USE.GA31: img = X[idx,:,:,0]
        elif USE == C.USE.IN   or USE == C.USE.D1  : img = X[idx,:]
        E_FILE.save_png(img, out_png_name=iname)
        del img
    
    return X
##################################################################################
# CREATE MODEL FILES after training for each model in MODEL_NAMES
def WRITE_MODE(_y, NUM_ROWS, trn_idx, val_idx, model_names, ASSET, W_DATA, R_DATA, nBATCH, CONTINUE):  # Trains each requested model using the input representation implied by its filename.
    import E_CONSTANTS as C
    C.ensure_dirs()
    import E_MODEL
    import E_MODEL_AUX
    import E_MODEL_HYP
    import E_MODEL_HYP_PAR
    import gc
    import sys
    import numpy as np
    
    from pathlib import Path
    from rich.console import Console
    from rich.text import Text

    console = Console()
    msg     = '\nfrom WRITE_MODE function in E_MASTER_AUX.py:'
    console.print(Text(msg,style=style3))

    epochs  = 500  # Maximum number of epochs passed to neural-network training.
    R_DATA  = np.ascontiguousarray(R_DATA, dtype=np.float32)
    trn_idx = np.ascontiguousarray(trn_idx)
    val_idx = np.ascontiguousarray(val_idx)
    y       = np.ascontiguousarray(_y, dtype=np.float32).copy()
    
    if len(y) != NUM_ROWS:
        msg = f'ValueError: Check file lengths y:{len(y)}, NUM_ROWS:{NUM_ROWS}'
        console.print(Text(msg,style=style1))
        sys.exit()
      
    if W_DATA is None or len(W_DATA) <= 1:
        W_DATA = np.ones((len(y),), dtype=np.float32)
    else:
        W_DATA = np.ascontiguousarray(W_DATA, dtype=np.float32).reshape(-1)
    if W_DATA.shape[0] != y.shape[0]:
        msg     = f'ValueError: W_DATA length mismatch. W_np={W_np.shape[0]}, Y_np={Y_np.shape[0]}'
        console.print(Text(msg,style=style1))
        sys.exit()
        
    for MODEL_NAME in model_names:

        GO_ON      = CONTINUE
        model_path = Path(MODEL_NAME)
        base_name  = model_path.stem
        parent     = model_path.parent
        MODEL_LAST = str(parent / f'{base_name}_LAST.keras')
        MODEL_ACC  = str(parent / f'{base_name}_ACC.weights.h5')
        MODEL_LOSS = str(parent / f'{base_name}_LOSS.weights.h5')
        
        if  Path(MODEL_ACC).exists() and GO_ON:
            console.print(Text(f'{MODEL_ACC} exist skipping',style=style4))
            continue
            
        if not Path(MODEL_LAST).exists() and GO_ON:
            console.print(Text(f'{MODEL_LAST} not exist skipping',style=style4))
            continue
            
        if Path(MODEL_NAME).exists() and not GO_ON:
            console.print(Text(f'{MODEL_NAME} exists skipping',style=style4))
            continue
            
        console.print(Text(f'{MODEL_NAME}',style=style4))
        if not Path(MODEL_NAME).exists(): GO_ON = False

        X     = None
        X0    = GET_X_FROM_NAME(MODEL_NAME, IMAGE=True)  # Loads or generates the exact input tensor required by the current model.
        if len(X0) < NUM_ROWS:
            msg1 = f'ValueError: insufficient X rows: X={len(X0)} NUM_ROWS={NUM_ROWS}'
            console.print(Text(msg1,style=style1))
            sys.exit()

        X = np.ascontiguousarray(X0[-NUM_ROWS:], dtype=np.float32)  # Aligns the model input tensor with the latest experiment window.
        if X0.dtype == np.uint8: X *= np.float32(1.0 / 255.0)
        del X0
        ##################################################################################
        if(False):
            import E_MODEL_HYP
            import E_MODEL_HYP_KER
            if MODE in {'XGB', 'CAT', 'LGB',  'RFT', 'ADA', 'DTR','cDTR'}:
                #HYP = 'XGB'
                E_MODEL_HYP.HYPER(X_DATA=X, Y_DATA=y, trn_idx=trn_idx, val_idx=val_idx, MODE=MODE, W_DATA=None, verbose=True)
                #for HYP in ['XGB', 'CAT', 'LGB', 'RF', 'ADA', 'DTR']:
                #   E_MODEL_HYP.HYPER(X, y, trn_idx, val_idx, HYP, W_DATA=[], verbose=True)
            
            elif MODE in {'DEEP', 'CNN'}:
                E_MODEL_HYP_KER.HYPER_KER(X_DATA=X, Y_DATA=y, trn_idx=trn_idx, val_idx=val_idx, MODEL_NAME=MODEL_NAME, W_DATA=None, R_DATA=None, mem_threshold_gb=34.0, verbose=True)

            else:
                print(f'HYPER skipped. MODE={MODE} is not supported here.')

            sys.exit()

        base_path, MODE, USE, TIP, NORM, SUBTYPE, ext = E_MODEL_AUX.parse_model_name(MODEL_NAME)  # Recovers the current model family and preprocessing configuration.
        SHUFFLE = MODE not in ('GRU', 'LSTM')
            
        if   MODE == 'LVQ' : E_MODEL.TRAIN_LVQ (MODEL_NAME,X,y,trn_idx,val_idx, verbose=False)
        elif MODE == 'RBF' : E_MODEL.TRAIN_RBF (MODEL_NAME,X,y,trn_idx,val_idx, verbose=False)
        elif MODE == 'XGB' : E_MODEL.TRAIN_XGB (MODEL_NAME,X,y,trn_idx,val_idx, W_DATA=W_DATA, CONTINUE=GO_ON, verbose=False)
        elif MODE == 'CAT' : E_MODEL.TRAIN_CAT (MODEL_NAME,X,y,trn_idx,val_idx, W_DATA=W_DATA, CONTINUE=GO_ON, verbose=False)
        elif MODE == 'LGB' : E_MODEL.TRAIN_LGB (MODEL_NAME,X,y,trn_idx,val_idx, W_DATA=W_DATA, CONTINUE=GO_ON, verbose=False)
        elif MODE == 'RFT' : E_MODEL.TRAIN_RFT (MODEL_NAME,X,y,trn_idx,val_idx, W_DATA=W_DATA, CONTINUE=GO_ON, verbose=False)
        elif MODE == 'ADA' : E_MODEL.TRAIN_ADA (MODEL_NAME,X,y,trn_idx,val_idx, W_DATA=W_DATA, verbose=False)
        elif MODE == 'DTR' : E_MODEL.TRAIN_DTR (MODEL_NAME,X,y,trn_idx,val_idx, W_DATA=W_DATA, verbose=False)
        elif MODE == 'cDTR': E_MODEL.TRAIN_CDTR(MODEL_NAME,X,y,trn_idx,val_idx, ASSET, verbose=False)
        else               : E_MODEL.TRAIN_KER (MODEL_NAME,X,y,trn_idx,val_idx, W_DATA=W_DATA, R_DATA=R_DATA, epochs=epochs,
                    nBATCH=nBATCH, SHUFFLE=SHUFFLE, CONTINUE=GO_ON, mem_threshold_gb=25.0)
        del X
        gc.collect()
        if "tensorflow" in sys.modules:
            import tensorflow as tf
            tf.keras.backend.clear_session(free_memory=True)
##################################################################################
# CREATE *_PROB.csv files for each trained model in the MODE directory
def WRITE_PROB(_y, NUM_ROWS, trn_idx):  # Generates and stores probability predictions for every trained model file.
    import E_CONSTANTS as C
    C.ensure_dirs()
    import E_BENCH
    import gc
    import numpy    as np
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    
    console = Console()
    msg0    = '\nfrom WRITE_PROB function in E_MASTER_AUX.py:'
    console.print(Text(msg0,style=style3))

    y = _y.copy() * 2 - 1
    for MODEL_NAME in sorted(C.mode_path.glob('*')):
        if MODEL_NAME.name.startswith('.'): continue
        if not MODEL_NAME.is_file(): continue
        if MODEL_NAME.suffix == '.npz': continue
        if MODEL_NAME.name.endswith('.weights.h5'): continue
        if MODEL_NAME.name.endswith('_LAST.keras'): continue
            
        PROB_NAME = C.prob_path / f'{MODEL_NAME.stem}_PROB.csv'  # Derives the canonical probability filename from the trained model name.
        if Path(PROB_NAME).exists():
            console.print(Text(f'{PROB_NAME} exists skipping',style=style4))
            continue
        else:
            console.print(Text(f'{MODEL_NAME}',style=style4))
            
        X = GET_X_FROM_NAME(MODEL_NAME, IMAGE=False)
        X = X[-NUM_ROWS:,]
        
        if X.dtype != np.float32: X = np.asarray(X, dtype=np.float32) / np.float32(255.0)
        if len(X) < NUM_ROWS or len(X) != len(y):
            msg1 = f'Check file lengths  X:{len(X)}, y:{len(y)} NUM_ROWS:{NUM_ROWS}'
            console.print(Text(msg1,style=style1))
            sys.exit()
            
        probs  = E_BENCH.GET_PROB(MODEL_NAME, PROB_NAME,X,y,trn_idx,batch_size=512)  # Loads the trained model and computes calibrated probability outputs.
        del X
        gc.collect()

##################################################################################
def iter_PROB_files(prob_paths):  # Yields probability files from one or more probability directories in deterministic name order.
    from pathlib import Path
    PROB_NAMES = []
    for prob_path in prob_paths:
        prob_path = Path(prob_path)
        PROB_NAMES.extend(prob_path.glob('*_PROB.csv'))
    for PROB_NAME in sorted(PROB_NAMES, key=lambda p: p.name):
        yield PROB_NAME
##################################################################################
# CREATE *_PRED.csv files for each probability file in the PROB directories
def WRITE_PRED(_y, NUM_ROWS, trn_idx, val_idx, ASSET):  # Converts probability outputs into discrete trading predictions using CLASSIFIER_TEST.
    import E_CONSTANTS as C
    C.ensure_dirs()
    import CLASSIFIER_TEST
    import gc
    import numpy    as np
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    
    console = Console()
    msg0    = '\nfrom WRITE_PRED function in E_MASTER_AUX.py:'
    console.print(Text(msg0,style=style3))
    
    y     = _y.copy() * 2 - 1
    
    PATHS = [C.prob_path, C.out_OPT_path,]
    NAMES = list(iter_PROB_files(PATHS))
    
    for PROB_NAME in NAMES:

        if PROB_NAME.name.startswith('.'): continue
        if not PROB_NAME.is_file(): continue
        if PROB_NAME.suffix != '.csv': continue
        
        PRED_NAME = C.pred_path / PROB_NAME.name.replace('_PROB.csv', '_PRED.csv')
        if Path(PRED_NAME).exists():
            console.print(Text(f'{PRED_NAME} exists skipping',style=style4))
            continue
        else:
            console.print(Text(f'{PROB_NAME}',style=style4))
#       WRITE MODEL_NAME_PRED.csv  (FILTERING WITH EXPERT using prob)
        probs = np.loadtxt(PROB_NAME, dtype=np.float32)
        CLASSIFIER_TEST.TEST_ALL(C.data_path, PRED_NAME, ASSET, y, trn_idx, val_idx, probs)  # Applies thresholding, trading filters, and prediction-file generation.
##################################################################################
# PERFORMANCE EVALUATION for classification and trading metrics
def WRITE_PERF(_y, trn_idx, val_idx, tst_idx, ASSET, NAMES, LAB ):  # Computes classification and trading metrics for each probability file across all data splits.
    import E_CONSTANTS as C
    C.ensure_dirs()
    import E_PERF
    import E_FILE
    import E_NUMBA_NORM
    import CLASSIFIER_TEST
    import numpy    as np
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    
    console = Console()
    msg0    = '\nfrom WRITE_PERF function in E_MASTER_AUX.py:'
    console.print(Text(msg0,style=style3))
    
    PAR = E_PERF.get_par(interval = C.interval)
    y   = _y.copy() * 2 - 1

    cFILE_NAME_trn  = C.metr_path / f'Cmetric_trn{LAB}.csv'
    cFILE_NAME_tst  = C.metr_path / f'Cmetric_tst{LAB}.csv'
    cFILE_NAME_val  = C.metr_path / f'Cmetric_val{LAB}.csv'
    cFILE_NAME_all  = C.metr_path / f'Cmetric{LAB}.csv'
    tFILE_NAME_trn  = C.metr_path / f'Tmetric_trn{LAB}.csv'
    tFILE_NAME_tst  = C.metr_path / f'Tmetric_tst{LAB}.csv'
    tFILE_NAME_val  = C.metr_path / f'Tmetric_val{LAB}.csv'
    tFILE_NAME_all  = C.metr_path / f'Tmetric{LAB}.csv'
    files_to_delete = [cFILE_NAME_trn, cFILE_NAME_tst, cFILE_NAME_val, cFILE_NAME_all,
                       tFILE_NAME_trn, tFILE_NAME_tst, tFILE_NAME_val, tFILE_NAME_all,]

    for file_name in files_to_delete:
        Path(file_name).unlink(missing_ok=True)
    
    for PROB_NAME in NAMES:

        if PROB_NAME.suffix != '.csv'    : continue
        if PROB_NAME.name.startswith('.'): continue
        if not PROB_NAME.is_file(): continue
        
        PRED_NAME = C.pred_path / PROB_NAME.name.replace('_PROB.csv', '_PRED.csv')
        probs     = np.loadtxt(PROB_NAME, dtype=np.float32)
        console.print(Text(f'{PROB_NAME}  {len(probs)} samples',style=style4))

        below = probs[probs < 0.5]
        above = probs[probs > 0.5]
        mean_below = 0.5-0.5*(0.5-below.mean()) if len(below) > 0 else 0.5
        mean_above = 0.5-0.5*(0.5-above.mean()) if len(above) > 0 else 0.5
        mean_below = 0.4
        mean_above = 0.6
        print(f'mean_below:{mean_below} mean_above:{mean_above}')
        PREDICT = (probs >= 0.5).astype(np.int8)*2-1  # Maps probabilities to binary long/short positions using the 0.5 decision threshold.
#        PREDICT = np.where(probs < 0.40, -1, np.where(probs > 0.60,  1, 0))
#        PREDICT = E_NUMBA_NORM.hysteresis(np.asarray(probs), lo=mean_below, hi=mean_above, init=(probs[0] >= 0.5).astype(np.int8))*2-1
#       _, _, RAW, TRUE, PREDICT, n_pred = EVO_FUNC.read_pred_csv(Path(PRED_NAME))

#       STOP_LOSS & TAKE_PROFIT FILTER
#        PREDICT = CLASSIFIER_TEST.APPLY_SL_TP(ASSET, PREDICT, sl1=0.01, tp1=0.03, tp2=0.005,CNT_S=5, CNT_T=5)
        name = PROB_NAME.stem.removesuffix('_PROB')
        C1 = E_PERF.print_metric(f'{name}_TRAIN', y[trn_idx], PREDICT[trn_idx], probs[trn_idx], verbose=0)  # Computes training-set classification metrics.
        C2 = E_PERF.print_metric(f'{name}_VALID', y[val_idx], PREDICT[val_idx], probs[val_idx], verbose=0)  # Computes validation-set classification metrics.
        C3 = E_PERF.print_metric(f'{name}_TEST' , y[tst_idx], PREDICT[tst_idx], probs[tst_idx], verbose=0)  # Computes held-out test-set classification metrics.

        C1['model'] = f'{name}_TRN'
        C2['model'] = f'{name}_VAL'
        C3['model'] = f'{name}_TST'

        T1 = E_PERF.trade_performance_calculations(ASSET.iloc[trn_idx], PREDICT[trn_idx], PAR, DRAW=False, title=f'{name} TRN', verbose=0)  # Computes training-set trading performance.
        T2 = E_PERF.trade_performance_calculations(ASSET.iloc[val_idx], PREDICT[val_idx], PAR, DRAW=False, title=f'{name} VAL', verbose=0)  # Computes validation-set trading performance.
        T3 = E_PERF.trade_performance_calculations(ASSET.iloc[tst_idx], PREDICT[tst_idx], PAR, DRAW=False, title=f'{name} TST', verbose=0)  # Computes out-of-sample test trading performance.
        T1 = {'model': f'{name}_TRN'} | T1
        T2 = {'model': f'{name}_VAL'} | T2
        T3 = {'model': f'{name}_TST'} | T3

        E_FILE.write_metrics_csv(cFILE_NAME_all, C1)
        E_FILE.write_metrics_csv(cFILE_NAME_all, C2)
        E_FILE.write_metrics_csv(cFILE_NAME_all, C3)
        E_FILE.write_metrics_csv(tFILE_NAME_all, T1)
        E_FILE.write_metrics_csv(tFILE_NAME_all, T2)
        E_FILE.write_metrics_csv(tFILE_NAME_all, T3)
        
        E_FILE.write_metrics_csv(cFILE_NAME_trn, C1)
        E_FILE.write_metrics_csv(cFILE_NAME_val, C2)
        E_FILE.write_metrics_csv(cFILE_NAME_tst, C3)
        E_FILE.write_metrics_csv(tFILE_NAME_trn, T1)
        E_FILE.write_metrics_csv(tFILE_NAME_val, T2)
        E_FILE.write_metrics_csv(tFILE_NAME_tst, T3)
    
##################################################################################
def WRITE_PERF_old(_y, trn_idx, val_idx, tst_idx, ASSET):
    import E_CONSTANTS as C
    C.ensure_dirs()
    import E_PERF
    import E_FILE
    import E_NUMBA_NORM
    import numpy    as np
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    
    console = Console()
    msg0    = '\nfrom WRITE_PERF function in E_MASTER_AUX.py:'
    console.print(Text(msg0,style=style3))
    
    PAR = E_PERF.get_par(interval = C.interval)
    y   = _y.copy() * 2 - 1
    
    cFILE_NAME_trn_PROB = C.metr_path / f'Cmetric_trn_PROB.csv'
    cFILE_NAME_val_PROB = C.metr_path / f'Cmetric_val_PROB.csv'
    cFILE_NAME_tst_PROB = C.metr_path / f'Cmetric_tst_PROB.csv'
    cFILE_NAME_all_PROB = C.metr_path / f'Cmetric_PROB.csv'

    tFILE_NAME_trn_PROB = C.metr_path / f'Tmetric_trn_PROB.csv'
    tFILE_NAME_val_PROB = C.metr_path / f'Tmetric_val_PROB.csv'
    tFILE_NAME_tst_PROB = C.metr_path / f'Tmetric_tst_PROB.csv'
    tFILE_NAME_all_PROB = C.metr_path / f'Tmetric_PROB.csv'

    cFILE_NAME_trn_OPT = C.metr_path / f'Cmetric_trn_OPT.csv'
    cFILE_NAME_val_OPT = C.metr_path / f'Cmetric_val_OPT.csv'
    cFILE_NAME_tst_OPT = C.metr_path / f'Cmetric_tst_OPT.csv'
    cFILE_NAME_all_OPT = C.metr_path / f'Cmetric_OPT.csv'

    tFILE_NAME_trn_OPT = C.metr_path / f'Tmetric_trn_OPT.csv'
    tFILE_NAME_val_OPT = C.metr_path / f'Tmetric_val_OPT.csv'
    tFILE_NAME_tst_OPT = C.metr_path / f'Tmetric_tst_OPT.csv'
    tFILE_NAME_all_OPT = C.metr_path / f'Tmetric_OPT.csv'
    
    cFILE_NAME_trn  = C.metr_path / f'Cmetric_trn.csv'
    cFILE_NAME_tst  = C.metr_path / f'Cmetric_tst.csv'
    cFILE_NAME_val  = C.metr_path / f'Cmetric_val.csv'
    cFILE_NAME_all  = C.metr_path / f'Cmetric.csv'
    tFILE_NAME_trn  = C.metr_path / f'Tmetric_trn.csv'
    tFILE_NAME_tst  = C.metr_path / f'Tmetric_tst.csv'
    tFILE_NAME_val  = C.metr_path / f'Tmetric_val.csv'
    tFILE_NAME_all  = C.metr_path / f'Tmetric.csv'


    files_to_delete = [
        cFILE_NAME_trn, cFILE_NAME_tst, cFILE_NAME_val, cFILE_NAME_all,
        tFILE_NAME_trn, tFILE_NAME_tst, tFILE_NAME_val, tFILE_NAME_all,

        cFILE_NAME_trn_PROB, cFILE_NAME_val_PROB, cFILE_NAME_tst_PROB, cFILE_NAME_all_PROB,
        tFILE_NAME_trn_PROB, tFILE_NAME_val_PROB, tFILE_NAME_tst_PROB, tFILE_NAME_all_PROB,

        cFILE_NAME_trn_OPT, cFILE_NAME_val_OPT, cFILE_NAME_tst_OPT, cFILE_NAME_all_OPT,
        tFILE_NAME_trn_OPT, tFILE_NAME_val_OPT, tFILE_NAME_tst_OPT, tFILE_NAME_all_OPT,
    ]

    for file_name in files_to_delete:
        Path(file_name).unlink(missing_ok=True)
    
    PATHS = [C.prob_path, C.out_OPT_path,]
    NAMES = list(iter_PROB_files(PATHS))
    
    for PROB_NAME in NAMES:

        if PROB_NAME.name.startswith('.'): continue
        if not PROB_NAME.is_file(): continue
        if PROB_NAME.suffix != '.csv': continue
        
        PRED_NAME = C.pred_path / PROB_NAME.name.replace('_PROB.csv', '_PRED.csv')
        probs     = np.loadtxt(PROB_NAME, dtype=np.float32)
        console.print(Text(f'{PROB_NAME}  {len(probs)} samples',style=style4))

        below = probs[probs < 0.5]
        above = probs[probs > 0.5]
        mean_below = below.mean() if len(below) > 0 else 0.5
        mean_above = above.mean() if len(above) > 0 else 0.5
        
    #   PREDICT = (probs >= 0.5).astype(np.int8)*2-1
    #   PREDICT = np.where(probs < 0.40, -1, np.where(probs > 0.60,  1, 0))
        PREDICT = E_NUMBA_NORM.hysteresis(np.asarray(probs), lo=mean_below, hi=mean_above, init=(probs[0] >= 0.5).astype(np.int8))*2-1
    #    _, _, RAW, TRUE, PREDICT, n_pred = EVO_FUNC.read_pred_csv(Path(PRED_NAME))

    #   STOP_LOSS & TAKE_PROFIT FILTER
    #   PREDICT = CLASSIFIER_TEST.APPLY_SL_TP(ASSET, PREDICT, sl1=0.01, tp1=0.03, tp2=0.005,CNT_S=5, CNT_T=5)
        name = PROB_NAME.stem.removesuffix('_PROB')
        C1 = E_PERF.print_metric(f'{name}_TRAIN', y[trn_idx], PREDICT[trn_idx], probs[trn_idx], verbose=0)  # Computes training-set classification metrics.
        C2 = E_PERF.print_metric(f'{name}_VALID', y[val_idx], PREDICT[val_idx], probs[val_idx], verbose=0)  # Computes validation-set classification metrics.
        C3 = E_PERF.print_metric(f'{name}_TEST' , y[tst_idx], PREDICT[tst_idx], probs[tst_idx], verbose=0)  # Computes held-out test-set classification metrics.

        C1['model'] = f'{name}_TRN'
        C2['model'] = f'{name}_VAL'
        C3['model'] = f'{name}_TST'

        T1 = E_PERF.trade_performance_calculations(ASSET.iloc[trn_idx], PREDICT[trn_idx], PAR, DRAW=False, title=f'{name} TRN', verbose=0)  # Computes training-set trading performance.
        T2 = E_PERF.trade_performance_calculations(ASSET.iloc[val_idx], PREDICT[val_idx], PAR, DRAW=False, title=f'{name} VAL', verbose=0)  # Computes validation-set trading performance.
        T3 = E_PERF.trade_performance_calculations(ASSET.iloc[tst_idx], PREDICT[tst_idx], PAR, DRAW=False, title=f'{name} TST', verbose=0)  # Computes out-of-sample test trading performance.
        T1 = {'model': f'{name}_TRN'} | T1
        T2 = {'model': f'{name}_VAL'} | T2
        T3 = {'model': f'{name}_TST'} | T3

        E_FILE.write_metrics_csv(cFILE_NAME_all, C1)
        E_FILE.write_metrics_csv(cFILE_NAME_all, C2)
        E_FILE.write_metrics_csv(cFILE_NAME_all, C3)
        E_FILE.write_metrics_csv(tFILE_NAME_all, T1)
        E_FILE.write_metrics_csv(tFILE_NAME_all, T2)
        E_FILE.write_metrics_csv(tFILE_NAME_all, T3)
        
        E_FILE.write_metrics_csv(cFILE_NAME_trn, C1)
        E_FILE.write_metrics_csv(cFILE_NAME_val, C2)
        E_FILE.write_metrics_csv(cFILE_NAME_tst, C3)
        E_FILE.write_metrics_csv(tFILE_NAME_trn, T1)
        E_FILE.write_metrics_csv(tFILE_NAME_val, T2)
        E_FILE.write_metrics_csv(tFILE_NAME_tst, T3)
        
        P         = PROB_NAME.resolve()
        prob_path = C.prob_path.resolve()
        opt_path  = C.out_OPT_path.resolve()

        if   prob_path in P.parents: SRC = 'PROB'
        elif opt_path  in P.parents: SRC = 'OPT'
        else:                        SRC = 'UNK'
        
        if SRC == 'PROB':
            E_FILE.write_metrics_csv(cFILE_NAME_all_PROB, C1)
            E_FILE.write_metrics_csv(cFILE_NAME_all_PROB, C2)
            E_FILE.write_metrics_csv(cFILE_NAME_all_PROB, C3)
            E_FILE.write_metrics_csv(tFILE_NAME_all_PROB, T1)
            E_FILE.write_metrics_csv(tFILE_NAME_all_PROB, T2)
            E_FILE.write_metrics_csv(tFILE_NAME_all_PROB, T3)

            E_FILE.write_metrics_csv(cFILE_NAME_trn_PROB, C1)
            E_FILE.write_metrics_csv(cFILE_NAME_val_PROB, C2)
            E_FILE.write_metrics_csv(cFILE_NAME_tst_PROB, C3)
            E_FILE.write_metrics_csv(tFILE_NAME_trn_PROB, T1)
            E_FILE.write_metrics_csv(tFILE_NAME_val_PROB, T2)
            E_FILE.write_metrics_csv(tFILE_NAME_tst_PROB, T3)

        elif SRC == 'OPT':
            E_FILE.write_metrics_csv(cFILE_NAME_all_OPT, C1)
            E_FILE.write_metrics_csv(cFILE_NAME_all_OPT, C2)
            E_FILE.write_metrics_csv(cFILE_NAME_all_OPT, C3)
            E_FILE.write_metrics_csv(tFILE_NAME_all_OPT, T1)
            E_FILE.write_metrics_csv(tFILE_NAME_all_OPT, T2)
            E_FILE.write_metrics_csv(tFILE_NAME_all_OPT, T3)

            E_FILE.write_metrics_csv(cFILE_NAME_trn_OPT, C1)
            E_FILE.write_metrics_csv(cFILE_NAME_val_OPT, C2)
            E_FILE.write_metrics_csv(cFILE_NAME_tst_OPT, C3)
            E_FILE.write_metrics_csv(tFILE_NAME_trn_OPT, T1)
            E_FILE.write_metrics_csv(tFILE_NAME_val_OPT, T2)
            E_FILE.write_metrics_csv(tFILE_NAME_tst_OPT, T3)

        else:
            raise ValueError(f'Unknown probability source folder: {PROB_NAME}')
##################################################################################
def WRITE_AGG(_y, trn_idx):  # Combines model probability files using multiple ensemble aggregation rules.
    import E_CONSTANTS as C
    C.ensure_dirs()
    import E_BENCH
    import numpy as np
    from pathlib import Path
    from rich.console import Console
    from rich.text    import Text

    console = Console()
    msg0    = '\nfrom WRITE_AGG function in E_MASTER_AUX.py:'
    console.print(Text(msg0, style=style3))

    prob_list   = []
    prob_names  = []
    model_names = []

    y = _y.copy() * 2 - 1

    for PROB_NAME in sorted(C.prob_path.glob('*_PROB.csv')):
        probs = np.loadtxt(PROB_NAME, dtype=np.float32)
        if probs.ndim != 1: raise ValueError(f'{PROB_NAME} is not a 1D probability file')
        prob_list.append(probs)  # Collects one aligned probability vector per trained model.
        prob_names.append(PROB_NAME.name)
        model_name = f"{PROB_NAME.stem.removesuffix('_PROB')}_TRN"
        model_names.append(model_name)
        console.print(Text(f'{PROB_NAME}  {len(probs)} samples', style=style4))

    if len(prob_list) == 0:
        raise FileNotFoundError(f'No *_PROB.csv files found in {C.prob_path}')
    lengths = [len(p) for p in prob_list]

    if len(set(lengths)) != 1:
        for name, length in zip(prob_names, lengths): console.print(f'{name}: {length} samples')
        raise ValueError('All *_PROB.csv files must have the same number of samples')

    cFILE_NAME_trn_PROB = C.metr_path / f'Cmetric_trn_PROB.csv'
    tFILE_NAME_trn_PROB = C.metr_path / f'Tmetric_trn_PROB.csv'
    W = GET_MODEL_WEIGHTS(cFILE_NAME_trn_PROB, tFILE_NAME_trn_PROB, 'mcc', 'Ann_Return',)

    w_model_names = [row[0] for row in W]

    if len(w_model_names) != len(model_names):
        raise ValueError(f'Weight/model count mismatch: '
                         f'{len(w_model_names)} weights vs {len(model_names)} probability files')

    if w_model_names != model_names:
        console.print(Text('\nProbability model names:', style=style4))
        for name in model_names: console.print(name)
        console.print(Text('\nWeight model names:', style=style4))
        for name in w_model_names: console.print(name)
        raise ValueError('Probability file order and weight file model order do not match')

    cWeight = np.asarray([row[2] for row in W], dtype=np.float32)
    tWeight = np.asarray([row[4] for row in W], dtype=np.float32)
    weights = {'cWeight': cWeight, 'tWeight': tWeight,}
    data    = np.column_stack(prob_list).astype(np.float32)  # Forms the sample-by-model probability matrix used by all aggregation methods.

    console.print(Text(f'\nAggregating {data.shape[1]} probability files, {data.shape[0]} samples', style=style4))
    AGG_RAW = E_BENCH.AGGREGATE(data, weights=weights)  # Computes raw ensemble probabilities using the registered aggregation strategies.

    transform = 'shift'
    clip_prob = True

    for agg_name, probs in AGG_RAW.items():
        out_file = C.out_RAW_path / f'Z_{agg_name}_PROB.csv'
        np.savetxt(out_file, probs, fmt='%.8f')

    for agg_name, probs in AGG_RAW.items():
        out_file = C.out_OPT_path / f'Z_{agg_name}_OPT_PROB.csv'

        if Path(out_file).exists():
            console.print(Text(f'{out_file} exists skipping', style=style4))
            continue
        else:
            console.print(Text(f'{out_file}', style=style4))

        probs = np.asarray(probs, dtype=np.float32).copy()
        T1    = E_BENCH.get_best_threshold('TRN', y[trn_idx], probs[trn_idx],)
        thr_mcc, thr_acc, thr_bal, thr_prec, thr_rec, thr_f1, thr_auc, thr_scr = T1
        if   transform == 'shift': probs = probs - (thr_scr - 0.5)
        elif transform == 'scale': probs = probs * (thr_scr / 0.5)
        else: raise ValueError(f'Unknown transform: {transform}')
        if clip_prob: probs = np.clip(probs, 0.0, 1.0)  # Keeps adjusted aggregate outputs inside the valid probability interval.
        np.savetxt(out_file, probs, fmt='%.8f')

    console.print(Text(f'\nSaved aggregated probability files', style=style4))
##################################################################################
'''
Type        Meaning                         Advantage
mean        Arithmetic average              Good default; stable when models are similarly reliable
median      Middle value                    Robust against outlier probability files
MM          Median of random group means    Robust like median, but uses averaged groups
trimmed     Mean after removing tails       Good compromise between mean and median
weighted    Weighted average                Useful if some models are known to be better
attention   Soft weighted average           Placeholder for attention-like fusion
min         Most pessimistic probability    Conservative positive prediction; good when false positives are costly
max         Most optimistic probability     Good when any strong model signal should be preserved
q25         Lower quartile                  Conservative but less extreme than min
q75         Upper quartile                  Optimistic but less extreme than max
logsumexp   Smooth max-like aggregation     Emphasizes high probabilities
softmean    Log of mean exponentials        Smooth version of mean/max tendency
powermean   Generalized mean with p=2       Rewards confident/high probabilities more than mean
gmean       Geometric mean                  Penalizes disagreement; useful when all models should agree
hmean       Harmonic mean                   Strongly penalizes low probabilities
owa         Ordered weighted average        Uses sorted probabilities; flexible optimism/pessimism


Type        Caution
 0 mean        Sensitive to bad/outlier models
 1 median      Can ignore useful extreme confidence
 2 MM          Random unless you fix seed
 3 trimmed     May discard useful extreme models
 4 mean
 5 weighted    Currently = mean because weights are uniform
16 attention   Currently = mean because W = ones_like(X)
 6 min         Can be too pessimistic
 7 max         Can amplify noisy false positives
 8 q25         May under-score positives
 9 q75         May over-score positives
10 logsumexp   Not bounded to [0, 1]; not directly a probability
11 softmean    Less interpretable than mean
12 powermean   Biased upward compared to mean
13 gmean       Fails or becomes unstable near zero
14 hmean       Very conservative; sensitive to zeros
15 owa         current weights emphasize lower values because Xs is ascending


For probability aggregation           : mean  median trimmed q75 powermean owa
For safer, more conservative behavior : hmean median trimmed q25 
For more aggressive positive detection: q75 max powermean logsumexp
'''
##################################################################################
def GET_MODEL_WEIGHTS(cFILE_NAME_trn, tFILE_NAME_trn,
    c_label, t_label, *,
    weight_min=0.5, weight_max=1.5, model_col='model',):

    import numpy as np
    import pandas as pd
    from pathlib import Path

    cFILE_NAME_trn = Path(cFILE_NAME_trn)
    tFILE_NAME_trn = Path(tFILE_NAME_trn)

    if not cFILE_NAME_trn.exists(): raise FileNotFoundError(f'File not found: {cFILE_NAME_trn}')
    if not tFILE_NAME_trn.exists(): raise FileNotFoundError(f'File not found: {tFILE_NAME_trn}')

    C = pd.read_csv(cFILE_NAME_trn)
    T = pd.read_csv(tFILE_NAME_trn)

    if model_col not in C.columns: raise ValueError(f'{model_col!r} column not found in {cFILE_NAME_trn}')
    if model_col not in T.columns: raise ValueError(f'{model_col!r} column not found in {tFILE_NAME_trn}')

    if c_label not in C.columns: raise ValueError(f'{c_label!r} column not found in {cFILE_NAME_trn}')
    if t_label not in T.columns: raise ValueError(f'{t_label!r} column not found in {tFILE_NAME_trn}')

    c_models = C[model_col].astype(str).to_numpy()
    t_models = T[model_col].astype(str).to_numpy()

    if len(c_models) != len(t_models):
        raise ValueError(f'Cmetric and Tmetric have different number of rows: '
                         f'{len(c_models)} vs {len(t_models)}')

    if not np.array_equal(c_models, t_models):
        raise ValueError('Model order differs between Cmetric and Tmetric files. '
                         'Weights would not match probability columns.')

    def _make_weight(x):
        x = np.asarray(x, dtype=np.float64)

        bad = ~np.isfinite(x)
        if bad.any(): raise ValueError('Metric column contains NaN/Inf values')

        mu           = x.mean()  # Centers each metric relative to mean performance across models.
        diff         = x - mu
        max_abs_diff = np.max(np.abs(diff))

        if max_abs_diff <= 0: w = np.ones_like(x, dtype=np.float64)
        else:                 w = 1.0 + diff / max_abs_diff

        w = np.clip(w, weight_min, weight_max)
        w = w / w.mean()  # Normalizes ensemble weights so their average remains approximately one.
        w = np.clip(w, weight_min, weight_max)

        return w

    cMetric = pd.to_numeric(C[c_label], errors='coerce').to_numpy(dtype=np.float64)
    tMetric = pd.to_numeric(T[t_label], errors='coerce').to_numpy(dtype=np.float64)

    cWeight = _make_weight(cMetric)
    tWeight = _make_weight(tMetric)

    OUT = []
    for model, cm, cw, tm, tw in zip(c_models, cMetric, cWeight, tMetric, tWeight):
        OUT.append([
            str(model),
            float(cm),
            float(cw),
            float(tm),
            float(tw),
        ])
    return OUT
##################################################################################
