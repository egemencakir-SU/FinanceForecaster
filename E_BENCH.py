style1  = 'underline bold rgb(255,0,0) on rgb(0,0,255)'
style2  = 'rgb(0,255,0) on rgb(0,0,255)'
style3  = 'underline bold rgb(255,255,0) on rgb(0,0,255)'
##################################################################################
def fcm_centers_and_membership(in_probs, n_clusters=2, m=2.0, error=1e-6, maxiter=5000, seed=0):
    import numpy   as np
    import skfuzzy as fuzz
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom fcm_centers_and_membership in E_BENCH.py function:'
    console.print(Text(msg0,style=style3))
    
    x = np.asarray(in_probs.copy(), dtype=np.float32)[None, :]  # shape (features=1, N) | Converts the probability vector to the one-feature layout expected by fuzzy c-means.
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
        x, c=n_clusters, m=m, error=error, maxiter=maxiter, init=None, seed=seed)  # Fits fuzzy c-means to identify representative probability centers.

    centers = cntr.reshape(-1)  # 1D centers
    order = np.argsort(centers)
    centers = centers[order]  # Sorts cluster centers so the lower and upper probability regimes have a stable order.

    return centers
##################################################################################
def kmeans_centers_and_soft_membership(in_probs, n_clusters=2, seed=0):
    import numpy as np
    from sklearn.cluster import KMeans
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom kmeans_centers_and_soft_membership in E_BENCH.py function:'
    console.print(Text(msg0,style=style3))
    
    x = np.asarray(in_probs.copy(), dtype=np.float32).reshape(-1, 1)  # Reshapes probabilities to one sample per row for KMeans clustering.
    km = KMeans(n_clusters=2, init='random', n_init=50, random_state=0)  # Uses repeated random initializations to reduce sensitivity to a poor KMeans start.
    km.fit(x)
    centers = np.sort(km.cluster_centers_.ravel())  # Orders cluster centers from low-probability to high-probability regime.

    return centers
##################################################################################
def AGGREGATE(data, weights=None):
    import numpy as np
    from scipy import stats
    from rich.console import Console
    from rich.text    import Text

    console = Console()
    msg0    = '\nfrom AGGREGATE in E_BENCH.py function:'
    console.print(Text(msg0, style=style3))

    eps = 1e-7
    X   = np.asarray(data, dtype=np.float32)  # Converts model outputs to a common float32 matrix before aggregation.
    if X.ndim != 2: raise ValueError(f'Expected 2D array, got shape={X.shape}')
    nPROB = X.shape[1]
    if nPROB == 0: raise ValueError('X has zero probability columns')

    bad = ~np.isfinite(X)
    if bad.any():
        print(f'WARNING: X contains {bad.sum()} NaN/Inf values; replacing with 0.5')
        X = X.copy()
        X[bad] = 0.5  # Replaces invalid probability values with the neutral probability 0.5.

    X     = np.clip(X, 0.0, 1.0).astype(np.float32)  # Constrains all probabilities to the valid [0, 1] interval.
    X_pos = np.clip(X, eps, 1.0 - eps).astype(np.float64)  # Keeps strictly positive values for logarithmic and harmonic aggregation methods.
    Xs    = np.sort(X, axis=1)

    if not np.isfinite(Xs).all(): raise ValueError('Xs contains NaN/Inf after cleaning')

    p     = 2.0
    w_owa = np.linspace(1.0, 0.1, nPROB, dtype=np.float64)
    w_owa = w_owa / w_owa.sum()  # Normalizes OWA coefficients so their total contribution equals one.

    cWeight = None
    tWeight = None

    if weights is not None:
        if not isinstance(weights, dict): raise TypeError('weights must be None or dict')

        if 'cWeight' in weights:
            cWeight = np.asarray(weights['cWeight'], dtype=np.float64)
            if cWeight.ndim != 1    : raise ValueError(f'cWeight must be 1D, got shape={cWeight.shape}')
            if cWeight.size != nPROB: raise ValueError(f'cWeight size={cWeight.size}, expected nPROB={nPROB}')
            if not np.isfinite(cWeight).all(): raise ValueError('cWeight contains NaN/Inf values')
            if cWeight.sum() <= 0   : raise ValueError('cWeight sum must be positive')

        if 'tWeight' in weights:
            tWeight = np.asarray(weights['tWeight'], dtype=np.float64)
            if tWeight.ndim != 1    : raise ValueError(f'tWeight must be 1D, got shape={tWeight.shape}')
            if tWeight.size != nPROB: raise ValueError(f'tWeight size={tWeight.size}, expected nPROB={nPROB}')
            if not np.isfinite(tWeight).all(): raise ValueError('tWeight contains NaN/Inf values')
            if tWeight.sum() <= 0   : raise ValueError('tWeight sum must be positive')

    def normalize_weight(w, name):
        w = np.asarray(w, dtype=np.float64)

        if w.ndim != 1    : raise ValueError(f'{name} must be 1D, got shape={w.shape}')
        if w.size != nPROB: raise ValueError(f'{name} size={w.size}, expected nPROB={nPROB}')
        if not np.isfinite(w).all(): raise ValueError(f'{name} contains NaN/Inf values')
        if w.sum() <= 0   : raise ValueError(f'{name} sum must be positive')

        return w / w.sum()  # Normalizes attention weights before applying them across model probabilities.

    def median_of_means_rowwise(X, k=5):
        n = X.shape[1]
        k = min(k, n)
        if k <= 0: k = 1
        idx    = np.random.permutation(n)  # Randomizes model-column assignment before forming median-of-means groups.
        groups = np.array_split(idx, k)
        means  = np.stack([X[:, g].mean(axis=1) for g in groups], axis=1)
        return np.median(means, axis=1)

    AGG = {}

    AGG['MM']        = median_of_means_rowwise(X, k=nPROB // 10)  # Computes the median-of-means ensemble, which is more robust to extreme model outputs.
    AGG['min']       = X.min(axis=1)
    AGG['max']       = X.max(axis=1)
    AGG['mean']      = X.mean(axis=1)
    AGG['median']    = np.median(X, axis=1)
    AGG['trimmed']   = stats.trim_mean(X, 0.2, axis=1)  # Computes a 20 percent trimmed mean to reduce the effect of extreme probabilities.
    AGG['q25']       = np.percentile(X, 25, axis=1)
    AGG['q75']       = np.percentile(X, 75, axis=1)
    AGG['powermean'] = np.power((X_pos ** p).mean(axis=1), 1.0 / p)
    AGG['gmean']     = np.exp(np.mean(np.log(X_pos), axis=1))
    AGG['hmean']     = nPROB / np.sum(1.0 / X_pos, axis=1)
    AGG['owa']       = (Xs * w_owa).sum(axis=1)  # Applies ordered weighted averaging to sorted model probabilities.

    if cWeight is not None:
        att_C = normalize_weight(cWeight, 'attention_C')
        AGG['attention_C'] = np.average(X, axis=1, weights=att_C)  # Computes classification-metric-weighted probability aggregation when supplied.

    if tWeight is not None:
        att_T = normalize_weight(tWeight, 'attention_T')
        AGG['attention_T'] = np.average(X, axis=1, weights=att_T)  # Computes trading-metric-weighted probability aggregation when supplied.

    if cWeight is not None and tWeight is not None:
        att_CT = cWeight * tWeight
        att_CT = normalize_weight(att_CT, 'attention_CT')
        AGG['attention_CT'] = np.average(X, axis=1, weights=att_CT)  # Combines classification and trading weights multiplicatively for joint attention.

    for k, v in AGG.items():
        v   = np.asarray(v, dtype=np.float32)
        bad = ~np.isfinite(v)
        if bad.any():
            print(f'WARNING: AGG[{k}] has {bad.sum()} NaN/Inf values; replacing with 0.5')
            v = np.nan_to_num(v, nan=0.5, posinf=1.0, neginf=0.0)

        AGG[k] = np.clip(v, 0.0, 1.0).astype(np.float32)  # Sanitizes every aggregate and guarantees a valid probability range.

    return AGG
##################################################################################
##################################################################################
def GET_PROB(MODEL_NAME, PROB_path,allX, allY=[], trn_idx=[], batch_size=256):
    import E_MODEL_AUX
    import E_PERF
    import sys
    import os
    import gc
    import numpy as np
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom GET_PROB in E_BENCH.py function:'
    console.print(Text(msg0,style=style3))

    if not Path(MODEL_NAME).exists():  # Stops inference early when the requested trained model file is unavailable.
        msg = f'\t FileNotFoundError: {MODEL_NAME} not exists'
        console.print(Text(msg,style=style1))
        sys.exit()
      
    if len(allX) != len(allY):
        msg1 = f'Check file lengths  X:{len(allX)}, y:{len(allY)} X and Y size mismatch'
        console.print(Text(msg1,style=style1))
        sys.exit()

    if (trn_idx is None or len(trn_idx) < 1 or
        allY    is None or len(allY) < 1):
        msg = f'\t Not enough data for prob calculation'
        console.print(Text(msg,style=style1))
        sys.exit()

    X       = allX
    allY    = np.asarray(allY)
    trn_idx = np.asarray(trn_idx, dtype=int)
    
    if Path(PROB_path).exists():  # Reuses previously generated probability files to avoid unnecessary inference.
        probs = np.loadtxt(PROB_path, delimiter=',',dtype=np.float32)
        msg   = f'\t PROB File {PROB_path} exists'
        console.print(Text(msg,style=style2))
        probs = np.round(probs, 5)
        '''
        T1    = get_best_threshold('TRN',allY[trn_idx],probs[trn_idx])
        thr_mcc, thr_acc, thr_bal, thr_prec, thr_rec, thr_f1, thr_auc, thr_scr = T1

        transform = 'shift'
        if   transform == 'shift': probs = probs - (thr_scr - 0.5)
        elif transform == 'scale': probs = probs * (thr_scr / 0.5)
       
        np.savetxt(PROB_path, probs, delimiter=',', fmt='%5f')
        msg1 = f'\t Original probs have been compansated with best balanced threshold'
        console.print(Text(msg1,style=style2))
        console.print(Text(msg2,style=style2))
        '''
        return probs
        
    
    base_path, MODE, USE, TIP, NORM, SUBTYPE, ext = E_MODEL_AUX.parse_model_name(MODEL_NAME)  # Parses the model filename to recover model family, input representation, and configuration metadata.
    name = f'{MODE}_U{int(USE)}_TIP{int(TIP)}_{NORM}'
    #______________________________________________________
    if ext=='.keras' and MODE == 'RBF':
        import E_RBF
        probs = E_RBF.RBF_PREDICT_FROM_SAVED(MODEL_NAME, X)  # Runs inference through the saved RBF model pipeline.
    #______________________________________________________
    elif ext == '.keras' and MODE != 'RBF':
        import E_MODEL_TF
        import gc
        import numpy as np
        import tensorflow as tf
        tf.config.run_functions_eagerly(False)
        tf.config.optimizer.set_jit(False)

        X     = X.astype(np.float32, copy=False)
        model = tf.keras.models.load_model(MODEL_NAME, compile=False,  # Loads Keras models without recompiling because only inference is required.
            custom_objects={
                'LastTimestep'       : E_MODEL_TF.LastTimestep,
                'Custom>LastTimestep': E_MODEL_TF.LastTimestep,})
        nbatch_size = 32
        num_splits  = 10
        n           = len(X)
        probs       = np.empty((n,), dtype=np.float32)  # Preallocates the full probability vector before split-wise Keras inference.
        print('Model input shape:', model.input_shape)
        print('X shape:', X.shape, 'X dtype:', X.dtype)

        for i in range(num_splits):
            start = i * n // num_splits
            end   = (i + 1) * n // num_splits
            if start >= end: continue
            
            part = X[start:end]
            msg3 = f'\t Predicting part {i+1}/{num_splits}, index: {start}:{end}, size: {len(part)}'
            console.print(Text(msg3, style=style2))
            if part.ndim == 2: part = part[..., None]
            Xprobs = model.predict(part, verbose=1, batch_size=nbatch_size)  # Predicts each Keras data partition with a small inference batch size.
            if Xprobs.ndim == 2: Xprobs = Xprobs[:, 0]
            probs[start:end] = Xprobs.astype(np.float32, copy=False)
            del part, Xprobs
            gc.collect()

        del model
        tf.keras.backend.clear_session()
        gc.collect()
    #______________________________________________________
    elif ext=='.json':
        import xgboost as xgb
        model = xgb.Booster()
        model.load_model(MODEL_NAME)
        if not isinstance(X, xgb.DMatrix): X = xgb.DMatrix(X)
        probs = model.predict(X)  # Generates XGBoost probabilities from the loaded booster.
    #______________________________________________________
    elif ext=='.cbm':
        from catboost import CatBoostClassifier
        from catboost import Pool
        model = CatBoostClassifier()
        model.load_model(MODEL_NAME)
        if not isinstance(X, Pool): X = Pool(data=X)
        probs = model.predict_proba(X)[:, 1]  # Uses the positive-class CatBoost probability as the model output.
    #______________________________________________________
    elif ext == '.lgb':
        def sigmoid(x):
            import numpy as np
            x = np.asarray(x, dtype=np.float32)
            x = np.clip(x, -80.0, 80.0)
            return 1.0 / (1.0 + np.exp(-x))
    
        import lightgbm as lgb
        model     = lgb.Booster(model_file=MODEL_NAME)
        raw       = model.predict(X, num_iteration=model.best_iteration,)
        objective = str(model.params.get('objective','')).lower()
        if objective in {'none', 'custom'}: probs = sigmoid(raw)  # Applies sigmoid only when LightGBM returns raw custom-objective scores.
        else: probs = raw
    #______________________________________________________
    elif ext in {'.rft', '.ada', '.dtr'}:
        import joblib
        model = joblib.load(MODEL_NAME)
        probs = model.predict_proba(X)[:, 1]  # Extracts the positive-class probability from serialized sklearn classifiers.
    #______________________________________________________
    elif ext in {'.cdtr'}:
        import E_TRR
        import E_CONSTANTS as C
        C.ensure_dirs()
        
        dir_DTR   = C.mode_path / 'DTR'
        used_cols = np.loadtxt(MODEL_NAME, dtype=np.int32, delimiter='\t')  # Loads the feature-index specification used by the custom decision-tree ensemble.
        used_cols = np.atleast_2d(used_cols).astype(np.int32)
        nTREE     = used_cols.shape[0]
        preds_TMP = np.empty((X.shape[0], nTREE), dtype=np.float64)

        for i in range(nTREE):
            MODEL_NAME      = dir_DTR   / f'DTR_MODEL_{i}.csv'
            cols_to_use     = np.asarray(used_cols[i], dtype=np.int32).ravel()
            Xi              = np.ascontiguousarray(X[:, cols_to_use], dtype=np.float64)
            TREE            = E_TRR.cDTR_Classifier.load(MODEL_NAME)
            preds_TMP[:, i] = TREE.predict(X=Xi)
            del Xi
            del TREE

        probs = preds_TMP.mean(axis=1)  # Averages predictions from all custom decision trees into one probability score.
    #______________________________________________________
    elif ext=='.LVQ':
        import E_LVQ
        import traceback
        import torch
        PROB_path = PROB_path.with_name(PROB_path.name.removesuffix(f'_{SUBTYPE}_PROB.csv') + f'_PROB.csv')
        
        if Path(PROB_path).exists():
            console.print(Text(f'{PROB_path} exists loading',style=style3))
            probs = np.loadtxt(PROB_path, dtype=np.float32)
            return probs
            
        TYPES     = ['_lvq1', '_lvq21', '_lvq3', '_glvq', '_grlvq', '_gmlvq', '_lgmlvq', '_rslvq']  # Enumerates all supported LVQ variants for ensemble inference.
        DATA      = []
        for lvq_type in TYPES:
  #          base_path, MODE, USE, TIP, NORM, SUBTYPE, ext
            _MODEL_NAME  = base_path / f'{MODE}_U{int(USE)}_TIP{int(TIP)}_{NORM}{lvq_type}.LVQ'
#           _MODEL_NAME = MODEL_NAME.with_name(MODEL_NAME.stem + lvq_type + MODEL_NAME.suffix)
            print(_MODEL_NAME)
            if not Path(_MODEL_NAME).exists(): continue
            
            if PROB_path.name.endswith('_PROB.csv'):
#                _PROB_path = PROB_path.with_name(PROB_path.name.removesuffix('_PROB.csv') + f'{lvq_type}_PROB.csv')
                _PROB_path = PROB_path.with_name(PROB_path.name.removesuffix(f'_{SUBTYPE}_PROB.csv') + f'_PROB.csv')
            else:
                _PROB_path = PROB_path

            model = torch.load(_MODEL_NAME, map_location='cpu', weights_only=False)   # dict restored
            try:
                tau_auto = float(model.get('tau_auto', 1.0))
                raw = E_LVQ.TLVQ_PREDICT(_MODEL_NAME, model, X, tau=tau_auto, mode='lse')  # Generates LVQ class scores using the temperature stored with the trained model.
            except Exception as e:
                print('Error occurred:', e)
                traceback.print_exc()
                raw = None

            print(raw)
            if raw is not None:
#                np.savetxt(_PROB_path, raw[:,1], delimiter=',', fmt='%5f')
                DATA.append(raw[:,1])
        if len(DATA) == 0:
            msg = '\t ValueError: No LVQ probability array was generated'
            console.print(Text(msg, style=style1))
            sys.exit()

        DATA = np.stack(DATA, axis=1)
        AGG = AGGREGATE(DATA)  # Aggregates probability outputs produced by the available LVQ variants.
        probs = AGG['MM']
    #______________________________________________________
    else:
        msg = f'\t ValueError: Unsupported model format'
        console.print(Text(msg,style=style1))
        sys.exit()
    #______________________________________________________
    T1    = get_best_threshold('TRN',allY[trn_idx],probs[trn_idx])  # Optimizes the training-set decision threshold before saving final probabilities.
    thr_mcc, thr_acc, thr_bal, thr_prec, thr_rec, thr_f1, thr_auc, thr_scr = T1

    transform = 'shift'
    if   transform == 'shift': probs = probs - (thr_bal - 0.5)  # Recenters probabilities so the selected balanced-accuracy threshold maps to 0.5.
    elif transform == 'scale': probs = probs * (thr_bal / 0.5)
   
    np.savetxt(PROB_path, probs, delimiter=',', fmt='%5f')  # Persists calibrated probabilities for reuse by later evaluation stages.
    msg1 = f'\t Original probs have been compansated with best scr threshold'
    console.print(Text(msg1,style=style2))
    return probs
##################################################################################
def threshold_OPTIMIZER(in_probs, threshold, Y, idx, base_path  = '../TRN_DATA_15',aLIM1 = 0.0, uLIM1 = 1.0):
    import TRADE_CLASSIC
    import time
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom threshold_OPTIMIZER in E_BENCH.py function:'
    console.print(Text(msg0,style=style3))
    
    aLIM1 = 0.0
    uLIM1 = 1.0

    nDATA       = len(Y)
    best_score  = float('-inf')
    best_aLIM   = 0.0
    best_uLIM   = 1.0
    step        = 0.02
    Athresholds = np.round(np.arange(0.30, 0.50, step),2)
    Uthresholds = np.round(np.arange(0.50, 0.70, step),2)
    CR          = nDATA*0.001;
    raw_pred    = np.zeros(nDATA)
    probs       = in_propbs.copy()
    for i in range(nDATA):
        raw_pred[i]   = float(probs[i])
        if (aLIM1 < raw_pred[i] < uLIM1):
            raw_pred[i] = TRADE_CLASSIC.FILTER(base_path=base_path, idx=i, raw=raw_pred[i], online=False)
 
    for aLIM in Athresholds:
        for uLIM in Uthresholds:
            if aLIM >= uLIM: continue
            LAST  = 1
            TP = TN = FP = FN = score = 0
            for i in idx:
                if   raw_pred[i] < aLIM: pred_label = 0
                elif raw_pred[i] > uLIM: pred_label = 1
                else:                    pred_label = LAST*0+2
                LAST = pred_label
                true_label = int(Y[i][0])>0 if Y.ndim == 2 else int(Y[i])>0
                if   pred_label == 1 and true_label == 1: TP += 1
                elif pred_label == 0 and true_label == 0: TN += 1
                elif pred_label == 1 and true_label == 0: FP += 1
                elif pred_label == 0 and true_label == 1: FN += 1

            if(TP + FP < CR or TN + FN < CR): score = float('-inf')
            else: score = (TP + TN) / (TP + TN + (FP + FN))
            if score == best_score:
                if (best_uLIM - best_aLIM) < (uLIM - aLIM):
                    best_aLIM = aLIM
                    best_uLIM = uLIM
                    msg = '\t aLIM: {aLIM}\tuLIM: {uLIM}\tscore: {score}'
                    console.print(Text(msg,style=style2))
            if score  > best_score:
                best_score = score
                best_aLIM = aLIM
                best_uLIM = uLIM
                msg = '\t aLIM: {aLIM}\tuLIM: {uLIM}\tscore: {score}'
                console.print(Text(msg,style=style2))
            
    return best_aLIM, best_uLIM, best_score
##################################################################################
def get_threshold_TEST(probs, Y, idx):
    import time
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom get_threshold_TEST in E_BENCH.py function:'
    console.print(Text(msg0,style=style3))
    
    t0 = time.perf_counter()
    Y  = np.asarray(Y)
    nDATA = Y.shape[0]

    if Y.ndim == 2: y_true = Y[:, 0].astype(np.int8)
    else: y_true = Y.astype(np.int8)

    raw_pred = np.asarray(probs, dtype=np.float32)
    idx      = np.ascontiguousarray(np.asarray(idx, dtype=np.int32))  # Uses contiguous int32 indices to match the Numba threshold-search kernel efficiently.
    step     = 0.001
    Athresholds = np.round(np.arange(0.20, 0.49, step), 5).astype(np.float32)  # Defines the candidate lower thresholds for the two-threshold decision rule.
    Uthresholds = np.round(np.arange(0.51, 0.80, step), 5).astype(np.float32)  # Defines the candidate upper thresholds for the two-threshold decision rule.

#    Athresholds = np.quantile(probs, np.linspace(0.10, 0.70, 200))
#    Uthresholds = np.quantile(probs, np.linspace(0.30, 0.90, 200))
        
    CR = np.float32(nDATA * 0.001)

    best_a, best_u, best_score, best_acc = _outliner_search(  # Runs the compiled exhaustive lower/upper threshold search.
        np.ascontiguousarray(raw_pred),
        np.ascontiguousarray(y_true),
        idx, Athresholds, Uthresholds, CR)
        
    msg1=f'\t aLIM : {best_a:.3f}  uLIM : {best_u:.3f}  best_score: {best_score:.3f} best_acc: {best_acc:.3f}'
    msg2=f'\t get_best_threshold execution time: {(time.perf_counter() - t0):.3f} sec'
    console.print(Text(msg1,style=style2))
    console.print(Text(msg2,style=style2))
    return best_a, best_u, best_score
##################################################################################
def get_best_threshold(name,_y_true,y_prob):
    import E_PERF
    import sys
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom get_best_threshold in E_BENCH.py function:'
    console.print(Text(msg0,style=style3))
    
    _y_true      = np.asarray(_y_true)
    y_true       = _y_true.copy()
    y_true_round = np.rint(y_true)

    if not np.all(np.isclose(y_true, y_true_round, atol=1e-5)):
        msg = 'y_true should contain integer-like labels only'
        console.print(Text(msg, style=style1))
        sys.exit()

    y_true = y_true_round.astype(int)
    vals   = np.unique(y_true)

    if   np.array_equal(vals, np.array([-1, 1])): y_true = (y_true + 1) // 2  # Maps {-1,+1} labels to the binary {0,1} representation expected by classification metrics.
    elif np.array_equal(vals, np.array([0, 1])): pass
    else:
        msg = 'y_true should contain only {-1, 1} or {0, 1}'
        console.print(Text(msg, style=style1))
        sys.exit()

    y_pred  = (y_prob >= 0.5).astype(int)
    thr_mcc = thr_acc = thr_bal = thr_prec = thr_rec = thr_f1 = thr_auc = thr_scr =  0.5

#   print('Confusion matrix:\n', confusion_matrix(y_true, y_pred))
    M = E_PERF.print_metric(name=f'{name} thr=0.5', y_true=y_true, y_pred=y_pred, y_prob=y_prob, verbose=0)  # Evaluates the unoptimized 0.5 threshold as the baseline reference.
    mcc, acc, bal, prec, rec, f1, auc, scr = (M['mcc'], M['acc'], M['bal'],  M['prec'], M['rec'], M['f1'], M['auc'], M['scr'],)
    mcc0, acc0, bal0, prec0, rec0, f10, auc0, scr0 = mcc, acc, bal, prec, rec, f1, auc, scr

    step       = 0.005
    thresholds = np.round(np.arange(0.2, 0.8, step), 5).astype(np.float32)  # Defines the candidate single-threshold grid used for metric-specific optimization.
#   thresholds = np.quantile(y_prob, np.linspace(0.1, 0.9, 200))
#   thresholds = np.linspace(0.1, 0.9, 81)  # 0.1, 0.11, ..., 0.9

    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        M = E_PERF.print_metric(name=f'{name} thr=0.5', y_true=y_true, y_pred=y_pred, y_prob=y_prob, verbose=0)  # Recomputes classification metrics for each candidate decision threshold.
#        mcc, acc, bal, prec, rec, f1, auc, scr = (M['mcc'], M['acc'], M['bal'],  M['prec'], M['rec'], M['f1'], M['auc'], M['scr'],)

        if M['mcc' ] > mcc  : mcc  , thr_mcc  = M['mcc' ], thr
        if M['acc' ] > acc  : acc  , thr_acc  = M['acc' ], thr
        if M['bal' ] > bal  : bal  , thr_bal  = M['bal' ], thr
        if M['prec'] > prec : prec , thr_prec = M['prec'], thr
        if M['rec' ] > rec  : rec  , thr_rec  = M['rec' ], thr
        if M['f1'  ] > f1   : f1   , thr_f1   = M['f1'  ], thr
        if M['auc' ] > auc  : auc  , thr_auc  = M['auc' ], thr
        if M['scr' ] > scr  : scr  , thr_scr  = M['scr' ], thr  # Tracks the threshold that maximizes the custom composite score.

    msg1 = f'\t {name} Th=0.5\tTh=opt\tTh(optimized)'
    msg2 = f'\t mcc : {mcc0:.2f}\t{mcc:.2f}\t{thr_mcc:.2f}'
    msg3 = f'\t acc : {acc0:.2f}\t{acc:.2f}\t{thr_acc:.2f}'
    msg4 = f'\t bal : {bal0:.2f}\t{bal:.2f}\t{thr_bal:.2f}'
    msg5 = f'\t prec: {prec0:.2f}\t{prec:.2f}\t{thr_prec:.2f}'
    msg6 = f'\t rec : {rec0:.2f}\t{rec:.2f}\t{thr_rec:.2f}'
    msg7 = f'\t f1  : {f10:.2f}\t{f1:.2f}\t{thr_f1:.2f}'
    msg8 = f'\t auc : {auc0:.2f}\t{auc:.2f}\t{thr_auc:.2f}'
    msg9 = f'\t scr : {scr0:.2f}\t{scr:.2f}\t{thr_scr:.2f}'
    console.print(Text(msg1,style= style2))
    console.print(Text(msg2,style= style2))
    console.print(Text(msg3,style= style2))
    console.print(Text(msg4,style= style2))
    console.print(Text(msg5,style= style2))
    console.print(Text(msg6,style= style2))
    console.print(Text(msg7,style= style2))
    console.print(Text(msg8,style= style2))
    console.print(Text(msg9,style= style2))
    
    centers_k = kmeans_centers_and_soft_membership(y_prob, n_clusters=2)  # Reports KMeans probability-regime centers as an additional distribution diagnostic.
    centers_f= fcm_centers_and_membership(y_prob, n_clusters=2)  # Reports fuzzy-c-means probability-regime centers as an additional distribution diagnostic.
    
    msg10= f'\t centers (KMeans): {centers_k[0]:.4f} {centers_k[1]:.4f}'
    msg11= f'\t centers (FCM)   : {centers_f[0]:.4f} {centers_f[1]:.4f}'
    console.print(Text(msg10,style= style2))
    console.print(Text(msg11,style= style2))
    
    return thr_mcc, thr_acc, thr_bal, thr_prec, thr_rec, thr_f1, thr_auc, thr_scr
##################################################################################
import numpy as np
from numba import njit
from numba import prange

@njit(parallel=True, fastmath=True, cache=True)  # Compiles and parallelizes the two-threshold search with Numba.
def _outliner_search(raw_pred, y_true, idx, Athresholds, Uthresholds, CR):

    nA = Athresholds.size
    nU = Uthresholds.size
    nComb = nA * nU  # Flattens every lower/upper threshold pair into one parallel search space.

    score_per = np.full(nComb, -1e30, dtype=np.float32)
    acc_per   = np.zeros(nComb, dtype=np.float32)
    a_per     = np.zeros(nComb, dtype=np.float32)
    u_per     = np.zeros(nComb, dtype=np.float32)

    for k in prange(nComb):  # Evaluates threshold combinations in parallel across available Numba threads.
        ai = k // nU
        ui = k - ai * nU

        aLIM = Athresholds[ai]
        uLIM = Uthresholds[ui]
        if aLIM > uLIM-0.005: continue

        TP =  TN =  FP =  FN = 0
        LAST = 1
        for t in range(idx.size):
            i = idx[t]
            p = raw_pred[i]

            if   p < aLIM: pred_label = 0
            elif p > uLIM: pred_label = 1
            else:          pred_label = LAST  # Keeps the previous position while probability remains inside the neutral band.

            LAST = pred_label
            y = int(y_true[i]>0)
            
            if   pred_label == 1 and y == 1: TP += 1
            elif pred_label == 0 and y == 0: TN += 1
            elif pred_label == 1 and y == 0: FP += 1
            else: FN += 1 # pred_label == 0 and y == 1
#           print(f'{aLIM:.2f} {uLIM:.2f} {p:.2f} {y} {TP} {TN} {FP} {FN}')
#           print(aLIM, uLIM, p, y, TP, TN, FP, FN)

#       print(TP,TN,FP,FN)
        if (TP + FP) < CR or (TN + FN) < CR: continue  # Rejects threshold pairs that produce too few positive or negative decisions.
        
        Bacc  = (TP + TN) / (TP + TN + 2 * (FP + FN))
        acc   = (TP + TN) / (TP + TN + (FP + FN))
        denom = float(TP+FP) * float(TP+FN) * float(TN+FP) * float(TN+FN)
        mcc   = 0.0 if denom <= 0.0 else (float(TP*TN) - float(FP*FN)) / np.sqrt(denom)  # Computes Matthews correlation coefficient for the current threshold pair.
        score = mcc
        score_per[k] = np.float32(score)
        acc_per[k]   = np.float32(acc)
        a_per[k]     = aLIM
        u_per[k]     = uLIM

    best_score = np.float32(-1e30)
    best_a     = np.float32( 0.0)
    best_u     = np.float32( 1.0)
    best_acc   = np.float32( 0.0)
    best_width = np.float32(-1.0)

    for k in range(nComb):
        s = score_per[k]
        if s <= -1e20: continue
        a = a_per[k]
        u = u_per[k]
        w = u - a

        if (s > best_score) or (s == best_score and w > best_width):  # Selects the highest-MCC pair and uses wider neutral bands as the tie-breaker.
            best_score = s
            best_a     = a
            best_u     = u
            best_acc   = acc_per[k]
            best_width = w
    return float(best_a), float(best_u), float(best_score), float(best_acc)
##################################################################################
