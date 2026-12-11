style1='underline bold rgb(255,0,0) on rgb(0,0,255)'
style2='rgb(0,255,0) on rgb(0,0,255)'
style3='underline bold rgb(255,255,0) on rgb(0,0,255)'
import E_MODEL_HYP_PAR

param_base_XGB = E_MODEL_HYP_PAR.param_base_XGB
param_base_CAT = E_MODEL_HYP_PAR.param_base_CAT
param_base_LGB = E_MODEL_HYP_PAR.param_base_LGB

param_grid_XGB  = E_MODEL_HYP_PAR.param_grid_XGB
param_grid_CAT  = E_MODEL_HYP_PAR.param_grid_CAT
param_grid_LGB  = E_MODEL_HYP_PAR.param_grid_LGB
param_grid_RFT  = E_MODEL_HYP_PAR.param_grid_RFT
param_grid_ADA  = E_MODEL_HYP_PAR.param_grid_ADA
param_grid_DTR  = E_MODEL_HYP_PAR.param_grid_DTR

param_grid_ADA_DTR = E_MODEL_HYP_PAR.param_grid_ADA_DTR
##################################################################################
def json_safe_dict(d):  # Converts NumPy scalar and array values into JSON-serializable Python objects.
    import numpy as np
    out = {}
    for key, val in d.items():
        if   isinstance(val, np.integer) : out[key] = int(val)
        elif isinstance(val, np.floating): out[key] = float(val)
        elif isinstance(val, np.ndarray) : out[key] = val.tolist()
        else:  out[key] = val
    return out
##################################################################################
def PRINT_MODEL_METRICS(X, Y, MODEL_NAME=None, MODE=None, INFO='VAL'):
    import E_PERF
    import numpy as np
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom PRINT_MODEL_METRICS function in E_MODEL_HYP:'
    console.print(Text(msg0,style=style3))
    
    if   MODE == None:
        msg = f'\t MODEL not selected'
        console.print(Text(msg1, style=style1))
        sys.exit()
        
    elif MODE == 'XGB':
        import xgboost as xgb
        model = xgb.Booster()
        model.load_model(MODEL_NAME)
        if not isinstance(X, xgb.DMatrix): X = xgb.DMatrix(X)
        probs = model.predict(X)  # Generates XGBoost probabilities from the loaded booster.
        
    elif MODE == 'CAT':
        from catboost import CatBoostClassifier
        from catboost import Pool
        model = CatBoostClassifier()
        model.load_model(MODEL_NAME)
        if not isinstance(X, Pool): X = Pool(data=X)
        probs = model.predict_proba(X)[:, 1]  # Extracts positive-class probabilities from sklearn-compatible classifiers.
    
    elif MODE == 'LGB':
        def sigmoid(x):
            import numpy as np
            x = np.asarray(x, dtype=np.float32)
            x = np.clip(x, -80.0, 80.0)
            return 1.0 / (1.0 + np.exp(-x))
    
        import lightgbm as lgb
        model     = lgb.Booster(model_file=MODEL_NAME)
        raw       = model.predict(X, num_iteration=model.best_iteration,)
        objective = str(model.params.get('objective','')).lower()
        if objective in {'none', 'custom'}: probs = sigmoid(raw)
        else: probs = raw
    
    elif MODE in ['RFT', 'ADA', 'DTR']:
        import joblib
        model = joblib.load(MODEL_NAME)
        probs = model.predict_proba(X)[:, 1]  # Extracts positive-class probabilities from sklearn-compatible classifiers.
  
    preds = (probs >= 0.5).astype(np.int8)  # Converts probabilities into binary class predictions at the 0.5 threshold.
    MT    = E_PERF.print_metric(name=f'{MODEL_NAME} {INFO}', y_true=Y, y_pred=preds, y_prob=probs, verbose=1)  # Computes the common classification metric set used throughout the project.
    del model
##################################################################################
def PRINT_BEST_METRICS(Xval, Yval, MODEL_NAME=None, MODE=None, best_param=None,verbose=False):  # Prints the selected hyperparameters and optionally evaluates the best saved model.
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0    = '\nfrom PRINT_BEST_METRICS function in E_MODEL_HYP:'
    console.print(Text(msg0,style=style3))
    
    if best_param is not None:
        msg = '\n\t Best params:'
        console.print(Text(msg, style=style3))

        width = max(len(str(k)) for k in best_param.keys())
        for key, val in best_param.items():
            msg = f'\t {key:<{width}} : {val}'
            console.print(Text(msg, style=style2))

        if verbose == True:
            PRINT_MODEL_METRICS(Xval, Yval, MODEL_NAME, MODE, INFO='VAL')
##################################################################################
def HYPER(X_DATA, Y_DATA, trn_idx, val_idx, MODE = None, W_DATA=None, verbose=True):  # Runs exhaustive hyperparameter search for supported tree-based classifiers.
    import E_PERF
    import sys
    import gc
    import time
    import json
    import joblib
    import numpy    as np
    import pandas   as pd
    import xgboost  as xgb
    import lightgbm as lgb
    from catboost         import CatBoostClassifier, Pool
    from sklearn.tree     import DecisionTreeClassifier
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.ensemble import RandomForestClassifier
    from pathlib      import Path
    from rich.console import Console
    from rich.text    import Text
    console = Console()
    msg0 = f'\nfrom HYPER_{MODE} in E_MODEL_HYP.py function:'
    console.print(Text(msg0, style=style2))

    if W_DATA is None: W_DATA = []
    use_W = True if len(W_DATA) > 10 else False  # Uses externally supplied sample weights when a complete vector is available.
    if MODE not in ['XGB', 'CAT' ,'LGB', 'RFT', 'ADA', 'DTR']:
        msg = f'\t ValueError: Unsupported MODE={MODE}'
        console.print(Text(msg, style=style1))
        sys.exit()
        
#   write_path  = Path(f'../HYPER_{MODE}')
    write_path  = Path(f'../HYPER')  # Stores tuned models, parameter files, and search metrics in the shared HYPER directory.
    write_path.mkdir(parents=True, exist_ok=True)
    if   MODE == 'XGB': ext = '.json'
    elif MODE == 'CAT': ext = '.cbm'
    elif MODE == 'LGB': ext = '.lgb'
    elif MODE == 'RFT': ext = '.rft'
    elif MODE == 'ADA': ext = '.ada'
    elif MODE == 'DTR': ext = '.dtr'
    elif MODE == 'LVQ': ext = '.LVQ'
    else: ext = '.keras'
    MODEL_NAME  = write_path / f'{MODE}{ext}'  # Canonical path used to persist the best model for the selected family.
    PARAM_NAME  = write_path / f'{MODE}_params.csv'  # Stores the best parameter configuration.
    METRIC_NAME = write_path / f'{MODE}_metrics.csv'  # Stores metrics for every evaluated hyperparameter run.
    #_____________________________________________________________
    trn_idx = np.asarray(trn_idx)
    val_idx = np.asarray(val_idx)
    Xtrn    = X_DATA[trn_idx]
    Ytrn    = Y_DATA[trn_idx]
    Xval    = X_DATA[val_idx]
    Yval    = Y_DATA[val_idx]
    Wtrn    = W_DATA[trn_idx] if use_W else None  # Aligns optional sample weights with the training split.
    Wval    = W_DATA[val_idx] if use_W else None  # Aligns optional sample weights with the validation split.
    
    if MODE == 'XGB':
        dtrn     = xgb.DMatrix(data = Xtrn, label = Ytrn, weight = Wtrn,)
        dval     = xgb.DMatrix(data = Xval, label = Yval, weight = Wval,)
    if MODE == 'CAT':
        trn_pool = Pool(data = Xtrn, label = Ytrn, weight = Wtrn,)
        val_pool = Pool(data = Xval, label = Yval, weight = Wval,)
    
    n0 = np.sum(Ytrn == 0)
    n1 = np.sum(Ytrn == 1)
    w0 = np.round(0.5 / (n0 / (n0 + n1)), 3)
    w1 = np.round(0.5 / (n1 / (n0 + n1)), 3)
    if n0 == 0 or n1 == 0:
        msg = '\t ValueError: One class is missing in training data.'
        console.print(Text(msg, style=style1))
        sys.exit()
    class_weights    = {0: w0, 1: w1}  # Builds inverse-frequency class weights from the training labels.
    scale_pos_weight = n0 / n1  # Computes the positive-class scaling factor used by boosting models.
    focal_alpha      = float(n0 / (n0 + n1))  # Derives focal alpha from the negative-class share of the training data.
    focal_gamma      = 2.0

    msg1 = f'\t n0={n0} n1={n1}'
    msg2 = f'\t class_weights={class_weights}'
    console.print(Text(msg1, style=style2))
    console.print(Text(msg2, style=style2))
            
    best_scr   = -999.0  # Initializes the primary model-selection score below any valid candidate value.
    best_mcc   = -999.0
    best_acc   = -999.0
    best_bal   = -999.0
    best_prec  = -999.0
    best_rec   = -999.0
    best_f1    = -999.0
    best_auc   = -999.0
    best_param = None
    best_iter  = None
    rows       = []
    
    if   MODE == 'XGB':
        param_base = param_base_XGB.copy()
        param_grid = param_grid_XGB.copy()
    elif MODE == 'CAT':
        param_base = param_base_CAT.copy()
        param_grid = param_grid_CAT.copy()
    elif MODE == 'LGB':
        param_base = param_base_LGB.copy()
        param_grid = param_grid_LGB.copy()
    elif MODE == 'RFT' :
        param_base = None
        param_grid = param_grid_RFT.copy ()
    elif MODE == 'DTR':
        param_base = None
        param_grid = param_grid_DTR.copy()
    elif MODE == 'ADA':
        param_base = None
        param_grid = param_grid_ADA.copy()
        if len(param_grid) != len(param_grid_ADA_DTR):
            msg = f'\t ADA parameter length error'
            console.print(Text(msg, style=style1))
            sys.exit()
           
    for k in range(len(param_grid)):  # Evaluates every parameter combination in the selected model grid.
        msg = f'\n\t {MODE} hyper run {k + 1}/{len(param_grid)}'
        console.print(Text(msg, style=style3))
        seed = int(time.time() * 1000) % 2**32  # Generates a run-specific random seed for stochastic estimators.
        #_________________________________________ # Apply the current hyperparameter combination.
        if   MODE in {'XGB','CAT','LGB'}:
            param_G = param_base.copy()
            param_G.update(param_grid[k].copy())  # Overlays the current grid values on the model family's base parameters.
        else:
            param_G = param_grid[k].copy()
            
        if   MODE == 'XGB':
            param_G['scale_pos_weight'] = scale_pos_weight
            param_G['random_state']     = seed
        elif MODE == 'CAT':
            param_G['loss_function']    = f'Focal:focal_alpha={focal_alpha};focal_gamma={focal_gamma}'
            param_G['random_seed']      = seed
            param_G['verbose']          = 200 if verbose else False
        
        elif MODE == 'LGB':
            param_G['scale_pos_weight'] = scale_pos_weight
        elif MODE == 'RFT':
            param_G['class_weight']     = class_weights
        elif MODE == 'ADA':
            param_DTR = param_grid_ADA_DTR[k].copy()
            param_DTR['class_weight']   = class_weights
        elif MODE == 'DTR':
            param_G['class_weight']     = class_weights
        #_________________________________________ # Construct the model for the current hyperparameter run.
        if   MODE == 'XGB':
            evals_result = {}
            callbacks    = [xgb.callback.EarlyStopping(
                    rounds      = 500,
                    save_best   = True,
                    maximize    = True,
                    data_name   = 'val',
                    metric_name = 'auc')]
        
        elif MODE == 'CAT':
            model  = CatBoostClassifier(**param_G)
        elif MODE == 'LGB':
            trn_set = lgb.Dataset(Xtrn, label=Ytrn, weight=Wtrn, params={'max_bin': param_G['max_bin']}, free_raw_data=False)
            val_set = lgb.Dataset(Xval, label=Yval, weight=Wval, params={'max_bin': param_G['max_bin']}, free_raw_data=False, reference=trn_set)

            evals_result = {}
            callbacks    = [
                lgb.early_stopping(stopping_rounds=300, first_metric_only=True, verbose=False),
                lgb.record_evaluation(evals_result),
                lgb.log_evaluation(period=200 if verbose else 0)]
        elif MODE == 'RFT':
            model  = RandomForestClassifier(**param_G, n_jobs = -1, random_state = seed, verbose=1 if verbose else 0)  # Builds the current Random Forest candidate using all available CPU cores.
        elif MODE == 'ADA':
            model0 = DecisionTreeClassifier(**param_DTR, random_state=seed)  # Builds the current AdaBoost base decision tree.
            model  = AdaBoostClassifier    (**param_G, estimator=model0, random_state=seed)  # Wraps the tuned base tree inside the current AdaBoost candidate.
        elif MODE == 'DTR':
            model  = DecisionTreeClassifier(**param_G, random_state = seed)
        #_________________________________________ # Train the current candidate and generate validation probabilities.
        if   MODE == 'XGB':
            model  = xgb.train(
                params              = param_G,
                dtrain              = dtrn,
                num_boost_round     = 5000,
                evals               = [(dtrn, 'trn'), (dval, 'val')],
                evals_result        = evals_result,
                callbacks           = callbacks,
                verbose_eval        = 100 if verbose else False)
                
            probs = model.predict(dval)
            if hasattr(model, 'best_iteration') and model.best_iteration is not None: itr = int(model.best_iteration)
            else: itr = int(len(evals_result['val']['auc']) - 1)

        elif MODE == 'CAT':
            model.fit(trn_pool, eval_set=val_pool)
            probs = model.predict_proba(val_pool)[:, 1]
                        
            evals_result = model.get_evals_result()
            CAT_score    = model.get_best_score()
            itr          = model.get_best_iteration()
            if itr is None: itr = model.tree_count_ - 1
        
        elif MODE == 'LGB':
            def sigmoid(x):
                import numpy as np
                x = np.asarray(x, dtype=np.float32)
                x = np.clip(x, -80.0, 80.0)
                return 1.0 / (1.0 + np.exp(-x))
            
            import lightgbm as lgb
            model  = lgb.train(
                params              = param_G,
                train_set           = trn_set,
                num_boost_round     = 5000,
                valid_sets          = [trn_set, val_set],
                valid_names         = ['trn', 'val'],
                callbacks           = callbacks)

            model     = lgb.Booster(model_file=MODEL_NAME)
            raw       = model.predict(X, num_iteration=model.best_iteration,)
            objective = str(model.params.get('objective','')).lower()
            if objective in {'none', 'custom'}: probs = sigmoid(raw)
            else: probs = raw
        
            if hasattr(model, 'best_iteration') and model.best_iteration is not None: itr = int(model.best_iteration)
            
        elif MODE in{'RFT', 'ADA', 'DTR'}:
            model.fit(Xtrn, Ytrn, sample_weight=Wtrn)
            probs = model.predict_proba(Xval)[:, 1]  # Generates positive-class probabilities on the validation split.
            itr = 0
        #_________________________________________
        preds = (probs >= 0.5).astype(np.int8)
        MT    = E_PERF.print_metric(name='val', y_true=Yval, y_pred=preds, y_prob=probs, verbose=1)
        #_________________________________________
        com = {
            'run'  : int(k + 1),
            'itr'  : itr,
            'scr'  : MT['scr'],
            'mcc'  : MT['mcc'],
            'acc'  : MT['acc'],
            'bal'  : MT['bal'],
            'prec' : MT['prec'],
            'rec'  : MT['rec'],
            'f1'   : MT['f1'],
            'auc'  : MT['auc'],}

        if MODE == 'XGB':
            if hasattr(model, 'best_score') and model.best_score is not None: XGB_score = float(model.best_score)
            else: XGB_score = float(np.max(evals_result['val']['auc']))
            row = {'score_XGB'  : float(XGB_score) if not pd.isna(XGB_score) else np.nan}
            
        if MODE == 'CAT':
            cat_val_scores = CAT_score.get('validation', {})
            cat_logloss = cat_val_scores.get('Logloss', np.nan)
            cat_auc     = cat_val_scores.get('AUC', np.nan)
            row = {'logloss_CAT': float(cat_logloss) if not pd.isna(cat_logloss) else np.nan,
                   'auc_CAT'    : float(cat_auc) if not pd.isna(cat_auc) else np.nan}
        if MODE == 'LGB':
            row = {'logloss_LGB': model.best_score['val'].get('binary_logloss', np.nan),
                   'auc_LGB'    : model.best_score['val'].get('auc', np.nan)}
        if MODE == 'DTR':
            row = {'n_leaves'   : int(model.get_n_leaves()),
                   'tree_depth' : int(model.get_depth())}
        if MODE == 'RFT': row = { }
        if MODE == 'ADA': row = json_safe_dict(param_DTR.copy())

        param_row = json_safe_dict(param_G.copy())
        rows.append(com | param_row | row)  # Stores metrics and parameters for the current hyperparameter run.
        #_________________________________________
        is_better = False
        if MT['scr'] >  best_scr: is_better = True
        elif MT['scr'] ==  best_scr and MT['mcc'] >  best_mcc: is_better = True
        elif MT['scr'] ==  best_scr and MT['mcc'] == best_mcc and MT['auc'] >  best_auc: is_better = True
        elif MT['scr'] ==  best_scr and MT['mcc'] == best_mcc and MT['auc'] == best_auc and MT['bal'] > best_bal: is_better = True

        if is_better:
            best_scr   = MT['scr']
            best_mcc   = MT['mcc']
            best_acc   = MT['acc']
            best_bal   = MT['bal']
            best_prec  = MT['prec']
            best_rec   = MT['rec']
            best_f1    = MT['f1']
            best_auc   = MT['auc']
            best_iter  = itr
            best_param = param_row | row  # Stores the parameter configuration associated with the current best candidate.
            best_param['seed'] = seed
            best_param['itr']  = int(best_iter)
            best_param['scr']  = float(best_scr)
            best_param['mcc']  = float(best_mcc)
            best_param['acc']  = float(best_acc)
            best_param['bal']  = float(best_bal)
            best_param['prec'] = float(best_prec)
            best_param['rec']  = float(best_rec)
            best_param['f1']   = float(best_f1)
            best_param['auc']  = float(best_auc)

            if   MODE in {'XGB', 'CAT', 'LGB'}: model.save_model(MODEL_NAME)
            elif MODE == 'DTR' or MODE == 'RFT' or MODE == 'ADA': joblib.dump(model, MODEL_NAME)
            
            with open(PARAM_NAME, 'w') as f:
#                f.write(json.dumps(json_safe_dict(best_param), indent=4))
                f.write(json.dumps(json_safe_dict(param_row), indent=4))

            msg = f'\t NEW BEST saved to: {MODEL_NAME}'
            console.print(Text(msg, style=style3))
        #_________________________________________
        del model
        if MODE == 'LGB':
            del trn_set
            del val_set
        if MODE == 'ADA': del model0
        gc.collect()

   
    df = pd.DataFrame(rows)
    df = df.sort_values(['scr', 'mcc', 'auc', 'bal'], ascending=False)
    df.to_csv(METRIC_NAME, index=False)  # Writes the complete ranked hyperparameter-search results to CSV.

    msg1  = f'\n\t {MODE} hyperparameter search finished.'
    msg2  = f'\t Results : {METRIC_NAME}'
    msg3  = f'\t Params  : {PARAM_NAME}'

    console.print(Text(msg1 , style=style2))
    console.print(Text(msg2 , style=style2))
    console.print(Text(msg3 , style=style2))

    PRINT_BEST_METRICS(Xval, Yval, MODEL_NAME=MODEL_NAME, MODE=MODE, best_param=best_param,verbose=verbose)  # Reports the final selected configuration and optional validation metrics.
    if MODE == 'XGB':
        del dtrn
        del dval
    if MODE == 'CAT':
        del trn_pool
        del val_pool
    gc.collect()
##################################################################################
